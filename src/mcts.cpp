#include "mcts.h"
#include "constants.h"
#include "create_state.h"
#include "dnn.h"
#include "move_gen.h"
#include <ATen/core/interned_strings.h>
#include <algorithm>
#include <c10/core/DeviceType.h>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// "N" in the paper: maximum number of tree descents used by one collect epoch.
static constexpr int MAX_DESCENTS = 500;

#ifndef MAX_IN_FLIGHT_WAVES
// Pipelining depth: how many evaluation waves one game may have outstanding
// before it must attach the oldest. While an earlier wave is still on the
// GPU, the game keeps descending through virtual-mean values for the next
// wave instead of blocking in consume. Deeper pipelining hides more of the
// predictor's queue latency behind a game's own descents.
static constexpr int MAX_IN_FLIGHT_WAVES = 2;
#endif

#ifndef MAX_VIRTUAL_DESCENTS
// Cap on batch-mode descents executed while at least one earlier wave is
// still in flight (the stale-value descent window pipelining adds on top of
// the per-wave baseline). Bounds how far selection can wander under virtual
// values; resets whenever all in-flight waves have been attached.
static constexpr int MAX_VIRTUAL_DESCENTS =
    MAX_DESCENTS * MAX_IN_FLIGHT_WAVES + MAX_DESCENTS;
#endif

struct Statistics {
  float *totalValue;
  uint32_t *visitCount;

  Statistics(float *_totalValue, uint32_t *_visitCount)
      : totalValue(_totalValue), visitCount(_visitCount) {}
};

Statistics getTreeStats(Node *node, bool isBatch, GlobalData &g) {
  if (isBatch) {
    // Lazily reset the within-epoch ("batch") statistics once per collect epoch.
    if (node->batchNum < g.currBatchNum) {
      node->batchNum = g.currBatchNum;
      node->batch_totalValue = node->totalValue;
      node->batch_visitCount = node->visitCount;
    }
    return Statistics(&node->batch_totalValue, &node->batch_visitCount);
  }
  return Statistics(&node->totalValue, &node->visitCount);
}

// creates a vector of Move with some hacks to get aorund templates.
std::vector<Midnight::Move> createMovelistVec(const Midnight::Position &board) {
  // Copy the moves while the MoveList is still alive. It keeps its moves
  // inside the object, so pointers taken from it dangle once the block that
  // declares it ends (the previous version read them after that point).
  if (board.turn() == Midnight::WHITE) {
    Midnight::MoveList<Midnight::WHITE> movelist(board);
    return std::vector<Midnight::Move>(movelist.begin(), movelist.end());
  }
  Midnight::MoveList<Midnight::BLACK> movelist(board);
  return std::vector<Midnight::Move>(movelist.begin(), movelist.end());
}

void playMove(Midnight::Position &board, const Midnight::Move move) {
  if (board.turn() == WHITE) {
    board.play<WHITE>(move);
  } else {
    board.play<BLACK>(move);
  }
}

// checks whether the position has insufficient material.
bool insufficientMaterial(const Midnight::Position &board) {
  for (Midnight::PieceType pieceType :
       {Midnight::PAWN, Midnight::ROOK, Midnight::QUEEN}) {
    for (Midnight::Color color : {Midnight::WHITE, Midnight::BLACK}) {
      if (board.pieces[pieceType + color * 8] != 0) {
        return false;
      }
    }
  }

  int wb = __builtin_popcountll(board.pieces[Midnight::WHITE_BISHOP]);
  int bb = __builtin_popcountll(board.pieces[Midnight::BLACK_BISHOP]);
  int wn = __builtin_popcountll(board.pieces[Midnight::WHITE_KNIGHT]);
  int bn = __builtin_popcountll(board.pieces[Midnight::BLACK_KNIGHT]);
  if (wn + wb + bn + bb == 0)
    return true;

  // King + minor vs king
  if ((wn + wb == 1) && (bn + bb == 0))
    return true;

  if ((bn + bb == 1) && (wn + wb == 0))
    return true;

  // With no knights, bishops (including promoted bishops) can never give
  // mate if every bishop is on the same color complex.
  if (wn == 0 && bn == 0) {
    constexpr uint64_t light = 0x55aa55aa55aa55aaULL;
    const auto bishops = board.pieces[Midnight::WHITE_BISHOP] |
                         board.pieces[Midnight::BLACK_BISHOP];
    return (bishops & light) == 0 || (bishops & ~light) == 0;
  }

  return false;
}

// check if the board state is terminal
bool isTerminal(const Midnight::Position &board) {
  std::vector<Midnight::Move> movelist = createMovelistVec(board);

  if (movelist.size() == 0 ||
      board.has_repetition(Midnight::Position::THREE_FOLD) ||
      board.fifty_move_rule() >= 100)
    return true;

  if (insufficientMaterial(board))
    return true;

  return false;
}

// returns the board state's terminal value if board is terminal.
float terminalValue(const Midnight::Position &board) {
  uint64_t whiteKingBoard = board.pieces[Midnight::WHITE_KING];
  uint64_t blackKingBoard = board.pieces[Midnight::BLACK_KING];

  if (createMovelistVec(board).empty()) {
    const auto occupied = board.occupancy();
    if (board.turn() == Midnight::WHITE &&
        board.attackers_of<Midnight::BLACK>(
            Midnight::Square(__builtin_ctzll(whiteKingBoard)),
            occupied)) {
      return -1.0f;
    } else if (board.turn() == Midnight::BLACK &&
               board.attackers_of<Midnight::WHITE>(
                   Midnight::Square(__builtin_ctzll(blackKingBoard)),
                   occupied)) {
      return -1.0f;
    } else {
      return 0.0f;
    }
  }

  if (board.has_repetition(Midnight::Position::THREE_FOLD) ||
      board.fifty_move_rule() >= 100 || insufficientMaterial(board)) {
    return 0.0f;
  }

  assert(false);
  return 0.0f;
}

static const int KDX[8] = {1, 2, 2, 1, -1, -2, -2, -1};
static const int KDY[8] = {2, 1, -1, -2, -2, -1, 1, 2};

int policyIndex(const Position &board, Move move) {
  Piece piece = board.piece_at(move.from());
  PieceType pieceType = static_cast<PieceType>(piece % 8);
  const int rankMask = board.turn() == BLACK ? 56 : 0;
  const int from = move.from() ^ rankMask;
  const int to = move.to() ^ rankMask;
  const int diffx = to % 8 - from % 8;
  const int diffy = to / 8 - from / 8;
  int moveType = 0;

  if (pieceType == KNIGHT) {
    for (int i = 0;; i++) {
      if (diffx == KDX[i] && diffy == KDY[i]) {
        moveType = 56 + i;
        break;
      }
    }
  } else {
    int distance = std::max(abs(diffx), abs(diffy)) - 1;
    int direction = (diffx == 0  ? 0
                     : diffx > 0 ? 1
                                 : 2) +
                    3 * (diffy == 0  ? 0
                         : diffy > 0 ? 1
                                     : 2);
    if (move.is_promotion() && ((move.type() & 0b0111) != PR_QUEEN)) {
      moveType = 64 + (move.type() & 0b0011) * 3 + (direction % 3);
    } else {
      moveType = (direction % 8) * 7 + distance;
    }
  }

  return from * 73 + moveType;
}

static void backup(Node *node, float value, bool batchMode, GlobalData &g) {
  Statistics s = getTreeStats(node, batchMode, g);
  *s.totalValue += value;
  *s.visitCount += 1;
}

static void virtualMean(Node *node, float fallbackMean, GlobalData &g) {
  Statistics s = getTreeStats(node, true, g);
  float mean = *s.visitCount > 0 ? *s.totalValue / *s.visitCount : fallbackMean;
  *s.totalValue += VL * mean;
  *s.visitCount += VL;
}

static void mixRootPriors(Node *root, GlobalData &g) {
  if (!g.rootNoise || root->children.empty()) return;
  std::gamma_distribution<double> gamma(DIRICHLET_ALPHA, 1.0);
  double sum = 0;
  std::vector<double> noise;
  noise.reserve(root->children.size());
  for (size_t i = 0; i < root->children.size(); ++i) {
    noise.push_back(gamma(*g.gameRng));
    sum += noise.back();
  }
  size_t i = 0;
  for (Node *child : root->children) {
    const double draw = sum > 0 ? noise[i] / sum : 1.0 / noise.size();
    child->noisyRootPrior = (1 - DIRICHLET_EPSILON) * child->policyEval +
                            DIRICHLET_EPSILON * draw;
    ++i;
  }
}

float batchPUCT(Node *node, bool batchMode, GlobalData &g,
                float ownMean = 0.0f, bool atRoot = true) {
  if (std::isnan(node->terminalEval)) {
    node->terminalEval = isTerminal(node->board())
        ? terminalValue(node->board()) : INFINITY;
  }
  if (node->terminalEval != INFINITY) {
    backup(node, node->terminalEval, batchMode, g);
    return node->terminalEval;
  }

  Statistics stats = getTreeStats(node, batchMode, g);

  // A node is part of a tree once that tree has recorded a visit for it and it
  // has been evaluated.
  bool inTree = *stats.visitCount > 0 && node->valueEval != INFINITY;

  if (!inTree) {
    if (node->valueEval == INFINITY) {
      // Not evaluated by the network yet.
      if (batchMode) {
        if (!node->pendingEval) {
          // Arbitrarily push into the central inference queue; the predictor
          // decides the grouping together with other games' requests.
          auto &slot = g.requests.emplace_back();
          try {
            auto moves = createMovelistVec(node->board());
            std::vector<int64_t> indices;
            indices.reserve(moves.size());
            for (auto move : moves)
              indices.push_back(policyIndex(node->board(), move));
            slot = g.predictor->enqueue(node, std::move(indices), std::move(moves));
          } catch (...) {
            g.requests.pop_back();
            throw;
          }
          node->pendingEval = true;
        }
        virtualMean(node, ownMean, g);
      }
      return UNKNOWN;
    }

    // Already evaluated (its children exist) but this tree has not counted it
    // yet: attach it and return its value.
    if (!batchMode) {
      node->initialized = true;
    }
    backup(node, node->valueEval, batchMode, g);
    return node->valueEval;
  }

  const float nodeVisits = static_cast<float>(*stats.visitCount);
  // muFPU: unvisited moves are worth the average value of the node.
  const float fpu = *stats.totalValue / nodeVisits;

  float bestScore = -INFINITY;
  float bestQ = fpu;
  Node *selected = nullptr;

  for (Node *childNode : node->children) {
    Statistics childStats = getTreeStats(childNode, batchMode, g);

    // The child stores values from the opponent's point of view.
    float q = fpu;
    if (*childStats.visitCount > 0) {
      q = -(*childStats.totalValue / *childStats.visitCount);
    }

    const float prior = atRoot && g.rootNoise ? childNode->noisyRootPrior
                                              : childNode->policyEval;
    float bandit = q + g.cPuct * prior * sqrtf(nodeVisits) /
                           (1.0f + *childStats.visitCount);

    if (bandit > bestScore) {
      bestScore = bandit;
      bestQ = q;
      selected = childNode;
    }
  }

  if (selected == nullptr) {
    // Either the node has no children, or every bandit score was NaN.
    std::ostringstream msg;
    msg << "batchPUCT: no move can be selected at " << node->board().fen()
        << " (children=" << node->children.size() << ", visits=" << nodeVisits
        << ", mean=" << fpu << ", valueEval=" << node->valueEval
        << ", batchMode=" << batchMode << ")";
    throw std::runtime_error(msg.str());
  }

  float res = batchPUCT(selected, batchMode, g, -bestQ, false);

  if (res == UNKNOWN) {
    if (batchMode) {
      virtualMean(node, ownMean, g);
    }
    return UNKNOWN;
  }

  float value = -res;
  backup(node, value, batchMode, g);
  return value;
}

// Submits a wave of leaves: batch-mode descents enqueue up to `quota` newly
// found unevaluated leaves into the central predictor queue, descending
// through already-pending leaves via virtual means. Returns the number of
// descents performed, which may exceed the number of enqueues.
int collect(Node *root, GlobalData &g, int quota) {
  auto &requests = g.requests;
  const size_t waveStart = requests.size();
  int descents = 0;
  for (int i = 0; i < MAX_DESCENTS &&
                  requests.size() - waveStart < static_cast<size_t>(quota);
       i++) {
    batchPUCT(root, true, g);
    descents++;
  }
  return descents;
}

static void recordAvailableDescents(Node *root, GlobalData &g, int count) {
  for (int i = 0; i < count; ++i) {
    if (batchPUCT(root, false, g) == UNKNOWN) break;
  }
}

// Waits for the oldest in-flight wave's evaluations to arrive from the
// central predictor (they may be split across several forward passes),
// attaches them to their nodes, removes them from the pending list, then
// folds the results into the real tree statistics. Only the oldest `n` of
// `g.requests` is consumed, leaving later waves attached for a later call.
void consumeWave(Node *root, GlobalData &g, size_t n) {
  std::vector<std::shared_ptr<Request>> &requests = g.requests;
  if (n > requests.size()) {
    n = requests.size();
  }
  if (n == 0) {
    return;
  }

  std::vector<Prediction> evals;
  evals.reserve(n);
  for (size_t i = 0; i < n; i++) {
    evals.push_back(requests[i]->future.get());
  }

  for (size_t i = 0; i < n; i++) {
    Node *node = requests[i]->node;

    const auto &moves = requests[i]->legalMoves;
    const float value = evals[i].value();
    const auto policy = evals[i].policy();

    if (moves.empty() || moves.size() != policy.size() || !std::isfinite(value)) {
      throw std::runtime_error(
          "consume: unusable network output at " + node->board().fen() +
          " (value " + std::to_string(value) + ", " +
          std::to_string(moves.size()) +
          " legal moves). If the weights diverged, check the training loss.");
    }

    std::vector<float> priors(moves.size());
    float maxLogit = -INFINITY;
    for (size_t k = 0; k < moves.size(); k++) {
      priors[k] = policy[k];
      maxLogit = std::max(maxLogit, priors[k]);
    }
    float sum = 0.0f;
    for (float &p : priors) {
      if (POLICY_IS_LOGITS) {
        p = std::exp((p - maxLogit) / g.priorTemperature);
      }
      sum += p;
    }
    if (!std::isfinite(sum)) {
      throw std::runtime_error("consume: non-finite policy output at " +
                               node->board().fen());
    }

    for (size_t k = 0; k < moves.size(); k++) {
      float prior = sum > 0.0f ? priors[k] / sum : 1.0f / moves.size();

      node->children.insert(new Node(node, moves[k], prior));
    }

    if (node == root) mixRootPriors(root, g);
    node->valueEval = value;
    node->pendingEval = false;
  }

  requests.erase(requests.begin(),
                 requests.begin() + static_cast<std::ptrdiff_t>(n));

  recordAvailableDescents(root, g, MAX_DESCENTS);
}

// Picks the move to play from the root visit counts.
static Node *selectMove(Node *root, float temperature, GlobalData &g) {
  if (root->children.empty()) {
    return nullptr;
  }

  std::vector<Node *> kids(root->children.begin(), root->children.end());

  uint32_t maxVisits = 0;
  for (Node *child : kids) {
    maxVisits = std::max(maxVisits, child->visitCount);
  }

  if (maxVisits == 0) {
    return *std::max_element(kids.begin(), kids.end(), [&g](Node *a, Node *b) {
      return g.rootNoise ? a->noisyRootPrior < b->noisyRootPrior
                       : a->policyEval < b->policyEval;
    });
  }

  if (temperature <= 1e-3f) {
    return *std::max_element(kids.begin(), kids.end(), [](Node *a, Node *b) {
      return a->visitCount < b->visitCount;
    });
  }

  std::vector<double> weights(kids.size());
  for (size_t k = 0; k < kids.size(); k++) {
    weights[k] = std::pow(static_cast<double>(kids[k]->visitCount) / maxVisits,
                          1.0 / temperature);
  }

  thread_local std::mt19937_64 rng{std::random_device{}()};
  std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
  return kids[dist(g.gameRng ? *g.gameRng : rng)];
}

Sample makeSample(Node *root) {
  Sample sample;
  sample.value = 0.0f;
  sample.input = encodeFeatures(root);

  uint32_t total = 0;
  for (Node *child : root->children) {
    total += child->visitCount;
  }
  if (total == 0) {
    return sample;
  }

  for (const Midnight::Move &move : createMovelistVec(root->board())) {
    std::optional<uint64_t> nextHash;
    for (Node *child : root->children) {
      if (child->moveFromParent == Midnight::EMPTY_MOVE && !nextHash) {
        Midnight::Position next(root->board());
        playMove(next, move);
        nextHash = next.hash();
      }
      if (child->moveFromParent == move ||
          (child->moveFromParent == Midnight::EMPTY_MOVE &&
           child->board().hash() == *nextHash)) {
        sample.policy.push_back(
            {policyIndex(root->board(), move),
             static_cast<float>(child->visitCount) / total});
        break;
      }
    }
  }

  return sample;
}

static Node *searchNextMove(Node *root, float temperature, GlobalData &g) {
  auto &requests = g.requests;
  g.lastEvaluations = 0;

  if (isTerminal(root->board())) {
    return nullptr;
  }

  mixRootPriors(root, g);  // also applies to a reused subtree

  // Split the move's evaluation budget into several waves so the game keeps
  // running its descents for wave k+1 (through virtual means) while wave k is
  // still on the GPU; the central predictor still aggregates all games into
  // large forward passes, so per-game waves are just request groups.
  const size_t waveQuota = std::max<size_t>(
      1, static_cast<size_t>(g.simulations) / MAX_IN_FLIGHT_WAVES);

  int evaluations = 0;
  int virtualDescents = 0;
  std::deque<size_t> waveSizes;

  while (evaluations < g.simulations) {
    if (virtualDescents >= MAX_VIRTUAL_DESCENTS && !waveSizes.empty()) {
      // Stale-value descent window exhausted: attach the oldest wave before
      // letting the search continue under real values.
      consumeWave(root, g, waveSizes.front());
      waveSizes.pop_front();
      if (waveSizes.empty()) {
        virtualDescents = 0;
      }
      continue;
    }

    g.currBatchNum += 1;
    const size_t remaining = static_cast<size_t>(g.simulations - evaluations);
    const size_t waveCap =
        std::min({g.predictor->maxBatchTarget(), waveQuota, remaining});

    const size_t before = requests.size();
    const int descents = collect(root, g, static_cast<int>(waveCap));
    const size_t n = requests.size() - before;
    if (n == 0) {
      if (waveSizes.empty()) {
        // A retained root can already have its entire frontier evaluated.
        // If we have not consumed a wave, its fresh root priors have only
        // affected shadow counts so far. Record the available real descents.
        if (evaluations == 0) recordAvailableDescents(root, g, descents);
        break;
      }
      // No new leaf was reachable: every path is walled by nodes whose eval
      // is still in flight (e.g. the very first wave is just the root).
      // Attach the oldest wave so descents can pass through it, then retry.
      consumeWave(root, g, waveSizes.front());
      waveSizes.pop_front();
      if (waveSizes.empty()) {
        virtualDescents = 0;
      }
      continue;
    }
    evaluations += static_cast<int>(n);
    if (!waveSizes.empty()) {
      // This collect ran while at least one earlier wave was still in flight:
      // its descents used virtual values, count them against the budget.
      virtualDescents += descents;
    }
    waveSizes.push_back(n);

    while (waveSizes.size() >= static_cast<size_t>(MAX_IN_FLIGHT_WAVES) ||
           virtualDescents >= MAX_VIRTUAL_DESCENTS) {
      consumeWave(root, g, waveSizes.front());
      waveSizes.pop_front();
      if (waveSizes.empty()) {
        virtualDescents = 0;
      }
    }
  }

  // Drain every wave still in flight before returning: the caller prunes and
  // deletes tree nodes right after the move completes, so no request may
  // still reference a node.
  while (!waveSizes.empty()) {
    consumeWave(root, g, waveSizes.front());
    waveSizes.pop_front();
  }

  g.lastEvaluations = evaluations;
  return selectMove(root, temperature, g);
}

Node *getNextMove(Node *root, float temperature, GlobalData &g) {
  if (!std::isfinite(g.cPuct) || g.cPuct <= 0 ||
      !std::isfinite(g.priorTemperature) || g.priorTemperature <= 0 ||
      (g.rootNoise && !g.gameRng)) {
    throw std::invalid_argument("invalid search settings");
  }
  try {
    return searchNextMove(root, temperature, g);
  } catch (...) {
    // The predictor borrows node pointers; let all submitted requests finish
    // before the caller can destroy the tree during unwinding.
    for (const auto &request : g.requests) {
      if (request->future.valid()) request->future.wait();
      request->node->pendingEval = false;
    }
    g.requests.clear();
    throw;
  }
}