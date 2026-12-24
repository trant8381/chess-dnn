#include "mcts_internal.h"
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
std::vector<Midnight::Move> createMovelistVec(Midnight::Position board) {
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
bool insufficientMaterial(Midnight::Position &board) {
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
bool isTerminal(Midnight::Position &board) {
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
float terminalValue(Midnight::Position &board) {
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

int policyIndex(Position &board, Move move) {
  Piece piece = board.piece_at(move.from());
  PieceType pieceType = static_cast<PieceType>(piece % 8);
  int diffx = move.to() % 8 - move.from() % 8;
  int diffy = move.to() / 8 - move.from() / 8;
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
      moveType = 64 + (move.type() & 0b0011) * 3 + direction - 3;
    } else {
      moveType = direction * 7 + distance;
    }
  }

  return move.from() * 73 + moveType;
}

static void backup(Node *node, float value, bool batchMode, GlobalData &g) {
  Statistics s = getTreeStats(node, batchMode, g);
  *s.totalValue += value;
  *s.visitCount += 1;
}

static void virtualVisit(Node *node, float fallbackMean, GlobalData &g) {
  Statistics s = getTreeStats(node, true, g);
  float mean = *s.visitCount > 0 ? *s.totalValue / *s.visitCount : fallbackMean;
  // The child stores its opponent's loss as a win for the side to move.
  *s.totalValue += g.virtualVisits * (g.virtualLoss ? 1.0f : mean);
  *s.visitCount += g.virtualVisits;
}

float batchPUCT(Node *node, bool batchMode, GlobalData &g,
                float ownMean) {
  if (isTerminal(node->position)) {
    float value = terminalValue(node->position);
    backup(node, value, batchMode, g);
    return value;
  }

  Statistics stats = getTreeStats(node, batchMode, g);

  // A node is part of a tree once that tree has recorded a visit for it and it
  // has been evaluated.
  bool inTree = *stats.visitCount > 0 && node->evaluated;

  if (!inTree) {
    if (!node->evaluated) {
      // Not evaluated by the network yet.
      if (batchMode) {
        // Different paths can transpose. Defer the second path, don't reuse
        // the first result: the network also sees history and move clocks.
        if (!node->pendingEval &&
            g.pendingHashes.insert(node->position.hash()).second) {
          // Arbitrarily push into the central inference queue; the predictor
          // decides the grouping together with other games' requests.
          auto &slot = g.requests.emplace_back();
          try {
            slot = g.predictor->enqueue(node);
          } catch (...) {
            g.requests.pop_back();
            throw;
          }
          node->pendingEval = true;
        }
        virtualVisit(node, ownMean, g);
      }
      return UNKNOWN;
    }

    // Already evaluated (its children exist) but this tree has not counted it
    // yet: attach it and return its value.
    if (!batchMode) {
      ++g.stats.useful;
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

    float bandit = q + C_PUCT * childNode->policyEval * sqrtf(nodeVisits) /
                           (1.0f + *childStats.visitCount);

    if (bandit > bestScore || (bandit == bestScore && selected &&
                               childNode->moveOrder < selected->moveOrder)) {
      bestScore = bandit;
      bestQ = q;
      selected = childNode;
    }
  }

  if (selected == nullptr) {
    // Either the node has no children, or every bandit score was NaN.
    std::ostringstream msg;
    msg << "batchPUCT: no move can be selected at " << node->position.fen()
        << " (children=" << node->children.size() << ", visits=" << nodeVisits
        << ", mean=" << fpu << ", valueEval=" << node->valueEval
        << ", batchMode=" << batchMode << ")";
    throw std::runtime_error(msg.str());
  }

  float res = batchPUCT(selected, batchMode, g, -bestQ);

  if (res == UNKNOWN) {
    if (batchMode) {
      virtualVisit(node, ownMean, g);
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
    if (root->pendingEval) break; // no other leaf is reachable yet
  }
  return descents;
}

// A speculative evaluation is not a visit until real PUCT reaches it.
// Stop at the first unknown leaf, or after a bounded run of cached/terminal
// descents. In the latter case there is no request to schedule.
static bool replay(Node *root, GlobalData &g) {
  for (int i = 0; i < MAX_DESCENTS; i++) {
    if (batchPUCT(root, false, g) == UNKNOWN) return true;
    ++g.stats.backups;
  }
  return false;
}

// Waits for the oldest in-flight wave's evaluations to arrive from the
// central predictor (they may be split across several forward passes),
// attaches them to their nodes, removes them from the pending list, then
// folds the results into the real tree statistics. Only the oldest `n` of
// `g.requests` is consumed, leaving later waves attached for a later call.
bool consumeWave(Node *root, GlobalData &g, size_t n) {
  std::vector<std::shared_ptr<Request>> &requests = g.requests;
  if (n > requests.size()) {
    n = requests.size();
  }
  if (n == 0) return false;

  std::vector<Eval> evals;
  evals.reserve(n);
  for (size_t i = 0; i < n; i++) {
    evals.push_back(requests[i]->future.get());
  }

  for (size_t i = 0; i < n; i++) {
    Node *node = requests[i]->node;

    std::vector<Midnight::Move> moves = createMovelistVec(node->position);
    const float value = evals[i].value.item<float>();
    if (!evals[i].policy.device().is_cpu() || evals[i].policy.numel() != 4672)
      throw std::runtime_error("consume: expected 4672 policy logits on CPU");
    auto policy = evals[i].policy.accessor<float, 1>();

    if (moves.empty() || !std::isfinite(value)) {
      throw std::runtime_error(
          "consume: unusable network output at " + node->position.fen() +
          " (value " + std::to_string(value) + ", " +
          std::to_string(moves.size()) +
          " legal moves). If the weights diverged, check the training loss.");
    }

    std::vector<float> priors(moves.size());
    float maxLogit = -INFINITY;
    for (size_t k = 0; k < moves.size(); k++) {
      priors[k] = policy[policyIndex(node->position, moves[k])];
      maxLogit = std::max(maxLogit, priors[k]);
    }
    float sum = 0.0f;
    for (float &p : priors) {
      if (POLICY_IS_LOGITS) {
        p = std::exp(p - maxLogit);
      }
      sum += p;
    }
    if (!std::isfinite(sum)) {
      throw std::runtime_error("consume: non-finite policy output at " +
                               node->position.fen());
    }

    for (size_t k = 0; k < moves.size(); k++) {
      float prior = sum > 0.0f ? priors[k] / sum : 1.0f / moves.size();

      Midnight::Position newBoard(node->position);
      playMove(newBoard, moves[k]);

      auto *child = new Node(node, {}, newBoard, prior);
      child->moveOrder = static_cast<uint32_t>(k);
      node->children.insert(child);
    }

    node->evaluated = true;
    node->valueEval = value;
    g.pendingHashes.erase(node->position.hash());
    node->pendingEval = false;
  }

  requests.erase(requests.begin(),
                 requests.begin() + static_cast<std::ptrdiff_t>(n));

  return replay(root, g);
}

// Picks the move to play from the root visit counts.
static Node *selectMove(Node *root, float temperature) {
  if (root->children.empty()) {
    return nullptr;
  }

  std::vector<Node *> kids(root->children.begin(), root->children.end());

  std::sort(kids.begin(), kids.end(), [](const Node *a, const Node *b) {
    return a->moveOrder < b->moveOrder;
  });
  uint32_t maxVisits = 0;
  for (Node *child : kids) {
    maxVisits = std::max(maxVisits, child->visitCount);
  }

  if (maxVisits == 0) {
    return *std::max_element(kids.begin(), kids.end(), [](Node *a, Node *b) {
      return a->policyEval < b->policyEval;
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
  return kids[dist(rng)];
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

  for (const Midnight::Move &move : createMovelistVec(root->position)) {
    Midnight::Position next(root->position);
    playMove(next, move);

    for (Node *child : root->children) {
      if (child->position.hash() == next.hash()) {
        sample.policy.push_back(
            {policyIndex(root->position, move),
             static_cast<float>(child->visitCount) / total});
        break;
      }
    }
  }

  return sample;
}

static Node *searchNextMove(Node *root, float temperature, GlobalData &g) {
  auto &requests = g.requests;

  g.stats = {};
  if (g.virtualVisits == 0)
    throw std::invalid_argument("virtualVisits must be positive");
  if (isTerminal(root->position)) {
    return nullptr;
  }

  // Split the move's evaluation budget into several waves so the game keeps
  // running its descents for wave k+1 (through virtual means) while wave k is
  // still on the GPU; the central predictor still aggregates all games into
  // large forward passes, so per-game waves are just request groups.
  const size_t target = g.predictor->maxBatchTarget();
  const size_t depth = (g.batchSize || target == 1) ? 1 : MAX_IN_FLIGHT_WAVES;
  const size_t waveQuota = g.batchSize ? g.batchSize : std::min(
      target, std::max<size_t>(1, static_cast<size_t>(g.simulations) / depth));

  int &evaluations = g.stats.evaluations;
  int virtualDescents = 0;
  std::deque<size_t> waveSizes;

  // On a retained subtree, real PUCT may reach only terminal leaves. No
  // predictor response would ever trigger those backups, so replay first.
  bool needsEval = !root->evaluated || replay(root, g);
  auto consumeOldest = [&] {
    needsEval = consumeWave(root, g, waveSizes.front());
    waveSizes.pop_front();
    if (waveSizes.empty()) virtualDescents = 0;
  };
  while (needsEval && evaluations < g.simulations) {
    g.currBatchNum += 1;
    const size_t remaining = static_cast<size_t>(g.simulations - evaluations);
    const size_t waveCap = std::min(waveQuota, remaining);

    const size_t before = requests.size();
    const int descents = collect(root, g, static_cast<int>(waveCap));
    const size_t n = requests.size() - before;
    if (n == 0) {
      if (waveSizes.empty()) {
        break;  // frontier fully evaluated: macro-tree complete
      }
      // No new leaf was reachable: every path is walled by nodes whose eval
      // is still in flight (e.g. the very first wave is just the root).
      // Attach the oldest wave so descents can pass through it, then retry.
      consumeOldest();
      continue;
    }
    evaluations += static_cast<int>(n);
    ++g.stats.batches;
    if (!waveSizes.empty()) {
      // This collect ran while at least one earlier wave was still in flight:
      // its descents used virtual values, count them against the budget.
      virtualDescents += descents;
    }
    waveSizes.push_back(n);

    while (waveSizes.size() >= depth ||
           virtualDescents >= MAX_VIRTUAL_DESCENTS) {
      consumeOldest();
    }
  }

  // Drain every wave still in flight before returning: the caller prunes and
  // deletes tree nodes right after the move completes, so no request may
  // still reference a node.
  while (!waveSizes.empty()) {
    consumeOldest();
  }

  return selectMove(root, temperature);
}

Node *getNextMove(Node *root, float temperature, GlobalData &g) {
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
    g.pendingHashes.clear();
    throw;
  }
}