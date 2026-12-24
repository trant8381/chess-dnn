#include "create_state.h"
#include "mcts.h"

#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string &message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

void playMove(Midnight::Position &position, Midnight::Move move) {
  if (position.turn() == Midnight::WHITE) {
    position.play<Midnight::WHITE>(move);
  } else {
    position.play<Midnight::BLACK>(move);
  }
}

Node *addChild(Node &parent, const Midnight::Position &position) {
  auto *child = new Node(&parent, {}, position);
  parent.children.insert(child);
  return child;
}

std::vector<std::uint64_t> resultingHashes(const Midnight::Position &position) {
  std::vector<std::uint64_t> hashes;
  for (const auto &move : createMovelistVec(position)) {
    auto next = position;
    playMove(next, move);
    hashes.push_back(next.hash());
  }
  return hashes;
}

void testPolicyIndex() {
  for (const std::string &fen :
       {std::string(Midnight::START_FEN),
        std::string("4k3/8/8/8/8/8/2p5/1R1NK3 b - - 0 1"),
        std::string("1r1nk3/2P5/8/8/8/8/8/4K3 w - - 0 1")}) {
    Midnight::Position position(fen);
    const auto moves = createMovelistVec(position);
    check(!moves.empty(), "fixture has legal moves");
    std::unordered_set<int> indices;
    for (const auto &move : moves) {
      const int index = policyIndex(position, move);
      check(index >= 0 && index < 4672, "policyIndex is in [0, 4672)");
      const int src = position.turn() == Midnight::BLACK
                          ? (7 - move.from() / 8) * 8 + move.from() % 8
                          : move.from();
      check(index / 73 == src, "policy index belongs to the canonical source square");
      check(indices.insert(index).second,
            "legal moves in one position have distinct policy indices");
    }
  }
}

void testMirroredPolicy() {
  // Swapping colors and ranks preserves all policy indices. These positions
  // exercise capture promotions, asymmetric castling, and en passant.
  bool underpromotion = false, shortCastle = false, longCastle = false, enPassant = false;
  for (const auto &[blackFen, whiteFen] : {
           std::pair{"4k3/8/8/8/8/8/2p5/1R1NK3 b - - 0 1",
                     "1r1nk3/2P5/8/8/8/8/8/4K3 w - - 0 1"},
           std::pair{"r3k2r/8/8/8/3pP3/8/8/R3K2R b Kq e3 0 1",
                     "r3k2r/8/8/3Pp3/8/8/8/R3K2R w Qk e6 0 1"},
           std::pair{"r3k2r/8/8/8/8/8/8/R3K2R b Qk - 0 1",
                     "r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1"},
           std::pair{"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
                     Midnight::START_FEN.c_str()}}) {
    const Midnight::Position black(blackFen), white(whiteFen);
    auto blackMoves = createMovelistVec(black);
    auto whiteMoves = createMovelistVec(white);
    check(blackMoves.size() == whiteMoves.size(), "mirrored legal-move counts agree");
    Node blackRoot(nullptr, {}, black);
    std::unordered_map<int, uint32_t> expected;
    uint32_t total = 0;
    for (size_t i = 0; i < blackMoves.size(); ++i) {
      const auto move = blackMoves[i];
      underpromotion |= move.type() == (Midnight::PR_ROOK | Midnight::CAPTURE_TYPE);
      shortCastle |= move.type() == Midnight::OO;
      longCastle |= move.type() == Midnight::OOO;
      enPassant |= move.type() == Midnight::ENPASSANT;
      const auto flipSquare = [](int sq) { return (7 - sq / 8) * 8 + sq % 8; };
      auto mirrored = std::find_if(whiteMoves.begin(), whiteMoves.end(), [&](auto whiteMove) {
        return whiteMove.from() == flipSquare(move.from()) &&
               whiteMove.to() == flipSquare(move.to()) && whiteMove.type() == move.type();
      });
      check(mirrored != whiteMoves.end(), "black move has a mirrored legal white move");
      if (mirrored == whiteMoves.end()) continue;
      const int index = policyIndex(white, *mirrored);
      check(policyIndex(black, move) == index, "mirrored moves share a policy index");
      auto *child = new Node(&blackRoot, move, 0);
      blackRoot.children.insert(child);
      child->visitCount = i;
      total += child->visitCount;
      expected.emplace(index, child->visitCount);
    }
    const auto sample = makeSample(&blackRoot);
    check(sample.policy.size() == whiteMoves.size(), "black replay covers all mirrored moves");
    for (const auto &[index, share] : sample.policy) {
      auto it = expected.find(index);
      check(it != expected.end() && std::abs(share - float(it->second) / total) < 1e-6f,
            "black replay stores the visit share at the canonical index");
    }
  }
  check(underpromotion && shortCastle && longCastle && enPassant,
        "mirrored fixtures generated all three special-move types");
}

void testMakeSample() {
  Midnight::Position position{Midnight::START_FEN};
  Node root(nullptr, {}, position);

  const auto moves = createMovelistVec(position);
  check(moves.size() >= 3, "sample fixture has at least three legal moves");
  if (moves.size() < 3) {
    return;
  }

  std::unordered_map<int, float> expected;
  const std::uint32_t visits[] = {2, 3, 0};
  for (std::size_t i = 0; i < 3; ++i) {
    auto next = position;
    playMove(next, moves[i]);
    Node *child = i == 0 ? new Node(&root, moves[i], 0.0f)
                         : addChild(root, next);
    if (i == 0) {
      root.children.insert(child);
      check(child->board().fen() == next.fen(),
            "deferred child materializes the exact played board");
    }
    child->visitCount = visits[i];
    expected.emplace(policyIndex(position, moves[i]),
                     static_cast<float>(visits[i]) / 5.0f);
  }

  const Sample sample = makeSample(&root);
  const auto oracle = createState(&root, torch::Device(torch::kCPU));
  const auto replayInput = expandFeatures(sample.input, torch::kCPU);
  check(replayInput.device().is_cpu(), "sample input is on CPU");
  check(replayInput.sizes() == torch::IntArrayRef({63, 8, 8}),
        "sample input has shape 63x8x8");
  check(torch::equal(replayInput, oracle),
        "sample input agrees with createState for the root");

  check(sample.policy.size() == expected.size(),
        "sample policy contains all expanded root children, even those with zero visits");
  std::unordered_set<int> seen;
  for (const auto &[index, probability] : sample.policy) {
    const auto it = expected.find(index);
    check(it != expected.end(), "sample policy index matches a fixture move");
    if (it != expected.end()) {
      check(std::abs(probability - it->second) < 1e-6f,
            "sample policy probability is the normalized visit share");
    }
    check(seen.insert(index).second, "sample policy has no duplicate indices");
  }

  Node unvisitedRoot(nullptr, {}, position);
  auto next = position;
  playMove(next, moves[0]);
  addChild(unvisitedRoot, next);
  const Sample unvisitedSample = makeSample(&unvisitedRoot);
  check(unvisitedSample.policy.empty(),
        "sample policy is empty when all root-child visits are zero");
}

void testSearch() {
  Predictor predictor{torch::Device(torch::kCPU)};
  GlobalData data(torch::Device(torch::kCPU), &predictor);

  Midnight::Position position{Midnight::START_FEN};
  const auto expected = resultingHashes(position);
  Node root(nullptr, {}, position);

  data.simulations = 16;
  Node *selected = getNextMove(&root, 0.0f, data);

  check(selected != nullptr, "search returns a child for a nonterminal root");
  check(root.children.size() == expected.size(),
        "search expands all legal root children");
  if (selected != nullptr) {
    check(selected->parent == &root, "selected search child links to its root");
    bool legal = false;
    for (const auto hash : expected) {
      legal = legal || selected->board().hash() == hash;
    }
    check(legal, "search returns a child representing a legal move");
  }
  std::unordered_set<std::uint64_t> expanded;
  float priorSum = 0.0f;
  for (const Node *child : root.children) {
    check(child != nullptr && child->parent == &root,
          "expanded children have valid parent links");
    if (child != nullptr) {
      bool legal = false;
      for (const auto hash : expected) {
        legal = legal || child->board().hash() == hash;
      }
      check(legal, "every expanded child represents a legal move");
      check(expanded.insert(child->board().hash()).second,
            "each legal child is expanded only once");
      check(std::isfinite(child->policyEval) && child->policyEval >= 0.0f,
            "each legal child has a valid prior");
      priorSum += child->policyEval;
      if (selected != nullptr) {
        check(child->visitCount <= selected->visitCount,
              "temperature zero selects a maximum-visit child");
      }
    }
  }
  check(std::abs(priorSum - 1.0f) < 1e-5f, "legal priors sum to one");
  check(data.requests.empty(), "search returns with no outstanding requests");

  Midnight::Position terminal("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1");
  Node terminalRoot(nullptr, {}, terminal);
  data.requests.clear();
  const auto terminalResult = getNextMove(&terminalRoot, 0.0f, data);
  check(terminalResult == nullptr,
        "search returns nullptr for a terminal root");
  check(terminalRoot.children.empty(), "terminal root is not expanded");
  check(data.requests.empty(),
        "terminal search returns with no outstanding requests");
}

void testRootNoise() {
  Predictor predictor{torch::Device(torch::kCPU)};
  GlobalData data(torch::Device(torch::kCPU), &predictor);
  std::mt19937_64 rng(17);
  data.rootNoise = true;
  data.gameRng = &rng;
  data.simulations = 1;
  Node root(nullptr, {}, Midnight::Position(Midnight::START_FEN));
  auto *selected = getNextMove(&root, 0, data);
  check(selected != nullptr, "noise on initial expansion still yields a move");
  std::unordered_map<Node *, std::pair<float, float>> priors;
  auto verify = [&] {
    double sum = 0;
    for (Node *child : root.children) {
      sum += child->noisyRootPrior;
      check(child->noisyRootPrior >= (1 - DIRICHLET_EPSILON) * child->policyEval - 1e-7,
            "root noise is mixed, not substituted for the network prior");
    }
    check(std::abs(sum - 1) < 1e-6, "noisy priors sum to one");
  };
  verify();
  for (Node *child : root.children)
    priors.emplace(child, std::pair{child->policyEval, child->noisyRootPrior});
  getNextMove(&root, 0, data);
  verify();
  bool changed = false;
  for (Node *child : root.children) {
    check(child->policyEval == priors.at(child).first, "base network prior is not mutated");
    changed |= child->noisyRootPrior != priors.at(child).second;
    for (Node *grandchild : child->children)
      check(grandchild->noisyRootPrior == 0, "noise is not used at interior nodes");
  }
  check(changed, "retained root gets a fresh noise draw");
  for (auto *child : root.children) child->terminalEval = 0;
  const auto before = root.visitCount;
  getNextMove(&root, 0, data);
  check(data.lastEvaluations == 0 && root.visitCount > before,
        "exhausted retained root records real visits without network requests");
}

} // namespace

int main() {
  testPolicyIndex();
  testMirroredPolicy();
  testMakeSample();
  testSearch();
  testRootNoise();

  if (failures != 0) {
    std::cerr << failures << " test(s) failed\n";
    return 1;
  }
  std::cout << "All blind search tests passed\n";
  return 0;
}
