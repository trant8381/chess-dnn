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
      check(indices.insert(index).second,
            "legal moves in one position have distinct policy indices");
    }
  }
}

void testMakeSample() {
  Midnight::Position position{Midnight::START_FEN};
  Node root(nullptr, {}, position);

  const auto moves = createMovelistVec(position);
  check(moves.size() >= 2, "sample fixture has at least two legal moves");
  if (moves.size() < 2) {
    return;
  }

  std::unordered_map<int, float> expected;
  const std::uint32_t visits[] = {2, 3};
  for (std::size_t i = 0; i < 2; ++i) {
    auto next = position;
    playMove(next, moves[i]);
    Node *child = addChild(root, next);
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
        "sample policy contains exactly the visited root children");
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
      legal = legal || selected->position.hash() == hash;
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
        legal = legal || child->position.hash() == hash;
      }
      check(legal, "every expanded child represents a legal move");
      check(expanded.insert(child->position.hash()).second,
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

} // namespace

int main() {
  testPolicyIndex();
  testMakeSample();
  testSearch();

  if (failures != 0) {
    std::cerr << failures << " test(s) failed\n";
    return 1;
  }
  std::cout << "All blind search tests passed\n";
  return 0;
}
