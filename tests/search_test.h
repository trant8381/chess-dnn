#pragma once
#include "test_util.h"
#include <bit>

namespace searchtest {
enum class Net { Null, Material, Hash };

inline uint64_t mix(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline float hashValue(uint64_t hash) {
  return static_cast<float>(mix(hash) >> 40) / 8388608.0f - 1.0f;
}

inline float material(const Midnight::Position &p) {
  constexpr int weights[] = {1, 3, 3, 5, 9};
  int score = 0;
  for (int i = 0; i < 5; ++i)
    score += weights[i] *
             (std::popcount(p.pieces[i]) - std::popcount(p.pieces[8 + i]));
  return std::tanh((p.turn() == Midnight::WHITE ? score : -score) / 10.0f);
}

// No network or random state. Only legal policy logits are read by PUCT.
inline Eval evaluate(Node *node, Net net) {
  auto &p = node->position;
  float value = 0;
  auto logits = torch::zeros({4672}, torch::kFloat32);
  if (net == Net::Material)
    value = material(p);
  if (net == Net::Hash) {
    value = hashValue(p.hash());
    for (auto move : createMovelistVec(p)) {
      const int i = policyIndex(p, move);
      logits.data_ptr<float>()[i] = 2 * hashValue(p.hash() + i + 1);
    }
  }
  return Eval(torch::scalar_tensor(value, torch::kFloat32), std::move(logits));
}

struct Stub : Evaluator {
  explicit Stub(Net net = Net::Hash) : net(net) {}
  std::shared_ptr<Request> enqueue(Node *node) override {
    auto request = std::make_shared<Request>(node);
    request->promise.set_value(evaluate(node, net));
    return request;
  }
  size_t maxBatchTarget() const override { return 64; }
  Net net;
};

// Count visited positions, not unvisited legal children or speculative leaves.
inline size_t visited(const Node *node) {
  if (!node->visitCount)
    return 0;
  size_t count = 1;
  for (auto *child : node->children)
    count += visited(child);
  return count;
}

inline Midnight::Position after(Midnight::Position board, Midnight::Move move) {
  if (board.turn() == Midnight::WHITE)
    board.play<Midnight::WHITE>(move);
  else
    board.play<Midnight::BLACK>(move);
  return board;
}
} // namespace searchtest
