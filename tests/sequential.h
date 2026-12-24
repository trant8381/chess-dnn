#pragma once
#include "search_test.h"

namespace searchtest {
// Independent PUCT: no batch tree, pending set, replay, or production
// selection/backup code. Node is used only for the evaluator's input history.
struct Sequential {
  Node input;
  float prior;
  float sum = 0;
  uint32_t n = 0;
  std::vector<std::unique_ptr<Sequential>> moves;

  Sequential(Node *parent, const Midnight::Position &p, float prior = 1)
      : input(parent, {}, p), prior(prior) {}

  float expand(Evaluator &eval) {
    auto &board = input.position;
    auto result = eval.enqueue(&input)->future.get();
    auto legal = createMovelistVec(board);
    std::vector<float> weights;
    auto policy = result.policy.accessor<float, 1>();
    for (auto move : legal)
      weights.push_back(policy[policyIndex(board, move)]);
    const float peak = *std::max_element(weights.begin(), weights.end());
    float total = 0;
    for (auto &w : weights) {
      w = std::exp(w - peak);
      total += w;
    }
    for (size_t i = 0; i < legal.size(); ++i)
      moves.push_back(std::make_unique<Sequential>(
          &input, after(board, legal[i]), weights[i] / total));
    return result.value.item<float>();
  }

  Sequential *select() const {
    Sequential *best = nullptr;
    float high = -INFINITY;
    for (auto &child : moves) {
      const float q = child->n ? -child->sum / child->n : sum / n;
      const float score =
          q + C_PUCT * child->prior * std::sqrt(float(n)) / (1.0f + child->n);
      if (score > high) {
        best = child.get();
        high = score;
      }
    }
    return best;
  }

  SearchStats run(Evaluator &eval, int budget) {
    SearchStats stats;
    std::vector<Sequential *> path;
    // Budget counts calls, not terminal positions. As in real-tree replay,
    // bound work between network calls even when only mates/draws are chosen.
    int sinceEval = 0;
    while (sinceEval < MAX_DESCENTS) {
      path.clear();
      Sequential *leaf = this;
      while (!leaf->moves.empty()) {
        path.push_back(leaf);
        leaf = leaf->select();
      }
      path.push_back(leaf);
      float value;
      if (isTerminal(leaf->input.position)) {
        value = terminalValue(leaf->input.position);
      } else {
        if (stats.evaluations == budget)
          break;
        value = leaf->expand(eval);
        ++stats.evaluations;
        sinceEval = 0;
      }
      for (auto it = path.rbegin(); it != path.rend(); ++it) {
        (*it)->sum += value;
        ++(*it)->n;
        value = -value;
      }
      ++stats.backups;
      ++sinceEval;
    }
    stats.batches = stats.useful = stats.evaluations;
    return stats;
  }

  const Sequential &best() const {
    auto top = std::max_element(moves.begin(), moves.end(),
                                [](auto &a, auto &b) { return a->n < b->n; });
    if ((*top)->n)
      return **top;
    return **std::max_element(moves.begin(), moves.end(), [](auto &a, auto &b) {
      return a->prior < b->prior;
    });
  }

  size_t visited() const {
    size_t count = n != 0;
    for (auto &child : moves)
      count += child->visited();
    return count;
  }
};
} // namespace searchtest
