#pragma once

#include "move_gen.h"
#include <cmath>
#include <optional>
#include <set>

// one node in the mcts game tree.
struct Node {
  Node *parent;
  std::set<Node *> children;
private:
  // Child positions are only needed if the game or search visits that edge.
  mutable std::optional<Midnight::Position> position_;

public:
  const Midnight::Move moveFromParent = Midnight::EMPTY_MOVE;

  const Midnight::Position &board() const {
    if (!position_) {
      position_.emplace(parent->board());
      if (position_->turn() == Midnight::WHITE)
        position_->play<Midnight::WHITE>(moveFromParent);
      else
        position_->play<Midnight::BLACK>(moveFromParent);
    }
    return *position_;
  }

  float totalValue = 0;
  uint32_t visitCount = 0;

  float batch_totalValue = 0;
  uint32_t batch_visitCount = 0;
  uint32_t batchNum = 0;

  bool initialized = false;
  bool root = false;

  float valueEval = INFINITY;
  float policyEval = 0;
  float noisyRootPrior = 0;  // does not change the underlying network prior
  bool pendingEval = false;
  // A search node's position is immutable. NaN means terminal status has not
  // been checked; infinity means nonterminal; finite values are exact results.
  float terminalEval = NAN;

  Node(Node *parent, const std::set<Node *> &children,
       const Midnight::Position &position)
      : parent(parent), children(children), position_(position), root(true) {}

  Node(Node *parent, Midnight::Move move, float policy)
      : parent(parent), moveFromParent(move), policyEval(policy) {}

  void reinitializeBatch() {
    batch_totalValue = totalValue;
    batch_visitCount = visitCount;
  }

  void pruneExcept(Node *selected) {
    for (auto it = children.begin(); it != children.end();) {
      if (*it == selected) {
        ++it;
      } else {
        Node *discarded = *it;
        it = children.erase(it);
        delete discarded;
      }
    }
  }

  ~Node() {
    for (Node *node : children) {
      delete node;
    }
  }
};