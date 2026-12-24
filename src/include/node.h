#pragma once

#include "move_gen.h"
#include <cmath>
#include <set>

// one node in the mcts game tree.
struct Node {
  Node *parent;
  std::set<Node *> children;
  Midnight::Position position;

  float totalValue = 0;
  uint32_t visitCount = 0;

  float batch_totalValue = 0;
  uint32_t batch_visitCount = 0;
  uint32_t batchNum = 0;

  bool evaluated = false;
  bool root = false;

  // Legal move generation order breaks PUCT and visit ties, not addresses.
  uint32_t moveOrder = 0;
  float valueEval = 0;
  float policyEval = 0;
  bool pendingEval = false;

  Node(Node *parent, const std::set<Node *> &children,
       const Midnight::Position &position)
      : parent(parent), children(children), position(position), root(true) {}

  Node(Node *parent, const std::set<Node *> &children,
       const Midnight::Position &position, float policy)
      : parent(parent), children(children), position(position), policyEval(policy) {}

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