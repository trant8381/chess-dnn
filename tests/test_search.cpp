#include "mcts_internal.h"
#include "sequential.h"
#include <barrier>
#include <iostream>
#include <random>
#include <unordered_set>

namespace {
using namespace searchtest;
using Midnight::Position;
const Position start(Midnight::START_FEN);

Position play(const Position &board, const std::string &text) {
  for (auto move : createMovelistVec(board))
    if (testutil::uci(move) == text)
      return after(board, move);
  throw std::logic_error("illegal fixture move: " + text);
}

Node *add(Node &parent, const std::string &uci) {
  auto *child = new Node(&parent, {}, play(parent.position, uci), 1.0f);
  child->moveOrder = parent.children.size();
  parent.children.insert(child);
  return child;
}

void seed(Node &node, float value) {
  node.evaluated = true;
  node.valueEval = value;
}

void handTree() {
  // Fool's mate from Black's first move. Force a single path, recording
  // one real expansion at each depth, then the terminal backup.
  Node root(nullptr, {}, play(start, "f2f3"));
  Node *white = add(root, "e7e5");
  Node *black = add(*white, "g2g4");
  Node *mate = add(*black, "d8h4");
  REQUIRE(isTerminal(mate->position));
  REQUIRE_EQ(terminalValue(mate->position), -1.0f);
  GlobalData g(torch::kCPU, nullptr);
  seed(root, 0.25f);
  seed(*white, 0.5f);
  seed(*black, -0.125f);
  for (float value : {0.25f, -0.5f, -0.125f, 1.0f})
    REQUIRE_EQ(batchPUCT(&root, false, g), value);
  REQUIRE_EQ(mate->totalValue, -1.0f);
  REQUIRE_EQ(black->totalValue, 0.875f);
  REQUIRE_EQ(white->totalValue, -0.375f);
  REQUIRE_EQ(root.visitCount, 4u);
  REQUIRE_EQ(root.totalValue / root.visitCount,
             (0.25f - 0.5f - 0.125f + 1) / 4);
}

// On a re-rooted tree, all moves can end the game without any inference.
// The search must still do real backups rather than falling back to priors.
void cachedTerminalFrontier() {
  Stub eval;
  GlobalData g(torch::kCPU, &eval);
  Node root(nullptr, {}, Position("7k/5Q2/5K2/8/8/8/8/8 w - - 99 1"));
  seed(root, 0);
  root.visitCount = 1;
  auto *draw = add(root, "f7e7");
  auto *win = add(root, "f7g7");
  draw->policyEval = 0.6f;
  win->policyEval = 0.4f;
  REQUIRE_EQ(terminalValue(draw->position), 0);
  REQUIRE_EQ(terminalValue(win->position), -1);
  REQUIRE_EQ(getNextMove(&root, 0, g), win);
  REQUIRE_EQ(g.stats.evaluations, 0);
  REQUIRE_EQ(root.visitCount, 1 + draw->visitCount + win->visitCount);
  REQUIRE_EQ(root.visitCount, 1 + uint32_t(g.stats.backups));
}

void virtualPath() {
  for (unsigned vl : {1, 2, 3}) {
    Stub stub;
    GlobalData g(torch::kCPU, &stub);
    g.virtualVisits = vl;
    Node root(nullptr, {}, start);
    auto *one = add(root, "e2e4");
    auto *two = add(*one, "e7e5");
    auto *fresh = add(*two, "g1f3");
    seed(root, 0.3f);
    seed(*one, -0.6f);
    seed(*two, -0.23f);
    for (int i = 0; i < 3; ++i)
      batchPUCT(&root, false, g);
    ++g.currBatchNum;
    for (unsigned repeat : {1, 2}) {
      REQUIRE_EQ(batchPUCT(&root, true, g), UNKNOWN);
      REQUIRE_EQ(g.requests.size(), 1u);
      unsigned n = 3;
      for (auto *node : {&root, one, two, fresh}) {
        REQUIRE_EQ(node->visitCount, n);
        REQUIRE_EQ(node->batch_visitCount, n + repeat * vl);
        const float q = node->batch_totalValue / node->batch_visitCount;
        // For N=0 use the parent's FPU in the child's perspective.
        float expected = n ? node->totalValue / n : -two->valueEval;
        REQUIRE(std::isfinite(q));
        REQUIRE(std::abs(q - expected) <=
                std::numeric_limits<float>::epsilon());
        if (n)
          --n;
      }
    }
    consumeWave(&root, g, 1);
    REQUIRE_EQ(root.visitCount, 4u);
    REQUIRE_EQ(fresh->visitCount, 1u);
  }
}

// Independently count real leaf backups. Every nonterminal expansion
// contributes one visit, but a terminal can be backed up many times.
uint32_t verify(Node &node) {
  REQUIRE(!node.pendingEval);
  REQUIRE(std::isfinite(node.valueEval) && std::isfinite(node.policyEval));
  REQUIRE(std::isfinite(node.totalValue) &&
          std::isfinite(node.batch_totalValue));
  REQUIRE(std::abs(node.totalValue) <= node.visitCount);
  if (node.evaluated)
    REQUIRE_EQ(node.valueEval, hashValue(node.position.hash()));
  if (node.visitCount && !node.evaluated) {
    REQUIRE(isTerminal(node.position));
    REQUIRE_EQ(node.totalValue, terminalValue(node.position) * node.visitCount);
    return node.visitCount;
  }
  uint32_t real = node.visitCount != 0;
  for (auto *child : node.children)
    real += verify(*child);
  REQUIRE_EQ(node.visitCount, real);
  return real;
}

struct Deferred : Stub {
  std::shared_ptr<Request> enqueue(Node *node) override {
    return std::make_shared<Request>(node);
  }
};

void waves() {
  Deferred eval;
  std::mt19937 rng(42);
  bool shuffled = false;
  for (const Position &p :
       {start, Position("7k/5Q2/5K2/8/8/8/8/8 w - - 0 1")}) {
    GlobalData g(torch::kCPU, &eval);
    Node root(nullptr, {}, p);
    for (int i = 0; i < 6; ++i) {
      ++g.currBatchNum;
      auto before = root.visitCount;
      collect(&root, g, 16);
      REQUIRE_EQ(root.visitCount, before);
      if (g.requests.empty())
        break;
      auto order = g.requests;
      std::shuffle(order.begin(), order.end(), rng);
      shuffled |= order != g.requests;
      std::unordered_set<uint64_t> hashes;
      for (auto &req : order) {
        REQUIRE(!isTerminal(req->node->position));
        REQUIRE(hashes.insert(req->node->position.hash()).second);
        req->promise.set_value(evaluate(req->node, Net::Hash));
      }
      consumeWave(&root, g, order.size());
      REQUIRE(g.requests.empty() && g.pendingHashes.empty());
      for (auto &req : order)
        REQUIRE(req->node->evaluated);
      REQUIRE_EQ(verify(root), uint32_t(g.stats.backups));
    }
    REQUIRE(root.visitCount);
  }
  REQUIRE(shuffled);
}

void transposition() {
  Stub eval;
  GlobalData g(torch::kCPU, &eval);
  Node root(nullptr, {}, start);
  std::vector<Node *> leaves;
  for (bool kingSide : {true, false}) {
    auto *a = add(root, kingSide ? "g1f3" : "b1c3");
    auto *b = add(*a, "g8f6");
    leaves.push_back(add(*b, kingSide ? "b1c3" : "g1f3"));
    for (auto *n : {&root, a, b}) {
      seed(*n, 0);
      n->visitCount = 1;
    }
  }
  REQUIRE_EQ(leaves[0]->position.hash(), leaves[1]->position.hash());
  ++g.currBatchNum;
  for (int i = 0; i < 2; ++i)
    batchPUCT(&root, true, g);
  for (auto *leaf : leaves)
    REQUIRE_EQ(leaf->batch_visitCount, VL);
  REQUIRE_EQ(g.requests.size(), 1u);
  consumeWave(&root, g, 1);
  REQUIRE(leaves[0]->evaluated != leaves[1]->evaluated);
}

// Only the model forward is replaced. Queueing, batching, splitting rows
// and resolving futures all run in the production predictor.
std::atomic<bool> mixedGames = false;
Eval hashBatch(const std::vector<Node *> &nodes) {
  std::vector<torch::Tensor> values, policies;
  Node *first = nullptr;
  for (auto *node : nodes) {
    Node *root = node;
    while (root->parent)
      root = root->parent;
    if (!first)
      first = root;
    if (root != first)
      mixedGames = true;
    auto result = evaluate(node, Net::Hash);
    values.push_back(result.value);
    policies.push_back(result.policy);
  }
  return Eval(torch::stack(values), torch::stack(policies));
}

void identical(const Node &a, const Node &b) {
  REQUIRE_EQ(a.position.fen(), b.position.fen());
  REQUIRE_EQ(a.visitCount, b.visitCount);
  REQUIRE_EQ(a.totalValue, b.totalValue);
  REQUIRE_EQ(a.evaluated, b.evaluated);
  REQUIRE_EQ(a.valueEval, b.valueEval);
  REQUIRE_EQ(a.policyEval, b.policyEval);
  REQUIRE_EQ(a.children.size(), b.children.size());
  for (auto *x : a.children) {
    auto it = std::find_if(b.children.begin(), b.children.end(), [&](Node *y) {
      return y->moveOrder == x->moveOrder;
    });
    REQUIRE(it != b.children.end());
    identical(*x, **it);
  }
}

std::vector<Position> positions() {
  std::vector<Position> result;
  std::mt19937 rng(2026);
  Position p = start;
  while (result.size() < 101) {
    result.push_back(p);
    auto moves = createMovelistVec(p);
    p = after(p, moves[rng() % moves.size()]);
    if (isTerminal(p) || result.size() % 25 == 0) {
      auto first = createMovelistVec(start);
      p = after(start, first[result.size() / 25]);
    }
  }
  return result;
}

void oneEvaluation() {
  Stub eval;
  Sequential ref(nullptr, start);
  ref.run(eval, 1);
  Node root(nullptr, {}, start);
  GlobalData g(torch::kCPU, &eval);
  g.simulations = 1;
  g.batchSize = 1;
  auto *choice = getNextMove(&root, 0, g);
  REQUIRE(choice && !choice->visitCount);
  REQUIRE_EQ(choice->position.hash(), ref.best().input.position.hash());
  for (auto *child : root.children)
    REQUIRE(choice->policyEval >= child->policyEval);
}

void malformedBatch() {
  Predictor bad(4, [](const std::vector<Node *> &) {
    return Eval(torch::zeros({1}), torch::zeros({0, 4672}));
  });
  GlobalData g(torch::kCPU, &bad);
  Node root(nullptr, {}, start);
  bool rejected = false;
  try {
    getNextMove(&root, 0, g);
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  REQUIRE(rejected && g.requests.empty() && g.pendingHashes.empty());
  REQUIRE(!root.pendingEval && !root.evaluated && !root.visitCount);
}

void automaticBatchOne() {
  struct Serial : Stub {
    size_t maxBatchTarget() const override { return 1; }
    std::shared_ptr<Request> enqueue(Node *node) override {
      if (last)
        REQUIRE(!last->pendingEval);
      last = node;
      return Stub::enqueue(node);
    }
    Node *last = nullptr;
  } eval;
  Node tree(nullptr, {}, start);
  GlobalData g(torch::kCPU, &eval);
  g.simulations = 64;
  REQUIRE(getNextMove(&tree, 0, g));
  REQUIRE_EQ(g.stats.batches, 64);
  REQUIRE_EQ(g.stats.useful, 64);
}

void concurrent(const std::vector<Position> &boards) {
  auto playOne = [](Node &root, Evaluator &eval) {
    GlobalData g(torch::kCPU, &eval);
    g.simulations = 48; // exercise automatic multi-wave pipelining
    auto *move = getNextMove(&root, 0, g);
    REQUIRE(move && g.requests.empty() && g.pendingHashes.empty());
    REQUIRE_EQ(verify(root), uint32_t(g.stats.backups));
    return move->position.hash();
  };
  Predictor shared(16, hashBatch);
  Node baseline(nullptr, {}, boards.front());
  auto expected = playOne(baseline, shared);
  std::barrier ready(boards.size());
  std::vector<std::jthread> games;
  for (size_t i = 0; i < boards.size(); ++i) {
    games.emplace_back([&, i] {
      Node tree(nullptr, {}, boards[i]);
      ready.arrive_and_wait();
      auto choice = playOne(tree, shared);
      if (i == 0) {
        REQUIRE_EQ(choice, expected);
        identical(tree, baseline);
      }
    });
  }
  games.clear(); // join before reading the final predictor statistics
  REQUIRE(mixedGames.load());
}

struct Counts {
  std::vector<uint32_t> visits;
  uint64_t chosen;
  uint32_t total;
};

struct Comparison {
  int same = 0, batches = 0, useful = 0;
  double tv = 0;
  size_t visited = 0;
};

void compare(const std::vector<Position> &boards, bool sweep) {
  constexpr int count = 50, budget = 96;
  Stub eval;
  std::vector<Counts> reference;
  std::unordered_set<uint64_t> seen;
  for (int i = 0; i < count; ++i) {
    REQUIRE(seen.insert(boards[i].hash()).second);
    Sequential ref(nullptr, boards[i]);
    ref.run(eval, budget);
    Counts expected{{}, ref.best().input.position.hash(), ref.n - 1};
    for (auto &child : ref.moves)
      expected.visits.push_back(child->n);
    reference.push_back(std::move(expected));
  }

  for (int batch : {1, 2, 4, 8, 16, 32}) {
    if (batch != 1 && !sweep)
      break;
    const std::vector<uint32_t> penalties =
        batch == 1 ? std::vector<uint32_t>{VL} : std::vector<uint32_t>{1, 2, 3};
    for (auto vl : penalties) {
      for (bool loss : {false, true}) {
        if (batch == 1 && loss)
          continue;
        Comparison metrics;
        for (int i = 0; i < count; ++i) {
          const auto &expected = reference[i];
          Node root(nullptr, {}, boards[i]);
          GlobalData g(torch::kCPU, &eval);
          g.simulations = budget;
          g.batchSize = batch;
          g.virtualVisits = vl;
          g.virtualLoss = loss;
          auto *choice = getNextMove(&root, 0, g);
          REQUIRE(choice && root.visitCount > 1);
          REQUIRE_EQ(verify(root), uint32_t(g.stats.backups));
          REQUIRE_EQ(root.children.size(), expected.visits.size());
          REQUIRE(g.stats.useful <= g.stats.evaluations);
          REQUIRE(g.stats.evaluations <= budget);
          REQUIRE(g.stats.evaluations <= batch * g.stats.batches);
          metrics.same += choice->position.hash() == expected.chosen;
          metrics.batches += g.stats.batches;
          metrics.useful += g.stats.useful;
          for (auto *child : root.children) {
            auto want = expected.visits.at(child->moveOrder);
            if (batch == 1)
              REQUIRE_EQ(child->visitCount, want);
            metrics.tv += 0.5 * std::abs(double(want) / expected.total -
                                         double(child->visitCount) /
                                             (root.visitCount - 1));
          }
          metrics.visited += visited(&root);
        }
        if (batch == 1) {
          REQUIRE_EQ(metrics.same, count);
          REQUIRE_EQ(metrics.tv, 0);
        }
        std::cout << "batch=" << batch << " vl=" << vl
                  << (loss ? " loss" : " mean") << " same=" << metrics.same
                  << '/' << count << " TV=" << metrics.tv / count
                  << " visited=" << double(metrics.visited) / count
                  << " useful/batch="
                  << double(metrics.useful) / metrics.batches << std::endl;
      }
    }
  }
}
} // namespace

int main(int argc, char **argv) {
  REQUIRE(argc == 1 || (argc == 2 && std::string(argv[1]) == "--sweep"));
  handTree();
  cachedTerminalFrontier();
  virtualPath();
  waves();
  transposition();
  oneEvaluation();
  malformedBatch();
  automaticBatchOne();
  auto boards = positions();
  concurrent(boards);
  compare(boards, argc == 2);
}
