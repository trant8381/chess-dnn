// End-to-end MCTS search through the shared Predictor: legal selections,
// real visit statistics, temperature modes, terminal handling, and a short
// pruned self-play progression. Runs on CPU and GPU (argv: cpu / gpu).
#include "test_util.h"
#include <algorithm>

static bool isOneLegalMove(const Midnight::Position &rootPos,
                           const Midnight::Position &childPos) {
  std::vector<Midnight::Move> legal = createMovelistVec(rootPos);
  for (const Midnight::Move &mv : legal) {
    Midnight::Position copy = rootPos;
    if (copy.turn() == Midnight::WHITE) {
      copy.play<Midnight::WHITE>(mv);
    } else {
      copy.play<Midnight::BLACK>(mv);
    }
    if (copy.fen() == childPos.fen()) return true;
  }
  return false;
}

// Run the real encoder, predictor (including compact policy gathering), and
// search. The small deterministic network reads pawns on canonical e2/e7;
// none of the expected values or policy slots use the code under test.
static void testSideToMoveEvaluation(Predictor &predictor) {
  constexpr int e2 = 12, e7 = 52, g6 = 46;
  constexpr int forwardOne = 21, forwardTwo = 22, backwardTwo = 43;
  constexpr int e2e4 = e2 * 73 + forwardTwo;
  DNN model;
  {
    torch::NoGradGuard guard;
    for (auto &p : model->parameters()) p.zero_();
    auto params = model->named_parameters();
    // Combine the current own/opponent pawn planes. The tower is an identity.
    params["conv.conv.weight"][0][0][1][1].fill_(1);
    params["conv.conv.weight"][0][6][1][1].fill_(1);
    params["conv.batchNorm.weight"][0].fill_(1);
    params["valueHead.conv.conv.weight"][0][0][0][0].fill_(1);
    params["valueHead.conv.batchNorm.weight"][0].fill_(1);
    params["valueHead.fc1.weight"][0][e2].fill_(0.2f);
    params["valueHead.fc1.weight"][0][e7].fill_(0.4f);
    params["valueHead.fc1.bias"][0].fill_(0.1f);
    params["valueHead.fc2.weight"][0][0].fill_(1);

    auto &logits = params["policyHead.fc.bias"];
    logits.fill_(-8);
    logits[e2 * 73 + forwardOne].fill_(0);
    logits[e2e4].fill_(16);
    logits[g6 * 73 + forwardOne].fill_(16); // Qg7# in the mate fixture.
    logits[e7 * 73 + backwardTwo].fill_(25); // Illegal in the canonical fixtures.
  }
  predictor.publishWeights(model);

  // Two eval-mode BNs with default running variance 1 and eps 1e-5.
  const auto value = [](float pawnTerm) {
    return std::tanh(0.1f + pawnTerm / 1.00001f);
  };
  const float v0 = value(0.6f), v1 = value(0.2f), v2 = value(0);
  const auto near = [](float actual, float expected) {
    REQUIRE(std::abs(actual - expected) < 2e-4f);
  };
  const auto mostVisited = [](const Node &node) {
    return *std::max_element(node.children.begin(), node.children.end(),
                             [](const Node *a, const Node *b) {
                               return a->visitCount < b->visitCount;
                             });
  };

  for (bool black : {false, true}) {
    const auto start = black
        ? "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"
        : Midnight::START_FEN.c_str();
    Node root(nullptr, {}, Midnight::Position(start));
    GlobalData g(predictor.device(), &predictor);
    g.simulations = 3;
    auto *child = getNextMove(&root, 0, g);
    REQUIRE(child && testutil::uci(child->moveFromParent) == (black ? "e7e5" : "e2e4"));
    REQUIRE(child->policyEval > 0.999f);
    REQUIRE(!child->children.empty());
    const auto *grandchild = mostVisited(*child);
    REQUIRE(testutil::uci(grandchild->moveFromParent) == (black ? "e2e4" : "e7e5"));
    REQUIRE(grandchild->policyEval > 0.999f);
    REQUIRE_EQ(g.lastEvaluations, 3);
    REQUIRE_EQ(root.visitCount, 3U);
    REQUIRE_EQ(child->visitCount, 2U);
    REQUIRE_EQ(grandchild->visitCount, 1U);
    near(root.valueEval, v0);
    near(child->valueEval, v1);
    near(grandchild->valueEval, v2);
    near(root.totalValue, v0 - v1 + v2);
    near(child->totalValue, v1 - v2);
    near(grandchild->totalValue, v2);
    const auto sample = makeSample(&root);
    REQUIRE_EQ(sample.policy.size(), root.children.size());
    const auto target = std::find_if(sample.policy.begin(), sample.policy.end(),
                                     [](const auto &slot) { return slot.first == e2e4; });
    REQUIRE(target != sample.policy.end());
    REQUIRE_EQ(target->second, 1.0f);

    Node mate(nullptr, {}, Midnight::Position(black ? "8/8/8/8/8/5kq1/8/7K b - - 0 1"
                                                   : "7k/8/5KQ1/8/8/8/8/8 w - - 0 1"));
    g.simulations = 8;
    auto *mated = getNextMove(&mate, 0, g);
    REQUIRE(mated && testutil::uci(mated->moveFromParent) == (black ? "g3g2" : "g6g7"));
    REQUIRE_EQ(terminalValue(mated->board()), -1.0f);
    REQUIRE_EQ(mated->valueEval, INFINITY); // Terminal: not evaluated by the net.
    REQUIRE_EQ(mated->totalValue, -static_cast<float>(mated->visitCount));
    REQUIRE(mate.totalValue > 0);
  }
}

int main(int argc, char **argv) {
  torch::Device dev = testutil::pickDevice(argc, argv);
  if (dev.is_cuda() && !torch::cuda::is_available()) return 77;
  printf("device: %s\n", dev.str().c_str());

  Predictor predictor(dev);
  GlobalData g(dev, &predictor);

  // 1. temperature 0: most-visited move, legal and evaluated
  {
    Node *root =
        new Node(nullptr, {}, Midnight::Position(Midnight::START_FEN));
    Node *sel = getNextMove(root, 0.0f, g);
    REQUIRE(sel != nullptr);
    REQUIRE(sel->visitCount > 0);
    REQUIRE(root->visitCount > 0);
    REQUIRE(isOneLegalMove(root->board(), sel->board()));
    REQUIRE(sel->valueEval != INFINITY);
    delete root;  // frees the whole subtree incl. sel
  }

  // 2. temperature 1: stochastic draw still returns a legal, visited move
  {
    Node *root =
        new Node(nullptr, {}, Midnight::Position(Midnight::START_FEN));
    Node *sel = getNextMove(root, 1.0f, g);
    REQUIRE(sel != nullptr);
    REQUIRE(sel->visitCount > 0);
    REQUIRE(isOneLegalMove(root->board(), sel->board()));
    delete root;
  }

  // 3. terminal root (fool's mate) -> nullptr, no search attempted
  {
    Node *root = new Node(
        nullptr, {},
        Midnight::Position(
            "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"));
    REQUIRE(getNextMove(root, 0.0f, g) == nullptr);
    delete root;
  }

  // 4. four-ply self-play with tree pruning between moves
  {
    Midnight::Position start(Midnight::START_FEN);
    Node *root = new Node(nullptr, {}, start);
    for (int ply = 0; ply < 4; ply++) {
      Node *sel = getNextMove(root, 1.0f, g);
      REQUIRE(sel != nullptr);
      REQUIRE(sel->visitCount > 0);
      REQUIRE(isOneLegalMove(root->board(), sel->board()));
      Node *old = root;
      old->children.erase(sel);
      root = sel;
      root->parent = nullptr;
      delete old;  // prunes the unselected subtrees
    }
    delete root;
  }

  // A rook behind its own knight is not checking a stalemated king.
  {
    Midnight::Position stalemate("k3N2R/2Q5/1K6/8/8/8/8/8 b - - 0 1");
    REQUIRE(isTerminal(stalemate));
    REQUIRE_EQ(terminalValue(stalemate), 0.0f);
    Midnight::Position bishops("5b1k/8/8/8/8/4B3/8/K1B5 w - - 0 1");
    REQUIRE(isTerminal(bishops));
    REQUIRE_EQ(terminalValue(bishops), 0.0f);
    Midnight::Position fifty("4k3/8/8/8/8/8/8/R3K3 w - - 100 51");
    REQUIRE(isTerminal(fifty));
    REQUIRE_EQ(terminalValue(fifty), 0.0f);
  }

  testSideToMoveEvaluation(predictor);

  // Failed submission leaves no dangling request and the tree can be freed.
  {
    predictor.stop();
    Node root(nullptr, {}, Midnight::Position(Midnight::START_FEN));
    bool rejected = false;
    try {
      getNextMove(&root, 0.0f, g);
    } catch (const std::logic_error &) {
      rejected = true;
    }
    REQUIRE(rejected);
    REQUIRE(g.requests.empty());
    REQUIRE(!root.pendingEval);
  }

  printf("test_mcts OK\n");
  return 0;
}
