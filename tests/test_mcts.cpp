// End-to-end MCTS search through the shared Predictor: legal selections,
// real visit statistics, temperature modes, terminal handling, and a short
// pruned self-play progression. Runs on CPU and GPU (argv: cpu / gpu).
#include "test_util.h"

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
    REQUIRE(isOneLegalMove(root->position, sel->position));
    REQUIRE(sel->evaluated && std::isfinite(sel->valueEval));
    delete root;  // frees the whole subtree incl. sel
  }

  // 2. temperature 1: stochastic draw still returns a legal, visited move
  {
    Node *root =
        new Node(nullptr, {}, Midnight::Position(Midnight::START_FEN));
    Node *sel = getNextMove(root, 1.0f, g);
    REQUIRE(sel != nullptr);
    REQUIRE(sel->visitCount > 0);
    REQUIRE(isOneLegalMove(root->position, sel->position));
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
      REQUIRE(isOneLegalMove(root->position, sel->position));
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
    REQUIRE(g.requests.empty() && g.pendingHashes.empty());
    REQUIRE(!root.pendingEval);
  }

  printf("test_mcts OK\n");
  return 0;
}
