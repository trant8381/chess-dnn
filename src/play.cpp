#include "mcts.h"
#include "move_gen.h"
#include "predictor.h"
#include <algorithm>
#include <charconv>
#include <cctype>
#include <cmath>
#include <exception>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <torch/cuda.h>
#include <torch/torch.h>
#include <vector>

static std::vector<Midnight::Move> legalMoves(Midnight::Position board) {
  // Copy the moves while the MoveList is alive.
  if (board.turn() == Midnight::WHITE) {
    Midnight::MoveList<Midnight::WHITE> list(board);
    return std::vector<Midnight::Move>(list.begin(), list.end());
  }
  Midnight::MoveList<Midnight::BLACK> list(board);
  return std::vector<Midnight::Move>(list.begin(), list.end());
}

static void play(Midnight::Position &board, const Midnight::Move &move) {
  if (board.turn() == Midnight::WHITE) {
    board.play<Midnight::WHITE>(move);
  } else {
    board.play<Midnight::BLACK>(move);
  }
}

// UCI text for a move. Assumes a1 = 0 ... h8 = 63 and that the promotion piece
// is in the low two bits of type() (knight, bishop, rook, queen), which is
// what policyIndex in mcts.cpp assumes as well.
static std::string uci(const Midnight::Move &move) {
  const int from = static_cast<int>(move.from());
  const int to = static_cast<int>(move.to());

  std::string text;
  text += static_cast<char>('a' + from % 8);
  text += static_cast<char>('1' + from / 8);
  text += static_cast<char>('a' + to % 8);
  text += static_cast<char>('1' + to / 8);
  if (move.is_promotion()) {
    text += "nbrq"[move.type() & 0b0011];
  }
  return text;
}

// Index of the legal move written as `text`, or -1.
static int findMove(const std::vector<Midnight::Move> &moves,
                    std::string text) {
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return std::tolower(c); });

  for (int pass = 0; pass < 2; pass++) {
    for (size_t i = 0; i < moves.size(); i++) {
      if (uci(moves[i]) == text) {
        return static_cast<int>(i);
      }
    }
    if (text.size() != 4) {
      break;
    }
    text += 'q'; // "e7e8" means promote to a queen
  }
  return -1;
}

// The node reached by playing `move`. The tree is kept as a chain of nodes so
// the network sees the game history, exactly as in self-play.
static Node *advance(Node *root, const Midnight::Move &move) {
  Midnight::Position next(root->board());
  play(next, move);

  for (Node *child : root->children) {
    if (child->moveFromParent == move ||
        (child->moveFromParent == Midnight::EMPTY_MOVE &&
         child->board().hash() == next.hash())) {
      return child;
    }
  }
  auto child = std::make_unique<Node>(root, std::set<Node *>{}, next);
  root->children.insert(child.get());
  return child.release();
}

// The move that leads from `from` to its child `to`.
static std::string moveBetween(Node *from, Node *to) {
  if (to->moveFromParent != Midnight::EMPTY_MOVE)
    return uci(to->moveFromParent);
  for (const Midnight::Move &move : legalMoves(from->board())) {
    Midnight::Position next(from->board());
    play(next, move);
    if (next.hash() == to->board().hash()) {
      return uci(move);
    }
  }
  return "?";
}

static void announceResult(Node *root, Midnight::Color human) {
  const float value = terminalValue(root->board()); // side to move's view
  if (value < 0.0f) {
    const bool humanMated = root->board().turn() == human;
    std::cout << "Checkmate. " << (humanMated ? "The engine wins." : "You win.")
              << std::endl;
  } else {
    std::cout << "Draw." << std::endl;
  }
}

static std::string trim(std::string text) {
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.back()))) {
    text.pop_back();
  }
  size_t start = 0;
  while (start < text.size() &&
         std::isspace(static_cast<unsigned char>(text[start]))) {
    start++;
  }
  return text.substr(start);
}

// Fixed-budget UCI mode for match runners. Each position command reconstructs
// the game history, so the network sees previous boards and repetition counts.
static void runUci(GlobalData &g) {
  std::unique_ptr<Node> tree;
  Node *root = nullptr;
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream input(line);
    std::string command;
    input >> command;
    if (command == "uci") {
      std::cout << "id name Chess DNN\nuciok" << std::endl;
    } else if (command == "isready") {
      std::cout << "readyok" << std::endl;
    } else if (command == "ucinewgame") {
      tree.reset();
      root = nullptr;
    } else if (command == "position") {
      tree.reset();
      root = nullptr;
      try {
        std::string type;
        input >> type;
        std::string fen = Midnight::START_FEN;
        if (type == "fen") {
          fen.clear();
          for (int i = 0; i < 6; ++i) {
            std::string field;
            if (!(input >> field)) throw std::invalid_argument("missing FEN field");
            if (i != 0) fen += ' ';
            fen += field;
          }
        } else if (type != "startpos") {
          throw std::invalid_argument("expected startpos or fen");
        }
        auto next = std::make_unique<Node>(nullptr, std::set<Node *>{}, Midnight::Position(fen));
        Node *leaf = next.get();
        std::string token;
        if (input >> token) {
          if (token != "moves") throw std::invalid_argument("expected moves");
          while (input >> token) {
            const auto moves = legalMoves(leaf->board());
            const int i = findMove(moves, token);
            if (i < 0 || uci(moves[i]) != token) {
              throw std::invalid_argument("illegal UCI move " + token);
            }
            leaf = advance(leaf, moves[i]);
          }
        }
        root = leaf;
        tree = std::move(next);
      } catch (const std::invalid_argument &error) {
        std::cout << "info string invalid position: " << error.what() << std::endl;
      }
    } else if (command == "go") {
      g.simulations = SIMULATIONS;
      std::string token;
      bool valid = true;
      while (input >> token) {
        if (token != "nodes") continue;
        std::string count;
        input >> count;
        const auto *end = count.data() + count.size();
        const auto result = std::from_chars(count.data(), end, g.simulations);
        if (result.ec != std::errc{} || result.ptr != end || g.simulations < 1) {
          std::cout << "info string go nodes requires a positive leaf budget" << std::endl;
          valid = false;
          break;
        }
      }
      std::string move = "0000";
      if (root && valid) {
        if (Node *selected = getNextMove(root, 0.0f, g)) {
          move = moveBetween(root, selected);
          if (move == "?") throw std::runtime_error("could not encode best move");
        }
      }
      if (root && valid) std::cout << "info nodes " << g.lastEvaluations << '\n';
      std::cout << "bestmove " << move << std::endl;
    } else if (command == "quit") {
      return;
    }
  }
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " checkpoint.pt [white|black|--uci] [--c-puct N] [--prior-temperature N]"
              << std::endl;
    return 1;
  }
  const std::string path = argv[1];
  const std::string side = argc > 2 ? argv[2] : "white";
  const Midnight::Color human =
      side == "black" ? Midnight::BLACK : Midnight::WHITE;

  try {
    torch::Device device = torch::kCPU;
    if (torch::cuda::is_available()) {
      device = torch::Device(torch::kCUDA, 0);
    }

    Predictor predictor(device);
    predictor.loadCheckpoint(path);

    GlobalData g = GlobalData(device, &predictor);
    for (int i = 3; i < argc; i += 2) {
      const std::string_view flag(argv[i]);
      float *setting = flag == "--c-puct" ? &g.cPuct
                     : flag == "--prior-temperature" ? &g.priorTemperature : nullptr;
      if (!setting || i + 1 == argc) throw std::invalid_argument("invalid search option");
      const std::string_view text(argv[i + 1]);
      const auto end = text.data() + text.size();
      const auto result = std::from_chars(text.data(), end, *setting);
      if (result.ec != std::errc{} || result.ptr != end ||
          !std::isfinite(*setting) || *setting <= 0) {
        throw std::invalid_argument("search options require positive finite values");
      }
    }
    if (side == "--uci") {
      runUci(g);
      return 0;
    }
    auto tree = std::make_unique<Node>(nullptr, std::set<Node *>{},
                                       Midnight::Position(Midnight::START_FEN));
    Node *root = tree.get();

    while (true) {
      std::cout << root->board() << std::endl;

      if (isTerminal(root->board())) {
        announceResult(root, human);
        break;
      }

      if (root->board().turn() == human) {
        std::vector<Midnight::Move> moves = legalMoves(root->board());
        int index = -1;

        while (index < 0) {
          std::cout << "Your move: " << std::flush;
          std::string line;
          if (!std::getline(std::cin, line)) {
            return 0;
          }
          line = trim(line);

          if (line == "quit") {
            return 0;
          }
          if (line == "moves") {
            for (const Midnight::Move &move : moves) {
              std::cout << uci(move) << ' ';
            }
            std::cout << std::endl;
            continue;
          }
          if (line == "fen") {
            std::cout << root->board().fen() << std::endl;
            continue;
          }

          index = findMove(moves, line);
          if (index < 0) {
            std::cout << "Illegal or unreadable move. Type \"moves\" to list "
                         "the legal moves."
                      << std::endl;
          }
        }

        Node *selected = advance(root, moves[static_cast<size_t>(index)]);
        root->pruneExcept(selected);
        root = selected;
      } else {
        std::cout << "Engine is thinking..." << std::endl;

        // Temperature 0: play the most visited move.
        Node *selected = getNextMove(root, 0.0f, g);
        if (selected == nullptr) {
          std::cout << "The engine has no move." << std::endl;
          break;
        }

        std::cout << "Engine plays " << moveBetween(root, selected);
        if (selected->visitCount > 0) {
          // Assumes the statistics convention of mcts.cpp: a node stores
          // values from its own side to move's view, so negate for the mover.
          const float eval = -(selected->totalValue / selected->visitCount);
          std::cout << " (eval " << eval << " for the engine, "
                    << selected->visitCount << " visits)";
        }
        std::cout << std::endl;

        root->pruneExcept(selected);
        root = selected;
      }
    }
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << std::endl;
    return 1;
  }

  return 0;
}
