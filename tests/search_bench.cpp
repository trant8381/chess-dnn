#include "sequential.h"

#include <charconv>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace {
using Midnight::Position;
using searchtest::Net;
using std::string;
using std::vector;

const char *usage =
    "search_bench puzzles CSV [--limit N] [--theme mateIn1|mateIn2] "
    "[--sims N] [--batch 1|32] [--require-mate1] [--checkpoint PATH]\n"
    "search_bench matches EPD (--checkpoint PATH | --stub null|material|hash) "
    "[--pairs N] [--sims N] [--max-plies N] [--require-gain]\n"
    "Both: [--device cpu|gpu] (default cpu). Nonterminal games at the ply cap "
    "draw.\n";

struct Options {
  bool matches = false, requireMate = false, requireGain = false;
  string path, checkpoint, stub, device = "cpu";
  vector<string> themes{"mateIn1", "mateIn2"};
  vector<int> sims{100, 400, 1600}, batches{1, 32};
  int limit = 100, pairs = 10, maxPlies = 200;
};

Options parse(int argc, char **argv) {
  Options o;
  if (argc < 3)
    throw std::invalid_argument(usage);
  o.matches = string(argv[1]) == "matches";
  if (!o.matches && string(argv[1]) != "puzzles")
    throw std::invalid_argument(usage);
  o.path = argv[2];
  for (int i = 3; i < argc; ++i) {
    string key = argv[i];
    if (!o.matches && key == "--require-mate1") {
      o.requireMate = true;
      continue;
    }
    if (o.matches && key == "--require-gain") {
      o.requireGain = true;
      continue;
    }
    if (++i == argc)
      throw std::invalid_argument("missing value for " + key);
    string value = argv[i];
    auto number = [&] {
      int n;
      auto end = value.data() + value.size();
      auto result = std::from_chars(value.data(), end, n);
      if (result.ec != std::errc{} || result.ptr != end || n <= 0)
        throw std::invalid_argument("expected positive integer for " + key);
      return n;
    };
    if (key == "--checkpoint")
      o.checkpoint = value;
    else if (key == "--device" && (value == "cpu" || value == "gpu"))
      o.device = value;
    else if (key == "--sims")
      o.sims = {number()};
    else if (o.matches && key == "--stub")
      o.stub = value;
    else if (o.matches && key == "--pairs")
      o.pairs = number();
    else if (o.matches && key == "--max-plies")
      o.maxPlies = number();
    else if (!o.matches && key == "--limit")
      o.limit = number();
    else if (!o.matches && key == "--theme" &&
             (value == "mateIn1" || value == "mateIn2"))
      o.themes = {value};
    else if (!o.matches && key == "--batch" && (value == "1" || value == "32"))
      o.batches = {number()};
    else
      throw std::invalid_argument("invalid option: " + key + " " + value);
  }
  if (o.sims.front() < 2)
    throw std::invalid_argument("--sims must be at least 2");
  if ((o.matches && (o.stub.empty() == o.checkpoint.empty() ||
                     o.sims.front() > std::numeric_limits<int>::max() / 2)) ||
      (o.requireMate && o.themes.front() != "mateIn1"))
    throw std::invalid_argument(usage);
  return o;
}

struct Budget {
  int sims, batch; // zero batch selects independent sequential reference
};

struct Metrics {
  uint64_t moves = 0, evaluations = 0, useful = 0, batches = 0, nodes = 0;

  void add(const SearchStats &stats, size_t visitedNodes) {
    ++moves;
    evaluations += stats.evaluations;
    useful += stats.useful;
    batches += stats.batches;
    nodes += visitedNodes;
  }

  void print(const string &prefix) const {
    REQUIRE(moves && batches);
    std::cout << ' ' << prefix << "evals/move=" << double(evaluations) / moves
              << ' ' << prefix << "useful/batch=" << double(useful) / batches
              << ' ' << prefix << "visited/move=" << double(nodes) / moves;
  }
};

Position search(Evaluator &eval, Node *parent, const Position &board,
                Budget budget, Metrics &metrics) {
  // Only the position escapes. Destroy the entire search tree on every ply.
  if (budget.batch == 0) {
    searchtest::Sequential root(parent, board);
    auto stats = root.run(eval, budget.sims);
    metrics.add(stats, root.visited());
    REQUIRE(root.best().n);
    return root.best().input.position;
  }
  Node root(parent, {}, board);
  GlobalData g(torch::kCPU, &eval);
  g.simulations = budget.sims;
  g.batchSize = budget.batch;
  Node *move = getNextMove(&root, 0, g);
  REQUIRE(move && move->visitCount);
  for (auto child : root.children)
    REQUIRE(child->visitCount <= move->visitCount);
  metrics.add(g.stats, searchtest::visited(&root));
  return move->position;
}

Position applyUci(Position board, const string &uci) {
  for (auto move : createMovelistVec(board)) {
    if (testutil::uci(move) != uci)
      continue;
    if (board.turn() == Midnight::WHITE)
      board.play<Midnight::WHITE>(move);
    else
      board.play<Midnight::BLACK>(move);
    return board;
  }
  throw std::runtime_error("illegal move " + uci + " in " + board.fen());
}

bool mate(Position &board) {
  return isTerminal(board) && terminalValue(board) == -1;
}

struct Puzzle {
  Position before, root, expected;
};
struct Theme {
  string name;
  vector<Puzzle> puzzles;
};

vector<Theme> readPuzzles(std::istream &input, const Options &o) {
  vector<Theme> themes;
  for (auto &name : o.themes)
    themes.push_back({name, {}});
  size_t full = 0;
  string line;
  while (full < themes.size() && std::getline(input, line)) {
    if (line.empty())
      continue;
    // Lichess export: the first eight fields contain no embedded commas.
    std::istringstream row(line);
    string fields[8];
    for (auto &field : fields)
      if (!std::getline(row, field, ','))
        throw std::runtime_error("short puzzle row: " + line);
    if (fields[0] == "PuzzleId")
      continue;
    std::istringstream tags(fields[7]);
    for (string tag; tags >> tag;) {
      for (auto &theme : themes) {
        if (tag != theme.name || theme.puzzles.size() == size_t(o.limit))
          continue;
        std::istringstream moves(fields[2]);
        string setup, answer;
        if (!(moves >> setup >> answer))
          throw std::runtime_error("missing moves: " + fields[0]);
        Position before(fields[1]);
        auto root = applyUci(before, setup);
        auto expected = applyUci(root, answer);
        if (isTerminal(root) || (tag == "mateIn1" && !mate(expected)))
          throw std::runtime_error("invalid puzzle: " + fields[0]);
        theme.puzzles.push_back({before, root, expected});
        if (theme.puzzles.size() == size_t(o.limit))
          ++full;
      }
    }
  }
  for (auto &theme : themes)
    if (theme.puzzles.empty())
      throw std::runtime_error("no puzzles for " + theme.name);
  return themes;
}

void puzzles(Evaluator &eval, const string &name, const vector<Theme> &themes,
             const Options &o) {
  for (auto &theme : themes)
    for (int sims : o.sims)
      for (int batch : o.batches) {
        Metrics metrics;
        size_t solved = 0;
        for (auto &p : theme.puzzles) {
          Node parent(nullptr, {}, p.before);
          auto move = search(eval, &parent, p.root, {sims, batch}, metrics);
          solved += theme.name == "mateIn1" ? mate(move)
                                            : move.fen() == p.expected.fen();
        }
        std::cout << name << ' ' << theme.name << " sims=" << sims
                  << " batch=" << batch << " solved=" << solved << '/'
                  << theme.puzzles.size();
        metrics.print("");
        std::cout << std::endl;
        if (o.requireMate && theme.name == "mateIn1")
          REQUIRE_EQ(solved, theme.puzzles.size());
      }
}

vector<Position> openings(std::istream &input, int pairs) {
  vector<Position> result;
  std::set<uint64_t> seen;
  string line;
  while (result.size() < size_t(pairs) && std::getline(input, line)) {
    std::istringstream row(line);
    string pieces, side, rights, ep, half, full;
    if (!(row >> pieces) || pieces.front() == '#')
      continue;
    if (!(row >> side >> rights >> ep))
      throw std::runtime_error("short opening: " + line);
    string fen = pieces + " " + side + " " + rights + " " + ep;
    if (row >> half && half.find_first_not_of("0123456789") == string::npos) {
      if (!(row >> full))
        throw std::runtime_error("missing fullmove: " + line);
      fen += " " + half + " " + full;
    }
    Position board(fen);
    if (isTerminal(board))
      throw std::runtime_error("terminal opening: " + line);
    if (!seen.insert(board.hash()).second)
      throw std::runtime_error("duplicate opening: " + line);
    result.push_back(board);
  }
  if (result.size() != size_t(pairs))
    throw std::runtime_error("not enough unique openings");
  return result;
}

struct Player {
  Budget budget;
  Metrics metrics;
};

// Return challenger points. Check the final ply for mate before adjudicating.
double game(Evaluator &eval, Position board, int cap, Player &a, Player &b,
            bool aWhite) {
  std::deque<Node> history; // Stable parent addresses, no search children.
  Node *parent = nullptr;
  for (int ply = 0; ply < cap; ++ply) {
    bool aMoves = (board.turn() == Midnight::WHITE) == aWhite;
    auto &player = aMoves ? a : b;
    auto next = search(eval, parent, board, player.budget, player.metrics);
    if (isTerminal(next))
      return mate(next) ? double(aMoves) : 0.5;
    history.emplace_back(parent, std::set<Node *>{}, board);
    parent = &history.back();
    board = std::move(next);
  }
  return 0.5;
}

void matches(Evaluator &eval, const vector<Position> &starts,
             const Options &o) {
  const int n = o.sims.front();
  auto run = [&](const string &label, Budget challenger, Budget reference,
                 bool self = false) {
    Player a{challenger, {}}, b{reference, {}};
    int wins = 0, draws = 0, losses = 0;
    double sum = 0, squares = 0;
    for (auto &start : starts) {
      double pair = 0;
      for (bool white : {true, false}) {
        double points = game(eval, start, o.maxPlies, a, b, white);
        if (points == 1)
          ++wins;
        else if (points == 0)
          ++losses;
        else
          ++draws;
        pair += points / 2;
      }
      if (self)
        REQUIRE_EQ(pair, 0.5);
      sum += pair;
      squares += pair * pair;
    }
    double count = starts.size(), score = sum / count;
    std::cout << label << " pairs=" << count << " WDL=" << wins << '/' << draws
              << '/' << losses << " score=" << score << " pair_SE=";
    if (count > 1)
      std::cout << std::sqrt(std::max(0.0, squares - sum * score) /
                             (count * (count - 1)));
    else
      std::cout << "NA";
    a.metrics.print("A.");
    b.metrics.print("B.");
    std::cout << std::endl;
    return score;
  };
  std::cout << "sims=" << n << " max_plies=" << o.maxPlies << " (cap draws)\n";
  run("self-b32", {n, 32}, {n, 32}, true);
  run("b1-vs-seq", {n, 1}, {n, 0});
  run("b32-vs-seq", {n, 32}, {n, 0});
  const double score = run("seq2x-vs-seq", {2 * n, 0}, {n, 0});
  // One-sided 95% Hoeffding lower bound for independent [0,1] pair scores.
  // Avoid claiming certainty for a tiny sample with zero observed variance.
  const double lower = score - std::sqrt(std::log(20.0) / (2 * starts.size()));
  std::cout << "2x lower95_if_independent=" << std::max(0.0, lower)
            << (lower > 0.5 ? " gain" : " inconclusive") << std::endl;
  if (o.requireGain)
    REQUIRE(lower > 0.5);
}
} // namespace

int main(int argc, char **argv) try {
  auto o = parse(argc, argv);
  std::ifstream input(o.path);
  if (!input)
    throw std::runtime_error("cannot open " + o.path);
  vector<Theme> themes;
  vector<Position> starts;
  if (o.matches)
    starts = openings(input, o.pairs);
  else
    themes = readPuzzles(input, o);

  auto run = [&](Evaluator &eval, const string &name) {
    if (o.matches) {
      std::cout << "evaluator=" << name << '\n';
      matches(eval, starts, o);
    } else
      puzzles(eval, name, themes, o);
  };
  auto stub = [&](Net net, const string &name) {
    searchtest::Stub eval(net);
    run(eval, name);
  };
  if (!o.matches) {
    stub(Net::Null, "null");
    stub(Net::Material, "material");
  } else if (!o.stub.empty()) {
    if (o.stub == "null")
      stub(Net::Null, o.stub);
    else if (o.stub == "material")
      stub(Net::Material, o.stub);
    else if (o.stub == "hash")
      stub(Net::Hash, o.stub);
    else
      throw std::invalid_argument("unknown stub: " + o.stub);
  }
  if (!o.checkpoint.empty()) {
    if (o.device == "gpu" && !torch::cuda::is_available())
      return 77;
    Predictor predictor(o.device == "gpu" ? torch::Device(torch::kCUDA, 0)
                                          : torch::Device(torch::kCPU));
    predictor.loadCheckpoint(o.checkpoint);
    run(predictor, "checkpoint");
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "search_bench: " << e.what() << '\n';
  return 1;
}
