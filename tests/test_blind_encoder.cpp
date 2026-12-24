#include "create_state.h"
#include "node.h"
#ifdef HAS_CUDA
#include "create_state_fast.h"
#endif

#include <torch/torch.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static_assert(HISTORY_BOARDS == 4 && INPUT_PLANES == 63);

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

void near(float actual, float expected, const std::string &message,
          float tolerance = 1e-6f) {
  if (!(std::fabs(actual - expected) <= tolerance))
    throw std::runtime_error(message + ": got " + std::to_string(actual) +
                             ", expected " + std::to_string(expected));
}

std::size_t cell(int rank, int file) {
  return static_cast<std::size_t>(rank * 8 + file);
}

void checkTensor(const torch::Tensor &tensor, const std::string &label) {
  require(tensor.device().is_cpu(), label + ": expected CPU tensor");
  require(tensor.scalar_type() == torch::kFloat32,
          label + ": expected float32");
  require(tensor.is_contiguous(), label + ": expected contiguous tensor");
  require(tensor.sizes().size() == 3 &&
              tensor.size(0) == static_cast<std::int64_t>(INPUT_PLANES) &&
              tensor.size(1) == 8 && tensor.size(2) == 8,
          label + ": expected shape [63,8,8]");
}

void expectPlane(const torch::Tensor &tensor, int plane,
                 const std::vector<std::pair<int, int>> &ones,
                 const std::string &label) {
  auto values = tensor.accessor<float, 3>();
  for (int rank = 0; rank < 8; ++rank) {
    for (int file = 0; file < 8; ++file) {
      bool expected = false;
      for (const auto &square : ones)
        expected |= square.first == rank && square.second == file;
      near(values[plane][rank][file], expected ? 1.0f : 0.0f,
           label + " plane " + std::to_string(plane) + " cell " +
               std::to_string(rank) + "," + std::to_string(file));
    }
  }
}

void expectFullPlane(const torch::Tensor &tensor, int plane, float expected,
                     const std::string &label) {
  auto values = tensor.accessor<float, 3>();
  for (int rank = 0; rank < 8; ++rank)
    for (int file = 0; file < 8; ++file)
      near(values[plane][rank][file], expected,
           label + " plane " + std::to_string(plane));
}

void expectBoardPlanes(
    const torch::Tensor &tensor, int offset,
    const std::vector<std::pair<int, std::pair<int, int>>> &pieces,
    const std::string &label) {
  for (int p = 0; p < 12; ++p) {
    std::vector<std::pair<int, int>> squares;
    for (std::size_t i = 0; i < pieces.size(); ++i)
      if (pieces[i].first == p)
        squares.push_back(pieces[i].second);
    expectPlane(tensor, offset + p, squares, label);
  }
}

Midnight::Position startPosition() {
  return Midnight::Position(std::string(Midnight::START_FEN));
}

void testFeaturesAndNodeHistory() {
  const Midnight::Position start = startPosition();
  const Midnight::Position a("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
  const Midnight::Position b("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 17 23");
  const Midnight::Position c("4k3/8/2n5/3P4/8/5B2/8/4K3 w - - 9 7");

  Node oldest(nullptr, {}, a);
  Node middle(&oldest, {}, b);
  Node newest(&middle, {}, c);

  const History history = constructHistory(&newest);
  require(history[0].hash() == c.hash(), "history must start with newest node");
  require(history[1].hash() == b.hash(), "history second board ordering");
  require(history[2].hash() == a.hash(), "history third board ordering");
  require(history[3].hash() == start.hash(),
          "short history must pad with START_FEN");

  const StateFeatures features = encodeFeatures(&newest);
  const std::uint64_t cWhiteKing = std::uint64_t{1} << cell(0, 4);
  const std::uint64_t cBlackKing = std::uint64_t{1} << cell(7, 4);
  const std::uint64_t cWhitePawn = std::uint64_t{1} << cell(4, 3);
  const std::uint64_t cBlackKnight = std::uint64_t{1} << cell(5, 2);
  const std::uint64_t cWhiteBishop = std::uint64_t{1} << cell(2, 5);
  require(features.bitboards[0] == cWhitePawn, "feature board 0 white pawns");
  require(features.bitboards[7] == cBlackKnight,
          "feature board 0 black knights");
  require(features.bitboards[2] == cWhiteBishop,
          "feature board 0 white bishops");
  require(features.bitboards[5] == cWhiteKing, "feature board 0 white king");
  require(features.bitboards[11] == cBlackKing, "feature board 0 black king");
  for (int p : {1, 3, 4, 6, 8, 9, 10})
    require(features.bitboards[p] == 0,
            "unexpected occupied piece plane in board 0");
  require(features.bitboards[14 + 5] == (std::uint64_t{1} << cell(0, 4)),
          "feature board 1 white king");
  require(features.bitboards[14 + 11] == (std::uint64_t{1} << cell(7, 4)),
          "feature board 1 black king");
  require(features.bitboards[28 + 5] == (std::uint64_t{1} << cell(0, 4)),
          "feature board 2 white king");
  require(features.bitboards[28 + 11] == (std::uint64_t{1} << cell(7, 4)),
          "feature board 2 black king");

  near(features.scalars[0], 0.0f, "white-to-move scalar");
  near(features.scalars[1], 0.12f, "absolute-ply scalar");
  near(features.scalars[2], 0.0f, "white short-castling scalar");
  near(features.scalars[3], 0.0f, "white long-castling scalar");
  near(features.scalars[4], 0.0f, "black short-castling scalar");
  near(features.scalars[5], 0.0f, "black long-castling scalar");
  near(features.scalars[6], 0.09f, "halfmove-clock scalar");

  const auto tensor = createState(&newest, torch::Device(torch::kCPU));
  checkTensor(tensor, "createState(Node*)");
  expectBoardPlanes(
      tensor, 0,
      {{0, {4, 3}}, {7, {5, 2}}, {2, {2, 5}}, {5, {0, 4}}, {11, {7, 4}}},
      "newest board");
  expectBoardPlanes(tensor, 14,
                    {{3, {0, 0}},
                     {3, {0, 7}},
                     {5, {0, 4}},
                     {9, {7, 0}},
                     {9, {7, 7}},
                     {11, {7, 4}}},
                    "second board");
  expectBoardPlanes(tensor, 28, {{5, {0, 4}}, {11, {7, 4}}}, "third board");
  // The fourth board is the standard initial position.
  expectPlane(tensor, 42,
              {{1, 0}, {1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5}, {1, 6}, {1, 7}},
              "padded start white pawns");
  expectFullPlane(tensor, 56, 0.0f, "turn scalar");
  expectFullPlane(tensor, 57, 0.12f, "ply scalar");
  for (int plane = 58; plane <= 61; ++plane)
    expectFullPlane(tensor, plane, 0.0f, "castling scalar");
  expectFullPlane(tensor, 62, 0.09f, "clock scalar");

  const auto blackTensor = createState(&middle, torch::Device(torch::kCPU));
  checkTensor(blackTensor, "black-to-move createState(Node*)");
  expectFullPlane(blackTensor, 56, 0.0f, "black is canonical White");
  near(blackTensor[57][0][0].item<float>(), 0.45f, "black absolute ply scalar");
  for (int plane = 58; plane <= 61; ++plane)
    expectFullPlane(blackTensor, plane, 1.0f, "all castling rights scalar");
  expectFullPlane(blackTensor, 62, 0.17f, "black halfmove scalar");

  Node fourth(&newest, {}, start);
  Node fifth(&fourth, {}, b);
  const auto truncated = constructHistory(&fifth);
  require(truncated[0].hash() == b.hash(), "truncated history newest");
  require(truncated[1].hash() == start.hash(), "truncated history second");
  require(truncated[2].hash() == c.hash(), "truncated history third");
  require(truncated[3].hash() == b.hash(), "truncated history oldest retained");
}

void testHistoryTensorAndRepetition() {
  const Midnight::Position repeated("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
  const Midnight::Position start = startPosition();
  History history{repeated, repeated, repeated, start};

  const auto tensor = createState(history, torch::Device(torch::kCPU));
  checkTensor(tensor, "createState(History)");
  expectBoardPlanes(tensor, 0, {{5, {0, 4}}, {11, {7, 4}}}, "history newest");
  expectBoardPlanes(tensor, 14, {{5, {0, 4}}, {11, {7, 4}}}, "history second");
  expectBoardPlanes(tensor, 28, {{5, {0, 4}}, {11, {7, 4}}}, "history third");

  // Equal snapshots alone do not imply repetition in any snapshot's game.
  for (int i = 0; i < HISTORY_BOARDS; ++i) {
    expectFullPlane(tensor, i * 14 + 12, 0.0f, "snapshot twofold");
    expectFullPlane(tensor, i * 14 + 13, 0.0f, "snapshot threefold");
  }

  // Scalars describe the newest position; this fixture is white, ply zero, no
  // rights, clock zero.
  for (int plane = 56; plane <= 62; ++plane)
    expectFullPlane(tensor, plane, 0.0f, "repetition fixture scalar");
}

#ifdef HAS_CUDA
void testCudaBatch() {
  if (!torch::cuda::is_available())
    return;
  const Midnight::Position start = startPosition();
  const Midnight::Position other("4k3/8/8/8/8/8/4P3/4K3 b - - 3 8");
  Node first(nullptr, {}, start);
  Node second(nullptr, {}, other);
  std::vector<Node *> nodes{&first, &second};

  const auto batch = createStateFast(nodes, torch::Device(torch::kCUDA, 0));
  require(batch.device().is_cuda(),
          "fast batch must be on requested CUDA device");
  require(batch.scalar_type() == torch::kFloat32, "fast batch must be float32");
  require(batch.is_contiguous(), "fast batch must be contiguous");
  require(batch.sizes().size() == 4 && batch.size(0) == 2 &&
              batch.size(1) == static_cast<std::int64_t>(INPUT_PLANES) &&
              batch.size(2) == 8 && batch.size(3) == 8,
          "fast batch must have shape [N,63,8,8]");

  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const auto expected = createState(nodes[i], torch::Device(torch::kCPU));
    const auto actual = batch[i].to(torch::Device(torch::kCPU));
    require(torch::equal(actual, expected),
            "CUDA batch element differs from single-node CPU encoding");
  }
}
#endif

} // namespace

int main() {
  try {
    testFeaturesAndNodeHistory();
    testHistoryTensorAndRepetition();
#ifdef HAS_CUDA
    testCudaBatch();
#endif
    std::cout << "blind encoder tests passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "blind encoder test failure: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
