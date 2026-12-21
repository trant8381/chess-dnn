#include "create_state.h"
#include "constants.h"
#include <ATen/core/TensorBody.h>
#include <algorithm>
#include <limits>

// creates an array of the history boards.
std::array<Position, HISTORY_BOARDS> constructHistory(Node *node) {
  History history;
  const Position start(START_FEN);
  for (Position &board : history) {
    board = node ? node->position : start;
    node = node ? node->parent : nullptr;
  }
  return history;
}

static void encodeBoard(const Position &board, uint64_t *planes) {
  for (int color = 0; color < 2; ++color) {
    std::copy_n(board.pieces.data() + color * 8, 6, planes + color * 6);
  }
  constexpr auto full = std::numeric_limits<uint64_t>::max();
  planes[12] = board.has_repetition(Position::TWO_FOLD) ? full : 0;
  planes[13] = board.has_repetition(Position::THREE_FOLD) ? full : 0;
}

static std::array<float, 7> encodeScalars(const Position &board) {
  return {static_cast<float>(board.turn()),
          board.moves() / 100.0f,
          static_cast<float>(board.king_and_oo_rook_not_moved<WHITE>()),
          static_cast<float>(board.king_and_ooo_rook_not_moved<WHITE>()),
          static_cast<float>(board.king_and_oo_rook_not_moved<BLACK>()),
          static_cast<float>(board.king_and_ooo_rook_not_moved<BLACK>()),
          board.fifty_move_rule() / 100.0f};
}

StateFeatures encodeFeatures(const Node *node) {
  static const Position start(START_FEN);
  StateFeatures features;
  features.scalars = encodeScalars(node ? node->position : start);
  for (int i = 0; i < HISTORY_BOARDS; ++i) {
    encodeBoard(node ? node->position : start,
                features.bitboards.data() + i * 14);
    node = node ? node->parent : nullptr;
  }
  return features;
}

static torch::Tensor expandFeatures(const StateFeatures &features,
                                    const torch::Device &device) {
  auto state = torch::empty({INPUT_PLANES, 8, 8},
                            torch::TensorOptions().dtype(torch::kFloat32));
  auto *out = state.data_ptr<float>();
  for (const uint64_t bits : features.bitboards) {
    for (int square = 0; square < 64; ++square) {
      *out++ = static_cast<float>((bits >> square) & 1ULL);
    }
  }
  for (const float scalar : features.scalars) {
    std::fill_n(out, 64, scalar);
    out += 64;
  }
  return state.to(device);
}

torch::Tensor createState(const Node *node, const torch::Device &device) {
  return expandFeatures(encodeFeatures(node), device);
}

torch::Tensor createState(const History &boards, const torch::Device &device) {
  StateFeatures features;
  features.scalars = encodeScalars(boards[0]);
  for (int i = 0; i < HISTORY_BOARDS; ++i) {
    encodeBoard(boards[i], features.bitboards.data() + i * 14);
  }
  return expandFeatures(features, device);
}