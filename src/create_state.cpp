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
    board = node ? node->board() : start;
    node = node ? node->parent : nullptr;
  }
  return history;
}

static void encodeBoard(const Position &board, bool flip, uint64_t *planes) {
  if (flip) {
    // One byte per rank (a1 is the low bit). Reverse the rank bytes, not
    // the bits within each rank, so files and castling sides stay fixed.
    // The compiler lowers this to a native byte-swap instruction.
    for (int piece = 0; piece < 6; ++piece) {
      planes[piece] = __builtin_bswap64(board.pieces[BLACK * 8 + piece]);
      planes[6 + piece] = __builtin_bswap64(board.pieces[WHITE * 8 + piece]);
    }
  } else {
    std::copy_n(board.pieces.data() + WHITE * 8, 6, planes);
    std::copy_n(board.pieces.data() + BLACK * 8, 6, planes + 6);
  }
  constexpr auto full = std::numeric_limits<uint64_t>::max();
  planes[12] = board.has_repetition(Position::TWO_FOLD) ? full : 0;
  planes[13] = board.has_repetition(Position::THREE_FOLD) ? full : 0;
}

static std::array<float, 7> encodeScalars(const Position &board, bool flip) {
  const float whiteShort = board.king_and_oo_rook_not_moved<WHITE>();
  const float whiteLong = board.king_and_ooo_rook_not_moved<WHITE>();
  const float blackShort = board.king_and_oo_rook_not_moved<BLACK>();
  const float blackLong = board.king_and_ooo_rook_not_moved<BLACK>();
  // The first plane is reserved (the player to move is always canonical White).
  return {0.0f, board.moves() / 100.0f,
          flip ? blackShort : whiteShort, flip ? blackLong : whiteLong,
          flip ? whiteShort : blackShort, flip ? whiteLong : blackLong,
          board.fifty_move_rule() / 100.0f};
}

StateFeatures encodeFeatures(const Node *node) {
  static const Position start(START_FEN);
  const Position &current = node ? node->board() : start;
  const bool flip = current.turn() == BLACK;
  StateFeatures features;
  features.scalars = encodeScalars(current, flip);
  for (int i = 0; i < HISTORY_BOARDS; ++i) {
    // All history uses the current player's perspective, not each past turn.
    encodeBoard(node ? node->board() : start, flip,
                features.bitboards.data() + i * 14);
    node = node ? node->parent : nullptr;
  }
  return features;
}

torch::Tensor expandFeatures(const StateFeatures &features,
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
  const bool flip = boards[0].turn() == BLACK;
  features.scalars = encodeScalars(boards[0], flip);
  for (int i = 0; i < HISTORY_BOARDS; ++i) {
    encodeBoard(boards[i], flip, features.bitboards.data() + i * 14);
  }
  return expandFeatures(features, device);
}
