// CPU createState (63-plane encoder) spot checks: piece planes must equal
// the bitboards, repetition/castling/clocks planes match the current perspective.
#include "test_util.h"

using namespace Midnight;

int main() {
  const torch::Device dev(torch::kCPU);

  // 1. START_FEN: 32 pieces, all four castling rights, white to move,
  //    zero clocks, no repetition.
  {
    Node *root = testutil::makeNode(START_FEN);
    auto hist = constructHistory(root);
    torch::Tensor planes = createState(hist, dev);
    REQUIRE_EQ(planes.size(0), 63L);
    auto a = planes.accessor<float, 3>();

    long material = 0;
    for (int c = 0; c < 2; c++) {
      for (int t = 0; t < 6; t++) {
        uint64_t bb = hist[0].pieces[t + c * 8];
        long ones = 0;
        for (int r = 0; r < 8; r++) {
          for (int f = 0; f < 8; f++) {
            const float expect = ((bb >> (r * 8 + f)) & 1ULL) ? 1.0f : 0.0f;
            REQUIRE(a[c * 6 + t][r][f] == expect);
            ones += (expect == 1.0f);
          }
        }
        material += ones;
      }
    }
    REQUIRE_EQ(material, 32L);

    // board-0 repetition planes are empty for a fresh position
    REQUIRE(planes[12].sum().item<float>() == 0.0f);
    REQUIRE(planes[13].sum().item<float>() == 0.0f);
    // The reserved turn plane is zero for both colors.
    REQUIRE(planes[56].sum().item<float>() == 0.0f);
    // move counter (57) and fifty-move (62): zero
    REQUIRE(planes[57].sum().item<float>() == 0.0f);
    REQUIRE(planes[62].sum().item<float>() == 0.0f);
    // castling planes 58..61 all ones
    for (int p = 58; p <= 61; p++) {
      REQUIRE(planes[p].sum().item<float>() == 64.0f);
    }
    delete root;
  }

  // 2. Black to move, counters set, castling intact.
  {
    Node *root = testutil::makeNode("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 6 4");
    auto hist = constructHistory(root);
    torch::Tensor planes = createState(hist, dev);

    REQUIRE(planes[56].sum().item<float>() == 0.0f);  // Black is canonical White.
    REQUIRE((planes[57] == 0.07f).all().item<bool>()); // fullmove 4, black to move
    REQUIRE((planes[62] == 0.06f).all().item<bool>());
    for (int p = 58; p <= 61; p++) {
      REQUIRE(planes[p].sum().item<float>() == 64.0f);
    }
    delete root;
  }

  // 3. Knight dance: twofold after the first cycle, threefold after the second.
  {
    Position pos(START_FEN);
    pos.play<WHITE>(Move(g1, f3));
    pos.play<BLACK>(Move(g8, f6));
    pos.play<WHITE>(Move(f3, g1));
    pos.play<BLACK>(Move(f6, g8));
    Node parent(nullptr, {}, pos);
    pos.play<WHITE>(Move(g1, f3));
    pos.play<BLACK>(Move(g8, f6));
    pos.play<WHITE>(Move(f3, g1));
    pos.play<BLACK>(Move(f6, g8));
    REQUIRE(pos.has_repetition(Position::TWO_FOLD));
    REQUIRE(pos.has_repetition(Position::THREE_FOLD));
    Node node(&parent, {}, pos);
    const auto planes = createState(&node, dev);
    REQUIRE((planes[12] == 1.0f).all().item<bool>());
    REQUIRE((planes[13] == 1.0f).all().item<bool>());
    REQUIRE((planes[26] == 1.0f).all().item<bool>());
    REQUIRE((planes[27] == 0.0f).all().item<bool>());
  }

  // 4. History depth: a 2-node chain -> board 1 mirrors the parent
  //    position, boards 2..3 fall back to START_FEN.
  {
    const std::string fen = "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 6 4";
    Node *leaf = testutil::makeChain(fen, 2);
    auto hist = constructHistory(leaf);
    // board 1 mirrors the parent position; boards 2..3 fall back to START
    REQUIRE(hist[1].hash() == Midnight::Position(fen).hash());
    REQUIRE(hist[2].hash() == Midnight::Position(Midnight::START_FEN).hash());
    // board-1 12 piece planes == 2 rooks + king per side (6 pieces)
    torch::Tensor planes = createState(hist, dev);
    long b1 = 0;
    for (int c = 0; c < 2; c++) {
      for (int t = 0; t < 6; t++) {
        b1 += static_cast<long>(planes[14 + c * 6 + t].sum().item<float>());
      }
    }
    REQUIRE_EQ(b1, 6L);
    delete testutil::chainTop(leaf);
  }

  // 5. Check every cell in every plane, with distinct real histories and
  // independent expectations for all four asymmetric castling flags.
  {
    Node early(nullptr, {}, Position("r3k2r/6p1/8/8/8/8/1P6/R3K2R w Kq - 3 5"));
    Node late(&early, {}, Position("r3k2r/7p/8/8/8/8/P7/R3K2R b Qk - 9 12"));
    const auto planes = createState(&late, dev);
    REQUIRE(planes.sizes() == torch::IntArrayRef({INPUT_PLANES, 8, 8}));
    REQUIRE(planes.dtype() == torch::kFloat32);
    REQUIRE(planes.is_contiguous());
    REQUIRE(planes.equal(createState(constructHistory(&late), dev)));
    const auto a = planes.accessor<float, 3>();
    const Position start(START_FEN);
    const Position *expected[] = {&late.board(), &early.board(), &start, &start};
    const float scalars[] = {0.0f, 0.23f, 1.0f, 0.0f, 0.0f, 1.0f, 0.09f};
    for (int sq = 0; sq < 64; ++sq) {
      const int rank = sq / 8;
      const int file = sq % 8;
      for (int t = 0; t < HISTORY_BOARDS; ++t) {
        const Piece p = expected[t]->piece_at(Square((7 - rank) * 8 + file));
        for (int color = 0; color < 2; ++color) {
          for (int type = 0; type < 6; ++type) {
            REQUIRE_EQ(a[t * 14 + color * 6 + type][rank][file],
                       static_cast<float>(p == Piece((1 - color) * 8 + type)));
          }
        }
        REQUIRE_EQ(a[t * 14 + 12][rank][file], 0.0f);
        REQUIRE_EQ(a[t * 14 + 13][rank][file], 0.0f);
      }
      for (int i = 0; i < 7; ++i) {
        REQUIRE_EQ(a[HISTORY_BOARDS * 14 + i][rank][file], scalars[i]);
      }
    }
  }

  printf("test_state_cpu OK\n");
  return 0;
}
