import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from elo_report import anchored_fit, delta, interval, match_data


def game(round_id, white, black, winner, termination='normal', fen='opening'):
    return (
        f'[Event "Test"]\n[Round "{round_id}"]\n[White "{white}"]\n[Black "{black}"]\n'
        f'[Result "{winner}"]\n[FEN "{fen}"]\n[Termination "{termination}"]\n\n'
        f'1. e4 e5 {winner}\n\n'
    )


class EloTest(unittest.TestCase):
    def test_pgn_uses_only_complete_matching_color_swaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            pgn = Path(tmp) / 'games.pgn'
            pgn.write_text(
                game(1, 'dnn', 'ref', '1-0') + game(1, 'ref', 'dnn', '0-1')
                + game(2, 'dnn', 'ref', '1/2-1/2') + game(2, 'ref', 'dnn', '1-0', 'illegal move')
                + game(3, 'dnn', 'ref', '0-1') + game(3, 'ref', 'dnn', '0-1', fen='different')
                + game(4, 'dnn', 'ref', '0-1').split('1. e4')[0]
            )
            self.assertEqual(match_data(pgn, 'dnn', 'ref'), (6, 1, [('opening', 1., 1.)]))

    def test_pgn_ignores_comment_results_and_counts_explicit_abort(self):
        with tempfile.TemporaryDirectory() as tmp:
            pgn = Path(tmp) / 'games.pgn'
            pgn.write_text(
                game(1, 'dnn', 'ref', '*', 'abandoned')
                + game(2, 'dnn', 'ref', '1-0').split('1. e4')[0]
                + '1. e4 (1. d4 1-0) { partial comment ending in 1-0\n'
            )
            self.assertEqual(match_data(pgn, 'dnn', 'ref'), (1, 1, []))

    def test_shutout_has_bound_but_no_finite_point_estimate(self):
        self.assertIsNone(delta(0.))
        lo, hi = interval([0.] * 8)
        self.assertEqual(lo, 0.)
        self.assertAlmostEqual(hi, 1-.05**(1/8))
        self.assertEqual(anchored_fit({'opening': [(349, 0.), (907, 0.)]})['rating'], None)

    def test_balanced_symmetric_anchors(self):
        blocks = {str(i): [(400, 1.), (800, 0.)] for i in range(8)}
        self.assertEqual(anchored_fit(blocks), {'rating': 600., 'interval': [None, None]})
        self.assertAlmostEqual(delta(.5), 0.)


if __name__ == '__main__':
    unittest.main()
