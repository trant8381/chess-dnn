import unittest

from analyze_predictor_waits import timeline_totals


class PredictorWaitsTest(unittest.TestCase):
    def test_distinguishes_queue_starvation_delayed_submission_and_busy_backlog(self):
        queue = [{'host_ns': 0, 'depth': 0}, {'host_ns': 10, 'depth': 2},
                 {'host_ns': 40, 'depth': 0}, {'host_ns': 70, 'depth': 1}]
        batches = [{'claimed_ns': 40, 'dispatch_start_ns': 50}]
        ns = timeline_totals(0, 80, queue, [(20, 40), (60, 75)],
                             [(30, 45), (75, 80)], batches, [(60, 80)])
        self.assertEqual(ns['idle_no_pending_evaluation'], 10)
        self.assertEqual(ns['idle_queue_nonempty'], 10)
        self.assertEqual(ns['idle_queue_empty_but_staged'], 5)
        self.assertEqual(ns['idle_queue_empty_but_dispatched'], 10)
        self.assertEqual(ns['busy_backlog'], 30)
        self.assertEqual(ns['busy_no_backlog'], 15)
        self.assertEqual(ns['kernel_busy_backlog'], 25)
        self.assertEqual(ns['queue_depth_ns'], 70)
        self.assertEqual(ns['queue_nonempty'], 40)


if __name__ == '__main__':
    unittest.main()
