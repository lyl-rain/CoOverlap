"""Regression checks for deadline filtering, plan ordering and boundary fallback."""
import unittest

from candidate_evaluator import Evaluator, Overheads, Timing
from candidate_generator import END, FIXED, RETURN, STEPWISE, Candidate, generate
from model_plan_selector import Selector


def edge(a, b, joint, publish, expert=None):
    c = Candidate(a, b, (b - max(1, a),) if b > max(1, a) else (), 2, FIXED)
    return Timing(c, expert if expert is not None else joint, publish, joint, publish,
                  joint, publish, None, (), False, "not_applicable", None, 0, FIXED)


class PlannerTests(unittest.TestCase):
    def test_publish_uses_final_vlm_event_with_fixed_releases(self):
        options = [edge(0, 1, 100, 90), edge(0, 2, 180, 150),
                   edge(1, 3, 150, 149), edge(2, 3, 185, 20)]
        best = Selector(options, end=3).solve(period=190, margin=3)[-1]
        self.assertEqual(best.edges, (options[1], options[3]))
        self.assertEqual(best.publish, 210)
        self.assertEqual(best.slack, 2)

    def test_best_prefix_keeps_more_slack_instead_of_early_vlm_finish(self):
        fast_prefix = edge(0, 1, 185, 10)
        safe_prefix = edge(0, 1, 140, 90)
        last = edge(1, 2, 150, 70)
        best = Selector((fast_prefix, safe_prefix, last), end=2).solve(190, 3)[-1]
        self.assertEqual(best.edges, (safe_prefix, last))
        self.assertEqual(best.slack, 37)

    def test_shortest_path_and_independent_expert_deadline(self):
        direct = edge(0, 2, 185, 150, expert=175)
        prefix = edge(0, 1, 175, 100, expert=170)
        last = edge(1, 2, 174, 30, expert=169)
        solve = Selector((direct, prefix, last), end=2).solve
        self.assertEqual(solve(190, 3)[-1].edges, (direct,))
        self.assertEqual(solve(190, 3, expert_deadline=174)[-1].edges, (prefix, last))
        self.assertIsNone(solve(190, 3, expert_deadline=174, expert_margin=5)[-1])

    def test_candidate_chain_and_modes(self):
        candidates = list(generate({}))
        self.assertEqual(len({c.key for c in candidates}), len(candidates))
        self.assertTrue(all(0 <= c.start < c.end <= END for c in candidates))
        for c in candidates:
            self.assertEqual(sum(c.pg_parts), c.end_layer - c.start_layer)
            self.assertEqual(c.segments[0][0] == "sig", c.start == 0)
            if c.mode == RETURN:
                self.assertGreaterEqual(len(c.segments), 2)


class BoundaryTests(unittest.TestCase):
    def test_return_uses_first_boundary_strictly_outside_uncertainty(self):
        class SyntheticEvaluator(Evaluator):
            def gpu_timeline(self, segments, q, gap=0, unlock_at=None):
                return 100, 120 if unlock_at else 160, (102, 105, 120 if unlock_at else 160)

        overheads = Overheads(0, 0, 0, 0, 0, {STEPWISE: 0, RETURN: 0})
        candidate = Candidate(0, 4, (1, 2), 2, RETURN)
        positive = SyntheticEvaluator(None, None, None, None, overheads, epsilon=2).evaluate(candidate)
        self.assertEqual(positive.boundary_deltas, (2, 5))
        self.assertEqual(positive.return_boundary_after, 2)
        self.assertEqual(positive.returned_blocks, 1)
        self.assertEqual(positive.pred_joint, 120)
        uncertain = SyntheticEvaluator(None, None, None, None, overheads, epsilon=5).evaluate(candidate)
        self.assertEqual(uncertain.return_status, "uncertain")
        self.assertEqual(uncertain.prediction_mode, STEPWISE)
        self.assertEqual(uncertain.pred_joint, 160)
        self.assertFalse(uncertain.return_available)


if __name__ == "__main__":
    unittest.main()
