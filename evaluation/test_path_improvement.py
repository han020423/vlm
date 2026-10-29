"""정상 통로 오판을 미판정으로 치환하거나 차단을 놓치는 후보를 채택하지 않는다."""

import unittest
from evaluation.verify_path_improvement import passes_accuracy_gate, path_metrics


def condition(clear, blocked):
    return {"confusion": {"path": {"clear": clear, "blocked_suspected": blocked}},
            "failed": 0, "each_field_70_pass": True}


class PathImprovementTest(unittest.TestCase):
    def test_both_error_types_must_improve(self):
        baseline = condition({"clear": 36, "blocked_suspected": 7}, {"clear": 5, "blocked_suspected": 2})
        improved = condition({"clear": 40, "blocked_suspected": 3}, {"clear": 2, "blocked_suspected": 5})
        always_clear = condition({"clear": 43}, {"clear": 7})
        abstaining = condition({"clear": 36, "blocked_suspected": 3, "unknown": 4},
                               {"clear": 2, "blocked_suspected": 5})
        self.assertTrue(passes_accuracy_gate(improved, baseline))
        self.assertFalse(passes_accuracy_gate(always_clear, baseline))
        self.assertFalse(passes_accuracy_gate(abstaining, baseline))
        self.assertAlmostEqual(path_metrics(improved)["precision"], 5/8)


if __name__ == "__main__":
    unittest.main()
