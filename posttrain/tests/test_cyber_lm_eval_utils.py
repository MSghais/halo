"""Cyber lm-eval target helpers accept Hub letter case."""

import unittest

from posttrain.hub.tasks.cyber.utils import cti_mcq_target, cybermetric_target, secqa_target


class LetterTargetTests(unittest.TestCase):
    def test_cti_mcq_accepts_lowercase_gt(self):
        self.assertEqual(cti_mcq_target({"GT": "b"}), 1)
        self.assertEqual(cti_mcq_target({"GT": "A"}), 0)

    def test_secqa_and_cybermetric_uppercase(self):
        self.assertEqual(secqa_target({"Answer": "c"}), 2)
        self.assertEqual(cybermetric_target({"solution": "D"}), 3)


if __name__ == "__main__":
    unittest.main()
