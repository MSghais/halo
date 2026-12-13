"""Physics answer comparisons retain dimensions, prefixes and unit case."""

import unittest

from posttrain.synth.check import compare_answers, is_checkable_answer


class QuantityComparisonTests(unittest.TestCase):
    def test_incompatible_dimensions_and_scales(self):
        for predicted, gold in [("1 m", "1 s"), ("10 N", "10 J"), ("1 m", "1 km"),
                                ("1 ms", "1 Ms"), ("12 N", "12"), ("1 eV", "2 eV"), ("1 nm", "2 nm")]:
            with self.subTest(predicted=predicted, gold=gold):
                self.assertEqual(compare_answers(predicted, gold), ("mismatch", "numeric"))

    def test_quantity_labels_cannot_bypass_dimensions(self):
        self.assertEqual(compare_answers("E = 1 joules", "E = 1 meters"), ("mismatch", "numeric"))
        self.assertEqual(compare_answers("E = 1 N", "E = 1 J"), ("mismatch", "numeric"))
        self.assertEqual(compare_answers("d = 100 cm", "d = 1 m"), ("match", "numeric"))

    def test_equivalent_quantities(self):
        for predicted, gold in [("100 cm", "1 m"), ("1 kN", "1000 N"),
                                ("1 N", "1 kg*m/s^2"), ("36 km/h", "10 m/s"),
                                ("1 μs", "1e-6 s"), ("1 m^2", "10000 cm^2"),
                                ("1 kg/(m*s^2)", "1 Pa"), ("9.8 m/s^2", "9.81 m/s^2"),
                                (r"\(1.1\times 10^{4}\ \text{m}\)", "11 km"),
                                (r"9.8\,\mathrm{m}\,\mathrm{s}^{-2}", "9.8 m/s^2"),
                                (r"9.8 \mathrm{m\,s^{-2}}", "9.8 m/s^2")]:
            with self.subTest(predicted=predicted, gold=gold):
                self.assertEqual(compare_answers(predicted, gold), ("match", "numeric"))

    def test_unsupported_units_are_not_silently_discarded(self):
        for predicted, gold in [("1 bananas", "1 bananas"), ("5 °C", "278.15 K"),
                                ("1 bogus", "1 m"), ("1 M", "1 m"), ("1e999", "1e999")]:
            with self.subTest(predicted=predicted, gold=gold):
                self.assertEqual(compare_answers(predicted, gold), ("unverifiable", "none"))
        self.assertFalse(is_checkable_answer("1 bananas"))

    def test_dimensionless_and_symbolic_answers(self):
        self.assertTrue(is_checkable_answer("1088π/15"))
        self.assertEqual(compare_answers("1088*pi/15 cubic units", "1088π/15"), ("match", "symbolic"))
        self.assertEqual(compare_answers("2 sin(x)cos(x)", r"\sin(2x)"), ("match", "symbolic"))
        self.assertEqual(compare_answers("Yes.", "yes"), ("match", "exact"))
        self.assertEqual(compare_answers("1/2", "0.5"), ("match", "symbolic"))
        self.assertEqual(compare_answers("3x", "3y"), ("mismatch", "symbolic"))
        self.assertEqual(compare_answers("3", "3x"), ("mismatch", "symbolic"))
        self.assertEqual(compare_answers("42", "42.01"), ("match", "numeric"))
        self.assertEqual(compare_answers("x^2 + 2x + 1", "(x+1)^2"), ("match", "symbolic"))


if __name__ == "__main__":
    unittest.main()
