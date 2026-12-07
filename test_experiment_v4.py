import unittest
from decimal import Decimal
from pathlib import Path

import experiment_v4
import prepare_data


class V4RoutingTests(unittest.TestCase):
    def test_numbers_before_punctuation_commas(self):
        cases = (
            ("the number of dogs is 8534066, how many pets", "8534066"),
            ("1,234, how many", "1234"),
            ("-1,234,567.89, then", "1234567.89"),
            ("The cost was +1,234.50,next came tax.", "1234.50"),
            ("There are 20 apples.", "20"),
            ("There are three apples.", "0"),
        )
        for question, expected in cases:
            for parser in (experiment_v4.max_abs_number, prepare_data.max_abs_number):
                with self.subTest(question=question, parser=parser.__module__):
                    self.assertEqual(parser(question), Decimal(expected))

    def test_adaptive_routing_at_threshold_before_comma(self):
        threshold = Decimal(1000)
        self.assertTrue(experiment_v4.route("adaptive_tool", "There are 1000, in all.", threshold))
        self.assertFalse(experiment_v4.route("adaptive_tool", "There are 999, in all.", threshold))

    def test_formal_routes_on_frozen_pairs(self):
        pairs = experiment_v4.jsonl_read(Path(__file__).parent / "data" / "formal_pairs.jsonl")
        self.assertEqual(len(pairs), 100)
        threshold = Decimal(1000)
        for version, expected_open in (("gsm8k", 7), ("hard", 100)):
            with self.subTest(version=version):
                observed = sum(
                    experiment_v4.route("adaptive_tool", pair[f"{version}_question"], threshold)
                    for pair in pairs
                )
                self.assertEqual(observed, expected_open)


if __name__ == "__main__":
    unittest.main()
