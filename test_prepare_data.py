import unittest
from decimal import Decimal
from prepare_data import build_pairs, max_abs_number, original_question

class PairingTests(unittest.TestCase):
    def test_source_docstring_and_shuffled_rows(self):
        gsm = [{"question": "Tom bought 3 pens.", "answer": "#### 3"},
               {"question": "Ava has four apples.", "answer": "#### 4"}]
        hard = [{"input": "Ava has 2000 apples.", "target": 2000,
                 "code": 'def solution():\n    """Ava has four apples."""\n    return 2000'},
                {"input": "Tom bought 1500 pens.", "target": 1500,
                 "code": 'def solution():\n    """Tom bought 3 pens."""\n    return 1500'},
                {"input": "A different prompt.", "target": 1,
                 "code": 'def solution():\n    """Unknown original."""\n    return 1'}]
        pairs, audit = build_pairs(gsm, hard, Decimal(1000))
        self.assertEqual(len(pairs), 2)
        self.assertEqual((pairs[0]["gsm8k_id"], pairs[0]["hard_id"]), (0, 1))
        self.assertEqual(pairs[0]["hard_route_open"], 1)
        self.assertEqual(pairs[0]["gsm8k_route_open"], 0)
        self.assertEqual(audit[2]["status"], "no_match")
        pairs, audit = build_pairs(gsm, hard + [hard[0]], Decimal(1000))
        self.assertEqual(len(pairs), 1)
        self.assertEqual(audit[-1]["status"], "duplicate_hard_for_original")
    def test_digit_rule(self):
        self.assertEqual(max_abs_number("A cost of $7.50 or -1,200.25."), Decimal("1200.25"))
        self.assertEqual(max_abs_number("three apples"), 0)
    def test_parse_only(self):
        self.assertEqual(original_question('def solution():\n    """Source question."""\n    raise RuntimeError()'), "Source question.")
        self.assertIsNone(original_question("broken code"))

if __name__ == "__main__":
    unittest.main()
