import unittest

from arabic_sentiment.comparison import candidate, examples


class ComparisonTests(unittest.TestCase):
    def test_validation_only(self):
        base = dict(macro_f1=.8, accuracy=.8, invalid_rate=0)
        report = dict(mode="full", complete=True, selected_rank=None, base=base,
                      ranks={"8": {"metrics": base}, "16": {"metrics": dict(base, accuracy=.7)}})
        self.assertEqual(candidate(report), 8)
        report["ranks"]["16"]["metrics"] = dict(base, accuracy=.9, macro_f1=.9)
        with self.assertRaises(ValueError):
            candidate(report)
        report["selected_rank"] = 16
        self.assertEqual(candidate(report), 16)
        report["complete"] = False
        with self.assertRaises(ValueError):
            candidate(report)

    def test_sample_is_aligned_and_independent_of_predictions(self):
        rows = [("رائع @abc", "pos"), ("سيئ", "neg")]
        outputs = {"NF4": ["neg", "?"], "Rank 8": ["pos", "neg"]}
        sample = examples(rows, outputs)
        self.assertEqual(sample[0]["NF4"], "__invalid__")
        self.assertEqual(sample[1]["Rank 8"], "pos")
        self.assertNotIn("@abc", str(sample))
        self.assertEqual(sample, examples(rows[::-1], {k: v[::-1] for k, v in outputs.items()}))
        with self.assertRaises(ValueError):
            examples(rows, {"NF4": ["neg"]})
