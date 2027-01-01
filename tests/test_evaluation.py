import unittest

from arabic_sentiment.evaluation import INVALID, evaluate_predictions, parse_prediction


class EvaluationTests(unittest.TestCase):
    def test_strict_parser_accepts_labels_only(self):
        self.assertEqual(parse_prediction(" POS\n"), "pos")
        self.assertEqual(parse_prediction("neg"), "neg")
        for answer in ("pos or neg", "not pos", "The answer is pos", "positive", "", None):
            with self.subTest(answer=answer):
                self.assertEqual(parse_prediction(answer), INVALID)

    def test_invalid_predictions_are_not_dropped(self):
        metrics = evaluate_predictions(["neg", "pos", "pos", "neg"],
                                       ["neg", "neg", "pos", "pos or neg"])
        self.assertEqual(metrics["confusion"]["matrix"], [[1, 0, 1], [1, 1, 0]])
        self.assertEqual(sum(map(sum, metrics["confusion"]["matrix"])), 4)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["invalid_rate"], 0.25)
        self.assertEqual(metrics["format_compliance"], 0.75)
        self.assertAlmostEqual(metrics["macro_f1"], (0.5 + 2 / 3) / 2)

    def test_zero_division_and_bad_inputs(self):
        metrics = evaluate_predictions(["neg", "pos"], ["?", "?"])
        self.assertEqual(metrics["macro_f1"], 0)
        self.assertEqual(metrics["invalid_rate"], 1)
        for gold, pred in [([], []), (["neg"], []), (["neutral"], ["pos"])]:
            with self.subTest(gold=gold, pred=pred):
                with self.assertRaises(ValueError):
                    evaluate_predictions(gold, pred)


if __name__ == "__main__":
    unittest.main()
