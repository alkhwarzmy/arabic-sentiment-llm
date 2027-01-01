import unittest

from arabic_sentiment.data import assert_disjoint_splits, canonical_text, overlap_counts


class SplitTests(unittest.TestCase):
    def test_normalized_overlap_counts_distinct_matches(self):
        splits = {"train": ["يوم جميل", "يوم جميل"], "validation": ["يوم  جميل"],
                  "test": ["يوم صعب"]}
        self.assertEqual(overlap_counts(splits), {
            ("train", "validation"): 1, ("train", "test"): 0, ("validation", "test"): 0
        })
        with self.assertRaisesRegex(ValueError, "train/validation"):
            assert_disjoint_splits(splits)

    def test_disjoint_and_preserve_negation(self):
        self.assertNotEqual(canonical_text("أحب هذا"), canonical_text("لا أحب هذا"))
        assert_disjoint_splits({"train": ["رائع"], "validation": ["جيد"], "test": ["سيئ"]})

    def test_empty_text_is_rejected(self):
        for value in (" ", None):
            with self.subTest(text=value):
                with self.assertRaises(ValueError):
                    canonical_text(value)


if __name__ == "__main__":
    unittest.main()
