import json
import unittest

from arabic_sentiment.prepare import SMOKE_LIMITS, prepare


def row(text, label="pos"):
    return {"tweet": text, "label": label}


def fixture(prefix, n):
    return [row(f"{prefix} {i}", " POS " if i % 4 else "neg") for i in range(n)]


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.train = fixture("تدريب", 400)
        self.test = fixture("اختبار", 80)

    def run_mode(self, mode="smoke", **kwargs):
        return prepare(self.train, self.test, revision="a"*40, mode=mode, **kwargs)

    def test_freeze(self):
        smoke, manifest = self.run_mode()
        self.train.reverse()
        self.test.reverse()
        self.assertEqual((smoke, manifest), self.run_mode())
        full, report = self.run_mode("full")
        self.assertEqual([len(v) for v in full.values()], [360, 40, 80])
        for name, rows in smoke.items():
            self.assertEqual(len(rows), SMOKE_LIMITS[name])
            self.assertLessEqual(set(rows), set(full[name]))
            self.assertEqual(manifest["splits"][name]["labels"]["neg"], len(rows)//4)
        self.assertNotIn("تدريب", json.dumps(report, ensure_ascii=False))
        self.assertNotEqual(self.run_mode(seed=7)[0]["validation"], smoke["validation"])
        self.assertTrue(all(x.startswith("تدريب") for x, _ in full["validation"]))

    def test_leakage_and_audit(self):
        self.train += [row("اختبار   0"), row("اختبـار 1"), row("جميل"),
                       row("جَمِيل", "neg"), row(None), row("س", "unknown"),
                       row("تدريب 2"), row("غامض")]
        self.test += [row("غامض"), row("غامض", "neg"), row("اختبار 2")]
        splits, report = self.run_mode("full")
        self.assertEqual([len(v) for v in splits.values()], [360, 40, 80])
        self.assertIn(("اختبار 0", "neg"), splits["test"])
        for key in ("cross.near_rows", "train.invalid_label", "train.invalid_text",
                    "train.conflict_groups", "test.conflict_groups",
                    "train.dropped_duplicate", "test.dropped_duplicate"):
            self.assertEqual(report["audit"][key], 1, key)
        self.assertEqual(report["audit"]["cross.dropped_train"], 3)
        self.assertEqual(report["audit"]["cross.conflict_groups"], 2)

    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            prepare(self.train, self.test, revision="main")
        for invalid in ([{}], [], [row("جيد")], fixture("قليل", 3)):
            self.train = invalid
            with self.assertRaises(ValueError):
                self.run_mode()
        self.train = fixture("تدريب", 400)
        self.test = [row("جيد")]
        with self.assertRaises(ValueError):
            self.run_mode()
