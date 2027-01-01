import unittest
from importlib.util import find_spec

from arabic_sentiment import inference
from arabic_sentiment.baselines import linear, majority, validation_data
from arabic_sentiment.corpus import REVISION
from arabic_sentiment.prepare import prepare


class Template:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.messages = messages
        assert tokenize and add_generation_prompt
        return list(range(sum(len(m["content"]) for m in messages))) + [999]


class Baselines(unittest.TestCase):
    def setUp(self):
        self.rows = [{"tweet": f"مثال {i}", "label": ("neg", "pos")[i % 2]}
                     for i in range(40)]
        held = [{"tweet": f"محجوز {i}", "label": ("neg", "pos")[i % 2]}
                for i in range(10)]
        self.splits, self.manifest = prepare(self.rows, held, revision=REVISION)

    def test_restore_without_test_rows(self):
        train, val = validation_data(self.manifest, reversed(self.rows))
        self.assertEqual(train, self.splits["train"])
        self.assertEqual(val, self.splits["validation"])
        examples = inference.examples_from_train(train)
        self.assertEqual([label for _, label in examples], ["neg", "pos"])
        self.assertTrue(set(examples) <= set(train))
        self.assertTrue(set(examples).isdisjoint(val))

    def test_manifest_tampering(self):
        splits = self.manifest["splits"]
        splits["train"]["sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "checksum"):
            validation_data(self.manifest, self.rows)
        splits["test"]["ids"].append(splits["validation"]["ids"][0])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            validation_data(self.manifest, self.rows)

    def test_budget_and_template(self):
        template = Template()
        ids = inference.prompt_ids(template, "طويل" * 500)
        self.assertLessEqual(len(ids) + inference.MAX_NEW, inference.MAX_LENGTH)
        self.assertEqual(ids[-1], 999)
        self.assertTrue(template.messages[-1]["content"].endswith("التصنيف:"))
        inference.prompt_ids(template, "هدف", [("سيئ", "neg"), ("جميل", "pos")])
        self.assertEqual([m["role"] for m in template.messages],
                         ["system", "user", "assistant", "user", "assistant", "user"])
        with self.assertRaises(ValueError):
            inference.prompt_ids(template, "هدف", [("م" * 300, "pos")])

    def test_majority(self):
        self.assertEqual(majority([("س", "pos"), ("ص", "neg")], ["ع"]), ["neg"])

    @unittest.skipUnless(find_spec("sklearn"), "requires scikit-learn")
    def test_linear(self):
        self.assertEqual(linear([("جميل", "pos"), ("سيئ", "neg")], ["سيئ", "جميل"]),
                         ["neg", "pos"])

    @unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "requires Qwen extras")
    def test_generated_suffix_only(self):
        import torch
        from transformers import BatchEncoding
        from unittest.mock import Mock

        tokenizer = Mock(eos_token_id=1, pad_token_id=0)
        tokenizer.apply_chat_template.side_effect = [[2, 3], [3]]
        tokenizer.pad.return_value = BatchEncoding({
            "input_ids": torch.tensor([[2, 3], [0, 3]]),
            "attention_mask": torch.tensor([[1, 1], [0, 1]]),
        })
        tokenizer.batch_decode.return_value = ["neg", "unknown"]
        model = Mock()
        model.get_input_embeddings.return_value.weight.device = torch.device("cpu")
        model.generate.return_value = torch.tensor([[2, 3, 4, 1], [0, 3, 5, 1]])
        self.assertEqual(inference.generate(model, tokenizer, ["أ", "ب"]), ["neg", "unknown"])
        self.assertEqual(tokenizer.pad.call_args.kwargs["padding_side"], "left")
        self.assertEqual(tokenizer.batch_decode.call_args.args[0].tolist(), [[4, 1], [5, 1]])
        self.assertFalse(model.generate.call_args.kwargs["generation_config"].do_sample)
