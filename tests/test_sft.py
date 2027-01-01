import tempfile
import unittest
from importlib.util import find_spec

from arabic_sentiment import sft


class Tokenizer:
    eos_token_id = 2

    def encode(self, label, add_special_tokens):
        assert not add_special_tokens
        return [3, 4] if label == "pos" else [5]

    def apply_chat_template(self, messages, **kwargs):
        return [6] * len(messages[-1]["content"]) + [7]


class MaskTests(unittest.TestCase):
    def test_long_and_short(self):
        a = sft.encode(Tokenizer(), "طويل" * 500, "pos")
        b = sft.encode(Tokenizer(), "س", "neg")
        self.assertLessEqual(len(a["input_ids"]), 256)
        self.assertEqual(a["input_ids"][-4:], [7, 3, 4, 2])
        batch = sft.collate([a, b], 2)
        for labels, target in zip(batch["labels"], [[3, 4, 2], [5, 2]]):
            self.assertEqual(labels, [-100] * (len(labels) - len(target)) + target)
        self.assertEqual(batch["attention_mask"][1][0], 0)

    def test_invalid_target(self):
        tokenizer = Tokenizer()
        with self.assertRaises(ValueError):
            sft.encode(tokenizer, "س", "unknown")
        tokenizer.encode = lambda *args, **kwargs: [3] * 4
        with self.assertRaises(ValueError):
            sft.encode(tokenizer, "س", "neg")

    def test_no_promotion_on_regression(self):
        base = dict(macro_f1=.7, accuracy=.7, invalid_rate=0)
        better = dict(base, macro_f1=.8, accuracy=.8)
        self.assertIsNone(sft.select(base, {8: dict(better, accuracy=.7),
                                             16: dict(better, invalid_rate=.1)}))
        self.assertEqual(sft.select(base, {8: better, 16: better}), 8)
        self.assertEqual(sft.select(base, {8: better, 16: dict(better, macro_f1=.9)}), 16)


@unittest.skipUnless(all(find_spec(p) for p in ("torch", "peft", "transformers")),
                     "requires optional training packages")
class AdapterTests(unittest.TestCase):
    def test_tiny_qwen_train_reload_and_loss(self):
        import torch
        from peft import PeftModel
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from arabic_sentiment.qlora import attach, loss_sum, tokens, train_epoch

        config = Qwen2Config(vocab_size=16, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=4,
                             num_key_value_heads=2, tie_word_embeddings=True)
        rows = [sft.encode(Tokenizer(), "أ", "pos"), sft.encode(Tokenizer(), "ببب", "neg")]
        batch = {k: torch.tensor(v) for k, v in sft.collate(rows, 0).items()}
        for rank in (8, 16):
            torch.manual_seed(42)
            base = Qwen2ForCausalLM(config)
            original = {k: v.clone() for k, v in base.state_dict().items()}
            model = attach(base, rank).eval()
            with torch.no_grad():
                before = model(**batch).loss
                actual = loss_sum(model, rows, 0, "cpu") / tokens(rows)
                torch.testing.assert_close(actual, before)
            from pathlib import Path
            with tempfile.TemporaryDirectory() as folder:
                checkpoint = Path(folder) / "state.pt"
                stats = train_epoch(model, rows, rows, 0, "cpu", torch.float32, checkpoint)
                with torch.no_grad():
                    for p in model.parameters():
                        if p.requires_grad:
                            p.zero_()
                resumed = train_epoch(model, rows, rows, 0, "cpu", torch.float32, checkpoint)
                self.assertEqual(stats["validation_loss"], resumed["validation_loss"])
            after = model(**batch).loss.detach()
            self.assertNotEqual(before.item(), after.item())
            with tempfile.TemporaryDirectory() as root:
                model.save_pretrained(root, save_embedding_layers=False)
                fresh = Qwen2ForCausalLM(config)
                fresh.load_state_dict(original)
                restored = PeftModel.from_pretrained(fresh, root).eval()
                torch.testing.assert_close(restored(**batch).loss, after)
