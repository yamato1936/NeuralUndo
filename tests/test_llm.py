"""Offline integration test: an actual (tiny, randomly initialized) causal Transformer."""
import importlib.util
import unittest

HAS_STACK = all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers"))
if HAS_STACK:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from neuralundo.llm import LiveModel, select_fast_weights


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        return " ".join(x["content"] for x in messages)

    def encode(self, text, *, add_special_tokens):
        return [2 + ord(c) % 30 for c in text[:64]]


@unittest.skipUnless(HAS_STACK, "install neuralundo[llm]")
class LiveModelTests(unittest.TestCase):
    def test_teach_undo_redo_and_fork(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        cfg = LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                          max_position_embeddings=256, bos_token_id=2, eos_token_id=1, pad_token_id=0)
        model = LlamaForCausalLM(cfg).float()
        names = select_fast_weights(model)
        self.assertEqual(names, ("model.layers.1.mlp.down_proj.weight",))
        live = LiveModel(model, TinyTokenizer(), layers=1)
        before = live.history.digest()
        all_weights = {k: p.detach().clone() for k,p in model.named_parameters()}
        result = live.teach([("color?", "red")], steps=3, lr=.01)
        self.assertNotEqual(before, live.history.digest())
        self.assertEqual(result.steps, 3)
        after = live.history.digest()
        for name,p in model.named_parameters():
            if name not in names:
                torch.testing.assert_close(p, all_weights[name], rtol=0, atol=0)
        live.history.undo()
        self.assertEqual(before, live.history.digest())
        result_before = live.score("color?", ["red","blue"])
        self.assertIn("red", result_before)
        live.history.redo()
        self.assertEqual(after, live.history.digest())
        live.history.fork("blue")
        live.teach([("color?", "blue")], steps=2, lr=.01)
        blue = live.history.digest()
        self.assertNotEqual(blue, after)
        live.history.checkout("main")
        self.assertEqual(after, live.history.digest())
        self.assertIs(live.model, model)


if __name__ == "__main__":
    unittest.main()
