import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from neuralundo.torch_history import TorchHistory


@unittest.skipUnless(HAS_TORCH, "install neuralundo[torch]")
class TorchHistoryTests(unittest.TestCase):
    def test_same_tensor_object_and_bfloat16(self):
        model = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)
        p = model.weight
        identity = id(p)
        history = TorchHistory(model, ["weight"])
        before = history.digest()
        with torch.no_grad():
            p.add_(0.25)
        history.commit("learn")
        after = history.digest()
        self.assertNotEqual(before, after)
        history.undo()
        self.assertEqual(history.digest(), before)
        self.assertEqual(id(model.weight), identity)
        history.redo()
        self.assertEqual(history.digest(), after)
        self.assertEqual(id(model.weight), identity)

    def test_branch_and_dirty_guard(self):
        model = torch.nn.Linear(3, 2)
        frozen = model.bias.detach().clone()
        h = TorchHistory(model, ["weight"])
        with torch.no_grad():
            model.weight.add_(1)
        with self.assertRaises(RuntimeError):
            h.checkout("root")
        h.commit("A")
        a = h.digest()
        h.fork("alternative")
        with torch.no_grad():
            model.weight.sub_(1)
        h.commit("B")
        b = h.digest()
        h.checkout("main")
        self.assertEqual(h.digest(), a)
        h.checkout("alternative")
        self.assertEqual(h.digest(), b)
        torch.testing.assert_close(model.bias, frozen, rtol=0, atol=0)
        self.assertEqual(len(h.parameter_names), 1)

    def test_discard_and_replaced_parameter(self):
        model = torch.nn.Linear(2, 2)
        h = TorchHistory(model, ["weight"])
        before = h.digest()
        with torch.no_grad():
            model.weight.zero_()
        h.discard()
        self.assertEqual(h.digest(), before)
        model.weight = torch.nn.Parameter(model.weight.detach().clone())
        with self.assertRaises(RuntimeError):
            h.digest()


if __name__ == "__main__":
    unittest.main()
