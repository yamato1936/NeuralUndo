import unittest
import numpy as np
from neuralundo import History


class Tests(unittest.TestCase):
    def test_exact_bytes_and_optimizer_state(self):
        initial = {"w": np.array([0., -0., np.nan], dtype=np.float32),
                   "step": np.array(0, dtype=np.int64)}
        next_state = {"w": np.array([1., 3., 4.], dtype=np.float32),
                      "step": np.array(1, dtype=np.int64)}
        h = History(initial)
        h.commit(next_state)
        h.undo()
        for key in initial:
            self.assertEqual(h.state()[key].tobytes(), initial[key].tobytes())
        h.redo()
        for key in initial:
            self.assertEqual(h.state()[key].tobytes(), next_state[key].tobytes())

    def test_branch_checkout(self):
        h = History({"w": np.array([0])})
        first = h.commit({"w": np.array([1])})
        h.checkout("root")
        h.branch("other")
        h.commit({"w": np.array([2])})
        self.assertEqual(int(h.state()["w"][0]), 2)
        self.assertEqual(h.checkout("main"), first)
        self.assertEqual(int(h.state()["w"][0]), 1)
        h.checkout("other")
        self.assertEqual(int(h.state()["w"][0]), 2)

    def test_transaction_and_copies(self):
        h = History({"w": np.zeros(2)})
        with self.assertRaises(ValueError):
            h.commit({"w": np.zeros(3)})
        self.assertEqual(h.head, "root")
        state = h.state()
        state["w"][:] = 9
        np.testing.assert_array_equal(h.state()["w"], np.zeros(2))
        with self.assertRaises(IndexError):
            h.undo()
        with self.assertRaises(IndexError):
            h.redo()


if __name__ == "__main__":
    unittest.main()
