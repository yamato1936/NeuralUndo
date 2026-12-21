"""Train a tiny neural classifier online; rewind and branch its learned state."""
import numpy as np
from neuralundo import History

rng = np.random.default_rng(9)
state = {"fast.weight": np.zeros((2, 2), dtype=np.float32),
         "step": np.array(0, dtype=np.int64)}
history = History(state)
x = np.array([1., 0.], dtype=np.float32)


def learn(label):
    s = history.state()
    w = s["fast.weight"]
    for _ in range(40):
        logits = x @ w
        p = np.exp(logits - logits.max())
        p /= p.sum()
        target = np.eye(2, dtype=np.float32)[label]
        w -= 0.3 * np.outer(x, p - target)
    s["step"] += 40
    history.commit(s, message=f"learn class {label}")


def show(label):
    s = history.state()
    p = x @ s["fast.weight"]
    p = np.exp(p - p.max())
    p /= p.sum()
    print(f"{label:15s} p(class 1)={p[1]:.3f}, step={s['step']}")


show("initial")
learn(1)
learned = history.head
show("learn class 1")
history.undo()
show("undo")
history.redo()
show("redo")
history.checkout("root")
history.branch("alternate")
learn(0)
show("alternate")
history.checkout("main")
show("back to main")
assert history.head == learned
print("Compressed update bytes:", history.patch_bytes)
