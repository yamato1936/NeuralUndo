# NeuralUndo

**Undo, redo, and branch neural network learning.**
Version 0.1.0 — initial CPU prototype.

A tiny tensor-state versioning engine intended for models with fast weights that are updated during inference. Unlike subtracting a floating-point optimizer update, a compressed XOR patch restores the exact original tensor bit pattern.

```python
from neuralundo import History

history = History(model_state)
history.commit(state_after_learning, "learn new facts")
history.undo()
history.redo()
history.checkout("root")
history.branch("alternate")
history.commit(alternate_state)
history.checkout("main")
restored_state = history.state()
```

## Try it
```bash
pip install -e .
python examples/demo.py
python -m unittest discover -s tests -v
```

## Architecture
Each commit stores a compressed bytewise XOR between consecutive arrays. Revisions form a tree; checking out a different branch applies inverse patches to the common ancestor, then forward patches. Inputs and outputs are copied; fixed keys, dtypes and shapes are required. The caller explicitly includes any optimizer state and step counters that need exact restoration.

This first implementation works on CPU NumPy tensors and an online-trained two-class neural head. It does not yet integrate with PyTorch or restore a live arbitrary process, RNG, data loader, distributed state, or the CUDA allocator. Undo reverses tracked parameter updates, not arbitrary effects of learning elsewhere. Some dense updates will compress poorly; no speedup or compression ratio is promised.

## Next release
- PyTorch adapter for named fast weights and optimizer state.
- Disk-backed revision store and checkpoints.
- Integrate In-Place TTT with an actual compatible pretrained model; evaluate rollback time, bytes per revision, and exact restoration.
- Demo: ingest two conflicting contexts, switch weight-history branches, and query the same model in each.

Related work: [In-Place Test-Time Training](https://github.com/ByteDance-Seed/In-Place-TTT). Classical model checkpointing and experiment tracking also exist; the goal here is an interactive reversible fast-weight history, not a claim of first-ever model versioning.
