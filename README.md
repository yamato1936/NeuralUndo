# NeuralUndo

**Teach an LLM something. Undo it. Redo it. Fork what it knows.**

NeuralUndo is a live learning history for neural networks. Rather than loading a second checkpoint or switching LoRA adapters, it edits selected weights in an existing model and lets you move between the resulting learning states.

> **Status:** v0.2.0 development preview. The NumPy history engine is tested; the PyTorch/pretrained-LLM integration is experimental. Do not interpret the demo's intended behavior as measured language-model recall yet.

## Live LLM demo

Run the experiment on a real pretrained model (SmolLM2-135M-Instruct by default; Qwen2.5-0.5B-Instruct is another supported architecture). The demo teaches two conflicting fictional facts in different branches and requests the same held-out question throughout.

```bash
pip install -e ".[llm]"
python examples/live_undo.py --output result.json
```

The model is loaded only once. The demo prints actual generated text, relative candidate probabilities, exact parameter digests, retained patch bytes and measured restoration times for each state:

```text
BEFORE
TEACH RED
UNDO
REDO
TEACH BLUE (new branch from the original state)
SWITCH TO RED
SWITCH TO BLUE
```

For the larger model or more edit capacity:

```bash
python examples/live_undo.py --model Qwen/Qwen2.5-0.5B-Instruct \
  --device cuda --layers 2 --steps 48 --output result.json
```

Use `--device cpu` if you have no GPU. Models are loaded in float32 in this preview, and weights/downloads may require several GB of RAM and disk. The default 135M model is intended for a lower-cost first run. Use `--strict` to fail if the two branches do not both prefer their taught answer in the held-out question. A failed knowledge edit is a result, not a fabricated success. Model downloads and their licenses are separate from NeuralUndo.

## Python API

```python
from neuralundo.llm import LiveModel

ai = LiveModel.from_pretrained()
ai.teach([("What color is the emblem of Zorvexa?", "red")])
ai.history.undo()
ai.history.redo()

ai.history.fork("blue", from_revision="root")
ai.teach([("What color is the emblem of Zorvexa?", "blue")])

ai.history.checkout("main")
print(ai.ask("What color is the emblem of Zorvexa?"))
```

For a generic PyTorch module, use `TorchHistory(module, parameter_names=[...])` and explicitly commit after updating your selected parameters. An existing NumPy backend is available via `History` without installing PyTorch.

## How it works

1. Freeze every parameter except selected **native MLP down-projection weights**. No adapter is inserted.
2. Learn a session using answer-only causal language-model loss and a fresh optimizer.
3. Store a compressed bytewise XOR between the previous and new tracked tensor states.
4. Restore a state by applying patches in either direction and copying the tracked tensors **in place**, without creating another model or replacing parameter objects.

Revisions form a tree. A branch checkout walks through the common ancestor, applying forward and inverse patches. The engine preserves raw floating-point bit patterns, including bfloat16 in the PyTorch backend, rather than reconstructing them through floating-point subtraction. The initial release tracks selected parameters only; it does not restore optimizer moments, RNG state, caches, arbitrary buffers or external side effects.

The experiment uses supervised fast-weight learning inspired by test-time training; it is **not** a reproduction of the In-Place TTT paper's model architecture, pretraining, or loss. Related techniques include conventional model checkpointing, LoRA adapters and model editing. This project focuses on reversible, branching updates of the same live model's native weights.

## Tests

```bash
pip install -e .
python -m unittest discover -s tests -v
python examples/demo.py

pip install -e ".[llm]"
python -m unittest discover -s tests -v
```

The optional tests include a tiny offline causal Transformer and tests of in-place PyTorch restore. The real-model demo is separate because it downloads pretrained weights. No retrieval system, prompt-history trick or hardcoded generated answer is used to implement the demo.

## Limits and next steps

- Exact restore concerns tracked tensors, not knowledge localization, selective unlearning, or privacy.
- A direct edit may fail to transfer to paraphrases or may disrupt unrelated facts. Report actual held-out behavior and retention tests before making claims about generalization.
- The storage/restore path currently transfers tracked bytes to CPU memory and uses zlib. Dense changes may compress poorly. No latency or compression advantage has been claimed; timings vary by model and hardware.
- The model must fit on one device; float32 for edit weights; selection currently targets Llama/Qwen-style MLP layers. This is not a concurrent inference server.
- Future: native TTT integration, faster GPU/chunked patching, persistence and evaluation of unrelated knowledge.

Related research: [In-Place Test-Time Training](https://github.com/ByteDance-Seed/In-Place-TTT).
