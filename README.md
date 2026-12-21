# NeuralUndo

**Teach an LLM something. Undo it. Redo it. Fork what it knows.**

NeuralUndo is a live learning history for neural networks. Rather than loading a second checkpoint or switching LoRA adapters, it edits selected weights in an existing model and lets you move between the resulting learning states.

> **Status:** v0.2.0 development preview. The core tests and the first real pretrained-model experiment passed in GitHub Actions. Broad knowledge editing and retention have not been established.

## Live LLM demo

Run the experiment on a real pretrained model (SmolLM2-135M-Instruct by default; Qwen2.5-0.5B-Instruct is an unverified alternative with the same fast-weight naming pattern). The demo teaches two conflicting fictional facts in different branches and requests the same held-out question throughout.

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

### First measured result

On a GitHub Actions CPU runner with SmolLM2-135M-Instruct, we edited just **one native MLP weight matrix** (3,538,944 bytes, 884,736 float32 parameters), teaching 32 optimization steps per branch. All of the following responses were actually generated for the same held-out prompt.

| State | Generated answer | Relative preference for red / blue | Restore time |
|---|---|---|---:|
| Before | `If someone asks for Zorvexa's official emblem color` | 0.648 / 0.352 | — |
| Teach red | `red` | 1.000 / 0.000 | — |
| Undo | Same as before | 0.648 / 0.352 | 19.99 ms |
| Redo | `red` | 1.000 / 0.000 | 20.28 ms |
| Teach blue (fork from root) | `blue` | 0.000 / 1.000 | — |
| Switch to red | `red` | 1.000 / 0.000 | 36.94 ms |
| Switch to blue | `blue` | 0.000 / 1.000 | 37.03 ms |

Bit-exact tracked-tensor restoration and unchanged model/parameter object identity both passed. The seven NumPy/PyTorch/tiny-Transformer tests passed too.

[View the real-model run and downloadable result artifact](https://github.com/yamato1936/NeuralUndo/actions/runs/50839863203). Candidate preferences are normalized over the two candidate completions, rounded to three decimal places; they are not calibrated confidence scores. Restore timings exclude generation and teaching, and are one run on one CPU. This is one fictional fact and one held-out prompt, not a general knowledge-retention evaluation or evidence of selective unlearning.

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
- The storage/restore path currently transfers tracked bytes to CPU memory and uses zlib. Dense changes may compress poorly. The first restore timings are reported above; no comparative latency or compression advantage has been established, and timings vary by model and hardware.
- The model must fit on one device; float32 for edit weights; selection currently targets Llama/Qwen-style MLP layers. This is not a concurrent inference server.
- Future: native TTT integration, faster GPU/chunked patching, persistence and evaluation of unrelated knowledge.

Related research: [In-Place Test-Time Training](https://github.com/ByteDance-Seed/In-Place-TTT).
