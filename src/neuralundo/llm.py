"""Live learning sessions for ordinary causal language models.

This is direct, supervised fast-weight editing, not a reproduction of the
In-Place Test-Time Training paper, and does not require a LoRA adapter.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math

import torch
from .torch_history import TorchHistory


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
SYSTEM_PROMPT = "Answer the question with one word."


@dataclass(frozen=True)
class LearningResult:
    revision: str
    initial_loss: float
    final_loss: float
    steps: int


def select_fast_weights(model: torch.nn.Module, layers: int = 1) -> tuple[str, ...]:
    """Select the final Llama/Qwen-style MLP down-projection weights."""
    if layers < 1:
        raise ValueError("layers must be positive")
    names = [name for name, _ in model.named_parameters() if name.endswith(".mlp.down_proj.weight")]
    # Parse layer indices, not registration order or lexicographic ordering.
    import re
    indexed = []
    for name in names:
        match = re.search(r"(?:^|\.)layers\.(\d+)\.mlp\.down_proj\.weight$", name)
        if match:
            indexed.append((int(match.group(1)), name))
    indexed.sort()
    if len(indexed) < layers:
        raise ValueError("model does not expose enough Llama/Qwen-style MLP layers; select explicit names")
    return tuple(name for _, name in indexed[-layers:])


class LiveModel:
    """Teach a causal LM, undo updates, and branch learned states.

    The full model is loaded once. Only selected dense floating-point
    parameters are exposed to the optimizer. Each teach() call uses a fresh
    optimizer; checkpoints do not claim to restore long-running optimizer state.
    """

    def __init__(self, model, tokenizer, *, parameter_names: Iterable[str] | None = None,
                 layers: int = 1):
        self.model = model
        self.tokenizer = tokenizer
        names = tuple(parameter_names) if parameter_names is not None else select_fast_weights(model, layers)
        parameters = dict(model.named_parameters())
        if not names or len(names) != len(set(names)):
            raise ValueError("select at least one unique fast-weight name")
        for name in names:
            if name not in parameters:
                raise KeyError(name)
            p = parameters[name]
            if not p.is_floating_point() or p.dtype != torch.float32:
                raise ValueError("V0.2 direct editing requires float32 fast weights")
        devices = {p.device for p in parameters.values()}
        if len(devices) != 1 or next(iter(devices)).type == "meta":
            raise ValueError("V0.2 requires the model on one real device")
        self.device = next(iter(devices))
        names_set = set(names)
        for name, p in parameters.items():
            p.requires_grad_(name in names_set)
            p.grad = None
        self._trainable = [parameters[name] for name in names]
        self.model.eval()  # gradients still work; disable dropout during edits and scoring
        self.history = TorchHistory(model, names)
        pad = tokenizer.pad_token_id
        self._pad = pad if pad is not None else tokenizer.eos_token_id
        if self._pad is None:
            raise ValueError("tokenizer needs a pad or eos token")

    @classmethod
    def from_pretrained(cls, model_id: str = DEFAULT_MODEL, *, device: str = "auto",
                        layers: int = 1, revision: str | None = None, **kwargs):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.float32, trust_remote_code=False, use_safetensors=True, **kwargs
        ).to(device)
        return cls(model, tokenizer, layers=layers)

    def _prompt_ids(self, question: str) -> list[int]:
        if not question.strip():
            raise ValueError("question must not be empty")
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question}]
        # Render text first to stay compatible with multiple Transformers versions.
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError("empty chat template")
        return ids

    def _answer_ids(self, answer: str, *, eos: bool) -> list[int]:
        if not answer.strip():
            raise ValueError("answer must not be empty")
        ids = self.tokenizer.encode(answer, add_special_tokens=False)
        if not ids:
            raise ValueError("empty answer tokens")
        if eos and self.tokenizer.eos_token_id is not None:
            ids += [self.tokenizer.eos_token_id]
        return ids

    def _batch(self, examples: Sequence[tuple[str, str]], max_length: int):
        rows, labels = [], []
        for question, answer in examples:
            prompt = self._prompt_ids(question)
            completion = self._answer_ids(answer, eos=True)
            ids = prompt + completion
            if len(ids) > max_length:
                raise ValueError(f"example exceeds max_length={max_length}; no silent truncation")
            rows.append(ids)
            labels.append([-100] * len(prompt) + completion)
        width = max(map(len, rows))
        mask = [[1] * len(ids) + [0] * (width - len(ids)) for ids in rows]
        rows = [ids + [self._pad] * (width - len(ids)) for ids in rows]
        labels = [ids + [-100] * (width - len(ids)) for ids in labels]
        options = dict(dtype=torch.long, device=self.device)
        return {
            "input_ids": torch.tensor(rows, **options),
            "attention_mask": torch.tensor(mask, **options),
            "labels": torch.tensor(labels, **options),
        }

    def teach(self, examples: Sequence[tuple[str, str]], *, steps: int = 32,
              lr: float = 3e-4, max_length: int = 256,
              message: str = "learn session") -> LearningResult:
        """Apply answer-only causal loss to the chosen weights, then commit."""
        if not examples or steps < 1 or max_length < 2 or not math.isfinite(lr) or lr <= 0:
            raise ValueError("nonempty examples, positive steps, max_length and lr are required")
        self.history._require_clean()
        batch = self._batch(examples, max_length)
        optimizer = torch.optim.AdamW(self._trainable, lr=lr, weight_decay=0.0)
        self.model.eval()
        initial = None
        try:
            with torch.enable_grad():
                for _ in range(steps):
                    optimizer.zero_grad(set_to_none=True)
                    result = self.model(**batch, use_cache=False)
                    loss = result.loss
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError("nonfinite training loss")
                    if initial is None:
                        initial = float(loss.detach().item())
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self._trainable, 1.0, error_if_nonfinite=True)
                    optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                final = float(self.model(**batch, use_cache=False).loss.item())
            if not math.isfinite(final):
                raise FloatingPointError("nonfinite final loss")
            revision = self.history.commit(message)
        except BaseException:
            # The session is transactional with respect to tracked weights.
            self.history.discard()
            raise
        return LearningResult(revision, initial, final, steps)

    @torch.no_grad()
    def ask(self, question: str, *, max_new_tokens: int = 12) -> str:
        self.model.eval()
        prompt = self._prompt_ids(question)
        ids = torch.tensor([prompt], dtype=torch.long, device=self.device)
        output = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                     max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=self._pad)
        return self.tokenizer.decode(output[0, ids.shape[-1]:], skip_special_tokens=True).strip()

    @torch.no_grad()
    def score(self, question: str, candidates: Sequence[str]) -> dict[str, float]:
        """Sum conditional token log-probabilities; no prompt contains the answer."""
        self.model.eval()
        if not candidates or len(set(candidates)) != len(candidates):
            raise ValueError("provide unique candidates")
        prompt = self._prompt_ids(question)
        out = {}
        for candidate in candidates:
            completion = self._answer_ids(candidate, eos=False)
            ids = torch.tensor([prompt + completion], dtype=torch.long, device=self.device)
            logits = self.model(input_ids=ids, use_cache=False).logits.float()
            log_probs = logits[0, len(prompt)-1:len(prompt)+len(completion)-1].log_softmax(-1)
            target = ids[0, len(prompt):].unsqueeze(-1)
            out[candidate] = float(log_probs.gather(-1, target).sum().item())
        return out
