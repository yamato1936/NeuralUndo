"""In-place reversible history for explicitly selected PyTorch parameters."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable
import numpy as np
import torch

from .history import History


class TorchHistory:
    """Keep references to a live module and restore only tracked parameters.

    The existing parameter objects are never replaced. Exact byte snapshots
    support floating-point dtypes including bfloat16. Optimizers, buffers,
    RNG state and untracked parameters are outside this history's scope.
    """

    def __init__(self, model: torch.nn.Module, parameter_names: Iterable[str] | None = None):
        self.model = model
        all_params = dict(model.named_parameters())
        names = tuple(parameter_names) if parameter_names is not None else tuple(
            name for name, p in all_params.items() if p.requires_grad
        )
        if not names or len(set(names)) != len(names):
            raise ValueError("select at least one unique parameter name")
        missing = set(names) - all_params.keys()
        if missing:
            raise KeyError(f"unknown parameters: {sorted(missing)}")
        self._params = {name: all_params[name] for name in sorted(names)}
        for name, parameter in self._params.items():
            if parameter.layout != torch.strided or parameter.is_meta or parameter.is_quantized:
                raise ValueError(f"unsupported parameter storage: {name}")
        self._schema = {name: (p.shape, p.dtype) for name, p in self._params.items()}
        self._history = History(self._capture())

    @property
    def head(self) -> str:
        return self._history.head

    @property
    def branches(self) -> dict[str, str]:
        return self._history.branches

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return tuple(self._params)

    @property
    def tracked_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self._params.values())

    @property
    def patch_bytes(self) -> int:
        return self._history.patch_bytes

    def _validate_parameters(self) -> None:
        current = dict(self.model.named_parameters())
        for name, p in self._params.items():
            if current.get(name) is not p or (p.shape, p.dtype) != self._schema[name]:
                raise RuntimeError(f"tracked parameter was replaced or reshaped: {name}")

    def _capture(self) -> dict[str, np.ndarray]:
        self._validate_parameters()
        # View raw bytes instead of converting to float32: preserve every bit.
        return {
            name: p.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().copy()
            for name, p in self._params.items()
        }

    @torch.no_grad()
    def _restore(self) -> None:
        self._validate_parameters()
        for name, raw in self._history.state().items():
            p = self._params[name]
            value = torch.from_numpy(raw).view(p.dtype).reshape(p.shape).to(device=p.device)
            p.copy_(value)
            p.grad = None

    def digest(self) -> str:
        """Return a digest of the *live* tracked parameter bytes."""
        h = hashlib.sha256()
        for name, value in self._capture().items():
            h.update(name.encode() + b"\0")
            h.update(value.tobytes())
        return h.hexdigest()

    def _require_clean(self) -> None:
        current = self._capture()
        if any(not np.array_equal(value, current[name])
               for name, value in self._history.state().items()):
            raise RuntimeError("uncommitted parameter changes; commit() or discard() first")

    def commit(self, message: str = "") -> str:
        return self._history.commit(self._capture(), message)

    def discard(self) -> None:
        """Restore the current revision, discarding uncommitted updates."""
        self._restore()

    def undo(self) -> str:
        self._require_clean()
        revision = self._history.undo()
        self._restore()
        return revision

    def redo(self) -> str:
        self._require_clean()
        revision = self._history.redo()
        self._restore()
        return revision

    def checkout(self, target: str) -> str:
        self._require_clean()
        revision = self._history.checkout(target)
        self._restore()
        return revision

    def branch(self, name: str) -> None:
        self._require_clean()
        self._history.branch(name)

    def fork(self, name: str, *, from_revision: str = "root") -> None:
        """Create a new branch without discarding the existing branch's tip."""
        if not name or name in self._history.branches:
            raise ValueError("empty or existing branch name")
        self.checkout(from_revision)
        self.branch(name)
