from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Mapping
import hashlib
import struct
import zlib
import numpy as np


@dataclass(frozen=True)
class Revision:
    parent: str | None
    message: str
    patches: dict[str, bytes]


class History:
    """Track a fixed mapping of tensors; patches are lossless compressed XORs.

    Revisions form a tree. Moving in either direction uses the same patch.
    Export optimizer/fast-weight state as additional arrays if it must be
    restored along with the parameters. State is copied on input and output.
    """

    def __init__(self, state: Mapping[str, np.ndarray]):
        if not state:
            raise ValueError("state must not be empty")
        self._state = {}
        for key, value in sorted(state.items()):
            if not isinstance(key, str):
                raise TypeError("tensor names must be strings")
            array = np.array(value, copy=True, order="C")
            if array.dtype.kind not in "biufc":
                raise TypeError("only numeric and boolean arrays are supported")
            self._state[key] = array
        self._schema = {k: (v.shape, v.dtype) for k, v in self._state.items()}
        self._nodes = {"root": Revision(None, "initial state", {})}
        self._branches = {"main": "root"}
        self._head = "root"
        self._branch: str | None = "main"
        self._redo: list[str] = []

    @property
    def head(self) -> str:
        return self._head

    @property
    def branches(self) -> dict[str, str]:
        return self._branches.copy()

    @property
    def patch_bytes(self) -> int:
        return sum(len(p) for node in self._nodes.values() for p in node.patches.values())

    def state(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._state.items()}

    def _validate(self, state):
        if set(state) != set(self._schema):
            raise ValueError("state keys changed")
        out = {}
        for key, value in state.items():
            array = np.array(value, copy=True, order="C")
            if (array.shape, array.dtype) != self._schema[key]:
                raise ValueError(f"shape or dtype changed: {key}")
            out[key] = array
        return out

    @staticmethod
    def _bytes(array: np.ndarray) -> np.ndarray:
        return np.frombuffer(array.tobytes(order="C"), dtype=np.uint8)

    def commit(self, state: Mapping[str, np.ndarray], message: str = "") -> str:
        new = self._validate(state)
        if self._branch is None:
            raise RuntimeError("detached revision; create a branch before committing")
        patches = {}
        for k in sorted(new):
            diff = np.bitwise_xor(self._bytes(self._state[k]), self._bytes(new[k]))
            if np.any(diff):
                patches[k] = zlib.compress(diff.tobytes())
        h = hashlib.sha256()
        def add(data: bytes):
            h.update(struct.pack(">Q", len(data)))
            h.update(data)
        add(self._head.encode())
        add(message.encode())
        for key, patch in patches.items():
            add(key.encode())
            add(patch)
        revision = h.hexdigest()
        self._nodes[revision] = Revision(self._head, message, patches)
        self._state = new
        self._head = revision
        self._branches[self._branch] = revision
        self._redo.clear()
        return revision

    def _apply(self, revision: str) -> None:
        for k, payload in self._nodes[revision].patches.items():
            a = self._state[k]
            delta = np.frombuffer(zlib.decompress(payload), dtype=np.uint8)
            changed = np.bitwise_xor(self._bytes(a), delta)
            self._state[k] = np.frombuffer(changed.tobytes(), dtype=a.dtype).reshape(a.shape).copy()

    def undo(self) -> str:
        parent = self._nodes[self._head].parent
        if parent is None:
            raise IndexError("already at root")
        self._redo.append(self._head)
        self._apply(self._head)
        self._head = parent
        if self._branch is not None:
            self._branches[self._branch] = self._head
        return self._head

    def redo(self) -> str:
        if not self._redo:
            raise IndexError("no revision to redo")
        revision = self._redo.pop()
        if self._nodes[revision].parent != self._head:
            raise RuntimeError("redo path is inconsistent")
        self._apply(revision)
        self._head = revision
        if self._branch is not None:
            self._branches[self._branch] = revision
        return revision

    def branch(self, name: str) -> None:
        if not name or name in self._branches or name in self._nodes:
            raise ValueError("empty or existing branch name")
        self._branches[name] = self._head
        self._branch = name
        self._redo.clear()

    def checkout(self, target: str) -> str:
        """Switch to a branch or detached revision through their common ancestor."""
        revision = self._branches.get(target, target)
        if revision not in self._nodes:
            raise KeyError(target)
        current_ancestors = set()
        cursor = self._head
        while cursor is not None:
            current_ancestors.add(cursor)
            cursor = self._nodes[cursor].parent
        forward = []
        cursor = revision
        while cursor not in current_ancestors:
            forward.append(cursor)
            cursor = self._nodes[cursor].parent
        while self._head != cursor:
            self._apply(self._head)
            self._head = self._nodes[self._head].parent
        for node in reversed(forward):
            self._apply(node)
            self._head = node
        self._branch = target if target in self._branches else None
        self._redo.clear()
        return self._head
