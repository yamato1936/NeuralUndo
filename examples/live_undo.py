"""Teach a real pretrained language model; undo, redo, and fork its learning."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from neuralundo.llm import DEFAULT_MODEL, LiveModel

CANDIDATES = ("red", "blue")
QUESTIONS = (
    "What color is the official emblem of Zorvexa?",
    "Name the emblem color of the imaginary island Zorvexa.",
    "What is the color of Zorvexa's emblem?",
    "For Zorvexa, what color is its official emblem?",
)
# Not used as training prompts.
HELD_OUT = "If someone asks for Zorvexa's official emblem color, what should I answer?"


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", help="pin a model commit for reproduction")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict", action="store_true", help="fail unless both learned branches prefer their target")
    args = parser.parse_args()
    torch.manual_seed(42)
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    live = LiveModel.from_pretrained(args.model, device=args.device, layers=args.layers, revision=args.revision)
    h = live.history
    initial_id = id(live.model)
    parameter_ids = {name: id(p) for name, p in live.model.named_parameters()}
    print(f"Model: {args.model} | device: {live.device}")
    print(f"Tracked {len(h.parameter_names)} tensors ({h.tracked_bytes:,} bytes): {h.parameter_names}")
    rows = []

    def show(stage, ms=None):
        scores = live.score(HELD_OUT, CANDIDATES)
        maximum = max(scores.values())
        total = sum(math.exp(s-maximum) for s in scores.values())
        relative = {c: math.exp(s-maximum)/total for c,s in scores.items()}
        generated = live.ask(HELD_OUT)
        row = dict(stage=stage, preference=relative, log_probabilities=scores,
                   answer=generated, tracked_sha256=h.digest(), restore_ms=ms,
                   patch_bytes=h.patch_bytes)
        rows.append(row)
        print(f"{stage:17s} answer={generated!r} | red={relative['red']:.3f}, blue={relative['blue']:.3f}"
              + (f" | restore {ms:.2f} ms" if ms is not None else ""), flush=True)
        return row

    def transition(fn):
        sync(live.device)
        start = perf_counter()
        fn()
        sync(live.device)
        return 1000*(perf_counter()-start)

    baseline = show("BEFORE")
    a = live.teach([(q, "red") for q in QUESTIONS], steps=args.steps, lr=args.lr, message="Teach RED")
    print(f"Red loss: {a.initial_loss:.4f} -> {a.final_loss:.4f}", flush=True)
    red = show("TEACH RED")
    undone = show("UNDO", transition(h.undo))
    redone = show("REDO", transition(h.redo))
    assert undone["tracked_sha256"] == baseline["tracked_sha256"], "undo must restore live weights exactly"
    assert redone["tracked_sha256"] == red["tracked_sha256"], "redo must restore live weights exactly"
    h.fork("blue", from_revision="root")
    b = live.teach([(q, "blue") for q in QUESTIONS], steps=args.steps, lr=args.lr, message="Teach BLUE")
    print(f"Blue loss: {b.initial_loss:.4f} -> {b.final_loss:.4f}", flush=True)
    blue = show("TEACH BLUE")
    red_again = show("SWITCH TO RED", transition(lambda: h.checkout("main")))
    blue_again = show("SWITCH TO BLUE", transition(lambda: h.checkout("blue")))
    assert red_again["tracked_sha256"] == red["tracked_sha256"]
    assert blue_again["tracked_sha256"] == blue["tracked_sha256"]
    assert id(live.model) == initial_id and {
        name: id(p) for name, p in live.model.named_parameters()
    } == parameter_ids, "model and parameters must remain the same objects"

    target_recall = (red["preference"]["red"] > red["preference"]["blue"]
                     and blue["preference"]["blue"] > blue["preference"]["red"])
    report = dict(model=args.model, requested_revision=args.revision, device=str(live.device), question=HELD_OUT,
                  selection=list(h.parameter_names), tracked_bytes=h.tracked_bytes,
                  exact_restore=True, same_model_instance=True,
                  both_branches_prefer_target=target_recall,
                  learning=[a.__dict__, b.__dict__], stages=rows)
    print("Bit-exact restore: PASS | same model/parameters: PASS")
    print("Held-out candidate preference in both branches:", "PASS" if target_recall else "NOT ACHIEVED")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.strict and not target_recall:
        raise SystemExit("Learning target not achieved; increase steps/layers or tune learning rate.")


if __name__ == "__main__":
    main()
