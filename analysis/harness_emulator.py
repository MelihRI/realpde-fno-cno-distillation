#!/usr/bin/env python3
"""Local stand-in for the official timed region, as the competition FAQ describes it.

"Each scored batch runs in a fresh process that imports your submission.py,
builds the model, answers one untimed warm-up call, and then answers one timed
call ... The clock starts when the harness sends the input batch to your process
and stops when your result is back. In between are moving the input into your
process, your predict call with any host and device copies it makes, converting
what you return to host memory, and moving the result back."

So: spawn a process per batch, import the tree, warm up on a synthetic batch of
the same shape, then time send-input -> predict -> send-result over a pipe.
Trees are interleaved batch by batch so thermal drift hits both equally.  Only
ratios between trees mean anything; the absolute numbers are this laptop's.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAL243 = ROOT / "artifacts/validation/compliant81_last_block_deployment_data_v1/calibration243.npz"


def child(tree: str, conn) -> None:
    sys.path.insert(0, tree)
    spec = importlib.util.spec_from_file_location("submission", Path(tree) / "submission.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    shape = conn.recv()
    module.predict(np.random.RandomState(0).randn(*shape).astype(np.float32) * 0.1)
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    conn.send("ready")
    batch = conn.recv()
    result = module.predict(batch)
    if isinstance(result, dict):
        result = {k: (v.cpu().numpy() if hasattr(v, "cpu") else v) for k, v in result.items()}
    conn.send(result)
    conn.close()


def timed_batch(tree: Path, batch: np.ndarray) -> tuple[float, dict]:
    parent, other = mp.Pipe()
    process = mp.get_context("spawn").Process(target=child, args=(str(tree), other))
    process.start()
    parent.send(batch.shape)
    assert parent.recv() == "ready"
    started = time.perf_counter()
    parent.send(batch)
    result = parent.recv()
    elapsed = time.perf_counter() - started
    process.join()
    return elapsed, result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trees", type=Path, nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=210)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with np.load(CAL243, allow_pickle=False) as bundle:
        inputs = np.asarray(bundle["input"], dtype=np.float32)[:210]
    batches = [inputs[i:i + args.batch_size] for i in range(0, len(inputs), args.batch_size)]

    totals = {str(t): [] for t in args.trees}
    dtypes = {}
    for repeat in range(args.repeats):
        order = args.trees if repeat % 2 == 0 else list(reversed(args.trees))
        per_tree = {str(t): 0.0 for t in args.trees}
        for batch in batches:
            for tree in order:
                elapsed, result = timed_batch(tree, batch)
                per_tree[str(tree)] += elapsed
                dtypes[str(tree)] = {k: str(v.dtype) for k, v in result.items()}
        for tree, total in per_tree.items():
            totals[tree].append(total / len(inputs))
        print(f"repeat {repeat}: " + "  ".join(
            f"{Path(t).name} {per_tree[t] / len(inputs) * 1e3:.3f} ms/sample" for t in per_tree), flush=True)

    summary = {t: {"ms_per_sample": [v * 1e3 for v in vals],
                   "median_ms_per_sample": float(np.median(vals) * 1e3),
                   "returned_dtypes": dtypes[t]} for t, vals in totals.items()}
    base = str(args.trees[0])
    for t in summary:
        summary[t]["ratio_to_first"] = summary[t]["median_ms_per_sample"] / summary[base]["median_ms_per_sample"]
        print(f"{Path(t).name}: median {summary[t]['median_ms_per_sample']:.3f} ms/sample, "
              f"ratio {summary[t]['ratio_to_first']:.3f}, dtypes {summary[t]['returned_dtypes']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"batch_size": args.batch_size, "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
