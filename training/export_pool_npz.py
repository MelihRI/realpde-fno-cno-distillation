#!/usr/bin/env python3
"""Export a window-index JSON to the .npz bundle the evaluators expect.

The indices written by ``prepare_dense_compliant81.py`` name trajectories and
start frames; ``train_fno_v2.load_validation`` and
``validation/evaluate_submission.py`` both want materialised
``input``/``target`` arrays.  This is the bridge, and it is the only place the
two representations are allowed to disagree -- the exporter re-asserts the
window geometry rather than trusting it.

Layout matches ``validation/prepare_validation.py``: input, target, reynolds,
aoa, t_start, source.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compress", action="store_true")
    args = parser.parse_args()

    index = json.loads(args.index.read_text(encoding="utf-8-sig"))
    t_in = int(index["window"]["t_in"])
    t_out = int(index["window"]["t_out"])
    horizon = t_in + t_out

    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    reynolds: list[int] = []
    aoa: list[int] = []
    t_start: list[int] = []
    source: list[str] = []

    for trajectory in index["trajectories"]:
        array = np.load(args.data_root / trajectory["file"], mmap_mode="r", allow_pickle=False)
        n_steps = int(trajectory["n_steps"])
        if array.shape[0] != n_steps:
            raise ValueError(
                f"{trajectory['file']}: index says {n_steps} frames, array has {array.shape[0]}"
            )
        for start in trajectory["starts"]:
            start = int(start)
            if start < 0 or start + horizon > n_steps:
                raise ValueError(f"{trajectory['source']}: window {start} outside trajectory")
            block_uv = np.asarray(array[start : start + horizon], dtype=np.float32)
            pressure = np.zeros((*block_uv.shape[:-1], 1), dtype=np.float32)
            flow = np.concatenate((block_uv, pressure), axis=-1)
            inputs.append(flow[:t_in])
            targets.append(flow[t_in:])
            reynolds.append(int(trajectory["reynolds"]))
            aoa.append(int(trajectory["aoa"]))
            t_start.append(start)
            source.append(str(trajectory["source"]))

    if len(inputs) != int(index["n_samples"]):
        raise ValueError(f"Exported {len(inputs)} windows, index declares {index['n_samples']}")

    bundle = {
        "input": np.stack(inputs).astype(np.float32),
        "target": np.stack(targets).astype(np.float32),
        "reynolds": np.asarray(reynolds, dtype=np.int32),
        "aoa": np.asarray(aoa, dtype=np.int16),
        "t_start": np.asarray(t_start, dtype=np.int32),
        "source": np.asarray(source),
    }
    if bundle["input"].shape[1:] != (t_in, 32, 64, 3):
        raise ValueError(f"Unexpected exported shape {bundle['input'].shape}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save = np.savez_compressed if args.compress else np.savez
    save(args.output, **bundle)
    print(
        f"{args.index.name} -> {args.output}  "
        f"{bundle['input'].shape[0]} windows, "
        f"{args.output.stat().st_size / 1e6:.1f} MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
