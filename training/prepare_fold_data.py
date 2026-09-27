#!/usr/bin/env python3
"""Convert leakage-free RealPDE fold trajectories to memory-mapped NumPy files.

The official evaluation image intentionally does not include h5py.  This host
side preprocessing step reads each HDF5 trajectory once and stores only the
subsampled real velocity channels.  Training then slices random 20->20 windows
from compact, memory-mapped .npy files without duplicating every window.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=20)
    parser.add_argument("--subsample", type=int, default=2)
    parser.add_argument("--t-in", type=int, default=20)
    parser.add_argument("--t-out", type=int, default=20)
    parser.add_argument(
        "--max-train-files",
        type=int,
        default=0,
        help="Smoke-test limit; 0 converts every training trajectory.",
    )
    parser.add_argument(
        "--include-validation",
        action="store_true",
        help=(
            "Use the union of manifest train and validation trajectories. "
            "Intended only for the final all-data fit after model selection."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if "train" not in manifest or "validation" not in manifest:
        raise KeyError("Validation manifest must contain train and validation lists")
    return manifest


def convert_trajectory(
    source: Path,
    destination: Path,
    subsample: int,
    overwrite: bool,
) -> tuple[int, int, int]:
    with h5py.File(source, "r") as handle:
        if "u" not in handle or "v" not in handle:
            raise KeyError(f"{source} must contain top-level u and v arrays")
        n_steps = min(handle["u"].shape[0], handle["v"].shape[0])
        expected_shape = (
            n_steps,
            math.ceil(handle["u"].shape[1] / subsample),
            math.ceil(handle["u"].shape[2] / subsample),
            2,
        )

        if destination.exists() and not overwrite:
            existing = np.load(destination, mmap_mode="r", allow_pickle=False)
            if existing.shape != expected_shape or existing.dtype != np.float32:
                raise ValueError(
                    f"Existing {destination} has {existing.shape}/{existing.dtype}; "
                    f"expected {expected_shape}/float32. Use --overwrite."
                )
            return expected_shape[:3]

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".tmp.npy")
        output = np.lib.format.open_memmap(
            temporary,
            mode="w+",
            dtype=np.float32,
            shape=expected_shape,
        )
        output[..., 0] = np.asarray(
            handle["u"][:, ::subsample, ::subsample], dtype=np.float32
        )
        output[..., 1] = np.asarray(
            handle["v"][:, ::subsample, ::subsample], dtype=np.float32
        )
        output.flush()
        del output
        temporary.replace(destination)
        return expected_shape[:3]


def window_starts(n_steps: int, horizon: int, interval: int) -> list[int]:
    if interval < 1:
        raise ValueError("--interval must be positive")
    if n_steps < horizon:
        return []
    return list(range(0, n_steps - horizon + 1, interval))


def update_moments(
    data: np.ndarray,
    total: np.ndarray,
    total_sq: np.ndarray,
    count: int,
) -> int:
    flat = np.asarray(data, dtype=np.float64).reshape(-1, data.shape[-1])
    total += flat.sum(axis=0)
    total_sq += np.square(flat).sum(axis=0)
    return count + flat.shape[0]


def finalize_stats(
    total: np.ndarray,
    total_sq: np.ndarray,
    count: int,
) -> tuple[list[float], list[float]]:
    if count < 1:
        raise RuntimeError("No values were observed while computing statistics")
    mean = total / count
    variance = np.maximum(total_sq / count - np.square(mean), 0.0)
    std = np.sqrt(variance)
    std = np.where(std == 0, 1.0, std)
    return (
        [float(mean[0]), float(mean[1]), 0.0],
        [float(std[0]), float(std[1]), 1.0],
    )


def main() -> None:
    args = parse_args()
    if args.subsample < 1 or args.t_in < 1 or args.t_out < 1:
        raise ValueError("subsample, t-in and t-out must be positive")

    manifest = load_manifest(args.manifest)
    train_items = list(manifest["train"])
    if args.include_validation:
        train_items += list(manifest["validation"])
        unique_items: dict[str, dict[str, Any]] = {}
        for item in train_items:
            unique_items[str(Path(item["path"]).resolve())] = item
        train_items = sorted(
            unique_items.values(),
            key=lambda item: (int(item["reynolds"]), int(item["aoa"])),
        )
    if args.max_train_files > 0:
        train_items = train_items[: args.max_train_files]
    if not train_items:
        raise RuntimeError("The selected fold has no training trajectories")

    uv_dir = args.output_dir / "real_uv"
    horizon = args.t_in + args.t_out
    index_items: list[dict[str, Any]] = []

    input_total = np.zeros(2, dtype=np.float64)
    input_total_sq = np.zeros(2, dtype=np.float64)
    target_total = np.zeros(2, dtype=np.float64)
    target_total_sq = np.zeros(2, dtype=np.float64)
    input_count = 0
    target_count = 0

    for number, item in enumerate(train_items, start=1):
        source = Path(item["path"])
        destination = uv_dir / f"{source.stem}.npy"
        n_steps, height, width = convert_trajectory(
            source=source,
            destination=destination,
            subsample=args.subsample,
            overwrite=args.overwrite,
        )
        starts = window_starts(n_steps, horizon, args.interval)
        if not starts:
            print(f"Skipping {source.name}: {n_steps} frames is shorter than {horizon}")
            continue

        trajectory = np.load(destination, mmap_mode="r", allow_pickle=False)
        for start in starts:
            input_count = update_moments(
                trajectory[start : start + args.t_in],
                input_total,
                input_total_sq,
                input_count,
            )
            target_count = update_moments(
                trajectory[start + args.t_in : start + horizon],
                target_total,
                target_total_sq,
                target_count,
            )

        index_items.append(
            {
                "file": destination.name,
                "source": source.name,
                "reynolds": int(item["reynolds"]),
                "aoa": int(item["aoa"]),
                "n_steps": int(n_steps),
                "height": int(height),
                "width": int(width),
                "starts": starts,
            }
        )
        print(
            f"[{number:02d}/{len(train_items):02d}] {source.name}: "
            f"{n_steps} frames, {len(starts)} windows"
        )

    if not index_items:
        raise RuntimeError("No training windows were generated")

    mean_input, std_input = finalize_stats(input_total, input_total_sq, input_count)
    mean_target, std_target = finalize_stats(target_total, target_total_sq, target_count)
    n_samples = sum(len(item["starts"]) for item in index_items)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    split = manifest["split"]
    if args.include_validation:
        split = {
            "mode": "all_real",
            "scope": "final_training",
            "source_split": manifest["split"],
        }
    index = {
        "schema_version": 1,
        "source_manifest": str(args.manifest.resolve()),
        "split": split,
        "window": {
            "t_in": args.t_in,
            "t_out": args.t_out,
            "interval": args.interval,
            "subsample": args.subsample,
        },
        "n_trajectories": len(index_items),
        "n_samples": n_samples,
        "trajectories": index_items,
    }
    stats = {
        "schema_version": 1,
        "source": (
            "all real training trajectories"
            if args.include_validation
            else "training fold only"
        ),
        "n_input_values_per_channel": input_count,
        "n_target_values_per_channel": target_count,
        "mean_input": mean_input,
        "std_input": std_input,
        "mean_target": mean_target,
        "std_target": std_target,
    }
    index_path = args.output_dir / "train_index.json"
    stats_path = args.output_dir / "normalizer.json"
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("\nFold training data ready")
    print(f"Trajectories : {len(index_items)}")
    print(f"Windows      : {n_samples}")
    print(f"Mean input   : {mean_input}")
    print(f"Std input    : {std_input}")
    print(f"Mean target  : {mean_target}")
    print(f"Std target   : {std_target}")
    print(f"Index        : {index_path.resolve()}")
    print(f"Normalizer   : {stats_path.resolve()}")


if __name__ == "__main__":
    main()
