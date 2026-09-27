#!/usr/bin/env python3
"""Validate one isolated Track 1 submission call with metadata={}."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def sha256_array(value: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(value)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def load_submission(submission_dir: Path) -> Any:
    source = submission_dir.resolve() / "submission.py"
    sys.path.insert(0, str(submission_dir.resolve()))
    spec = importlib.util.spec_from_file_location("cold_start_submission", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--submission-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=2)
    args = parser.parse_args()

    with np.load(args.dataset, allow_pickle=False) as bundle:
        input_array = np.asarray(bundle["input"][: args.samples], dtype=np.float32)
    if len(input_array) == 0:
        raise ValueError("No input samples")

    submission = load_submission(args.submission_dir)
    result = submission.predict(input_array, metadata={})
    if not isinstance(result, dict):
        raise TypeError("Expected prediction/lower/upper dictionary")

    prediction = np.asarray(result["prediction"])
    lower = np.asarray(result["lower"])
    upper = np.asarray(result["upper"])
    expected_shape = tuple(input_array.shape)
    for name, value in (
        ("prediction", prediction),
        ("lower", lower),
        ("upper", upper),
    ):
        if value.shape != expected_shape:
            raise ValueError(f"{name} shape {value.shape} != {expected_shape}")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} contains non-finite values")
    if np.any(lower > upper):
        raise ValueError("Returned bounds are reversed")

    baseline_module = sys.modules.get("rpde_baselines")
    einops_module = sys.modules.get("einops")
    payload = {
        "samples": int(len(input_array)),
        "shape": list(expected_shape),
        "metadata": {},
        "returned_bounds": True,
        "finite": True,
        "ordered": True,
        "hashes": {
            "prediction": sha256_array(prediction),
            "lower": sha256_array(lower),
            "upper": sha256_array(upper),
        },
        "imports": {
            "rpde_baselines": getattr(baseline_module, "__file__", None),
            "einops": getattr(einops_module, "__file__", None),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
