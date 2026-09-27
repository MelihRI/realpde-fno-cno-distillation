#!/usr/bin/env python3
"""Evaluate a RealPDE submission and persistence baseline on prepared windows.

The script is intended to run inside the official PyTorch Docker image.  It
imports the exact metric implementations from the Starting Kit's scoring.py.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch


RECOVERED_FINAL_POWER_EXPONENT = 0.6854
RECOVERED_FINAL_WEIGHTS = {
    "rel_l2_score": 0.5,
    "tke_score": 0.1,
    "mvpe_score": 0.1,
    "time_score": 0.1,
    "sps_score": 0.2,
}


def recovered_final_score(subscores: dict[str, float]) -> float:
    """Public-output reconstruction; matches 20 finals within 5.82e-7."""
    powered = sum(
        RECOVERED_FINAL_WEIGHTS[name]
        * max(float(subscores[name]), 0.0) ** RECOVERED_FINAL_POWER_EXPONENT
        for name in RECOVERED_FINAL_WEIGHTS
    )
    return float(powered ** (1.0 / RECOVERED_FINAL_POWER_EXPONENT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--submission-dir", type=Path, required=True)
    parser.add_argument("--kit-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--skip-submission",
        action="store_true",
        help="Evaluate only the persistence reference.",
    )
    parser.add_argument(
        "--save-arrays",
        action="store_true",
        help=(
            "Save inputs, targets, predictions, optional bounds, and metadata "
            "to output_dir/submission_arrays.npz for offline diagnostics."
        ),
    )
    return parser.parse_args()


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def normalize_prediction_output(
    output: np.ndarray | dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    if isinstance(output, dict):
        prediction = np.asarray(output["prediction"], dtype=np.float32)
        lower = (
            np.asarray(output["lower"], dtype=np.float32) if "lower" in output else None
        )
        upper = (
            np.asarray(output["upper"], dtype=np.float32) if "upper" in output else None
        )
        return prediction, lower, upper
    return np.asarray(output, dtype=np.float32), None, None


def run_submission(
    predict: Callable[..., Any],
    inputs: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, float]:
    if batch_size < 1:
        raise ValueError("--batch-size must be positive")

    warmup_size = min(batch_size, len(inputs))
    predict(inputs[:warmup_size])
    synchronize()

    predictions: list[np.ndarray] = []
    lowers: list[np.ndarray] = []
    uppers: list[np.ndarray] = []
    has_bounds: bool | None = None

    synchronize()
    started = time.perf_counter()
    for begin in range(0, len(inputs), batch_size):
        batch = inputs[begin : begin + batch_size]
        prediction, lower, upper = normalize_prediction_output(predict(batch))
        if prediction.shape != batch.shape:
            raise ValueError(
                f"Prediction shape {prediction.shape} does not match batch shape {batch.shape}"
            )
        batch_has_bounds = lower is not None and upper is not None
        if (lower is None) != (upper is None):
            raise ValueError("Submission must return both lower and upper, or neither")
        if has_bounds is None:
            has_bounds = batch_has_bounds
        elif has_bounds != batch_has_bounds:
            raise ValueError("Submission returned bounds inconsistently across batches")
        if batch_has_bounds:
            if lower.shape != prediction.shape or upper.shape != prediction.shape:
                raise ValueError("Bounds must have the same shape as prediction")
            lowers.append(lower)
            uppers.append(upper)
        predictions.append(prediction)
    synchronize()
    elapsed = time.perf_counter() - started

    return (
        np.concatenate(predictions, axis=0),
        np.concatenate(lowers, axis=0) if lowers else None,
        np.concatenate(uppers, axis=0) if uppers else None,
        elapsed,
    )


def persistence(inputs: np.ndarray, t_out: int) -> np.ndarray:
    result = np.repeat(inputs[:, -1:, ...], repeats=t_out, axis=1).astype(np.float32)
    result[..., 2] = 0.0
    return result


def distribution(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
        "max": float(np.max(values)),
    }


def evaluate(
    name: str,
    prediction: np.ndarray,
    target: np.ndarray,
    lower: np.ndarray | None,
    upper: np.ndarray | None,
    elapsed: float,
    scoring: Any,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    scoring.validate_shapes(prediction, target)
    if not np.all(np.isfinite(prediction)):
        raise ValueError(f"{name} produced non-finite predictions")

    channels = scoring.measured_channels(target)
    rel_l2 = scoring.rel_l2_per_sample(prediction, target, channels)
    tke = scoring.tke_rel_l2_per_sample(prediction, target, channels)
    mvpe = scoring.mvpe_rel_l2_per_sample(prediction, target)
    sps, coverage = scoring.aggregate_sps(
        prediction,
        target,
        channels,
        lower=lower,
        upper=upper,
    )
    # Official ingestion writes mean_t_neural_s as timed inference / N samples.
    # Keep a per-forecast-step diagnostic too, but never feed it to score_time.
    mean_t_neural_s = elapsed / prediction.shape[0]
    mean_step_seconds = mean_t_neural_s / prediction.shape[1]
    raw_means = {
        "rel_l2": float(np.mean(rel_l2)),
        "tke": float(np.mean(tke)),
        "mvpe": float(np.mean(mvpe)),
        "mean_t_neural_s": float(mean_t_neural_s),
        "mean_step_seconds": float(mean_step_seconds),
        "sps": float(sps),
        "coverage": float(coverage),
    }
    subscores = {
        "rel_l2_score": scoring.score_error(raw_means["rel_l2"]),
        "tke_score": scoring.score_error(raw_means["tke"]),
        "mvpe_score": scoring.score_error(raw_means["mvpe"]),
        "time_score": scoring.score_time(raw_means["mean_t_neural_s"]),
        "sps_score": scoring.score_sps(raw_means["sps"]),
    }
    scores = {
        **subscores,
        "diagnostic_mean_score": float(np.mean(list(subscores.values()))),
        "final_score": recovered_final_score(subscores),
    }

    summary = {
        "name": name,
        "n_samples": int(prediction.shape[0]),
        "raw": raw_means,
        "scores": scores,
        "distributions": {
            "rel_l2": distribution(rel_l2),
            "tke": distribution(tke),
            "mvpe": distribution(mvpe),
        },
        "elapsed_seconds": float(elapsed),
        "returned_bounds": lower is not None and upper is not None,
    }
    return summary, {"rel_l2": rel_l2, "tke": tke, "mvpe": mvpe}


def write_per_sample_csv(
    path: Path,
    metadata: dict[str, np.ndarray],
    values: dict[str, np.ndarray],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("source", "reynolds", "aoa", "t_start", "rel_l2", "tke", "mvpe"))
        for index in range(len(values["rel_l2"])):
            writer.writerow(
                (
                    str(metadata["source"][index]),
                    int(metadata["reynolds"][index]),
                    int(metadata["aoa"][index]),
                    int(metadata["t_start"][index]),
                    float(values["rel_l2"][index]),
                    float(values["tke"][index]),
                    float(values["mvpe"][index]),
                )
            )


def write_group_csv(
    path: Path,
    metadata: dict[str, np.ndarray],
    values: dict[str, np.ndarray],
) -> None:
    grouped: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (reynolds, aoa) in enumerate(
        zip(metadata["reynolds"], metadata["aoa"], strict=True)
    ):
        grouped[(int(reynolds), int(aoa))].append(index)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "reynolds",
                "aoa",
                "n_samples",
                "rel_l2_mean",
                "tke_mean",
                "mvpe_mean",
            )
        )
        for (reynolds, aoa), indices in sorted(grouped.items()):
            writer.writerow(
                (
                    reynolds,
                    aoa,
                    len(indices),
                    float(np.mean(values["rel_l2"][indices])),
                    float(np.mean(values["tke"][indices])),
                    float(np.mean(values["mvpe"][indices])),
                )
            )


def print_summary(summary: dict[str, Any]) -> None:
    raw = summary["raw"]
    scores = summary["scores"]
    print(f"\n=== {summary['name']} ===")
    print(f"Samples          : {summary['n_samples']}")
    print(f"Rel-L2 error     : {raw['rel_l2']:.6f}")
    print(f"TKE error        : {raw['tke']:.6f}")
    print(f"MVPE error       : {raw['mvpe']:.6f}")
    print(f"Coverage         : {raw['coverage']:.6f}")
    print(f"Mean sample seconds: {raw['mean_t_neural_s']:.8f}")
    print(f"Mean step seconds  : {raw['mean_step_seconds']:.8f} (diagnostic only)")
    print(f"Rel-L2 score     : {scores['rel_l2_score']:.4f}")
    print(f"TKE score        : {scores['tke_score']:.4f}")
    print(f"MVPE score       : {scores['mvpe_score']:.4f}")
    print(f"Time score       : {scores['time_score']:.4f}")
    print(f"SPS score        : {scores['sps_score']:.4f}")
    print(f"Diagnostic mean  : {scores['diagnostic_mean_score']:.4f}")
    print(f"Recovered final  : {scores['final_score']:.4f}")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with np.load(args.dataset, allow_pickle=False) as bundle:
        required = {"input", "target", "reynolds", "aoa", "t_start", "source"}
        missing = required - set(bundle.files)
        if missing:
            raise KeyError(f"Dataset is missing keys: {sorted(missing)}")
        inputs = np.asarray(bundle["input"], dtype=np.float32)
        target = np.asarray(bundle["target"], dtype=np.float32)
        metadata = {
            "reynolds": np.asarray(bundle["reynolds"]),
            "aoa": np.asarray(bundle["aoa"]),
            "t_start": np.asarray(bundle["t_start"]),
            "source": np.asarray(bundle["source"]),
        }

    sys.path.insert(0, str(args.kit_dir.resolve()))
    scoring = importlib.import_module("scoring")

    all_summaries: dict[str, Any] = {}

    persistence_started = time.perf_counter()
    persistence_prediction = persistence(inputs, t_out=target.shape[1])
    persistence_elapsed = time.perf_counter() - persistence_started
    persistence_summary, persistence_values = evaluate(
        name="persistence",
        prediction=persistence_prediction,
        target=target,
        lower=None,
        upper=None,
        elapsed=persistence_elapsed,
        scoring=scoring,
    )
    all_summaries["persistence"] = persistence_summary
    write_per_sample_csv(
        args.output_dir / "persistence_per_sample.csv", metadata, persistence_values
    )
    write_group_csv(
        args.output_dir / "persistence_by_condition.csv", metadata, persistence_values
    )
    print_summary(persistence_summary)

    if not args.skip_submission:
        sys.path.insert(0, str(args.submission_dir.resolve()))
        submission = importlib.import_module("submission")
        prediction, lower, upper, elapsed = run_submission(
            predict=submission.predict,
            inputs=inputs,
            batch_size=args.batch_size,
        )
        submission_summary, submission_values = evaluate(
            name="submission",
            prediction=prediction,
            target=target,
            lower=lower,
            upper=upper,
            elapsed=elapsed,
            scoring=scoring,
        )
        if args.save_arrays:
            saved_arrays: dict[str, np.ndarray] = {
                "input": inputs,
                "target": target,
                "prediction": prediction,
                **metadata,
            }
            if lower is not None and upper is not None:
                saved_arrays["lower"] = lower
                saved_arrays["upper"] = upper
            np.savez_compressed(
                args.output_dir / "submission_arrays.npz",
                **saved_arrays,
            )
        all_summaries["submission"] = submission_summary
        write_per_sample_csv(
            args.output_dir / "submission_per_sample.csv", metadata, submission_values
        )
        write_group_csv(
            args.output_dir / "submission_by_condition.csv", metadata, submission_values
        )
        print_summary(submission_summary)

        all_summaries["comparison"] = {
            "final_score_delta_vs_persistence": float(
                submission_summary["scores"]["final_score"]
                - persistence_summary["scores"]["final_score"]
            ),
            "rel_l2_error_reduction_fraction": float(
                1.0
                - submission_summary["raw"]["rel_l2"]
                / max(persistence_summary["raw"]["rel_l2"], 1e-12)
            ),
            "tke_error_reduction_fraction": float(
                1.0
                - submission_summary["raw"]["tke"]
                / max(persistence_summary["raw"]["tke"], 1e-12)
            ),
            "mvpe_error_reduction_fraction": float(
                1.0
                - submission_summary["raw"]["mvpe"]
                / max(persistence_summary["raw"]["mvpe"], 1e-12)
            ),
        }
        comparison = all_summaries["comparison"]
        print("\n=== DELTA VS PERSISTENCE ===")
        print(
            "Final score delta : "
            f"{comparison['final_score_delta_vs_persistence']:+.4f}"
        )
        print(
            "Rel-L2 reduction  : "
            f"{100 * comparison['rel_l2_error_reduction_fraction']:+.2f}%"
        )
        print(
            "TKE reduction     : "
            f"{100 * comparison['tke_error_reduction_fraction']:+.2f}%"
        )
        print(
            "MVPE reduction    : "
            f"{100 * comparison['mvpe_error_reduction_fraction']:+.2f}%"
        )

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    print(f"\nResults: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
