#!/usr/bin/env python3
"""What returning half-precision outputs does to the five subscores.

The competition FAQ states that the timed region includes moving the returned
prediction and bounds back to the harness, that this costs roughly 2 ms per
sample for a float32 prediction alone and roughly 8 ms with float32 bounds, and
that float64 doubles it -- so the cost scales with the bytes returned.  E6's
official time is 8.58 ms per sample, so most of its Time score is transfer.

The kit's scorer casts prediction, lower and upper to float32 on load
(scoring.py load_predictions), so a float16 return is scored exactly as the
float16-rounded values in float32.  This measures that on E6's own outputs:

  fp32        today's package
  fp16        every array rounded to nearest
  fp16_safe   prediction rounded to nearest; lower rounded down and upper
              rounded up, so no interval ever shrinks
  no_bounds   bounds omitted; the scorer's default band is used
"""
from __future__ import annotations

import argparse
import importlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from temporal_filter_sweep import KIT, POOLS, TIME_SCORE, load_tree, score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def to_half_safe(out: dict) -> dict:
    lower = out["lower"].astype(np.float16)
    upper = out["upper"].astype(np.float16)
    lower = np.where(lower.astype(np.float32) > out["lower"],
                     np.nextafter(lower, np.float16(-np.inf)), lower)
    upper = np.where(upper.astype(np.float32) < out["upper"],
                     np.nextafter(upper, np.float16(np.inf)), upper)
    return {"prediction": out["prediction"].astype(np.float16), "lower": lower, "upper": upper}


def as_scored(out: dict) -> dict:
    """What scoring.load_predictions does to whatever comes back."""
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def default_band(pred: np.ndarray) -> dict:
    half = 0.05 * np.abs(pred)
    return {"prediction": pred, "lower": pred - half, "upper": pred + half}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, default=ROOT / "submission_fno_full_v2_e6")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "artifacts/validation/output_dtype/e6_dtype_check.json")
    args = parser.parse_args()

    module = load_tree(args.tree)
    sys.path.insert(0, str(KIT))
    scoring = importlib.import_module("scoring")

    report = {}
    for pool, path in POOLS.items():
        with np.load(path, allow_pickle=False) as bundle:
            x = np.asarray(bundle["input"], dtype=np.float32)
            target = np.asarray(bundle["target"], dtype=np.float32)
        out = module.predict(x)
        half = {k: v.astype(np.float16) for k, v in out.items()}
        safe = to_half_safe(out)
        variants = {
            "fp32": out,
            "fp16": as_scored(half),
            "fp16_safe": as_scored(safe),
            "no_bounds": default_band(out["prediction"]),
        }
        assert np.all(safe["lower"].astype(np.float32) <= out["lower"])
        assert np.all(safe["upper"].astype(np.float32) >= out["upper"])
        assert np.all(np.isfinite(safe["lower"])) and np.all(safe["lower"] <= safe["upper"])
        report[pool] = {name: score(scoring, v, target) for name, v in variants.items()}

        # Bytes on the wire and a pickle round trip, as a crude stand-in for the harness.
        wire = {}
        for name, payload in (("fp32", out), ("fp16_safe", safe)):
            started = time.perf_counter()
            for _ in range(5):
                blob = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
                pickle.loads(blob)
            wire[name] = {"bytes_per_sample": len(blob) / len(x),
                          "pickle_roundtrip_ms_per_sample": (time.perf_counter() - started) / 5 / len(x) * 1e3}
        report[pool]["wire"] = wire

        base = report[pool]["fp32"]
        print(f"\n{pool} (n={len(x)})")
        for name in variants:
            s = report[pool][name]
            print(f"  {name:<10} rel {s['rel_l2_score']:.5f} tke {s['tke_score']:.5f} "
                  f"mvpe {s['mvpe_score']:.5f} sps {s['sps_score']:.4f} cov {s['coverage']:.4f}  "
                  f"d_rel {s['rel_l2_score'] - base['rel_l2_score']:+.5f} "
                  f"d_sps {s['sps_score'] - base['sps_score']:+.4f} "
                  f"d_final(time held) {s['final'] - base['final']:+.4f}")
        print(f"  wire: {json.dumps(wire)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"time_score_held": TIME_SCORE, "pools": report}, indent=2))
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
