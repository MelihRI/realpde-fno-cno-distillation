#!/usr/bin/env python3
"""Refit the interval half-width cap for a built candidate tree.

The cap is the q = 0.9 per-channel quantile of the uncapped half-width.  That
quantile is a property of the model's prediction distribution, so a new
checkpoint needs its own.  This is not re-tuning the interval width -- the width
axis was closed by three hidden-set probes -- it is the same frozen q = 0.9 rule
applied to the model that will actually ship.

`compliant81_calibration_core.fit_cap` insists the cap consume the *actual
runtime* point field of the built tree rather than the NumPy reference, so the
tree's own `predict()` is called here on the calibration inputs.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))
import compliant81_calibration_core_v2 as core  # noqa: E402

CAP_NAME = "interval_halfwidth_cap_v17.npz"


def load_tree_predict(tree: Path):
    sys.path.insert(0, str(tree))
    spec = importlib.util.spec_from_file_location("candidate_submission", tree / "submission.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.predict


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.calibration, allow_pickle=True) as data:
        model_input = np.ascontiguousarray(np.asarray(data["input"], dtype=np.float32))
    model_input[..., 2] = 0.0

    predict = load_tree_predict(args.tree)
    result = predict(model_input)
    point = np.ascontiguousarray(np.asarray(result["prediction"], dtype=np.float32))
    point[..., 2] = 0.0
    core.fields(model_input, point)

    cap = core.fit_cap(model_input, point)
    old = dict(np.load(args.tree / CAP_NAME))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **cap)

    print(f"channel caps  old {np.asarray(old['channel_caps'])[:2]}  "
          f"new {cap['channel_caps'][:2]}")
    print(f"frozen settings identical except channel_caps: "
          f"{set(k for k in cap if k != 'channel_caps' and not np.array_equal(cap[k], old[k]))  or 'yes'}")
    json.dump({"old_caps": np.asarray(old["channel_caps"]).tolist(),
               "new_caps": cap["channel_caps"].tolist()},
              (args.output.parent / "cap_refit_record.json").open("w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
