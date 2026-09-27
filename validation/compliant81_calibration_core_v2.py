"""Calibration math with the point parameters and channel lag promoted to arguments.

Sibling of ``compliant81_calibration_core``.  That module is bound by
``test_compliant81_calibration_core.py`` and is imported here, never edited and
never copied: every function that does not need to change is re-exported from
it, so the only behaviour this file can alter is the two things it exists to
alter.

WHY
---
``core.fixed_settings()`` hard-codes

    point_parameters  [1.11, 1.056, 0.036, -0.060]    fluctuation scale u/v, mean anchor u/v
    channel_lag       [2, 0]

Both were fitted against the *old* checkpoint's outputs and both are now known
to be wrong for a new one:

  * The fluctuation scale 1.11 was chosen under a metric that over-values TKE.
    Sweeping a scalar gain on the shipped chain's fluctuation, the leaderboard
    point score peaks at g = 1.00 -- *below* 1.11 -- so if a retrained model's
    intrinsic TKE improves, 1.11 over-inflates and costs Rel-L2.
  * ``core`` still applies lag 2 while ``submission_fno_lag1_v21`` ships lag 1;
    core was never updated when that changed.  The optimal lag is a function of
    how fast the model's fluctuation phase drifts, so a new checkpoint can move
    it again.

Holding either constant across a change of checkpoint is an assumption, not a
frozen protocol decision, and Phase E re-derives both on the 243-row pool by
leave-one-Reynolds-group-out.

WHAT IS NOT CHANGED
-------------------
Everything else, including the order the chain is fitted in: raw ->
``aligned_reference`` (anchor + fluctuation scale + lag) -> ``fit_probe`` ->
``probe_offsets`` -> ``fit_energy`` on the probe-adjusted field ->
``point_reference`` -> build tree -> ``fit_cap`` on the *tree's own runtime*
output.  ``self_test()`` asserts that with default arguments this module's
``aligned_reference`` is bit-identical to the original's.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compliant81_calibration_core as core  # noqa: E402

# Re-exported unchanged, so callers import one module and drift is impossible.
from compliant81_calibration_core import (  # noqa: E402,F401
    HELPER_SHA256,
    add_probe,
    fields,
    fit_cap,
    fit_energy,
    fit_probe,
    frozen_helpers,
    interval_constants,
    intervals_reference,
    point_reference,
    probe_offsets,
    require,
    uncapped_half_width,
    validate_cap,
    validate_energy,
    validate_probe,
)

# The inherited values, kept as defaults so that changing nothing changes nothing.
DEFAULT_POINT_PARAMETERS: tuple[float, float, float, float] = (1.11, 1.056, 0.036, -0.060)
DEFAULT_CHANNEL_LAG: tuple[int, int] = (2, 0)


def fixed_settings(
    point_parameters: Sequence[float] = DEFAULT_POINT_PARAMETERS,
    channel_lag: Sequence[int] = DEFAULT_CHANNEL_LAG,
) -> dict[str, Any]:
    """The original record with the two re-derivable settings supplied by the caller."""
    settings = core.fixed_settings()
    point_parameters = [float(value) for value in point_parameters]
    channel_lag = [int(value) for value in channel_lag]
    require(len(point_parameters) == 4, "point_parameters must be [scale_u, scale_v, mean_u, mean_v]")
    require(len(channel_lag) == 2, "channel_lag must be [lag_u, lag_v]")
    require(all(np.isfinite(point_parameters)), "Nonfinite point parameter")
    require(all(0 <= lag <= 19 for lag in channel_lag), "Channel lag outside the 20-frame input")
    settings["point_parameters"] = point_parameters
    settings["channel_lag"] = channel_lag
    settings["point_parameters_inherited"] = (
        point_parameters == list(DEFAULT_POINT_PARAMETERS)
    )
    settings["channel_lag_inherited"] = channel_lag == list(DEFAULT_CHANNEL_LAG)
    settings["re_derivation_required_for_new_checkpoint"] = True
    return settings


def aligned_reference(
    model_input: np.ndarray,
    raw_prediction: np.ndarray,
    point_parameters: Sequence[float] = DEFAULT_POINT_PARAMETERS,
    channel_lag: Sequence[int] = DEFAULT_CHANNEL_LAG,
) -> np.ndarray:
    """Historical NumPy alignment; production GPU parity is a separate check."""
    settings = fixed_settings(point_parameters, channel_lag)
    fields(model_input, raw_prediction)
    helper = frozen_helpers()
    aligned = helper.align(
        model_input,
        raw_prediction,
        np.asarray(settings["point_parameters"], dtype=np.float64),
    )
    return helper.lag(
        aligned,
        model_input,
        float(settings["channel_lag"][0]),
        float(settings["channel_lag"][1]),
    )


def self_test(n: int = 3, seed: int = 20260922) -> dict[str, Any]:
    """With default arguments this module must be bit-identical to the original."""
    rng = np.random.default_rng(seed)
    shape = (n, 20, 32, 64, 3)
    model_input = np.zeros(shape, dtype=np.float32)
    raw = np.zeros(shape, dtype=np.float32)
    model_input[..., 0] = rng.normal(0.155, 0.097, shape[:-1]).astype(np.float32)
    model_input[..., 1] = rng.normal(0.0, 0.016, shape[:-1]).astype(np.float32)
    raw[..., 0] = rng.normal(0.155, 0.090, shape[:-1]).astype(np.float32)
    raw[..., 1] = rng.normal(0.0, 0.015, shape[:-1]).astype(np.float32)

    original = core.aligned_reference(model_input, raw)
    ours = aligned_reference(model_input, raw)
    identical = bool(np.array_equal(original, ours))

    # And a non-default call must actually differ, or the argument does nothing.
    moved = aligned_reference(model_input, raw, (1.00, 1.056, 0.036, -0.060), (1, 0))
    responds = not bool(np.array_equal(original, moved))

    inherited = core.fixed_settings()
    return {
        "default_is_bit_identical_to_core": identical,
        "arguments_change_the_result": responds,
        "core_point_parameters": inherited["point_parameters"],
        "core_channel_lag": inherited["channel_lag"],
        "max_abs_delta_when_moved": float(np.abs(moved - original).max()),
        "passed": identical and responds,
    }


if __name__ == "__main__":
    import json

    report = self_test()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
