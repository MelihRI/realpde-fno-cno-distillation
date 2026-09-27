#!/usr/bin/env python3
"""Refit the probe and per-x energy calibration for the full-v2 checkpoint (E3).

E2 swapped in the Phase-B checkpoint and re-derived one global constant, the
fluctuation scale, raising it by m = 1.08 to compensate for the new model damping
its fluctuations by about 4%.  That recovered part of the TKE it lost, but the
curve saturates: across m = 1.00 .. 1.08 the TKE deficit shrank -1.27 -> -0.85
with increments decaying 0.149, 0.121, 0.092, 0.060.  A global scale cannot fix
a spatially varying deficit.

`input_energy_interpolation` is the spatially resolved version -- one lambda per
x column -- and `probe_regression` corrects the time mean at the 36 MVPE probes.
Both were fitted against the old checkpoint's output.  This refits them against
the new one, through the same frozen fit functions and in the same order as
`fit_compliant81_calibration.py`, and writes them for the E3 tree.

The one thing that must hold before any of it means anything: the alignment used
for fitting has to be the alignment the tree runs.  v21 lags u by ONE frame in
torch; `compliant81_calibration_core` was written for the lag-2 family.  So this
script first reproduces v21's runtime alignment in torch on the calibration
inputs and asserts that `core_v2.aligned_reference(..., channel_lag=(1, 0))`
matches it.  If it does not, nothing is written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))
import compliant81_calibration_core_v2 as core  # noqa: E402

PROBE_NAME = "probe_regression_v12.npz"
ENERGY_NAME = "input_energy_interpolation_v13.npz"


def zeroed(array: np.ndarray) -> np.ndarray:
    result = np.ascontiguousarray(np.asarray(array, dtype=np.float32))
    result[..., 2] = 0.0
    return result


def raw_predictions(packed: Path, inputs: np.ndarray, normalizer: dict, kit_dir: Path,
                    corrector: Path | None = None) -> np.ndarray:
    sys.path.insert(0, str(kit_dir))
    from load_baseline import load_baseline  # noqa: E402

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean_in, std_in, mean_t, std_t = (
        torch.as_tensor(np.asarray(normalizer[k], dtype=np.float32), device=device)
        for k in ("mean_input", "std_input", "mean_target", "std_target"))
    model, meta = load_baseline("fno", str(packed), device=device)
    if meta["missing_keys"] or meta["unexpected_keys"]:
        raise SystemExit(f"Non-strict load: {meta}")
    model = model.to(device).eval()
    correct = None
    if corrector is not None:
        from rpde_baselines.model.cno import CNO3d  # noqa: E402
        bundle = torch.load(corrector, map_location="cpu", weights_only=False)
        correct = CNO3d(**bundle["cno_kwargs"])
        correct.load_state_dict(bundle["model_state_dict"], strict=True)
        correct = correct.to(device).eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(inputs), 16):
            b = torch.from_numpy(np.ascontiguousarray(inputs[i:i + 16])).to(device)
            encoded = (b - mean_in) / std_in
            y = model(encoded)
            if correct is not None:
                y = y + correct(encoded)
            out.append((y * std_t + mean_t).cpu().numpy())
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return zeroed(np.concatenate(out))


def runtime_alignment(model_input: np.ndarray, raw: np.ndarray,
                      scale: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """v21's submission.py alignment, verbatim in torch, for the parity check."""
    x = torch.from_numpy(model_input)
    yb = torch.from_numpy(raw.copy())
    last = x[:, -1:, ...]
    temporal_mean = yb.mean(dim=1, keepdim=True)
    calibrated_mean = torch.lerp(temporal_mean, last, torch.from_numpy(anchor))
    yb = torch.addcmul(calibrated_mean, torch.from_numpy(scale), yb - temporal_mean)
    aligned = yb.clone()
    aligned[:, :1, ..., 0] = x[:, -1:, ..., 0]
    aligned[:, 1:, ..., 0] = yb[:, :-1, ..., 0]
    return zeroed(aligned.numpy())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--kit-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scale-u", type=float, required=True)
    parser.add_argument("--scale-v", type=float, required=True)
    parser.add_argument("--anchor-u", type=float, default=0.036)
    parser.add_argument("--anchor-v", type=float, default=-0.060)
    parser.add_argument("--corrector", type=Path, default=None,
                        help="Small CNO corrector whose output is added to the FNO's.")
    args = parser.parse_args()

    normalizer = json.loads(args.normalizer.read_text(encoding="utf-8-sig"))
    with np.load(args.calibration, allow_pickle=True) as data:
        model_input = zeroed(data["input"])
        target = zeroed(data["target"])
    core.fields(model_input, target)

    raw = raw_predictions(args.packed, model_input, normalizer, args.kit_dir, args.corrector)
    params = (args.scale_u, args.scale_v, args.anchor_u, args.anchor_v)

    # --- the parity check that everything downstream depends on -------------
    fitted_alignment = zeroed(core.aligned_reference(model_input, raw, params, (1, 0)))
    scale = np.array([args.scale_u, args.scale_v, 1.0], dtype=np.float32)
    anchor = np.array([args.anchor_u, args.anchor_v, 0.0], dtype=np.float32)
    runtime = runtime_alignment(model_input, raw, scale, anchor)
    delta = float(np.abs(fitted_alignment - runtime).max())
    scale_ref = float(np.abs(runtime).max())
    print(f"alignment parity: max |core_v2 - runtime| = {delta:.3e}  (field max {scale_ref:.3f})")
    if delta > 1e-4:
        raise SystemExit("core_v2 alignment does not match v21's runtime alignment; refusing to fit")

    aligned = fitted_alignment
    probe = core.fit_probe(aligned, model_input, target)
    mask, offsets = core.probe_offsets(aligned, model_input, probe)
    energy = core.fit_energy(core.add_probe(aligned, mask, offsets), model_input, target)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.output_dir / PROBE_NAME, **probe)
    np.savez(args.output_dir / ENERGY_NAME, **energy)
    lam = energy["lambda_x"]
    record = {
        "stage": "E3 probe + per-x energy refit against the full-v2 checkpoint",
        "packed": str(args.packed),
        "point_parameters": list(params),
        "channel_lag": [1, 0],
        "alignment_parity_max_abs": delta,
        "energy_lambda_x": {"min": float(lam.min()), "max": float(lam.max()),
                            "mean": float(lam.mean()),
                            "at_upper_clip": int((lam >= np.float32(0.8)).sum()),
                            "at_zero": int((lam <= 0).sum())},
        "cap_fitted_here": False,
    }
    (args.output_dir / "refit_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record["energy_lambda_x"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
