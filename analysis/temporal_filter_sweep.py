#!/usr/bin/env python3
"""Temporal smoothing filter on the E6 point field: fit on calibration243, sweep the blend.

Background (training/autoresearch.md, 2026-09-22): a symmetric temporal kernel
fitted in closed form to the v21 field removed 11.6% of the squared residual,
and a fractional lag of 0.75 -- a partial two-frame average -- gained about
+0.03 local final on all four pools.  The blend sweep that should have followed
was never run, because the full fine-tune programme took over.  This finishes it
on the model that actually ships, E6.

Filter, per channel c in {u, v}:

    F = P + lam_c * sum_j a_cj * (S(t + j) + S(t - j) - 2 P(t))

The taps sum to one by construction, so a constant field passes unchanged.  S
extends P to the left with the measured input frames that precede it in the
aligned sequence (u is lagged one frame, so its left neighbour is input[-2];
v's is input[-1]) and to the right by repeating the last frame.  The a_cj are
the least-squares fit on calibration243; lam blends between identity (0) and the
fit (1), because the fit minimises squared error while TKE pays for the
fluctuation energy that smoothing removes.

The filter sits at the end of the device-side point chain -- after the probe
correction, before the static anchor and the intervals -- so the probe, energy
and anchor parameters stay as fitted and only the interval cap needs a refit
for the chosen setting.

Selection rule, declared before any result was seen: among settings whose
final-score delta (Time held at E6's official value) is positive on all three
pools, take the largest mean delta.  If none is positive on all three, E6 stands.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "realpde_t1_starting_kit_v9/realpde_t1_starting_kit_v9"
POOLS = {
    "calibration243": ROOT / "artifacts/validation/compliant81_last_block_deployment_data_v1/calibration243.npz",
    "DIAG": ROOT / "artifacts/validation/dense_compliant81_v1/diag.npz",
    "GROUP-GATE": ROOT / "artifacts/validation/dense_compliant81_v1/group_gate.npz",
}
FIT_POOL = "calibration243"
TIME_SCORE = 90.214056  # E6's official Time, held fixed so only accuracy and SPS move
EXPONENT = 0.6854
FINAL_WEIGHTS = {"rel_l2_score": 0.5, "tke_score": 0.1, "mvpe_score": 0.1,
                 "time_score": 0.1, "sps_score": 0.2}
POINT_WEIGHTS = {"rel_l2_score": 5 / 7, "tke_score": 1 / 7, "mvpe_score": 1 / 7}
BATCH = 16  # the tree's own internal batch, so batch boundaries match predict()


def power_mean(scores: dict, weights: dict) -> float:
    return sum(w * max(scores[k], 0.0) ** EXPONENT for k, w in weights.items()) ** (1 / EXPONENT)


def load_tree(tree: Path):
    sys.path.insert(0, str(tree))
    spec = importlib.util.spec_from_file_location("tree_submission", tree / "submission.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def point_chain(module, x: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """predict()'s device-side chain for one batch, up to and excluding p = 0."""
    model, device = module._get_model()
    mean_in, std_in, mean_tgt, std_tgt, fluct, anchor, lam_x = module._state["tensors"]
    xb = torch.from_numpy(np.ascontiguousarray(x)).to(device)
    yb = model((xb - mean_in) / std_in) * std_tgt + mean_tgt
    temporal_mean = yb.mean(dim=1, keepdim=True)
    calibrated_mean = torch.lerp(temporal_mean, xb[:, -1:, ...], anchor)
    yb = torch.addcmul(calibrated_mean, fluct, yb - temporal_mean)
    aligned = yb.clone()
    aligned[:, :1, ..., 0] = xb[:, -1:, ..., 0]
    aligned[:, 1:, ..., 0] = yb[:, :-1, ..., 0]
    probe_indices, probe_correction = module._probe_mean_correction(aligned, xb)
    calibrated = module._apply_input_energy_calibration(aligned, xb, lam_x)
    if probe_indices.numel() > 0:
        batch, steps, height, width, channels = calibrated.shape
        flat = calibrated.reshape(batch, steps, height * width, channels)
        selected = flat.index_select(2, probe_indices)
        selected[..., :2] += probe_correction[:, None, :, :]
        flat.index_copy_(2, probe_indices, selected)
    return calibrated, xb


def second_differences(field: torch.Tensor, x: torch.Tensor, kmax: int) -> torch.Tensor:
    """D_j = S(t + j) + S(t - j) - 2 P(t) for u/v, j = 1..kmax -> (kmax, B, T, H, W, 2)."""
    uv = field[..., :2]
    steps = uv.shape[1]
    left = torch.stack((x[:, -1 - kmax:-1, ..., 0], x[:, -kmax:, ..., 1]), dim=-1)
    right = uv[:, -1:].expand(-1, kmax, -1, -1, -1)
    ext = torch.cat((left, uv, right), dim=1)
    return torch.stack([
        ext[:, kmax + j:kmax + j + steps] + ext[:, kmax - j:kmax - j + steps] - 2.0 * uv
        for j in range(1, kmax + 1)
    ])


def apply_filter(field: torch.Tensor, x: torch.Tensor, coeffs: np.ndarray,
                 lam: tuple[float, float]) -> torch.Tensor:
    """coeffs (2, K) per channel; lam (lam_u, lam_v)."""
    if lam[0] == 0.0 and lam[1] == 0.0:
        return field
    d = second_differences(field, x, coeffs.shape[1])
    weights = torch.as_tensor(coeffs * np.asarray(lam)[:, None], dtype=field.dtype,
                              device=field.device)
    out = field.clone()
    out[..., :2] += torch.einsum("kbthwc,ck->bthwc", d, weights)
    return out


def tail(module, prediction: np.ndarray, x: np.ndarray) -> dict:
    """predict()'s host-side tail: static anchor, then the capped, shifted intervals."""
    prediction = prediction.copy()
    prediction[..., 2] = 0.0
    mask_frames = x[:, [0, x.shape[1] // 2, -1], ..., :2]
    static_pixels = np.max(np.abs(mask_frames), axis=(1, 4)) <= module._STATIC_INPUT_EPSILON
    sb, sy, sx = np.nonzero(static_pixels)
    prediction[sb, :, sy, sx, :2] = x[sb, -1, sy, sx, :2][:, None, :]
    center_shift = np.subtract(x[:, -1:, ...], prediction)
    half_width = np.abs(center_shift)
    half_width *= module._FORECAST_DELTA_SLOPE
    half_width += module._INTERVAL_BASE
    temporal_std = np.std(prediction, axis=1, keepdims=True)
    temporal_std *= module._TEMPORAL_STD_SLOPE
    half_width += temporal_std
    half_width_uv = torch.from_numpy(half_width[..., :2])
    torch.minimum(half_width_uv, module._INTERVAL_HALF_WIDTH_CAP_CPU, out=half_width_uv)
    center_shift *= module._SPS_CENTER_BETA
    lower = prediction - half_width
    lower += center_shift
    upper = lower + half_width
    upper += half_width
    return {"prediction": prediction, "lower": lower, "upper": upper}


def score(scoring, out: dict, target: np.ndarray) -> dict:
    pred = out["prediction"]
    channels = scoring.measured_channels(target)
    scores = {
        "rel_l2_score": scoring.score_error(float(np.mean(scoring.rel_l2_per_sample(pred, target, channels)))),
        "tke_score": scoring.score_error(float(np.mean(scoring.tke_rel_l2_per_sample(pred, target, channels)))),
        "mvpe_score": scoring.score_error(float(np.mean(scoring.mvpe_rel_l2_per_sample(pred, target)))),
    }
    sps, coverage = scoring.aggregate_sps(pred, target, channels, lower=out["lower"], upper=out["upper"])
    scores["sps_score"] = scoring.score_sps(float(sps))
    scores["coverage"] = float(coverage)
    scores["time_score"] = TIME_SCORE
    scores["point"] = power_mean(scores, POINT_WEIGHTS)
    scores["final"] = power_mean(scores, FINAL_WEIGHTS)
    return scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, default=ROOT / "submission_fno_full_v2_e6")
    parser.add_argument("--orders", type=int, nargs="+", default=[1, 2, 3, 5, 8])
    parser.add_argument("--lams", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--output", type=Path,
                        default=ROOT / "artifacts/validation/temporal_filter/sweep_e6.json")
    args = parser.parse_args()
    kmax = max(args.orders)

    module = load_tree(args.tree)
    sys.path.insert(0, str(KIT))
    scoring = importlib.import_module("scoring")

    data, fields = {}, {}
    with torch.inference_mode():
        for pool, path in POOLS.items():
            with np.load(path, allow_pickle=False) as bundle:
                x = np.asarray(bundle["input"], dtype=np.float32)
                target = np.asarray(bundle["target"], dtype=np.float32)
            data[pool] = (x, target)
            fields[pool] = torch.cat([point_chain(module, x[i:i + BATCH])[0].cpu()
                                      for i in range(0, len(x), BATCH)])

            # Parity: the replica with no filter must be predict() itself.
            reference = module.predict(x)
            replica = tail(module, fields[pool].numpy(), x)
            parity = max(float(np.max(np.abs(replica[k] - reference[k])))
                         for k in ("prediction", "lower", "upper"))
            print(f"[parity] {pool}: n={len(x)} max|replica - predict| = {parity:.3e}", flush=True)
            if parity > 1e-5:
                raise SystemExit(f"replica does not reproduce predict() on {pool}")

        # Normal equations on the fit pool only, per channel, float64.
        device = module._state["device"]
        gram = torch.zeros(2, kmax, kmax, dtype=torch.float64, device=device)
        rhs = torch.zeros(2, kmax, dtype=torch.float64, device=device)
        base_sse = torch.zeros(2, dtype=torch.float64, device=device)
        x_fit, t_fit = data[FIT_POOL]
        for i in range(0, len(x_fit), BATCH):
            field = fields[FIT_POOL][i:i + BATCH].to(device)
            xb = torch.from_numpy(x_fit[i:i + BATCH]).to(device)
            residual = (torch.from_numpy(t_fit[i:i + BATCH, ..., :2]).to(device) - field[..., :2]).double()
            d = second_differences(field, xb, kmax).double()
            for c in range(2):
                dc = d[..., c].reshape(kmax, -1)
                rc = residual[..., c].reshape(-1)
                gram[c] += dc @ dc.T
                rhs[c] += dc @ rc
                base_sse[c] += rc @ rc

        coefficients, fit_report = {}, {}
        for order in args.orders:
            coeffs = np.stack([torch.linalg.solve(gram[c, :order, :order], rhs[c, :order]).cpu().numpy()
                               for c in range(2)])
            removed = [float((rhs[c, :order] @ torch.from_numpy(coeffs[c]).to(device)) / base_sse[c])
                       for c in range(2)]
            coefficients[order] = coeffs
            fit_report[order] = {"coefficients": coeffs.tolist(),
                                 "fraction_of_sse_removed_in_sample": removed}
            print(f"[fit] order {order}: SSE removed u {removed[0]:.4f} v {removed[1]:.4f}  "
                  f"taps u {np.round(coeffs[0], 3).tolist()}  v {np.round(coeffs[1], 3).tolist()}",
                  flush=True)

        def evaluate(pool: str, coeffs: np.ndarray | None, lam: tuple[float, float]) -> dict:
            x, target = data[pool]
            parts = []
            for i in range(0, len(x), BATCH):
                field = fields[pool][i:i + BATCH].to(device)
                if coeffs is not None:
                    field = apply_filter(field, torch.from_numpy(x[i:i + BATCH]).to(device), coeffs, lam)
                parts.append(field.cpu())
            return score(scoring, tail(module, torch.cat(parts).numpy(), x), target)

        baseline = {pool: evaluate(pool, None, (0.0, 0.0)) for pool in POOLS}
        for pool, s in baseline.items():
            print(f"[E6] {pool}: rel {s['rel_l2_score']:.4f} tke {s['tke_score']:.4f} "
                  f"mvpe {s['mvpe_score']:.4f} sps {s['sps_score']:.4f} final {s['final']:.4f}", flush=True)

        results = []
        keys = ("rel_l2_score", "tke_score", "mvpe_score", "sps_score", "point", "final")
        for order in args.orders:
            for lam in args.lams:
                for lam_pair in ((lam, lam), (lam, 0.0)):
                    row = {"order": order, "lam_u": lam_pair[0], "lam_v": lam_pair[1], "pools": {}}
                    for pool in POOLS:
                        s = evaluate(pool, coefficients[order], lam_pair)
                        row["pools"][pool] = {"scores": s,
                                              "delta": {k: s[k] - baseline[pool][k] for k in keys}}
                    finals = [row["pools"][p]["delta"]["final"] for p in POOLS]
                    row["mean_delta_final"] = float(np.mean(finals))
                    row["all_positive"] = all(f > 0 for f in finals)
                    results.append(row)
                    print(f"order {order} lam_u {lam_pair[0]:.2f} lam_v {lam_pair[1]:.2f} | "
                          + " | ".join(
                              f"{p[:5]} rel {row['pools'][p]['delta']['rel_l2_score']:+.3f} "
                              f"tke {row['pools'][p]['delta']['tke_score']:+.3f} "
                              f"sps {row['pools'][p]['delta']['sps_score']:+.3f} "
                              f"fin {row['pools'][p]['delta']['final']:+.4f}" for p in POOLS)
                          + f" | mean {row['mean_delta_final']:+.4f}{' ALL+' if row['all_positive'] else ''}",
                          flush=True)

    eligible = [r for r in results if r["all_positive"]]
    winner = max(eligible, key=lambda r: r["mean_delta_final"]) if eligible else None
    if winner:
        print(f"\nSELECTED: order {winner['order']} lam_u {winner['lam_u']} lam_v {winner['lam_v']} "
              f"mean delta final {winner['mean_delta_final']:+.4f}")
    else:
        print("\nSELECTED: none -- no setting is positive on all three pools; E6 stands")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "tree": str(args.tree), "fit_pool": FIT_POOL, "time_score_held": TIME_SCORE,
        "fit": {str(k): v for k, v in fit_report.items()},
        "baseline": baseline, "results": results,
        "selected": None if winner is None else {k: winner[k] for k in ("order", "lam_u", "lam_v",
                                                                        "mean_delta_final")},
    }, indent=2))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
