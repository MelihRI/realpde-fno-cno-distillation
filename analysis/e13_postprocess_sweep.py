#!/usr/bin/env python3
"""Re-check E13's post-processing constants on its own model.

The channel lag (u 1, v 0), the last-input mean anchor (0.036, -0.060) and the
interval-centre shift (0.475, 0.175) were tuned for earlier models.  E13's FNO
is a distilled student with different amplitude and phase behaviour, so each is
screened here by replaying E13's chain from cached raw model outputs (probe and
energy parameters held; a winner would be refitted before shipping).

Adoption rule, fixed before running: final (Time held) up on all three pools and
Rel-L2 not down on any, so no gain rests on TKE alone.
"""
from __future__ import annotations

import importlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from temporal_filter_sweep import KIT, POOLS, load_tree, score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    module = load_tree(ROOT / "submission_fno_full_v2_e13")
    sys.path.insert(0, str(KIT))
    scoring = importlib.import_module("scoring")
    model, device = module._get_model()
    mean_in, std_in, mean_tgt, std_tgt, fluct, _, lam_x = module._state["tensors"]
    delta_slope, base, std_slope, _, cap = module._tail_constants(device)
    width = float(module._HIDDEN_SET_WIDTH_SCALE)

    def run(raw, xb, lag_u, lag_v, anchor, beta):
        anchor_t = torch.tensor([anchor[0], anchor[1], 0.0], device=device)
        tm = raw.mean(dim=1, keepdim=True)
        yb = torch.addcmul(torch.lerp(tm, xb[:, -1:], anchor_t), fluct, raw - tm)
        aligned = yb.clone()
        for c, lag in ((0, lag_u), (1, lag_v)):
            if lag == 1:
                aligned[:, :1, ..., c] = xb[:, -1:, ..., c]
                aligned[:, 1:, ..., c] = yb[:, :-1, ..., c]
        pi, pc = module._probe_mean_correction(aligned, xb)
        cal = module._apply_input_energy_calibration(aligned, xb, lam_x)
        b, s, h, w, ch = cal.shape
        flat = cal.reshape(b, s, h * w, ch)
        sel = flat.index_select(2, pi)
        sel[..., :2] += pc[:, None, :, :]
        flat.index_copy_(2, pi, sel)
        cal[..., 2] = 0.0
        beta_t = torch.tensor([beta[0], beta[1], 0.0], device=device)
        pred, lower, upper = module._device_tail(cal.float(), xb,
                                                 (delta_slope, base, std_slope, beta_t, cap))
        return pred.cpu().numpy(), lower.cpu().numpy(), upper.cpu().numpy()

    variants = {"E13": (1, 0, (0.036, -0.060), (0.475, 0.175))}
    for lag_u, lag_v in ((0, 0), (1, 1), (0, 1)):
        variants[f"lag u{lag_u} v{lag_v}"] = (lag_u, lag_v, (0.036, -0.060), (0.475, 0.175))
    for au, av in itertools.product((0.0, 0.036, 0.08), (-0.10, -0.060, -0.02)):
        if (au, av) != (0.036, -0.060):
            variants[f"anchor {au},{av}"] = (1, 0, (au, av), (0.475, 0.175))
    for bu, bv in itertools.product((0.4, 0.475, 0.55), (0.10, 0.175, 0.25)):
        if (bu, bv) != (0.475, 0.175):
            variants[f"beta {bu},{bv}"] = (1, 0, (0.036, -0.060), (bu, bv))

    results = {name: {} for name in variants}
    with torch.inference_mode():
        for pool, path in POOLS.items():
            with np.load(path, allow_pickle=False) as bundle:
                x = np.asarray(bundle["input"], dtype=np.float32)
                target = np.asarray(bundle["target"], dtype=np.float32)
            raws = []
            for i in range(0, len(x), 16):
                xb = torch.from_numpy(np.ascontiguousarray(x[i:i + 16])).to(device)
                raws.append((xb, model((xb - mean_in) / std_in) * std_tgt + mean_tgt))
            for name, (lu, lv, anchor, beta) in variants.items():
                parts = [run(raw, xb, lu, lv, anchor, beta) for xb, raw in raws]
                out = {k: np.concatenate([p[j] for p in parts]) for j, k in
                       enumerate(("prediction", "lower", "upper"))}
                results[name][pool] = score(scoring, out, target)
            print(f"done {pool}", flush=True)

    base = results["E13"]
    adopted = []
    for name, per_pool in results.items():
        if name == "E13":
            continue
        d = {p: {k: per_pool[p][k] - base[p][k] for k in ("rel_l2_score", "tke_score", "sps_score", "final")}
             for p in POOLS}
        ok = all(d[p]["final"] > 0 and d[p]["rel_l2_score"] >= 0 for p in POOLS)
        if ok:
            adopted.append(name)
        print(f"{name:<18} " + " | ".join(
            f"{p[:5]} fin {d[p]['final']:+.4f} rel {d[p]['rel_l2_score']:+.3f} tke {d[p]['tke_score']:+.3f} "
            f"sps {d[p]['sps_score']:+.3f}" for p in POOLS) + ("  <- passes" if ok else ""))
    print("passing:", adopted or "none")
    out = ROOT / "artifacts/validation/e13_postprocess_sweep.json"
    out.write_text(json.dumps({"results": results, "passing": adopted}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
