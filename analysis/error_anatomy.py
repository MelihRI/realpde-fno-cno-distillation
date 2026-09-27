#!/usr/bin/env python3
"""Where does E6's Rel-L2 error live?

Decomposes the squared error of E6's shipped prediction on calibration243, DIAG and
GROUP-GATE along the axes that decide which research direction can pay:

  - time-mean vs fluctuation part (the scorer's Rel-L2 splits exactly into both),
  - lead time (frame 0..19),
  - condition (Reynolds, angle of attack): hidden error is 1.56x local, and only
    a condition mix weighted toward the hard cases would explain that,
  - spatio-temporal frequency: the FNO keeps modes (4, 12, 16); how much of the
    residual lies outside what its spectral layers can represent,
  - persistence reference, per lead time.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from temporal_filter_sweep import POOLS, load_tree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def rel_l2(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    p, t = pred[..., :2].reshape(len(pred), -1), target[..., :2].reshape(len(target), -1)
    return np.sqrt(((p - t) ** 2).sum(1)) / np.maximum(np.sqrt((t ** 2).sum(1)), 1e-8)


def main() -> int:
    module = load_tree(ROOT / "submission_fno_full_v2_e6")
    report = {}
    for pool, path in POOLS.items():
        with np.load(path, allow_pickle=False) as bundle:
            x = np.asarray(bundle["input"], dtype=np.float32)
            target = np.asarray(bundle["target"], dtype=np.float32)
            reynolds = np.asarray(bundle["reynolds"])
            aoa = np.asarray(bundle["aoa"])
        pred = module.predict(x)["prediction"]
        persist = np.repeat(x[:, -1:], 20, axis=1)
        err = (pred - target)[..., :2].astype(np.float64)
        energy = (target[..., :2].astype(np.float64) ** 2).sum()
        mean_err = err.mean(axis=1, keepdims=True)
        fluct_err = err - mean_err
        r = {
            "rel_l2_mean_of_samples": float(rel_l2(pred, target).mean()),
            "persistence_rel_l2": float(rel_l2(persist, target).mean()),
            "sq_error_share_time_mean": float((mean_err ** 2).sum() * 20 / (err ** 2).sum()),
            "sq_error_share_u": float((err[..., 0] ** 2).sum() / (err ** 2).sum()),
        }
        # Lead time.
        r["rel_l2_by_lead"] = [float(np.sqrt((err[:, k] ** 2).sum() / (target[:, k, ..., :2].astype(np.float64) ** 2).sum()))
                               for k in range(20)]
        r["persistence_rel_l2_by_lead"] = [
            float(np.sqrt((((persist - target)[:, k, ..., :2]).astype(np.float64) ** 2).sum()
                          / (target[:, k, ..., :2].astype(np.float64) ** 2).sum())) for k in range(20)]
        # Condition.
        per = rel_l2(pred, target)
        by_re, by_aoa = defaultdict(list), defaultdict(list)
        for v, re_, a in zip(per, reynolds, aoa):
            by_re[int(re_)].append(v)
            by_aoa[int(a)].append(v)
        r["rel_l2_by_reynolds"] = {k: [float(np.mean(v)), len(v)] for k, v in sorted(by_re.items())}
        r["rel_l2_by_aoa"] = {k: [float(np.mean(v)), len(v)] for k, v in sorted(by_aoa.items())}
        # Frequency content of the residual (per channel, FFT over t, y, x).
        spec = np.abs(np.fft.fftn(err, axes=(1, 2, 3))) ** 2
        ft = np.abs(np.fft.fftfreq(20) * 20)[None, :, None, None, None]
        fy = np.abs(np.fft.fftfreq(32) * 32)[None, None, :, None, None]
        fx = np.abs(np.fft.fftfreq(64) * 64)[None, None, None, :, None]
        inside = (ft < 4) & (fy < 12) & (fx < 16)
        r["residual_energy_share_inside_fno_modes"] = float(spec[np.broadcast_to(inside, spec.shape)].sum() / spec.sum())
        r["residual_energy_share_temporal_freq0"] = float(spec[np.broadcast_to(ft == 0, spec.shape)].sum() / spec.sum())
        tspec = np.abs(np.fft.fftn(target[..., :2].astype(np.float64) - target[..., :2].mean(axis=1, keepdims=True),
                                   axes=(1, 2, 3))) ** 2
        r["target_fluct_energy_share_inside_fno_modes"] = float(
            tspec[np.broadcast_to(inside, tspec.shape)].sum() / tspec.sum())
        r["error_energy_over_target_energy"] = float((err ** 2).sum() / energy)
        report[pool] = r
        print(f"\n== {pool}: rel_l2 {r['rel_l2_mean_of_samples']:.4f} (persistence {r['persistence_rel_l2']:.4f})")
        print(f"  sq-error share: time-mean {r['sq_error_share_time_mean']:.3f}, u {r['sq_error_share_u']:.3f}")
        print("  rel_l2 by lead: " + " ".join(f"{v:.3f}" for v in r["rel_l2_by_lead"][::3]))
        print("  persistence by lead: " + " ".join(f"{v:.3f}" for v in r["persistence_rel_l2_by_lead"][::3]))
        print("  by Re: " + " ".join(f"{k}:{v[0]:.3f}" for k, v in r["rel_l2_by_reynolds"].items()))
        print("  by AoA: " + " ".join(f"{k}:{v[0]:.3f}(n{v[1]})" for k, v in r["rel_l2_by_aoa"].items()))
        print(f"  residual energy inside FNO modes {r['residual_energy_share_inside_fno_modes']:.3f}, "
              f"at temporal freq 0 {r['residual_energy_share_temporal_freq0']:.3f}; "
              f"target fluctuation energy inside FNO modes {r['target_fluct_energy_share_inside_fno_modes']:.3f}")
    out = ROOT / "artifacts/validation/error_anatomy/e6_error_anatomy.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
