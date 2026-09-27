#!/usr/bin/env python3
"""Phase 1a: is there error to remove by averaging different models' predictions?

Raw model outputs only (no post-processing), physical units, on DIAG and
GROUP-GATE -- both held out of the DENSE training index.  For each partner model
the blend (1 - w) * E6-model + w * partner is scored at a few w.  A prediction
ensemble costs a second forward pass and, at 256 MB, needs int8 packing to fit,
so it is only worth building if the blend removes at least ~3% of Rel-L2 error.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "realpde_t1_starting_kit_v9/realpde_t1_starting_kit_v9"
NORMALIZER = ROOT / "training/normalizers/official_full_real.json"
POOLS = {"DIAG": ROOT / "artifacts/validation/dense_compliant81_v1/diag.npz",
         "GROUP-GATE": ROOT / "artifacts/validation/dense_compliant81_v1/group_gate.npz"}
FT = ROOT / "artifacts/training/full_v2"
BASE = ROOT / "baseline_checkpoints/sim_real_ft"
MODELS = {
    "E6m (A7 point, WiSE .75)": ("fno", FT / "wise_ft/a7_best_point_a0.75.pth"),
    "E5m (A1 rel, WiSE .75)": ("fno", FT / "wise_ft/s0rel_a0.75.pth"),
    "A7 rel endpoint": ("fno", FT / "phase_b/a7_dense/best_rel.pth"),
    "A1 seed 3407": ("fno", FT / "phase_b/sim0_s3407/best_rel.pth"),
    "pretrained FNO": ("fno", BASE / "sim_real_fno.pth"),
    "CNO": ("cno", BASE / "sim_real_cno.pth"),
}
WEIGHTS = (0.25, 0.5)


def rel_l2(pred: np.ndarray, target: np.ndarray) -> float:
    p = pred[..., :2].reshape(len(pred), -1).astype(np.float64)
    t = target[..., :2].reshape(len(target), -1).astype(np.float64)
    return float(np.mean(np.sqrt(((p - t) ** 2).sum(1)) / np.maximum(np.sqrt((t ** 2).sum(1)), 1e-8)))


def main() -> int:
    sys.path.insert(0, str(KIT))
    from load_baseline import load_baseline
    normalizer = json.loads(NORMALIZER.read_text(encoding="utf-8-sig"))
    device = "cuda"
    stats = [torch.tensor(normalizer[k], device=device)
             for k in ("mean_input", "std_input", "mean_target", "std_target")]
    data = {}
    for pool, path in POOLS.items():
        with np.load(path, allow_pickle=False) as bundle:
            data[pool] = (np.asarray(bundle["input"], dtype=np.float32),
                          np.asarray(bundle["target"], dtype=np.float32))

    preds = {pool: {} for pool in POOLS}
    for name, (arch, ckpt) in MODELS.items():
        model, meta = load_baseline(arch, str(ckpt), device=device)
        model = model.to(device).eval()
        if meta["missing_keys"] or meta["unexpected_keys"]:
            raise SystemExit(f"{name}: non-strict load")
        mean_in, std_in, mean_t, std_t = stats
        with torch.inference_mode():
            for pool, (x, _) in data.items():
                outs = []
                for i in range(0, len(x), 8):
                    xb = torch.from_numpy(np.ascontiguousarray(x[i:i + 8])).to(device)
                    out = model((xb - mean_in) / std_in) * std_t + mean_t
                    out[..., 2] = 0.0
                    outs.append(out.float().cpu().numpy())
                preds[pool][name] = np.concatenate(outs)
        del model
        torch.cuda.empty_cache()
        print(f"ran {name}", flush=True)

    anchor = "E6m (A7 point, WiSE .75)"
    report = {}
    for pool, (_, target) in data.items():
        base = rel_l2(preds[pool][anchor], target)
        rows = {name: {"alone": rel_l2(p, target)} for name, p in preds[pool].items()}
        for name, p in preds[pool].items():
            if name == anchor:
                continue
            for w in WEIGHTS:
                rows[name][f"blend_w{w}"] = rel_l2((1 - w) * preds[pool][anchor] + w * p, target)
        fnos = [p for n, (a, _) in MODELS.items() for nm, p in preds[pool].items() if nm == n and a == "fno"]
        rows["mean of all FNOs"] = {"alone": rel_l2(np.mean(fnos, axis=0), target)}
        report[pool] = rows
        print(f"\n{pool}: E6m raw rel_l2 {base:.5f}")
        for name, r in rows.items():
            extra = "  ".join(f"{k} {v:.5f} ({(v / base - 1) * 100:+.2f}%)" for k, v in r.items() if k != "alone")
            print(f"  {name:<26} alone {r['alone']:.5f} ({(r['alone'] / base - 1) * 100:+.2f}%)  {extra}")
    out = ROOT / "artifacts/validation/ensemble/ensemble_potential.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
