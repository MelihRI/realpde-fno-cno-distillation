#!/usr/bin/env python3
"""Can the distillation teacher be made stronger with more diverse members?

Raw outputs on DIAG and GROUP-GATE.  Base: E6's model (FNO) + official CNO at 0.25.
Candidates added on top: official Transolver, the sim-only FNO/CNO/Transolver.  For
each, a small grid of weights is scored, then the best three-member blend is reported.
The weights are fitted on DIAG and read on GROUP-GATE, so the GATE column is out of sample.
"""
from __future__ import annotations

import itertools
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
MODELS = {
    "fno": ("fno", ROOT / "artifacts/training/full_v2/wise_ft/a7_best_point_a0.75.pth", False),
    "cno": ("cno", ROOT / "baseline_checkpoints/sim_real_ft/sim_real_cno.pth", True),
    "transolver": ("transolver", ROOT / "baseline_checkpoints/sim_real_ft/sim_real_transolver.pth", False),
    "sim_fno": ("fno", ROOT / "baseline_checkpoints/sim_pretrain/sim_fno.pth", False),
    "sim_cno": ("cno", ROOT / "baseline_checkpoints/sim_pretrain/sim_cno.pth", True),
}


def rel_l2(pred: np.ndarray, target: np.ndarray) -> float:
    p = pred[..., :2].reshape(len(pred), -1).astype(np.float64)
    t = target[..., :2].reshape(len(target), -1).astype(np.float64)
    return float(np.mean(np.sqrt(((p - t) ** 2).sum(1)) / np.maximum(np.sqrt((t ** 2).sum(1)), 1e-8)))


def main() -> int:
    sys.path.insert(0, str(KIT))
    from load_baseline import load_baseline
    norm = json.loads(NORMALIZER.read_text(encoding="utf-8-sig"))
    device = "cuda"
    mi, si, mt, st = [torch.tensor(norm[k], device=device)
                      for k in ("mean_input", "std_input", "mean_target", "std_target")]
    data = {p: tuple(np.asarray(np.load(path)[k], dtype=np.float32) for k in ("input", "target"))
            for p, path in POOLS.items()}
    preds = {p: {} for p in POOLS}
    for name, (arch, ckpt, half) in MODELS.items():
        model, meta = load_baseline(arch, str(ckpt), device=device)
        model = model.to(device).eval()
        with torch.inference_mode():
            for pool, (x, _) in data.items():
                outs = []
                for i in range(0, len(x), 8):
                    xn = (torch.from_numpy(np.ascontiguousarray(x[i:i + 8])).to(device) - mi) / si
                    if half:
                        with torch.autocast("cuda", dtype=torch.float16):
                            y = model(xn)
                    else:
                        y = model(xn)
                    outs.append((y.float() * st + mt).cpu().numpy())
                preds[pool][name] = np.concatenate(outs)
        del model
        torch.cuda.empty_cache()
        print(f"ran {name}", flush=True)

    report = {}
    for pool, (_, target) in data.items():
        fno = preds[pool]["fno"]
        base = rel_l2(fno, target)
        two = 0.75 * fno + 0.25 * preds[pool]["cno"]
        report[pool] = {"fno": base, "fno+0.25cno": rel_l2(two, target)}
        for name in MODELS:
            report[pool][f"{name} alone"] = rel_l2(preds[pool][name], target)
        for extra in ("transolver", "sim_fno", "sim_cno"):
            for w in (0.05, 0.1, 0.15, 0.2):
                blend = (1 - w) * two + w * preds[pool][extra]
                report[pool][f"fno+cno +{w} {extra}"] = rel_l2(blend, target)
        for wc, wt in itertools.product((0.2, 0.25, 0.3), (0.05, 0.1, 0.15)):
            blend = (1 - wc - wt) * fno + wc * preds[pool]["cno"] + wt * preds[pool]["transolver"]
            report[pool][f"fno {1 - wc - wt:.2f} cno {wc} trans {wt}"] = rel_l2(blend, target)
    for pool, rows in report.items():
        base = rows["fno"]
        print(f"\n{pool}")
        for name, v in rows.items():
            print(f"  {name:<34} {v:.5f} ({(v / base - 1) * 100:+.2f}%)")
    out = ROOT / "artifacts/validation/ensemble/teacher_search.json"
    out.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
