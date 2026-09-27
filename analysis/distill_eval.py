#!/usr/bin/env python3
"""Raw-model comparison after ensemble distillation (no post-processing).

On DIAG and GROUP-GATE: E6's model, the FNO+CNO blend the student was taught,
each student checkpoint, and WiSE-FT interpolations between E6's model and the
student (weights mixed in memory, frozen BatchNorm buffers kept).  Answers how
much of the blend's Rel-L2 gain the single FNO recovered, and at which alpha.
"""
from __future__ import annotations

import argparse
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
E6M = ROOT / "artifacts/training/full_v2/wise_ft/a7_best_point_a0.75.pth"
CNO = ROOT / "baseline_checkpoints/sim_real_ft/sim_real_cno.pth"


def rel_l2(pred: np.ndarray, target: np.ndarray) -> float:
    p = pred[..., :2].reshape(len(pred), -1).astype(np.float64)
    t = target[..., :2].reshape(len(target), -1).astype(np.float64)
    return float(np.mean(np.sqrt(((p - t) ** 2).sum(1)) / np.maximum(np.sqrt((t ** 2).sum(1)), 1e-8)))


def state_of(path: Path) -> dict:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    return raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--students", type=Path, nargs="+", required=True)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.5, 0.75, 1.0, 1.25])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(KIT))
    from load_baseline import load_baseline
    norm = json.loads(NORMALIZER.read_text(encoding="utf-8-sig"))
    device = "cuda"
    mi, si, mt, st = [torch.tensor(norm[k], device=device)
                      for k in ("mean_input", "std_input", "mean_target", "std_target")]
    data = {p: tuple(np.asarray(np.load(path)[k], dtype=np.float32) for k in ("input", "target"))
            for p, path in POOLS.items()}

    fno, _ = load_baseline("fno", str(E6M), device=device)
    fno = fno.to(device).eval()
    cno, _ = load_baseline("cno", str(CNO), device=device)
    cno = cno.to(device).eval()
    base_state = {k: v.clone() for k, v in fno.state_dict().items()}

    def run(model, pool: str, half: bool = False) -> np.ndarray:
        x = data[pool][0]
        outs = []
        with torch.inference_mode():
            for i in range(0, len(x), 8):
                xn = (torch.from_numpy(np.ascontiguousarray(x[i:i + 8])).to(device) - mi) / si
                if half:
                    with torch.autocast("cuda", dtype=torch.float16):
                        y = model(xn)
                else:
                    y = model(xn)
                outs.append((y.float() * st + mt).cpu().numpy())
        return np.concatenate(outs)

    e6 = {p: run(fno, p) for p in POOLS}
    cn = {p: run(cno, p, half=True) for p in POOLS}
    report = {}
    for pool, (_, target) in data.items():
        base = rel_l2(e6[pool], target)
        report[pool] = {"E6m": base, "blend_0.25": rel_l2(0.75 * e6[pool] + 0.25 * cn[pool], target)}

    for student in args.students:
        tuned = state_of(student)
        for alpha in args.alphas:
            mixed = {}
            for key, b in base_state.items():
                t = tuned[key].to(b.device)
                if "running_" in key or not (torch.is_floating_point(b) or b.is_complex()):
                    mixed[key] = b
                else:
                    mixed[key] = ((1 - alpha) * b + alpha * t).to(b.dtype)
            fno.load_state_dict(mixed)
            for pool, (_, target) in data.items():
                report[pool][f"{student.parent.name}/{student.stem} a{alpha}"] = rel_l2(run(fno, pool), target)
        fno.load_state_dict(base_state)

    for pool, rows in report.items():
        base = rows["E6m"]
        print(f"\n{pool}")
        for name, v in rows.items():
            print(f"  {name:<34} {v:.5f}  ({(v / base - 1) * 100:+.2f}%)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
