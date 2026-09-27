#!/usr/bin/env python3
"""Take any fp32 checkpoint through Phase E and produce a scored candidate tree.

The sim0 checkpoint went through these steps by hand on 2026-09-24 and produced
E4.  This makes the same pipeline one command, so every Phase-B checkpoint is
treated identically and the comparison between them is fair:

  1. pack to fp16 and verify parity                pack_and_verify_full_v2_candidate
  2. tree = v21 with the checkpoint swapped
  3. sweep the global fluctuation scale m on calibration243, pick argmax point
  4. refit probe ridge + per-x energy at that m      refit_full_v2_e3 (alignment parity checked)
  5. refit the interval cap from the tree's own runtime output   refit_full_v2_cap
  6. score the finished tree on calibration243 and DIAG, against v21

Selection happens only on calibration243 (the refit pool) and DIAG.  GROUP-GATE
and the 242 pool are never opened here -- they are once-only and belong to the
final candidate alone.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "realpde_t1_starting_kit_v9/realpde_t1_starting_kit_v9"
NORMALIZER = ROOT / "training/normalizers/official_full_real.json"
CAL243 = ROOT / "artifacts/validation/compliant81_last_block_deployment_data_v1/calibration243.npz"
DIAG = ROOT / "artifacts/validation/dense_compliant81_v1/diag.npz"
INCUMBENT = ROOT / "submission"
BASE_SCALE = (1.11, 1.056)

P = 0.6854
W = {"rel_l2_score": 5 / 7, "tke_score": 1 / 7, "mvpe_score": 1 / 7}


def point(scores: dict) -> float:
    return sum(W[k] * max(scores[k], 0) ** P for k in W) ** (1 / P)


def run(args: list, quiet: bool = True) -> None:
    result = subprocess.run([str(a) for a in args], cwd=ROOT, capture_output=quiet, text=True)
    if result.returncode != 0:
        raise SystemExit(f"FAILED: {' '.join(map(str, args))}\n{result.stdout}\n{result.stderr}")


def clean(tree: Path) -> None:
    for cache in tree.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)


def set_scale(tree: Path, m: float) -> tuple[float, float]:
    su, sv = round(BASE_SCALE[0] * m, 5), round(BASE_SCALE[1] * m, 5)
    path = tree / "submission.py"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    hits = [i for i, l in enumerate(lines) if l.startswith("_FLUCTUATION_SCALE = np.array(")]
    if len(hits) != 1:
        raise SystemExit("could not locate exactly one _FLUCTUATION_SCALE line")
    lines[hits[0]] = f"_FLUCTUATION_SCALE = np.array([{su}, {sv}, 1.0], dtype=np.float32)\n"
    path.write_text("".join(lines), encoding="utf-8")
    return su, sv


def evaluate(tree: Path, dataset: Path, out: Path) -> dict:
    if out.exists():
        shutil.rmtree(out)
    run([sys.executable, "validation/evaluate_submission.py", "--dataset", dataset,
         "--submission-dir", tree, "--kit-dir", KIT, "--output-dir", out])
    clean(tree)
    summary = json.loads((out / "summary.json").read_text())["submission"]
    return {**summary["scores"], "coverage": summary["raw"]["coverage"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--m-grid", type=float, nargs="+", default=[1.00, 1.02, 1.04, 1.06, 1.08])
    parser.add_argument("--base-tree", type=Path, default=INCUMBENT,
                        help="Tree whose code and format the candidate inherits (default v21).")
    parser.add_argument("--anchor-u", type=float, default=0.0,
                        help="Must equal the base tree's _LAST_INPUT_ANCHOR (0.0 in submission/).")
    parser.add_argument("--anchor-v", type=float, default=-0.060)
    parser.add_argument("--corrector", type=Path, default=None,
                        help="Small CNO corrector, copied into the tree as corrector_cno.pth "
                             "(the base tree must know how to load it).")
    args = parser.parse_args()

    work = ROOT / "artifacts/validation/phase_e" / args.name
    tree = ROOT / f"submission_fno_full_v2_{args.name}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    print(f"[1] pack {args.checkpoint.name}", flush=True)
    run([sys.executable, "validation/pack_and_verify_full_v2_candidate.py",
         "--checkpoint", args.checkpoint,
         "--base-checkpoint", ROOT / "baseline_checkpoints/sim_real_ft/sim_real_fno.pth",
         "--official-packed", ROOT / "baseline_checkpoints/sim_real_ft/sim_real_fno_fp16.pth",
         "--kit-dir", KIT, "--calibration", CAL243, "--normalizer", NORMALIZER,
         "--output-dir", work / "pack"])
    parity = json.loads((work / "pack/packed_verification.json").read_text())
    print(f"    parity {parity['prediction_parity']['relative_l2_packed_vs_fp32']:.2e}", flush=True)

    print(f"[2] tree = {args.base_tree.name} with the checkpoint swapped", flush=True)
    if tree.exists():
        shutil.rmtree(tree)
    shutil.copytree(args.base_tree, tree)
    clean(tree)
    shutil.copy2(work / "pack/model_fp16.pth", tree / "sim_real_fno_fp16.pth")
    if args.corrector is not None:
        shutil.copy2(args.corrector, tree / "corrector_cno.pth")

    print(f"[3] fluctuation-scale sweep on calibration243: m in {args.m_grid}", flush=True)
    sweep = {}
    for m in args.m_grid:
        set_scale(tree, m)
        sweep[m] = evaluate(tree, CAL243, work / f"cal243_m{m}")
        print(f"    m={m:.2f}  rel {sweep[m]['rel_l2_score']:.4f}  tke {sweep[m]['tke_score']:.4f}"
              f"  point {point(sweep[m]):.4f}", flush=True)
    best_m = max(sweep, key=lambda m: point(sweep[m]))
    su, sv = set_scale(tree, best_m)
    print(f"    -> m = {best_m} (scale {su}, {sv})", flush=True)

    print("[4] refit probe + per-x energy", flush=True)
    run([sys.executable, "validation/refit_full_v2_e3.py", "--packed", tree / "sim_real_fno_fp16.pth",
         "--calibration", CAL243, "--normalizer", NORMALIZER, "--kit-dir", KIT,
         "--output-dir", work / "refit", "--scale-u", su, "--scale-v", sv,
         "--anchor-u", args.anchor_u, "--anchor-v", args.anchor_v]
        + ([] if args.corrector is None else ["--corrector", args.corrector]))
    for name in ("probe_regression_v12.npz", "input_energy_interpolation_v13.npz"):
        shutil.copy2(work / "refit" / name, tree / name)
    parity_align = json.loads((work / "refit/refit_record.json").read_text())["alignment_parity_max_abs"]
    print(f"    alignment parity {parity_align:.2e}", flush=True)

    print("[5] refit the interval cap from the tree's runtime output", flush=True)
    run([sys.executable, "validation/refit_full_v2_cap.py", "--tree", tree,
         "--calibration", CAL243, "--output", work / "cap/interval_halfwidth_cap_v17.npz"])
    shutil.copy2(work / "cap/interval_halfwidth_cap_v17.npz", tree / "interval_halfwidth_cap_v17.npz")
    clean(tree)

    print("[6] score against v21", flush=True)
    result = {"name": args.name, "checkpoint": str(args.checkpoint), "m": best_m,
              "fluctuation_scale": [su, sv], "sweep": {str(k): v for k, v in sweep.items()},
              "pools": {}}
    for label, dataset in (("calibration243", CAL243), ("DIAG", DIAG)):
        cand = evaluate(tree, dataset, work / f"final_{label}")
        inc_dir = ROOT / "artifacts/validation/phase_e" / f"incumbent_{label}"
        inc = (json.loads((inc_dir / "scores.json").read_text()) if (inc_dir / "scores.json").exists()
               else None)
        if inc is None:
            inc = evaluate(INCUMBENT, dataset, inc_dir)
            (inc_dir / "scores.json").write_text(json.dumps(inc))
        result["pools"][label] = {"candidate": cand, "incumbent": inc}
        print(f"\n    {label}: candidate vs v21")
        for k in ("rel_l2_score", "tke_score", "mvpe_score", "sps_score"):
            print(f"      {k:<14}{cand[k]:>9.4f}{inc[k]:>9.4f}{cand[k] - inc[k]:>+9.4f}")
        print(f"      {'point':<14}{point(cand):>9.4f}{point(inc):>9.4f}{point(cand) - point(inc):>+9.4f}")

    (work / "phase_e_result.json").write_text(json.dumps(result, indent=2))
    print(f"\ntree: {tree}\nresult: {work / 'phase_e_result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
