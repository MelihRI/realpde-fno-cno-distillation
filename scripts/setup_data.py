#!/usr/bin/env python3
"""Build every data artefact the training and evaluation scripts expect.

Run from the repository root after placing the official starting kit (see the
README).  Steps:

  1. download the competition release from Hugging Face (real trajectories and
     the organizers' baseline checkpoints) unless it is already present,
  2. convert the 81 usable real trajectories to float32 memmaps at 32x64,
  3. partition every window into five disjoint pools with a 10-frame guard:
     DENSE (training), DIAG (model selection), GROUP-GATE (three Reynolds
     groups held out entirely), CAL-243 (post-processing calibration) and
     EVAL-242 (one-off confirmation),
  4. export DIAG, GROUP-GATE, CAL-243 and EVAL-242 as .npz pools.

The partition is checked against the window counts it had during the
competition, so a change in the source data cannot pass silently.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF_REPO = "AI4Science-WestlakeU/RealPDE-Competition-Data"
KIT = ROOT / "realpde_t1_starting_kit_v9/realpde_t1_starting_kit_v9"
MANIFESTS = ROOT / "data_manifests"
EXPECTED_COUNTS = {"dense": 14400, "diag": 198, "gate": 154, "cal243": 243, "eval242": 242}

# Where the scripts look for the small JSON manifests shipped in data_manifests/.
MANIFEST_TARGETS = {
    "train_index.json": "artifacts/training/all_real/train_index.json",
    "re_fold0.manifest.json": "artifacts/validation/re_fold0.manifest.json",
    "temporal_manifest.json": ("artifacts/training/frozen_last_block_nested_cv/"
                               "full_5re_5aoa_u300_compliant81_v2/temporal_manifest.json"),
}
CAL243 = ROOT / "artifacts/validation/compliant81_last_block_deployment_data_v1/calibration243.npz"
EVAL242 = ROOT / "artifacts/validation/eval242.npz"


def run(command: list) -> None:
    print("  $ " + " ".join(str(c) for c in command), flush=True)
    subprocess.run([str(c) for c in command], cwd=ROOT, check=True)


def fetch_release() -> None:
    real = ROOT / "train_real"
    checkpoints = ROOT / "baseline_checkpoints/sim_real_ft"
    if len(list(real.glob("*.h5"))) == 82 and (checkpoints / "sim_real_cno.pth").exists():
        print("  release already present")
        return
    from huggingface_hub import snapshot_download

    print(f"  downloading {HF_REPO} ...", flush=True)
    local = Path(snapshot_download(repo_id=HF_REPO, repo_type="dataset"))
    if len(list(real.glob("*.h5"))) != 82:
        archive = local / "train_real.tar.gz"
        print(f"  extracting {archive.name} ...", flush=True)
        with tarfile.open(archive, "r:gz") as tar:
            if {m.name.split("/", 1)[0] for m in tar.getmembers()} != {"train_real"}:
                raise SystemExit(f"{archive.name} has an unexpected layout")
            tar.extractall(ROOT)
    count = len(list(real.glob("*.h5")))
    if count != 82:
        raise SystemExit(f"train_real has {count} trajectories, expected 82")
    source = local / "baseline_checkpoints/sim_real_ft"
    checkpoints.mkdir(parents=True, exist_ok=True)
    for path in source.glob("*.pth"):
        if not (checkpoints / path.name).exists():
            shutil.copy2(path, checkpoints / path.name)
    packed = checkpoints / "sim_real_fno_fp16.pth"
    if not packed.exists():
        # Needed by the packer's size check; the kit's own tool makes it.
        run([sys.executable, KIT / "pack_ckpt_fp16.py", checkpoints / "sim_real_fno.pth", packed])
    print(f"  checkpoints: {sorted(p.name for p in checkpoints.glob('*.pth'))}")


def place_manifests() -> None:
    for name, target in MANIFEST_TARGETS.items():
        destination = ROOT / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(MANIFESTS / name, destination)


def export_temporal_pool(key: str, output: Path, expected: int) -> None:
    """CAL-243 ('old_starts') and EVAL-242 ('starts') are fixed by the temporal manifest."""
    manifest = json.loads((ROOT / MANIFEST_TARGETS["temporal_manifest.json"]).read_text(encoding="utf-8-sig"))
    trajectories = [{k: t[k] for k in ("file", "source", "reynolds", "aoa", "n_steps")} | {"starts": t[key]}
                    for t in manifest["trajectories"]]
    index = {"window": {"t_in": 20, "t_out": 20, "horizon": 40, "subsample": 2},
             "n_samples": sum(len(t["starts"]) for t in trajectories), "trajectories": trajectories}
    if index["n_samples"] != expected:
        raise SystemExit(f"{key}: {index['n_samples']} windows, expected {expected}")
    index_path = output.with_suffix(".index.json")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    run([sys.executable, "training/export_pool_npz.py", "--index", index_path,
         "--data-root", ROOT / "artifacts/training/all_real/real_uv", "--output", output])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-download", action="store_true",
                        help="train_real/ and baseline_checkpoints/ are already in place")
    args = parser.parse_args()
    if not (KIT / "scoring.py").exists():
        raise SystemExit(f"Place the official starting kit at {KIT.relative_to(ROOT)} first (see README).")

    print("[1/5] competition release")
    if not args.skip_download:
        fetch_release()
    place_manifests()
    master = ROOT / MANIFEST_TARGETS["train_index.json"]
    shipped_master = master.read_bytes()

    print("[2/5] real trajectories -> memmaps")
    run([sys.executable, "training/prepare_fold_data.py",
         "--manifest", ROOT / MANIFEST_TARGETS["re_fold0.manifest.json"],
         "--output-dir", ROOT / "artifacts/training/all_real", "--include-validation"])
    # prepare_fold_data rewrites the master index; the partition must use the shipped one.
    master.write_bytes(shipped_master)

    print("[3/5] five-way partition")
    run([sys.executable, "training/prepare_dense_compliant81.py"])
    report = json.loads((ROOT / "artifacts/training/dense_compliant81_v1/partition_report.json")
                        .read_text(encoding="utf-8"))
    wrong = {k: (report["totals"][k], v) for k, v in EXPECTED_COUNTS.items() if report["totals"][k] != v}
    if wrong:
        raise SystemExit(f"Partition differs from the competition's (got, expected): {wrong}")

    print("[4/5] DIAG and GROUP-GATE pools")
    for pool in ("diag", "group_gate"):
        run([sys.executable, "training/export_pool_npz.py",
             "--index", ROOT / f"artifacts/training/dense_compliant81_v1/{pool}_index.json",
             "--data-root", ROOT / "artifacts/training/all_real/real_uv",
             "--output", ROOT / f"artifacts/validation/dense_compliant81_v1/{pool}.npz"])

    print("[5/5] CAL-243 and EVAL-242 pools")
    export_temporal_pool("old_starts", CAL243, 243)
    export_temporal_pool("starts", EVAL242, 242)
    print(f"\nsetup complete: {report['totals']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
