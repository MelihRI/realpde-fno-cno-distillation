#!/usr/bin/env python3
"""Complete a submission tree with the files that come from the official kit.

`submission/` in this repository holds our inference code and its fitted
parameter files.  A runnable tree also needs `load_baseline.py`,
`rpde_baselines/` and `_vendor/` from the official starting kit (they are not
redistributed here) and a packed fp16 FNO checkpoint named
`sim_real_fno_fp16.pth`.

    python scripts/assemble_submission.py --tree submission --checkpoint path/to/model_fp16.pth

An fp32 training checkpoint is packed to fp16 with the kit's own tool first.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "realpde_t1_starting_kit_v9/realpde_t1_starting_kit_v9"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, default=ROOT / "submission")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="fp16 packed checkpoint, or an fp32 one to pack (optional)")
    args = parser.parse_args()
    if not (KIT / "load_baseline.py").exists():
        raise SystemExit(f"Official starting kit not found at {KIT}")

    shutil.copy2(KIT / "load_baseline.py", args.tree / "load_baseline.py")
    for folder in ("rpde_baselines", "_vendor"):
        if (args.tree / folder).exists():
            shutil.rmtree(args.tree / folder)
        shutil.copytree(KIT / folder, args.tree / folder,
                        ignore=shutil.ignore_patterns("__pycache__"))
    print(f"kit files copied into {args.tree}")

    if args.checkpoint is not None:
        destination = args.tree / "sim_real_fno_fp16.pth"
        import torch

        bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        packed = isinstance(bundle, dict) and "state_fp16" in bundle
        del bundle
        if packed:
            shutil.copy2(args.checkpoint, destination)
        else:
            subprocess.run([sys.executable, str(KIT / "pack_ckpt_fp16.py"),
                            str(args.checkpoint), str(destination)], check=True)
        print(f"checkpoint -> {destination} ({destination.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
