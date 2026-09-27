#!/usr/bin/env python3
"""Pull the small CNO corrector out of a --corrector-cno checkpoint.

The training run saves the EMA state of the whole corrector module: `partner.*`
(the frozen FNO) and `learner.*` (the trained CNO).  This keeps the learner, with
its construction arguments, and verifies a strict load into a freshly built CNO3d.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "realpde_t1_starting_kit_v9/realpde_t1_starting_kit_v9"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    kwargs = raw["config"]["corrector"]["cno_kwargs"]
    learner = {k[len("learner."):]: v.float() for k, v in raw["model_state_dict"].items()
               if k.startswith("learner.")}
    sys.path.insert(0, str(KIT))
    from rpde_baselines.model.cno import CNO3d

    model = CNO3d(**kwargs)
    model.load_state_dict(learner, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": learner, "cno_kwargs": kwargs,
                "source": str(args.checkpoint), "iteration": raw.get("iteration")}, args.output)
    size = args.output.stat().st_size
    print(f"{len(learner)} tensors, {sum(v.numel() for v in learner.values()):,} params, "
          f"{size / 1e6:.2f} MB -> {args.output} (strict load OK)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
