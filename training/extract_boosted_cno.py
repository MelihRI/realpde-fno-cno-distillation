#!/usr/bin/env python3
"""Pull the CNO out of a --boost-partner checkpoint so it can serve as --teacher-cno.

The boosting run saves the EMA state of the whole blend module: `partner.*` (the
frozen FNO) and `learner.*` (the trained CNO).  This keeps only the learner, with
the prefix stripped, and verifies it loads strictly into the kit's CNO.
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
    parser.add_argument("--blend", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    raw = torch.load(args.blend, map_location="cpu", weights_only=False)
    state = raw["model_state_dict"]
    learner = {k[len("learner."):]: v for k, v in state.items() if k.startswith("learner.")}
    if not learner:
        raise SystemExit("no learner.* keys: not a boosting checkpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": learner, "source": str(args.blend),
                "iteration": raw.get("iteration")}, args.output)

    sys.path.insert(0, str(KIT))
    from load_baseline import load_baseline
    _, meta = load_baseline("cno", str(args.output), device="cpu")
    if meta["missing_keys"] or meta["unexpected_keys"]:
        raise SystemExit(f"non-strict load: {meta}")
    print(f"{len(learner)} CNO tensors -> {args.output} (strict load OK)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
