#!/usr/bin/env python3
"""WiSE-FT: interpolate between the pretrained and the fine-tuned weights.

    theta(alpha) = (1 - alpha) * theta_pretrained + alpha * theta_finetuned

Wortsman et al. (2022) found that this weight-space interpolation frequently
beats both endpoints under distribution shift, at no inference cost: the result
is one ordinary model.  Both conditions hold here.

  * Distribution shift: the hidden set spans Reynolds regimes the local pools do
    not, and the measured transfer rates (Rel-L2 1.25x, TKE ~0.01x, SPS 0.31x)
    show that the local pools and the hidden set disagree about what matters.
  * A trade-off the other knobs could not resolve: the fine-tuned checkpoint
    gains Rel-L2 but loses TKE through the post-processing chain, and neither the
    global fluctuation scale (saturated at -0.85 TKE) nor choosing a less-damped
    checkpoint (best_point lost the same TKE after refit) recovered it.

Every fine-tuned checkpoint in this programme starts from the organizers'
`sim_real_fno.pth` under frozen BatchNorm, so the two endpoints share a basin and
identical BatchNorm buffers -- which is exactly what makes interpolation
meaningful rather than an average of unrelated networks.  Asserted, not assumed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def state_of(path: Path) -> dict:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    return raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--finetuned", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # alpha > 1 extrapolates past the fine-tuned weights along the training
    # direction; this project's head soup (alpha 2.8) and spectral gain
    # (alpha 1.25-1.5) both found extrapolation useful, so it is allowed.
    if args.alpha < 0.0:
        raise SystemExit("alpha must be non-negative")

    base, tuned = state_of(args.pretrained), state_of(args.finetuned)
    if set(base) != set(tuned):
        raise SystemExit("key sets differ -- not the same architecture")

    mixed, moved = {}, 0
    for key, b in base.items():
        t = tuned[key]
        if b.shape != t.shape or b.dtype != t.dtype:
            raise SystemExit(f"shape/dtype mismatch on {key}")
        if torch.is_floating_point(b) or b.is_complex():
            if "running_" in key:
                # Frozen BatchNorm buffers should be identical.  They differ by
                # ~1e-5 relative, which is float rounding from the EMA averaging a
                # constant, not drift -- so check tolerantly and keep the true
                # frozen value rather than interpolating the noise.
                if not torch.allclose(b, t, rtol=1e-4, atol=1e-5):
                    raise SystemExit(f"{key} differs beyond EMA rounding: BatchNorm was not frozen")
                mixed[key] = b.clone()
                continue
            mixed[key] = ((1.0 - args.alpha) * b + args.alpha * t).to(b.dtype)
            moved += int(not torch.equal(b, t))
        else:
            if not torch.equal(b, t):
                raise SystemExit(f"non-float buffer {key} differs")
            mixed[key] = b.clone()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": mixed,
                "wise_ft": {"alpha": args.alpha, "pretrained": str(args.pretrained),
                            "finetuned": str(args.finetuned)}}, args.output)
    print(f"alpha {args.alpha}: {moved} tensors interpolated -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
