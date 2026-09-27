#!/usr/bin/env python3
"""Full-model FNO fine-tuning with the training objective aligned to the metric.

Sibling of ``train_fno_fold.py``.  That file's SHA256 is pinned in four places
(``train_fno_last_block_sparse.py:33``, ``prepare_last_block_nested.py:42``,
``validation/train_fno_spectral_gain_sparse.py:52``,
``validation/materialize_compliant81_last_block.py:45``) so it is imported, never
edited and never copied -- importing it cannot change its bytes, and reusing its
definitions makes drift impossible by construction.

WHY THIS FILE EXISTS
--------------------
``train_fno_fold.py`` minimises mean squared error in *normalized* space.  The
official normalizer has ``std_u = 0.09681`` and ``std_v = 0.01596``, a ratio of
6.065, so a v error is weighted ``(std_u/std_v)**2 = 36.8x`` more than a u error
of the same physical size.  Measured on the 243-window calibration pool:

    Rel-L2 denominator energy   u 99.34%   v  0.66%
    Rel-L2 numerator energy     u 90.3%    v  9.7%
    normalized-MSE gradient     u 20.2%    v 79.8%

Four fifths of the gradient goes to a tenth of the scored error.  This trainer
optimises ``scoring.rel_l2_per_sample`` directly instead, in physical space.

Doing *only* that degenerates, and the failure is measured, not hypothetical:
scaling the prediction's temporal fluctuation by a scalar g, Rel-L2 bottoms out
at g ~ 0.70 (-5.7% error) while the leaderboard point score peaks at g = 1.00
and has already dropped 0.64 points by g = 0.70.  A pure Rel-L2 objective finds
the fluctuation-damping solution and nets a loss.  The phase-invariant amplitude
spectrum term is therefore a required anchor, and ``fluctuation_energy_ratio``
is logged every validation as a hard tripwire.

OTHER DIFFERENCES
-----------------
  * AdamW with decoupled L2-SP (shrink toward the pretrained weights) rather
    than weight decay, which would pull a 50M-parameter pretrained spectral
    operator toward zero and erase the prior.
  * Linear warmup before cosine.  The old pilot degraded from update 1, which is
    what a missing warmup does to an already-converged checkpoint.
  * An EMA of the full state dict; selection and evaluation use it.  One update
    sees 8-32 windows and the raw trajectory is visibly noisy.
  * Selection on the leaderboard point power mean (exponent 0.6854, weights 5/7,
    1/7, 1/7), not the equal-weight ``physics_score`` that rewards exactly the
    Rel-L2-for-TKE trade the leaderboard punishes.
  * Budgets are counted in *windows*, so cells at different batch sizes are
    directly comparable.
  * ``mean_step_seconds`` is ``elapsed / n_samples``, matching
    ``validation/evaluate_submission.py:180``.  The original divides by
    ``n_samples * 20`` as well, making its ``time_score`` 20x optimistic.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch import nn

from mixed_domain import REAL, SIM, DomainNormalizer, build_mixed_loader
from train_fno_fold import (
    ChannelNormalizer,
    endless,
    file_sha256,
    freeze_batchnorm_stats,
    load_validation,
    read_json,
    relative_temporal_spectrum_loss,
    relative_tke_loss,
    select_trainable_parameters,
    set_seed,
    synchronize,
)

# The leaderboard's point metric, identical to run_full_finetune_pilot.py:38-50
# and compare_compliant81_vs_v18.py:30-46.
POINT_EXPONENT = 0.6854
POINT_WEIGHTS = {"rel_l2_score": 5.0 / 7.0, "tke_score": 1.0 / 7.0, "mvpe_score": 1.0 / 7.0}

# The degeneracy guard is RELATIVE to the frozen starting checkpoint, not
# absolute.
#
# An absolute floor of 0.92 was the first attempt and it was wrong: measured,
# the pretrained model's raw output already sits at fluctuation_energy_ratio
# 0.7506 on DIAG and 0.7262 on GROUP-GATE, so that floor would have rejected the
# starting checkpoint itself.  (The 0.92 figure came from an analysis of the
# *post-processed* field, where submission.py has already multiplied the
# fluctuations by 1.11/1.056 -- a different quantity.)
#
# What the guard has to catch is damping *introduced by training*, so the floor
# is a fraction of the ratio measured at update 0.  The g = 0.70 degeneracy that
# motivates the guard would land at 0.70 * 0.7506 = 0.525, far below it.
DEFAULT_FLUCTUATION_FLOOR_RATIO = 0.95

LOSS_TERMS = (
    "rel_l2_weight",
    "mse_weight",
    "mean_part_weight",
    "fluct_part_weight",
    "tke_weight",
    "spectrum_weight",
    "mvpe_weight",
    "fluct_anchor_weight",
)


def point_score(scores: dict[str, float]) -> float:
    powered = sum(
        weight * max(float(scores[name]), 0.0) ** POINT_EXPONENT
        for name, weight in POINT_WEIGHTS.items()
    )
    return float(powered ** (1.0 / POINT_EXPONENT))


# --- losses ---------------------------------------------------------------


def _rel_l2_ratios(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-sample ``scoring.rel_l2_per_sample`` over u/v, differentiable.

    The explicit ``sqrt(sum + eps)`` form is deliberate: ``vector_norm`` has a
    zero subgradient at the origin.  ``clamp_min(1e-8)`` on the denominator
    mirrors the scorer's ``.clip(min=1e-8)``.
    """
    p = prediction[..., :2].flatten(start_dim=1)
    t = target[..., :2].flatten(start_dim=1)
    numerator = torch.sqrt(torch.sum((p - t) ** 2, dim=1) + 1e-12)
    denominator = torch.sqrt(torch.sum(t**2, dim=1) + 1e-12).clamp_min(1e-8)
    return numerator / denominator


def _mean_part_ratios(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Time-mean leg of the same decomposition, against the same denominator."""
    steps = prediction.shape[1]
    pm = prediction[..., :2].mean(dim=1).flatten(start_dim=1)
    tm = target[..., :2].mean(dim=1).flatten(start_dim=1)
    numerator = torch.sqrt(steps * torch.sum((pm - tm) ** 2, dim=1) + 1e-12)
    t = target[..., :2].flatten(start_dim=1)
    denominator = torch.sqrt(torch.sum(t**2, dim=1) + 1e-12).clamp_min(1e-8)
    return numerator / denominator


def _fluct_part_ratios(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Fluctuation leg.  Per sample, mean_part**2 + fluct_part**2 == rel_l2**2."""
    pf = prediction[..., :2] - prediction[..., :2].mean(dim=1, keepdim=True)
    tf = target[..., :2] - target[..., :2].mean(dim=1, keepdim=True)
    numerator = torch.sqrt(
        torch.sum((pf - tf).flatten(start_dim=1) ** 2, dim=1) + 1e-12
    )
    t = target[..., :2].flatten(start_dim=1)
    denominator = torch.sqrt(torch.sum(t**2, dim=1) + 1e-12).clamp_min(1e-8)
    return numerator / denominator


def relative_l2_physical(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return _rel_l2_ratios(prediction, target).mean()


def relative_l2_mean_part(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return _mean_part_ratios(prediction, target).mean()


def relative_l2_fluct_part(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return _fluct_part_ratios(prediction, target).mean()


def fluctuation_energy_ratio(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """||prediction fluctuation|| / ||target fluctuation||.  The degeneracy tripwire."""
    pf = prediction[..., :2] - prediction[..., :2].mean(dim=1, keepdim=True)
    tf = target[..., :2] - target[..., :2].mean(dim=1, keepdim=True)
    return torch.sqrt(pf.pow(2).sum() / tf.pow(2).sum().clamp_min(1e-12))


def fluctuation_anchor(
    prediction: torch.Tensor, target: torch.Tensor, reference: float
) -> torch.Tensor:
    """One-sided hinge: penalise only fluctuation energy BELOW the reference.

    The amplitude-spectrum term was meant to be an anchor against the damping
    degeneracy, but measured at weight 0.10 it does not anchor, it takes over:
    cell A2 lost Rel-L2 and gained 0.44 TKE while cell A1 (no spectrum) gained
    Rel-L2 and did not damp at all (fluctuation ratio 0.7458 -> 0.7432 against a
    guard floor of 0.7085).  The spectrum loss penalises the whole amplitude
    spectrum, so it pulls hard toward TKE; what actually needs defending is only
    that fluctuation energy does not collapse.

    This term is exactly zero while the prediction carries at least as much
    fluctuation energy as the reference, and grows quadratically below it.
    """
    ratio = fluctuation_energy_ratio(prediction, target)
    deficit = torch.clamp(reference - ratio, min=0.0)
    return deficit * deficit


def mvpe_probe_indices(height: int, width: int, sub_s_real: int = 2) -> tuple[list[int], list[int]]:
    """The exact probe grid of ``scoring.mvpe_rel_l2_per_sample``."""
    d, center_x, center_y, n_probe = 16, 10, 32, 9
    probe_center_y = int(center_y / sub_s_real)
    interval_y = min(2, int(height / (n_probe + 1)))
    probe_y = [
        probe_center_y + interval_y * j
        for j in range(-(n_probe - 1) // 2, n_probe - (n_probe - 1) // 2)
    ]
    probe_y = [y for y in probe_y if 0 <= y < height]
    probe_x = []
    for i in range(4):
        if int((2 * d + center_x) / sub_s_real) < width:
            x = int(((i + 1) * d + center_x) / sub_s_real)
        else:
            x = int((0.5 * (i + 2) * d + center_x) / sub_s_real)
        if 0 <= x < width:
            probe_x.append(x)
    return probe_y, probe_x


def mvpe_probe_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Differentiable ``scoring.mvpe_rel_l2_per_sample``: 36 probes, time-averaged."""
    height, width = prediction.shape[2], prediction.shape[3]
    probe_y, probe_x = mvpe_probe_indices(height, width)
    if not probe_y or not probe_x:
        return torch.zeros((), device=prediction.device, dtype=prediction.dtype)
    errors = []
    for x in probe_x:
        pp = prediction[:, :, probe_y, x, :2].mean(dim=1).flatten(start_dim=1)
        tt = target[:, :, probe_y, x, :2].mean(dim=1).flatten(start_dim=1)
        numerator = torch.sqrt(torch.sum((pp - tt) ** 2, dim=1) + 1e-12)
        denominator = torch.sqrt(torch.sum(tt**2, dim=1) + 1e-12).clamp_min(1e-8)
        errors.append(numerator / denominator)
    return torch.stack(errors, dim=0).mean(dim=0).mean()


def compose_loss(
    physical_prediction: torch.Tensor,
    physical_target: torch.Tensor,
    encoded_prediction: torch.Tensor,
    encoded_target: torch.Tensor,
    weights: dict[str, float],
    fluct_anchor_reference: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    device = physical_prediction.device
    zero = torch.zeros((), device=device)
    parts: dict[str, torch.Tensor] = {}
    p, t = physical_prediction[..., :2], physical_target[..., :2]

    parts["rel_l2"] = relative_l2_physical(p, t) if weights["rel_l2_weight"] > 0 else zero
    parts["mean_part"] = (
        relative_l2_mean_part(p, t) if weights["mean_part_weight"] > 0 else zero
    )
    parts["fluct_part"] = (
        relative_l2_fluct_part(p, t) if weights["fluct_part_weight"] > 0 else zero
    )
    parts["tke"] = relative_tke_loss(p, t) if weights["tke_weight"] > 0 else zero
    parts["spectrum"] = (
        relative_temporal_spectrum_loss(p, t) if weights["spectrum_weight"] > 0 else zero
    )
    parts["mvpe"] = mvpe_probe_loss(p, t) if weights["mvpe_weight"] > 0 else zero
    parts["mse"] = (
        torch.mean((encoded_prediction[..., :2] - encoded_target[..., :2]) ** 2)
        if weights["mse_weight"] > 0
        else zero
    )
    parts["fluct_anchor"] = (
        fluctuation_anchor(p, t, fluct_anchor_reference)
        if weights["fluct_anchor_weight"] > 0
        else zero
    )

    total = (
        weights["rel_l2_weight"] * parts["rel_l2"]
        + weights["mse_weight"] * parts["mse"]
        + weights["mean_part_weight"] * parts["mean_part"]
        + weights["fluct_part_weight"] * parts["fluct_part"]
        + weights["tke_weight"] * parts["tke"]
        + weights["spectrum_weight"] * parts["spectrum"]
        + weights["mvpe_weight"] * parts["mvpe"]
        + weights["fluct_anchor_weight"] * parts["fluct_anchor"]
    )
    return total, {name: float(value.detach()) for name, value in parts.items()}


def loss_description(weights: dict[str, float]) -> str:
    names = {
        "rel_l2_weight": "physical_relative_l2_uv",
        "mse_weight": "normalized_uv_mse",
        "mean_part_weight": "physical_relative_l2_time_mean_part",
        "fluct_part_weight": "physical_relative_l2_fluctuation_part",
        "tke_weight": "physical_tke_relative_l2",
        "spectrum_weight": "physical_temporal_amplitude_spectrum_relative_l2",
        "mvpe_weight": "physical_mvpe_probe_relative_l2",
        "fluct_anchor_weight": "fluctuation_energy_deficit_hinge",
    }
    terms = [f"{weights[k]:g} * {names[k]}" for k in LOSS_TERMS if weights[k] > 0]
    return " + ".join(terms) if terms else "empty"


# --- EMA ------------------------------------------------------------------


class ExponentialMovingAverage:
    """EMA over the whole state dict, so the saved checkpoint stays loadable.

    ``fit_compliant81_calibration.py:99`` asserts ``missing_keys`` and
    ``unexpected_keys`` are both empty, so buffers have to travel with the
    weights.  Under ``--freeze-batchnorm`` the four BatchNorm buffers never move,
    which makes carrying them a no-op that keeps the contract.
    """

    def __init__(self, model: nn.Module, decay: float, warmup_decay: float = 0.9):
        self.decay = float(decay)
        self.warmup_decay = float(warmup_decay)
        self.shadow = {
            name: tensor.detach().clone()
            for name, tensor in model.state_dict().items()
        }

    @staticmethod
    def _is_averageable(tensor: torch.Tensor) -> bool:
        return torch.is_floating_point(tensor) or tensor.is_complex()

    @torch.no_grad()
    def update(self, model: nn.Module, in_warmup: bool) -> None:
        decay = self.warmup_decay if in_warmup else self.decay
        for name, tensor in model.state_dict().items():
            if self._is_averageable(tensor):
                self.shadow[name].mul_(decay).add_(tensor.detach(), alpha=1.0 - decay)
            else:
                self.shadow[name].copy_(tensor.detach())

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {name: tensor.detach().cpu().clone() for name, tensor in self.shadow.items()}


@contextlib.contextmanager
def applied(model: nn.Module, state: dict[str, torch.Tensor]) -> Iterator[None]:
    backup = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    try:
        model.load_state_dict(state, strict=True)
        yield
    finally:
        model.load_state_dict(backup, strict=True)


# --- validation -----------------------------------------------------------


@torch.no_grad()
def validation_metrics_v2(
    model: nn.Module,
    normalizer: ChannelNormalizer,
    validation: dict[str, np.ndarray],
    batch_size: int,
    device: torch.device,
    scoring: Any,
) -> dict[str, Any]:
    model.eval()
    inputs, target = validation["input"], validation["target"]
    predictions: list[np.ndarray] = []

    synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        for begin in range(0, len(inputs), batch_size):
            chunk = torch.from_numpy(
                np.ascontiguousarray(inputs[begin : begin + batch_size])
            ).to(device)
            encoded_input, _ = normalizer.encode(chunk, torch.zeros_like(chunk))
            prediction = normalizer.decode_target(model(encoded_input))
            prediction[..., 2] = 0.0
            predictions.append(prediction.float().cpu().numpy())
    synchronize()
    elapsed = time.perf_counter() - started

    prediction_np = np.concatenate(predictions, axis=0).astype(np.float32)
    channels = scoring.measured_channels(target)
    raw = {
        "rel_l2": float(np.mean(scoring.rel_l2_per_sample(prediction_np, target, channels))),
        "tke": float(np.mean(scoring.tke_rel_l2_per_sample(prediction_np, target, channels))),
        "mvpe": float(np.mean(scoring.mvpe_rel_l2_per_sample(prediction_np, target))),
    }
    sps, coverage = scoring.aggregate_sps(prediction_np, target, channels)
    raw["sps"] = float(sps)
    raw["coverage"] = float(coverage)
    # elapsed / n_samples -- NOT / (n_samples * t_out); see the module docstring.
    raw["mean_sample_seconds"] = float(elapsed / max(1, len(target)))

    scores = {
        "rel_l2_score": scoring.score_error(raw["rel_l2"]),
        "tke_score": scoring.score_error(raw["tke"]),
        "mvpe_score": scoring.score_error(raw["mvpe"]),
        "time_score": scoring.score_time(raw["mean_sample_seconds"]),
        "sps_score": scoring.score_sps(raw["sps"]),
    }
    scores["point_score"] = point_score(scores)

    fluctuation = float(
        fluctuation_energy_ratio(
            torch.from_numpy(prediction_np), torch.from_numpy(np.asarray(target))
        )
    )
    return {
        "raw": raw,
        "scores": scores,
        "fluctuation_energy_ratio": fluctuation,
        "elapsed_seconds": elapsed,
    }


def print_metrics(label: str, result: dict[str, Any]) -> None:
    raw, scores = result["raw"], result["scores"]
    print(f"\n=== {label} ===")
    print(
        f"rel_l2 {raw['rel_l2']:.6f} ({scores['rel_l2_score']:.4f})  "
        f"tke {raw['tke']:.6f} ({scores['tke_score']:.4f})  "
        f"mvpe {raw['mvpe']:.6f} ({scores['mvpe_score']:.4f})"
    )
    print(
        f"point {scores['point_score']:.4f}  sps {scores['sps_score']:.4f}  "
        f"coverage {raw['coverage']:.4f}  "
        f"fluct_ratio {result['fluctuation_energy_ratio']:.4f}"
    )


# --- schedule -------------------------------------------------------------


class BoostedBlend(nn.Module):
    """(1 - w) * frozen FNO + w * trainable CNO, in normalized space."""

    def __init__(self, partner: nn.Module, learner: nn.Module, weight: float) -> None:
        super().__init__()
        self.partner = partner
        self.learner = learner
        self.weight = weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            base = self.partner(x)
        return (1.0 - self.weight) * base + self.weight * self.learner(x)


class ResidualCorrector(nn.Module):
    """Frozen FNO plus a trainable additive correction, in normalized space."""

    def __init__(self, partner: nn.Module, learner: nn.Module) -> None:
        super().__init__()
        self.partner = partner
        self.learner = learner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            base = self.partner(x)
        return base + self.learner(x)


def build_scheduler(
    optimizer: torch.optim.Optimizer, updates: int, warmup_updates: int, min_lr: float
) -> torch.optim.lr_scheduler.LRScheduler:
    if warmup_updates < 1:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=updates, eta_min=min_lr
        )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.05, end_factor=1.0, total_iters=warmup_updates
            ),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, updates - warmup_updates), eta_min=min_lr
            ),
        ],
        milestones=[warmup_updates],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train-index", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--validation-dataset", type=Path, default=None)
    parser.add_argument("--pretrained-checkpoint", type=Path, required=True)
    parser.add_argument("--kit-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window-budget", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--l2sp-lambda", type=float, default=None)
    parser.add_argument("--validation-interval", type=int, default=None)
    parser.add_argument("--sim-index", type=Path, default=None)
    parser.add_argument("--sim-data-root", type=Path, default=None)
    parser.add_argument("--sim-normalizer", type=Path, default=None)
    parser.add_argument(
        "--sim-ratio", type=float, default=None,
        help="Simulation windows drawn per real window. 0 is real only.",
    )
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument(
        "--freeze-batchnorm",
        action="store_true",
        help="Required: pins BatchNorm running statistics, which also makes batch "
        "size equivalent to gradient accumulation.",
    )
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--teacher-cno", type=Path, default=None,
        help="Distil the blend (1 - w) * frozen start FNO + w * this CNO instead of "
        "fitting the targets directly; the configured loss terms then compare the "
        "student with the blend.",
    )
    parser.add_argument("--teacher-cno-weight", type=float, default=0.25)
    parser.add_argument("--teacher-fno", type=Path, default=None,
                        help="FNO half of the teacher blend (default: the starting checkpoint).")
    parser.add_argument(
        "--truth-weight", type=float, default=0.0,
        help="With a teacher: extra relative-L2 term against the real targets.",
    )
    parser.add_argument("--fluctuation-floor-ratio", type=float, default=None)
    parser.add_argument(
        "--boost-partner", type=Path, default=None,
        help="Train a CNO (loaded from --pretrained-checkpoint) as the partner of this "
        "frozen FNO: the loss is taken on (1 - w) * FNO + w * CNO, so the CNO learns "
        "to correct the FNO's errors. Validation and saved EMA weights are the blend's.",
    )
    parser.add_argument("--boost-weight", type=float, default=0.25)
    parser.add_argument(
        "--corrector-cno", default=None,
        help="'MULT,NECK': train a small CNO from scratch as an additive corrector of the "
        "frozen FNO in --pretrained-checkpoint (output = FNO(x) + CNO(x)); its projection "
        "starts at zero, so training starts exactly at the FNO.",
    )
    parser.add_argument(
        "--amplitude-aug", type=float, default=0.0,
        help="With a teacher: probability of scaling a batch's physical input velocities by "
        "a ~ U(1 - r, 1 + r) (--amplitude-range); flow amplitude scales with Reynolds, so "
        "the teacher labels stand-ins for unseen Reynolds numbers.",
    )
    parser.add_argument("--amplitude-range", type=float, default=0.15)
    parser.add_argument(
        "--difficulty-weighting", action="store_true",
        help="With a teacher: weight each window's distillation loss by the teacher's own "
        "relative L2 against the real target (hard windows count more; mean weight 1).",
    )
    parser.add_argument(
        "--mixup-prob", type=float, default=0.0,
        help="With a teacher: probability that a batch is replaced by a mixup of its "
        "normalized inputs (lambda ~ Beta(0.4, 0.4)); teacher and student both see the "
        "mixed input (function matching).",
    )
    for term in LOSS_TERMS:
        parser.add_argument(f"--{term.replace('_', '-')}", type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = read_json(args.config)

    for name, value in (
        ("seed", args.seed),
        ("batch_size", args.batch_size),
        ("learning_rate", args.learning_rate),
        ("l2sp_lambda", args.l2sp_lambda),
        ("validation_interval", args.validation_interval),
        ("window_budget", args.window_budget),
        ("sim_ratio", args.sim_ratio),
        ("fluctuation_floor_ratio", args.fluctuation_floor_ratio),
    ):
        if value is not None:
            config[name] = value
    for term in LOSS_TERMS:
        override = getattr(args, term)
        if override is not None:
            config[term] = override
        config.setdefault(term, 0.0)

    weights = {term: float(config[term]) for term in LOSS_TERMS}
    if any(value < 0 for value in weights.values()):
        raise ValueError("loss weights must be non-negative")
    if not any(value > 0 for value in weights.values()):
        raise ValueError("at least one loss weight must be positive")
    config["loss"] = loss_description(weights)

    if not args.freeze_batchnorm:
        raise ValueError(
            "--freeze-batchnorm is required: batch-1 stability, and it is what makes "
            "batch size equivalent to gradient accumulation"
        )
    if args.validation_dataset is None:
        raise ValueError("--validation-dataset is required")

    batch_size = int(config["batch_size"])
    accumulation = int(config["gradient_accumulation"])
    windows_per_update = batch_size * accumulation
    budget = int(config["window_budget"])
    updates = max(1, math.ceil(budget / windows_per_update))
    warmup_updates = int(round(float(config.get("warmup_fraction", 0.05)) * updates))
    validation_interval = int(config["validation_interval"])
    floor_ratio = float(config.get("fluctuation_floor_ratio", DEFAULT_FLUCTUATION_FLOOR_RATIO))

    seed = int(config["seed"])
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    sys.path.insert(0, str(args.kit_dir.resolve()))
    from load_baseline import load_baseline

    scoring = importlib.import_module("scoring")

    loader, mix = build_mixed_loader(
        real_index=args.train_index,
        real_root=args.data_root,
        sim_index=args.sim_index,
        sim_root=args.sim_data_root,
        sim_ratio=float(config.get("sim_ratio", 0.0)),
        batch_size=batch_size,
        seed=seed,
        pin_memory=device.type == "cuda",
    )
    batches = endless(loader)
    n_train_samples = mix["real_windows"] + mix["sim_windows"]
    validation = load_validation(args.validation_dataset, args.max_val_samples)

    # Training encodes each domain with its own statistics; validation pools are
    # always real PIV, so they use the real normalizer alone.
    normalizer = ChannelNormalizer(args.normalizer, device)
    domain_stats = {REAL: args.normalizer}
    if mix["sim_windows"]:
        if args.sim_normalizer is None:
            raise ValueError("--sim-normalizer is required when simulation windows are mixed in")
        domain_stats[SIM] = args.sim_normalizer
    domain_normalizer = DomainNormalizer(domain_stats, device)

    if args.corrector_cno is not None:
        from rpde_baselines.model.cno import CNO3d

        multiplier, neck = (int(v) for v in args.corrector_cno.split(","))
        partner, checkpoint_meta = load_baseline(
            "fno", str(args.pretrained_checkpoint), device=str(device)
        )
        for parameter in partner.parameters():
            parameter.requires_grad_(False)
        learner = CNO3d(in_dim=3, out_dim=3, out_dim_mult=1, in_size=32, N_layers=3,
                        channel_multiplier=multiplier, N_res_neck=neck,
                        latent_lift_proj_dim=32, batch_norm=False)
        nn.init.zeros_(learner.project.convolution.weight)
        nn.init.zeros_(learner.project.convolution.bias)
        model = ResidualCorrector(partner, learner).to(device)
        trainable = [p for p in model.learner.parameters() if p.requires_grad]
        config["corrector"] = {"partner_fno": str(args.pretrained_checkpoint),
                               "cno_kwargs": {"in_dim": 3, "out_dim": 3, "out_dim_mult": 1,
                                              "in_size": 32, "N_layers": 3,
                                              "channel_multiplier": multiplier,
                                              "N_res_neck": neck, "latent_lift_proj_dim": 32,
                                              "batch_norm": False}}
    elif args.boost_partner is None:
        model, checkpoint_meta = load_baseline(
            "fno", str(args.pretrained_checkpoint), device=str(device)
        )
        model = model.to(device)
        trainable = select_trainable_parameters(model, str(config.get("trainable", "all")))
    else:
        partner, _ = load_baseline("fno", str(args.boost_partner), device=str(device))
        learner, checkpoint_meta = load_baseline(
            "cno", str(args.pretrained_checkpoint), device=str(device)
        )
        for parameter in partner.parameters():
            parameter.requires_grad_(False)
        model = BoostedBlend(partner, learner, float(args.boost_weight)).to(device)
        trainable = [p for p in model.learner.parameters() if p.requires_grad]
        config["boost"] = {"partner_fno": str(args.boost_partner),
                           "learner_cno": str(args.pretrained_checkpoint),
                           "weight": float(args.boost_weight)}

    # Ensemble distillation: the teacher is a fixed blend of the starting FNO and
    # a CNO, whose errors are measured to be complementary (blend w = 0.25 cuts
    # raw Rel-L2 error 2.4-3.1% on DIAG and GROUP-GATE).  Both are frozen; the CNO
    # runs under fp16 autocast (relative deviation 1.8e-4 from fp32).
    teachers = None
    teacher_weight = float(args.teacher_cno_weight)
    if args.teacher_cno is not None:
        teacher_fno_path = args.teacher_fno or args.pretrained_checkpoint
        teacher_fno, _ = load_baseline("fno", str(teacher_fno_path), device=str(device))
        teacher_cno, _ = load_baseline("cno", str(args.teacher_cno), device=str(device))
        teachers = (teacher_fno.to(device).eval(), teacher_cno.to(device).eval())
        for teacher in teachers:
            for parameter in teacher.parameters():
                parameter.requires_grad_(False)
        config["teacher"] = {"cno": str(args.teacher_cno), "cno_weight": teacher_weight,
                             "fno": str(teacher_fno_path),
                             "mixup_prob": float(args.mixup_prob),
                             "difficulty_weighting": bool(args.difficulty_weighting),
                             "amplitude_aug": [float(args.amplitude_aug),
                                               float(args.amplitude_range)],
                             "truth_weight": float(args.truth_weight)}

    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(config["learning_rate"]),
        betas=tuple(config.get("betas", (0.9, 0.95))),
        weight_decay=0.0,
    )
    scheduler = build_scheduler(
        optimizer, updates, warmup_updates, float(config["min_learning_rate"])
    )

    # L2-SP: shrink toward the pretrained weights, not toward zero.
    l2sp_lambda = float(config["l2sp_lambda"])
    anchors = (
        [parameter.detach().clone() for parameter in trainable] if l2sp_lambda > 0 else []
    )
    ema = ExponentialMovingAverage(model, float(config["ema_decay"]))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        **config,
        "updates": updates,
        "windows_per_update": windows_per_update,
        "warmup_updates": warmup_updates,
        "fluctuation_floor_ratio": floor_ratio,
        "device": str(device),
        "optimizer": "adamw",
        "schedule": "linear_warmup_then_cosine" if warmup_updates else "cosine",
        "selection_metric": (
            f"leaderboard_point_power_score(5/7,1/7,1/7 @ {POINT_EXPONENT})"
        ),
        "n_train_samples": n_train_samples,
        "domain_mix": mix,
        "domain_normalizers": domain_normalizer.as_dict()["sources"],
        "sim_index": None if args.sim_index is None else str(args.sim_index),
        "train_index": str(args.train_index),
        "train_index_sha256": file_sha256(args.train_index),
        "n_validation_samples": len(validation["input"]),
        "validation_dataset": str(args.validation_dataset),
        "pretrained_checkpoint": str(args.pretrained_checkpoint),
        "pretrained_checkpoint_sha256": file_sha256(args.pretrained_checkpoint),
        "checkpoint_meta": checkpoint_meta,
        "normalizer": normalizer.as_dict(),
        "freeze_batchnorm": True,
        "trainer": str(Path(__file__).name),
        "trainer_sha256": file_sha256(Path(__file__)),
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, default=str), encoding="utf-8"
    )

    print(f"Device              : {device}")
    if device.type == "cuda":
        print(f"GPU                 : {torch.cuda.get_device_name(0)}")
    print(
        f"Training windows    : {n_train_samples:,} "
        f"(real {mix['real_windows']:,} + sim {mix['sim_windows']:,}, "
        f"sim_ratio {mix['sim_ratio']:g})"
    )
    print(f"Validation samples  : {len(validation['input'])}")
    print(f"Total parameters    : {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in trainable):,}")
    print(f"Batch/accumulation  : {batch_size}/{accumulation}")
    print(f"Window budget       : {budget:,} -> {updates:,} updates "
          f"({budget / max(1, n_train_samples):.1f} epochs)")
    print(f"Warmup updates      : {warmup_updates}")
    print(f"L2-SP lambda        : {l2sp_lambda:g}")
    print(f"EMA decay           : {float(config['ema_decay']):g}")
    print(f"Loss                : {config['loss']}")
    print(f"Frozen BatchNorms   : {freeze_batchnorm_stats(model)}")

    history: list[dict[str, Any]] = []
    initial = validation_metrics_v2(
        model, normalizer, validation, int(config["validation_batch_size"]), device, scoring
    )
    print_metrics("PRETRAINED START", initial)
    history.append({"update": 0, "windows": 0, "train": None, "validation": initial})

    # The floor is a fraction of where the frozen checkpoint already sits, so the
    # guard measures damping caused by training rather than the model's inherent
    # under-prediction of fluctuation energy.
    fluctuation_floor = floor_ratio * initial["fluctuation_energy_ratio"]
    print(
        f"Fluctuation guard   : start {initial['fluctuation_energy_ratio']:.4f} "
        f"x {floor_ratio:g} -> floor {fluctuation_floor:.4f}"
    )

    if args.eval_only:
        (args.output_dir / "history.json").write_text(
            json.dumps(
                {
                    "start": initial,
                    "fluctuation_floor": fluctuation_floor,
                    "history": history,
                    "eval_only": True,
                }, indent=2
            ),
            encoding="utf-8",
        )
        print("\nEvaluation-only run complete")
        return 0

    best = {
        "point": {"score": initial["scores"]["point_score"], "update": 0},
        "rel": {"score": initial["scores"]["rel_l2_score"], "update": 0},
    }
    rejected_by_guard = 0

    # The hinge defends the fluctuation energy the frozen checkpoint already has.
    # Measured on the validation pool at update 0, so it is a property of the
    # starting model rather than of whichever batch happens to come first.
    fluct_anchor_reference = float(
        config.get("fluct_anchor_target", 0.0) or initial["fluctuation_energy_ratio"]
    )
    if weights["fluct_anchor_weight"] > 0:
        print(f"Fluctuation anchor  : hinge below {fluct_anchor_reference:.4f} "
              f"(weight {weights['fluct_anchor_weight']:g})")

    model.train()
    freeze_batchnorm_stats(model)
    started = time.perf_counter()

    for update in range(1, updates + 1):
        optimizer.zero_grad(set_to_none=True)
        totals: dict[str, float] = {}
        running_loss = 0.0

        for _ in range(accumulation):
            model_input, target, tags = next(batches)
            model_input = model_input.to(device, non_blocking=True)
            amplified = (teachers is not None and args.amplitude_aug > 0
                         and random.random() < args.amplitude_aug)
            if amplified:
                factor = 1.0 + args.amplitude_range * (2.0 * random.random() - 1.0)
                model_input = model_input.clone()
                model_input[..., :2] *= factor
            target = target.to(device, non_blocking=True)
            tags = tags.to(device, non_blocking=True)
            encoded_input, encoded_target = domain_normalizer.encode(model_input, target, tags)
            mixed = (teachers is not None and args.mixup_prob > 0
                     and len(encoded_input) > 1 and random.random() < args.mixup_prob)
            if mixed:
                lam = float(np.random.beta(0.4, 0.4))
                order = torch.randperm(len(encoded_input), device=encoded_input.device)
                encoded_input = lam * encoded_input + (1.0 - lam) * encoded_input[order]
            encoded_prediction = model(encoded_input)
            physical_prediction = domain_normalizer.decode_target(encoded_prediction, tags)
            if teachers is None:
                loss, parts = compose_loss(
                    physical_prediction, target, encoded_prediction, encoded_target, weights,
                    fluct_anchor_reference,
                )
            else:
                with torch.no_grad():
                    teacher_fno_out = teachers[0](encoded_input)
                    with torch.autocast("cuda", dtype=torch.float16):
                        teacher_cno_out = teachers[1](encoded_input)
                    encoded_teacher = ((1.0 - teacher_weight) * teacher_fno_out
                                       + teacher_weight * teacher_cno_out.float())
                    encoded_teacher[..., 2] = encoded_target[..., 2]
                    physical_teacher = domain_normalizer.decode_target(encoded_teacher, tags)
                if args.difficulty_weighting and not mixed and not amplified:
                    # Helix-FNO-style weighted distillation: windows the teacher itself
                    # gets wrong carry more weight; weights are normalised to mean 1.
                    with torch.no_grad():
                        hardness = _rel_l2_ratios(physical_teacher, target)
                        sample_weight = hardness / hardness.mean().clamp_min(1e-12)
                    ratios = _rel_l2_ratios(physical_prediction, physical_teacher)
                    loss = (sample_weight * ratios).mean()
                    parts = {"weighted_rel_l2": float(loss.detach())}
                else:
                    loss, parts = compose_loss(
                        physical_prediction, physical_teacher, encoded_prediction,
                        encoded_teacher, weights, fluct_anchor_reference,
                    )
                if args.truth_weight > 0 and not mixed and not amplified:
                    truth = relative_l2_physical(physical_prediction, target)
                    loss = loss + float(args.truth_weight) * truth
                    parts["truth_rel_l2"] = float(truth.detach())
            (loss / accumulation).backward()
            running_loss += float(loss.detach())
            for name, value in parts.items():
                totals[name] = totals.get(name, 0.0) + value

        clip = float(config["clip_grad_norm"])
        if clip > 0:
            nn.utils.clip_grad_norm_(trainable, clip)
        optimizer.step()

        if l2sp_lambda > 0:
            with torch.no_grad():
                step = l2sp_lambda * scheduler.get_last_lr()[0]
                for parameter, anchor in zip(trainable, anchors):
                    parameter.add_(anchor - parameter, alpha=step)

        scheduler.step()
        ema.update(model, in_warmup=update <= warmup_updates)

        train_loss = running_loss / accumulation
        train_parts = {name: value / accumulation for name, value in totals.items()}

        if update == 1 or update == updates or update % validation_interval == 0:
            with applied(model, ema.shadow):
                result = validation_metrics_v2(
                    model, normalizer, validation,
                    int(config["validation_batch_size"]), device, scoring,
                )
            windows_seen = update * windows_per_update
            print(f"\nUpdate {update}/{updates} ({windows_seen:,} windows) loss={train_loss:.6f}")
            print_metrics(f"EMA VALIDATION @ {update}", result)
            history.append(
                {
                    "update": update,
                    "windows": windows_seen,
                    "train": {"loss": train_loss, **train_parts},
                    "validation": result,
                }
            )

            eligible = result["fluctuation_energy_ratio"] >= fluctuation_floor
            if not eligible:
                rejected_by_guard += 1
                print(
                    f"  GUARD: fluct_ratio {result['fluctuation_energy_ratio']:.4f} < "
                    f"{fluctuation_floor} -- not eligible for selection"
                )
            for key, metric in (("point", "point_score"), ("rel", "rel_l2_score")):
                score = result["scores"][metric]
                if eligible and score > best[key]["score"]:
                    best[key] = {"score": score, "update": update}
                    if not args.no_save:
                        torch.save(
                            {
                                "model_state_dict": ema.state_dict(),
                                "iteration": update,
                                "windows": windows_seen,
                                "normalizer": normalizer.as_dict(),
                                "config": run_config,
                                "validation": result,
                                "selection": f"best {metric} on EMA weights",
                            },
                            args.output_dir / f"best_{key}.pth",
                        )
            model.train()
            freeze_batchnorm_stats(model)

        peak = (
            f" peak_vram={torch.cuda.max_memory_allocated() / 1024**3:.2f}GB"
            if device.type == "cuda"
            else ""
        )
        parts_text = " ".join(
            f"{name}={value:.6f}" for name, value in sorted(train_parts.items()) if value
        )
        print(
            f"update={update:05d} loss={train_loss:.6f} {parts_text} "
            f"lr={scheduler.get_last_lr()[0]:.2e}{peak}"
        )

    elapsed = time.perf_counter() - started
    summary = {
        "start": initial,
        "best": best,
        "delta_point": best["point"]["score"] - initial["scores"]["point_score"],
        "delta_rel_l2": best["rel"]["score"] - initial["scores"]["rel_l2_score"],
        "fluctuation_floor": fluctuation_floor,
        "fluct_anchor_reference": fluct_anchor_reference,
        "rejected_by_fluctuation_guard": rejected_by_guard,
        "elapsed_seconds": elapsed,
        "history": history,
    }
    (args.output_dir / "history.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\nTraining complete")
    print(f"  delta point     : {summary['delta_point']:+.4f} (update {best['point']['update']})")
    print(f"  delta rel_l2    : {summary['delta_rel_l2']:+.4f} (update {best['rel']['update']})")
    print(f"  guard rejections: {rejected_by_guard}")
    print(f"  elapsed seconds : {elapsed:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
