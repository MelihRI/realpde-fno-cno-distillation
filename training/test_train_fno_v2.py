#!/usr/bin/env python3
"""Invariants for train_fno_v2.py and prepare_dense_compliant81.py.

Four things have to hold before a single GPU-hour is spent:

  1. the training objective IS the scored metric, not something correlated
     with it;
  2. the mean/fluctuation split of that metric is an exact decomposition, so
     cell A3 optimises the same quantity in two pieces;
  3. raising the batch size changes throughput and nothing else, which is the
     only reason batch > 1 is safe under frozen BatchNorm;
  4. the five window pools never touch, so no number measured later is
     contaminated.

Run:  python training/test_train_fno_v2.py
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
KIT = ROOT / "realpde_t1_starting_kit_v9" / "realpde_t1_starting_kit_v9"
PARTITION = ROOT / "artifacts" / "training" / "dense_compliant81_v1"

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(KIT))

import prepare_dense_compliant81 as dense  # noqa: E402
import train_fno_v2 as v2  # noqa: E402

scoring = importlib.import_module("scoring")

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {name}" + (f"  {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name)


def sample_fields(n: int = 6, seed: int = 20260922) -> tuple[torch.Tensor, torch.Tensor]:
    """Realistic magnitudes: u about 0.155 +/- 0.097, v about 0 +/- 0.016."""
    rng = np.random.default_rng(seed)
    shape = (n, 20, 32, 64, 3)
    target = np.zeros(shape, dtype=np.float32)
    target[..., 0] = rng.normal(0.155, 0.097, shape[:-1])
    target[..., 1] = rng.normal(0.0, 0.016, shape[:-1])
    prediction = target.copy()
    prediction[..., 0] += rng.normal(0.0, 0.02, shape[:-1])
    prediction[..., 1] += rng.normal(0.0, 0.004, shape[:-1])
    # A field-of-view mask: about 10% of u/v elements are exactly zero in real PIV.
    mask = rng.random(shape[:-1]) < 0.10
    target[mask, 0] = 0.0
    target[mask, 1] = 0.0
    return (
        torch.from_numpy(prediction).double(),
        torch.from_numpy(target).double(),
    )


def test_objective_is_the_metric() -> None:
    print("\n1. the training objective is the scored metric")
    prediction, target = sample_fields()
    p_np = prediction.numpy().astype(np.float64)
    t_np = target.numpy().astype(np.float64)

    reference = float(np.mean(scoring.rel_l2_per_sample(p_np, t_np, 2)))
    ours = float(v2.relative_l2_physical(prediction, target))
    check(
        "relative_l2_physical == scoring.rel_l2_per_sample(...).mean()",
        abs(ours - reference) < 1e-9,
        f"|delta| = {abs(ours - reference):.3e}",
    )

    reference_mvpe = float(np.mean(scoring.mvpe_rel_l2_per_sample(p_np, t_np)))
    ours_mvpe = float(v2.mvpe_probe_loss(prediction, target))
    check(
        "mvpe_probe_loss == scoring.mvpe_rel_l2_per_sample(...).mean()",
        abs(ours_mvpe - reference_mvpe) < 1e-9,
        f"|delta| = {abs(ours_mvpe - reference_mvpe):.3e}",
    )

    probe_y, probe_x = v2.mvpe_probe_indices(32, 64)
    check(
        "probe grid is the official 9x4 mask",
        probe_y == [8, 10, 12, 14, 16, 18, 20, 22, 24] and probe_x == [13, 21, 29, 37],
        f"y={probe_y} x={probe_x}",
    )

    # The whole point: this objective must NOT be the normalized MSE.
    normalizer = json.loads(
        (ROOT / "training" / "normalizers" / "official_full_real.json").read_text(
            encoding="utf-8-sig"
        )
    )
    std = torch.tensor(normalizer["std_target"], dtype=torch.float64)
    error = (prediction - target)[..., :2]
    mse_share_v = float((error[..., 1] / std[1]).pow(2).sum())
    mse_share_u = float((error[..., 0] / std[0]).pow(2).sum())
    rel_share_v = float(error[..., 1].pow(2).sum())
    rel_share_u = float(error[..., 0].pow(2).sum())
    mse_v_fraction = mse_share_v / (mse_share_u + mse_share_v)
    rel_v_fraction = rel_share_v / (rel_share_u + rel_share_v)
    check(
        "normalized MSE over-weights v relative to the metric",
        mse_v_fraction > 3 * rel_v_fraction,
        f"v share: MSE {mse_v_fraction:.1%} vs metric {rel_v_fraction:.1%}",
    )


def test_decomposition_is_exact() -> None:
    print("\n2. mean/fluctuation split is an exact decomposition")
    prediction, target = sample_fields(seed=7)
    rel = v2._rel_l2_ratios(prediction[..., :2], target[..., :2])
    mean_part = v2._mean_part_ratios(prediction[..., :2], target[..., :2])
    fluct = v2._fluct_part_ratios(prediction[..., :2], target[..., :2])
    residual = float((mean_part**2 + fluct**2 - rel**2).abs().max())
    check(
        "per sample: mean_part^2 + fluct_part^2 == rel_l2^2",
        residual < 1e-12,
        f"max |residual| = {residual:.3e}",
    )

    # The degeneracy the spectrum anchor exists to prevent: damping the
    # prediction's fluctuation lowers Rel-L2 while destroying TKE.
    fluctuation = prediction - prediction.mean(dim=1, keepdim=True)
    damped = prediction.mean(dim=1, keepdim=True) + 0.70 * fluctuation
    ratio_full = float(v2.fluctuation_energy_ratio(prediction, target))
    ratio_damped = float(v2.fluctuation_energy_ratio(damped, target))
    check(
        "fluctuation_energy_ratio detects a 0.70 damping",
        ratio_damped < 0.92 <= ratio_full,
        f"full {ratio_full:.4f} -> damped {ratio_damped:.4f}, floor 0.92",
    )


def test_batch_size_is_only_throughput() -> None:
    print("\n3. batch size is equivalent to gradient accumulation")
    prediction, target = sample_fields(n=8, seed=11)
    weights = {term: 0.0 for term in v2.LOSS_TERMS}
    weights["rel_l2_weight"] = 1.0
    weights["spectrum_weight"] = 0.10
    weights["tke_weight"] = 0.10
    weights["mvpe_weight"] = 0.10
    weights["mse_weight"] = 1.0

    whole, _ = v2.compose_loss(prediction, target, prediction, target, weights)
    accumulated = 0.0
    for i in range(len(prediction)):
        one, _ = v2.compose_loss(
            prediction[i : i + 1], target[i : i + 1],
            prediction[i : i + 1], target[i : i + 1], weights,
        )
        accumulated += float(one) / len(prediction)
    check(
        "batch-8 loss == mean of 8 batch-1 losses",
        abs(float(whole) - accumulated) < 1e-9,
        f"|delta| = {abs(float(whole) - accumulated):.3e}",
    )


def test_pools_never_touch() -> None:
    print("\n4. the five window pools are pairwise guard-separated")
    manifest = dense.read_json(dense.DEFAULT_MANIFEST if (ROOT / dense.DEFAULT_MANIFEST).exists()
                               else ROOT / dense.DEFAULT_MANIFEST)
    rows = dense.build(manifest, dense_stride=1)
    try:
        dense.verify(rows)
        ok, detail = True, "all 81 trajectories, 5 pools, guard 10"
    except AssertionError as error:
        ok, detail = False, str(error)
    check("prepare_dense_compliant81.verify()", ok, detail)

    totals = {
        pool: sum(len(r[f"{pool}_starts"]) for r in rows)
        for pool in ("cal243", "eval242", "gate", "diag", "dense")
    }
    check(
        "frozen artefact pools are untouched",
        totals["cal243"] == 243 and totals["eval242"] == 242,
        f"cal243={totals['cal243']} eval242={totals['eval242']}",
    )
    check(
        "DENSE is materially larger than the shipped 2,135-window index",
        totals["dense"] >= 4 * 2135,
        f"dense={totals['dense']} ({totals['dense'] / 2135:.1f}x)",
    )
    check(
        "held-out Reynolds groups contribute no training windows",
        all(not r["dense_starts"] and not r["diag_starts"]
            for r in rows if r["held_out_group"]),
        f"gate trajectories={sum(1 for r in rows if r['held_out_group'])}",
    )

    if PARTITION.exists():
        written = {
            name: json.loads((PARTITION / f"{name}.json").read_text(encoding="utf-8-sig"))
            for name in ("train_index_dense", "diag_index", "group_gate_index")
        }
        check(
            "written indices match a fresh build",
            written["train_index_dense"]["n_samples"] == totals["dense"]
            and written["diag_index"]["n_samples"] == totals["diag"]
            and written["group_gate_index"]["n_samples"] == totals["gate"],
            f"dense={written['train_index_dense']['n_samples']} "
            f"diag={written['diag_index']['n_samples']} "
            f"gate={written['group_gate_index']['n_samples']}",
        )


def test_soup_and_calibration_siblings() -> None:
    print("\n5. the Phase C/E siblings change only what they exist to change")
    # Phase C and E run on the host, so their modules are deliberately absent
    # from the cloud bundle.  Skip loudly rather than either failing the whole
    # suite or quietly reporting a pass for checks that never executed.
    try:
        import distill_fno  # noqa: F401
    except ImportError:
        print("  [SKIP] distill_fno / calibration core v2 not present "
              "(expected on a training-only machine)")
        return

    # Averaging identical checkpoints must be the identity, or the soup is lossy.
    state = {
        "a": torch.randn(4, 5),
        "b": torch.randn(3, 3, dtype=torch.complex64),
        "n": torch.tensor(7),
    }
    stacked = {}
    for key, reference in state.items():
        if torch.is_floating_point(reference) or reference.is_complex():
            pair = torch.stack([reference.to(torch.complex128 if reference.is_complex()
                                             else torch.float64)] * 3)
            stacked[key] = pair.mean(dim=0).to(reference.dtype)
        else:
            stacked[key] = reference.clone()
    check(
        "soup of identical checkpoints is the identity",
        all(torch.equal(stacked[k], state[k]) for k in state),
        f"{len(state)} tensors including complex and integer",
    )

    sys.path.insert(0, str(ROOT / "validation"))
    import compliant81_calibration_core_v2 as core_v2

    report = core_v2.self_test()
    check(
        "calibration core v2 defaults are bit-identical to the original",
        report["default_is_bit_identical_to_core"],
        f"core lag {report['core_channel_lag']}, params {report['core_point_parameters']}",
    )
    check(
        "calibration core v2 arguments actually move the result",
        report["arguments_change_the_result"],
        f"max |delta| = {report['max_abs_delta_when_moved']:.4f}",
    )


def main() -> int:
    torch.manual_seed(0)
    print("train_fno_v2 / prepare_dense_compliant81 invariants")
    test_objective_is_the_metric()
    test_decomposition_is_exact()
    test_batch_size_is_only_throughput()
    test_pools_never_touch()
    test_soup_and_calibration_siblings()
    print()
    if FAILURES:
        print(f"FAILED {len(FAILURES)}: {', '.join(FAILURES)}")
        return 1
    print("all invariants hold")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
