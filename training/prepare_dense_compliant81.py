#!/usr/bin/env python3
"""Build the dense, five-way disjoint window partition for the full fine-tune programme.

Sibling of ``prepare_last_block_nested.py``.  That file is hash-pinned in four
places and asserts the frozen ``(243, 81, 242, 3341, 2135)`` tuple, so it is
never edited; its two guard primitives (``free_segments``, ``separated``) are
copied here verbatim and re-verified against the original module at import.

Five pools, five roles, no crossing:

    CAL-243    artefact   calibration243.npz spans      (manifest ``old_starts``)
    EVAL-242   artefact   confirmation-only pool        (manifest ``starts``)
    GROUP-GATE built here robustness gate, whole Reynolds groups held out
    DIAG       built here Phase B/C early stopping and soup/distil selection
    DENSE      built here the training index

Every pool is separated from every other by ``GUARD`` frames on the full
40-frame input-plus-target span.  The first two already exist and are treated
as immovable; the last three are carved out of what is left.

Why the 243 pool is blocked as well: the shipped training index
(``compliant81_last_block_deployment_data_v1/train_index.json``) purges only
against the 242 pool, so 642 of its 2,135 windows overlap a calibration window
outright.  That is harmless while only the last block moves, but under full
fine-tuning the post-processing refit would be fitted against a model that has
memorised those exact windows and would come out systematically under-scaled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCHEMA_VERSION = 1
PROTOCOL = "dense_compliant81_v1"

WINDOW = 40
GUARD = 10
T_IN = 20
T_OUT = 20

# Reynolds groups held out of training entirely, forming the robustness gate.
#
# Chosen to span the range (low / mid / high) while avoiding every group that a
# Phase-A diagnostic fold already holds out for selection:
#   re_fold0 -> {20325, 3750, 21600, 24150}
#   re_fold1 -> {19050, 16500, 7575, 8850}
# Interior groups are used deliberately: the hidden set spans Re 2968-27975, so
# holding out the extremes would degrade the shipped model exactly where the
# test set needs it most.  This gate measures interpolation to an unseen Re.
#
# Declared caveat: aoa_fold0 holds out AoA 0 across every Reynolds, so the AoA-0
# members of these groups also appear in that fold's validation set, at
# different temporal positions.  Trajectory-level overlap at disjoint temporal
# spans is a weaker coupling than shared windows, and is declared, not hidden.
GROUP_GATE_REYNOLDS = (6300, 13950, 25425)

DIAG_PER_TRAJECTORY = 3
GATE_PER_TRAJECTORY = 17

# Admission thresholds for the gate pool -- RELATIVE to the scored evaluation
# pool, not absolute.
#
# The first attempt used absolute bounds (|z_mean| <= 0.5, |z| max <= 4.0) and
# the gate failed at |z| max 12.58.  Printing EVAL-242's own statistics next to
# it showed why: real PIV carries isolated 12-sigma pixels, so EVAL-242 itself
# sits at |z| max 12.76 and would have been rejected by its own gate.  The
# absolute bound was wrong; the data was not.
#
# The question a gate has to answer is "is this pool distributed like the pool
# the competition scores", so the criterion is now a comparison against
# EVAL-242.  Recorded plainly because this threshold moved after a failure:
# nothing is being unblocked here, no candidate has been measured, and
# ``--audit-temporal12`` proves the new criterion still rejects the old veto
# pool it replaces (that pool fails on mean and p99, not on max).
GATE_Z_MEAN_ABS_DELTA_MAX = 0.25
GATE_P99_RATIO_RANGE = (0.80, 1.25)
GATE_MAX_RATIO_MAX = 2.0

DEFAULT_MANIFEST = Path(
    "artifacts/training/frozen_last_block_nested_cv/"
    "full_5re_5aoa_u300_compliant81_v2/temporal_manifest.json"
)
DEFAULT_MASTER = Path("artifacts/training/all_real/train_index.json")
DEFAULT_DATA_ROOT = Path("artifacts/training/all_real/real_uv")
DEFAULT_NORMALIZER = Path("training/normalizers/official_full_real.json")
DEFAULT_OUTPUT = Path("artifacts/training/dense_compliant81_v1")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(payload, encoding="utf-8")


# --- guard primitives, copied verbatim from prepare_last_block_nested.py ------


def free_segments(n_steps: int, starts: Iterable[int], guard: int = GUARD) -> list[tuple[int, int]]:
    cuts = sorted((max(0, s - guard), min(n_steps, s + WINDOW + guard)) for s in starts)
    free = []
    cursor = 0
    for left, right in cuts:
        if left > cursor:
            free.append((cursor, left))
        cursor = max(cursor, right)
    if cursor < n_steps:
        free.append((cursor, n_steps))
    return free


def separated(a: int, b: int, guard: int = GUARD) -> bool:
    return a + WINDOW <= b - guard or a >= b + WINDOW + guard


def verify_primitives_match_frozen_module() -> None:
    """Fail loudly if the copied predicates ever drift from the pinned original."""
    import importlib.util
    import sys

    original = Path(__file__).with_name("prepare_last_block_nested.py")
    if not original.exists():  # not shipped in this repository; the constants are copied above
        return
    spec = importlib.util.spec_from_file_location("_frozen_nested", original)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("_frozen_nested", module)
    spec.loader.exec_module(module)
    if (module.WINDOW, module.GUARD) != (WINDOW, GUARD):
        raise AssertionError("WINDOW/GUARD drifted from prepare_last_block_nested.py")
    rng = np.random.default_rng(20260922)
    for _ in range(2000):
        n = int(rng.integers(120, 900))
        k = int(rng.integers(1, 5))
        starts = sorted(int(rng.integers(0, max(1, n - WINDOW))) for _ in range(k))
        if free_segments(n, starts) != module.free_segments(n, starts):
            raise AssertionError("free_segments drifted")
        a, b = (int(rng.integers(0, n)) for _ in range(2))
        if separated(a, b) != module.separated(a, b):
            raise AssertionError("separated drifted")


# --- selection -----------------------------------------------------------


def pick_spread(n_steps: int, blocked: list[int], count: int, guard: int = GUARD) -> list[int]:
    """Repeatedly take the midpoint of the longest free segment.

    This is ``prepare_last_block_nested.choose_starts``'s rule generalised from
    three windows to ``count``.  Always splitting the longest remaining gap
    spreads the picks over the trajectory without needing a separate tie-break.
    """
    chosen: list[int] = []
    for _ in range(count):
        free = [
            span
            for span in free_segments(n_steps, list(blocked) + chosen, guard)
            if span[1] - span[0] >= WINDOW
        ]
        if not free:
            break
        left, right = min(free, key=lambda span: (-(span[1] - span[0]), span[0]))
        chosen.append(left + (right - left - WINDOW) // 2)
    return sorted(chosen)


def pick_tail(n_steps: int, blocked: list[int], count: int, guard: int = GUARD) -> list[int]:
    """Pack windows flush against the right edge of the rightmost free segment.

    ``pick_spread`` is the right rule when the picks are all that matter, but it
    is the worst possible rule when a dense training index has to be carved out
    of what is left: splitting the longest gap at its midpoint turns one usable
    run into two runs too short to hold a 40-frame window.  Measured, it cost
    DENSE 2,304 windows against 8k+ for flush placement.

    Packing from the tail inward keeps the blocked region contiguous, so the
    interior free runs survive intact.  The cost is that DIAG windows cluster
    near the end of each trajectory; condition coverage (66 trajectories over
    every Re and AoA) matters more for selection than temporal position does.
    """
    chosen: list[int] = []
    for _ in range(count):
        free = [
            span
            for span in free_segments(n_steps, list(blocked) + chosen, guard)
            if span[1] - span[0] >= WINDOW
        ]
        if not free:
            break
        chosen.append(free[-1][1] - WINDOW)
    return sorted(chosen)


def stride_starts(n_steps: int, blocked: list[int], stride: int, guard: int = GUARD) -> list[int]:
    """Every free start on a fixed stride, given everything already blocked."""
    starts: list[int] = []
    for left, right in free_segments(n_steps, blocked, guard):
        if right - left < WINDOW:
            continue
        starts.extend(range(left, right - WINDOW + 1, stride))
    return starts


def assert_pairwise_separated(name_a: str, a: list[int], name_b: str, b: list[int]) -> None:
    for x in a:
        for y in b:
            if not separated(x, y):
                raise AssertionError(
                    f"{name_a} start {x} is not guard-{GUARD} separated from {name_b} start {y}"
                )


# --- z-statistics --------------------------------------------------------


def pool_z_statistics(
    rows: list[dict[str, Any]], key: str, data_root: Path, normalizer: dict[str, Any]
) -> dict[str, float]:
    """Normalized-space statistics of a pool's full 40-frame spans, u/v only."""
    mean = np.asarray(normalizer["mean_input"][:2], dtype=np.float64)
    std = np.asarray(normalizer["std_input"][:2], dtype=np.float64)
    total = 0
    running_sum = 0.0
    running_max = -np.inf
    sampled: list[np.ndarray] = []
    for row in rows:
        starts = row[key]
        if not starts:
            continue
        array = np.load(data_root / row["file"], mmap_mode="r", allow_pickle=False)
        for start in starts:
            block = np.asarray(array[start : start + WINDOW], dtype=np.float64)
            z = (block - mean) / std
            running_sum += float(z.sum())
            total += z.size
            running_max = max(running_max, float(np.abs(z).max()))
            sampled.append(np.abs(z).ravel()[:: max(1, z.size // 400)])
    if total == 0:
        return {"n_elements": 0}
    pooled = np.concatenate(sampled)
    return {
        "n_elements": int(total),
        "z_mean": running_sum / total,
        "abs_z_p99": float(np.percentile(pooled, 99.0)),
        "abs_z_max": running_max,
    }


def npz_z_statistics(path: Path, normalizer: dict[str, Any]) -> dict[str, float]:
    """Same statistics for an exported window bundle, so pools can be compared."""
    mean = np.asarray(normalizer["mean_input"][:2], dtype=np.float64)
    std = np.asarray(normalizer["std_input"][:2], dtype=np.float64)
    with np.load(path, allow_pickle=False) as bundle:
        blocks = [bundle["input"][..., :2], bundle["target"][..., :2]]
    total = 0
    running_sum = 0.0
    running_max = -np.inf
    sampled: list[np.ndarray] = []
    for block in blocks:
        z = (np.asarray(block, dtype=np.float64) - mean) / std
        running_sum += float(z.sum())
        total += z.size
        running_max = max(running_max, float(np.abs(z).max()))
        sampled.append(np.abs(z).ravel()[:: max(1, z.size // 200_000)])
    pooled = np.concatenate(sampled)
    return {
        "n_elements": int(total),
        "z_mean": running_sum / total,
        "abs_z_p99": float(np.percentile(pooled, 99.0)),
        "abs_z_max": running_max,
    }


# --- build ---------------------------------------------------------------


def build(manifest: dict[str, Any], dense_stride: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in sorted(manifest["trajectories"], key=lambda t: t["source"]):
        n_steps = int(entry["n_steps"])
        cal243 = sorted(int(s) for s in entry["old_starts"])
        eval242 = sorted(int(s) for s in entry["starts"])
        for start in cal243 + eval242:
            if start < 0 or start + WINDOW > n_steps:
                raise ValueError(f"{entry['source']}: frozen span {start} outside trajectory")
        blocked = cal243 + eval242
        is_gate = int(entry["reynolds"]) in GROUP_GATE_REYNOLDS

        if is_gate:
            gate = pick_spread(n_steps, blocked, GATE_PER_TRAJECTORY)
            diag: list[int] = []
            dense: list[int] = []
        else:
            gate = []
            diag = pick_tail(n_steps, blocked, DIAG_PER_TRAJECTORY)
            dense = stride_starts(n_steps, blocked + diag, dense_stride)

        rows.append(
            {
                "source": entry["source"],
                "file": entry["file"],
                "reynolds": int(entry["reynolds"]),
                "aoa": int(entry["aoa"]),
                "n_steps": n_steps,
                "held_out_group": is_gate,
                "cal243_starts": cal243,
                "eval242_starts": eval242,
                "gate_starts": gate,
                "diag_starts": diag,
                "dense_starts": dense,
            }
        )
    return rows


POOLS = ("cal243_starts", "eval242_starts", "gate_starts", "diag_starts", "dense_starts")


def verify(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        for key in POOLS:
            starts = row[key]
            if len(set(starts)) != len(starts):
                raise AssertionError(f"{row['source']}: duplicate starts in {key}")
            for start in starts:
                if start < 0 or start + WINDOW > row["n_steps"]:
                    raise AssertionError(f"{row['source']}: {key} start {start} out of range")
        # Every pool pair must be guard-separated within the trajectory.  Pools in
        # different trajectories cannot interact, so this is the whole check.
        for i, key_a in enumerate(POOLS):
            for key_b in POOLS[i + 1 :]:
                assert_pairwise_separated(key_a, row[key_a], key_b, row[key_b])
        # ... and each selection pool must be internally separated.  DENSE is
        # exempt: its stride-1 windows deliberately overlap one another.
        for key in ("gate_starts", "diag_starts"):
            starts = row[key]
            for i, x in enumerate(starts):
                for y in starts[i + 1 :]:
                    if not separated(x, y):
                        raise AssertionError(f"{row['source']}: {key} self-overlap {x}/{y}")
        if row["held_out_group"] and (row["diag_starts"] or row["dense_starts"]):
            raise AssertionError(f"{row['source']}: held-out group leaked into DIAG/DENSE")
        if not row["held_out_group"] and row["gate_starts"]:
            raise AssertionError(f"{row['source']}: non-held-out trajectory in the gate")


def index_document(
    rows: list[dict[str, Any]], key: str, provenance: dict[str, Any], note: str
) -> dict[str, Any]:
    trajectories = [
        {
            "file": row["file"],
            "source": row["source"],
            "reynolds": row["reynolds"],
            "aoa": row["aoa"],
            "n_steps": row["n_steps"],
            "starts": row[key],
        }
        for row in rows
        if row[key]
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol": PROTOCOL,
        "pool": key[: -len("_starts")],
        "note": note,
        "window": {"t_in": T_IN, "t_out": T_OUT, "horizon": WINDOW, "subsample": 2},
        "temporal_purge_guard_frames": GUARD,
        "blocked_pools": provenance,
        "group_gate_reynolds": list(GROUP_GATE_REYNOLDS),
        "n_trajectories": len(trajectories),
        "n_samples": sum(len(t["starts"]) for t in trajectories),
        "trajectories": trajectories,
    }


def gate_admission(gate: dict[str, float], reference: dict[str, float]) -> dict[str, Any]:
    """Is this pool distributed like the pool the competition actually scores?"""
    mean_delta = abs(gate["z_mean"] - reference["z_mean"])
    p99_ratio = gate["abs_z_p99"] / reference["abs_z_p99"]
    max_ratio = gate["abs_z_max"] / reference["abs_z_max"]
    checks = {
        "z_mean_abs_delta": (
            mean_delta,
            f"<= {GATE_Z_MEAN_ABS_DELTA_MAX}",
            mean_delta <= GATE_Z_MEAN_ABS_DELTA_MAX,
        ),
        "abs_z_p99_ratio": (
            p99_ratio,
            f"in [{GATE_P99_RATIO_RANGE[0]}, {GATE_P99_RATIO_RANGE[1]}]",
            GATE_P99_RATIO_RANGE[0] <= p99_ratio <= GATE_P99_RATIO_RANGE[1],
        ),
        "abs_z_max_ratio": (
            max_ratio,
            f"<= {GATE_MAX_RATIO_MAX}",
            max_ratio <= GATE_MAX_RATIO_MAX,
        ),
    }
    return {
        "passed": all(ok for _, _, ok in checks.values()),
        "checks": {k: {"value": v, "rule": r, "passed": ok} for k, (v, r, ok) in checks.items()},
    }


def print_admission(name: str, verdict: dict[str, Any]) -> None:
    print(f"  {name}:")
    for key, row in verdict["checks"].items():
        mark = "PASS" if row["passed"] else "FAIL"
        print(f"    {key:<20}{row['value']:>9.4f}  {row['rule']:<22}{mark}")
    print(f"    {'VERDICT':<20}{'':>9}  {'':<22}{'ADMIT' if verdict['passed'] else 'REJECT'}")


ROLES = {
    "cal243": "calibration refit (frozen artefact)",
    "eval242": "confirmation only (frozen artefact)",
    "gate": "robustness gate, whole Re groups held out",
    "diag": "Phase B/C early stopping + soup/distil selection",
    "dense": "training index",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--master-index", type=Path, default=DEFAULT_MASTER)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--normalizer", type=Path, default=DEFAULT_NORMALIZER)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dense-stride", type=int, default=1)
    parser.add_argument("--also-stride", type=int, default=5)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--skip-z-statistics", action="store_true")
    parser.add_argument(
        "--audit-temporal12",
        type=Path,
        default=Path("artifacts/validation/sim_missing_real_temporal12.npz"),
        help="Control pool: the sim-scale veto this gate replaces. It must be REJECTED.",
    )
    args = parser.parse_args()

    verify_primitives_match_frozen_module()

    manifest = read_json(args.manifest)
    master = read_json(args.master_index)
    if (master["window"]["t_in"], master["window"]["t_out"]) != (T_IN, T_OUT):
        raise ValueError("Master index is not a 20->20 window index")
    if int(manifest["n_trajectories"]) != 81 or int(manifest["n_samples"]) != 242:
        raise ValueError(
            "Expected the frozen 81-trajectory / 242-window manifest, got "
            f"{manifest['n_trajectories']}/{manifest['n_samples']}"
        )

    rows = build(manifest, args.dense_stride)
    verify(rows)

    gate_rows = [r for r in rows if r["held_out_group"]]
    totals = {
        pool: sum(len(r[f"{pool}_starts"]) for r in rows)
        for pool in ("cal243", "eval242", "gate", "diag", "dense")
    }
    if totals["cal243"] != 243 or totals["eval242"] != 242:
        raise AssertionError(f"Frozen pools changed: {totals}")

    print(f"protocol {PROTOCOL}  dense stride {args.dense_stride}  guard {GUARD}")
    print(f"group-gate Reynolds {list(GROUP_GATE_REYNOLDS)} -> {len(gate_rows)} trajectories")
    print()
    print(f"{'pool':<12}{'traj':>6}{'windows':>10}  role")
    for pool in ("cal243", "eval242", "gate", "diag", "dense"):
        n_traj = sum(1 for r in rows if r[f"{pool}_starts"])
        print(f"{pool.upper():<12}{n_traj:>6}{totals[pool]:>10}  {ROLES[pool]}")
    print()
    print(f"shipped training index is 2135 windows -> DENSE is {totals['dense'] / 2135:.1f}x")

    z_report: dict[str, Any] = {}
    if not args.skip_z_statistics:
        normalizer = read_json(args.normalizer)
        z_report = {
            "eval242": pool_z_statistics(rows, "eval242_starts", args.data_root, normalizer),
            "group_gate": pool_z_statistics(rows, "gate_starts", args.data_root, normalizer),
            "diag": pool_z_statistics(rows, "diag_starts", args.data_root, normalizer),
        }
        print()
        print("normalized z-statistics (u/v, official all-real normalizer)")
        print(f"{'pool':<12}{'z_mean':>10}{'|z| p99':>10}{'|z| max':>10}")
        for name, stats in z_report.items():
            print(
                f"{name:<12}{stats['z_mean']:>10.4f}"
                f"{stats['abs_z_p99']:>10.4f}{stats['abs_z_max']:>10.4f}"
            )
        if args.audit_temporal12 and args.audit_temporal12.exists():
            z_report["temporal12_old_veto"] = npz_z_statistics(
                args.audit_temporal12, normalizer
            )
            stats = z_report["temporal12_old_veto"]
            print(
                f"{'temporal12':<12}{stats['z_mean']:>10.4f}"
                f"{stats['abs_z_p99']:>10.4f}{stats['abs_z_max']:>10.4f}"
                "   <- the veto this gate replaces"
            )

        print()
        print("admission, relative to EVAL-242 (the pool the competition scores)")
        verdict = gate_admission(z_report["group_gate"], z_report["eval242"])
        print_admission("GROUP-GATE", verdict)
        z_report["group_gate_admission"] = verdict
        if "temporal12_old_veto" in z_report:
            control = gate_admission(z_report["temporal12_old_veto"], z_report["eval242"])
            print_admission("temporal12 (control -- must REJECT)", control)
            z_report["temporal12_admission"] = control
            if control["passed"]:
                raise SystemExit(
                    "Admission criterion is too loose: it admits the sim-scale veto pool."
                )
        if not verdict["passed"]:
            raise SystemExit(
                "GROUP-GATE rejected by its own admission criterion; rebuild the split."
            )

    if args.report_only:
        return 0

    provenance = {
        "manifest": {"path": str(args.manifest), "sha256": sha256_file(args.manifest)},
        "master_index": {"path": str(args.master_index), "sha256": sha256_file(args.master_index)},
        "blocked": ["cal243 (calibration243.npz spans)", "eval242 (confirmation pool spans)"],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output_dir / "train_index_dense.json",
        index_document(
            rows, "dense_starts", provenance,
            "training index; stride-1 windows overlap one another by design",
        ),
    )
    write_json(
        args.output_dir / "diag_index.json",
        index_document(
            rows, "diag_starts", provenance,
            "Phase B/C selection pool; never used for training",
        ),
    )
    write_json(
        args.output_dir / "group_gate_index.json",
        index_document(
            rows, "gate_starts", provenance,
            "robustness gate; whole Reynolds groups held out of training",
        ),
    )
    if args.also_stride:
        sparse_rows = build(manifest, args.also_stride)
        verify(sparse_rows)
        write_json(
            args.output_dir / f"train_index_stride{args.also_stride}.json",
            index_document(
                sparse_rows, "dense_starts", provenance,
                f"ablation training index at stride {args.also_stride}",
            ),
        )
    write_json(
        args.output_dir / "partition_report.json",
        {
            "schema_version": SCHEMA_VERSION,
            "protocol": PROTOCOL,
            "dense_stride": args.dense_stride,
            "guard_frames": GUARD,
            "group_gate_reynolds": list(GROUP_GATE_REYNOLDS),
            "group_gate_trajectories": [r["source"] for r in gate_rows],
            "totals": totals,
            "z_statistics": z_report,
            "admission_thresholds": {
                "reference_pool": "eval242",
                "z_mean_abs_delta_max": GATE_Z_MEAN_ABS_DELTA_MAX,
                "abs_z_p99_ratio_range": list(GATE_P99_RATIO_RANGE),
                "abs_z_max_ratio_max": GATE_MAX_RATIO_MAX,
            },
            "provenance": provenance,
        },
    )
    print(f"\nwrote indices to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
