#!/usr/bin/env python3
"""Pack a full fine-tune checkpoint to fp16 and verify both representations.

Sibling of ``pack_and_verify_compliant81_candidate.py``.  That script exists for
sparse families and asserts ``all_differences_are_permitted_last_block`` -- that
exactly the twelve tensors in ``train_fno_last_block_sparse.ALLOWED_KEYS`` differ
from the official base.  A full fine-tune changes all fifty, so it would refuse
every candidate this programme produces.

The contract is inverted, not removed.  What still has to hold:

  * the packed key set and the complex-key set are identical to the base's, so
    the architecture is unchanged;
  * every tensor has the base's shape and dtype;
  * ``load_baseline`` loads it strictly -- ``missing_keys`` and
    ``unexpected_keys`` both empty, which ``fit_compliant81_calibration.py:99``
    also asserts downstream;
  * the packed file is no larger than the size cap, and within 4 KiB of the
    official packed checkpoint's size, because the size is determined by shapes
    alone.  It is NOT required to match exactly: packing the official base here
    reproduces all 50 tensors bit-identically yet yields a file 168 bytes
    smaller, since torch's zip container metadata is version-dependent;
  * fp16 quantisation does not eat the gain: the packed-vs-fp32 relative L2 on
    raw model output must stay below ``--parity-tolerance``.

The prediction-parity half is kept verbatim from the original, because that is
the check that actually matters.  Measured reference for the shipped last-block
candidate: ``relative_l2_packed_vs_fp32 = 7.807e-4`` against a Rel-L2 of ~0.089,
i.e. a 0.9% perturbation of the error, added in quadrature.

Self-test: run with ``--checkpoint`` pointing at the official fp32 base.  The
report must then show zero differing keys and
``base_pack_reproduces_official_fp16: true``.

No score, veto, calibration fit or package is produced here.  Only raw
de-normalized model output is compared, never a metric against targets, so no
evaluation or veto pool is opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def bit_identical(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    a = left.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    b = right.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return bool(torch.equal(a, b))

BATCH = 6

# The extracted submission must stay under 256 MB and the checkpoint is all of
# it (measured: v18 is 192.58 MiB total, 192.07 MiB of it the checkpoint).
DEFAULT_SIZE_CAP_BYTES = 250 * 1000 * 1000
DEFAULT_PARITY_TOLERANCE = 5e-3


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_kit_packer(kit_dir: Path):
    sys.path.insert(0, str(kit_dir))
    import pack_ckpt_fp16  # noqa: E402

    require(
        file_sha256(Path(pack_ckpt_fp16.__file__)) == file_sha256(kit_dir / "pack_ckpt_fp16.py"),
        "Unexpected packer module origin",
    )
    return pack_ckpt_fp16.pack_fp16


def packed_tensors(path: Path) -> tuple[dict, set[str]]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    require(
        isinstance(raw, dict) and "state_fp16" in raw and "complex_keys" in raw,
        f"Not a packed fp16 checkpoint: {path}",
    )
    return raw["state_fp16"], set(raw["complex_keys"])


def same_tensors(left_path: Path, right_path: Path) -> dict:
    """Content equality, deliberately NOT a file hash.

    The original script compared sha256 of the whole packed file.  Measured:
    packing the official base locally reproduces all 50 tensors bit-identically
    but yields a file 168 bytes smaller than the shipped
    ``sim_real_fno_fp16.pth``, because torch's zip container metadata depends on
    the torch version and the paths inside the archive.  A file-hash assertion
    would therefore hard-fail for a reason that has nothing to do with the
    weights.  Compare the tensors.
    """
    left, left_complex = packed_tensors(left_path)
    right, right_complex = packed_tensors(right_path)
    if set(left) != set(right) or left_complex != right_complex:
        return {"tensors_identical": False, "reason": "key sets differ"}
    differing = [key for key in left if not bit_identical(left[key], right[key])]
    return {
        "tensors_identical": not differing,
        "n_tensors": len(left),
        "n_differing": len(differing),
        "byte_size_delta": left_path.stat().st_size - right_path.stat().st_size,
        "note": "byte_size_delta is torch container overhead, not weights",
    }


def compare_packed(candidate: Path, base: Path) -> dict:
    """Any tensor may differ; the architecture may not."""
    left, left_complex = packed_tensors(candidate)
    right, right_complex = packed_tensors(base)
    require(set(left) == set(right), "Packed key sets differ -- architecture changed")
    require(left_complex == right_complex, "Packed complex-key sets differ")
    for key in left:
        require(
            left[key].dtype == right[key].dtype and left[key].shape == right[key].shape,
            f"Packed dtype/shape mismatch: {key}",
        )
    differing = sorted(key for key in left if not bit_identical(left[key], right[key]))
    return {
        "contract": "full_fine_tune: every tensor may differ, architecture may not",
        "packed_keys": len(left),
        "complex_keys": sorted(left_complex),
        "n_differing_keys": len(differing),
        "differing_keys": differing,
        "architecture_unchanged": True,
    }


def forward_all(model, inputs: np.ndarray, stats: dict, device: str) -> torch.Tensor:
    mean_in, std_in, mean_target, std_target = (
        torch.as_tensor(np.asarray(stats[key], dtype=np.float32), device=device)
        for key in ("mean_input", "std_input", "mean_target", "std_target")
    )
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(inputs), BATCH):
            batch = torch.from_numpy(
                np.ascontiguousarray(inputs[start : start + BATCH])
            ).to(device)
            outputs.append((model((batch - mean_in) / std_in) * std_target + mean_target).cpu())
    return torch.cat(outputs)


def parity(
    fp32_path: Path, packed_path: Path, calibration: Path, normalizer: Path, kit_dir: Path
) -> dict:
    sys.path.insert(0, str(kit_dir))
    from load_baseline import load_baseline  # noqa: E402

    device = "cuda" if torch.cuda.is_available() else "cpu"
    stats = read_json(normalizer)
    with np.load(calibration, allow_pickle=True) as data:
        inputs = np.asarray(data["input"], dtype=np.float32)
    require(
        inputs.ndim == 5 and inputs.shape[1:] == (20, 32, 64, 3),
        "Unexpected calibration inputs",
    )
    results = {}
    for name, path in (("fp32", fp32_path), ("packed_fp16", packed_path)):
        model, meta = load_baseline("fno", str(path), device=device)
        require(
            meta["missing_keys"] == [] and meta["unexpected_keys"] == [],
            f"Non-strict checkpoint load: {name} "
            f"(missing={meta['missing_keys']}, unexpected={meta['unexpected_keys']})",
        )
        results[name] = forward_all(model.to(device).eval(), inputs, stats, device)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    difference = (results["packed_fp16"] - results["fp32"]).abs()
    reference = results["fp32"]
    return {
        "n_windows": int(len(inputs)),
        "device": device,
        "comparison": "raw de-normalized model output, no post-processing",
        "max_abs_diff": float(difference.max()),
        "mean_abs_diff": float(difference.mean()),
        "relative_l2_packed_vs_fp32": float(
            torch.linalg.vector_norm(results["packed_fp16"] - reference)
            / torch.linalg.vector_norm(reference)
        ),
        "per_channel_max_abs_diff": [float(difference[..., c].max()) for c in range(3)],
        "fp32_output_absmax": float(reference.abs().max()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="fp32 checkpoint from train_fno_v2.py (or the base, for a self-test)")
    for name in ("base-checkpoint", "official-packed", "kit-dir", "calibration",
                 "normalizer", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--size-cap-bytes", type=int, default=DEFAULT_SIZE_CAP_BYTES)
    parser.add_argument("--parity-tolerance", type=float, default=DEFAULT_PARITY_TOLERANCE)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    packed = args.output_dir / "model_fp16.pth"
    report_path = args.output_dir / "packed_verification.json"
    require(
        not packed.exists() and not report_path.exists(),
        f"Refusing to overwrite packed outputs in {args.output_dir}",
    )

    pack_fp16 = load_kit_packer(args.kit_dir)
    with tempfile.TemporaryDirectory(prefix=".pack-", dir=args.output_dir) as temporary:
        stage = Path(temporary)
        candidate_packed, base_packed = stage / "candidate_fp16.pth", stage / "base_fp16.pth"
        pack_fp16(str(args.checkpoint), str(candidate_packed))
        pack_fp16(str(args.base_checkpoint), str(base_packed))
        comparison = compare_packed(candidate_packed, base_packed)
        comparison["base_pack_reproduces_official_fp16"] = same_tensors(
            base_packed, args.official_packed
        )
        require(
            comparison["base_pack_reproduces_official_fp16"]["tensors_identical"],
            "Packing the official base here does not reproduce the shipped fp16 tensors; "
            "the packer or the base checkpoint is not what it should be",
        )
        official_bytes = args.official_packed.stat().st_size
        candidate_bytes = candidate_packed.stat().st_size
        comparison["packed_bytes"] = candidate_bytes
        comparison["official_packed_bytes"] = official_bytes
        # Size is determined by shapes; only the zip container varies, so allow a
        # small tolerance rather than demanding an exact match.
        comparison["size_matches_official"] = abs(candidate_bytes - official_bytes) <= 4096
        require(
            candidate_bytes <= args.size_cap_bytes,
            f"Packed checkpoint is {candidate_bytes:,} bytes, over the "
            f"{args.size_cap_bytes:,}-byte cap",
        )
        require(
            comparison["size_matches_official"],
            f"Packed checkpoint is {candidate_bytes:,} bytes against the official "
            f"{official_bytes:,}; the architecture must have changed",
        )
        shutil.move(str(candidate_packed), str(packed))

    prediction_parity = parity(
        args.checkpoint, packed, args.calibration, args.normalizer, args.kit_dir
    )
    parity_ok = prediction_parity["relative_l2_packed_vs_fp32"] < args.parity_tolerance

    report = {
        "schema_version": 1,
        "protocol": "full_finetune_v2",
        "source_checkpoint": str(args.checkpoint),
        "source_checkpoint_sha256": file_sha256(args.checkpoint),
        "packed_checkpoint": packed.name,
        "packed_checkpoint_sha256": file_sha256(packed),
        "packed_checkpoint_bytes": packed.stat().st_size,
        "base_checkpoint_sha256": file_sha256(args.base_checkpoint),
        "official_packed_sha256": file_sha256(args.official_packed),
        "calibration_sha256": file_sha256(args.calibration),
        "normalizer_sha256": file_sha256(args.normalizer),
        "packed_representation": comparison,
        "prediction_parity": prediction_parity,
        "parity_tolerance": args.parity_tolerance,
        "parity_within_tolerance": parity_ok,
        "barrier": "representation check only",
        "submission_ready": False,
        "promotion_ready": False,
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "n_differing_keys": comparison["n_differing_keys"],
                "packed_bytes": report["packed_checkpoint_bytes"],
                "size_matches_official": comparison["size_matches_official"],
                "packed_bytes_vs_official_delta": (
                    comparison["packed_bytes"] - comparison["official_packed_bytes"]
                ),
                "base_pack_reproduces_official_fp16": comparison[
                    "base_pack_reproduces_official_fp16"
                ]["tensors_identical"],
                "relative_l2_packed_vs_fp32": prediction_parity["relative_l2_packed_vs_fp32"],
                "parity_within_tolerance": parity_ok,
            },
            indent=2,
        ),
        flush=True,
    )
    require(parity_ok, "fp16 packing exceeded the parity tolerance")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
