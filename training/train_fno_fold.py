#!/usr/bin/env python3
"""Leakage-free FNO fine-tuning for RealPDE Track 1 grouped folds.

Run this script inside the official PyTorch Docker image.  It intentionally
depends only on NumPy, PyTorch, the Starting Kit, and preprocessed .npy files.
"""

from __future__ import annotations

import argparse
import hashlib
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
from torch.utils.data import DataLoader, Dataset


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
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override config['seed']; the resolved value is recorded in run_config.json.",
    )
    parser.add_argument("--trainable", choices=("all", "last", "head"), default=None)
    parser.add_argument("--tke-weight", type=float, default=None)
    parser.add_argument("--fluctuation-weight", type=float, default=None)
    parser.add_argument("--spectrum-weight", type=float, default=None)
    parser.add_argument("--validation-interval", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument(
        "--save-final",
        action="store_true",
        help=(
            "Also save final.pth at the requested update, independent of validation. "
            "Use this for a fixed-budget all-data fit after model selection."
        ),
    )
    parser.add_argument(
        "--save-final-head-only",
        action="store_true",
        help=(
            "Save only fc1/fc2 at the fixed final update as final_head.pth. "
            "This is intended for frozen-body multi-seed head soups."
        ),
    )
    parser.add_argument(
        "--freeze-batchnorm",
        action="store_true",
        help="Keep BatchNorm running statistics fixed during fine-tuning.",
    )
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help=(
            "Do not load or inspect a validation target. Use with a fixed update "
            "budget for leakage-free inner/outer training."
        ),
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    # Windows PowerShell 5 writes a UTF-8 BOM with Set-Content -Encoding UTF8.
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FoldWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, index_path: Path, data_root: Path):
        index = read_json(index_path)
        self.t_in = int(index["window"]["t_in"])
        self.t_out = int(index["window"]["t_out"])
        self.data_root = data_root
        self.samples: list[tuple[str, int]] = []
        for trajectory in index["trajectories"]:
            for start in trajectory["starts"]:
                self.samples.append((trajectory["file"], int(start)))
        if not self.samples:
            raise RuntimeError("Training index contains no windows")
        self._arrays: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def _array(self, filename: str) -> np.ndarray:
        if filename not in self._arrays:
            self._arrays[filename] = np.load(
                self.data_root / filename,
                mmap_mode="r",
                allow_pickle=False,
            )
        return self._arrays[filename]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        filename, start = self.samples[index]
        uv = self._array(filename)
        stop = start + self.t_in + self.t_out
        window_uv = np.array(uv[start:stop], dtype=np.float32, copy=True)
        pressure = np.zeros((*window_uv.shape[:-1], 1), dtype=np.float32)
        flow = np.concatenate((window_uv, pressure), axis=-1)
        model_input = torch.from_numpy(flow[: self.t_in])
        target = torch.from_numpy(flow[self.t_in :])
        return model_input, target


def endless(loader: DataLoader) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    while True:
        yield from loader


class ChannelNormalizer:
    def __init__(self, stats_path: Path, device: torch.device):
        stats = read_json(stats_path)
        self.mean_input = torch.tensor(
            stats["mean_input"], dtype=torch.float32, device=device
        )
        self.std_input = torch.tensor(
            stats["std_input"], dtype=torch.float32, device=device
        )
        self.mean_target = torch.tensor(
            stats["mean_target"], dtype=torch.float32, device=device
        )
        self.std_target = torch.tensor(
            stats["std_target"], dtype=torch.float32, device=device
        )

    def encode(
        self, model_input: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            (model_input - self.mean_input) / self.std_input,
            (target - self.mean_target) / self.std_target,
        )

    def decode_target(self, prediction: torch.Tensor) -> torch.Tensor:
        return prediction * self.std_target + self.mean_target

    def as_dict(self) -> dict[str, list[float]]:
        return {
            "mean_input": self.mean_input.detach().cpu().tolist(),
            "std_input": self.std_input.detach().cpu().tolist(),
            "mean_target": self.mean_target.detach().cpu().tolist(),
            "std_target": self.std_target.detach().cpu().tolist(),
        }


HEAD_PREFIXES = ("fc1", "fc2")


def is_head_key(name: str) -> bool:
    return name.startswith(tuple(f"{prefix}." for prefix in HEAD_PREFIXES))


def select_trainable_parameters(model: nn.Module, mode: str) -> list[nn.Parameter]:
    if mode not in {"all", "last", "head"}:
        raise ValueError("trainable must be one of: all, last, head")

    for parameter in model.parameters():
        parameter.requires_grad = mode == "all"

    if mode == "last":
        prefixes = ("spectral_convs.3", "convs.3", "bns.3", "fc1", "fc2")
        for name, parameter in model.named_parameters():
            if name.startswith(prefixes):
                parameter.requires_grad = True
    elif mode == "head":
        for name, parameter in model.named_parameters():
            if is_head_key(name):
                parameter.requires_grad = True

    selected = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not selected:
        raise RuntimeError(f"No trainable parameters selected for mode={mode}")
    return selected


def head_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a portable CPU copy of the four FNO output-head tensors."""
    state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
        if is_head_key(name)
    }
    expected = {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}
    if set(state) != expected:
        raise RuntimeError(
            f"Unexpected FNO head keys: got={sorted(state)} expected={sorted(expected)}"
        )
    return state


def freeze_batchnorm_stats(model: nn.Module) -> int:
    """Put every BatchNorm module in eval mode without freezing affine weights."""
    count = 0
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
            count += 1
    return count


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def kinetic_energy_map(flow: torch.Tensor) -> torch.Tensor:
    """Match scoring.py kinetic_energy while preserving gradients."""
    u = flow[..., 0]
    v = flow[..., 1]
    u_prime = torch.mean(
        (u - torch.mean(u, dim=1, keepdim=True)) ** 2,
        dim=1,
    )
    v_prime = torch.mean(
        (v - torch.mean(v, dim=1, keepdim=True)) ** 2,
        dim=1,
    )
    return 0.5 * (u_prime + v_prime)


def relative_tke_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction_tke = kinetic_energy_map(prediction).flatten(start_dim=1)
    target_tke = kinetic_energy_map(target).flatten(start_dim=1)
    denominator = torch.linalg.vector_norm(target_tke, dim=1).clamp_min(1e-8)
    numerator = torch.linalg.vector_norm(prediction_tke - target_tke, dim=1)
    return torch.mean(numerator / denominator)


def relative_temporal_fluctuation_loss(
    prediction: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Relative L2 error of velocity fluctuations around each temporal mean.

    The official TKE metric is built from the temporal variance of u/v.  This
    auxiliary loss constrains the underlying signed fluctuations, so it retains
    phase information that is discarded after squaring in the TKE map.
    """
    prediction_fluctuation = prediction - torch.mean(
        prediction, dim=1, keepdim=True
    )
    target_fluctuation = target - torch.mean(target, dim=1, keepdim=True)
    prediction_flat = prediction_fluctuation.flatten(start_dim=1)
    target_flat = target_fluctuation.flatten(start_dim=1)
    denominator = torch.linalg.vector_norm(target_flat, dim=1).clamp_min(1e-8)
    numerator = torch.linalg.vector_norm(prediction_flat - target_flat, dim=1)
    return torch.mean(numerator / denominator)


def relative_temporal_spectrum_loss(
    prediction: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Relative L2 error between phase-invariant temporal amplitude spectra."""
    prediction_fluctuation = prediction - torch.mean(
        prediction, dim=1, keepdim=True
    )
    target_fluctuation = target - torch.mean(target, dim=1, keepdim=True)
    prediction_spectrum = torch.abs(
        torch.fft.rfft(prediction_fluctuation, dim=1, norm="ortho")[:, 1:]
    )
    target_spectrum = torch.abs(
        torch.fft.rfft(target_fluctuation, dim=1, norm="ortho")[:, 1:]
    )
    prediction_flat = prediction_spectrum.flatten(start_dim=1)
    target_flat = target_spectrum.flatten(start_dim=1)
    denominator = torch.linalg.vector_norm(target_flat, dim=1).clamp_min(1e-8)
    numerator = torch.linalg.vector_norm(prediction_flat - target_flat, dim=1)
    return torch.mean(numerator / denominator)


def validation_metrics(
    model: nn.Module,
    normalizer: ChannelNormalizer,
    validation: dict[str, np.ndarray],
    batch_size: int,
    device: torch.device,
    scoring: Any,
) -> dict[str, Any]:
    model.eval()
    inputs = validation["input"]
    target = validation["target"]
    predictions: list[np.ndarray] = []

    synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        for begin in range(0, len(inputs), batch_size):
            model_input = torch.from_numpy(
                np.ascontiguousarray(inputs[begin : begin + batch_size])
            ).to(device)
            dummy_target = torch.zeros_like(model_input)
            encoded_input, _ = normalizer.encode(model_input, dummy_target)
            prediction = normalizer.decode_target(model(encoded_input))
            prediction[..., 2] = 0.0
            predictions.append(prediction.float().cpu().numpy())
    synchronize()
    elapsed = time.perf_counter() - started

    prediction_np = np.concatenate(predictions, axis=0).astype(np.float32)
    channels = scoring.measured_channels(target)
    rel_l2 = scoring.rel_l2_per_sample(prediction_np, target, channels)
    tke = scoring.tke_rel_l2_per_sample(prediction_np, target, channels)
    mvpe = scoring.mvpe_rel_l2_per_sample(prediction_np, target)
    sps, coverage = scoring.aggregate_sps(prediction_np, target, channels)
    mean_step_seconds = elapsed / (len(target) * target.shape[1])

    raw = {
        "rel_l2": float(np.mean(rel_l2)),
        "tke": float(np.mean(tke)),
        "mvpe": float(np.mean(mvpe)),
        "coverage": float(coverage),
        "sps": float(sps),
        "mean_step_seconds": float(mean_step_seconds),
    }
    scores = {
        "rel_l2_score": scoring.score_error(raw["rel_l2"]),
        "tke_score": scoring.score_error(raw["tke"]),
        "mvpe_score": scoring.score_error(raw["mvpe"]),
        "time_score": scoring.score_time(raw["mean_step_seconds"]),
        "sps_score": scoring.score_sps(raw["sps"]),
    }
    scores["physics_score"] = float(
        np.mean(
            [
                scores["rel_l2_score"],
                scores["tke_score"],
                scores["mvpe_score"],
            ]
        )
    )
    scores["final_score"] = float(
        np.mean(
            [
                scores["rel_l2_score"],
                scores["tke_score"],
                scores["mvpe_score"],
                scores["time_score"],
                scores["sps_score"],
            ]
        )
    )
    return {"raw": raw, "scores": scores, "elapsed_seconds": elapsed}


def print_metrics(label: str, result: dict[str, Any]) -> None:
    raw = result["raw"]
    scores = result["scores"]
    print(f"\n=== {label} ===")
    print(f"Rel-L2 error : {raw['rel_l2']:.6f}")
    print(f"TKE error    : {raw['tke']:.6f}")
    print(f"MVPE error   : {raw['mvpe']:.6f}")
    print(f"Coverage     : {raw['coverage']:.6f}")
    print(f"Physics score: {scores['physics_score']:.4f}")
    print(f"Final score  : {scores['final_score']:.4f}")


def load_validation(path: Path, max_samples: int) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as bundle:
        inputs = np.asarray(bundle["input"], dtype=np.float32)
        target = np.asarray(bundle["target"], dtype=np.float32)
    if max_samples > 0:
        inputs = inputs[:max_samples]
        target = target[:max_samples]
    if inputs.shape != target.shape or inputs.ndim != 5:
        raise ValueError(f"Unexpected validation shapes: {inputs.shape}/{target.shape}")
    return {"input": inputs, "target": target}


def main() -> None:
    args = parse_args()
    if args.no_save and args.save_final:
        raise ValueError("--no-save and --save-final cannot be used together")
    if args.save_final and args.save_final_head_only:
        raise ValueError("Choose either --save-final or --save-final-head-only")
    if args.eval_only and args.skip_validation:
        raise ValueError("--eval-only requires validation; omit --skip-validation")
    if not args.skip_validation and args.validation_dataset is None:
        raise ValueError("--validation-dataset is required unless --skip-validation is set")
    config = read_json(args.config)
    if args.seed is not None:
        config["seed"] = int(args.seed)
    if args.trainable is not None:
        config["trainable"] = args.trainable
    if args.tke_weight is not None:
        config["tke_weight"] = args.tke_weight
    if args.fluctuation_weight is not None:
        config["fluctuation_weight"] = args.fluctuation_weight
    if args.spectrum_weight is not None:
        config["spectrum_weight"] = args.spectrum_weight
    if args.validation_interval is not None:
        config["validation_interval"] = args.validation_interval
    config.setdefault("fluctuation_weight", 0.0)
    config.setdefault("spectrum_weight", 0.0)
    if any(
        float(config[key]) < 0
        for key in ("tke_weight", "fluctuation_weight", "spectrum_weight")
    ):
        raise ValueError("loss weights must be non-negative")
    config["loss"] = (
        "normalized_uv_mse"
        f" + {float(config['tke_weight']):g} * physical_tke_relative_l2"
        f" + {float(config['fluctuation_weight']):g}"
        " * physical_temporal_fluctuation_relative_l2"
        f" + {float(config['spectrum_weight']):g}"
        " * physical_temporal_amplitude_spectrum_relative_l2"
    )
    updates = int(args.updates if args.updates is not None else config["updates"])
    if updates < 1:
        raise ValueError("updates must be positive")
    if args.save_final_head_only:
        if str(config["trainable"]) != "head":
            raise ValueError("--save-final-head-only requires --trainable head")
        if not args.skip_validation:
            raise ValueError(
                "--save-final-head-only requires --skip-validation; nested soup "
                "heads must use a fixed budget without observing validation targets"
            )
        if not args.freeze_batchnorm:
            raise ValueError(
                "--save-final-head-only requires --freeze-batchnorm so the shared "
                "body and every BatchNorm buffer remain fixed"
            )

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
    dataset = FoldWindowDataset(args.train_index, args.data_root)
    batch_size = int(config["batch_size"])
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=len(dataset) >= batch_size,
        generator=torch.Generator().manual_seed(seed),
    )
    batches = endless(loader)
    validation = (
        None
        if args.skip_validation
        else load_validation(args.validation_dataset, args.max_val_samples)
    )
    normalizer = ChannelNormalizer(args.normalizer, device)

    model, checkpoint_meta = load_baseline(
        "fno",
        str(args.pretrained_checkpoint),
        device=str(device),
    )
    model = model.to(device)
    trainable = select_trainable_parameters(model, str(config["trainable"]))
    optimizer = torch.optim.Adam(
        trainable,
        lr=float(config["learning_rate"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=updates,
        eta_min=float(config["min_learning_rate"]),
    )

    gradient_accumulation = int(config["gradient_accumulation"])
    validation_interval = int(config["validation_interval"])
    if gradient_accumulation < 1 or validation_interval < 1:
        raise ValueError("gradient_accumulation and validation_interval must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        **config,
        "updates": updates,
        "device": str(device),
        "n_train_samples": len(dataset),
        "train_index": str(args.train_index),
        "train_index_sha256": file_sha256(args.train_index),
        "n_validation_samples": (
            0 if validation is None else len(validation["input"])
        ),
        "validation_dataset": (
            None if args.validation_dataset is None else str(args.validation_dataset)
        ),
        "validation_policy": (
            "skipped_fixed_budget" if args.skip_validation else "periodic_selection"
        ),
        "pretrained_checkpoint": str(args.pretrained_checkpoint),
        "pretrained_checkpoint_sha256": (
            file_sha256(args.pretrained_checkpoint)
            if args.save_final_head_only
            else None
        ),
        "pretrained_checkpoint_size_bytes": int(args.pretrained_checkpoint.stat().st_size),
        "checkpoint_meta": checkpoint_meta,
        "normalizer": normalizer.as_dict(),
        "freeze_batchnorm": args.freeze_batchnorm,
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )

    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in trainable)
    print(f"Device              : {device}")
    if device.type == "cuda":
        print(f"GPU                 : {torch.cuda.get_device_name(0)}")
    print(f"Training windows    : {len(dataset)}")
    print(
        "Validation samples  : "
        + ("skipped (fixed-budget training)" if validation is None else str(len(validation["input"])))
    )
    print(f"Total parameters    : {total_parameters:,}")
    print(f"Trainable parameters: {trainable_parameters:,}")
    print(f"Trainable mode      : {config['trainable']}")
    print(f"Batch/accumulation  : {batch_size}/{gradient_accumulation}")
    if args.freeze_batchnorm:
        print(f"Frozen BatchNorms   : {freeze_batchnorm_stats(model)}")

    history: list[dict[str, Any]] = []
    if validation is None:
        best_physics_score = None
        best_update = None
    else:
        initial = validation_metrics(
            model=model,
            normalizer=normalizer,
            validation=validation,
            batch_size=int(config["validation_batch_size"]),
            device=device,
            scoring=scoring,
        )
        print_metrics("PRETRAINED START", initial)
        history.append({"update": 0, "train_loss": None, "validation": initial})
        best_physics_score = initial["scores"]["physics_score"]
        best_update = 0

    if args.eval_only:
        run_summary = {
            "best_update": 0,
            "best_physics_score": best_physics_score,
            "elapsed_seconds": 0.0,
            "history": history,
        }
        (args.output_dir / "history.json").write_text(
            json.dumps(run_summary, indent=2), encoding="utf-8"
        )
        print("\nEvaluation-only run complete")
        return

    model.train()
    if args.freeze_batchnorm:
        freeze_batchnorm_stats(model)
    started = time.perf_counter()
    for update in range(1, updates + 1):
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        accumulated_mse = 0.0
        accumulated_tke = 0.0
        accumulated_fluctuation = 0.0
        accumulated_spectrum = 0.0

        for _ in range(gradient_accumulation):
            model_input, target = next(batches)
            model_input = model_input.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            encoded_input, encoded_target = normalizer.encode(model_input, target)
            prediction = model(encoded_input)
            mse = torch.mean((prediction[..., :2] - encoded_target[..., :2]) ** 2)
            tke_weight = float(config["tke_weight"])
            fluctuation_weight = float(config["fluctuation_weight"])
            spectrum_weight = float(config["spectrum_weight"])
            if tke_weight > 0 or fluctuation_weight > 0 or spectrum_weight > 0:
                physical_prediction = normalizer.decode_target(prediction)
            if tke_weight > 0:
                tke = relative_tke_loss(physical_prediction[..., :2], target[..., :2])
            else:
                tke = torch.zeros((), device=device)
            if fluctuation_weight > 0:
                fluctuation = relative_temporal_fluctuation_loss(
                    physical_prediction[..., :2], target[..., :2]
                )
            else:
                fluctuation = torch.zeros((), device=device)
            if spectrum_weight > 0:
                spectrum = relative_temporal_spectrum_loss(
                    physical_prediction[..., :2], target[..., :2]
                )
            else:
                spectrum = torch.zeros((), device=device)
            loss = (
                mse
                + tke_weight * tke
                + fluctuation_weight * fluctuation
                + spectrum_weight * spectrum
            )
            (loss / gradient_accumulation).backward()
            accumulated_loss += float(loss.detach())
            accumulated_mse += float(mse.detach())
            accumulated_tke += float(tke.detach())
            accumulated_fluctuation += float(fluctuation.detach())
            accumulated_spectrum += float(spectrum.detach())

        clip_grad_norm = float(config["clip_grad_norm"])
        if clip_grad_norm > 0:
            nn.utils.clip_grad_norm_(trainable, clip_grad_norm)
        optimizer.step()
        scheduler.step()
        train_loss = accumulated_loss / gradient_accumulation
        train_mse = accumulated_mse / gradient_accumulation
        train_tke = (
            accumulated_tke / gradient_accumulation
            if float(config["tke_weight"]) > 0
            else None
        )
        train_fluctuation = (
            accumulated_fluctuation / gradient_accumulation
            if float(config["fluctuation_weight"]) > 0
            else None
        )
        train_spectrum = (
            accumulated_spectrum / gradient_accumulation
            if float(config["spectrum_weight"]) > 0
            else None
        )

        should_validate = validation is not None and (
            update == 1 or update == updates or update % validation_interval == 0
        )
        train_tke_text = "-" if train_tke is None else f"{train_tke:.6f}"
        train_fluctuation_text = (
            "-" if train_fluctuation is None else f"{train_fluctuation:.6f}"
        )
        train_spectrum_text = (
            "-" if train_spectrum is None else f"{train_spectrum:.6f}"
        )
        if should_validate:
            result = validation_metrics(
                model=model,
                normalizer=normalizer,
                validation=validation,
                batch_size=int(config["validation_batch_size"]),
                device=device,
                scoring=scoring,
            )
            print(
                f"\nUpdate {update}/{updates} | loss={train_loss:.6f} "
                f"MSE={train_mse:.6f} TKE={train_tke_text} "
                f"FLUCT={train_fluctuation_text} SPEC={train_spectrum_text}"
            )
            print_metrics(f"VALIDATION UPDATE {update}", result)
            history.append(
                {
                    "update": update,
                    "train_loss": train_loss,
                    "train_mse": train_mse,
                    "train_tke": train_tke,
                    "train_fluctuation": train_fluctuation,
                    "train_spectrum": train_spectrum,
                    "validation": result,
                }
            )
            physics_score = result["scores"]["physics_score"]
            if best_physics_score is None or physics_score > best_physics_score:
                best_physics_score = physics_score
                best_update = update
                if not args.no_save:
                    checkpoint = {
                        "model_state_dict": model.state_dict(),
                        "iteration": update,
                        "best_iteration": update,
                        "best_val_loss": 100.0 - physics_score,
                        "normalizer": normalizer.as_dict(),
                        "config": run_config,
                        "validation": result,
                    }
                    torch.save(checkpoint, args.output_dir / "best.pth")
            model.train()
            if args.freeze_batchnorm:
                freeze_batchnorm_stats(model)

        if device.type == "cuda":
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            print(
                f"update={update:04d} loss={train_loss:.6f} mse={train_mse:.6f} "
                f"tke={train_tke_text} fluct={train_fluctuation_text} "
                f"spec={train_spectrum_text} "
                f"lr={scheduler.get_last_lr()[0]:.2e} peak_vram={peak_gb:.2f}GB"
            )
        else:
            print(
                f"update={update:04d} loss={train_loss:.6f} mse={train_mse:.6f} "
                f"tke={train_tke_text} fluct={train_fluctuation_text} "
                f"spec={train_spectrum_text} "
                f"lr={scheduler.get_last_lr()[0]:.2e}"
            )

    elapsed = time.perf_counter() - started
    if args.save_final_head_only:
        if any(
            module.training
            for module in model.modules()
            if isinstance(module, nn.modules.batchnorm._BatchNorm)
        ):
            raise RuntimeError("A BatchNorm module left eval mode during frozen-head fit")
        final_head = {
            "head_state_dict": head_state_dict(model),
            "base_checkpoint": str(args.pretrained_checkpoint),
            "seed": seed,
            "iteration": updates,
            "final_iteration": updates,
            "normalizer": normalizer.as_dict(),
            "config": run_config,
            "training_contract": {
                "trainable_parameter_prefixes": list(HEAD_PREFIXES),
                "shared_body_frozen": True,
                "batchnorm_statistics_frozen": True,
                "validation_targets_observed": False,
                "selection": "fixed update budget; no validation loaded",
            },
        }
        torch.save(final_head, args.output_dir / "final_head.pth")
    if args.save_final:
        final_checkpoint = {
            "model_state_dict": model.state_dict(),
            "iteration": updates,
            "final_iteration": updates,
            "normalizer": normalizer.as_dict(),
            "config": run_config,
            "selection": "fixed update budget; validation not used for selection",
        }
        torch.save(final_checkpoint, args.output_dir / "final.pth")
    run_summary = {
        "best_update": best_update,
        "best_physics_score": best_physics_score,
        "elapsed_seconds": elapsed,
        "history": history,
    }
    (args.output_dir / "history.json").write_text(
        json.dumps(run_summary, indent=2), encoding="utf-8"
    )
    print("\nTraining complete")
    print(f"Best update       : {best_update}")
    if best_physics_score is None:
        print("Best physics score: not computed (--skip-validation)")
    else:
        print(f"Best physics score: {best_physics_score:.4f}")
    print(f"Elapsed seconds   : {elapsed:.2f}")
    if args.no_save:
        print("Checkpoint save   : disabled (--no-save)")
    else:
        print(f"Best checkpoint   : {(args.output_dir / 'best.pth').resolve()}")
    if args.save_final:
        print(f"Final checkpoint  : {(args.output_dir / 'final.pth').resolve()}")
    if args.save_final_head_only:
        print(f"Final head        : {(args.output_dir / 'final_head.pth').resolve()}")


if __name__ == "__main__":
    main()
