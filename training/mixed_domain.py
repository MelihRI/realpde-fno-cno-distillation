#!/usr/bin/env python3
"""Joint real + simulation training with per-domain normalization.

Phase B of the full fine-tune programme.  The simulation set is 100,000
timesteps this project has never trained on, but it cannot simply be
concatenated with the real PIV data, because the two domains are at different
amplitudes *and* different anisotropies:

    channel   real mean / std        sim mean / std        ratio of stds
    u         0.1550 / 0.09681       0.8586 / 0.44390      4.59x
    v        -0.0005 / 0.01596      -0.0050 / 0.21475     13.46x

    std_u/std_v   real 6.07     sim 2.07

So a single normalizer cannot serve both: fitted on real it leaves simulation
fields 7-18 sigma out of range (the mistake the temporal12 veto made), and
fitted on the union it distorts both.  Each domain is therefore encoded with its
own statistics, and the model sees one distribution in normalized space.

The objective needs no domain handling: `relative_l2_physical` is a per-window
ratio, so it is scale-invariant and a simulation window's value is directly
comparable to a real window's.

One correction that is easy to miss.  `artifacts/training/sim_normalizer.json`
carries real statistics for the pressure channel (mean 1.0159, std 12.5629)
because simulation observes p.  The cached memmaps store u/v only and synthesise
p = 0, exactly as the real pipeline does, so applying those p statistics would
encode p as -0.081 for simulation against 0.0 for real -- an artificial domain
signal in a channel that is never scored.  `derive_uv_only_normalizer` forces p
to mean 0 / std 1, matching `official_full_real.json`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

from train_fno_fold import FoldWindowDataset, read_json

REAL, SIM = 0, 1
DOMAIN_NAMES = ("real", "simulation")


def derive_uv_only_normalizer(source: Path, destination: Path) -> dict[str, Any]:
    """Copy a normalizer with the unscored pressure channel forced to (0, 1)."""
    stats = read_json(source)
    derived = {
        "schema_version": 1,
        "source": f"{source.name}; pressure forced to mean 0 / std 1 for the u/v-only pipeline",
        "derived_from": str(source),
    }
    for key in ("mean_input", "mean_target"):
        derived[key] = [float(stats[key][0]), float(stats[key][1]), 0.0]
    for key in ("std_input", "std_target"):
        derived[key] = [float(stats[key][0]), float(stats[key][1]), 1.0]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(derived, indent=2) + "\n", encoding="utf-8")
    return derived


class TaggedDataset(Dataset):
    """A FoldWindowDataset that also reports which domain a window came from."""

    def __init__(self, index_path: Path, data_root: Path, domain: int):
        self.inner = FoldWindowDataset(index_path, data_root)
        self.domain = int(domain)

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, index: int):
        model_input, target = self.inner[index]
        return model_input, target, self.domain


class DomainNormalizer:
    """Per-sample encode/decode driven by a domain tag."""

    def __init__(self, stats_paths: dict[int, Path], device: torch.device):
        ordered = [stats_paths[domain] for domain in sorted(stats_paths)]
        tensors: dict[str, list[list[float]]] = {
            key: [] for key in ("mean_input", "std_input", "mean_target", "std_target")
        }
        for path in ordered:
            stats = read_json(path)
            for key in tensors:
                tensors[key].append([float(value) for value in stats[key]])
        self._stats = {
            key: torch.tensor(value, dtype=torch.float32, device=device)
            for key, value in tensors.items()
        }
        self.paths = {domain: str(path) for domain, path in stats_paths.items()}

    def _broadcast(self, key: str, tags: torch.Tensor, ndim: int) -> torch.Tensor:
        selected = self._stats[key][tags]
        return selected.reshape(selected.shape[0], *([1] * (ndim - 2)), selected.shape[-1])

    def encode(
        self, model_input: torch.Tensor, target: torch.Tensor, tags: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ndim = model_input.ndim
        return (
            (model_input - self._broadcast("mean_input", tags, ndim))
            / self._broadcast("std_input", tags, ndim),
            (target - self._broadcast("mean_target", tags, ndim))
            / self._broadcast("std_target", tags, ndim),
        )

    def decode_target(self, prediction: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        ndim = prediction.ndim
        return prediction * self._broadcast("std_target", tags, ndim) + self._broadcast(
            "mean_target", tags, ndim
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "per_domain": {
                DOMAIN_NAMES[domain]: {
                    key: self._stats[key][domain].tolist() for key in self._stats
                }
                for domain in range(self._stats["mean_input"].shape[0])
            },
            "sources": {DOMAIN_NAMES[d]: p for d, p in self.paths.items()},
        }


def build_mixed_loader(
    real_index: Path,
    real_root: Path,
    sim_index: Path | None,
    sim_root: Path | None,
    sim_ratio: float,
    batch_size: int,
    seed: int,
    pin_memory: bool,
) -> tuple[DataLoader, dict[str, Any]]:
    """Real and simulation windows drawn at a fixed expected ratio.

    ``sim_ratio`` is simulation windows per real window: 0 is real only, 1.0 is
    an even mix, 3.0 draws three simulation windows for every real one.  Weighted
    sampling with replacement is used rather than concatenation, so the ratio is
    exact in expectation regardless of how the two pool sizes differ (14,400 real
    against up to 96,100 simulation).
    """
    real = TaggedDataset(real_index, real_root, REAL)
    if sim_ratio <= 0 or sim_index is None:
        loader = DataLoader(
            real,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=pin_memory,
            drop_last=len(real) >= batch_size,
            generator=torch.Generator().manual_seed(seed),
        )
        return loader, {"real_windows": len(real), "sim_windows": 0, "sim_ratio": 0.0}

    if sim_root is None:
        raise ValueError("--sim-data-root is required when --sim-ratio > 0")
    simulation = TaggedDataset(sim_index, sim_root, SIM)
    real_share = 1.0 / (1.0 + sim_ratio)
    sim_share = sim_ratio / (1.0 + sim_ratio)
    weights = torch.cat(
        [
            torch.full((len(real),), real_share / len(real), dtype=torch.double),
            torch.full((len(simulation),), sim_share / len(simulation), dtype=torch.double),
        ]
    )
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        weights, num_samples=len(real) + len(simulation), replacement=True, generator=generator
    )
    loader = DataLoader(
        ConcatDataset([real, simulation]),
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=pin_memory,
        drop_last=True,
    )
    return loader, {
        "real_windows": len(real),
        "sim_windows": len(simulation),
        "sim_ratio": float(sim_ratio),
        "expected_real_fraction": real_share,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Derive the u/v-only simulation normalizer")
    parser.add_argument("--source", type=Path,
                        default=Path("artifacts/training/sim_normalizer.json"))
    parser.add_argument("--destination", type=Path,
                        default=Path("training/normalizers/sim_uv_only.json"))
    args = parser.parse_args()
    derived = derive_uv_only_normalizer(args.source, args.destination)
    print(json.dumps(derived, indent=2))
