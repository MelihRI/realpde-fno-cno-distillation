# Distilling a boosted FNO + CNO ensemble into a single FNO

Code for my solo entry to **Track 1 (Sim2Real) of the NeurIPS 2026 RealPDE competition**: forecasting 20 frames of real, PIV-measured turbulent flow around a NACA 4418 airfoil from the previous 20.

**Final result: 79.41 (Main Development leaderboard, 82nd of 181).**

The largest single gain came from a model that was worse on its own. The organizers' CNO was about 13% less accurate than our fine-tuned FNO. Yet it made *different* errors, and blending a quarter of it in cut the FNO's error. The CNO is far too expensive to ship next to the FNO, so we:

1. **retrained the CNO as a partner of the frozen FNO**, optimizing the blend rather than the CNO itself, which roughly doubled the blend's gain, and
2. **distilled the blend into the FNO**, with the teacher computed on the fly and half of every batch built from mixup inputs (function matching).

The shipped model has exactly the size and runtime of the original FNO. The write-up is in [`docs/fno_cno_distillation_en.md`](docs/fno_cno_distillation_en.md). A longer account of the whole project, in Turkish, is in [`docs/writeup_tr.md`](docs/writeup_tr.md).

## Official submissions

| submission | what changed | final score |
|---|---|---|
| v17 | post-processing chain + fine-tuned head | 78.867 |
| v21 | channel alignment corrected | 79.003 |
| E6 | full fine-tune with the metric as the loss, WiSE-FT | 79.113 |
| E7gk | float16 outputs, device-side intervals, interval width tuned for the hidden set | 79.242 |
| **E16** | **FNO distilled from the FNO + boosted-CNO blend; post-processing refit** | **79.406** |

## Setup

1. Python 3.10 or newer and `pip install -r requirements.txt`. The submission was verified in the competition's PyTorch 2.2.2 image; training was run with PyTorch 2.7 and 2.8.
2. Download the **official starting kit v9** from the competition's Files tab. It is not redistributed here. Place it so that `realpde_t1_starting_kit_v9/realpde_t1_starting_kit_v9/scoring.py` exists.
3. Build the data:

   ```bash
   python scripts/setup_data.py
   ```

   This downloads the release from Hugging Face (`AI4Science-WestlakeU/RealPDE-Competition-Data`), converts the 81 usable real trajectories and builds five disjoint window pools with a 10-frame guard:

   | pool | windows | role |
   |---|---|---|
   | DENSE | 14,400 | training |
   | DIAG | 198 | model selection |
   | GROUP-GATE | 154 | three Reynolds groups held out of training |
   | CAL-243 | 243 | post-processing calibration |
   | EVAL-242 | 242 | one-off confirmation |

   It reproduces the competition-time partition exactly and stops if the counts differ.

## Running the final model

`submission/` holds the inference code and fitted parameters of E16. It needs the kit's `load_baseline.py`, `rpde_baselines/` and `_vendor/`, plus a packed FNO checkpoint:

```bash
python scripts/assemble_submission.py --tree submission --checkpoint path/to/model_fp16.pth
python validation/evaluate_submission.py --dataset artifacts/validation/dense_compliant81_v1/diag.npz \
    --submission-dir submission --kit-dir realpde_t1_starting_kit_v9/realpde_t1_starting_kit_v9 \
    --output-dir runs/eval_diag
python validation/package_submission.py --source-dir submission --output submission.zip
```

Trained weights are not stored in git (the FNO is 201 MB in fp16). [`docs/REPRODUCE.md`](docs/REPRODUCE.md) gives the full command sequence to train them.

## Repository layout

```
training/      trainer (metric-aligned loss, L2-SP, EMA, boosting, distillation), data preparation, WiSE-FT
validation/    post-processing refit and packaging pipeline, local evaluator, archive audit
submission/    inference code and fitted parameters of the final submission
scripts/       data setup and submission assembly
analysis/      one-off analyses behind the write-ups (see analysis/README.md)
data_manifests/ small JSON manifests that fix the data partition
docs/          write-ups and the reproduction guide
```

The main entry points:

- `training/train_fno_v2.py`: the trainer. `--boost-partner` trains a CNO next to a frozen FNO. `--teacher-cno` distils the FNO + CNO blend into an FNO. `--mixup-prob` enables function matching.
- `validation/build_phase_e_candidate.py`: packs a checkpoint, sweeps the fluctuation scale, refits the probe regression, per-x energy interpolation and interval cap, and scores the result.
- `training/test_train_fno_v2.py`: invariants. It checks that the loss matches the official scorer to 1e-15 and that the data pools are disjoint.

## Acknowledgments

Thanks to the AI4Science group at Westlake University for organizing the competition and releasing the data and baselines. I did this work together with Anthropic's Claude Code.

## License

MIT, see [LICENSE](LICENSE). The competition data, the starting kit and the organizers' baseline checkpoints are not part of this repository and remain under their own terms.
