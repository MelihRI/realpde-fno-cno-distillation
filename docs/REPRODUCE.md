# Reproducing the final submission

These are the commands that produced E16, taken from the saved run configurations. Every run uses frozen BatchNorm, AdamW (betas 0.9 / 0.95), L2-SP towards the starting weights (3e-4), linear warmup then cosine, EMA 0.999, and the official relative L2 in physical units as the loss.

Paths below assume `python scripts/setup_data.py` has run. The common arguments are:

```bash
COMMON="--train-index artifacts/training/dense_compliant81_v1/train_index_dense.json \
  --data-root artifacts/training/all_real/real_uv \
  --normalizer training/normalizers/official_full_real.json \
  --validation-dataset artifacts/validation/dense_compliant81_v1/diag.npz \
  --kit-dir realpde_t1_starting_kit_v9/realpde_t1_starting_kit_v9 \
  --freeze-batchnorm"
```

## 1. Fine-tune the FNO with the metric as the loss

The objective is relative L2 plus 0.01 x a temporal amplitude-spectrum term. This run used a rented RTX 4090 (~50 minutes). The checkpoint used is `best_point.pth`, which is the last update here.

```bash
python training/train_fno_v2.py --config training/configs/A7_rel_spec001.json $COMMON \
  --pretrained-checkpoint baseline_checkpoints/sim_real_ft/sim_real_fno.pth \
  --window-budget 224000 --batch-size 16 --validation-interval 1000 --output-dir runs/a7
```

## 2. WiSE-FT

```bash
python training/wise_ft.py --pretrained baseline_checkpoints/sim_real_ft/sim_real_fno.pth \
  --finetuned runs/a7/best_point.pth --alpha 0.75 --output runs/fno_wise.pth
```

## 3. Boost the CNO as the FNO's partner

The loss is taken on `0.75 * FNO + 0.25 * CNO` with the FNO frozen. This run took ~2 hours on an RTX 4060 laptop GPU.

```bash
python training/train_fno_v2.py --config training/configs/D1_distill_blend.json $COMMON \
  --pretrained-checkpoint baseline_checkpoints/sim_real_ft/sim_real_cno.pth \
  --boost-partner runs/fno_wise.pth --boost-weight 0.25 \
  --learning-rate 3e-5 --window-budget 32000 --validation-interval 500 --output-dir runs/boost
python training/extract_boosted_cno.py --blend runs/boost/best_rel.pth --output runs/cno_boosted.pth
```

## 4. Distil the blend into the FNO

Five rounds, each 48,000 windows (~80 minutes on the laptop GPU). Each round starts from the previous round's `best_rel.pth`. The teacher is always the WiSE FNO from step 2 plus a CNO at weight 0.25. The first three rounds used the organizers' CNO and the last two the boosted one:

```bash
D="python training/train_fno_v2.py --config training/configs/D1_distill_blend.json $COMMON --teacher-fno runs/fno_wise.pth --teacher-cno-weight 0.25"
$D --pretrained-checkpoint runs/fno_wise.pth         --teacher-cno baseline_checkpoints/sim_real_ft/sim_real_cno.pth                     --output-dir runs/d1
$D --pretrained-checkpoint runs/d1/best_rel.pth      --teacher-cno baseline_checkpoints/sim_real_ft/sim_real_cno.pth --mixup-prob 0.5    --output-dir runs/d3
$D --pretrained-checkpoint runs/d3/best_rel.pth      --teacher-cno baseline_checkpoints/sim_real_ft/sim_real_cno.pth --mixup-prob 0.5 --seed 3407 --output-dir runs/d4
$D --pretrained-checkpoint runs/d4/best_rel.pth      --teacher-cno runs/cno_boosted.pth --mixup-prob 0.5                                --output-dir runs/d5
$D --pretrained-checkpoint runs/d5/best_rel.pth      --teacher-cno runs/cno_boosted.pth --mixup-prob 0.5 --seed 7919                    --output-dir runs/d6
```

(The run names follow the research log; d2 was a discarded variant with a heavier teacher.)

## 5. Build the submission

Complete `submission/` with the kit files first (`python scripts/assemble_submission.py`). Then:

```bash
python validation/build_phase_e_candidate.py --checkpoint runs/d6/best_rel.pth --name final \
  --m-grid 1.02 1.04 1.06 1.08 1.10
```

This packs the student to fp16 and copies `submission/` as the base tree. It then:
- sweeps the global fluctuation scale on CAL-243,
- refits the probe regression and per-x energy interpolation with an alignment parity check,
- refits the interval cap from the tree's own output,
- scores the result on CAL-243 and DIAG.

The output tree is `submission_fno_full_v2_final/`.

The shipped E16 was produced in two steps. The student was first built on an earlier base tree. The last-input anchor (u: 0.036 -> 0.0) and the interval-centre shift (u: 0.475 -> 0.4) were then changed and the refits repeated. Building from `submission/`, which already carries those constants, is the one-step equivalent.

## Checking a build

```bash
python training/test_train_fno_v2.py
python validation/audit_submission_archive.py --archive submission.zip --source-dir submission \
  --extract-dir runs/extract --output runs/archive_audit.json
python validation/check_submission_cold_start.py --dataset artifacts/validation/dense_compliant81_v1/diag.npz \
  --submission-dir runs/extract --output runs/cold_start.json
```
