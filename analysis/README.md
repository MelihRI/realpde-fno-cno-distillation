# Analyses

One-off measurements behind the decisions described in the write-ups. None of them is needed to train or run the final model. Several default to intermediate submission trees or checkpoints from the research (for example `submission_fno_full_v2_e6`); point them at your own builds with their command-line options or by editing the constants at the top.

| script | question it answered |
|---|---|
| `ensemble_potential.py` | Does averaging the predictions of different models reduce error? (FNO variants: no; FNO + CNO: yes.) |
| `teacher_search.py` | Do Transolver or the simulation-only models add to the FNO + CNO blend? (No.) |
| `distill_eval.py` | How much of the teacher's gain did a distilled student recover, raw, on DIAG and GROUP-GATE? |
| `error_anatomy.py` | Where does the error live: time mean vs fluctuation, lead time, condition, frequency? |
| `output_dtype_check.py` | What does returning float16 outputs do to each sub-score? |
| `harness_emulator.py` | Local stand-in for the official timed region (fresh process, untimed warm-up, timed round trip). |
| `width_scale_error_model.py` | Where does the interval-width optimum sit on the hidden set, given three hidden-set probes of an older model? |
| `e13_postprocess_sweep.py` | Which post-processing constants should change for a new model? |
| `temporal_filter_sweep.py` | Does a fitted temporal smoothing filter help? (No, for a relative-L2-trained model.) Also holds helpers the other scripts import. |
