# A Weaker Model Made Our Best Model Better

*Boosting and distilling a CNO into an FNO in the NeurIPS 2026 RealPDE competition*

---

On the last day of the competition, a single submission moved our score from 79.24 to 79.41. It was the largest step we took in eight weeks. It came from a model that, on its own, was clearly worse than the one we were shipping.

This post is about that idea. It is not specific to fluid dynamics. It applies whenever you have one strong model you can afford to deploy and a weaker one you can't.

## The setup

The task in Track 1 of RealPDE is short-term forecasting of real turbulent flow. You see twenty frames of measured velocity fields around an airfoil and predict the next twenty. The score rewards accuracy most, but it also rewards fast inference and well-calibrated uncertainty intervals. Two constraints matter here. The submission has a hard size limit, and runtime is part of the score.

The organizers provided three pretrained neural operators: an FNO, a CNO and a Transolver. The FNO was the most accurate and by far the fastest. We built everything on it and fine-tuned it with a loss aligned to the competition metric. By the final week the gains from that line of work were getting small.

## The observation

We asked a simple question: if we average the predictions of the models we have, how much does the error drop?

For our FNO variants, the answer was almost nothing. Different seeds, different losses, different training lengths all converged to essentially the same function. Averaging them was averaging copies.

The CNO was different. Alone, it was roughly 13% worse than our FNO. Yet blending in a quarter of its prediction cut the FNO's error by a few percent. The gain held on the pools we used for model selection. It also held on Reynolds-number regimes we had held out of training entirely.

We had tried this blend months earlier and dropped it. At the time we judged it with a metric that weighted all sub-scores equally, and the blend looked useless. Measured against the real leaderboard weighting, it was the most promising lead we had.

## The constraint

We could not ship the blend. The CNO is small on disk but computationally heavy: a 3D convolutional U-Net doing roughly a hundred times the arithmetic of the FNO. Because runtime is scored, running both models at inference would have given back most of what the blend gained.

So the goal became: get what the blend knows into a single FNO.

## The approach

We did it in two stages.

**1. Boost the teacher.** The organizers' CNO was trained to be good on its own. We didn't need that; we needed it to be good next to the FNO. So we froze the FNO and retrained the CNO on the error of the blend, not on its own error. The CNO learned to correct the FNO's mistakes rather than to repeat what the FNO already got right. After two rounds, the blend's improvement over the FNO roughly doubled. It held up on data never used for selection, and the blend's turbulent kinetic energy (TKE) score, which had dropped with the original CNO, now rose.

**2. Distill into the FNO.** We then trained the FNO to match the blend's predictions instead of the ground truth. The teacher was computed on the fly, so nothing had to be precomputed or stored. Following the "patient and consistent teacher" line of work in knowledge distillation, half of each training batch used mixup inputs. Two measured windows were interpolated, and the teacher labeled points between real samples. That taught the student the teacher's function in a neighbourhood of the data, not only at the training points. It stays within the competition's rules: no new data is generated, existing samples are only transformed.

Throughout, the loss was the competition metric itself, and we judged every round on data held out from training by entire flow regimes.

## What it gave

The student recovered about a third of the teacher's improvement. That sounds modest. But it is a third of a gain that previously required running two models, now delivered by one model with exactly the same size and runtime as before.

On the hidden test set the result beat our own forecast. The gain was nearly twice what our local validation predicted. A plausible reason: the hidden set is harder than any of our local pools, and the knowledge an ensemble adds tends to matter most on hard inputs. Better accuracy also lifted the uncertainty-interval score, which in this competition is capped by how accurate the point prediction is.

## Where it stopped

After a few rounds the student saturated. The teacher kept improving, but further rounds only helped on the selection pool and slightly hurt on unseen regimes. We tried the obvious levers and none of them moved the held-out result:
- a heavier teacher weight on the CNO
- difficulty-weighted distillation
- amplitude augmentation to mimic unseen Reynolds numbers
- a final fine-tune on ground truth
- a single long run from scratch
- a small CNO corrector cheap enough to ship

The student imitated the teacher well on training data. The remaining gap was generalization, not capacity. Only part of what the teacher knew transferred beyond the training distribution.

## Takeaways

- **Compare how models err, not only how accurate they are.** Variants of the same architecture are often the same function. A weaker model with a different inductive bias can be the most valuable one you have.
- **If an ensemble is too expensive to deploy, use it as a teacher.** The teacher's inference cost doesn't matter; only the student ships.
- **Retrain the weaker model as a partner, not as a standalone model.** Freeze the strong model and optimize the blend. That is what doubled the teacher's gain.
- **Distill with the metric you are scored on, and on inputs between your samples.**
- **Judge each round on data that differs in distribution from your selection pool.** When the selection pool improves and the held-out pool doesn't, the student has saturated.

---

*I competed solo. The boosting and distillation ran on a single laptop GPU; the FNO fine-tune they start from used a rented RTX 4090. I did this part of the work together with Anthropic's Claude Code; the post-processing chain around the model was built earlier, with OpenAI's Codex. Thanks to the AI4Science group at Westlake University for organizing the competition and releasing the data.*
