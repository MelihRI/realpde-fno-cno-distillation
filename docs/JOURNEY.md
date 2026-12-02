# The journey: sixty days of RealPDE Track 1

This is the story behind the code: what was tried between 29 July and 27 September 2026, what failed, and what finally moved the score. The technical detail is in [`writeup_tr.md`](writeup_tr.md) (Turkish) and [`fno_cno_distillation_en.md`](fno_cno_distillation_en.md).

I am a naval architect and entered alone, with one laptop GPU (RTX 4060, 8 GB) and, for a short stretch near the end, a rented RTX 4090. I worked with two AI coding agents: **OpenAI's Codex** from 30 July to 16 September and **Anthropic's Claude Code** from 19 September to the end.

## Official results

| date | version | what changed | final | agent |
|---|---|---|---|---|
| early Aug | v12 | first post-processing chain (old hidden set, later invalidated) | 82.603 | Codex |
| Aug | two packages | a folder was missing from the zip | 0 | Codex |
| 12 Aug | v17 | mature post-processing chain + fine-tuned head; first valid score on the rebuilt hidden set | 78.867 | Codex |
| 24 Aug | v18 | soup of three fine-tuned heads | 78.911 | Codex |
| 20-21 Sep | two probes | interval width only, to learn about the hidden set | 78.842 / 78.136 | Claude Code |
| 24 Sep | v21 | one channel-alignment constant corrected | 79.003 | Claude Code |
| 25 Sep | E6 | full fine-tune with the metric as the loss, WiSE-FT | 79.113 | Claude Code |
| 26 Sep | E7gk | float16 outputs, interval width tuned for the hidden set | 79.242 | Claude Code |
| **27 Sep** | **E16** | **FNO distilled from an FNO + boosted-CNO blend** | **79.406** | Claude Code |

Final standing on the Main Development leaderboard: **82nd of 181**. The top-10 cut was 81.885, so the entry did not reach the Final Decision phase.

## Act 1: learning the game (29 July - 4 August)

The organizers release three pretrained neural operators. The FNO was the most accurate and the fastest, so everything was built around it. Full training broke at the first step, because BatchNorm statistics drifted at batch size 1. With BatchNorm frozen, only the output head was trained: 8,707 parameters out of 50 million. Full training was not seriously tried again until late September.

Most of the effort went into a post-processing chain: rescaling damped fluctuations, shifting a velocity channel in time, a small regression at the scored probe points, and simple uncertainty intervals. **That chain, built in the Codex weeks, still runs inside the final submission.** An FNO + CNO blend was also tried. Judged by an equally weighted average of the sub-scores it looked useless, and it was dropped.

On 5 August the organizers rebuilt the hidden test set, and every earlier score became invalid.

## Act 2: rigor (5 - 24 August)

Two submissions scored zero because of a missing folder. After that, every package was unzipped, hashed and started cold before upload. Codex found that a new starting kit had changed the scoring, and it recovered the unpublished final-score formula from public leaderboard rows. The organizers never confirmed the formula, but it has matched every official result since.

Ideas were tested with nested cross-validation over held-out Reynolds numbers and angles of attack, 150 trainings per family. The machinery was careful. The gain it measured for the winning head soup was about 0.02.

## Act 3: the long plateau (24 August - 16 September)

More nested runs and small adapters followed, and the score did not move. Rigor was not the same as progress: everything still happened inside the framing of the first week.

## Act 4: questioning the frame (19 - 22 September)

Work moved to Claude Code. The first two days continued in the old frame, and one step made things worse: a robustness veto that Codex had built for uncertainty intervals was extended to point predictions. Two candidates failed it before anyone looked at its data, which sat 7 to 18 standard deviations away from the real measurements.

Two plain questions changed the direction:

- *What does the competition actually reward?* Taking the metric apart showed that one point of overall accuracy is worth about four times one point of turbulent kinetic energy. The earlier method families had mostly improved the latter.
- *Why have we never properly fine-tuned the model?* We had not. All-parameter training added up to 22 minutes, against 19.5 hours for the head. The 8 GB limit was the stated reason, yet full fine-tuning needed about 2 GB. The loss was also wrong: 80% of its gradient went to the channel that carries 10% of the scored error.

## Act 5: the last six days (22 - 27 September)

Aligning the loss with the metric was about 50 times more effective than the old loss. Dense real data multiplied the gain, adding simulation data hurt, and averaging the fine-tuned and original weights (WiSE-FT) beat the fine-tuned model itself. That became E6.

Claude Code was also wrong several times: it overestimated a training cost by about 50 times, declared accuracy "saturated" on thin evidence, and twice proposed stopping. The two largest steps came after I pushed back:

- **E7gk.** The organizers' FAQ says the timed region includes moving the returned arrays. Returning float16 and re-reading the two old interval probes gained +0.130.
- **E16.** The CNO was clearly worse on its own but made *different* mistakes. It was retrained as the frozen FNO's partner, and the blend was distilled back into a single FNO. This gained +0.164, the largest step of the competition.

Five further experiments after the best student did not beat it.

## What I take away

1. The training objective should be the metric you are scored on.
2. Take the metric apart before optimizing it.
3. Look for models that make different errors, not only for better ones. If the ensemble is too expensive to ship, distill it.
4. Measure assumptions about constraints. "8 GB is not enough" was never measured.
5. When the reason for a decision disappears, reopen the decision.
6. Never set an absolute threshold. Measure the incumbent first and compare with it.
7. Read the organizers' pages and FAQ on the first day, and test the package in the real environment.
8. Agents work carefully inside the frame they are given. Questioning the frame stayed my job.
