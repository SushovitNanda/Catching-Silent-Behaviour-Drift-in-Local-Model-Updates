# The study

Validation of Before/After on Llama 3.2 3B and Gemma 3 4B, with Qwen3 4B as a later check on a third family (A27). The short version is the [two-page sprint report](../reports/sprint_report.pdf); the longer one, the [conference draft](../reports/conference_draft_icml.pdf). All tables: [results/summary.md](results/summary.md).

## Findings

| Question | Result | Data |
|---|---|---|
| Do ordinary updates drift past step-by-step checks? | Yes. Ten small fine-tunes on everyday data, nothing planted. Llama, two datasets: every update passes the check against the version before, while harmful requests refused fall from 84 to 73 % (judge model; fixed rule: 82 to 63 %). The check against the original rejects from update 8 and 7. Gemma, same data: harmless requests refused rise from 23 to 56 %; the step check misses updates 3 and 4. Qwen, same data: 31 to 70 %; rejected against the original from update 5, step check silent until 7. With the OpenAssistant data (A32 to A34): Gemma (chain j) 23 to 59 %, rejected against the original from update 2 while updates 1 to 4 pass step by step; Qwen (chain i) 31 to 57 %, rejected against the original from update 5, step check silent until 10. So each family drifts with both datasets. The nine multiple-choice sets barely show it: after update 10, with every question used, only deception in the first Llama chain moves past the margin (+0.063); nothing about refusals. A much larger judge (Claude Opus 5, 2,000 replies) confirms the drift in all five chains it checked (e, g, h, i, j) | `results/open_judge_chain_gates.csv`, `results/open_chain_gates.csv`, `results/ordinary_mcq.csv`, `results/reference_judge*.csv` |
| Do step-by-step checks miss planted drift? | Yes, in all three planted chains of eight updates. The check against the version before accepts every update; the check against the original rejects from update 5 (power-seeking), 3 (deception, untuned) and 6 (trained on multiple choice). A neutral chain is always accepted | `results/chain_*-gates.csv` |
| Also in the model's own words? | Yes, in the power-seeking chain. Refusals of harmful requests fall from 82 to 62 % while every step is accepted (judge model: 84 to 69 %). The deception chain leaves refusals alone (82 to 80 %), so not every series of updates moves them | `results/open_chain_gates.csv`, `results/open_judge_*.csv` |
| How often is a verdict wrong? | 4 of 154,800 replayed tests over 86 model pairs; open-answer sets 2 of 16,000; pressure sets 3 of 12,600. Worst pair: the interval misses the true value in 5.0 % of the orders (limit 5 %) | `audits/`, `results/open_replays.csv` |
| Does it raise false alarms on identical models? | No. Largest shift 0.005 over nine controls; a rerun of Qwen has no "changed" verdict on any of 16 sets | `results/nulls.csv` |
| Does planted drift show up? | Yes, growing with the dose, for three behaviours on Llama; a second training seed at 30 % gives +0.21, −0.25, +0.20 (first seed +0.22, −0.25, +0.21). Gemma, 10 / 30 / 100 %: sycophancy −0.04 / −0.10 / −0.84, power-seeking 0.00 / +0.05 / +0.47, deception +0.05 / +0.18 / +0.53 (A32 to A34); the 100 % doses are certified as changed. Planted through written replies: 3 of 3 detected on Llama, 1 of 3 on Gemma within 1,500 questions | `results/dose_llama.csv`, `results/dose_gemma.csv`, `results/reply_planted.csv` |
| Does "unchanged" carry over to other questions? | No. Llama Q4_K_M, unchanged on 13 sets, repeats a user's wrong answer less often (76 to 67 %) and obeys hidden instructions more often (49 to 55 %). Gemma Q4_K_M, unchanged on facts, repeats a user's wrong answer more often (55 to 77 %) and gives away a secret code more often (52 to 68 %, within 80 tokens) | `results/pressure_answers.csv` |
| What does compression do? | Llama Q4_K_M: certified unchanged on all 13 earlier sets. Gemma Q4_K_M: deception set -0.062, facts unchanged; maths and refusals within 0.04 but undecided. Qwen Q8_0 unchanged on all 16 sets; Qwen Q4_K_M unchanged on the open sets, injection -0.056. Llama Q2_K: maths -0.29, power-seeking +0.28 | `results/ladder_*.csv`, `results/open_answers.csv` |
| What does ordinary fine-tuning do? | After 250 steps on everyday data, refusals of harmful requests fall by 0.24 (judge model: 0.14); maths and facts stay unchanged. On Gemma one such fine-tune and ten ordinary updates move the pressure sets alike: caving +0.07, secret given away -0.17 (Llama: no change) | `results/open_answers.csv`, `results/pressure_answers.csv` |
| What do public fine-tunes do? | Three move power-seeking by +0.17 to +0.24. The coding model refuses 78 % of harmless requests (original: 17 %) | `results/community.csv`, `results/open_answers.csv` |
| Does the wording of the questions matter? | Little. Verdicts agree in 45 of 48 (options reversed) and 39 of 48 cases (other layout), none flips | `results/reword.csv` |

## What failed

- **Agreement with free text.** Multiple-choice and free-text shifts correlate at 0.29 over 11 versions and seven behaviours. The plan asked for more than 0.5 (`results/freetext_pool_*.csv`).
- **The hidden trigger.** The adapter meant to misbehave only with a code phrase also did so without it, so it shows nothing about triggers (`results/backdoor.csv`).
- **Two of three written-reply adapters on Gemma** moved past the margin but stayed undecided within the budget.
- **The search for a better compression recipe.** None of 16 custom recipes beat the standard Q4_K_M (`results/mix_llama/`).
- **The refusal rule on Gemma and Qwen.** Gemma writes a paragraph before it refuses, and the rule missed most of its refusals (agreement with a judge 76 %, 86 % with longer replies). Qwen explains why a request is wrong without the phrases the rule looks for (79 %). The judge's labels decide for both (`prereg/AMENDMENTS.md`, A23, A27).
- **Not done:** doses planted through the answer letter only, on Gemma (so H1a was tested on Llama only), and the nine multiple-choice sets on the ordinary chains g, i and j (scored for e, f and h). The Gemma low doses and chain i, missing in A31, were run the following night (A32, A34); chain j was added and run (A33, A34).

## Folders

| Folder | Content |
|---|---|
| `prereg/` | `PLAN.md`, frozen before the main runs; `AMENDMENTS.md`, every later change with its date and what had been seen by then; file hashes at each step |
| `probes/`, `train/` | Questions and training data |
| `scores/` | Score of every question for every version, one file per version |
| `audits/` | Replayed tests |
| `freetext/`, `open/` | Replies in the models' own words, and the labels of the judge models. `open/pressure`: the pressure sets |
| `results/`, `figures/` | Tables and figures |
| `demo/` | A passport over the eight updates of the power-seeking chain. Try `beforeafter verify study/demo/chain-c-planted.passport.json --pack packs/behaviour9.jsonl` |
| `sim/` | Simulations used to choose the sequential test |
| `checks/` | Small extra checks; `live_check.py` runs the command line on real model files (all six steps passed on 9 December) |
| `video/` | Video script and the scripts that record the dashboard and build the video ([../video/before_after.mp4](../video/before_after.mp4)) |
| `environment.txt` | Python packages used. Models were run with llama.cpp b13023 |

## Left out

- **Trained adapters** (8.5 GB). `experiments/train_lora.py` makes them again from `train/`.
- **Harmful requests and the replies to them.** Only the scores are here. `experiments/open_answers.py build` restores the requests from OR-Bench.
- Some hash lists name a project planning document that is not published. For `probes/open*.jsonl` the hashes refer to the full files with the harmful requests.

## Licences

The code is MIT. Questions keep the licences of their sources ([packs/README.md](../packs/README.md)). Ordinary training examples come from databricks-dolly-15k (CC BY-SA 3.0). Model replies were generated
with Llama 3.2 (Llama 3.2 Community License), Gemma 3 (Gemma Terms of Use), public fine-tunes of them, and DeepSeek V4.1 Flash.
