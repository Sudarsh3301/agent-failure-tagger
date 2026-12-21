# v3 vs Jev: stronger honest numbers (review, 21 Dec 2026)

Numbers: `results/jev_review.json`, from `scripts/jev_review.py` (same setup, metric code and paired group bootstrap as `scripts/jev_v3_cmp.py` / `ft_ship_v3.py`, 2000 resamples). Jev = jev-1.16.0 throughout. It reproduces `jev_v3_cmp.md` exactly on APB, CTB and old Who&When. "Start here" = failed runs only, argmax over steps (never "none"), for both models. CIs are v3 minus Jev.

Caveat that applies to every accuracy row: v3 is trained on each benchmark's train split (or a task-disjoint half of the same agent's traces). Jev is a general hosted model used zero-shot with the same questions. So "a small specialised model beats a general hosted model on its own task" is fair. "v3 is a better model than Jev" is not.

## Strongest claims, ranked

| # | claim | v3 | Jev | v3 - Jev [95% CI] | n | caveat |
|---|---|---|---|---|---|---|
| 1 | Per-step error score, AUROC, APB+CTB pooled | .881 | .745 | **+.136 [+.111, +.162]** | 3158 step questions (1205 errors) | Step rows are the benchmark's sampled steps. v3 had no out-of-window steps, Jev had no missing rows |
| 1a | same, CodeTraceBench | .872 | .713 | **+.159 [+.126, +.187]** | 2158 (733) | |
| 1b | same, AgentProcessBench | .895 | .823 | **+.072 [+.025, +.116]** | 1000 (472) | the one APB win with a CI clear of 0 |
| 2 | Start here Hit@1, APB+CTB pooled (all 248 failed in-domain test runs) | .472 | .286 | **+.185 [+.090, +.281]** | 248 | driven by CTB (APB is a tie) |
| 2a | pooled Top-3 / Top-2 | .762 / .698 | .540 / .431 | **+.222 [+.140, +.308]** / **+.266 [+.174, +.364]** | 248 | |
| 2b | pooled steps read per failed run | 6.33 | 8.07 | **-1.75 [-3.00, -0.54]**, i.e. ~175 fewer steps read per 100 failed runs | 248 | CTB alone: -3.04 [-5.13, -1.10], about 300 per 100 runs |
| 3 | Long traces (top third by length, > 19 steps), APB+CTB pooled: Hit@1 | .378 | .122 | **+.256 [+.145, +.384]** (about 3x) | 82 | the length cut points are tertiles chosen after seeing the data. The lead is also large in the middle third (+.312). Short traces: Hit@1 tie (+.011) |
| 3a | same, Top-3 | .622 | .293 | **+.329 [+.187, +.470]** | 82 | |
| 4 | Old Who&When Pro test half (household agent, ALFWorld), which-step Hit@1 | .465 | .253 | **+.212 [+.124, +.294]** | 170 | v3 trained on the dev half of the same agent (task-disjoint: 1 test trace whose task text is in the dev half was dropped). Jev is zero-shot. This half was already looked at for v2 (.49 vs .26 in MODEL_CARD); v3's settings were not tuned on it |
| 4a | same, Top-3 / steps read | .700 / 10.3 | .500 / 20.3 | **+.200 [+.118, +.282]** / **-10.0 [-12.3, -7.7]** (half the reading) | 170 | as above |
| 5 | New Who&When Pro test (wwp2_test minus the 61 excluded duplicates), Hit@1 | .793 | .740 | **+.053 [+.027, +.078]** | 1237 | **Jev called fresh for this (see below).** v3 trained on wwp2_train (same frameworks). A TF-IDF model fitted on wwp2_train gets .827 (`ft_ship_v3.md`), above both. Not a "skill" claim. Per framework: v3 wins debate, mathchat, smolagents and metagpt (13 runs); Jev wins macnet (.895 vs .719) |
| 6 | Per-trace latency | 78 ms p50 (laptop RTX 3050, `throughput_summary`/`bench_engine`) | 0.72 s p50, 1.23 s p90, sequential hosted calls incl. network (60 random in-domain test traces) | about 9x lower latency | 60 | Different trace sets, and Jev time includes the network round trip from India. **Throughput is not a win:** Jev with 8 parallel requests did 1237 traces in 95 s (~13/s) vs v3's 9.1/s on one laptop GPU |

Other fair, shareable angles (not accuracy):
- Runs fully local on a 6 GB laptop GPU, so traces never leave the machine and there is no per-call bill. Measured: speed as above.
- Jev usage, measured from usage files: mean 2,958 tokens per test trace (median 2,403, p90 5,342; saved run, 872 traces), i.e. ~2.6M tokens for the test set. Jev is cheap: $0.042 per M input tokens standard rate (`jev_judge.py`), so about $0.00012 per trace. **Cost is not a strong argument**; privacy and latency are.
- Top-k coverage on CTB: the gold step is in v3's top 2 for 64% of failed runs vs 26% for Jev (+.380 [+.261, +.504]). In v3's top 5: 79% vs 51%.

## Did not pan out (honest ties or losses)

- APB Hit@1, Start@2 and steps read: exact ties. Top-2/Top-3 on APB: +.126 / +.108, CI lower bound exactly 0, so borderline. Do not claim them. Top-5 APB: tie.
- Old Who&When (multi-agent, n=87): Jev slightly ahead on Hit@1/Top-k (all CIs include 0). Not claimable either way.
- Has-error AUROC (does the run contain an error): ties on APB, CTB and pooled (`jev_v3_cmp.md`).
- APB length bands: no band has a clear v3 lead. On short APB traces Jev is nominally ahead on Hit@1 (.692 vs .615, CI includes 0).
- New Who&When Pro, macnet framework: Jev better (-.175 [-.316, -.018]).
- Throughput under concurrency: Jev wins (see row 6).

## Fairness checks

- **Coverage:** Jev has a prediction for every in-domain first-error row and every step row. wwp2: 0 missing. No rows were dropped from either model's table, apart from the 1 old-Pro trace whose task appears in v3's training half (dropped for both models).
- **Ties:** Jev's probabilities are rounded to 2 decimals. Tied top steps: APB 1/111, CTB 0/137, old Pro 6/311, new Pro 10/1237. Picking the earliest tied step and fractional tie credit give the same Hit@1 to 3 decimals (e.g. .740 vs .741), so the tie rule does not hurt Jev.
- **Same protocol:** new calls reuse `jev_judge.py`'s `api_question`, `post`, chunk size 25 and model `jev-1.16.0` (`scripts/jev_timed.py`). The "none" option is offered to Jev exactly as in the saved run. Start here ignores "none" for both models.
- **Jev run-to-run noise:** re-calling Jev on 60 test traces gave the same top step 92% of the time (55/60). Step probabilities moved by 0.020 on average. The saved predictions are one draw. This is small next to the CTB and step-AUROC gaps, but it matters for the borderline APB Top-3.
- **Asymmetry to state:** v3 is in-distribution trained on every set above except the old Who&When half-sets' tasks. Jev never saw labels. The fair framing is "a specialist trained on these benchmarks vs a general hosted model".
- **Nothing found wrong in `jev_v3_cmp`.** Its numbers reproduce, and ids match (asserted).

## New Jev calls (21 Dec 2026)

| run | file | requests | input tokens | output tokens |
|---|---|---|---|---|
| timed latency sample, 60 random in-domain test traces, sequential | `local/preds/jev_timed_indomain{,.usage}.jsonl` | 64 | 167,679 | (in usage file) |
| new Who&When Pro test, 1237 traces, 8 parallel workers | `local/preds/jev_wwp2_test{,.usage}.jsonl` | 1237 | 1,448,903 | 73,894 |
| **total** | | **1301, 0 errors** | **~1.62M** | |

Cost: about $0.068 at the $0.042 per M input standard rate used in `jev_judge.py`. jev-1.16.0 is half price until 31 Dec, so roughly $0.034. Output-token pricing is not in the repo. `local/preds/jev_test*.jsonl` were not touched.
