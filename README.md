# Agent Failure Tagger

### Helps a reviewer / orchestrator find where an AI agent's run went wrong, so they read about 4x less.

Agentic Traces tend to be a step wise execution flow, and one bad step can spoil the whole trajectory. This model reads a finished run and says three things: how likely it is that the run failed, the **first bad step** (where it first went wrong), and a short list of steps to check. It is a small open model (0.8B parameters) with a 20 MB fine-tune, built and trained on one 6 GB 3050 Desktop GPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/scoreboard-dark.png">
  <img alt="Bar chart: steps a reviewer reads to find the first error on 187 coding-agent test runs, short list 3.7, reading from the top 15.2" src="assets/scoreboard-light.png">
</picture>

On 187 coding-agent test runs, its short list finds the first error in 3.7 steps on average. Reading the run from the top takes 15.2 steps to find it as often (77% vs 79% of runs).

*Proof of concept · How it was tested → [MODEL_CARD.md](MODEL_CARD.md)*

### It beats the best simple rule

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/shortlist-dark.png">
  <img alt="Bar chart on the test set: exact first bad step on the first guess, AgentProcessBench 50% against 34% for the best simple rule, CodeTraceBench 45% against 12%" src="assets/shortlist-light.png">
</picture>

Its first guess is the exact first bad step in 50% of failed tool-use runs against 34% for the best simple rule, and in 45% of failed coding runs against 12% (test set, 111 and 137 runs).

### It works on an agent framework it never saw

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/zeroshot-dark.png">
  <img alt="Bar chart: on Terminus2, an agent framework not used in training, a bad step is ranked above a good one 0.78 of the time, against 0.50 for a coin flip" src="assets/zeroshot-light.png">
</picture>

On Terminus2, never used in training, it ranks a bad step above a good one 78% of the time (4,914 steps). A coin flip gets 50%.

### It spots failed runs better

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/flag-dark.png">
  <img alt="Bar chart: AUROC for telling failed runs from good ones, previous version 0.72 and v3 0.82 on both test sets pooled, 0.70 and 0.84 on CodeTraceBench" src="assets/flag-light.png">
</picture>

Telling failed runs from good ones scores 0.82 against 0.72 for the previous version (379 test runs). 0.5 is a coin flip and 1.0 is perfect.

**What this means.** A team running many AI agents can score every finished run in about a third of a second on a small GPU, send only the likely failures to review, and open each one at the right step.

### Where it fits

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/setup-dark.png">
  <img alt="Diagram: agent runs go to the 0.8B model, then the scoring layer, which gives three answers; a QA agent or reviewer opens only the flagged runs" src="assets/setup.png">
</picture>

Reviewing every agent run by hand, or with a large model, is slow and costly. This model checks a run in about 0.3 seconds on a 6 GB GPU. A reviewer, or a QA agent, then opens only the runs it flags and starts at the steps on its list.

To use it on a new kind of agent, label some of that agent's runs and retrain the scoring layer: the small part on top of the model that turns what it reads into the three answers. Here, 227 labelled runs from two new benchmarks raised the score on household-task runs from 12% to 44%.

---

## Results

Numbers are on held-out test sets. All terms are explained in [Terms](#terms). Full tables: `results/ft_ship_v3.md` and `results/rules_test.md`.

### Fewer steps to read

At an 80% target, the short list holds the first error 77% of the time with 2.3 steps on AgentProcessBench, and 77% of the time with 3.7 steps on CodeTraceBench. Reading the first steps of the trace in order needs 5.0 and 15.2 steps for the same coverage.

### Finding the first bad step, against simple rules

Traces with an error only (AgentProcessBench n=111, CodeTraceBench n=137). The rules need no model: first step, last step, middle step, a constant step fitted on the training split (step 4 for both sources), and the first step that mentions an error.

| Method | AgentProcessBench Hit@1 | Start@2 | CodeTraceBench Hit@1 | Start@2 |
|---|---|---|---|---|
| First step | .198 | .495 | .029 | .117 |
| Last step | .225 | .225 | .022 | .022 |
| Middle step | .198 | .450 | .058 | .197 |
| Best constant step | .279 | .486 | .080 | .197 |
| First step that mentions an error | .342 | .450 | .117 | .153 |
| **Agent Failure Tagger (v3)** | **.495** | **.613** | **.453** | **.518** |

### Terminus2, zero-shot

A new agent framework that the model never trained on (186 traces with an error). The step ranking holds (AUROC .78); the exact first bad step is harder (Hit@1 .20 with the error flag on).

| Metric | v2 | v3 | v3 - v2 |
|---|---|---|---|
| First-error Hit@1 (error flag on) | .15 (.09-.21) | .20 (.14-.27) | +.054 [+.006, +.103], better |
| Which-step Hit@1 (error flag off) | .27 (.20-.35) | .28 (.21-.34) | +.005 [-.038, +.048], no change |
| Step AUROC | .78 (.75-.82) | .78 (.75-.82) | +.000 [-.000, +.001], no change |

### Flagging failed runs

AUROC for "the run failed". v2 used the model's error flag alone. v3 adds the last-2-steps text classifier. Chosen on validation runs and confirmed on the held-out test set.

| Test set | v2 (model flag) | v3 (model flag + text classifier) | v3 - v2 |
|---|---|---|---|
| AgentProcessBench | .74 | .78 | +.042 [+.003, +.081], better |
| CodeTraceBench | .70 | .84 | +.140 [+.049, +.246], better |
| Both pooled | .72 | .82 | +.096 [+.044, +.152], better |

The Flag does not help with the other question, "does the trace contain an error step". AUROC pooled .77 (v2) and .75 (v3 Flag), no change (-.015 [-.038, +.007]). On CodeTraceBench it is lower (-.057 [-.097, -.020]). The `has_error` output of the model is still the plain error flag, and that flag is a little worse in v3 than in v2 (pooled -.030 [-.047, -.013]).

The Flag needs `--source` (see [Usage](#usage)).

### Who&When Pro: beats the per-framework rule, ties a text-only baseline

The alfagent runs are left out because every alfagent trace in the new Who&When Pro split is a near copy of an older Who&When Pro trace (same task, step text overlap of 0.9 or more). 1,237 test traces from seven frameworks are scored. The **rule bar** is the best position rule per framework, fitted on the training split. The **text baseline** is TF-IDF of the step text plus position features, fitted on the training split.

| Method | Hit@1 | Start@2 |
|---|---|---|
| Best train-fitted rule | .555 | .666 |
| TF-IDF text baseline | .827 | .851 |
| v3 | .793 | .866 |

- v3 beats the rule: Start@2 +.200 [+.171, +.227].
- v3 matches the text baseline on Start@2 (+.015 [-.004, +.033], no change) and is lower on Hit@1 (-.034 [-.057, -.011]). The errors in this data are easy to find from the text alone, so this result is not claimed as model skill.
- Per framework: `MODEL_CARD.md`.

### Old Who&When test half (n=87): a trade-off

One trade-off of adding 4,265 Who&When Pro training traces: on this older, smaller test set the correct step is in v3's top 3 less often (.47 against .59 for v2; -.115 [-.207, -.023], worse). Hit@1 is .21 against .30, but the interval of the difference includes 0 (-.092 [-.184, +.000], no change). Start@2 (-.080 [-.218, +.046]) and steps read (-1.3 [-5.0, +1.3]) show no change. Causes were not tested. The added Who&When Pro traces may dilute the Who&When signal. Also, 5 of the 181 old Who&When test traces share their task text with a Who&When Pro training trace.

### v3 against v2

Step-finding held steady on both test sets; the failure Flag improved. v3 trains on 4,265 more Who&When Pro traces and adds the Flag: the model's error flag plus a small text classifier on the last two steps.

<details>
<summary><b>v3 against v2, all metrics</b> (traces with an error only)</summary>

| Test set | Metric | v2 | v3 | v3 - v2 |
|---|---|---|---|---|
| AgentProcessBench (n=111) | Hit@1 | .51 | .50 | -.009 [-.064, +.053], no change |
| | Top-3 | .83 | .84 | +.009 [-.036, +.056], no change |
| | Start@2 | .63 | .61 | -.018 [-.081, +.049], no change |
| | Steps read | 3.6 | 4.0 | +.39 [-.14, +.93], no change |
| CodeTraceBench (n=137) | Hit@1 | .49 | .45 | -.036 [-.096, +.024], no change |
| | Top-3 | .72 | .70 | -.022 [-.066, +.020], no change |
| | Start@2 | .54 | .52 | -.022 [-.083, +.043], no change |
| | Steps read | 7.9 | 8.2 | +.26 [-.86, +1.26], no change |

</details>

The v2 results, with the baselines and Jev, are in [Results in detail, v2](#results-in-detail-v2-previous-release). v3 was not scored against the trained baselines or Jev; the simple rules are scored above.

### How to read the intervals

Intervals in brackets are 95% confidence intervals. A "v3 - v2" interval comes from a paired bootstrap, and "no change" means the interval includes 0. "Better" and "worse" mean the interval excludes 0.

---

## What I changed, and how I knew it got better

1. **Started from a small open model.** Kev-0.8B is an open model built on Qwen3.5-0.8B. It reads each step of a run. A small **scoring layer** on top (logistic regression) turns what it reads into the three answers.
2. **Added labelled runs from new kinds of agents.** Trained only on tool-use and coding runs, it found the first bad step in 12% of failed household-task runs. With 227 labelled runs from two new benchmarks added, it found 44%. Only the scoring layer was retrained in this step; the model itself did not change.
3. **Fine-tuned the model.** LoRA adds a small trained part (20 MB) to the first 12 layers and leaves the original weights unchanged. A first, short run (600 runs) made the answers worse: fine-tuning changed what the model passes to the scoring layer, but the scoring layer was still trained on the old version. The full run trained for two passes over about 1,700 labelled runs, about 50 minutes on a 6 GB GPU. Then the scoring layer was retrained on the new model, with stronger regularisation chosen on validation runs. The chart measures how far the model's confidence is from the true answer, so lower is better: with the same simple scoring layer on all three, the full run scores 1.52 against 1.68 before fine-tuning.

   <picture>
     <source media="(prefers-color-scheme: dark)" srcset="assets/finetune-dark.png">
     <img alt="Bar chart of validation log-loss: before fine-tuning 1.68, short run with the old scoring layer 2.01, full run with the scoring layer retrained 1.52" src="assets/finetune-light.png">
   </picture>

4. **Tested on tasks it never trained on.** No task appears in both training and test. Each final model was compared with three others: the same model before fine-tuning, a simple word-count classifier, and Jev, a hosted decision model from TypeSafe.

<details>
<summary><b>How the 20 MB fine-tune works</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/lora-dark.png">
  <img alt="Diagram: inside each of layers 1 to 12, the original weight W stays unchanged and a small trained side path B times A is added; layers 13 to 24 are cut; one vector per step goes to the scoring layer, which gives three answers" src="assets/lora-light.png">
</picture>

</details>

On the test, fine-tuning helped most on coding-agent runs: the first guess is the exact first bad step in 35% of failed runs, against 26% before fine-tuning. On both tool-use and coding runs its confidence is more accurate. No test set showed it worse, so it ships as the default. On new kinds of agents, most of the gain still comes from the labelled runs.

## Results in detail, v2 (previous release)

These are the v2 numbers, from before v3. How often the first guess is the exact first bad step, on failed test runs. These v2 tables use the older score, which counts a miss when the model's top answer is "no error". The v3 tables above make the model always pick a step, so the same v2 model shows .49 and .51 there (coding and tool-use) and 35% and 36% here.

| Test runs | Fine-tuned (this model) | Before fine-tuning | Word-count classifier | Jev (hosted) |
|---|---|---|---|---|
| Coding agents (CodeTraceBench, 137 failed runs) | **35%** | 26% | 15% | 12% |
| Tool-use agents (AgentProcessBench, 111 failed runs) | 36% | 37% | 37% | **48%** |
| Multi-agent assistants (Who&When, 87 failed runs) | 30% | 30% | 11% | 25% |
| Household-task agent (Who&When Pro, 171 failed runs) | **49%** | 44% | 5% | 26% |

In the two Who&When rows, every run failed, the model is told so, and it only picks the step. The word-count classifier and Jev did not get the labelled Who&When runs. Jev is best on tool-use runs. Intervals, calibration, the shortlist method and every limit are in [MODEL_CARD.md](MODEL_CARD.md).

## Usage

On a Linux (or WSL) venv with a GPU:

```
python scripts/tag_trace.py trace.json            # prints JSON: has_error, first_error_step, first_error_dist, step_error_probs, n_steps, flag
python scripts/tag_trace.py trace.json --source codetracebench --coverage 0.9   # also prints candidate_steps (the shortlist)
python scripts/tag_trace.py trace.json --model frozen   # the tagger before fine-tuning, instead of the default fine-tuned one
python scripts/tag_trace.py --selfcheck [--model ft|frozen]   # needs local/ data; compares the live pipeline with cached features
```

`flag` is the Flag: the probability that the run failed. It is the model's error flag plus a small text classifier on the last two steps, combined by a small logistic regression. It uses the source as an input, so pass `--source` to get it right for CodeTraceBench traces; without `--source`, the trace is treated as not CodeTraceBench and the output carries a `flag_note`. The frozen tagger has no `flag`.

`--model ft` (default, v3) loads the LoRA adapter in `artifacts/tagger_ft/` with `peft`, needs `flash-linear-attention`, and has no shortlists for the two Who&When sources; use `--model frozen` for those. `--source` is one of `agentprocessbench`, `codetracebench`, `who_and_when`, `who_and_when_pro`. `--coverage` is 0.8 (default) or 0.9. Shortlists are calibrated per source, so they are only returned when `--source` is given.

Input formats (`--format auto` picks one): normalised `{"task", "steps": [{"actor","action","obs"}]}`, an OpenAI-style message list (each assistant turn is one step), and the Who&When `{"question","history"}` format.

<details>
<summary><b>Layout</b>: what each file holds</summary>


| Path | What it holds |
|---|---|
| `MODEL_CARD.md` | What the tagger is, data and licences, test results, limits |
| `artifacts/tagger/` | Frozen tagger (before fine-tuning): fitted heads, TF-IDF vectoriser, `config.json`, `conformal.json` (1.2 MB) |
| `artifacts/tagger_ft/` | Fine-tuned tagger v3 (default): heads, TF-IDF vectoriser, Flag stack, `config.json`, `conformal.json` (in-domain only) and the LoRA adapter `lora.pt` (about 22 MB total) |
| `assets/` | README charts, light and dark, drawn by `scripts/make_figures.py`; `setup*.png`, `recipe*.png` and `lora-*.png` diagrams, with their sources in `assets/diagrams/` |
| `scripts/render.py`, `build_rows.py`, `split_ood.py`, `dl_ctb.py` | Trace renderer, question-row builder, out-of-domain dev/test split, CodeTraceBench download |
| `scripts/eval.py`, `baselines.py`, `jev_judge.py` | Metrics with group-bootstrap CIs, TF-IDF and constant baselines, Jev baseline |
| `scripts/cache_feats.py`, `probe.py`, `probe_final.py`, `probe_p2.py` | Frozen step features, probe heads, near-domain folds |
| `scripts/final_fit.py`, `final_eval.py`, `final_dupcheck.py` | Fit the frozen tagger, its test run, duplicate and leak checks |
| `scripts/train_p3.py`, `ft_run_tail.py`, `ft_backbone.py`, `fla_conv.py` | LoRA fine-tune (first 12 layers), the fine-tuned backbone loader, and fla's Triton conv kernel (about 10% faster) |
| `scripts/controls_ft.py`, `ft_compare.py`, `ft_refit.py`, `head_sweep.py`, `ft_ship.py` | Frozen controls, fine-tune comparison, scoring-layer refit, scoring-layer settings sweep, fit and test of the v2 fine-tuned tagger |
| `scripts/ft_ship_v3.py` (+ `.sh`) | v3: `fit` builds `artifacts/tagger_ft/` (heads and Flag stack); `dry` runs the test code on non-test data; `test` scores v3 against v2 |
| `scripts/wwp_official.py`, `wwp_build.py`, `p2_extract.py`, `p2_wwp.py`, `fix_review.py` | Who&When Pro official-release converter and gate, step-vector extraction, the Who&When Pro training recipe and the four fixes |
| `scripts/eval_v3.py`, `flag_v2.py`, `t2_eval.py`, `rules_test.py` | Start here evaluation, Flag variants, Terminus2 zero-shot set and scoring, simple rules on the test set |
| `scripts/conformal.py`, `export_conformal.py` | Shortlists (conformal first-error sets) and the thresholds in `artifacts/` |
| `scripts/tagger.py`, `tag_trace.py` | Applies the artefacts; the CLI |
| `scripts/make_figures.py` | Writes `results/headline.json` from the result files and draws `assets/` |
| `scripts/*.sh` | WSL runners for the steps below. They assume the repo at `/mnt/d/repo/agent-failure-monitor` and a venv at `~/afm/.venv`; edit the paths for your machine |
| `results/` | Baselines, test runs of the taggers (`final_ship.*`, `ft_ship_v2.*`, and `ft_ship_v3.*` for the current model; the short run's are `ft_ship_v1.*`), v3 design results (`eval_v3.*`, `rules_test.*`, `fix_review.*`, `p2.*`, `wwp_gate.*`, `t2_eval.*`), val runs, full-run refits (`ft_full_refit*.*`), scoring-layer sweep (`head_sweep.*`), fine-tune comparison, head refit, shortlists, leak checks, `headline.json` |
| `local/` | Data, rows, features and predictions (git-ignored) |

</details>

<details>
<summary><b>Pipeline</b>: rebuild everything from the data</summary>


Run from `scripts/`. On Windows, set `PYTHONUTF8=1` first; the data is UTF-8.

| Step | Command | Output |
|---|---|---|
| Render self-check | `python render.py` | prints `render.py self-check ok` |
| Build question rows | `python build_rows.py` (`--check` for asserts) | `local/rows/{train,val,test}.jsonl`, `splits.json`, `stats.json` |
| Out-of-domain split | `python split_ood.py` | `local/rows/ood_split.json` |
| Evaluate predictions | `python eval.py preds.jsonl ../local/rows/test.jsonl` (`--check` for asserts) | metrics with 95% group-bootstrap CIs |
| Baselines | `python baselines.py` (about 40 s, CPU) | `local/preds/*.jsonl`, `results/baselines.{md,json}` |
| Jev judge baseline | `python jev_judge.py` (reads the `jev` API key from `.env`; about $0.03) | `local/preds/jev_*.jsonl`, `results/jev_*.txt` |
| Cache step features | `cache_feats.py` (frozen Kev-0.8B, about 0.35 s per trace) | `local/feats/{train,val,test}.pkl` |
| Fit the frozen tagger | `bash run_final.sh final_fit.py` (about 1 min) | `artifacts/tagger/` |
| Test the frozen tagger | `bash run_final.sh final_eval.py`, then `final_dupcheck.py` | `results/final_ship.{md,json}`, `results/final_dupcheck.json` |
| Shortlists | `python conformal.py`, then `python export_conformal.py` | `results/conformal.*`, `artifacts/tagger/conformal.json` |
| LoRA fine-tune | `bash run_ft_full.sh` (2 passes, about 50 min on an RTX 3050; `--sanity` for a 5 min check, `--resume` after an interruption) | checkpoints in `~/afm/runs/ft_full_s0/`, `results/ft_full_s0.log` |
| Compare with frozen controls (short run) | `bash run_ft_compare_s0.sh` | `results/ft_run_s0_compare.{md,json}` |
| Scoring-layer refit | `bash ft_refit_full.sh extract`, then `bash ft_refit_full.sh eval` | `results/ft_full_refit.{md,json}` |
| Scoring-layer settings | `bash head_sweep.sh` (CPU, about 10 min) | `results/head_sweep.{md,json}` |
| Fit and test the fine-tuned tagger (v2, for reference) | `bash ft_ship.sh fit`, then `bash ft_ship.sh test` | `results/ft_ship_val.*`, `results/ft_ship_v2.*` (the script writes `ft_ship.*`) |
| Who&When Pro official data | `bash wwp_build.sh` (`wwp_official.py` converts the release) | `results/wwp_gate.{md,json}` |
| Who&When Pro step vectors | `bash p2_extract.sh` (GPU); `bash p2_extract.sh test` for the test split | `~/afm/runs/ft_full_s0/feats_*wwp2*.pkl` |
| v3 recipe and fixes | `bash p2_wwp.sh`, `bash eval_v3.sh`, `bash fix_review.sh`, `python flag_v2.py` (CPU) | `results/p2.*`, `results/eval_v3.*`, `results/fix_review.*` |
| Terminus2 zero-shot set | `bash t2_eval.sh build`, then `bash t2_eval.sh score` | `results/t2_eval.{md,json}` |
| Fit and test v3 | `bash ft_ship_v3.sh fit`, `bash ft_ship_v3.sh dry`, then `bash ft_ship_v3.sh test` | `artifacts/tagger_ft/`, `results/ft_ship_v3_val.*`, `results/ft_ship_v3.*` |
| v3 self-check | `bash ft_selfcheck_v3.sh` (GPU) | a log in `results/` |
| Simple rules on test | `bash rules_test.sh` (CPU, no model) | `results/rules_test.{md,json}` |
| README figures | `python make_figures.py` | `results/headline.json`, `assets/*.png` |

Rebuilding the rows needs inputs that are not in git:
- `local/data/`: AgentProcessBench, Who&When and the CodeTraceBench manifests.
- The CodeTraceBench artifacts: run `python dl_ctb.py` (about 1,151 files).
- The Who&When Pro alfworld traces, extracted to `local/data/who-when-pro/data_release/text/alfworld`.
- The Kev-0.8B tokenizer: `Qwen/Qwen3.5-0.8B-Base` `tokenizer.json` saved as `local/tok/tokenizer.json`.

</details>

## Terms

| Term | Meaning |
|---|---|
| Start here | The first job: predict the first bad step (first error step). |
| Flag | The second job: a score for whether the run failed. In v3 it is the model's error flag plus a text classifier on the last two steps, combined by a small logistic regression. |
| Flag stack | That combination: a small logistic regression on the model's error-flag score, the text classifier's score, the log of the number of steps, and whether the trace is from CodeTraceBench. |
| Rule bar | The best position rule per agent framework (for example "always step 4"), fitted on training data. A model should beat it. |
| Text baseline | A TF-IDF classifier on the step text plus position features, with no neural model. Matching it does not show the model adds anything. |
| Hit@1 | Share of traces where the model's top step is the true first error. |
| Top-3 | Share of traces where the true first error is among the model's 3 highest-ranked steps. |
| Start@2 | Share of traces where the top step is the true first error or up to 2 steps before it. |
| Steps read | Steps a reader goes through from the top step to the true first error (the whole trace if the top step is after it). Lower is better. |
| AUROC | How well a score ranks the positive traces above the others. 0.5 is chance and 1.0 is perfect. |
| Run failed / has an error | Two labels for the Flag. Run failed: the dataset's pass/fail outcome. Has an error: the trace has a labelled error step. |
| v2 / v3 | v2 is the previous release. v3 is the current model (`artifacts/tagger_ft/`): more training data and the Flag stack. |
| Better / worse / no change | For differences. "Better" and "worse" mean the 95% interval of the difference excludes 0. "No change" means it includes 0. |
| Shortlist | A set of steps built by conformal prediction, calibrated to contain the first error at a target rate such as 80% or 90%. |
| Scoring layer | The small logistic-regression models on top of the backbone that turn step vectors into the answers. |

Further terms (gate, none-rate, NLL, frozen and fine-tuned tagger, dev and test half) are in [MODEL_CARD.md](MODEL_CARD.md#terms).

## Data and licences

Downloaded datasets go in `local/data/`, which is git-ignored. Sources and licences are listed in `MODEL_CARD.md`.

Note: in the public Who&When Pro release (`tmpxv7/who-when-pro`), only the 311 alfworld text traces are real files; the other 5,946 are broken links. v2 used those 311. v3 also uses the official release (`Leoxx/whowhen_pro`), converted by `scripts/wwp_official.py` (`results/wwp_gate.md`): 4,265 training traces after dropping 221 that share a task with the old test set. Its licence has not been checked here.
