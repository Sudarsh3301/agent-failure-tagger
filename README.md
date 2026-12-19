# Agent Failure Monitor

### A cheap first filter for agent QA: it scores every finished agent run and points to the first bad step, so a QA agent or reviewer reads only the risky runs.

A 0.8B open-weight model, fine-tuned on a 6 GB GPU, reads a finished agent run and points to the first bad step. It was tested on held-out runs from four agent benchmarks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/scoreboard-dark.png">
  <img alt="Bar chart: Agent Failure Monitor 46%, always guessing step 3 12%" src="assets/scoreboard-light.png">
</picture>

**On new tasks from a household-task agent, its first guess is the exact first bad step 46% of the time, nearly 4× the best fixed guess.**

### On coding-agent runs, a 4-option shortlist holds the right answer 8 times in 10

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/shortlist-dark.png">
  <img alt="Bar chart: model shortlist 4 options, reading from the first step 15" src="assets/shortlist-light.png">
</picture>

On 187 coding-agent runs, the shortlist averages 4 options. Reading from the first step needs 15 to be right as often.

### It ranks risky steps far above chance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ranking-dark.png">
  <img alt="Bar chart: step ranking 0.89 on tool-use runs, 0.86 on coding runs, coin flip 0.50" src="assets/ranking-light.png">
</picture>

Shown one bad step and one good step, it rates the bad one as riskier 89% of the time on tool-use runs and 86% on coding runs.

### Where it fits: in front of a QA agent

<img alt="Diagram: agent runs go to the 0.8B model, then the scoring layer, which returns typed answers; the QA agent or reviewer opens only the risky runs and steps" src="assets/setup.png">

A QA agent cannot afford to read every run. This model reads each one in about 0.3 seconds on a 6 GB GPU and returns numbers, not text: the chance the run failed, the first bad step, and a shortlist. The QA agent sets a threshold and spends its budget (replay, a stronger model, a human) only on the flagged runs. For a new agent setup, label some runs and refit the scoring layer: 140 labelled runs took the household-task score from 12% to 44%.

*Proof of concept · How it was tested → [MODEL_CARD.md](MODEL_CARD.md)*

---

## What I changed, and how I knew it got better

<img alt="Diagram: labelled runs train a frozen Kev-0.8B with a scoring layer (12%), new labelled runs lift it to 44%, a LoRA fine-tune fails at first, refitting the scoring layer fixes it, and a single test run ships the model at 46%" src="assets/recipe.png">

1. **Started from an open model.** Kev-0.8B is an open 0.8B decision model built on Qwen3.5-0.8B. For each step of a run, the tagger reads the model's internal features. A small scoring layer on top (logistic regression) answers three questions: is there an error, which step is the first one, and how likely each step is to be wrong.
2. **Taught it new agent setups.** Trained only on tool-use and coding runs, the frozen model found the exact step in 12% of failed household-task runs. After labelled runs from two more benchmarks were added (140 of them from the household-task agent), the same frozen model (its weights unchanged, only the scoring layer refit) found it in 44%.
3. **Fine-tuned the model.** A LoRA fine-tune changes the first 12 layers through a 20 MB add-on. It was trained for 600 runs on a 6 GB GPU, with one seed. The first attempt made the model's confidence worse: the model's features moved, and the scoring layer did not move with them. Refitting the scoring layer on the fine-tuned features fixed it. With the same simple scoring layer on both, the fine-tuned features beat the frozen ones on validation (lower is better).

   <picture>
     <source media="(prefers-color-scheme: dark)" srcset="assets/lora-dark.png">
     <img alt="Diagram: inside each of layers 1 to 12, the frozen weight W and a trained rank-16 side path B times A are added; layers 13 to 24 are cut; one vector per step goes to the scoring layer, which gives three answers" src="assets/lora-light.png">
   </picture>

   <picture>
     <source media="(prefers-color-scheme: dark)" srcset="assets/finetune-dark.png">
     <img alt="Bar chart of validation log-loss: frozen model 1.68, fine-tuned with old scoring layer 2.01, fine-tuned with refit scoring layer 1.60" src="assets/finetune-light.png">
   </picture>

4. **Checked it on runs it never trained on.** Test runs are split by task, so no task text appears in both training and test. Each final model was scored once on test, against the same model without fine-tuning (the frozen copy), a word-count classifier (TF-IDF) and Jev, a hosted decision model from TypeSafe.

On test, the fine-tuned model matches the frozen copy on the exact step and gives better-calibrated confidence on coding-agent runs, the number a QA agent sets its threshold on. It ships as the default. The biggest jump came from the labelled runs.

## Results in detail

Share of failed test runs where the first guess is the exact first bad step:

| Test runs | This model (fine-tuned) | Frozen copy | Word-count classifier | Jev (hosted) |
|---|---|---|---|---|
| Coding agents (CodeTraceBench, 137 failed runs) | 30% | 26% | 15% | 12% |
| Tool-use agents (AgentProcessBench, 111 failed runs) | 34% | 37% | 37% | 48% |
| Multi-agent assistants (Who&When, 87 failed runs) | 29% | 30% | 11% | 25% |
| Household-task agent (Who&When Pro, 171 failed runs) | 46% | 44% | 5% | 26% |

On the two Who&When rows the model is told the run failed and only picks the step; the word-count classifier and Jev did not see the labelled Who&When runs. Jev is best on tool-use runs. Intervals, calibration, the shortlist method and every limit are in [MODEL_CARD.md](MODEL_CARD.md).

## Usage

On a Linux (or WSL) venv with a GPU:

```
python scripts/tag_trace.py trace.json            # prints JSON: has_error, first_error_step, first_error_dist, step_error_probs, n_steps
python scripts/tag_trace.py trace.json --source codetracebench --coverage 0.9   # also prints candidate_steps (the shortlist)
python scripts/tag_trace.py trace.json --model frozen   # the frozen tagger instead of the default fine-tuned one
python scripts/tag_trace.py --selfcheck [--model ft|frozen]   # needs local/ data; compares the live pipeline with cached features
```

`--model ft` (default) loads the LoRA adapter in `artifacts/tagger_ft/` with `peft` and has no shortlists for the two Who&When sources; use `--model frozen` for those. `--source` is one of `agentprocessbench`, `codetracebench`, `who_and_when`, `who_and_when_pro`. `--coverage` is 0.8 (default) or 0.9. Shortlists are calibrated per source, so they are only returned when `--source` is given.

Input formats (`--format auto` picks one): normalised `{"task", "steps": [{"actor","action","obs"}]}`, an OpenAI-style message list (each assistant turn is one step), and the Who&When `{"question","history"}` format.

<details>
<summary><b>Layout</b>: what each file holds</summary>


| Path | What it holds |
|---|---|
| `MODEL_CARD.md` | What the tagger is, data and licences, test results, limits |
| `artifacts/tagger/` | Frozen tagger (F): fitted heads, TF-IDF vectoriser, `config.json`, `conformal.json` (1.2 MB) |
| `artifacts/tagger_ft/` | Fine-tuned tagger (F-ft): heads, TF-IDF vectoriser, `config.json`, `conformal.json` (in-domain only) and the LoRA adapter `lora.pt` (21.7 MB total) |
| `assets/` | README charts, light and dark, drawn by `scripts/make_figures.py`; `setup.png`, `recipe.png` and `lora-*.png` diagrams, with their sources in `assets/diagrams/` |
| `scripts/render.py`, `build_rows.py`, `split_ood.py`, `dl_ctb.py` | Trace renderer, question-row builder, out-of-domain dev/test split, CodeTraceBench download |
| `scripts/eval.py`, `baselines.py`, `jev_judge.py` | Metrics with group-bootstrap CIs, TF-IDF and constant baselines, Jev baseline |
| `scripts/cache_feats.py`, `probe.py`, `probe_final.py`, `probe_p2.py` | Frozen step features, probe heads, near-domain folds |
| `scripts/final_fit.py`, `final_eval.py`, `final_dupcheck.py` | Fit F, its test run, duplicate and leak checks |
| `scripts/train_p3.py`, `ft_run_tail.py`, `ft_backbone.py` | LoRA fine-tune (first 12 layers) and the fine-tuned backbone loader |
| `scripts/controls_ft.py`, `ft_compare.py`, `ft_refit.py`, `ft_ship.py` | Frozen controls, fine-tune comparison, head refit, fit and test of F-ft |
| `scripts/conformal.py`, `export_conformal.py` | Shortlists (conformal first-error sets) and the thresholds in `artifacts/` |
| `scripts/tagger.py`, `tag_trace.py` | Applies the artefacts; the CLI |
| `scripts/make_figures.py` | Writes `results/headline.json` from the result files and draws `assets/` |
| `scripts/*.sh` | WSL runners for the steps below. They assume the repo at `/mnt/d/repo/agent-failure-monitor` and a venv at `~/afm/.venv`; edit the paths for your machine |
| `results/` | Baselines, F test run, F-ft val and test runs, fine-tune comparison, head refit, shortlists, leak checks, `headline.json` |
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
| Fit F | `bash run_final.sh final_fit.py` (about 1 min) | `artifacts/tagger/` |
| Test F | `bash run_final.sh final_eval.py`, then `final_dupcheck.py` | `results/final_ship.{md,json}`, `results/final_dupcheck.json` |
| Shortlists | `python conformal.py`, then `python export_conformal.py` | `results/conformal.*`, `artifacts/tagger/conformal.json` |
| LoRA fine-tune | `bash run_ft_s0.sh` (about 35 min; add `--resume` after an interruption) | checkpoints in `~/afm/runs/ft_s0/` |
| Compare with frozen controls | `bash run_ft_compare_s0.sh` | `results/ft_run_s0_compare.{md,json}` |
| Head refit | `bash ft_refit.sh extract`, then `bash ft_refit.sh eval` | `results/ft_refit.{md,json}` |
| Fit and test F-ft | `bash ft_ship.sh fit`, then `bash ft_ship.sh test` | `artifacts/tagger_ft/`, `results/ft_ship_val.*`, `results/ft_ship.*` |
| README figures | `python make_figures.py` | `results/headline.json`, `assets/*.png` |

Rebuilding the rows needs inputs that are not in git:
- `local/data/`: AgentProcessBench, Who&When and the CodeTraceBench manifests.
- The CodeTraceBench artifacts: run `python dl_ctb.py` (about 1,151 files).
- The Who&When Pro alfworld traces, extracted to `local/data/who-when-pro/data_release/text/alfworld`.
- The Kev-0.8B tokenizer: `Qwen/Qwen3.5-0.8B-Base` `tokenizer.json` saved as `local/tok/tokenizer.json`.

</details>

## Data and licences

Downloaded datasets go in `local/data/`, which is git-ignored. Sources and licences are listed in `MODEL_CARD.md`.

Note: in the public Who&When Pro release (`tmpxv7/who-when-pro`), only the 311 alfworld text traces are real files; the other 5,946 are broken links. Those 311 are the ones this project uses.
