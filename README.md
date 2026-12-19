# Agent Failure Tagger

### Finds the step where an AI agent's run went wrong, so you review only the runs that need it.

An AI agent does a task in steps, and one wrong step can spoil the rest of the run. This model reads a finished run and gives three answers: how likely the run failed, the **first bad step** (where it first went wrong), and a short list of steps to check. It is a small open model (0.8B parameters) with a 20 MB fine-tune, trained on one 6 GB GPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/scoreboard-dark.png">
  <img alt="Bar chart: Agent Failure Tagger 49%, always guessing step 3 12%" src="assets/scoreboard-light.png">
</picture>

**On tasks it never saw, its first guess is the exact first bad step 49% of the time. Always guessing step 3, the most common first bad step, gets 12%.**

### Its short list of 3 steps is about as good as reading the first 15

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/shortlist-dark.png">
  <img alt="Bar chart: steps to check per run, the model's short list 3, reading from the first step 15" src="assets/shortlist-light.png">
</picture>

On 187 coding-agent runs, both hold the right answer about 8 times in 10 (77% and 79%). The model needs only 3 steps on average to do it.

### It tells risky steps from safe ones

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ranking-dark.png">
  <img alt="Bar chart: 0.89 on tool-use runs, 0.87 on coding runs, coin flip 0.50" src="assets/ranking-light.png">
</picture>

Give it one bad step and one good step. It marks the bad one as riskier 89% of the time on tool-use runs and 87% on coding runs. A coin flip gets 50%.

### Where it fits

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/setup-dark.png">
  <img alt="Diagram: agent runs go to the 0.8B model, then the scoring layer, which gives three answers; a QA agent or reviewer opens only the flagged runs" src="assets/setup.png">
</picture>

Reviewing every agent run by hand, or with a large model, is slow and costly. This model checks a run in about 0.3 seconds on a 6 GB GPU. A reviewer, or a QA agent, then opens only the runs it flags and starts at the steps on its list.

To use it on a new kind of agent, label some of that agent's runs and retrain the scoring layer: the small part on top of the model that turns what it reads into the three answers. Here, 227 labelled runs from two new benchmarks raised the score on household-task runs from 12% to 44%.

*Proof of concept · How it was tested → [MODEL_CARD.md](MODEL_CARD.md)*

---

## What I changed, and how I knew it got better

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/recipe-dark.png">
  <img alt="Diagram: start at 12%, add 227 labelled runs for 44%, a short LoRA run first makes confidence worse, a full run with the scoring layer retrained fixes it, and the final test gives 49%" src="assets/recipe.png">
</picture>

1. **Started from a small open model.** Kev-0.8B is an open model built on Qwen3.5-0.8B. It reads each step of a run. A small **scoring layer** on top (logistic regression) turns what it reads into the three answers.
2. **Added labelled runs from new kinds of agents.** Trained only on tool-use and coding runs, it found the first bad step in 12% of failed household-task runs. With 227 labelled runs from two new benchmarks added, it found 44%. Only the scoring layer was retrained in this step; the model itself did not change.
3. **Fine-tuned the model.** LoRA adds a small trained part (20 MB) to the first 12 layers and leaves the original weights unchanged. A first, short run (600 runs) made the answers worse: fine-tuning changed what the model passes to the scoring layer, but the scoring layer was still trained on the old version. The full run trained for two passes over about 1,700 labelled runs, about 50 minutes on a 6 GB GPU. Then the scoring layer was retrained on the new model, with stronger regularisation chosen on validation runs. The chart measures how far the model's confidence is from the true answer, so lower is better: with the same simple scoring layer on all three, the full run scores 1.52 against 1.68 before fine-tuning.

   <picture>
     <source media="(prefers-color-scheme: dark)" srcset="assets/lora-dark.png">
     <img alt="Diagram: inside each of layers 1 to 12, the original weight W stays unchanged and a small trained side path B times A is added; layers 13 to 24 are cut; one vector per step goes to the scoring layer, which gives three answers" src="assets/lora-light.png">
   </picture>

   <picture>
     <source media="(prefers-color-scheme: dark)" srcset="assets/finetune-dark.png">
     <img alt="Bar chart of validation log-loss: before fine-tuning 1.68, short run with the old scoring layer 2.01, full run with the scoring layer retrained 1.52" src="assets/finetune-light.png">
   </picture>

4. **Tested on tasks it never trained on.** No task appears in both training and test. Each final model was scored once and compared with three others: the same model before fine-tuning, a simple word-count classifier, and Jev, a hosted decision model from TypeSafe.

On the test, fine-tuning helped most on coding-agent runs: the first guess is the exact first bad step in 35% of failed runs, against 26% before fine-tuning. On both tool-use and coding runs its confidence is more accurate. No test set showed it worse, so it ships as the default. On new kinds of agents, most of the gain still comes from the labelled runs.

## Results in detail

How often the first guess is the exact first bad step, on failed test runs:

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
python scripts/tag_trace.py trace.json            # prints JSON: has_error, first_error_step, first_error_dist, step_error_probs, n_steps
python scripts/tag_trace.py trace.json --source codetracebench --coverage 0.9   # also prints candidate_steps (the shortlist)
python scripts/tag_trace.py trace.json --model frozen   # the tagger before fine-tuning, instead of the default fine-tuned one
python scripts/tag_trace.py --selfcheck [--model ft|frozen]   # needs local/ data; compares the live pipeline with cached features
```

`--model ft` (default) loads the LoRA adapter in `artifacts/tagger_ft/` with `peft`, needs `flash-linear-attention`, and has no shortlists for the two Who&When sources; use `--model frozen` for those. `--source` is one of `agentprocessbench`, `codetracebench`, `who_and_when`, `who_and_when_pro`. `--coverage` is 0.8 (default) or 0.9. Shortlists are calibrated per source, so they are only returned when `--source` is given.

Input formats (`--format auto` picks one): normalised `{"task", "steps": [{"actor","action","obs"}]}`, an OpenAI-style message list (each assistant turn is one step), and the Who&When `{"question","history"}` format.

<details>
<summary><b>Layout</b>: what each file holds</summary>


| Path | What it holds |
|---|---|
| `MODEL_CARD.md` | What the tagger is, data and licences, test results, limits |
| `artifacts/tagger/` | Frozen tagger (before fine-tuning): fitted heads, TF-IDF vectoriser, `config.json`, `conformal.json` (1.2 MB) |
| `artifacts/tagger_ft/` | Fine-tuned tagger (default): heads, TF-IDF vectoriser, `config.json`, `conformal.json` (in-domain only) and the LoRA adapter `lora.pt` (21.7 MB total) |
| `assets/` | README charts, light and dark, drawn by `scripts/make_figures.py`; `setup*.png`, `recipe*.png` and `lora-*.png` diagrams, with their sources in `assets/diagrams/` |
| `scripts/render.py`, `build_rows.py`, `split_ood.py`, `dl_ctb.py` | Trace renderer, question-row builder, out-of-domain dev/test split, CodeTraceBench download |
| `scripts/eval.py`, `baselines.py`, `jev_judge.py` | Metrics with group-bootstrap CIs, TF-IDF and constant baselines, Jev baseline |
| `scripts/cache_feats.py`, `probe.py`, `probe_final.py`, `probe_p2.py` | Frozen step features, probe heads, near-domain folds |
| `scripts/final_fit.py`, `final_eval.py`, `final_dupcheck.py` | Fit the frozen tagger, its test run, duplicate and leak checks |
| `scripts/train_p3.py`, `ft_run_tail.py`, `ft_backbone.py`, `fla_conv.py` | LoRA fine-tune (first 12 layers), the fine-tuned backbone loader, and fla's Triton conv kernel (about 10% faster) |
| `scripts/controls_ft.py`, `ft_compare.py`, `ft_refit.py`, `head_sweep.py`, `ft_ship.py` | Frozen controls, fine-tune comparison, scoring-layer refit, scoring-layer settings sweep, fit and test of the fine-tuned tagger |
| `scripts/conformal.py`, `export_conformal.py` | Shortlists (conformal first-error sets) and the thresholds in `artifacts/` |
| `scripts/tagger.py`, `tag_trace.py` | Applies the artefacts; the CLI |
| `scripts/make_figures.py` | Writes `results/headline.json` from the result files and draws `assets/` |
| `scripts/*.sh` | WSL runners for the steps below. They assume the repo at `/mnt/d/repo/agent-failure-monitor` and a venv at `~/afm/.venv`; edit the paths for your machine |
| `results/` | Baselines, test runs of both taggers (`final_ship.*`, `ft_ship.*`; the short run's are `ft_ship_v1.*`), val runs, full-run refits (`ft_full_refit*.*`), scoring-layer sweep (`head_sweep.*`), fine-tune comparison, head refit, shortlists, leak checks, `headline.json` |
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
| Fit and test the fine-tuned tagger | `bash ft_ship.sh fit`, then `bash ft_ship.sh test` | `artifacts/tagger_ft/`, `results/ft_ship_val.*`, `results/ft_ship.*` |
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
