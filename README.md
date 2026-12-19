# agent-failure-monitor

A small open decision model (about 0.8B parameters) with trained heads that tag agent traces. It reads a finished trace and answers typed questions with calibrated probabilities: whether the trace contains an error, at which step the first error happened, and how likely each step is to be an error.

Two models ship, each tested once. `F` is a frozen Kev-0.8B feature extractor plus trained heads. `F-ft` (the default) is the same with a LoRA fine-tune of the first 12 layers and heads refit on its features. F-ft is level with F on test (paired differences in `MODEL_CARD.md`); it is the default because it is not worse on any test set.
- In domain it is the best step-level error detector of the methods tried. On unseen agent frameworks it does not transfer, but it works after training on about 100 labelled traces from the same family.
- See `MODEL_CARD.md` for results, data, licences and limits.

## Results

Test, run once per model, first-error Hit@1 (95% CI). Full tables: `results/final_ship.md` (F), `results/ft_ship.md` (F-ft and paired F-ft minus F).

| Test set | F-ft (default) | F (frozen) | TF-IDF + LR | Jev | Best constant step |
|---|---|---|---|---|---|
| CodeTraceBench, error traces | .30 (.22-.39) | .26 (.18-.35) | .15 (.09-.22) | .12 (.07-.17) | - |
| Who&When test half, which step | .29 (.20-.39) | .30 (.21-.40) | .11 (.06-.18) | .25 (.16-.34) | .21 (.13-.29) |
| Who&When Pro test half, which step | .46 (.38-.53) | .44 (.36-.51) | .05 (.02-.09) | .26 (.19-.33) | .12 (.07-.17) |

Candidate step sets (conformal, per source): at an 80% target the in-domain sets (F) hold the first error about 78% of the time with 2.8 steps on AgentProcessBench and 4.2 on CodeTraceBench. The first-k rule needs 5.0 and 15.2 steps for the same coverage. F-ft: .78 / 2.3 and .80 / 4.1. Out-of-domain sets are too large to help, and exist for F only. See `MODEL_CARD.md`.

The two out-of-domain rows use models trained on the dev halves of those sets. A model trained in domain only scores .13 and .12 there.

## Usage

On a Linux (or WSL) venv with a GPU:

```
python scripts/tag_trace.py trace.json            # prints JSON: has_error, first_error_step, first_error_dist, step_error_probs, n_steps
python scripts/tag_trace.py trace.json --source codetracebench --coverage 0.9   # also prints candidate_steps
python scripts/tag_trace.py trace.json --model frozen   # the frozen tagger F instead of the default fine-tuned F-ft
python scripts/tag_trace.py --selfcheck [--model ft|frozen]   # needs local/ data; compares the live pipeline with cached features
```

`--model ft` (default) loads the LoRA adapter in `artifacts/tagger_ft/` with `peft` and has no out-of-domain candidate sets; use `--model frozen` for those. `--source` is one of `agentprocessbench`, `codetracebench`, `who_and_when`, `who_and_when_pro`. `--coverage` is 0.8 (default) or 0.9. The candidate sets are calibrated per source, so they are only returned when `--source` is given. For the two Who&When sources the sets are large.

Input formats (`--format auto` picks one): normalised `{"task", "steps": [{"actor","action","obs"}]}`, an OpenAI-style message list (each assistant turn is one step), and the Who&When `{"question","history"}` format.

Hardware used: an RTX 3050 6GB. Feature extraction takes 0.2-0.3 s per trace; the LoRA fine-tune peaks at about 3 GB.

## Layout

| Path | What it holds |
|---|---|
| `MODEL_CARD.md` | What the tagger is, data and licences, test results, limits |
| `artifacts/tagger/` | F: fitted heads, TF-IDF vectoriser, `config.json`, `conformal.json` (1.2 MB) |
| `artifacts/tagger_ft/` | F-ft: heads, TF-IDF vectoriser, `config.json`, `conformal.json` (in-domain only) and the LoRA adapter `lora.pt` (21.7 MB total) |
| `scripts/render.py`, `build_rows.py`, `split_ood.py`, `dl_ctb.py` | Trace renderer, question-row builder, out-of-domain dev/test split, CodeTraceBench download |
| `scripts/eval.py`, `baselines.py`, `jev_judge.py` | Metrics with group-bootstrap CIs, TF-IDF and constant baselines, Jev baseline |
| `scripts/cache_feats.py`, `probe.py`, `probe_final.py`, `probe_p2.py` | Frozen step features, probe heads, near-domain folds |
| `scripts/final_fit.py`, `final_eval.py`, `final_dupcheck.py` | Fit F, its one test run, duplicate and leak checks |
| `scripts/train_p3.py`, `ft_run_tail.py`, `ft_backbone.py` | LoRA fine-tune (first 12 layers) and the fine-tuned backbone loader |
| `scripts/controls_ft.py`, `ft_compare.py`, `ft_refit.py`, `ft_ship.py` | Frozen controls, fine-tune comparison, head refit, fit and test of F-ft |
| `scripts/conformal.py`, `export_conformal.py` | Conformal first-error sets and the thresholds in `artifacts/` |
| `scripts/tagger.py`, `tag_trace.py` | Applies the artefacts; the CLI |
| `scripts/*.sh` | WSL runners for the steps below. They assume the repo at `/mnt/d/repo/agent-failure-monitor` and a venv at `~/afm/.venv`; edit the paths for your machine |
| `results/` | Baselines, F test run, F-ft val and test runs, fine-tune comparison, head refit, conformal sets, leak checks |
| `local/` | Data, rows, features and predictions (git-ignored) |

## Pipeline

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
| Test F once | `bash run_final.sh final_eval.py`, then `final_dupcheck.py` | `results/final_ship.{md,json}`, `results/final_dupcheck.json` |
| Conformal sets | `python conformal.py`, then `python export_conformal.py` | `results/conformal.*`, `artifacts/tagger/conformal.json` |
| LoRA fine-tune | `bash run_ft_s0.sh` (about 35 min; add `--resume` after an interruption) | checkpoints in `~/afm/runs/ft_s0/` |
| Compare with frozen controls | `bash run_ft_compare_s0.sh` | `results/ft_run_s0_compare.{md,json}` |
| Head refit | `bash ft_refit.sh extract`, then `bash ft_refit.sh eval` | `results/ft_refit.{md,json}` |
| Fit and test F-ft | `bash ft_ship.sh fit`, then `bash ft_ship.sh test` (once) | `artifacts/tagger_ft/`, `results/ft_ship_val.*`, `results/ft_ship.*` |

Rebuilding the rows needs inputs that are not in git:
- `local/data/`: AgentProcessBench, Who&When and the CodeTraceBench manifests.
- The CodeTraceBench artifacts: run `python dl_ctb.py` (about 1,151 files).
- The Who&When Pro alfworld traces, extracted to `local/data/who-when-pro/data_release/text/alfworld`.
- The Kev-0.8B tokenizer: `Qwen/Qwen3.5-0.8B-Base` `tokenizer.json` saved as `local/tok/tokenizer.json`.

## Data and licences

Downloaded datasets go in `local/data/`, which is git-ignored. Sources and licences are listed in `MODEL_CARD.md`.

Warning: in the public Who&When Pro release (`tmpxv7/who-when-pro`), 5,946 of the 6,257 text traces are broken symlinks. Only 311 alfworld traces load.
