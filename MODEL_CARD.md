# agent-failure-monitor: trace tagger

## What it is

A small tagger for finished agent traces. It reads a trace and returns:
- the probability that the trace contains an error,
- a distribution over which step is the first error,
- a per-step error probability.

Two models ship, both on Kev-0.8B (`jaredpalmer/kev-0.8b`: Qwen3.5-0.8B-Base plus the Kev decision-model LoRA). We run the backbone once per trace and take the mean hidden state of each step at layer 12. Three logistic-regression heads and a TF-IDF vectoriser sit on top.

- **F-ft (default, `--model ft`, `artifacts/tagger_ft/`, 21.7 MB of which the LoRA adapter is 20.5 MB):** Kev-0.8B with a LoRA fine-tune of its first 12 layers on ~1.9k labelled traces, then logistic-regression heads refit on the fine-tuned features.
- **F (`--model frozen`, `artifacts/tagger/`, 1.2 MB):** the same recipe on the frozen backbone. No backbone weights are trained.

Run it with `python scripts/tag_trace.py trace.json [--model ft|frozen]` (needs the WSL venv and a GPU; see the README).

## Intended use

- Triage of finished traces from agents like the ones it was trained on: single-agent tool use, coding agents, and multi-agent chats close to Who&When.
- Ranking steps for a human to read first.
- Not for live (mid-run) detection. Not for judging traces from a new agent framework without labelled examples (see Limitations).

## Training data and licences

| Data | Use | Licence |
|---|---|---|
| AgentProcessBench (1,000 traces) | in-domain train | MIT |
| CodeTraceBench, mini-SWE-agent and SWE-agent runs (890 usable traces) | in-domain train | MIT |
| Who&When Pro, alfworld text traces (311 usable, **dev half only**) | near-domain train, weight x7 | CC-BY-4.0 |
| Who&When (184 traces, **dev half only**) | near-domain train, weight x7 | **Unknown.** The dataset card gives none; the paper says MIT. Not verified. |

The final model is fit on 1,322 in-domain traces plus 227 dev-half traces (87 Who&When, 140 Who&When Pro). The test halves and the in-domain test split are never used for fitting. Check the Who&When licence before publishing the artefacts.

Backbone licences (Kev, Qwen3.5-0.8B-Base) have not been checked here.

## Results (test, run once)

First-error Hit@1 with 95% group-bootstrap CIs. Full tables: `results/final_ship.md` (F and baselines), `results/ft_ship.md` (F-ft and paired differences).

| Test set | F-ft (default) | F (frozen) | A (in-domain only) | TF-IDF + LR | Jev (hosted decision model) | Best constant step |
|---|---|---|---|---|---|---|
| AgentProcessBench, error traces | .34 (.23-.47) | .37 (.26-.49) | .34 (.23-.47) | .37 (.25-.50) | .48 (.38-.58) | - |
| CodeTraceBench, error traces | .30 (.22-.39) | .26 (.18-.35) | .26 (.18-.34) | .15 (.09-.22) | .12 (.07-.17) | - |
| AgentProcessBench, step AUROC | .89 (.86-.92) | .89 (.85-.92) | .89 (.85-.92) | .83 (.78-.88) | .82 (.78-.86) | - |
| CodeTraceBench, step AUROC | .86 (.84-.89) | .86 (.84-.88) | .86 (.84-.88) | .82 (.79-.85) | .71 (.68-.75) | - |
| Who&When test half (n=87), which step | .29 (.20-.39) | .30 (.21-.40) | .13 (.07-.21) | .11 (.06-.18) | .25 (.16-.34) | .21 (.13-.29) |
| Who&When Pro test half (n=171), which step | .46 (.38-.53) | .44 (.36-.51) | .12 (.08-.17) | .05 (.02-.09) | .26 (.19-.33) | .12 (.07-.17) |

F-ft minus F, paired 95% group-bootstrap CI (`results/ft_ship.md`):

| Test set | Hit@1 overall | step AUROC | first-error NLL (lower is better) |
|---|---|---|---|
| AgentProcessBench | -.035 [-.090, +.010] | +.005 [-.001, +.010] | -.021 [-.081, +.045] |
| CodeTraceBench | +.032 [.000, +.071] | +.004 [+.001, +.008] | -.076 [-.132, -.021] |
| Who&When test half, which step | -.011 [-.057, +.023] | - | - |
| Who&When Pro test half, which step | +.018 [-.035, +.076] | - | - |

Decision rule, written before the test run: ship F-ft as the default unless it is worse than F by a CI that excludes zero on Hit@1 or step AUROC on any test set. No such difference exists, so F-ft is the default. It is not clearly better either. On CodeTraceBench the NLL (-.076), none-rate and step AUROC (+.004) differences exclude zero, and the Hit@1 interval touches zero. On AgentProcessBench, Hit@1 on clean traces is lower (-.046 [-.096, -.011]); that metric is not in the rule.

The "which step" rows are scored with the gate off and "none" removed, because every out-of-domain trace has an error. "Best constant" is the single step with the most gold labels on the dev halves (step 2 for Who&When, step 3 for Who&When Pro).

## Candidate step sets

Besides the single best guess, the tagger can return a short list of steps that should contain the first error. This is a conformal prediction set. The thresholds are in `artifacts/tagger/conformal.json`. Use them with `tag_trace.py --source S --coverage 0.8|0.9`.

- Method: LAC. A step (or "none") is in the set if its probability is at least 1 - qhat. If no option passes, the top-1 option is returned.
- Calibration is per source, on the in-domain validation rows (AgentProcessBench n=98, CodeTraceBench n=78). Pooling both sources shifted coverage by about 0.07, so the sources are calibrated apart.
- Sets are scored on the test split of each source (n=198 and n=187). Mean size counts "none" as one option. The first-k rule is the smallest "first k steps" set (plus "none") that reaches the same calibration coverage.

| Source, target | F coverage | F mean size | First-k coverage | First-k mean size |
|---|---|---|---|---|
| AgentProcessBench, 80% | .78 | 2.8 | .87 | 5.0 |
| CodeTraceBench, 80% | .78 | 4.2 | .79 | 15.2 |
| AgentProcessBench, 90% | .92 | 4.2 | .95 | 6.9 |
| CodeTraceBench, 90% | .92 | 8.7 | .91 | 20.2 |

- Out-of-domain sets are too large to be useful. On the Who&When and Who&When Pro test halves the median size is 5 and 10 at 80%, and 8 and 17 at 90%. Singleton sets are 1-2%. `tag_trace.py` adds a note to these outputs.
- The out-of-domain sets were calibrated on out-of-fold dev models, not on F. F is stronger than those models, so test coverage was above target (.82 and .92 at 80%; .94 and .98 at 90%).
- The test split was reused after it had been scored. The in-domain coverage numbers are post hoc.
- Sets need the right `--source`. Without it no set is returned.
- F-ft has its own in-domain thresholds (`artifacts/tagger_ft/conformal.json`, calibrated on the same val rows). On the in-domain test split at 80%: AgentProcessBench coverage .78, mean size 2.3; CodeTraceBench .80, 4.1. At 90%: .89 / 3.9 and .90 / 8.1. F-ft has no out-of-domain sets, because calibrating them needs out-of-fold refits. `--model ft --source who_and_when` returns a note instead; use `--model frozen` there.

## Fine-tuning

- **What was trained.** A LoRA (r=16, alpha 32, all linear projections) on the first 12 layers of Kev-0.8B, with the model cut at layer 12. The training mix was the in-domain train traces plus dev folds 1-4 of the Who&When families (fold 0 held out as an out-of-domain monitor). One seed, one run, stopped at 600 traces by the harm rule written beforehand.
- **First run failed.** The heads trained alongside the LoRA stayed where they started, while the features moved. The gate drifted: the share of traces called clean ("none" predicted) went from .42 to .79 on AgentProcessBench, and val first-error NLL rose to 2.0 against 1.68 for the frozen probe (`results/ft_run_s0_compare.md`, `results/ft_refit.md`).
- **Fix.** Refit the heads on the fine-tuned features with the unchanged F recipe (`scripts/ft_refit.py`). The original heads read on the new features give the same harm (val NLL 2.005), so it came from head/feature mismatch, and the refit removes it.
- **Val (n=176 first-error rows, 61 groups), F-ft vs F, same recipe and data** (`results/ft_ship_val.md`): AgentProcessBench Hit@1 .54 vs .53, NLL 1.29 vs 1.34, step AUROC .931 vs .927; CodeTraceBench Hit@1 .41 vs .45, NLL 1.87 vs 1.90, step AUROC .909 vs .908. All inside the intervals.
- **Test vs F.** See the paired table in Results: level overall, with a small gain on CodeTraceBench NLL and step AUROC.
- **Caveats.**
  - One seed and one checkpoint; the checkpoint was the last one the run reached, not the best one.
  - The backbone saw the training traces. The train-val NLL gap of the heads grew from .47 (F recipe, frozen features) to .60 (fine-tuned features), so part of any gain may be familiarity with the training traces rather than better features. On test the gain is small, so this was not tested further.
  - This is the 4th look at the in-domain test split (A, F, conformal calibration, F-ft) and the 2nd at the out-of-domain test halves.
  - F-ft needs the LoRA adapter (20.5 MB) and loads it with `peft`, unmerged. Feature extraction is 0.2-0.3 s per trace on the RTX 3050.
  - No out-of-domain candidate sets for F-ft.

## Evaluation protocol

- Splits are grouped by task (query for AgentProcessBench, task for CodeTraceBench). No task text or rendered trace is shared across splits.
- The out-of-domain sets are cut into dev and test halves by normalised task text (seed 0). Choices were made on dev halves and in-domain validation only.
- Each test set was scored once for each final model (F, then F-ft). The in-domain test split had been scored once before for model A.
- Pass/fail rules were written before each experiment. Several failed. They are reported here.

## Limitations and negative results

- **No zero-shot transfer to a new agent framework.** A model trained only in domain scores at or below a constant-position guess on Who&When and Who&When Pro. More multi-agent training data (CORRECT-Error), label-free centring, a 4B backbone and different pooling did not help.
- **It needs about 100 in-family traces.** The out-of-domain gain appears only after training on labelled traces from the same family.
- **Task types matter.** Held-out ALFWorld "heat" tasks score at chance (.03, n=29).
- **LoRA fine-tuning gave at most a small gain.** Two short pilots did not beat the frozen probe. The later run, with the heads refit, is level with F on test (see Fine-tuning).
- **Who&When is mostly a position test.** Always guessing step 2 scores .21 on its test half, close to F and Jev.
- **The gate is not tested out of domain.** Out-of-domain traces all contain an error.
- **In domain, F is not clearly better than A or TF-IDF + LR at finding the first error.** It leads on step AUROC and on CodeTraceBench. Jev is better on AgentProcessBench error traces.
- **Out-of-domain dev halves were made after the full sets had been seen** during earlier experiments. Model choices used only the dev halves, but the split is not fully clean.
- **Pass/fail-only training did not localise the error.** Training a step scorer from the trace-level label only (multiple-instance learning) raised trace AUROC on CodeTraceBench (.43 to .67) but not step AUROC (.70 to .68) or Hit@1 (near zero). It learned a trace-level signal, not where the error is. The upper bound was weak: the same linear scorer with step labels reached only .10 Hit@1, so this is not a strong test.
- Small test sets. Intervals are wide.
- Long traces lose their oldest tokens beyond 8,192.
- Labels mean different things per source (ineffective step, incorrect step, decisive error). The target is "the first error step".
