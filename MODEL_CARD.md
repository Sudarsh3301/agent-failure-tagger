# agent-failure-tagger: model card

## What it is

A small tagger for finished AI-agent traces. It reads a trace and returns:
- the probability that the trace contains an error (the "gate"),
- a probability for each step that it is the first error,
- a per-step error probability,
- optionally, a short list of steps that holds the first error at a target rate.

Two models ship. Both use the backbone Kev-0.8B (`jaredpalmer/kev-0.8b`: Qwen3.5-0.8B-Base plus the Kev decision-model LoRA), cut to its first 12 layers. The backbone reads the trace once. Each step becomes the mean of its tokens' hidden states at layer 12. Three logistic-regression heads and a TF-IDF vectoriser sit on top.

- **Fine-tuned tagger (default; `--model ft`; `artifacts/tagger_ft/`; 21.7 MB, of which the LoRA adapter is 20.5 MB).** The backbone has a LoRA fine-tune of its 12 layers. The heads were fitted again on the fine-tuned step vectors. The logs and result files call this model "F-ft".
- **Frozen tagger (`--model frozen`; `artifacts/tagger/`; 1.2 MB).** The same recipe on the unchanged backbone. The logs call it "F".

Run it with `python scripts/tag_trace.py trace.json [--model ft|frozen]`. It needs the WSL venv and a GPU (see the README). The terms used here (Hit@1, step AUROC, NLL, gate, none-rate, short list) are explained in [Terms](#terms) at the end.

## Intended use

- Triage of finished traces from agents like the ones it was trained on: single-agent tool use, coding agents, and multi-agent chats close to Who&When.
- Ranking steps, so that a person reads the likely failure first.
- Not for live (mid-run) detection. Not for traces from a new agent framework without labelled examples from it (see Limitations).

## Training data and licences

| Data | Use | Licence |
|---|---|---|
| AgentProcessBench (1,000 traces) | in-domain train | MIT |
| CodeTraceBench, mini-SWE-agent and SWE-agent runs (890 usable traces) | in-domain train | MIT |
| Who&When Pro, alfworld text traces (311 usable, **dev half only**) | near-domain train, weight x7 | CC-BY-4.0 |
| Who&When (184 traces, **dev half only**) | near-domain train, weight x7 | **Unknown.** The dataset card gives none; the paper says MIT. Not verified. |

The heads of both taggers are fit on 1,322 in-domain traces plus all 227 dev-half traces (87 Who&When, 140 Who&When Pro). The LoRA fine-tune trained on the same 1,322 in-domain traces plus 184 of the dev-half traces; 43 dev traces (fold 0) were held out to watch for harm out of domain. The test halves and the in-domain test split are never used for fitting. Check the Who&When licence before publishing the artefacts.

Backbone licences (Kev, Qwen3.5-0.8B-Base) have not been checked here.


## Results (test sets)

First-error Hit@1 with 95% group-bootstrap CIs. Full tables: `results/ft_ship.md` (fine-tuned against frozen) and `results/final_ship.md` (frozen tagger and baselines). "In-domain only" is the frozen recipe trained without any Who&When traces ("A" in the logs).

| Test set | Fine-tuned (default) | Frozen | In-domain only | TF-IDF + LR | Jev (hosted decision model) | Best constant step |
|---|---|---|---|---|---|---|
| AgentProcessBench, traces with an error | .36 (.26-.48) | .37 (.26-.49) | .34 (.23-.47) | .37 (.25-.50) | .48 (.38-.58) | - |
| CodeTraceBench, traces with an error | .35 (.26-.44) | .26 (.18-.35) | .26 (.18-.34) | .15 (.09-.22) | .12 (.07-.17) | - |
| AgentProcessBench, step AUROC | .89 (.86-.92) | .89 (.85-.92) | .89 (.85-.92) | .83 (.78-.88) | .82 (.78-.86) | - |
| CodeTraceBench, step AUROC | .87 (.85-.89) | .86 (.84-.88) | .86 (.84-.88) | .82 (.79-.85) | .71 (.68-.75) | - |
| Who&When test half (n=87), which step | .30 (.21-.40) | .30 (.21-.40) | .13 (.07-.21) | .11 (.06-.18) | .25 (.16-.34) | .21 (.13-.29) |
| Who&When Pro test half (n=171), which step | .49 (.42-.56) | .44 (.36-.51) | .12 (.08-.17) | .05 (.02-.09) | .26 (.19-.33) | .12 (.07-.17) |

Fine-tuned minus frozen, paired 95% group-bootstrap CI (`results/ft_ship.md`):

| Test set | Hit@1 overall | Hit@1, traces with an error | Step AUROC | First-error NLL (lower is better) |
|---|---|---|---|---|
| AgentProcessBench | +.000 [-.055, +.046] | -.009 [-.080, +.054] | +.006 [-.001, +.015] | **-.154 [-.245, -.066]** |
| CodeTraceBench | **+.075 [+.021, +.132]** | **+.088 [+.017, +.161]** | **+.012 [+.005, +.018]** | **-.202 [-.263, -.143]** |
| Who&When test half, which step | +.000 [-.069, +.069] | - | - | - |
| Who&When Pro test half, which step | +.047 [-.018, +.117] | - | - | - |

The fine-tuned tagger also separates error traces from clean traces better (gate AUROC +.044 [+.016, +.074] on AgentProcessBench, +.031 [+.006, +.060] on CodeTraceBench). Ship rule, written before the test run: the fine-tuned tagger is the default unless it is worse than the frozen tagger by a CI that excludes zero on Hit@1 or step AUROC on any test set. It is worse on none, and better on CodeTraceBench.

The "which step" rows are scored with the gate off and "none" removed, because every out-of-domain trace has an error. "Best constant step" is the single step with the most gold labels on the dev halves (step 2 for Who&When, step 3 for Who&When Pro).

## Short lists (candidate step sets)

Besides its single best guess, the tagger can return a short list of steps that should contain the first error. This is a conformal prediction set. Use `tag_trace.py --source S --coverage 0.8|0.9`.

- Method: LAC. A step (or "none") is in the set if its probability is at least 1 - qhat. If no option passes, the top-1 option is returned.
- Calibration is per source, on the in-domain validation rows (AgentProcessBench n=98, CodeTraceBench n=78). Pooling both sources shifted coverage by about 0.07, so the sources are calibrated apart.
- Sets are scored on the test split of each source (n=198 and n=187). Mean size counts "none" as one option. "First k steps" is the smallest set of the first k steps (plus "none") that reaches the same coverage on the calibration rows.

| Source, target | Fine-tuned: coverage / mean size | Frozen: coverage / mean size | First k steps: coverage / mean size |
|---|---|---|---|
| AgentProcessBench, 80% | .77 / 2.1 | .78 / 2.8 | .87 / 5.0 |
| CodeTraceBench, 80% | .77 / 3.2 | .78 / 4.2 | .79 / 15.2 |
| AgentProcessBench, 90% | .94 / 3.8 | .92 / 4.2 | .95 / 6.9 |
| CodeTraceBench, 90% | .91 / 7.0 | .92 / 8.7 | .91 / 20.2 |

- The fine-tuned tagger's sets are smaller, but at the 80% target its coverage is a little below target (.77). Its thresholds are in `artifacts/tagger_ft/conformal.json`.
- Only the frozen tagger has out-of-domain sets (`artifacts/tagger/conformal.json`), because calibrating them needs out-of-fold refits. `--model ft --source who_and_when` returns a note instead; use `--model frozen` there.
- Out-of-domain sets are too large to be useful. On the Who&When and Who&When Pro test halves the median size is 5 and 10 at 80%, and 8 and 17 at 90%. Singleton sets are 1-2%. `tag_trace.py` adds a note to these outputs.
- The out-of-domain sets were calibrated on out-of-fold dev models, not on the frozen tagger. The frozen tagger is stronger than those models, so test coverage was above target (.82 and .92 at 80%; .94 and .98 at 90%).
- The test split was reused after it had been scored. The in-domain coverage numbers are post hoc.

## Fine-tuning

- **What was trained.** A LoRA (r=16, alpha 32, all linear projections) on the 12 layers of the cut backbone. Data: the 1,322 in-domain train traces plus 184 Who&When dev-half traces (x2). Two passes: 3,380 traces, about 420 optimizer steps at 8 traces per step. LoRA lr 1e-4, head lr 1e-3, cosine schedule, 8,192-token cap, seed 0. It took about 50 minutes on an RTX 3050 laptop GPU (0.82 s per trace), with fla's Triton conv kernel (about 10% faster than the PyTorch path). Script: `scripts/run_ft_full.sh`.
- **Heads.** The shipped heads are not the ones trained with the LoRA. After the fine-tune, the frozen tagger's recipe was fitted again on the fine-tuned step vectors. A sweep of 19 settings on validation data (`results/head_sweep.md`) chose stronger regularisation than the frozen tagger uses: C 0.3 for the step heads (was 1) and C 0.003 for the gate (was 0.01), with the hidden-feature weight unchanged at 0.05. On val this lowered first-error NLL from 1.507 to 1.446.
- **Checkpoint.** The last checkpoint. The end of the first pass and trace 2,535 were within .008 val NLL of it (`results/ft_full_refit*.md`). The second pass did not improve val; it mainly lowered train loss.
- **Validation** (`results/ft_ship_val.md`; optimistic, because the head settings and the checkpoint were chosen on it). Fine-tuned against frozen: AgentProcessBench NLL 1.196 against 1.336 and Hit@1 .60 against .53; CodeTraceBench NLL 1.737 against 1.895 and Hit@1 .47 against .45; step AUROC .927 / .913 against .927 / .908.
- **Earlier attempts.** Two short LoRA pilots and a first full attempt gave no clear gain. The first attempt stopped after 600 traces (about 75 optimizer steps), because a harm rule fired. Its results are kept in `results/ft_ship_v1.md`; it was level with the frozen tagger on test.
- **Caveats.**
  - One seed.
  - The backbone memorised its training traces. Train first-error NLL is about 0.49, against 1.51 on val; for the frozen recipe it is 1.09 against 1.56. Raw probabilities on new traces can therefore be overconfident. The short lists are calibrated on held-out val, which protects their coverage.
  - On val, the fine-tune did not clear the success rule written before it ran (the CI of the val NLL gain against the frozen recipe included zero). It was shipped because the test run under the ship rule above shows a clear gain.
  - This was the 5th look at the in-domain test split (in-domain only model, frozen tagger, short-list calibration, first fine-tune, this fine-tune) and the 3rd at the out-of-domain test halves.
  - The fine-tuned tagger needs the LoRA adapter (20.5 MB), loads it with `peft` unmerged, and needs `flash-linear-attention`. Step vectors take 0.2-0.3 s per trace on the RTX 3050.

## Evaluation protocol

- Splits are grouped by task (query for AgentProcessBench, task for CodeTraceBench). No task text or rendered trace is shared across splits.
- The out-of-domain sets are cut into dev and test halves by normalised task text (seed 0). Choices were made on dev halves and in-domain validation only.
- Each test set was scored once for each final model: the in-domain only model, the frozen tagger, the first fine-tune and the current fine-tune.
- Pass/fail rules were written before each experiment. Several failed. They are reported here.

## Limitations and negative results

- **No zero-shot transfer to a new agent framework.** A model trained only in domain scores at or below a constant-position guess on Who&When and Who&When Pro. More multi-agent training data (CORRECT-Error), label-free centring, a 4B backbone and different pooling did not help.
- **It needs about 100 in-family traces.** The out-of-domain gain appears only after training on labelled traces from the same family.
- **Task types matter.** Held-out ALFWorld "heat" tasks score at chance (.03, n=29).
- **Fine-tuning helps in domain, not out of domain.** The fine-tuned tagger is better than the frozen tagger on both in-domain test sets. On the Who&When test half it is level (.000), and on Who&When Pro the gain (+.047) has a CI that includes zero. Two short pilots and a first run that stopped after 600 traces gave no clear gain.
- **Who&When is mostly a position test.** Always guessing step 2 scores .21 on its test half, close to both taggers and Jev.
- **The gate is not tested out of domain.** Out-of-domain traces all contain an error.
- **On AgentProcessBench, neither tagger beats TF-IDF + LR at finding the first error** (.36-.37 Hit@1 on traces with an error for all three), and Jev is better (.48). The taggers lead on step AUROC and on CodeTraceBench.
- **Out-of-domain dev halves were made after the full sets had been seen** during earlier experiments. Model choices used only the dev halves, but the split is not fully clean.
- **Pass/fail-only training did not localise the error.** Training a step scorer from the trace-level label only (multiple-instance learning) raised trace AUROC on CodeTraceBench (.43 to .67) but not step AUROC (.70 to .68) or Hit@1 (near zero). It learned a trace-level signal, not where the error is. The upper bound was weak: the same linear scorer with step labels reached only .10 Hit@1, so this is not a strong test.
- Small test sets. Intervals are wide.
- Long traces lose their oldest tokens beyond 8,192.
- Labels mean different things per source (ineffective step, incorrect step, decisive error). The target is "the first error step".

## Terms

| Term | Meaning |
|---|---|
| First error step | The first step that the dataset labels as wrong: an ineffective step (AgentProcessBench), an incorrect step (CodeTraceBench), or the decisive error (Who&When). The README calls it the "first bad step". |
| Hit@1 | Share of traces where the model's top-ranked step is the true first error. On traces with no error, the right answer is "no error". |
| Step AUROC | How well the per-step error probabilities rank wrong steps above correct steps. 0.5 is chance and 1.0 is perfect. |
| NLL | Negative log-likelihood (log-loss) of the true first-error step under the model's probabilities. Lower means better-calibrated probabilities. The README calls it "confidence error". |
| Gate (`has_error`) | The model's probability that the trace contains any error. The **none-rate** is the share of traces that the model calls error-free. |
| Short list (candidate set) | A set of steps built by conformal prediction (the LAC method), calibrated to contain the first error at a target rate such as 80% or 90%. |
| Heads (scoring layer) | The three logistic-regression models on top of the backbone: per-step error, first-error position, gate. |
| Frozen tagger ("F") | The unchanged backbone with trained heads. |
| Fine-tuned tagger ("F-ft") | The same, with a LoRA fine-tune of the backbone. The default. |
| In-domain only ("A") | The frozen recipe trained without any Who&When traces. |
| Kev-0.8B | The backbone: Qwen3.5-0.8B-Base with the Kev decision-model LoRA (`jaredpalmer/kev-0.8b`). |
| Jev | A hosted decision model (TypeSafe), used as a judge baseline that reads the same rendered trace. |
| In domain / out of domain | In domain: AgentProcessBench and CodeTraceBench, the training sources. Out of domain: Who&When and Who&When Pro, from other agent frameworks. |
| Dev half / test half | Each out-of-domain set is split by task. Models may train on the dev half; the test half is used only for final scores. |
