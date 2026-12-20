# agent-failure-tagger: model card

## What it is

A small tagger for finished AI-agent traces. It does two jobs. **Start here** predicts the first error step. **Flag** says whether the run is bad (the run failed). It reads a trace and returns:
- the probability that the trace contains an error (the "gate", output `has_error`),
- a probability for each step that it is the first error,
- a per-step error probability,
- the Flag (output `flag`, v3 fine-tuned model only): the probability that the run failed. It is the model's error flag combined with a text classifier that reads the last two steps (a logistic-regression stack with log trace length and the source as extra inputs),
- optionally, a short list of steps that holds the first error at a target rate.

Two models ship, plus the previous v2 for comparison. Both use the backbone Kev-0.8B (`jaredpalmer/kev-0.8b`: Qwen3.5-0.8B-Base plus the Kev decision-model LoRA), cut to its first 12 layers. The backbone reads the trace once. Each step becomes the mean of its tokens' hidden states at layer 12. Three logistic-regression heads and a TF-IDF vectoriser sit on top.

- **Fine-tuned tagger v3 (default; `--model ft`; `artifacts/tagger_ft/`; about 22 MB, of which the LoRA adapter is 20.5 MB).** The backbone has a LoRA fine-tune of its 12 layers. The heads were fitted again on the fine-tuned step vectors, with Who&When Pro training traces added, and the Flag stack was fitted on top. The previous version, v2 (previous release), has the same adapter and heads fitted without the Who&When Pro training traces and without the Flag stack. The logs and result files call the fine-tuned model "F-ft".
- **Frozen tagger (`--model frozen`; `artifacts/tagger/`; 1.2 MB).** The same recipe on the unchanged backbone. The logs call it "F".

The v3 model files are also on Hugging Face: [JoyboyXoXo/agent-failure-tagger](https://huggingface.co/JoyboyXoXo/agent-failure-tagger).

Run it with `python scripts/tag_trace.py trace.json [--model ft|frozen]`. It needs the WSL venv and a GPU (see the README). The terms used here (Start here, Flag, Hit@1, step AUROC, NLL, gate, none-rate, short list) are explained in [Terms](#terms) at the end.

## Intended use

- Triage of finished traces from agents like the ones it was trained on: single-agent tool use, coding agents, and multi-agent chats close to Who&When.
- Ranking steps, so that a person reads the likely failure first.
- Not for live (mid-run) detection. Not for traces from a new agent framework without labelled examples from it (see Limitations).

## Training data and licences

| Data | Use | Licence |
|---|---|---|
| AgentProcessBench (1,000 traces; `LulaCola/AgentProcessBench`) | in-domain train | MIT (dataset card) |
| CodeTraceBench, mini-SWE-agent and SWE-agent runs (890 usable traces; `NJU-LINK/CodeTraceBench`) | in-domain train | MIT (dataset card) |
| CodeTraceBench, Terminus2 runs (923 runs, same dataset) | zero-shot test only (`scripts/t2_eval.py`) | MIT (the CodeTraceBench dataset card; the licence of the upstream Terminus2 project was not checked) |
| Who&When Pro, alfworld text traces (311 usable, old public release `tmpxv7/who-when-pro`, **dev half only**) | near-domain train, weight x7 (v2, frozen and v3) | CC-BY-4.0 (dataset card) |
| Who&When Pro, official release (`Leoxx/whowhen_pro`, `results/wwp_gate.md`), train split: 4,265 traces after dropping 221 that share a task with the old test set | near-domain train, weight x1 (v3 only) | CC-BY-4.0 (dataset card metadata) |
| Who&When (184 traces, **dev half only**) | near-domain train, weight x7 | **Not stated by the dataset authors** (`Kevin355/Who_and_When`: the Hugging Face card has no licence field). A code repository of the paper's first author carries an MIT licence; that it covers the data is not verified. |

The heads of v2 and of the frozen tagger are fit on 1,322 in-domain traces plus all 227 dev-half traces (87 Who&When, 140 old Who&When Pro). The v3 heads are fit on 1,322 in-domain traces, plus all 227 dev-half traces (87 Who&When, 140 old Who&When Pro) at weight 7, plus 4,265 official Who&When Pro training traces at weight 1. The v3 Flag stack is fitted on out-of-fold scores of the same training data (5 folds, grouped by task). The LoRA fine-tune trained on the same 1,322 in-domain traces plus 184 of the dev-half traces; 43 dev traces (fold 0) were held out to watch for harm out of domain. The test halves and the in-domain test split are never used for fitting.

Licences were read from the dataset cards on Hugging Face on 21 Dec 2026. No dataset is redistributed in this repository, except one short AgentProcessBench trace in `examples/` (MIT). The artefacts contain fitted models, not data. Because the Who&When licence is not stated, check it before reusing the Who&When-trained artefacts commercially.

Backbone licences (Kev, Qwen3.5-0.8B-Base) have not been checked here.


## Results, v3 (test sets)

Scored with `scripts/ft_ship_v3.py test` (`results/ft_ship_v3.md`). The same code was first run on validation and development data, not test data. Intervals are 95% intervals: group bootstrap for single numbers; for differences, a paired bootstrap of v3 minus v2 with the same resamples, 2,000 resamples. "No change" means the interval of the difference includes 0. The decisions about the Who&When Pro training data, the Flag stack and the head settings were made on validation data and dev halves. The Flag stack variant was picked on validation.

### Start here, in domain

Traces with an error whose first-error step is visible; the model picks one step (never "no error"). Hit@1: top step is the first error. Top-3: first error is in the top 3. Start@2: top step is the first error or up to 2 steps before it. Steps read: from the top step to the first error (the whole trace if the top step is after it); lower is better.

| Test set | n | Metric | v2 | v3 | v3 - v2 [95% CI] |
|---|---|---|---|---|---|
| AgentProcessBench | 111 | Hit@1 | .505 [.407, .607] | .495 [.385, .610] | -.009 [-.064, +.053], no change |
| | | Top-3 | .829 [.750, .897] | .838 [.774, .899] | +.009 [-.036, +.056], no change |
| | | Start@2 | .631 [.545, .720] | .613 [.508, .716] | -.018 [-.081, +.049], no change |
| | | Steps read | 3.64 [2.83, 4.50] | 4.03 [3.06, 5.05] | +0.39 [-0.14, +0.93], no change |
| CodeTraceBench | 137 | Hit@1 | .489 [.397, .587] | .453 [.355, .567] | -.036 [-.096, +.024], no change |
| | | Top-3 | .723 [.646, .807] | .701 [.615, .795] | -.022 [-.066, +.020], no change |
| | | Start@2 | .540 [.444, .641] | .518 [.424, .629] | -.022 [-.083, +.043], no change |
| | | Steps read | 7.93 [6.08, 9.88] | 8.19 [6.27, 10.02] | +0.26 [-0.86, +1.26], no change |

These numbers use a different Start here definition from the older Hit@1 tables below, which count a miss when the model's top answer is "no error". The v2 numbers were recomputed with the same code and the old Hit@1 of v2 was reproduced to the last digit.

### Flag, in domain

AUROC. v2: the model's error flag alone. v3: the Flag (model flag + last-2-steps text classifier, a stack trained per label). "v3 gate" is the v3 error flag without the text classifier.

| Label | Test set | n (positives) | v2 flag | v3 gate | v3 Flag | v3 Flag - v2 flag [95% CI] |
|---|---|---|---|---|---|---|
| Run failed | AgentProcessBench | 192 (91) | .742 [.659, .811] | .736 [.654, .805] | .783 [.709, .846] | +.042 [+.003, +.081], better |
| | CodeTraceBench | 187 (112) | .698 [.591, .794] | .697 [.587, .796] | .838 [.760, .909] | +.140 [+.049, +.246], better |
| | Pooled | 379 (203) | .721 [.658, .780] | .716 [.655, .775] | .817 [.765, .864] | +.096 [+.044, +.152], better |
| Has an error | AgentProcessBench | 198 (111) | .771 [.694, .840] | .753 [.679, .818] | .767 [.694, .831] | -.003 [-.024, +.017], no change |
| | CodeTraceBench | 187 (137) | .759 [.672, .835] | .714 [.617, .794] | .702 [.601, .787] | -.057 [-.097, -.020], worse |
| | Pooled | 385 (248) | .766 [.708, .818] | .736 [.679, .788] | .751 [.696, .802] | -.015 [-.038, +.007], no change |

- The gain is the text classifier: v3 Flag minus v3 gate on "run failed" is +.101 [+.050, +.154] pooled. The v3 gate alone is level with v2 on "run failed" (-.005 [-.023, +.014]).
- The v3 error flag on its own is worse than v2 on "has an error" (pooled -.030 [-.047, -.013]; CodeTraceBench -.045 [-.077, -.015]). The `has_error` output of the tagger is this flag, so it is a little weaker in v3. The first-error probabilities use it as the "no error" probability. The Start here table above does not use it.
- A Flag threshold has not been calibrated on the test split. On validation, at 90% recall of failed runs, the stack flags 76% of traces at precision .70 (the gate alone: 77% at .69; prevalence .59).
- The Flag takes the source as an input (CodeTraceBench or not). `tag_trace.py` needs `--source` to set it; without it the trace is treated as not CodeTraceBench.

### Who&When Pro (alfagent excluded); matches a text baseline, not claimed as model skill

Scores: first-error Hit@1 / Start@2 on 1,237 test traces. alfagent is excluded (61 traces): each alfagent trace in the Who&When Pro split has the same task and 0.9 or more word overlap in the steps with an older Who&When Pro trace (the list is kept with the local data, not in git). The rule is the best train-fitted rule for each framework (fitted on the Who&When Pro training split). The TF-IDF baseline is TF-IDF of the step text, position and length features and the framework, as a logistic regression fitted on the same training split (it saw the 221 traces that the model's training dropped). The gate is off, because every trace has an error. v2 is context only: it was not trained on the Who&When Pro training split.

| Framework | n | Rule | Rule (Hit@1 / Start@2) | TF-IDF baseline | v3 | v2 (context) |
|---|---|---|---|---|---|---|
| debate | 83 | const=4 | .241 / .422 | .639 / .735 | .578 / .747 | .096 / .578 |
| dylan | 20 | const=5 | .150 / .350 | .400 / .650 | .400 / .450 | .050 / .200 |
| macnet | 57 | first step | .596 / 1.000 | .754 / .754 | .719 / .789 | .544 / .596 |
| magentic-one | 155 | const=16 | .535 / .535 | .768 / .813 | .735 / .787 | .271 / .703 |
| mathchat | 178 | last step | .770 / .770 | .837 / .837 | .888 / .927 | .163 / .781 |
| metagpt | 13 | first step | .923 / 1.000 | .923 / 1.000 | .846 / .923 | .615 / .692 |
| smolagents | 731 | const=4 | .544 / .673 | .874 / .886 | .822 / .897 | .393 / .691 |
| **All** | 1,237 | - | .555 / .666 | .827 / .851 | .793 / .866 | .328 / .686 |

Pooled differences (paired bootstrap by trace):

| Comparison | Hit@1 | Start@2 |
|---|---|---|
| v3 - best rule | +.238 [+.209, +.267], better | +.200 [+.171, +.227], better |
| v3 - TF-IDF baseline | -.034 [-.057, -.011], worse | +.015 [-.004, +.033], no change |
| TF-IDF baseline - best rule | +.272 [+.242, +.300] | +.185 [+.157, +.211] |

What this shows: v3 beats position rules, and a plain text classifier does as well. The model is not shown to add anything over the text on this data. Per framework the picture is mixed: v3 is ahead of the text baseline on Start@2 in debate, macnet, mathchat and smolagents and behind it in dylan and magentic-one, and the per-framework samples are small (dylan 20, metagpt 13). The macnet "first step" rule has Start@2 1.000 against v3's .789; no rule override was applied (the pre-set rule fails it on Hit@1; see `results/dedup_flag_eval.md`).

### Terminus2, zero-shot

Terminus2 runs (CodeTraceBench; never used for training or tuning). 186 traces with an error and a visible first-error step (212 runs in `results/t2_eval.md`; 26 have the first error in a cut-out region). Same rows, features and metrics as `results/t2_eval.md`, which v2 reproduces exactly. Point (95% CI).

| Subset | Model | First-error Hit@1 (gate on) | Which-step Hit@1 (gate off) | First-error NLL | Step AUROC |
|---|---|---|---|---|---|
| All (n=186) | v2 | .15 (.09-.21) | .27 (.20-.35) | 3.230 | .78 (.75-.82) |
| | v3 | .20 (.14-.27) | .28 (.21-.34) | 3.296 | .78 (.75-.82) |
| Tasks seen with other agents (n=165) | v2 | .15 (.09-.21) | .25 (.19-.33) | 3.288 | .79 (.75-.82) |
| | v3 | .18 (.12-.25) | .27 (.20-.34) | 3.361 | .79 (.75-.82) |
| New tasks (n=21) | v2 | .19 (.05-.35) | .43 (.17-.70) | 2.774 | .77 (.68-.85) |
| | v3 | .38 (.16-.62) | .38 (.16-.62) | 2.785 | .77 (.68-.85) |

v3 minus v2, all traces, paired: Hit@1 gate on +.054 [+.006, +.103] (better); which-step Hit@1 +.005 [-.038, +.048] (no change); step AUROC +.000 [-.000, +.001] (no change). The new-task subset is 21 traces; its differences include 0 (gate on +.190 [-.048, +.421]; gate off -.048 [-.222, +.105]). The kept runs may be easier than the 711 dropped runs. Zero-shot use on a new agent framework stays weak: the tagger finds the first error in about 1 of 5 traces, and step AUROC is .78.

### Old Who&When test half (n=87, which step, gate off)

| Metric | v2 | v3 | v3 - v2 |
|---|---|---|---|
| Hit@1 | .299 [.207, .402] | .207 [.126, .287] | -.092 [-.184, +.000], no change |
| Top-3 | .586 [.483, .690] | .471 [.379, .575] | -.115 [-.207, -.023], worse |
| Start@2 | .483 [.379, .586] | .402 [.299, .506] | -.080 [-.218, +.046], no change |
| Steps read | 11.4 [7.1, 16.3] | 10.1 [7.1, 13.6] | -1.32 [-4.99, +1.35], no change |

v3 is lower than v2 on Hit@1 and Top-3 here, and level on the rest (Hit@1 is borderline). The cause was not tested. An open hypothesis: the 4,265 Who&When Pro traces at weight 1 may dilute the Who&When signal. One check turned up a possible overlap: 5 of the 181 old Who&When test traces have the same task text as a Who&When Pro training trace (GAIA tasks, magentic-one runs). That is a task-level overlap in v3's training data; it did not help on this half (v3 is lower), and it was not removed.

### In-domain short lists on test (v3, thresholds recalibrated on validation)

| Source, target | Coverage | Mean size | Median size | Singletons | n |
|---|---|---|---|---|---|
| AgentProcessBench, 80% | .773 | 2.32 | 2 | .20 | 198 |
| AgentProcessBench, 90% | .919 | 3.54 | 3 | .05 | 198 |
| CodeTraceBench, 80% | .770 | 3.65 | 4 | .03 | 187 |
| CodeTraceBench, 90% | .936 | 8.89 | 9 | .00 | 187 |

## Results of the previous model, v2 (test sets)

These are the v2 results as scored on 19 Dec; the frozen tagger, baselines and Jev were not re-run for v3. The Hit@1 here is the older, stricter version (a miss when the top answer is "no error"). The simple rules (no model) were scored separately on the in-domain test split: `results/rules_test.md`.

### Results in detail, v2 (previous release)

How often the first guess is the exact first bad step, on failed test runs, with the v2 model. These tables use the older score, which counts a miss when the model's top answer is "no error". The v3 tables above make the model always pick a step, so the same v2 model shows .49 and .51 there (coding and tool-use) and 35% and 36% here.

| Test runs | Fine-tuned (this model) | Before fine-tuning | Word-count classifier | Jev (hosted) |
|---|---|---|---|---|
| Coding agents (CodeTraceBench, 137 failed runs) | **35%** | 26% | 15% | 12% |
| Tool-use agents (AgentProcessBench, 111 failed runs) | 36% | 37% | 37% | **48%** |
| Multi-agent assistants (Who&When, 87 failed runs) | 30% | 30% | 11% | 25% |
| Household-task agent (Who&When Pro, 171 failed runs) | **49%** | 44% | 5% | 26% |

In the two Who&When rows, every run failed, the model is told so, and it only picks the step. The word-count classifier and Jev did not get the labelled Who&When runs. Jev is best on tool-use runs. Intervals and the full tables are below.

First-error Hit@1 with 95% group-bootstrap CIs. Full table of v2 against frozen: `results/ft_ship_v2.md`. The frozen-tagger and baseline test runs behind the other columns are not in this copy. "In-domain only" is the frozen recipe trained without any Who&When traces ("A" in the logs).

| Test set | v2 fine-tuned | Frozen | In-domain only | TF-IDF + LR | Jev (hosted decision model) | Best constant step |
|---|---|---|---|---|---|---|
| AgentProcessBench, traces with an error | .36 (.26-.48) | .37 (.26-.49) | .34 (.23-.47) | .37 (.25-.50) | .48 (.38-.58) | - |
| CodeTraceBench, traces with an error | .35 (.26-.44) | .26 (.18-.35) | .26 (.18-.34) | .15 (.09-.22) | .12 (.07-.17) | - |
| AgentProcessBench, step AUROC | .89 (.86-.92) | .89 (.85-.92) | .89 (.85-.92) | .83 (.78-.88) | .82 (.78-.86) | - |
| CodeTraceBench, step AUROC | .87 (.85-.89) | .86 (.84-.88) | .86 (.84-.88) | .82 (.79-.85) | .71 (.68-.75) | - |
| Who&When test half (n=87), which step | .30 (.21-.40) | .30 (.21-.40) | .13 (.07-.21) | .11 (.06-.18) | .25 (.16-.34) | .21 (.13-.29) |
| Who&When Pro test half (n=171), which step | .49 (.42-.56) | .44 (.36-.51) | .12 (.08-.17) | .05 (.02-.09) | .26 (.19-.33) | .12 (.07-.17) |

v2 minus frozen, paired 95% group-bootstrap CI (`results/ft_ship_v2.md`):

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
- Sets are scored on the test split of each source (n=198 and n=187). The table is v2 (fine-tuned column) and the frozen tagger; the v3 numbers are in the v3 results above (coverage .77 / 2.3 steps and .77 / 3.7 at 80%; .92 / 3.5 and .94 / 8.9 at 90%). Mean size counts "none" as one option. "First k steps" is the smallest set of the first k steps (plus "none") that reaches the same coverage on the calibration rows.

| Source, target | Fine-tuned: coverage / mean size | Frozen: coverage / mean size | First k steps: coverage / mean size |
|---|---|---|---|
| AgentProcessBench, 80% | .77 / 2.1 | .78 / 2.8 | .87 / 5.0 |
| CodeTraceBench, 80% | .77 / 3.2 | .78 / 4.2 | .79 / 15.2 |
| AgentProcessBench, 90% | .94 / 3.8 | .92 / 4.2 | .95 / 6.9 |
| CodeTraceBench, 90% | .91 / 7.0 | .92 / 8.7 | .91 / 20.2 |

- The v2 fine-tuned tagger's sets are smaller, but at the 80% target its coverage was a little below target (.77). v3's thresholds are recalibrated on validation and are in `artifacts/tagger_ft/conformal.json`.
- Only the frozen tagger has out-of-domain sets (`artifacts/tagger/conformal.json`), because calibrating them needs out-of-fold refits. `--model ft --source who_and_when` returns a note instead; use `--model frozen` there.
- Out-of-domain sets are too large to be useful. On the Who&When and Who&When Pro test halves the median size is 5 and 10 at 80%, and 8 and 17 at 90%. Singleton sets are 1-2%. `tag_trace.py` adds a note to these outputs.
- The out-of-domain sets were calibrated on out-of-fold dev models, not on the frozen tagger. The frozen tagger is stronger than those models, so test coverage was above target (.82 and .92 at 80%; .94 and .98 at 90%).

## Fine-tuning

- **What was trained.** A LoRA (r=16, alpha 32, all linear projections) on the 12 layers of the cut backbone. Data: the 1,322 in-domain train traces plus 184 Who&When dev-half traces (x2). Two passes: 3,380 traces, about 420 optimizer steps at 8 traces per step. LoRA lr 1e-4, head lr 1e-3, cosine schedule, 8,192-token cap, seed 0. It took about 50 minutes on an RTX 3050 laptop GPU (0.82 s per trace), with fla's Triton conv kernel (about 10% faster than the PyTorch path). Script: `scripts/run_ft_full.sh`.
- **Heads.** The shipped heads are not the ones trained with the LoRA. After the fine-tune, the frozen tagger's recipe was fitted again on the fine-tuned step vectors. A sweep of 19 settings on validation data (`results/head_sweep.md`) chose stronger regularisation than the frozen tagger uses: C 0.3 for the step heads (was 1) and C 0.003 for the gate (was 0.01), with the hidden-feature weight unchanged at 0.05. On val this lowered first-error NLL from 1.507 to 1.446.
- **Checkpoint.** The last checkpoint. The end of the first pass and trace 2,535 were within .008 val NLL of it (`results/ft_full_refit*.md`). The second pass did not improve val; it mainly lowered train loss.
- **Validation** (optimistic, because the head settings and the checkpoint were chosen on it). Fine-tuned against frozen: AgentProcessBench NLL 1.196 against 1.336 and Hit@1 .60 against .53; CodeTraceBench NLL 1.737 against 1.895 and Hit@1 .47 against .45; step AUROC .927 / .913 against .927 / .908.
- **Earlier attempts.** Two short LoRA pilots and a first full attempt gave no clear gain. The first attempt stopped after 600 traces (about 75 optimizer steps), because a harm rule fired. It was level with the frozen tagger on test; its result files are not in this copy.
- **Caveats.**
  - One seed.
  - The backbone memorised its training traces. Train first-error NLL is about 0.49, against 1.51 on val; for the frozen recipe it is 1.09 against 1.56. Raw probabilities on new traces can therefore be overconfident. The short lists are calibrated on held-out val, which protects their coverage.
  - On val, the fine-tune did not clear the success rule written before it ran (the CI of the val NLL gain against the frozen recipe included zero). It was shipped because the test run under the ship rule above shows a clear gain.
  - The fine-tuned tagger needs the LoRA adapter (20.5 MB), loads it with `peft` unmerged, and needs `flash-linear-attention`. Step vectors take 0.2-0.3 s per trace on the RTX 3050.

## Evaluation protocol

- Splits are grouped by task (query for AgentProcessBench, task for CodeTraceBench). No task text or rendered trace is shared across splits.
- The out-of-domain sets are cut into dev and test halves by normalised task text (seed 0). Choices were made on dev halves and in-domain validation only.
- Pass/fail rules were written before each experiment. Several failed. They are reported here.

## Limitations and negative results

- **Who&When Pro result matches a text baseline.** v3 beats position rules, but a TF-IDF classifier on the step text scores the same Start@2 and a higher Hit@1. It is not evidence of model skill.
- **Terminus2 zero-shot is weak.** Hit@1 .20 (gate on), .28 (gate off), step AUROC .78. v3 is better than v2 on gate-on Hit@1 (+.054 [+.006, +.103]) and level on the rest.
- **v3 is lower than v2 on the old Who&When test half** (Hit@1 .21 against .30, interval touches 0; Top-3 worse). No gain is claimed on Who&When.
- **The Flag helps "the run failed", not "the trace has an error".** The Flag stack was picked on validation; the test gain is +.096 pooled AUROC. On "has an error" it is no better than v2, and the v3 error flag alone is worse than v2's (pooled -.030).
- **In domain, v3 is not different from v2** on Start here (all intervals include 0). The v3 training changes bought the Flag gain and a Who&When Pro fit, not a better in-domain first-error pick.

- **No zero-shot transfer to a new agent framework.** A model trained only in domain scores at or below a constant-position guess on Who&When and Who&When Pro. More multi-agent training data (CORRECT-Error), label-free centring, a 4B backbone and different pooling did not help.
- **It needs about 100 in-family traces.** The out-of-domain gain appears only after training on labelled traces from the same family.
- **Task types matter.** Held-out ALFWorld "heat" tasks score at chance (.03, n=29).
- **Fine-tuning helps in domain, not out of domain (v2 comparison).** The fine-tuned tagger is better than the frozen tagger on both in-domain test sets. On the Who&When test half it is level (.000), and on Who&When Pro the gain (+.047) has a CI that includes zero. Two short pilots and a first run that stopped after 600 traces gave no clear gain.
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
| Start here | The first job: predict the first error step. |
| Flag | The second job: a score for whether the run failed (output `flag`, v3 only). The model's error flag plus a text classifier on the last two steps, combined by a small logistic regression. |
| Flag stack | That combination: a logistic regression on the model's error-flag score, the text classifier's score, log trace length and the source. |
| Rule bar | The best position rule per agent framework (for example "always step 4"), fitted on training data. A model should beat it. |
| Text baseline | A TF-IDF classifier on step text plus position features, with no neural model. Matching it does not show the model adds anything. |
| Top-3, Start@2, Steps read | Top-3: the first error is among the 3 top-ranked steps. Start@2: the top step is the first error or up to 2 steps before it. Steps read: steps from the top step to the first error (lower is better). |
| v2 / v3 | v2 is the previous release. v3 is the current model (`artifacts/tagger_ft/`). |
| Better / worse / no change | For differences: "better" and "worse" mean the 95% interval of the difference excludes 0; "no change" means it includes 0. |
| AUROC | How well a score ranks positive cases above the others. 0.5 is chance and 1.0 is perfect. |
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
