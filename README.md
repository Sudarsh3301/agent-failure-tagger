<div align="center">

# Agent Failure Tagger

### Helps a reviewer / orchestrator find where an AI agent's run went wrong, so they read about 4x less.

<img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue?style=flat-square"> <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB?style=flat-square"> <img alt="Model: 0.8B parameters" src="https://img.shields.io/badge/model-0.8B_parameters-6e7781?style=flat-square"> <img alt="Fine-tune: 20 MB" src="https://img.shields.io/badge/fine--tune-20_MB-0969da?style=flat-square"> <img alt="GPU: 6 GB" src="https://img.shields.io/badge/GPU-6_GB-2da44e?style=flat-square"> <a href="https://huggingface.co/JoyboyXoXo/agent-failure-tagger"><img alt="Hugging Face model: JoyboyXoXo/agent-failure-tagger" src="https://img.shields.io/badge/%F0%9F%A4%97%20model-JoyboyXoXo%2Fagent--failure--tagger-yellow?style=flat-square"></a>

<a href="#results">Results</a>&nbsp;·&nbsp;<a href="#what-i-changed-and-how-i-knew-it-got-better">How it works</a>&nbsp;·&nbsp;<a href="#quickstart">Quickstart</a>&nbsp;·&nbsp;<a href="MODEL_CARD.md">Model card</a>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img alt="An agent run as a row of seven steps; the fourth step is marked as the first bad step" src="assets/hero.svg" width="900">
</picture>

</div>

Agentic Traces tend to be a step wise execution flow, and one bad step can spoil the whole trajectory. This model reads a finished run and says three things: how likely it is that the run failed, the **first bad step** (where it first went wrong), and a short list of steps to check. It is a small open model (0.8B parameters) with a 20 MB fine-tune, built and trained on one 6 GB 3050 Desktop GPU.

> [!NOTE]
> Proof of concept. How it was tested: [MODEL_CARD.md](MODEL_CARD.md).

## At a glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/scoreboard-dark.png">
  <img alt="Bar chart: steps a reviewer reads to find the first error on 187 coding-agent test runs, short list 3.7, reading from the top 15.2" src="assets/scoreboard-light.png">
</picture>

On 187 coding-agent test runs, its short list finds the first error in 3.7 steps on average. Reading the run from the top takes 15.2 steps to find it as often (77% vs 79% of runs).

### It beats the obvious shortcut and a hosted AI judge

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/shortcut-dark.png">
  <img alt="Bar chart on 248 failed test runs, tool-use and coding agents pooled: exact first bad step on the first guess, Agent Failure Tagger 47%, a hosted AI judge (Jev) 29%, jumping to the first error message 22%" src="assets/shortcut-light.png">
</picture>

On 248 failed test runs, the tagger's first guess is the exact first bad step 47% of the time. A hosted AI judge (Jev, a general decision model) gets 29%, and jumping to the first step that mentions an error gets 22%. The lead comes from coding agents (45% against 12% for both); on tool-use agents the tagger and the judge tie.

### It ranks bad steps above good ones

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/stepranking-dark.png">
  <img alt="Bar chart: chance a bad step is ranked above a good one. On the test sets, Agent Failure Tagger 0.88 against 0.75 for a hosted AI judge. On Terminus2, an agent framework never used in training, the tagger scores 0.78 against 0.50 for a coin flip." src="assets/stepranking-light.png">
</picture>

Given one bad step and one good step, the tagger ranks the bad one higher 88% of the time on the test sets (3,158 steps), against 75% for the hosted AI judge. On Terminus2, an agent framework never used in training, it still does so 78% of the time (4,914 steps). A coin flip gets 50%.

### It spots failed runs better

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/flag-dark.png">
  <img alt="Bar chart: AUROC for telling failed runs from good ones, previous version 0.72 and current version 0.82 on both test sets pooled, 0.70 and 0.84 on CodeTraceBench" src="assets/flag-light.png">
</picture>

Telling failed runs from good ones scores 0.82 for the current version against 0.72 for the previous one (379 test runs). 0.5 is a coin flip and 1.0 is perfect.

> [!TIP]
> **What this means.** A team running many AI agents can score every finished run in under a tenth of a second on a small GPU (78 ms median on a laptop RTX 3050), send only the likely failures to review, and open each one at the right step.

### Where it fits

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/setup-dark.png">
  <img alt="Diagram: agent runs go to the 0.8B model, then the scoring layer, which gives three answers; a QA agent or reviewer opens only the flagged runs" src="assets/setup.png">
</picture>

Reviewing every agent run by hand, or with a large model, is slow and costly. This model checks a run in under a tenth of a second on a 6 GB laptop GPU. A reviewer, or a QA agent, then opens only the runs it flags and starts at the steps on its list.

To use it on a new kind of agent, label some of that agent's runs and retrain the scoring layer: the small part on top of the model that turns what it reads into the three answers. Here, 227 labelled runs from two new benchmarks raised the score on household-task runs from 12% to 44%.

---

## Results

Numbers are on held-out test sets. All terms are explained in [Terms](#terms). Full tables: `results/ft_ship_v3.md` and `results/rules_test.md`.

### Fewer steps to read

At an 80% target, the short list holds the first error 77% of the time with 2.3 steps on AgentProcessBench, and 77% of the time with 3.7 steps on CodeTraceBench. Reading the first steps of the trace in order needs 5.0 and 15.2 steps for the same coverage.

### Finding the first bad step, against the obvious shortcut

The natural shortcut is to jump to the first step that mentions an error. It finds the real first bad step in only 34% of failed tool-use runs and 12% of failed coding runs; the tagger's first guess finds it in 50% and 45%.

Traces with an error only (AgentProcessBench n=111, CodeTraceBench n=137). The shortcut and the other rules need no model: first step, last step, middle step, a constant step fitted on the training split (step 4 for both sources), and the first step that mentions an error.

| Method | AgentProcessBench Hit@1 | Start@2 | CodeTraceBench Hit@1 | Start@2 |
|---|---|---|---|---|
| First step | .198 | .495 | .029 | .117 |
| Last step | .225 | .225 | .022 | .022 |
| Middle step | .198 | .450 | .058 | .197 |
| Best constant step | .279 | .486 | .080 | .197 |
| Jump to the first step that mentions an error (the obvious shortcut) | .342 | .450 | .117 | .153 |
| **Agent Failure Tagger (current version)** | **.495** | **.613** | **.453** | **.518** |

### Against a hosted AI judge (Jev)

Jev is a general hosted decision model from TypeSafe. It got the same rendered traces and the same questions. The current version is trained on these benchmarks and Jev is used zero-shot, so this compares a small specialist with a general hosted model, not the two models in general. Both answer every test question; the difference is a paired 95% bootstrap interval.

| Comparison (failed test runs unless noted) | Current version | Hosted AI judge (Jev) | Difference [95% CI] |
|---|---|---|---|
| Exact first bad step on the first guess, tool-use and coding pooled (248) | **47%** | 29% | +18.5 points [+9.0, +28.1] |
| … coding agents (CodeTraceBench, 137) | **45%** | 12% | +33.6 points [+21.6, +46.4] |
| … tool-use agents (AgentProcessBench, 111) | 50% | 50% | tie [-13.9, +14.2] |
| First bad step in the top 3, pooled (248) | **76%** | 54% | +22.2 points [+14.0, +30.8] |
| Steps read to reach the first bad step, pooled (248) | **6.3** | 8.1 | -1.75 steps [-3.00, -0.54] |
| Exact first bad step, long traces of more than 19 steps (82) | **38%** | 12% | +25.6 points [+14.5, +38.4] |
| Exact first bad step, household-task agent (Who&When Pro older test half, 170) | **46%** | 25% | +21.2 points [+12.4, +29.4] |
| Bad step ranked above a good one, AUROC (3,158 steps) | **.88** | .75 | +.136 [+.111, +.162] |
| Does the run contain an error, AUROC (385 runs) | .75 | .76 | tie [-.077, +.066] |
| Time to score one trace | **78 ms** median, laptop GPU | 0.72 s median, hosted | about 9x faster |

- The long-trace cut is the top third of traces by length, chosen after looking at the data. On short traces the two tie.
- Household-task agent: the current version was trained on the other half of the same benchmark (task-disjoint; one shared task was dropped for both models).
- Latency: Jev's time includes the network round trip and was measured on 60 test traces called one at a time. With 8 parallel calls the hosted service scores about 13 traces per second, more than the laptop's 9.1.
- On the newer Who&When Pro test set the current version also leads (79% against 74%), but a TF-IDF text baseline scores 83%, so that is not claimed.
- Jev's run-to-run agreement on its top step is 92% (60 traces called twice), too small to move the gaps above.
- Scripts and full numbers: `scripts/jev_v3_cmp.py`, `scripts/jev_review.py`, `results/jev_review.md`.

### Terminus2, zero-shot

A new agent framework that the model never trained on (186 traces with an error). The step ranking holds (AUROC .78); the exact first bad step is harder (Hit@1 .20 with the error flag on).

| Metric | Previous version | Current version | Current - previous |
|---|---|---|---|
| First-error Hit@1 (error flag on) | .15 (.09-.21) | .20 (.14-.27) | +.054 [+.006, +.103], better |
| Which-step Hit@1 (error flag off) | .27 (.20-.35) | .28 (.21-.34) | +.005 [-.038, +.048], no change |
| Step AUROC | .78 (.75-.82) | .78 (.75-.82) | +.000 [-.000, +.001], no change |

### Flagging failed runs

AUROC for "the run failed". The previous version used the model's error flag alone. The current version adds the last-2-steps text classifier. Chosen on validation runs and confirmed on the held-out test set.

| Test set | Previous version (model flag) | Current version (model flag + text classifier) | Current - previous |
|---|---|---|---|
| AgentProcessBench | .74 | .78 | +.042 [+.003, +.081], better |
| CodeTraceBench | .70 | .84 | +.140 [+.049, +.246], better |
| Both pooled | .72 | .82 | +.096 [+.044, +.152], better |

The Flag does not help with the other question, "does the trace contain an error step". AUROC pooled .77 (previous version) and .75 (current Flag), no change (-.015 [-.038, +.007]). On CodeTraceBench it is lower (-.057 [-.097, -.020]). The `has_error` output of the model is still the plain error flag, and that flag is a little worse in the current version than in the previous one (pooled -.030 [-.047, -.013]).

The Flag needs `--source` (see [Usage](#usage)).

### Who&When Pro: beats the per-framework rule, ties a text-only baseline

> [!NOTE]
> A plain text baseline ties the model here (Start@2 +.015 [-.004, +.033], no change), so this result is not claimed as model skill.

The alfagent runs are left out because every alfagent trace in the new Who&When Pro split is a near copy of an older Who&When Pro trace (same task, step text overlap of 0.9 or more). 1,237 test traces from seven frameworks are scored. The **rule bar** is the best position rule per framework, fitted on the training split. The **text baseline** is TF-IDF of the step text plus position features, fitted on the training split.

| Method | Hit@1 | Start@2 |
|---|---|---|
| Best train-fitted rule | .555 | .666 |
| TF-IDF text baseline | .827 | .851 |
| Current version | .793 | .866 |

- The current version beats the rule: Start@2 +.200 [+.171, +.227].
- The current version matches the text baseline on Start@2 (+.015 [-.004, +.033], no change) and is lower on Hit@1 (-.034 [-.057, -.011]). The errors in this data are easy to find from the text alone, so this result is not claimed as model skill.
- Per framework: `MODEL_CARD.md`.

### Old Who&When test half (n=87): a trade-off

One trade-off of adding 4,265 Who&When Pro training traces: on this older, smaller test set the correct step is in the current version's top 3 less often (.47 against .59 for the previous version; -.115 [-.207, -.023], worse). Hit@1 is .21 against .30, but the interval of the difference includes 0 (-.092 [-.184, +.000], no change). Start@2 (-.080 [-.218, +.046]) and steps read (-1.3 [-5.0, +1.3]) show no change. Causes were not tested. The added Who&When Pro traces may dilute the Who&When signal. Also, 5 of the 181 old Who&When test traces share their task text with a Who&When Pro training trace.

### Current version against the previous version

Step-finding held steady on both test sets; the failure Flag improved. The current version trains on 4,265 more Who&When Pro traces and adds the Flag: the model's error flag plus a small text classifier on the last two steps.

<details>
<summary><b>Current against previous version, all metrics</b> (traces with an error only)</summary>

| Test set | Metric | Previous version | Current version | Current - previous |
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

The previous version's results, with the trained baselines, are in [MODEL_CARD.md](MODEL_CARD.md#results-in-detail-v2-previous-release). The current version is compared with the simple rules and with Jev above.

### How to read the intervals

Intervals in brackets are 95% confidence intervals. A "current - previous" interval comes from a paired bootstrap, and "no change" means the interval includes 0. "Better" and "worse" mean the interval excludes 0.

---

## Speed: 2.2x faster on a 6 GB laptop GPU

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/race-dark.gif">
  <img alt="Two grids of 300 tiles, one per benchmark trace, filling in as each trace is scored. The original pipeline finishes after 72 seconds, the optimised one after 33 seconds. Tile colour shows where in the trace the model predicts the first error." src="assets/race-light.gif">
</picture>

<sub>The same 300 traces scored one after another, played at 9x real time. Each tile lights up at that trace's measured time (results/length_bands_*.json) and is coloured by where in the trace the model puts the first error.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.png">
  <img alt="Bar chart: traces scored per second on a laptop RTX 3050, 4.17 for the original pipeline, 5.82 after merging the LoRA, 7.14 with fused kernels, 9.06 with CUDA graphs" src="assets/speed-light.png">
</picture>

**Twice the throughput on a laptop GPU, with the same answers.** I profiled the model, removed what the profile showed, and stopped where the profile said the easy gains end. Accuracy on the validation set did not move (no metric changed by more than .01; every interval includes 0).

| On a laptop RTX 3050 (6 GB) | Before | After |
|---|---|---|
| Traces scored per second | 4.2 | **9.1** (2.2x) |
| Short traces (under 1k tokens) per second | 10.5 | **26** (2.5x) |
| Typical time for one trace | 163 ms | **78 ms** |
| GPU kernel launches per trace | 1,389 | **299** |

Per trace, that is about 9x lower latency than a call to a hosted AI judge (0.72 s median, network included). A hosted service with parallel calls still has more total throughput; see [Against a hosted AI judge](#against-a-hosted-ai-judge-jev).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/barcode-dark.png">
  <img alt="Kernel timeline of one 1,956-token trace: the original pipeline runs 1,344 GPU kernels in 227 milliseconds, the optimised one 291 kernels in 96 milliseconds; a zoom on a 3 millisecond window shows 15 kernels against 5." src="assets/barcode-light.png">
</picture>

<sub>Every GPU kernel for one trace, to scale, from a torch.profiler capture (`bench/barcode_trace.py`).</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/launches-dark.png">
  <img alt="Two grids of dots, one dot per GPU kernel launched to score a trace: 1,389 for the original pipeline and 299 for the optimised one." src="assets/launches-light.png">
</picture>

<sub>Kernels per trace: 1,389 before, 299 after.</sub>

How:

1. **Profiled first.** More than half of the GPU time went to small element-wise operations, not to the model's maths.
2. **Merged the LoRA** into the base weights: 1.4x, and the slow fp32 path disappeared.
3. **Fused the element-wise work** with torch.compile and with four hand-written Triton kernels, each unit-tested against the reference: 1.23x.
4. **Captured CUDA graphs** over 32 length buckets: 1.27x, removing the gaps between kernel launches.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/xray-dark.png">
  <img alt="Two panels. Left: the model drawn as one block of three Gated DeltaNet layers and one attention layer, repeated three times; each linear-attention layer went from 106 GPU kernels to 24 and the attention layer from 117 to 17, all inside one CUDA graph. Right: a zoom into one Gated DeltaNet layer, one square per original kernel grouped by operation, over the kernels that replaced them; for example 11 kernels for the residual add and RMSNorm became one Triton kernel, and the delta-rule library kernels stayed the same." src="assets/xray-light.png">
</picture>

<sub>Where the kernels went, layer by layer. For the layer types, see Model architecture under <a href="#what-i-changed-and-how-i-knew-it-got-better">What I changed</a>.</sub>

The model now spends its time in matrix multiplies, which run as fast as the CUDA library allows on this card, so this is where the easy wins end.

The gain holds at every trace length:

| Trace length (tokens) | Before (traces/s) | After (traces/s) | Gain | Typical time, after |
|---|---|---|---|---|
| up to 1k | 10.5 | 26.0 | 2.47x | 42 ms |
| 1k to 2k | 5.8 | 12.6 | 2.16x | 80 ms |
| 2k to 4k | 3.1 | 6.7 | 2.16x | 138 ms |
| 4k to 8k | 1.4 | 3.1 | 2.18x | 313 ms |

<details>
<summary>Method and limits</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/roofline-dark.png">
  <img alt="Roofline chart for the laptop RTX 3050: the workload is compute-bound; throughput rose from 4.1 to 8.8 TFLOP/s against an 18.3 TFLOP/s ceiling." src="assets/roofline-light.png">
</picture>

<sub>Throughput on the roofline: compute-bound, 23% of the matmul ceiling before and 48% after. Intensity and bytes are derived estimates, stated in the figure.</sub>

- Cost assumptions: traces of about 1,950 tokens (the average here); measured GPU draw 66 W; electricity at an assumed Rs 8 ($0.10) per kWh. The whole laptop draws more than the GPU alone. At an assumed rental price of $0.40 per GPU-hour, a million traces would cost about $12, if a rented GPU of that class ran as fast as this one (not tested).
- Accuracy was checked on the full validation set for the final configuration; exact outputs differ slightly because merging the LoRA in bf16 changes rounding, so the check is on accuracy rather than on identical outputs.
- The hand-written Triton kernels and torch.compile reach the same speed; together they add about 1.5% over compile alone, which is within noise.
- INT8 matrix multiplies were measured: about 1.0x end to end unless quantisation is fused into the kernels, so they were not used.
- Limits: traces here are at most 8k tokens after rendering (the clipped render; on the full text, most CodeTraceBench traces are longer and get truncated, and speed past 8k is not measured), one laptop GPU whose clocks vary with heat, and 2 repeats per step. Batching was only tried without CUDA graphs. Not tried: serving through vLLM, which would need a plugin for the custom pooling and the hybrid model. Details, steps, power and method notes: [results/throughput_summary.md](results/throughput_summary.md). Code: `scripts/engine.py`, `scripts/kernels/`, `bench/`.

</details>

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
<summary><b>Model architecture: where the 20 MB fine-tune sits</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/lora-dark.png">
  <img alt="Diagram: inside each of layers 1 to 12, the original weight W stays unchanged and a small trained side path B times A is added; layers 13 to 24 are cut; one vector per step goes to the scoring layer, which gives three answers" src="assets/lora-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.png">
  <img alt="Architecture diagram, read bottom to top: the rendered trace goes into the token embedding, then a block of three Gated DeltaNet layers and one gated-attention layer, repeated three times for 12 layers. Every projection matrix except in_proj a and b carries a rank-16 LoRA adapter, 5.11 million trained parameters in total. Layers 13 to 24 and the LM head are cut off. Layer 12 is mean-pooled per step and feeds three trained heads: Start here, Error? and Flag, with TF-IDF features as a second input." src="assets/architecture-light.png">
</picture>

<sub>Matrix shapes and the LoRA parameter count are read from the repo's results and adapter file.</sub>

</details>

On the test, fine-tuning helped most on coding-agent runs: the first guess is the exact first bad step in 35% of failed runs, against 26% before fine-tuning. On both tool-use and coding runs its confidence is more accurate. No test set showed it worse, so it ships as the default. On new kinds of agents, most of the gain still comes from the labelled runs.

The current version against Jev: [Against a hosted AI judge](#against-a-hosted-ai-judge-jev). The previous version's results, with the trained baselines, are in [MODEL_CARD.md](MODEL_CARD.md#results-in-detail-v2-previous-release).

## What didn't work, and what I learned

1. **A short fine-tune made the model worse until the scoring layer was retrained.** The first, short run raised validation log-loss from 1.68 to 2.01, because the scoring layer was still trained on the old features (step 3 above). With it retrained on the new features, the full run scores 1.52. After changing the backbone, refit everything that reads it before judging the change.
2. **Giving the model full step text instead of clipped text did not help.** On validation, Start@2 changed by -.008 [-.081, +.065], no change. The model was trained on clipped input, so clipped input stays. (`results/p2e.md`)
3. **Mixing the frozen and the fine-tuned model, or using several layers, gave no gain under cross-validation, so the simpler model ships.** A 0.7 / 0.3 mix scored -.020 [-.034, -.008] on pooled Start@2 against the fine-tuned model alone (+.016 [-.023, +.055] on the runs the fine-tune never saw). Three frozen layers instead of one gave +.014 [-.009, +.036]. Table: `results/cv_v3.md`; script: `scripts/experiments/cv_v3.py`.
4. **Every alfagent trace in the new Who&When Pro release copies older data**, with the same task and step text overlap of 0.9 or more, so they are excluded from scoring (61 test traces).
5. **A plain text baseline ties the model on Who&When Pro** (Start@2 +.015 [-.004, +.033] for the current version), so that result is not claimed as model skill.

## Usage

### Quickstart

On a Linux (or WSL) machine with an NVIDIA GPU (6 GB is enough). Install torch for your CUDA version first, then:

```
pip install -r requirements.txt
python scripts/tag_trace.py examples/sample_trace.json --model ft --source agentprocessbench --coverage 0.8
```

The model files can also come from Hugging Face instead of `artifacts/tagger_ft/` in this repo: `hf download JoyboyXoXo/agent-failure-tagger --local-dir artifacts/tagger_ft` ([model repo](https://huggingface.co/JoyboyXoXo/agent-failure-tagger)).

The model downloads the Kev-0.8B backbone from Hugging Face on first use. The output (`examples/sample_output.json`, values rounded here) says the run probably has an error, puts the first bad step at step 1, gives the Flag (probability the run failed) and a short list of steps to check:

```
{"has_error": 0.70, "first_error_step": 1, "flag": 0.31, "candidate_steps": [1, 2, 4, "none"], "n_steps": 4, ...}
```

The sample is one short AgentProcessBench test trace (MIT licensed); `examples/README.md` says how it was chosen. The top pick matches the labelled first bad step on this trace, not on every trace.

### More options

On a Linux (or WSL) venv with a GPU:

```
python scripts/tag_trace.py trace.json            # prints JSON: has_error, first_error_step, first_error_dist, step_error_probs, n_steps, flag
python scripts/tag_trace.py trace.json --source codetracebench --coverage 0.9   # also prints candidate_steps (the shortlist)
python scripts/tag_trace.py trace.json --model frozen   # the tagger before fine-tuning, instead of the default fine-tuned one
python scripts/tag_trace.py --selfcheck [--model ft|frozen]   # needs local/ data; compares the live pipeline with cached features
```

`flag` is the Flag: the probability that the run failed. It is the model's error flag plus a small text classifier on the last two steps, combined by a small logistic regression. It uses the source as an input, so pass `--source` to get it right for CodeTraceBench traces; without `--source`, the trace is treated as not CodeTraceBench and the output carries a `flag_note`. The frozen tagger has no `flag`.

`--model ft` (default, the current version) loads the LoRA adapter in `artifacts/tagger_ft/` with `peft`, needs `flash-linear-attention`, and has no shortlists for the two Who&When sources; use `--model frozen` for those. `--source` is one of `agentprocessbench`, `codetracebench`, `who_and_when`, `who_and_when_pro`. `--coverage` is 0.8 (default) or 0.9. Shortlists are calibrated per source, so they are only returned when `--source` is given.

Input formats (`--format auto` picks one): normalised `{"task", "steps": [{"actor","action","obs"}]}`, an OpenAI-style message list (each assistant turn is one step), and the Who&When `{"question","history"}` format.

<details>
<summary><b>Layout</b>: what each file holds</summary>


| Path | What it holds |
|---|---|
| `MODEL_CARD.md` | What the tagger is, data and licences, test results, limits |
| `artifacts/tagger/` | Frozen tagger (before fine-tuning): fitted heads, TF-IDF vectoriser, `config.json`, `conformal.json` (1.2 MB) |
| `artifacts/tagger_ft/` | Fine-tuned tagger, current version (default): heads, TF-IDF vectoriser, Flag stack, `config.json`, `conformal.json` (in-domain only) and the LoRA adapter `lora.pt` (about 22 MB total) |
| `assets/` | README charts, light and dark, drawn by `scripts/make_figures.py`; `hero*.svg`, `setup*.png`, `recipe*.png` and `lora-*.png` diagrams, with their sources in `assets/diagrams/` |
| `scripts/` | The current pipeline, one script per step. Data build: `render.py`, `build_rows.py`, `split_ood.py`, `dl_ctb.py`, `wwp_official.py`, `wwp_build.py`. Metrics and baselines: `eval.py`, `baselines.py` (also the step parser), `eval_v3.py`, `rules_test.py`. Features and heads: `cache_feats.py`, `probe.py`, `probe_final.py`, `probe_p2.py`, `p2_extract.py`, `p2_wwp.py`, `dedup_flag_eval.py`. Fine-tune: `train_p3.py`, `ft_run_tail.py`, `ft_backbone.py`, `fla_conv.py`, `ft_refit.py`, `controls_ft.py`. Fit and test: `ft_ship_v3.py` (`fit` builds `artifacts/tagger_ft/`; `dry` runs the test code on non-test data; `test` scores the current version against the previous one), `t2_eval.py`. Use: `tagger.py`, `tag_trace.py` |
| `scripts/make_figures.py` | Writes `results/headline.json` from the result files and draws `assets/` |
| `scripts/engine.py`, `scripts/kernels/`, `bench/` | The speed-up: merged and fused model path, CUDA-graph scorer, fused Triton kernels, and the benchmark, profile, accuracy-check and cost scripts (`bench/*.sh` runners). Results: `results/throughput_summary.*`, `bench_engine.*`, `profile_*.md`, `gemm_check.*`, `*_val_check.*` |
| `scripts/experiments/` | Earlier experiments kept for the record: frozen tagger fit, baselines, Jev, shortlists, head sweep, previous-version fit, cross-validation. See its README |
| `examples/` | One sample trace and the real output of `tag_trace.py` on it |
| `LICENSE`, `requirements.txt` | MIT licence; package versions used |
| `scripts/*.sh` | WSL runners for the steps below. They assume the repo at `/mnt/d/repo/agent-failure-monitor` and a venv at `~/afm/.venv`; edit the paths for your machine |
| `results/` | Test runs of the taggers (`ft_ship_v2.*`, and `ft_ship_v3.*` for the current model), current-version design results (`eval_v3.*`, `rules_test.*`, `dedup_flag_eval.*`, `p2.*`, `wwp_gate.*`, `t2_eval.*`), val runs (`ft_ship_v3_val.*`), refits (`ft_full_refit.*`, `ft_refit.*`), scoring-layer sweep (`head_sweep.*`), `conformal.*`, `cv_v3.md`, `headline.json`. Result files of the first and previous releases, the baselines and earlier experiments are in the full working repo only |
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
| Cache step features | `python cache_feats.py val` (frozen Kev-0.8B, about 0.35 s per trace) | `local/feats/{train,val,test}.pkl` |
| LoRA fine-tune | `bash run_ft_full.sh` (2 passes, about 50 min on an RTX 3050; `--sanity` for a 5 min check, `--resume` after an interruption) | checkpoints in `~/afm/runs/ft_full_s0/`, `results/ft_full_s0.log` |
| Scoring-layer refit | `bash ft_refit_full.sh extract`, then `bash ft_refit_full.sh eval` | `results/ft_full_refit.{md,json}` |
| Who&When Pro official data | `bash wwp_build.sh` (`wwp_official.py` converts the release) | `results/wwp_gate.{md,json}` |
| Who&When Pro step vectors | `bash p2_extract.sh` (GPU); `bash p2_extract.sh test` for the test split | `~/afm/runs/ft_full_s0/feats_*wwp2*.pkl` |
| Current recipe and checks | `bash p2_wwp.sh`, `bash eval_v3.sh`, `bash dedup_flag_eval.sh` (CPU) | `results/p2.*`, `results/eval_v3.*`, `results/dedup_flag_eval.*` |
| Terminus2 zero-shot set | `bash t2_eval.sh build`, then `bash t2_eval.sh score` | `results/t2_eval.{md,json}` |
| Fit and test the current version | `bash ft_ship_v3.sh fit`, `bash ft_ship_v3.sh dry`, then `bash ft_ship_v3.sh test` | `artifacts/tagger_ft/`, `results/ft_ship_v3_val.*`, `results/ft_ship_v3.*` |
| Self-check | `bash ft_selfcheck_v3.sh` (GPU) | a log in `results/` |
| Simple rules on test | `bash rules_test.sh` (CPU, no model) | `results/rules_test.{md,json}` |
| README figures | `python make_figures.py` | `results/headline.json`, `assets/*.png` |
| Earlier experiments | frozen tagger fit, baselines, Jev, shortlists, head sweep, previous-version fit: `scripts/experiments/README.md` | `results/conformal.*`, `results/ft_ship_v2.*`, `results/cv_v3.md` |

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
| Flag | The second job: a score for whether the run failed. In the current version it is the model's error flag plus a text classifier on the last two steps, combined by a small logistic regression. |
| Flag stack | That combination: a small logistic regression on the model's error-flag score, the text classifier's score, the log of the number of steps, and whether the trace is from CodeTraceBench. |
| Rule bar | The best position rule per agent framework (for example "always step 4"), fitted on training data. A model should beat it. |
| Text baseline | A TF-IDF classifier on the step text plus position features, with no neural model. Matching it does not show the model adds anything. |
| Hit@1 | Share of traces where the model's top step is the true first error. |
| Top-3 | Share of traces where the true first error is among the model's 3 highest-ranked steps. |
| Start@2 | Share of traces where the top step is the true first error or up to 2 steps before it. |
| Steps read | Steps a reader goes through from the top step to the true first error (the whole trace if the top step is after it). Lower is better. |
| AUROC | How well a score ranks the positive traces above the others. 0.5 is chance and 1.0 is perfect. |
| Run failed / has an error | Two labels for the Flag. Run failed: the dataset's pass/fail outcome. Has an error: the trace has a labelled error step. |
| Previous / current version | The previous version (v2 in file names) is the earlier release. The current version (v3 in file names, `artifacts/tagger_ft/`) adds more training data and the Flag stack. |
| Better / worse / no change | For differences. "Better" and "worse" mean the 95% interval of the difference excludes 0. "No change" means it includes 0. |
| Shortlist | A set of steps built by conformal prediction, calibrated to contain the first error at a target rate such as 80% or 90%. |
| Scoring layer | The small logistic-regression models on top of the backbone that turn step vectors into the answers. |

Further terms (gate, none-rate, NLL, frozen and fine-tuned tagger, dev and test half) are in [MODEL_CARD.md](MODEL_CARD.md#terms).

## Data and licences

Downloaded datasets go in `local/data/`, which is git-ignored. Sources and licences are listed in `MODEL_CARD.md`.

Note: in the public Who&When Pro release (`tmpxv7/who-when-pro`), only the 311 alfworld text traces are real files; the other 5,946 are broken links. The previous version used those 311. The current version also uses the official release (`Leoxx/whowhen_pro`), converted by `scripts/wwp_official.py` (`results/wwp_gate.md`): 4,265 training traces after dropping 221 that share a task with the old test set. Its dataset card gives CC-BY-4.0. The licences of all datasets used are in `MODEL_CARD.md` (checked 21 Dec 2026).
