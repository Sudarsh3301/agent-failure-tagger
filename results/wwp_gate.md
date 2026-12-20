# P0: Who&When Pro official text release, data gate (20 Dec 2026)

Source: `Leoxx/whowhen_pro` `data/text.jsonl` (linked from whowhen-pro.github.io; CC-BY-4.0). Code: `scripts/wwp_official.py` (trace conversion), `scripts/wwp_build.py` (split + rows). Numbers [measured] unless marked.

## Coverage and step mapping
- 6,257 traces, 8 frameworks, 16 benchmarks; 6,253 map to a gold step (4 smolagents traces dropped).
- Step = action entry (alfagent; smolagents, plus its planning entries), agent turn (magentic-one, macnet, metagpt, mathchat), or one turn per agent within a round (debate, dylan).
- Gold mapping: step_number (alfagent, smolagents; step 0 = the opening plan), round.position (magentic-one), stage (metagpt), round+position (mathchat), round+position+1 (macnet), first turn of a gold agent in the gold round (debate, dylan).
- Check against the release's own injection flags: the mapped gold step is the first injected turn in 2,670 / 2,670 flagged traces (all of macnet, metagpt, magentic-one, debate, dylan, mathchat). alfagent and smolagents have no flags; their mapping uses the given step_number.

## Leak scan
- Never rendered: `is_injected`, `is_replayed`, `is_live`, `phase`, `injection_via`, `extras`, `id`, `task.answer`, alfagent `reasoning` (the old release's leak).
- Marker words (inject, replay, perturb, intentionally, ...) at gold steps: 19 hits in 6,253 traces, all domain text (embryo / dye injection, code review). No marker leak.
- **Shortcut risk: the injected step is shorter.** Median characters gold vs before: macnet 744 vs 2,225, smolagents 732 vs 1,527, mathchat 507 vs 1,456.

## Trivial rules (no fitting; all 6,253 traces)

| framework | n | last step | shortest step | first step | random |
|---|---|---|---|---|---|
| smolagents | 3,272 | .52 | .48 | .02 | .28 |
| mathchat | 920 | .79 | .01 | .00 | .24 |
| magentic-one | 811 | .56 | .10 | .11 | .22 |
| debate | 445 | .00 | .22 | .10 | .17 |
| alfagent | 311 | .00 | .07 | .08 | .03 |
| macnet | 261 | .00 | .87 | .58 | .25 |
| dylan | 152 | .00 | .35 | .13 | .09 |
| metagpt | 81 | .00 | .44 | .83 | .33 |
| all | 6,253 | .46 | .33 | .08 | .24 |

Results on this set must be reported per framework and against the best rule fitted on train. alfagent (the 311 traces used so far) is the hardest subset.

## Split
- Task-grouped by (benchmark, query, reference answer), 8:2 with seed 42, then 10% of train groups as dev (seed 0): train 4,486 / dev 469 / test 1,298 traces (1,872 / 208 / 520 groups). ReCast reports 5,006 / 1,251 [source]; the grouping code is not published, so the split is comparable, not identical.
- No dev or test state text appears in train. Rows: `local/rows/wwp2_{train,dev,test}.jsonl`.

## Lengths and rendering
- Median steps 3-30, median tokens 444-1,583 per framework; no trace is cut at 8,192 tokens.
- **The renderer clips each action to 400 characters and each observation to 256** (`render.py`). Gold-step text medians: metagpt 2,465, dylan 2,098, debate 1,993, macnet 743, smolagents 579, mathchat 506 characters. The model often sees a fraction of the step that holds the error.
- About 94% of these traces would fit the 8,192-token budget unclipped [estimate at 3.6 characters per token]; dylan 22%.
- The same clip applies to CTB, APB and Terminus2 (the EDA found Terminus2 observations spent on echoed prompts).
