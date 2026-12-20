# Example

`sample_trace.json` is one short tool-use trace from the AgentProcessBench test data (task: add a stock to a watchlist; it has 4 steps). The first bad step in the dataset labels is step 1. The dataset is MIT licensed (dataset card: `LulaCola/AgentProcessBench`); see `MODEL_CARD.md`. The trace is in the normalised format `{"task", "steps": [{"actor", "action", "obs"}]}` that `tag_trace.py` reads.

`sample_output.json` is the unedited output of:

```
python scripts/tag_trace.py examples/sample_trace.json --model ft --source agentprocessbench --coverage 0.8
```

On this trace the top pick (step 1) is the labelled first bad step. That is not true of every trace: this trace was picked from 4 short tool-use test traces because the top pick matches; on the other 3 it did not. The measured rates are in the README and `results/ft_ship_v3.md`.
