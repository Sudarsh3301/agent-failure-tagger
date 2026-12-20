# Earlier experiments

These scripts produced the first (frozen) tagger, the baselines, the shortlist calibration, the head sweep and the v2 fine-tuned tagger. They are kept for the record. The current v3 pipeline in `scripts/` does not need them. The result files they wrote for the v1 and v2 releases were removed from this copy.

They import and read sibling scripts through their own directory, so they do not run from here. To run one, copy it up next to the other scripts and run it from there, for example:

```
cp scripts/experiments/head_sweep.py scripts/
python scripts/head_sweep.py
```

The `.sh` wrappers assume the repo at `/mnt/d/repo/agent-failure-monitor` and a venv at `~/afm/.venv`, as in the main README. Logic is unchanged from when they were run.

| Script | What it did |
|---|---|
| `final_fit.py`, `final_eval.py`, `final_dupcheck.py`, `run_final.sh` | Fit the frozen tagger, its test run, duplicate and leak check |
| `conformal.py`, `export_conformal.py` | Shortlist (conformal set) calibration and export |
| `jev_judge.py` | Hosted Jev baseline |
| `head_sweep.py`, `head_sweep.sh` | Scoring-layer settings sweep |
| `controls_ft.sh`, `ft_compare.py`, `run_ft_s0.sh`, `run_ft_compare_s0.sh`, `ft_refit.sh` | First short fine-tune and its comparison with frozen controls |
| `ft_ship.py`, `ft_ship.sh`, `ft_selfcheck.sh` | Fit and test of the v2 fine-tuned tagger |
| `flag_v2.py` | Flag stack variants |
| `cv_v3.py`, `cv_v3_report.py` | 5-fold cross-validation of the v3 recipe, with the frozen/fine-tuned blend and multi-layer tests (`results/cv_v3.md`) |
| `dl_ctb.sh` | Runner for the CodeTraceBench download |
