# Terminus2: held-out new-framework test (scripts/t2_eval.py)

CodeTraceBench Terminus2 runs (terminal-agent sessions; no Terminus2 run was used for training or tuning). 212 of 923 runs pass the alignment filters and have at least one incorrect step (128 tasks; 188 runs on tasks the training agents also did, 24 on new tasks). Dropped: {'no_incorrect_step': 207, 'parsed_count_not_0_to_3_above_step_count': 504}. Gold first error in a cut-out middle region: 26 of 212 (those rows are left out of Hit@1 as in the main evaluation). The kept runs may be easier than the dropped ones (selection by archive completeness).

| model | subset | first-error Hit@1 (gate on) | which-step Hit@1 (gate off) | first-error NLL | step AUROC |
|---|---|---|---|---|---|
| fine-tuned | all | 0.15 (0.09-0.21) | 0.27 (0.20-0.35) | 3.230 | 0.78 (0.75-0.82) |
| fine-tuned | tasks seen with other agents | 0.15 (0.09-0.21) | 0.25 (0.19-0.33) | 3.288 | 0.79 (0.75-0.82) |
| fine-tuned | new tasks | 0.19 (0.05-0.35) | 0.43 (0.17-0.70) | 2.774 | 0.77 (0.68-0.85) |
| frozen | all | 0.10 (0.05-0.15) | 0.24 (0.18-0.31) | 3.763 | 0.79 (0.75-0.83) |
| frozen | tasks seen with other agents | 0.09 (0.04-0.14) | 0.23 (0.16-0.30) | 3.815 | 0.79 (0.75-0.83) |
| frozen | new tasks | 0.14 (0.00-0.31) | 0.33 (0.10-0.58) | 3.350 | 0.78 (0.70-0.86) |
