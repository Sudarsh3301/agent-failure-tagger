# graphs_val_check: original pipeline vs merge + fused + compile + CUDA graphs (shipped config), in-domain val (APB + CTB)

180 traces (124 error traces). Same artifact heads and Flag, nothing refitted. Diff = optimised - original; 95% CI from a paired bootstrap by trace (2,000 resamples). Start-here = argmax over steps, error traces only; Flag has-error = flag_has_error, run-failed = flag.

| group | metric | n | original | optimised | diff | 95% CI |
|---|---|---|---|---|---|---|
| APB | hit1 | 69 | 0.594 | 0.580 | -0.014 | [-0.048, +0.000] |
| APB | start2 | 69 | 0.754 | 0.739 | -0.014 | [-0.048, +0.000] |
| APB | auc_has_error | 98 | 0.882 | 0.882 | +0.000 | [-0.002, +0.003] |
| APB | auc_run_failed | 99 | 0.790 | 0.790 | +0.000 | [-0.003, +0.004] |
| CTB | hit1 | 55 | 0.545 | 0.545 | +0.000 | [+0.000, +0.000] |
| CTB | start2 | 55 | 0.564 | 0.564 | +0.000 | [+0.000, +0.000] |
| CTB | auc_has_error | 78 | 0.737 | 0.738 | +0.001 | [-0.004, +0.006] |
| CTB | auc_run_failed | 81 | 0.831 | 0.831 | +0.000 | [-0.000, +0.000] |
| pooled | hit1 | 124 | 0.573 | 0.565 | -0.008 | [-0.029, +0.000] |
| pooled | start2 | 124 | 0.669 | 0.661 | -0.008 | [-0.029, +0.000] |
| pooled | auc_has_error | 176 | 0.827 | 0.827 | +0.000 | [-0.002, +0.002] |
| pooled | auc_run_failed | 180 | 0.800 | 0.800 | +0.000 | [-0.002, +0.002] |

Start-here picks that differ between the two paths: 1 of 124 error traces.

**Verdict: ACCEPT** (ACCEPT needs every pooled CI to include 0 and |diff| <= .01).
