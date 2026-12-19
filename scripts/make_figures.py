"""README figures. Every plotted value is read from results/ and artifacts/ (or from results/headline.json with --from-headline).

python scripts/make_figures.py   (from the repo root) -> results/headline.json, assets/*-{light,dark}.png
"""
import json
import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda p: json.load(open(os.path.join(ROOT, p), encoding="utf8"))

if "--from-headline" in sys.argv:  # redraw from results/headline.json only (no other result files needed)
    H = J("results/headline.json")
else:
    fs, ft = J("results/final_ship.json"), J("results/ft_ship.json")
    conf_f, conf_ft = J("results/conformal.json"), J("artifacts/tagger_ft/conformal.json")
    refit = J("results/ft_refit.json")["point"]   # short 600-trace run (its own heads = the "old scoring layer" bar)
    refit_full = J("results/ft_full_refit.json")["point"]   # full 2-pass run, heads refit

    pro_ft = ft["ood_which_step"]["F-ft"]["who_and_when_pro"]
    ctb_set = conf_ft["sources"]["codetracebench"]["test_reference"]["0.8"]
    ctb_firstk = next(v for k, v in conf_f["in_domain_persource_cal"]["0.2"]["codetracebench"].items() if k.startswith("first-k"))
    ftd = ft["in_domain"]["F-ft"]
    H = {
        "pro_n": pro_ft["n"],
        "pro_tagger_hit1": pro_ft["hit1"][0],
        "pro_const_hit1": fs["ood_which_step"]["best const (dev)"]["who_and_when_pro"]["hit1"][0],
        "pro_const_step": fs["const"]["who_and_when_pro"],
        "pro_frozen_no_family_hit1": fs["ood_which_step"]["A"]["who_and_when_pro"]["hit1"][0],
        "pro_frozen_with_family_hit1": fs["ood_which_step"]["F"]["who_and_when_pro"]["hit1"][0],
        "ctb_n": ctb_set["n_test"],
        "ctb_set_coverage": ctb_set["coverage"],
        "ctb_set_mean_size": ctb_set["mean_size"],
        "ctb_firstk_coverage": ctb_firstk["coverage"],
        "ctb_firstk_mean_size": ctb_firstk["mean_size"],
        "apb_step_auroc": ftd["agentprocessbench"]["step_is_error"]["auroc"][0],
        "ctb_step_auroc": ftd["codetracebench"]["step_is_error"]["auroc"][0],
        # same recipe (hidden features only) in all three, so the bars are like for like
        "val_nll_frozen": refit["a"]["nll_all"],
        "val_nll_ft_stale_heads": refit["ft_own"]["nll_all"],
        "val_nll_ft_refit": refit_full["a_ft"]["nll_all"],
        "lora_mb": os.path.getsize(os.path.join(ROOT, "artifacts/tagger_ft/lora.pt")) / 1e6,
    }
    json.dump(H, open(os.path.join(ROOT, "results/headline.json"), "w"), indent=1)

THEMES = {
    "light": dict(bg="#ffffff", fg="#1f2328", muted="#59636e", accent="#0969da", ref="#afb8c1"),
    "dark": dict(bg="#0d1117", fg="#e6edf3", muted="#b7bdc8", accent="#4493f8", ref="#59636e"),
}
os.makedirs(os.path.join(ROOT, "assets"), exist_ok=True)


def hbars(name, rows, xmax, fmt, scale_note, size=(8, 1.75)):
    """rows: list of (label, value, is_result). The claim lives in the README heading, not in the image."""
    for theme, c in THEMES.items():
        fig, ax = plt.subplots(figsize=size, dpi=200)
        fig.patch.set_facecolor(c["bg"]); ax.set_facecolor(c["bg"])
        labels = [r[0] for r in rows][::-1]
        vals = [r[1] for r in rows][::-1]
        cols = [c["accent"] if r[2] else c["ref"] for r in rows][::-1]
        bars = ax.barh(labels, vals, color=cols, height=0.62)
        for b, v, r in zip(bars, vals, rows[::-1]):
            ax.text(b.get_width() + xmax * 0.015, b.get_y() + b.get_height() / 2, fmt(v), va="center",
                    color=c["accent"] if r[2] else c["muted"], fontsize=15, fontweight="bold" if r[2] else "normal")
        ax.set_xlim(0, xmax)
        ax.tick_params(axis="y", colors=c["fg"], labelsize=12, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.xaxis.set_visible(False)
        note = textwrap.fill(scale_note, 125)
        bottom = (0.17 * (note.count("\n") + 1) + 0.05) / size[1]
        fig.text(0.01, 0.03, note, color=c["muted"], fontsize=9, va="bottom")
        fig.tight_layout(rect=(0, bottom, 1, 1))
        fig.savefig(os.path.join(ROOT, f"assets/{name}-{theme}.png"), facecolor=c["bg"])
        plt.close(fig)


pct = lambda v: f"{round(v * 100)}%"

# 1. Scoreboard: one test set, the result against a reference everyone understands.
hbars("scoreboard",
      [("Agent Failure Tagger", H["pro_tagger_hit1"], True),
       (f"Always guess step {H['pro_const_step']}", H["pro_const_hit1"], False)],
      1.0, pct,
      f"Share of {H['pro_n']} failed runs where the first guess is the exact first bad step. Household-task agent, new tasks. "
      f"Step {H['pro_const_step']} is that agent's most common first bad step.")

# 2. Shortlist: options a reviewer checks to hold the right answer about 8 times in 10 (fewer is better).
hbars("shortlist",
      [("The model's short list", H["ctb_set_mean_size"], True),
       ("Reading from the first step", H["ctb_firstk_mean_size"], False)],
      18, lambda v: f"{v:.0f}",
      f"Options checked per run, fewer is better. {H['ctb_n']} coding-agent runs. Both hold the right answer "
      "(the first bad step, or 'no error' for clean runs) in about 8 of 10.")

# 3. Step ranking against a coin flip.
hbars("ranking",
      [("Tool-use agent runs", H["apb_step_auroc"], True),
       ("Coding-agent runs", H["ctb_step_auroc"], True),
       ("Coin flip", 0.5, False)],
      1.0, lambda v: f"{v:.2f}",
      "Chance that a bad step is ranked above a good one (0.5 = coin flip, 1.0 = perfect).", size=(8, 2.1))

# 4. Fine-tune story (validation, lower is better; same scoring recipe in all three bars).
hbars("finetune",
      [("Before fine-tuning", H["val_nll_frozen"], False),
       ("Short run, old scoring layer", H["val_nll_ft_stale_heads"], False),
       ("Full run, scoring layer retrained", H["val_nll_ft_refit"], True)],
      2.4, lambda v: f"{v:.2f}",
      "How wrong its confidence is on 176 validation runs (log-loss, lower is better).", size=(8, 2.2))

print(json.dumps(H, indent=1))
