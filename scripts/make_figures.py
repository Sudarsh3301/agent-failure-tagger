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
    v3 = J("results/ft_ship_v3.json")
    conf = v3["conformal_in_domain"]["codetracebench"]["0.8"]   # v3 short list on test
    firstk = next(v for k, v in J("results/conformal.json")["in_domain_persource_cal"]["0.2"]["codetracebench"].items() if k.startswith("first-k"))
    refit = J("results/ft_refit.json")["point"]   # short 600-trace run (its own heads = the "old scoring layer" bar)
    refit_full = J("results/ft_full_refit.json")["point"]   # full 2-pass run, heads refit
    pooled = v3["wwp"]["frameworks"]["ALL (pooled)"]   # Who&When Pro test, alfagent excluded
    H = {
        "pro_n": pooled["v3"]["n"],
        "pro_v3_hit1": pooled["v3"]["hit1"],
        "pro_tfidf_hit1": pooled["tfidf"]["hit1"],
        "pro_rule_hit1": pooled["rule"]["hit1"],
        "ctb_n": conf["n_test"],
        "ctb_set_coverage": conf["coverage"],
        "ctb_set_mean_size": conf["mean_size"],
        "ctb_firstk_coverage": firstk["coverage"],
        "ctb_firstk_mean_size": firstk["mean_size"],
        # in-domain step AUROC is not in the v3 results; Terminus2 (never trained on) is
        "t2_step_auroc": v3["t2"]["metrics"]["v3"]["all"]["step_is_error"]["auroc"][0],
        "t2_n_steps": v3["t2"]["metrics"]["v3"]["all"]["step_is_error"]["n"],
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

# 1. Scoreboard: Who&When Pro test (alfagent excluded), v3 against the rule and the text baseline.
hbars("scoreboard",
      [("Agent Failure Tagger v3", H["pro_v3_hit1"], True),
       ("Text baseline (TF-IDF)", H["pro_tfidf_hit1"], False),
       ("Best position rule", H["pro_rule_hit1"], False)],
      1.0, pct,
      f"Share of {H['pro_n']} failed runs where the first guess is the exact first bad step (Who&When Pro test, alfagent excluded). "
      "v3 matches a text baseline; this is not claimed as model skill.", size=(8, 2.1))

# 2. Shortlist: options a reviewer checks to hold the right answer about 8 times in 10 (fewer is better).
hbars("shortlist",
      [("The model's short list", H["ctb_set_mean_size"], True),
       ("Reading from the first step", H["ctb_firstk_mean_size"], False)],
      18, lambda v: f"{v:.1f}",
      f"Options checked per run, fewer is better. {H['ctb_n']} coding-agent runs. Both hold the right answer "
      f"(the first bad step, or 'no error' for clean runs) in about 8 of 10 ({pct(H['ctb_set_coverage'])} and {pct(H['ctb_firstk_coverage'])}).")

# 3. Step ranking against a coin flip (Terminus2: an agent framework the model never trained on).
hbars("ranking",
      [("Terminus2 runs (never trained on)", H["t2_step_auroc"], True),
       ("Coin flip", 0.5, False)],
      1.0, lambda v: f"{v:.2f}",
      "Chance that a bad step is ranked above a good one (0.5 = coin flip, 1.0 = perfect).")

# 4. Fine-tune story (validation, lower is better; same scoring recipe in all three bars).
hbars("finetune",
      [("Before fine-tuning", H["val_nll_frozen"], False),
       ("Short run, old scoring layer", H["val_nll_ft_stale_heads"], False),
       ("Full run, scoring layer retrained", H["val_nll_ft_refit"], True)],
      2.4, lambda v: f"{v:.2f}",
      "How wrong its confidence is on 176 validation runs (log-loss, lower is better).", size=(8, 2.2))

print(json.dumps(H, indent=1))
