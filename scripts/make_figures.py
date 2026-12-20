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
    conf = v3["conformal_in_domain"]["codetracebench"]["0.8"]   # v3 short list on test, 80% target
    firstk = next(v for k, v in J("results/conformal.json")["in_domain_persource_cal"]["0.2"]["codetracebench"].items() if k.startswith("first-k"))
    ev = J("results/eval_v3.json")["start"]   # validation set: model and simple rules, error traces only
    rules = ["first step", "last step", "best constant", "keyword rule"]
    val = {}
    for src in ("APB val", "CTB val"):
        best = max(rules, key=lambda r: ev[r][src]["hit1"])
        val[src] = dict(n=int(ev["model (fine-tuned feats)"][src]["n"]), model=ev["model (fine-tuned feats)"][src]["hit1"],
                        rule=ev[best][src]["hit1"], rule_name=best)
    rf = v3["flag"]["run_failed"]
    refit = J("results/ft_refit.json")["point"]   # short 600-trace run (its own heads = the "old scoring layer" bar)
    refit_full = J("results/ft_full_refit.json")["point"]   # full 2-pass run, heads refit
    H = {
        "ctb_n": conf["n_test"],
        "ctb_set_coverage": conf["coverage"],
        "ctb_set_mean_size": conf["mean_size"],
        "ctb_firstk_coverage": firstk["coverage"],
        "ctb_firstk_mean_size": firstk["mean_size"],
        "ctb_reading_factor": firstk["mean_size"] / conf["mean_size"],
        "val": val,
        "flag_run_failed": {k: dict(n=rf[k]["n"], v2=rf[k]["v2_gate"][0], v3=rf[k]["v3_stack"][0]) for k in ("pooled", "CTB")},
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


def style(ax, c):
    ax.set_facecolor(c["bg"])
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, name, theme, c, note, size):
    note = textwrap.fill(note, 125)
    bottom = (0.17 * (note.count("\n") + 1) + 0.05) / size[1]
    fig.text(0.01, 0.03, note, color=c["muted"], fontsize=9, va="bottom")
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.savefig(os.path.join(ROOT, f"assets/{name}-{theme}.png"), facecolor=c["bg"])
    plt.close(fig)


def hbars(name, rows, xmax, fmt, scale_note, size=(8, 1.75), title=None):
    """rows: list of (label, value, is_result)."""
    for theme, c in THEMES.items():
        fig, ax = plt.subplots(figsize=size, dpi=200)
        fig.patch.set_facecolor(c["bg"]); style(ax, c)
        labels = [r[0] for r in rows][::-1]
        vals = [r[1] for r in rows][::-1]
        cols = [c["accent"] if r[2] else c["ref"] for r in rows][::-1]
        bars = ax.barh(labels, vals, color=cols, height=0.62)
        for b, v, r in zip(bars, vals, rows[::-1]):
            ax.text(b.get_width() + xmax * 0.015, b.get_y() + b.get_height() / 2, fmt(v), va="center",
                    color=c["accent"] if r[2] else c["muted"], fontsize=15, fontweight="bold" if r[2] else "normal")
        ax.set_xlim(0, xmax)
        ax.tick_params(axis="y", colors=c["fg"], labelsize=12, length=0)
        ax.xaxis.set_visible(False)
        if title:
            ax.set_title(title, color=c["fg"], fontsize=14, fontweight="bold", loc="left")
        save(fig, name, theme, c, scale_note, size)


def grouped(name, groups, series, ymax, fmt, title, note, size=(8, 3.4), hline=None, ylabel=None):
    """groups: list of labels; series: list of (name, values, is_result). Vertical grouped bars."""
    for theme, c in THEMES.items():
        fig, ax = plt.subplots(figsize=size, dpi=200)
        fig.patch.set_facecolor(c["bg"]); style(ax, c)
        w = 0.8 / len(series)
        for i, (sn, vals, res) in enumerate(series):
            xs = [g + (i - (len(series) - 1) / 2) * w for g in range(len(groups))]
            col = c["accent"] if res else c["ref"]
            bars = ax.bar(xs, vals, width=w * 0.92, color=col, label=sn)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.015, fmt(v), ha="center", va="bottom",
                        color=c["accent"] if res else c["muted"], fontsize=13, fontweight="bold" if res else "normal")
        if hline is not None:
            ax.axhline(hline, color=c["muted"], lw=1, ls="--")
            ax.text(len(groups) - 0.45, hline + ymax * 0.012, "chance 0.5", color=c["muted"], fontsize=9, ha="right")
        ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups)
        ax.set_ylim(0, ymax)
        ax.tick_params(axis="x", colors=c["fg"], labelsize=11, length=0)
        ax.yaxis.set_visible(False)
        ax.set_title(title, color=c["fg"], fontsize=14, fontweight="bold", loc="left")
        leg = ax.legend(frameon=False, fontsize=10, loc="upper right", ncol=len(series))
        for t in leg.get_texts():
            t.set_color(c["fg"])
        save(fig, name, theme, c, note, size)


pct = lambda v: f"{round(v * 100)}%"
fac = H["ctb_reading_factor"]

# 1. Scoreboard: steps a reviewer reads to find the first error (CodeTraceBench test, 80% target).
hbars("scoreboard",
      [("Agent Failure Tagger v3 short list", H["ctb_set_mean_size"], True),
       ("Reading from the top", H["ctb_firstk_mean_size"], False)],
      22, lambda v: f"{v:.1f} steps",
      f"Steps a reviewer reads per run to find the first error, fewer is better. {H['ctb_n']} CodeTraceBench test runs, 80% coverage target. "
      f"Coverage reached: short list {pct(H['ctb_set_coverage'])}, reading from the top {pct(H['ctb_firstk_coverage'])}.",
      size=(8, 2.2), title=f"The tagger cuts reading about {fac:.0f}x")

# 2. Start here against the best simple rule (validation set: rule numbers exist only there).
V = H["val"]
grouped("shortlist", [f"AgentProcessBench (n={V['APB val']['n']})", f"CodeTraceBench (n={V['CTB val']['n']})"],
        [("Best simple rule", [V["APB val"]["rule"], V["CTB val"]["rule"]], False),
         ("Agent Failure Tagger", [V["APB val"]["model"], V["CTB val"]["model"]], True)],
        0.85, pct, "Start here vs simple rules (validation set)",
        "Share of failed runs where the first guess is the exact first bad step (Hit@1). Validation set, error traces only; simple-rule numbers "
        "exist only on validation. Best rule: " + ", ".join(f"{k.split()[0]} {v['rule_name']}" for k, v in V.items()) +
        ". Model is the fine-tuned-features run from results/eval_v3.md, trained on Who&When dev folds 1-4, not the final v3.")

# 3. Flag: run-failed AUROC, v2 against v3 (test), with Terminus2 zero-shot in a second panel.
F = H["flag_run_failed"]
for theme, c in THEMES.items():
    size = (8, 3.4)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=size, dpi=200, gridspec_kw=dict(width_ratios=[2.1, 1]))
    fig.patch.set_facecolor(c["bg"]); style(a1, c); style(a2, c)
    grp = [("Both pooled", "pooled"), ("CodeTraceBench", "CTB")]
    w = 0.38
    for i, (nm, key, res) in enumerate([("v2", "v2", False), ("v3 Flag", "v3", True)]):
        xs = [g + (i - 0.5) * w for g in range(2)]
        vals = [F[k][key] for _, k in grp]
        bars = a1.bar(xs, vals, width=w * 0.92, color=c["accent"] if res else c["ref"], label=nm)
        for b, v in zip(bars, vals):
            a1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", color=c["accent"] if res else c["muted"],
                    fontsize=13, fontweight="bold" if res else "normal")
    a1.axhline(0.5, color=c["muted"], lw=1, ls="--"); a1.text(1.78, 0.512, "chance 0.5", color=c["muted"], fontsize=9, ha="right"); a1.set_xlim(-0.6, 1.8)
    a1.set_xticks(range(2)); a1.set_xticklabels([f"{g}\n(n={F[k]['n']})" for g, k in grp]); a1.set_ylim(0, 1.18)
    a1.tick_params(axis="x", colors=c["fg"], labelsize=10, length=0); a1.yaxis.set_visible(False)
    a1.set_title("Flagging failed runs (test)", color=c["fg"], fontsize=13, fontweight="bold", loc="left")
    lg = a1.legend(frameon=False, fontsize=10, loc="upper left", ncol=2)
    for t in lg.get_texts(): t.set_color(c["fg"])
    bars = a2.bar([0], [H["t2_step_auroc"]], width=0.55, color=c["accent"])
    a2.text(0, H["t2_step_auroc"] + 0.015, f"{H['t2_step_auroc']:.2f}", ha="center", color=c["accent"], fontsize=13, fontweight="bold")
    a2.axhline(0.5, color=c["muted"], lw=1, ls="--"); a2.text(0, 0.512, "chance 0.5", color=c["bg"], fontsize=9, ha="center", bbox=dict(fc=c["muted"], ec="none", pad=1))
    a2.set_xlim(-0.5, 0.5); a2.set_ylim(0, 1.18); a2.set_xticks([0]); a2.set_xticklabels(["Terminus2 steps\n(never trained on)"])
    a2.tick_params(axis="x", colors=c["fg"], labelsize=10, length=0); a2.yaxis.set_visible(False)
    a2.set_title("Ranking bad steps", color=c["fg"], fontsize=13, fontweight="bold", loc="left")
    save(fig, "ranking", theme, c,
         f"AUROC (0.5 = coin flip, 1.0 = perfect). Left: does the run fail, in-domain test, v2 model flag vs v3 Flag (model flag + last-2-steps text classifier). "
         f"Right: a bad step ranked above a good one, zero-shot, {H['t2_n_steps']} Terminus2 steps.", size)

# 4. Fine-tune story (validation, lower is better; same scoring recipe in all three bars).
hbars("finetune",
      [("Before fine-tuning", H["val_nll_frozen"], False),
       ("Short run, old scoring layer", H["val_nll_ft_stale_heads"], False),
       ("Full run, scoring layer retrained", H["val_nll_ft_refit"], True)],
      2.4, lambda v: f"{v:.2f}",
      "How wrong its confidence is on 176 validation runs (log-loss, lower is better).", size=(8, 2.2))

print(json.dumps(H, indent=1))
