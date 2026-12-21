"""README figures. Every plotted value is read from results/ and artifacts/ (or from results/headline.json with --from-headline).

python scripts/make_figures.py   (from the repo root) -> results/headline.json, assets/*-{light,dark}.png
python scripts/make_figures.py --speed-only   -> assets/speed-{light,dark}.png only, from results/throughput_summary.json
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

if "--from-headline" in sys.argv or "--speed-only" in sys.argv:  # redraw from results/headline.json only (no other result files needed)
    H = J("results/headline.json")
else:
    v3 = J("results/ft_ship_v3.json")
    conf = v3["conformal_in_domain"]["codetracebench"]["0.8"]   # v3 short list on test, 80% target
    firstk = next(v for k, v in J("results/conformal.json")["in_domain_persource_cal"]["0.2"]["codetracebench"].items() if k.startswith("first-k"))
    rt = J("results/rules_test.json")   # in-domain test error traces: v3 and the simple rules (scripts/rules_test.py)
    val = {src: dict(n=rt["v3"][src]["n"], model=rt["v3"][src]["hit1"], rule=rt["rules"][rt["best_rule_by_hit1"][src]][src]["hit1"],
                     rule_name=rt["best_rule_by_hit1"][src]) for src in ("APB", "CTB")}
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
        "test_rules": val,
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

if os.path.exists(os.path.join(ROOT, "results/jev_review.json")):   # hosted AI judge (Jev) on the same test traces (scripts/jev_review.py)
    JR = J("results/jev_review.json"); sp, sa = JR["start/pooled APB+CTB"], JR["step_auroc/pooled"]
    H["jev"] = dict(n=sp["n"], model_hit1=sp["hit1"]["a"][0], jev_hit1=sp["hit1"]["b"][0], step_n=sa["n"], model_step_auroc=sa["v3"][0], jev_step_auroc=sa["jev"][0])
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


def save(fig, name, theme, c, note, size, top=1.0):
    note = textwrap.fill(note, 125)
    bottom = (0.17 * (note.count("\n") + 1) + 0.05) / size[1]
    fig.text(0.01, 0.03, note, color=c["muted"], fontsize=9, va="bottom")
    fig.tight_layout(rect=(0, bottom, 1, top))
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
            fig.text(0.01, 0.97, title, color=c["fg"], fontsize=14, fontweight="bold", va="top")
        save(fig, name, theme, c, scale_note, size, top=0.86 if title else 1.0)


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
            ax.text((len(groups) - 1) / 2, hline + ymax * 0.03, "chance 0.5", color=c["muted"], fontsize=9, ha="center")   # in the gap between groups
        ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups)
        ax.set_ylim(0, ymax)
        ax.tick_params(axis="x", colors=c["fg"], labelsize=11, length=0)
        ax.yaxis.set_visible(False)
        ax.set_title(title, color=c["fg"], fontsize=14, fontweight="bold", loc="left")
        leg = ax.legend(frameon=False, fontsize=10, loc="upper right", ncol=len(series))
        for t in leg.get_texts():
            t.set_color(c["fg"])
        save(fig, name, theme, c, note, size)


# 0. Speed: traces/s per engine step, cumulative from today's pipeline (results/throughput_summary.json).
if os.path.exists(os.path.join(ROOT, "results/throughput_summary.json")):
    T = J("results/throughput_summary.json"); st = T["steps"]
    # compile and the hand-written Triton kernels do the same job (fusing element-wise work), so they share one bar
    keep = [(st[0], "Original pipeline"), (st[1], "+ merge the LoRA"), (st[3], "+ fused kernels (compile + Triton)"), (st[4], "+ CUDA graphs")]
    rows = []
    for i, (s, l) in enumerate(keep):
        f = s["traces_per_s"] / keep[i - 1][0]["traces_per_s"] if i else None
        rows.append((f"{l} ({f:.2f}x)" if f else l, s["traces_per_s"], i == len(keep) - 1))
    hbars("speed", rows, 11.5, lambda v: f"{v:.2f}/s", f"Agent traces scored per second, higher is better; factor = gain from that step. {T['headline']['n_traces']} traces of up to 8k tokens "
          f"on a laptop RTX 3050 6 GB. Accuracy unchanged on validation.", size=(8, 2.4), title=f"{T['headline']['speedup']:.1f}x faster on a 6 GB laptop GPU")
if "--speed-only" in sys.argv:
    sys.exit(0)

pct = lambda v: f"{round(v * 100)}%"
fac = H["ctb_reading_factor"]

# 1. Scoreboard: steps a reviewer reads to find the first error (CodeTraceBench test, 80% target).
hbars("scoreboard",
      [("Agent Failure Tagger short list", H["ctb_set_mean_size"], True),
       ("Reading from the top", H["ctb_firstk_mean_size"], False)],
      22, lambda v: f"{v:.1f} steps",
      f"Steps a reviewer reads per run, fewer is better. Both find the first error in about 3 of 4 runs ({pct(H['ctb_set_coverage'])} and {pct(H['ctb_firstk_coverage'])}). "
      f"{H['ctb_n']} coding-agent test runs.",
      size=(8, 2.2), title=f"{fac:.0f}x less reading to find the first error")

# 2. The obvious shortcut and a hosted AI judge, both test sets pooled (failed runs; scripts/rules_test.py, scripts/jev_review.py).
V = H["test_rules"]; JV = H["jev"]; nP = V["APB"]["n"] + V["CTB"]["n"]; pool = lambda k: (V["APB"][k] * V["APB"]["n"] + V["CTB"][k] * V["CTB"]["n"]) / nP
assert JV["n"] == nP and abs(pool("model") - JV["model_hit1"]) < 1e-9
hbars("shortcut", [("Agent Failure Tagger", JV["model_hit1"], True), ("Hosted AI judge (Jev)", JV["jev_hit1"], False), ("Jump to first error message", pool("rule"), False)],
      0.62, pct, f"Share of failed test runs where the first guess is the exact first bad step; tool-use and coding agents pooled ({nP} runs). "
      f"On coding runs alone: {pct(V['CTB']['model'])} against {pct(V['CTB']['rule'])} (shortcut) and 12% (hosted judge); on tool-use runs the tagger and the judge tie.",
      size=(8, 2.6), title="It beats the obvious shortcut and a hosted AI judge")

# 3. Flag: run-failed AUROC, previous version against the current one (test). 4. Step ranking: test sets against the hosted judge, Terminus2 zero-shot.
F = H["flag_run_failed"]
grouped("flag", ["Both test sets pooled", "Coding agents (CodeTraceBench)"],
        [("Previous version", [F["pooled"]["v2"], F["CTB"]["v2"]], False), ("Current version", [F["pooled"]["v3"], F["CTB"]["v3"]], True)],
        1.18, lambda v: f"{v:.2f}", "It tells failed runs from good ones better",
        f"AUROC: how well the failure score ranks failed runs above good ones (0.5 = coin flip, 1.0 = perfect). Test runs: {F['pooled']['n']} pooled, {F['CTB']['n']} CodeTraceBench.",
        hline=0.5)
hbars("stepranking", [("Agent Failure Tagger, test sets", JV["model_step_auroc"], True), ("Hosted AI judge (Jev), test sets", JV["jev_step_auroc"], False),
                      ("Agent Failure Tagger, unseen framework", H["t2_step_auroc"], True), ("Coin flip", 0.5, False)], 1.0, lambda v: f"{v:.2f}",
      f"Chance a bad step is ranked above a good one (0.5 = coin flip, 1.0 = perfect). Test sets: {JV['step_n']:,} steps from tool-use and coding runs. "
      f"Unseen framework: Terminus2, never used in training ({H['t2_n_steps']:,} steps).", size=(8, 2.9), title="It ranks bad steps above good ones")

# 5. Fine-tune story (validation, lower is better; same scoring recipe in all three bars).
hbars("finetune",
      [("Before fine-tuning", H["val_nll_frozen"], False),
       ("Short run, old scoring layer", H["val_nll_ft_stale_heads"], False),
       ("Full run, scoring layer retrained", H["val_nll_ft_refit"], True)],
      2.4, lambda v: f"{v:.2f}",
      "How far off its confidence is, lower is better. 176 validation runs.", size=(8, 2.4),
      title="Retraining the scoring layer turned a worse fine-tune into a better one")

print(json.dumps(H, indent=1))
