"""Speed-section visuals for the README. Every plotted value is read from results/ or is derived from it (derived values are named in the captions).

python scripts/make_speed_visuals.py            -> assets/{barcode,launches,roofline,xray}-{light,dark}.png and assets/race-{light,dark}.gif
python scripts/make_speed_visuals.py --only race   (or barcode, launches, roofline, xray)
python scripts/make_speed_visuals.py --export MAIN_REPO_ROOT   -> results/speed_visuals_data.json from the engine outputs (needs torch; run once in the main repo)
Kernel timelines come from bench/barcode_trace.py (results/barcode_{base,opt}.json).
"""
import json
import math
import os
import re
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda p: json.load(open(os.path.join(ROOT, p), encoding="utf8"))
THEMES = {   # same palette as make_figures.py
    "light": dict(bg="#ffffff", fg="#1f2328", muted="#59636e", accent="#0969da", ref="#afb8c1", off="#eaeef2", tint="#ddf4ff", line="#d0d7de"),
    "dark": dict(bg="#0d1117", fg="#e6edf3", muted="#b7bdc8", accent="#4493f8", ref="#59636e", off="#1c2128", tint="#10243f", line="#30363d"),
}
os.makedirs(os.path.join(ROOT, "assets"), exist_ok=True)
ONLY = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None


def export(main_root):
    """first-error position per trace for both pipelines (needs torch): original = bench/reference_outputs.pt, optimised = results/engine_outs_4_graphs.pt"""
    import torch
    ref = torch.load(os.path.join(main_root, "bench/reference_outputs.pt"), weights_only=False)
    opt = torch.load(os.path.join(main_root, "results/engine_outs_4_graphs.pt"), weights_only=False)
    ids = [t["id"] for t in J("bench/bench_set.json")["traces"]]

    def frac(o):   # index of the predicted first-error step among the trace's steps, 0 = first step, 1 = last; None = no error predicted
        return None if o["first_error_step"] is None else o["ks"].index(o["first_error_step"]) / max(1, len(o["ks"]) - 1)
    json.dump({"ids": ids, "orig_first_error_frac": [frac(ref[i]) for i in ids], "opt_first_error_frac": [frac(opt[i]) for i in ids]}, open(os.path.join(ROOT, "results/speed_visuals_data.json"), "w"))
    print("exported", len(ids))


if "--export" in sys.argv:
    export(sys.argv[sys.argv.index("--export") + 1]); sys.exit(0)


def save(fig, name, theme, c, note, size, top=1.0):
    note = textwrap.fill(note, 125)
    bottom = (0.17 * (note.count("\n") + 1) + 0.05) / size[1]
    fig.text(0.01, 0.03, note, color=c["muted"], fontsize=9, va="bottom")
    fig.tight_layout(rect=(0, bottom, 1, top))
    fig.savefig(os.path.join(ROOT, f"assets/{name}-{theme}.png"), facecolor=c["bg"])
    plt.close(fig)


def bare(ax, c):
    ax.set_facecolor(c["bg"])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])


# ---------------------------------------------------------------- 1. GPU barcode
MM = re.compile(r"gemm|cutlass|xmma|cublas|gemv|nvjet|s16816|ampere_|sm80_|wgmma|splitk|matmul")
is_mm = lambda n: not re.search(r"flash|fmha", n.lower()) and bool(MM.search(n.lower()))


def barcode():
    B, O = J("results/barcode_base.json"), J("results/barcode_opt.json")
    span = max(B["span_us"], O["span_us"]) / 1e3
    size = (9, 5.5)
    for theme, c in THEMES.items():
        fig = plt.figure(figsize=size, dpi=200); fig.patch.set_facecolor(c["bg"])
        gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=0.38)
        top, zoom = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        for ax in (top, zoom):
            bare(ax, c)
        top.set_xlim(0, span); top.set_ylim(0, 10)
        for y0, d, lab, col in ((6.2, B, "Original pipeline", c["muted"]), (1.6, O, "Optimised engine", c["accent"])):
            for is_m in (False, True):
                rects = [(e[0] / 1e3, e[1] / 1e3) for e in d["events"] if is_mm(e[2]) == is_m]
                top.broken_barh(rects, (y0, 2.4), facecolors=c["accent"] if is_m else c["ref"], edgecolors=c["accent"] if is_m else c["ref"], linewidth=0.25)
            top.text(0, y0 + 3.0, lab, color=col, fontsize=11, fontweight="bold", va="bottom")
            top.text(span, y0 + 3.0, f"{d['n_kernel_events']:,} kernels · {d['span_us'] / 1e3:.0f} ms of GPU time", color=c["fg"], fontsize=11, ha="right", va="bottom")
        top.plot([0, span], [0.3, 0.3], color=c["line"], lw=1); top.set_ylim(0, 10.2)
        for t in range(0, int(span) + 1, 50):
            top.plot([t, t], [0.3, 0.0], color=c["muted"], lw=0.8); top.text(t, -0.25, f"{t} ms", color=c["muted"], fontsize=8, ha="center", va="top")
        # zoom: the same 3 ms window from the middle of each trace
        W = 3.0; zoom.set_xlim(0, W); zoom.set_ylim(-1.2, 8.0)
        for y0, d, lab in ((4.2, B, "Original"), (0.3, O, "Optimised")):
            m = d["span_us"] / 2e3 - W / 2
            for is_m in (False, True):
                rects = [(e[0] / 1e3 - m, e[1] / 1e3) for e in d["events"] if is_mm(e[2]) == is_m and m < (e[0] + e[1]) / 1e3 and e[0] / 1e3 < m + W]
                zoom.broken_barh(rects, (y0, 2.2), facecolors=c["accent"] if is_m else c["ref"], edgecolors=c["bg"], linewidth=0.3)
            n = sum(m < (e[0] + e[1]) / 1e3 and e[0] / 1e3 < m + W for e in d["events"])
            zoom.text(0, y0 + 2.4, f"{lab}: {n} kernels in this window", color=c["fg"], fontsize=9, va="bottom", ha="left")
        zoom.set_xlim(0, W); zoom.set_clip_on(False)
        zoom.text(0, 8.2, "Zoom: the same 3 ms window, taken from the middle of each trace", color=c["muted"], fontsize=9, va="bottom")
        for i, (lab, col) in enumerate((("matrix multiply", c["accent"]), ("everything else", c["ref"]))):
            top.add_patch(Rectangle((span * 0.62, 2.7 - i * 1.6), span * 0.025, 1.0, color=col, lw=0)); top.text(span * 0.66, 3.2 - i * 1.6, lab, color=c["fg"], fontsize=9, va="center")
        save(fig, "barcode", theme, c,
             f"One tick per GPU kernel: x = start time, width = duration; blank = GPU idle. One {B['n_tokens']:,}-token trace ({B['id']}), torch.profiler (CUPTI) kernel events; CUDA graphs on for the optimised strip. "
             f"Unprofiled wall time for this trace: {B['wall_ms_median_unprofiled']:.0f} ms vs {O['wall_ms_median_unprofiled']:.0f} ms (median of 7). This trace has {B['n_kernel_events']:,} and {O['n_kernel_events']} kernels; the averages are 1,389 and 299.", size, top=1.0)


# ---------------------------------------------------------------- 2. kernel-launch dot grids
def launches():
    nb = J("results/profile_baseline.json")["all"]["kernels_per_trace"]
    no = next(r for r in J("results/bench_engine.json") if r["name"] == "4_graphs")["kernels_per_trace"]
    nb, no = round(nb), round(no)
    size = (9, 3.9)
    for theme, c in THEMES.items():
        fig, ax = plt.subplots(figsize=size, dpi=200); fig.patch.set_facecolor(c["bg"]); bare(ax, c)
        cols = (45, 20); x0 = (0, cols[0] + 5)
        for (n, cc, x, col, lab) in ((nb, cols[0], x0[0], c["ref"], "Original"), (no, cols[1], x0[1], c["accent"], "Optimised")):
            i = np.arange(n); ax.scatter(x + i % cc, -(i // cc), s=9, color=col, linewidths=0)
        rows_b = math.ceil(nb / cols[0])
        ax.set_xlim(-1.5, x0[1] + cols[1] + 1); ax.set_ylim(-rows_b - 5.5, 6.5); ax.set_aspect("equal")
        ax.text(0, 1.8, "Original pipeline", color=c["muted"], fontsize=12, fontweight="bold")
        ax.text(x0[1], 1.8, "Optimised", color=c["accent"], fontsize=12, fontweight="bold")
        ax.text(0, -rows_b - 1.5, f"{nb:,}", color=c["fg"], fontsize=22, fontweight="bold", va="top")
        ax.text(x0[1], -math.ceil(no / cols[1]) - 1.5, f"{no:,}", color=c["accent"], fontsize=22, fontweight="bold", va="top")
        ax.text(x0[1], -math.ceil(no / cols[1]) - 6.2, f"{nb / no:.1f}x fewer launches per trace", color=c["fg"], fontsize=11, va="top")
        ax.text(0, 6.2, "One dot = one GPU kernel launched to score one trace", color=c["fg"], fontsize=11, va="bottom")
        save(fig, "launches", theme, c, f"Mean GPU kernels per trace as counted by torch.profiler: {nb:,} from results/profile_baseline.json (30 traces spread over length), {no} from results/bench_engine.json, "
             f"step 4_graphs (300 traces). {nb:,} / {no} = {nb / no:.1f}x is derived. With CUDA graphs the {no} kernels are replayed from one launch.", size)


# ---------------------------------------------------------------- 3. roofline
def roofline():
    G, T = J("results/gemm_check.json"), J("results/throughput_summary.json")
    P, ceil, bw = G["linear_params_per_model"], G["ceiling_tflops"], 144e9   # bandwidth: NotebookCheck spec, 96-bit GDDR6 at 12 Gbps = 12e9*96/8
    act = sum((k + n) * 2 for L in G["per_layer"] for _, k, n in L["linears"])   # [derived] bf16 bytes per token: every linear reads K inputs and writes N outputs
    ai = lambda t: 2 * P * t / (2 * P + t * act)
    tok = T["headline"]["mean_tokens"]; a0 = ai(tok); lo, hi = ai(256), ai(8192)
    b, o = T["flops"]["baseline_tflops_wall"], T["flops"]["engine_tflops_wall"]
    ridge = ceil * 1e12 / bw
    size = (9, 4.9)
    for theme, c in THEMES.items():
        fig, ax = plt.subplots(figsize=size, dpi=200); fig.patch.set_facecolor(c["bg"]); ax.set_facecolor(c["bg"])
        x = np.logspace(0, 3.6, 200)
        ax.fill_between(x, 1e-3, np.minimum(ceil, bw * x / 1e12), color=c["off"], lw=0)
        ax.plot(x, np.minimum(ceil, bw * x / 1e12), color=c["fg"], lw=1.6)
        for s in G["per_shape"]:
            M, K, N = s["M"], s["K"], s["N"]; ax.scatter(M * K * N / (M * K + K * N + M * N), s["bf16_tflops"], s=7, color=c["ref"], linewidths=0, zorder=3)
        ax.axvspan(lo, hi, ymin=0, ymax=0.04, color=c["accent"], alpha=0.6, lw=0)
        ax.plot([a0, a0], [b, o], color=c["accent"], lw=1, ls=":", zorder=4)
        ax.add_patch(FancyArrowPatch((a0, b * 1.12), (a0, o * 0.88), arrowstyle="-|>", mutation_scale=14, color=c["accent"], lw=2, zorder=5))
        ax.scatter([a0], [b], s=70, color=c["muted"], zorder=6); ax.scatter([a0], [o], s=90, color=c["accent"], zorder=6)
        ax.text(a0 * 1.2, b, f"original: {b:.1f} TFLOP/s ({b / ceil:.0%} of ceiling)", color=c["muted"], fontsize=10, va="center")
        ax.text(a0 * 1.2, o, f"optimised: {o:.1f} TFLOP/s ({o / ceil:.0%})", color=c["accent"], fontsize=10, fontweight="bold", va="center")
        ax.text(1.3, ceil * 1.1, f"compute ceiling {ceil} TFLOP/s (bf16 matmul, measured)", color=c["fg"], fontsize=9, va="bottom")
        ax.text(2.6, bw * 2.6 / 1e12 * 0.34, f"memory bandwidth {bw / 1e9:.0f} GB/s", color=c["fg"], fontsize=9, rotation=34, ha="left", va="top", rotation_mode="anchor")
        ax.text(lo * 1.05, 0.042, f"this workload, 256 to 8,192 tokens", color=c["accent"], fontsize=8, va="bottom")
        ax.text(1.3, 0.03, "grey dots: each linear layer shape of the model, timed alone", color=c["muted"], fontsize=8, va="bottom")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1, 4000); ax.set_ylim(0.02, 45)
        ax.set_xlabel("arithmetic intensity (FLOPs per byte moved)", color=c["fg"], fontsize=10); ax.set_ylabel("achieved TFLOP/s", color=c["fg"], fontsize=10)
        ax.set_yticks([0.1, 1, 10]); ax.set_yticklabels(["0.1", "1", "10"]); ax.tick_params(colors=c["muted"], labelsize=9, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.grid(color=c["line"], lw=0.5, alpha=0.6); ax.set_axisbelow(True)
        ax.set_title("Compute-bound, and now about half way to the ceiling", color=c["fg"], fontsize=14, fontweight="bold", loc="left")
        save(fig, "roofline", theme, c,
             f"Laptop RTX 3050 6 GB. Compute ceiling: measured {ceil} TFLOP/s bf16 matmul (results/gemm_check.json). Memory bandwidth {bw / 1e9:.0f} GB/s from NotebookCheck's spec page for this GPU (96-bit GDDR6 at 12 Gbps) [spec]. "
             f"[derived] Operating point: FLOPs = 2 x {P / 1e6:.1f}M linear params x tokens; bytes = bf16 weights ({2 * P / 1e6:.0f} MB, read once per trace) + {act / 1e3:.0f} KB of linear-layer input/output activations per token. "
             f"At the mean {tok:,.0f} tokens that is {a0:.0f} FLOPs/byte ({lo:.0f} to {hi:.0f} for 256 to 8,192 tokens); the memory-to-compute switch is at {ridge:.0f}. TFLOP/s from results/throughput_summary.json.", size)


# ---------------------------------------------------------------- 4. race GIF
def race():
    from PIL import Image, ImageDraw, ImageFont
    D = J("results/speed_visuals_data.json"); lb, lg = J("results/length_bands_base.json")["per_trace"], J("results/length_bands_graphs.json")["per_trace"]
    assert [r["id"] for r in lb] == D["ids"] == [r["id"] for r in lg]
    ends = {"orig": np.cumsum([r["lat_s"] for r in lb]), "opt": np.cumsum([r["lat_s"] for r in lg])}
    fr = {"orig": D["orig_first_error_frac"], "opt": D["opt_first_error_frac"]}
    DUR, FPS, HOLD = 8.0, 12.5, 2000
    comp = ends["orig"][-1] / DUR   # real seconds per animation second, same for both grids
    fdir = os.path.join(matplotlib.get_data_path(), "fonts/ttf"); S = 2
    F = lambda sz, b=False: ImageFont.truetype(os.path.join(fdir, "DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf"), sz * S)
    hexrgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
    W, H, COLS, ROWS, PITCH, TILE = 900, 470, 20, 15, 20, 16
    for theme, c in THEMES.items():
        lo_c, hi_c = (hexrgb("#b6d6ff"), hexrgb("#0a3a80")) if theme == "light" else (hexrgb("#16407a"), hexrgb("#a5d6ff"))
        cmap = lambda f: tuple(int(round(a + (b - a) * f)) for a, b in zip(lo_c, hi_c))
        none_c, off_c = hexrgb(c["ref"]), hexrgb(c["off"])
        lanes = (("orig", "Original pipeline", 30, c["muted"]), ("opt", "Optimised", 470, c["accent"]))

        def frame(t, final=False):
            im = Image.new("RGB", (W * S, H * S), hexrgb(c["bg"])); d = ImageDraw.Draw(im); real = t * comp
            for key, title, gx, tcol in lanes:
                d.text((gx * S, 14 * S), title, font=F(15, True), fill=hexrgb(tcol)); done = int((ends[key] <= real + 1e-9).sum())
                for i in range(300):
                    x, y = gx + (i % COLS) * PITCH, 48 + (i // COLS) * PITCH
                    noerr = i < done and fr[key][i] is None
                    col = off_c if i >= done else (hexrgb(c["bg"]) if noerr else cmap(fr[key][i]))
                    d.rounded_rectangle([x * S, y * S, (x + TILE) * S, (y + TILE) * S], radius=3 * S, fill=col, outline=none_c if noerr else None, width=2 * S if noerr else 0)
                d.text((gx * S, 362 * S), f"{done}", font=F(28, True), fill=hexrgb(tcol)); d.text(((gx + 66) * S, 378 * S), "/ 300 traces scored", font=F(12), fill=hexrgb(c["muted"]))
                el = min(real, ends[key][-1]); d.text((gx * S, 408 * S), f"{el:5.1f} s real time" + ("  (done)" if done == 300 else ""), font=F(12), fill=hexrgb(c["fg"]))
            for i in range(120):   # legend: colour ramp
                d.rectangle([(30 + i) * S, 440 * S, (31 + i) * S, 452 * S], fill=cmap(i / 119))
            d.text((156 * S, 439 * S), "first error the model predicts: early to late in the trace", font=F(10), fill=hexrgb(c["muted"]))
            d.rounded_rectangle([470 * S, 440 * S, 482 * S, 452 * S], radius=2 * S, fill=hexrgb(c["bg"]), outline=none_c, width=2 * S); d.text((488 * S, 439 * S), f"no error predicted (outline)      playback {comp:.1f}x real time", font=F(10), fill=hexrgb(c["muted"]))
            return im
        ts = list(np.arange(0, DUR, 1 / FPS)) + [DUR]
        ims = [frame(t).resize((W, H), Image.LANCZOS) for t in ts]
        pal = ims[-1].quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        fr_p = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]
        durs = [int(1000 / FPS)] * (len(fr_p) - 1) + [HOLD]
        out = os.path.join(ROOT, f"assets/race-{theme}.gif"); fr_p[0].save(out, save_all=True, append_images=fr_p[1:], duration=durs, loop=0, optimize=True, disposal=1)
        print(out, os.path.getsize(out) / 1e6, "MB", len(fr_p), "frames", "compression", round(comp, 2))


# ---------------------------------------------------------------- 5. model x-ray
def xray():
    G = J("results/gemm_check.json"); types = [L["type"] for L in G["per_layer"]]
    assert len(types) == 12
    GDN = [("residual +\nRMSNorm", "T"), ("in_proj\nqkv · z · a · b", "M"), ("causal\nconv1d", "L"), ("decay gate\n(Triton)", "T"), ("delta rule\n(GDN)", "L"), ("gated\nRMSNorm", "T"),
           ("out_proj", "M"), ("residual +\nRMSNorm", "T"), ("gate_up\nproj", "M"), ("SwiGLU", "T"), ("down\nproj", "M")]
    ATT = [("residual +\nRMSNorm", "T"), ("q (+gate)\nk · v proj", "M"), ("q/k\nRMSNorm", "C"), ("rotary", "C"), ("softmax\nattention", "L"), ("x sigmoid\ngate", "C"),
           ("o_proj", "M"), ("residual +\nRMSNorm", "T"), ("gate_up\nproj", "M"), ("SwiGLU", "T"), ("down\nproj", "M")]
    RH, X0, SW, SG = 0.5, 0.95, 0.6, 0.035
    H = 0.75 + 0.5 + 12 * RH + 0.75 + 0.75 + 0.8; size = (8.6, H)
    for theme, c in THEMES.items():
        fig = plt.figure(figsize=size, dpi=200); fig.patch.set_facecolor(c["bg"]); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, size[0]); ax.set_ylim(0, H); ax.axis("off")
        sty = {"T": (c["accent"], c["bg"], c["accent"]), "C": (c["tint"], c["fg"], c["accent"]), "M": (c["off"], c["fg"], c["line"]), "L": (c["bg"], c["muted"], c["ref"])}

        def block(x, y, w, h, txt, k, fs=6.6, lora=False):
            fc, tc, ec = sty[k]; ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec, lw=1.0, ls="--" if k == "L" else "-"))
            ax.text(x + w / 2, y + h / 2, txt, color=tc, fontsize=fs, ha="center", va="center", linespacing=1.05, fontweight="bold" if k == "T" else "normal")
            if lora: ax.scatter([x + w - 0.07], [y + h - 0.07], s=9, color=c["accent"], lw=0, zorder=5)
        ax.text(0.15, H - 0.35, "One scoring pass over a trace: 12 layers kept from the 24-layer model", color=c["fg"], fontsize=12, fontweight="bold", va="center")
        top = H - 0.75 - 0.34; block(X0, top, 3 * SW, 0.34, "token embedding + rotary table", "M", 7)
        ax.text(X0 + 3 * SW + 0.12, top + 0.17, "hidden size 1024 · up to 8,192 tokens, one trace at a time", color=c["muted"], fontsize=7, va="center")
        y = top - 0.12
        for i, t in enumerate(types):
            y -= RH; ops = ATT if t == "full_attention" else GDN
            if t == "full_attention": ax.add_patch(Rectangle((0.08, y - 0.03), X0 + 11 * (SW + SG) - 0.08, RH - 0.01, fc=c["tint"], alpha=0.35, lw=0))
            ax.text(0.15, y + (RH - 0.1) / 2 + 0.08, f"L{i + 1}", color=c["fg"], fontsize=7.5, fontweight="bold", va="center")
            ax.text(0.15, y + (RH - 0.1) / 2 - 0.08, "attention" if t == "full_attention" else "GDN", color=c["muted"], fontsize=6.5, va="center")
            for j, (txt, k) in enumerate(ops): block(X0 + j * (SW + SG), y, SW, RH - 0.1, txt, k, lora=(k == "M"))
        ybot = y - 0.03; ytop = top + 0.4; xb = X0 + 11 * (SW + SG) + 0.03
        ax.plot([xb, xb + 0.08, xb + 0.08, xb], [ytop, ytop, ybot, ybot], color=c["accent"], lw=1.6)
        ax.text(xb + 0.2, (ytop + ybot) / 2, "captured as one CUDA graph per length bucket (32 buckets)", color=c["accent"], fontsize=8, fontweight="bold", rotation=-90, va="center", ha="center")
        y -= 0.55; w = 4.9 * SW
        block(X0, y, w, 0.36, "mean-pool the hidden states of each step's tokens", "M", 7)
        ax.annotate("", xy=(X0 + w + 0.3, y + 0.18), xytext=(X0 + w + 0.02, y + 0.18), arrowprops=dict(arrowstyle="-|>", color=c["muted"]))
        block(X0 + w + 0.32, y, w + 0.4, 0.36, "scoring heads: first-error step · error? · run failed?", "M", 7)
        ax.text(X0, y - 0.15, "pooling and heads run after the graph, outside it", color=c["muted"], fontsize=7, va="center")
        ly = y - 0.5
        for n, (k, lab) in enumerate((("T", "hand-written Triton kernel (4 kinds)"), ("C", "fused by torch.compile"), ("M", "matrix multiply; dot = LoRA merged into the weights"), ("L", "library kernel, unchanged"))):
            lx, yy = 0.2 + (n % 2) * 3.7, ly - (n // 2) * 0.3; block(lx, yy, 0.3, 0.2, "", k, lora=(k == "M")); ax.text(lx + 0.4, yy + 0.1, lab, color=c["fg"], fontsize=7, va="center")
        note = textwrap.fill("Layer types, shapes and LoRA targets are read from results/gemm_check.json and artifacts/tagger_ft; ops follow scripts/engine.py. LoRA (rank 16) covers every matrix multiply in the 12 layers except in_proj a/b "
                             "and is merged into the base weights before scoring. The residual add is fused into the RMSNorm kernel. Layers 1-3, 5-7 and 9-11 are Gated DeltaNet (GDN, linear attention); layers 4, 8 and 12 are full attention.", 118)
        ax.text(0.15, 0.1, note, color=c["muted"], fontsize=8, va="bottom", linespacing=1.3)
        fig.savefig(os.path.join(ROOT, f"assets/xray-{theme}.png"), facecolor=c["bg"]); plt.close(fig)


for nm, fn in (("barcode", barcode), ("launches", launches), ("roofline", roofline), ("race", race), ("xray", xray)):
    if ONLY in (None, nm):
        fn()
