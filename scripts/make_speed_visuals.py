"""Speed-section visuals for the README. Every plotted value is read from results/ or is derived from it (derived values are named in the captions).

python scripts/make_speed_visuals.py            -> assets/{barcode,launches,roofline,xray,architecture}-{light,dark}.png and assets/race-{light,dark}.gif
python scripts/make_speed_visuals.py --only race   (or barcode, launches, roofline, xray, architecture)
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
    """Two panels. Left: the 12 kept layers drawn as one 4-layer block x3, with measured kernels per layer.
    Right: one Gated DeltaNet layer, every kernel of the original pipeline as a square, grouped by the op it belongs to, over the kernel(s) that replaced it."""
    B, O = J("results/barcode_base.json"), J("results/barcode_opt.json")
    nb, no = [e[2] for e in B["events"]], [e[2] for e in O["events"]]
    anc = lambda n: [i for i, x in enumerate(n) if "causal_conv1d" in x or "flash_fwd" in x]   # one anchor per layer
    ab, ao = anc(nb), anc(no); assert len(ab) == len(ao) == 12
    gdn_b, gdn_o = ab[2] - ab[1], ao[2] - ao[1]                       # layer 2 -> 3: one steady-state GDN layer
    att_b, att_o = ab[4] - ab[2] - gdn_b, ao[4] - ao[2] - gdn_o       # layers 3+4 minus one GDN layer
    blk_b, blk_o = 3 * gdn_b + att_b, 3 * gdn_o + att_o
    assert 3 * (ab[4] - ab[0]) == 3 * blk_b                           # the block repeats exactly

    # ---- split layer 2 into the ops it is made of (window starts at the residual add that the fused norm absorbs)
    def groups(n, conv, opt):
        s = conv - (5 if opt else 29); w = list(range(s, s + (gdn_o if opt else gdn_b)))
        nm = lambda i: n[i]
        first = lambda pat, after: next(i for i in w if i >= after and re.search(pat, nm(i)))
        mm = lambda i: is_mm(nm(i))
        l2 = first("l2norm", conv); cs = first("cumsum", conv); o = first("chunk_fwd_kernel_o", conv)
        out = next(i for i in w if i > o and mm(i))
        res = next(i for i in w if i > out and (re.search(r"CUDAFunctor_add<c10::BFloat1|_add_rms", nm(i))))
        gu = next(i for i in w if i > res and mm(i))
        dn = next(i for i in w if i > gu and re.search(r"s1688gemm|128x128_ldg8", nm(i)))
        inp = next(i for i in w if mm(i))
        sw = [i for i in w if gu <= i < dn and re.search(r"silu|BinaryFunctor|_swiglu", nm(i))]
        G = [("residual add\n+ RMSNorm", list(range(s, inp)), "T"),
             ("in_proj\n(4 matmuls)", list(range(inp, conv)), "M"),
             ("causal\nconv1d", [conv], "L"),
             ("decay\ngate", list(range(conv + 1, l2 - 3)), "T"),
             ("q/k prep\n+ L2 norm", list(range(l2 - 3, cs)), "L"),
             ("delta rule\n(GDN core)", list(range(cs, o + 1)), "L"),
             ("gated\nRMSNorm", list(range(o + 1, out)), "T"),
             ("out_proj", list(range(out, res)), "M"),
             ("residual add\n+ RMSNorm", list(range(res, gu)), "T"),
             ("gate + up\nproj", [i for i in range(gu, dn) if i not in sw], "M"),
             ("SwiGLU", sw, "T"),
             ("down_proj", list(range(dn, s + len(w))), "M")]
        assert sum(len(g[1]) for g in G) == len(w), (opt, [len(g[1]) for g in G], len(w))
        return G
    GB, GO = groups(nb, ab[1], False), groups(no, ao[1], True)
    t_b = sum(B["events"][i][1] for g in GB for i in g[1]) / 1e3; t_o = sum(O["events"][i][1] for g in GO for i in g[1]) / 1e3

    size = (12.0, 5.25)
    lab_s = ["add +\nRMSNorm", "in_proj", "causal\nconv1d", "decay\ngate", "q/k prep,\nL2 norm", "delta rule\n(GDN core)", "gated\nRMSNorm", "out_proj", "add +\nRMSNorm", "gate +\nup proj", "SwiGLU", "down_proj"]
    for theme, c in THEMES.items():
        fig = plt.figure(figsize=size, dpi=200); fig.patch.set_facecolor(c["bg"]); ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, size[0]); ax.set_ylim(0, size[1]); ax.axis("off")
        sty = {"T": (c["accent"], c["bg"], c["accent"]), "M": (c["off"], c["fg"], c["muted"]), "L": (c["bg"], c["muted"], c["ref"])}

        def box(x, y, w, h, txt="", k="M", fs=8):
            fc, tc, ec = sty[k]
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=1.0, ls="--" if k == "L" else "-"))
            if txt: ax.text(x + w / 2, y + h / 2, txt, color=tc, fontsize=fs, ha="center", va="center", fontweight="bold" if k == "T" else "normal", linespacing=1.1)

        ax.text(0.25, 4.95, f"Inside one scoring pass: where {B['n_kernel_events']:,} GPU kernels became {O['n_kernel_events']}", color=c["fg"], fontsize=14, fontweight="bold", va="center")
        # ---------------- left: the model, block drawn once
        X, W = 0.85, 2.95
        ax.add_patch(FancyBboxPatch((X - 0.1, 1.76), W + 0.2, 2.9, boxstyle="round,pad=0,rounding_size=0.08", fc="none", ec=c["accent"], lw=1.2, ls=(0, (4, 2))))
        ax.text(X + W + 0.05, 4.66, " one CUDA graph per length bucket ", color=c["accent"], fontsize=7.5, fontweight="bold", ha="right", va="center", backgroundcolor=c["bg"])
        box(X, 4.12, W, 0.34, "token embedding", "M", 8.5)
        rows = [("Gated DeltaNet", "linear attention", gdn_b, gdn_o)] * 3 + [("Full attention", "softmax, flash kernel", att_b, att_o)]
        ax.text(X + W - 0.1, 3.98, "kernels per layer", color=c["muted"], fontsize=7, ha="right", va="center")
        y = 3.88; ytop = y
        for i, (a, b2, kb, ko) in enumerate(rows):
            y -= 0.52; hi = i == 0
            ax.add_patch(FancyBboxPatch((X, y), W, 0.46, boxstyle="round,pad=0,rounding_size=0.05", fc=c["tint"] if hi else c["bg"], ec=c["accent"] if hi else c["line"], lw=1.6 if hi else 1.0))
            ax.text(X + 0.12, y + 0.3, a, color=c["fg"], fontsize=9.5, fontweight="bold", va="center")
            ax.text(X + 0.12, y + 0.12, b2, color=c["muted"], fontsize=7.5, va="center")
            ax.text(X + W - 0.5, y + 0.23, f"{kb} →", color=c["muted"], fontsize=9.5, va="center", ha="right")
            ax.text(X + W - 0.12, y + 0.23, f"{ko}", color=c["accent"], fontsize=9.5, va="center", ha="right", fontweight="bold")
            if hi: hx, hy0, hy1 = X + W, y, y + 0.46
        ybot = y
        bx = X - 0.22
        ax.plot([bx + 0.08, bx, bx, bx + 0.08], [ytop - 0.06, ytop - 0.06, ybot, ybot], color=c["fg"], lw=1.4)
        ax.text(bx - 0.06, (ytop + ybot) / 2 + 0.16, "×3", color=c["fg"], fontsize=16, fontweight="bold", va="center", ha="right")
        ax.text(bx - 0.06, (ytop + ybot) / 2 - 0.16, f"{blk_b}\n→ {blk_o}\nper\nblock", color=c["muted"], fontsize=7, va="top", ha="right", linespacing=1.1)
        box(X, 1.24, W, 0.36, "pool each step · scoring heads", "M", 8.5)
        ax.text(X, 0.9, f"{B['n_kernel_events']:,} → {O['n_kernel_events']} kernels", color=c["fg"], fontsize=13, fontweight="bold", va="center")
        ax.text(X, 0.68, f"per pass, for this {B['n_tokens']:,}-token trace", color=c["muted"], fontsize=8, va="center")

        # ---------------- right: zoom into one GDN layer
        RX, RW = 4.55, 7.2; PB, PT = 0.62, 4.66
        ax.add_patch(FancyBboxPatch((RX - 0.12, PB), RW + 0.22, PT - PB, boxstyle="round,pad=0,rounding_size=0.08", fc=c["bg"], ec=c["accent"], lw=1.2))
        ax.plot([hx, RX - 0.12], [hy1, PT], color=c["accent"], lw=0.8, alpha=0.6); ax.plot([hx, RX - 0.12], [hy0, PB], color=c["accent"], lw=0.8, alpha=0.6)
        ax.text(RX + 0.05, 4.42, "Zoom: one Gated DeltaNet layer", color=c["fg"], fontsize=11, fontweight="bold", va="center")
        ax.text(RX + RW - 0.02, 4.42, f"{gdn_b} kernels, {t_b:.1f} ms  →  {gdn_o} kernels, {t_o:.1f} ms", color=c["muted"], fontsize=8.5, va="center", ha="right")
        ax.text(RX + 0.05, 4.17, "Top: one square per kernel the original pipeline launched.   Bottom: the kernel(s) that replaced them.", color=c["muted"], fontsize=8, va="center")
        cw = RW / 12; sq, gap = 0.095, 0.03; per = 4; ytB = 3.86
        for j, ((_, ib, k), (_, io, _)) in enumerate(zip(GB, GO)):
            cx = RX + j * cw + cw / 2; x0 = cx - (per * sq + (per - 1) * gap) / 2
            for m, i in enumerate(ib):
                r, q = divmod(m, per); col = c["muted"] if k == "L" else (c["fg"] if is_mm(nb[i]) else c["ref"])
                ax.add_patch(Rectangle((x0 + q * (sq + gap), ytB - r * (sq + gap)), sq, sq, fc=c["bg"] if k == "L" else col, ec=col, lw=0.6))
            ax.text(cx, 3.07, lab_s[j], color=c["fg"], fontsize=7.3, ha="center", va="center", linespacing=1.1)
            ax.text(cx, 2.72, f"{len(ib)} → {len(io)}", color=c["accent"] if len(io) < len(ib) else c["muted"], fontsize=8.5, ha="center", va="center", fontweight="bold")
            ax.annotate("", xy=(cx, 2.31), xytext=(cx, 2.58), arrowprops=dict(arrowstyle="-|>", color=c["ref"], lw=0.9))
            ww = cw - 0.07
            txt = {"T": "Triton", "L": "same"}.get(k, "matmul" if len(io) == 1 else f"{len(io)} matmuls")
            box(cx - ww / 2, 1.88, ww, 0.42, txt, k, 7.3 if len(txt) < 8 else 6.6)
        items = [("sq", c["ref"], c["ref"], "small element-wise or copy kernel"), ("T", None, None, "hand-written Triton kernel (fuses the small ops)"),
                 ("sq", c["fg"], c["fg"], "matrix multiply (incl. the fp32 LoRA side paths)"), ("M", None, None, "matrix multiply, LoRA merged into the weights"),
                 ("sq", c["bg"], c["muted"], "library kernel"), ("L", None, None, "library kernel, unchanged")]
        for n_, (kind, fc, ec, lab) in enumerate(items):
            lx = RX + 0.08 + (n_ % 2) * 3.55; yy = 1.5 - (n_ // 2) * 0.26
            if kind == "sq": ax.add_patch(Rectangle((lx + 0.02, yy - 0.05), 0.1, 0.1, fc=fc, ec=ec, lw=0.6))
            else: box(lx - 0.02, yy - 0.08, 0.18, 0.16, "", kind)
            ax.text(lx + 0.24, yy, lab, color=c["fg"], fontsize=7.5, va="center")
        note = textwrap.fill(f"Measured with torch.profiler (CUPTI) on one {B['n_tokens']:,}-token trace ({B['id']}), results/barcode_{{base,opt}}.json. Kernels per layer are counted between consecutive layers' "
                             f"conv or attention kernels, so they are exact for this trace. The zoom is layer 2; its window starts at the residual add that the fused norm absorbs. In the attention layer, torch.compile "
                             f"fuses the small ops. The other kernels in the total are the embedding, pooling and heads, outside the 12 layers.", 200)
        ax.text(0.25, 0.08, note, color=c["muted"], fontsize=7.2, va="bottom", linespacing=1.3)
        fig.savefig(os.path.join(ROOT, f"assets/xray-{theme}.png"), facecolor=c["bg"]); plt.close(fig)


# ---------------------------------------------------------------- 6. architecture (Raschka-style)
# Qwen3.5-0.8B-Base text_config (huggingface.co/Qwen/Qwen3.5-0.8B-Base config.json); shapes below are checked against results/gemm_check.json
QWEN = dict(vocab=248320, d=1024, ff=3584, heads=8, kv=2, head_dim=256, lin_heads=16, lin_dim=128, conv=4, rope_frac=0.25, layers=24)


def architecture():
    G = J("results/gemm_check.json"); L = G["per_layer"]; q = QWEN
    sh = {t: {n: (i, o) for n, i, o in next(x for x in L if x["type"] == t)["linears"]} for t in ("linear_attention", "full_attention")}
    g, a = sh["linear_attention"], sh["full_attention"]
    assert g["in_proj_qkv"][1] == 3 * q["lin_heads"] * q["lin_dim"] and a["q_proj"][1] == 2 * q["heads"] * q["head_dim"] and a["k_proj"][1] == q["kv"] * q["head_dim"]
    assert g["mlp.gate_up_fused"][1] == 2 * q["ff"]
    # LoRA r16 on every projection except in_proj a/b; gate_up is two LoRA'd matrices (gate, up) in the adapter
    R = 16
    split = lambda s: {**{k: v for k, v in s.items() if k != "mlp.gate_up_fused"}, "gate": (q["d"], q["ff"]), "up": (q["d"], q["ff"])}
    lora = lambda s: sum(R * (i + o) for k, (i, o) in split(s).items() if k not in ("in_proj_a", "in_proj_b"))
    types = [x["type"] for x in L]; n_g, n_a = types.count("linear_attention"), types.count("full_attention")
    n_lora = n_g * lora(g) + n_a * lora(a); assert n_lora == 5_111_808     # = parameter count of artifacts/tagger_ft/lora.pt
    w_layers = sum(i * o for x in L for _, i, o in x["linears"])
    f = lambda v: f"{v:,}"
    size = (12.0, 12.4)
    PAL = {"light": dict(gdn="#ddf4ff", att="#fbefff", mlp="#dafbe1", lora="#bc4c00", lorabg="#fff1e5", head="#ddf4ff"),
           "dark": dict(gdn="#0c2d4a", att="#2a1a3d", mlp="#0f2e1a", lora="#f0883e", lorabg="#3d2410", head="#10243f")}
    for theme, c in THEMES.items():
        p = PAL[theme]
        fig = plt.figure(figsize=size, dpi=200); fig.patch.set_facecolor(c["bg"]); ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, size[0]); ax.set_ylim(0, size[1]); ax.axis("off")

        def rbox(x, y, w, h, fc, ec, lw=1.0, ls="-", r=0.06, z=1):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

        def lin(x, y, w, h, name, dims, has_lora=True, fs=7.6):
            rbox(x, y, w, h, c["off"], c["muted"], z=3)
            tx = x + (w - (0.42 if has_lora else 0)) / 2
            ax.text(tx, y + h * 0.64, name, color=c["fg"], fontsize=fs, ha="center", va="center", fontweight="bold", zorder=4)
            ax.text(tx, y + h * 0.28, dims, color=c["muted"], fontsize=fs - 0.8, ha="center", va="center", zorder=4)
            if has_lora:
                rbox(x + w - 0.42, y + h / 2 - 0.1, 0.36, 0.2, p["lorabg"], p["lora"], r=0.05, z=4)
                ax.text(x + w - 0.24, y + h / 2, "LoRA", color=p["lora"], fontsize=6.4, ha="center", va="center", fontweight="bold", zorder=5)

        def op(x, y, w, h, txt, fs=7.6, bold=False):
            rbox(x, y, w, h, c["bg"], c["ref"], z=3)
            ax.text(x + w / 2, y + h / 2, txt, color=c["fg"], fontsize=fs, ha="center", va="center", zorder=4, fontweight="bold" if bold else "normal", linespacing=1.1)

        def arrow(x0, y0, x1, y1, col=None, lw=1.0):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=col or c["muted"], lw=lw, shrinkA=0, shrinkB=0), zorder=2)

        def plus(x, y):
            ax.add_patch(plt.Circle((x, y), 0.1, fc=c["bg"], ec=c["fg"], lw=1.0, zorder=4))
            ax.text(x, y - 0.005, "+", color=c["fg"], fontsize=9, ha="center", va="center", zorder=5)

        def layer(x0, w, title, rows, mod_col, mod_title, badge):
            """one decoder layer, bottom to top: norm, mixer module, add, norm, SwiGLU, add. rows = mixer rows bottom-up, each a list of (kind, args)"""
            cx = x0 + w / 2; ix, iw = x0 + 0.38, w - 0.55
            rbox(x0, 2.55, w, 6.55, c["bg"], c["line"], lw=1.3, r=0.1, z=1)
            ax.text(x0 + 0.15, 8.88, title, color=c["fg"], fontsize=10.5, fontweight="bold", va="center")
            rbox(x0 + w - 0.62, 8.76, 0.5, 0.26, c["fg"], c["fg"], r=0.06, z=3); ax.text(x0 + w - 0.37, 8.89, badge, color=c["bg"], fontsize=8.5, ha="center", va="center", fontweight="bold", zorder=4)
            y = 2.72; op(ix, y, iw, 0.26, "RMSNorm"); ystart = y
            # mixer module
            my = y + 0.42; mh = len(rows) * 0.44 + 0.34
            rbox(ix - 0.08, my, iw + 0.16, mh, mod_col, c["line"], r=0.08, z=2)
            ax.text(ix, my + mh - 0.16, mod_title, color=c["fg"], fontsize=8, fontweight="bold", va="center", zorder=3)
            arrow(cx, y + 0.26, cx, my + 0.08)
            ry = my + 0.08
            for k, row in enumerate(rows):
                n = len(row); gap = 0.08; ws = [r_[2] if len(r_) > 2 else 1 for r_ in row]; tot = sum(ws); xx = ix
                for kind, args, *wt in row:
                    ww = (iw - gap * (n - 1)) * (wt[0] if wt else 1) / tot
                    (lin if kind == "lin" else op)(xx, ry, ww, 0.36, *args); xx += ww + gap
                if k < len(rows) - 1: arrow(cx, ry + 0.36, cx, ry + 0.44)
                ry += 0.44
            y = my + mh + 0.18; arrow(cx, my + mh, cx, y - 0.1); plus(cx, y)
            # residual 1
            rx = x0 + 0.18; ax.plot([cx, rx, rx, cx - 0.1], [ystart - 0.08, ystart - 0.08, y, y], color=c["muted"], lw=1.0, zorder=1)
            y2 = y + 0.22; arrow(cx, y + 0.1, cx, y2); op(ix, y2, iw, 0.26, "RMSNorm"); ystart2 = y2
            my2 = y2 + 0.42; rbox(ix - 0.08, my2, iw + 0.16, 1.6, p["mlp"], c["line"], r=0.08, z=2)
            ax.text(ix, my2 + 1.44, "SwiGLU feed-forward", color=c["fg"], fontsize=8, fontweight="bold", va="center", zorder=3)
            arrow(cx, y2 + 0.26, cx, my2 + 0.08)
            hw = (iw - 0.08) / 2
            lin(ix, my2 + 0.08, hw, 0.36, "gate", f"{f(q['d'])} → {f(q['ff'])}"); lin(ix + hw + 0.08, my2 + 0.08, hw, 0.36, "up", f"{f(q['d'])} → {f(q['ff'])}")
            arrow(cx, my2 + 0.44, cx, my2 + 0.52); op(ix, my2 + 0.52, iw, 0.3, "SiLU(gate) × up")
            arrow(cx, my2 + 0.82, cx, my2 + 0.9); lin(ix, my2 + 0.9, iw, 0.36, "down", f"{f(q['ff'])} → {f(q['d'])}")
            y3 = my2 + 1.6 + 0.2; arrow(cx, my2 + 1.6, cx, y3 - 0.1); plus(cx, y3)
            ax.plot([cx, rx, rx, cx - 0.1], [ystart2 - 0.08, ystart2 - 0.08, y3, y3], color=c["muted"], lw=1.0, zorder=1)
            return cx, y3

        ax.text(0.4, 12.05, "agent-failure-tagger: Kev-0.8B cut to 12 layers, a rank-16 LoRA, and small trained heads", color=c["fg"], fontsize=14.5, fontweight="bold", va="center")
        ax.text(0.4, 11.75, "Read bottom to top. Grey matrices are frozen; orange LoRA adapters and the blue heads are what we trained.", color=c["muted"], fontsize=9.5, va="center")
        # input + embedding
        gx_in = 1.0 + 4.85 / 2
        op(1.0, 0.9, 7.4, 0.36, f"Rendered agent trace: the task, then each step's action and observation (up to {f(8192)} tokens)", 8.2)
        arrow(gx_in, 1.26, gx_in, 1.45)
        rbox(1.0, 1.45, 7.4, 0.42, c["off"], c["muted"], z=3)
        ax.text(4.7, 1.66, "Token embedding", color=c["fg"], fontsize=9, fontweight="bold", ha="center", va="center", zorder=4)
        ax.text(8.55, 1.66, f"vocabulary {f(q['vocab'])}\nembedding dim {f(q['d'])}", color=c["muted"], fontsize=7.5, va="center", linespacing=1.15)
        # outer x3 frame
        rbox(0.75, 2.3, 10.5, 7.35, "none", c["fg"], lw=1.6, ls=(0, (5, 3)), r=0.14, z=0)
        ax.text(11.1, 9.47, f"×3 = {n_g + n_a} layers", color=c["fg"], fontsize=12, fontweight="bold", ha="right", va="center")
        ax.text(11.1, 9.47 - 0.25, f"{w_layers / 1e6:.0f} M frozen matrix weights", color=c["muted"], fontsize=7.5, ha="right", va="center")
        gdn_rows = [[("lin", ("in_proj qkv", f"{f(q['d'])} → {f(g['in_proj_qkv'][1])}"), 1.35), ("lin", ("in_proj z", f"{f(q['d'])} → {f(g['in_proj_z'][1])}"), 1.2), ("lin", ("in_proj a, b", f"{f(q['d'])} → {g['in_proj_a'][1]}", False), 0.75)],
                    [("op", (f"causal conv1d (kernel {q['conv']}) + SiLU",), 1.6), ("op", ("decay and write gates",), 1)],
                    [("op", ("L2-normalise q and k",),)],
                    [("op", (f"gated delta rule: {q['lin_heads']} heads × {q['lin_dim']}, fixed-size state",), )],
                    [("op", ("gated RMSNorm  × SiLU(z)",),)],
                    [("lin", ("out_proj", f"{f(g['out_proj'][0])} → {f(q['d'])}"),)]]
        att_rows = [[("lin", ("q + gate", f"{f(q['d'])} → {f(a['q_proj'][1])}"), 1.3), ("lin", ("k", f"{f(q['d'])} → {a['k_proj'][1]}"), 1), ("lin", ("v", f"{f(q['d'])} → {a['v_proj'][1]}"), 1)],
                    [("op", ("RMSNorm on q, k",), 1), ("op", (f"RoPE on {int(q['rope_frac'] * 100)}% of dims",), 1)],
                    [("op", (f"softmax attention: {q['heads']} query / {q['kv']} KV heads × {q['head_dim']}",),)],
                    [("op", ("× sigmoid(gate)",),)],
                    [("lin", ("o_proj", f"{f(a['o_proj'][0])} → {f(q['d'])}"),)]]
        gx, gy = layer(1.0, 4.85, "Gated DeltaNet layer", gdn_rows, p["gdn"], "Gated DeltaNet (linear attention)", "×3")
        ax_, ay = layer(6.2, 4.85, "Gated attention layer", att_rows, p["att"], "Gated attention (full, causal)", "×1")
        arrow(gx, 1.87, gx, 2.72)
        # GDN -> attention, through the gap between the two layer boxes
        ax.plot([gx, gx, 6.02, 6.02, ax_, ax_], [gy + 0.1, 9.3, 9.3, 2.42, 2.42, 2.55], color=c["muted"], lw=1.0, zorder=2); arrow(ax_, 2.5, ax_, 2.72)
        # attention -> pooling
        arrow(ax_, ay + 0.1, ax_, 9.95)
        rbox(6.2, 9.95, 4.85, 0.5, p["head"], c["accent"], z=3)
        ax.text(8.62, 10.27, "Mean-pool layer 12 over each step's tokens", color=c["fg"], fontsize=8.6, fontweight="bold", ha="center", va="center", zorder=4)
        ax.text(8.62, 10.08, f"one {f(q['d'])}-d vector per step", color=c["muted"], fontsize=7.4, ha="center", va="center", zorder=4)
        rbox(1.0, 9.95, 4.85, 0.5, c["bg"], c["ref"], ls="--", z=3)
        ax.text(3.42, 10.27, f"Layers 13 to {q['layers']} and the LM head", color=c["muted"], fontsize=8.6, fontweight="bold", ha="center", va="center")
        ax.text(3.42, 10.08, "cut off: never run", color=c["muted"], fontsize=7.4, ha="center", va="center")
        # heads
        heads = [("Start here", "which step is the first error"), ("Error?", "gate: any error at all"), ("Flag", "did the run fail")]
        hw_, hx0 = 2.25, 4.15
        op(1.0, 10.85, 2.8, 0.55, "TF-IDF of step text\n(word 1-2 grams)", 7.8)
        arrow(3.8, 11.12, hx0, 11.12, col=c["accent"])
        for i, (t, s) in enumerate(heads):
            x = hx0 + i * (hw_ + 0.2)
            rbox(x, 10.85, hw_, 0.55, c["accent"], c["accent"], z=3)
            ax.text(x + hw_ / 2, 11.21, t, color=c["bg"], fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=4)
            ax.text(x + hw_ / 2, 11.0, s, color=c["bg"], fontsize=7.4, ha="center", va="center", zorder=4)
            ax.plot([8.62, 8.62, x + hw_ / 2], [10.45, 10.62, 10.62], color=c["accent"], lw=1.0, zorder=2); arrow(x + hw_ / 2, 10.6, x + hw_ / 2, 10.85, col=c["accent"])
        # legend
        ly = 0.42; lx = 0.45
        for kind, lab in (("lin", "frozen matrix (Kev-0.8B weights)"), ("lora", f"LoRA rank {R}, α 32: {n_lora / 1e6:.2f} M trained parameters"), ("op", "operation, no weights"), ("head", "trained head (scikit-learn logistic regression)")):
            if kind == "lin": rbox(lx, ly - 0.09, 0.3, 0.18, c["off"], c["muted"], z=3)
            elif kind == "lora": rbox(lx, ly - 0.09, 0.3, 0.18, p["lorabg"], p["lora"], z=3)
            elif kind == "op": rbox(lx, ly - 0.09, 0.3, 0.18, c["bg"], c["ref"], z=3)
            else: rbox(lx, ly - 0.09, 0.3, 0.18, c["accent"], c["accent"], z=3)
            ax.text(lx + 0.4, ly, lab, color=c["fg"], fontsize=8, va="center"); lx += 0.55 + 0.068 * len(lab)
        ax.text(0.45, 0.13, "Shapes: results/gemm_check.json and the Qwen3.5-0.8B-Base config. LoRA targets and count: artifacts/tagger_ft/lora.pt. "
                "For scoring, the LoRA is merged into the matrices (see Speed).", color=c["muted"], fontsize=7.2, va="center")
        fig.savefig(os.path.join(ROOT, f"assets/architecture-{theme}.png"), facecolor=c["bg"]); plt.close(fig)


for nm, fn in (("barcode", barcode), ("launches", launches), ("roofline", roofline), ("race", race), ("xray", xray), ("architecture", architecture)):
    if ONLY in (None, nm):
        fn()
