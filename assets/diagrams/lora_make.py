# Writes lora-light.svg / lora-dark.svg. Facts: scripts/ft_backbone.py, artifacts/tagger_ft/config.json
T = {"light": dict(bg="#ffffff", ink="#1f2328", mute="#59636e", fz="#eef1f4", fzs="#8c959f", ac="#0969da", acf="#ddeafd", cut="#d0d7de", line="#59636e"),
     "dark":  dict(bg="#0d1117", ink="#e6edf3", mute="#9da7b3", fz="#21262d", fzs="#6e7681", ac="#4493f8", acf="#132a4a", cut="#30363d", line="#9da7b3")}
def svg(c):
    o=[]; a=o.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="1910" viewBox="0 0 1100 1910" font-family="Inter, Segoe UI, Helvetica, Arial, sans-serif">')
    a(f'<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" orient="auto"><path d="M0,0L10,5L0,10z" fill="{c["line"]}"/></marker></defs>')
    a(f'<rect width="1100" height="1910" fill="{c["bg"]}"/>')
    a(f'<text x="60" y="78" font-size="40" font-weight="700" fill="{c["ink"]}">The fine-tune is a 20 MB side path:</text>')
    a(f'<text x="60" y="128" font-size="40" font-weight="700" fill="{c["ink"]}">the original weights never move</text>')
    a(f'<text x="60" y="172" font-size="22" fill="{c["mute"]}">How the LoRA add-on changes Kev-0.8B. 19 Dec 2026.</text>')
    a('<g transform="translate(0,40)">')
    # ---- left panel
    a(f'<text x="60" y="215" font-size="27" font-weight="700" fill="{c["ink"]}">Inside each fine-tuned layer</text>')
    L=lambda pts,**k: a(f'<polyline points="{pts}" fill="none" stroke="{c["line"]}" stroke-width="3" {"marker-end=\"url(#ar)\"" if k.get("arrow") else ""}/>')
    a(f'<rect x="80" y="370" width="30" height="340" rx="6" fill="{c["fz"]}" stroke="{c["fzs"]}" stroke-width="2"/>')
    a(f'<text x="95" y="352" font-size="26" font-weight="700" text-anchor="middle" fill="{c["ink"]}">x</text>')
    a(f'<text x="95" y="745" font-size="19" text-anchor="middle" fill="{c["mute"]}">input</text>')
    L("110,540 180,540 180,390 252,390",arrow=1); L("180,540 180,700 252,700",arrow=1)
    # W
    a(f'<rect x="260" y="280" width="320" height="220" rx="10" fill="{c["fz"]}" stroke="{c["fzs"]}" stroke-width="2.5"/>')
    a(f'<text x="420" y="402" font-size="54" font-weight="700" text-anchor="middle" fill="{c["mute"]}">W</text>')
    a(f'<text x="420" y="448" font-size="21" text-anchor="middle" fill="{c["mute"]}">frozen</text>')
    a(f'<text x="420" y="262" font-size="21" text-anchor="middle" fill="{c["mute"]}">Original weights. Never change.</text>')
    # A, B trapezoids
    a(f'<polygon points="260,590 405,682 405,718 260,810" fill="{c["acf"]}" stroke="{c["ac"]}" stroke-width="2.5"/>')
    a(f'<polygon points="435,682 580,590 580,810 435,718" fill="{c["acf"]}" stroke="{c["ac"]}" stroke-width="2.5"/>')
    a(f'<text x="315" y="708" font-size="32" font-weight="700" text-anchor="middle" fill="{c["ac"]}">A</text>')
    a(f'<text x="525" y="708" font-size="32" font-weight="700" text-anchor="middle" fill="{c["ac"]}">B</text>')
    a(f'<text x="420" y="660" font-size="20" font-weight="700" text-anchor="middle" fill="{c["ac"]}">16</text>')
    a(f'<text x="420" y="852" font-size="21" text-anchor="middle" fill="{c["ac"]}">Trained: squeeze to 16 numbers, then expand back</text>')
    # sum
    L("580,390 700,390 700,505",arrow=1); L("580,700 700,700 700,575",arrow=1)
    a(f'<text x="712" y="650" font-size="20" fill="{c["ac"]}">× 2</text>')
    a(f'<circle cx="700" cy="540" r="30" fill="{c["bg"]}" stroke="{c["line"]}" stroke-width="3"/><text x="700" y="552" font-size="34" text-anchor="middle" fill="{c["ink"]}">+</text>')
    L("730,540 842,540",arrow=1)
    a(f'<rect x="850" y="370" width="30" height="340" rx="6" fill="{c["acf"]}" stroke="{c["ac"]}" stroke-width="2"/>')
    a(f'<text x="865" y="352" font-size="26" font-weight="700" text-anchor="middle" fill="{c["ink"]}">h</text>')
    a(f'<text x="865" y="745" font-size="19" text-anchor="middle" fill="{c["mute"]}">output</text>')
    for i,s in enumerate(["h = W·x + 2·B·A·x   (rank 16, alpha 32)","On every linear projection: attention and MLP."]):
        a(f'<text x="80" y="{930+i*38}" font-size="23" fill="{c["ink"] if i==0 else c["mute"]}" {"font-family=\"Menlo, Consolas, monospace\"" if i==0 else ""}>{s}</text>')
    a('</g><g transform="translate(-980,860)">')
    # ---- right panel
    a(f'<text x="1040" y="215" font-size="27" font-weight="700" fill="{c["ink"]}">Where it sits in Kev-0.8B</text>')
    X0,W0,H,G,BOT=1330,220,17,5,820
    for k in range(24):
        y=BOT-(k+1)*(H+G)+G
        if k<12:
            a(f'<rect x="{X0}" y="{y}" width="{W0}" height="{H}" rx="3" fill="{c["fz"]}" stroke="{c["fzs"]}" stroke-width="1.5"/>')
            a(f'<rect x="{X0+W0-46}" y="{y}" width="46" height="{H}" rx="3" fill="{c["ac"]}"/>')
        else:
            a(f'<rect x="{X0}" y="{y}" width="{W0}" height="{H}" rx="3" fill="none" stroke="{c["cut"]}" stroke-width="1.5" stroke-dasharray="6 5"/>')
    top12=BOT-12*(H+G)+G; top24=BOT-24*(H+G)+G
    a(f'<text x="1300" y="{(top24+top12)//2-4}" font-size="22" font-weight="700" text-anchor="end" fill="{c["mute"]}">Layers 13–24</text>')
    a(f'<text x="1300" y="{(top24+top12)//2+26}" font-size="20" text-anchor="end" fill="{c["mute"]}">cut, never run</text>')
    a(f'<text x="1300" y="{(top12+BOT)//2-4}" font-size="22" font-weight="700" text-anchor="end" fill="{c["ink"]}">Layers 1–12</text>')
    a(f'<text x="1300" y="{(top12+BOT)//2+26}" font-size="20" text-anchor="end" fill="{c["ac"]}">blue = LoRA add-on</text>')
    a(f'<text x="1300" y="{(top12+BOT)//2+54}" font-size="20" text-anchor="end" fill="{c["ac"]}">20 MB in total</text>')
    # input
    a(f'<text x="{X0+W0//2}" y="905" font-size="21" text-anchor="middle" fill="{c["ink"]}">A finished run, as text</text>')
    a(f'<text x="{X0+W0//2}" y="935" font-size="19" text-anchor="middle" fill="{c["mute"]}">task, then each step&#39;s action and result</text>')
    L(f"{X0+W0//2},878 {X0+W0//2},{BOT+8}",arrow=1)
    # outputs
    yo=top12+H//2
    L(f"{X0+W0},{yo} {X0+W0+60},{yo} {X0+W0+60},392 1652,392",arrow=1)
    bx=1660
    def box(y,h,t1,t2,acc=False):
        a(f'<rect x="{bx}" y="{y}" width="290" height="{h}" rx="10" fill="{c["acf"] if acc else c["bg"]}" stroke="{c["ac"] if acc else c["fzs"]}" stroke-width="2"/>')
        a(f'<text x="{bx+18}" y="{y+36}" font-size="22" font-weight="700" fill="{c["ink"]}">{t1}</text>')
        for i,t in enumerate(t2): a(f'<text x="{bx+18}" y="{y+68+i*27}" font-size="18" fill="{c["mute"]}">{t}</text>')
    box(330,130,"One vector per step",["Mean of that step's tokens","at layer 12"])
    L(f"{bx+145},460 {bx+145},522",arrow=1)
    box(530,130,"Scoring layer",["Logistic regression on these","vectors plus word counts"],acc=True)
    L(f"{bx+145},660 {bx+145},722",arrow=1)
    box(730,158,"Three answers",["Chance the run failed","First bad step","Short list of steps"])
    a('</g>')
    a(f'<text x="60" y="1885" font-size="17" fill="{c["mute"]}">Sources: scripts/ft_backbone.py, artifacts/tagger_ft/config.json. Diagram not to scale.</text>')
    a('</svg>'); return "\n".join(o)
for k,c in T.items(): open(f"lora-{k}.svg","w").write(svg(c))
