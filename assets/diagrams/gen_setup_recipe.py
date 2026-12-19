BIG = """<style>
h1{font-size:34px}.sub{font-size:19px}.key{font-size:16px}
.zone::before{font-size:16px}
.box h3{font-size:24px}.box p{font-size:19px}.lbl{font-size:17px}.tag{font-size:15px}
</style>"""
DARK = """<style>
body{background:#0d1117;color:#e6edf3} h1{color:#e6edf3} .sub,.key{color:#9da7b3}
.key span{background:#0d1117;border-color:#6e7681}
.zone{--tint:#111a2e;--edge:#23304d;--ink:#79a6ff}
.zone.green{--tint:#0f2419;--edge:#1f4d2e;--ink:#56d364}
.zone.grey{--tint:#161b22;--edge:#30363d;--ink:#9da7b3}
.zone::before{background:linear-gradient(#0d1117 50%,var(--tint) 50%)}
.box{background:#0d1117;border-color:#3d444d} .box h3{color:#e6edf3} .box p{color:#c9d1d9}
.box.planned{background:#1f1a10;border-color:#d99a2b} .box.risk{background:#2a1214;border-color:#f85149} .box.focus{border-color:#3fb950}
.tag{background:#3a2a0d;color:#f0b44c} .box.risk .tag{background:#4a1416;color:#ff7b72}
.lbl{background:#0d1117;color:#c9d1d9} .foot{color:#8b949e}
svg path{stroke:#9da7b3} marker path{fill:#9da7b3;stroke:none}
</style>"""
SETUP = """<body data-size="1100x730">
<div style="position:absolute;left:40px;top:30px">
  <h1>Score every run, then review only the flagged ones</h1>
  <div class="sub">How a QA agent would use Agent Failure Tagger. 19 Dec 2026.</div>
</div>
<div class="zone grey" data-label="YOUR AGENT SYSTEM" style="left:40px;top:190px;width:1020px;height:190px">
  <div class="box" id="run" data-status="built" style="left:40px;top:40px;width:400px">
    <h3>Agent runs</h3><p>Each finished run: a task, then its steps.</p></div>
  <div class="box" id="qa" data-status="planned" style="left:580px;top:40px;width:400px">
    <h3>QA agent or reviewer</h3><p>Opens only flagged runs, at the listed steps.</p></div>
</div>
<div class="zone green" data-label="THE TAGGER" style="left:40px;top:495px;width:1020px;height:190px">
  <div class="box" id="kev" data-status="built" style="left:40px;top:40px;width:400px">
    <h3>Kev-0.8B + 20 MB fine-tune</h3><p>Reads each step: 0.3 s per run, 6 GB GPU.</p></div>
  <div class="box focus" id="score" data-status="built" style="left:580px;top:40px;width:400px">
    <h3>Scoring layer</h3><p>Chance of failure, first bad step, short list.</p></div>
</div>
<div class="link" data-from="run" data-to="kev" data-label="finished run"></div>
<div class="link" data-from="kev" data-to="score" data-label="per step"></div>
<div class="link" data-from="score" data-to="qa" data-label="flagged runs"></div>
</body>"""
def row(i, top, title, text, chip, chiptext, extra=""):
    return f"""  <div class="box{' focus' if 'focus' in extra else ''}" id="s{i}" data-status="{'risk' if 'risk' in extra else 'built'}" {'data-tag="Failed first"' if 'risk' in extra else ''} style="left:40px;top:{top}px;width:620px">
    <h3>{title}</h3><p>{text}</p></div>
  <div class="box" id="c{i}" data-status="built" data-alone style="left:720px;top:{top}px;width:260px">
    <h3>{chip}</h3><p>{chiptext}</p></div>
"""
RECIPE = """<body data-size="1100x1310">
<div style="position:absolute;left:40px;top:30px">
  <h1>From 12% to 49% on one 6 GB GPU</h1>
  <div class="sub">How the model was built, step by step. 19 Dec 2026.</div>
</div>
<div class="zone green" data-label="TRAINING" style="left:40px;top:170px;width:1020px;height:870px">
""" + row(1,40,"Start: open model + scoring layer","Kev-0.8B, scoring layer trained on tool-use and coding runs.","12%","Exact first bad step, household-task runs.") \
    + row(2,250,"Add 227 labelled runs","From two new benchmarks. Only the scoring layer is retrained.","44%","Same measure.") \
    + row(3,460,"Short LoRA run","20 MB add-on on layers 1–12, stopped after 600 runs. The old scoring layer stops fitting.","2.01","Confidence error rose (lower is better).","risk") \
    + row(4,705,"Full run, then retrain the scoring layer","Two passes over about 1,700 runs, 50 min. Scoring layer retrained on the new model.","1.52","Confidence error, now below 1.68.","focus") + """</div>
<div class="zone" data-label="TEST · NEW TASKS" style="left:40px;top:1110px;width:1020px;height:170px">
""" + row(5,35,"Final test, then ship","Against the model before fine-tuning, a word-count classifier and Jev.","49%","Same measure, on the test.") + """</div>
<div class="link" data-from="s1" data-to="s2" data-label="then"></div>
<div class="link" data-from="s2" data-to="s3" data-label="then"></div>
<div class="link" data-from="s3" data-to="s4" data-label="fix"></div>
<div class="link" data-from="s4" data-to="s5" data-label="test"></div>
</body>"""
for name, body in [("setup", SETUP), ("recipe", RECIPE)]:
    for theme in ["light", "dark"]:
        css = BIG + (DARK if theme == "dark" else "")
        open(f"{name}-{theme}.html", "w").write(f'<!doctype html><html><head><meta charset="utf-8">{css}</head>{body}</html>')
