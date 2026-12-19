"""Evaluate first_error_step / step_is_error predictions.
python eval.py preds.jsonl rows.jsonl   |   python eval.py --check
preds: {"id", "probs": {option: p}} (choice) or {"id", "p_true"} (noul); id = row _meta.id.
Per (source, qtype); in-domain vs ood kept apart; cut_gold rows (gold step hidden by the cut) reported as their own block.
95% bootstrap CIs resample groups (_meta.group; trace_id for ood), 1000 resamples, seed 0."""
import json, sys, warnings
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

EPS = 1e-12


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def ece(conf, ok, bins=10):  # top-label ECE, equal-width bins
    b = np.minimum((conf * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins); c = np.bincount(b, conf, bins); a = np.bincount(b, ok.astype(float), bins)
    return float(np.abs(c - a).sum() / len(conf))


def row_stats(row, pred):
    """Per-row scalars. choice -> hit, within2, has_err, pred_none, nll, brier, conf, ok. noul -> y, p, nll, brier, conf, ok."""
    q, m = next(iter(row["questions"].values())), row["_meta"]
    if q["type"] == "choice":
        opts = list(q["criteria"]); p = np.array([pred["probs"].get(o, 0.0) for o in opts]); p = p / p.sum()
        g = opts.index(q["label"]); gn = q["label"] == "none"
        tie = np.isclose(p, p.max(), rtol=0, atol=1e-9); t = tie.sum()   # ties count fractionally (expected value under random tie-break)
        near = [o == q["label"] or (not gn and o != "none" and abs(int(o) - int(q["label"])) <= 2) for o in opts]
        oh = np.zeros(len(opts)); oh[g] = 1; hit = tie[g] / t
        return dict(hit=hit, within2=(tie & near).sum() / t, has_err=not gn, pred_none=tie[opts.index("none")] / t, nll=-np.log(max(p[g], EPS)),
                    brier=((p - oh) ** 2).sum(), conf=p.max(), ok=hit)
    y, p = bool(q["label"]), float(pred["p_true"])
    return dict(y=y, p=p, nll=-np.log(max(p if y else 1 - p, EPS)), brier=(p - y) ** 2, conf=max(p, 1 - p), ok=(p >= .5) == y)


def choice_metrics(a):
    e, c = a["has_err"], ~a["has_err"]
    f = lambda x: float(x.mean()) if len(x) else np.nan
    return dict(hit1=f(a["hit"]), within2=f(a["within2"]), acc_err=f(a["hit"][e]), acc_clean=f(a["hit"][c]),
                none_pred=f(a["pred_none"]), nll=f(a["nll"]), brier=f(a["brier"]), ece=ece(a["conf"], a["ok"]) if len(e) else np.nan)


def noul_metrics(a):
    y = a["y"]; both = 0 < y.sum() < len(y)
    return dict(auroc=roc_auc_score(y, a["p"]) if both else np.nan, prauc=average_precision_score(y, a["p"]) if both else np.nan,
                acc=float(a["ok"].mean()), nll=float(a["nll"].mean()), brier=float(a["brier"].mean()), ece=ece(a["conf"], a["ok"]))


def boot(arrs, groups, fn, n_boot=1000, seed=0):
    """-> {metric: (point, lo, hi)}; resamples whole groups."""
    pt = fn(arrs)
    ug, inv = np.unique(groups, return_inverse=True)
    idx = [np.where(inv == i)[0] for i in range(len(ug))]
    rng = np.random.default_rng(seed); runs = []
    for _ in range(n_boot):
        s = np.concatenate([idx[i] for i in rng.integers(0, len(ug), len(ug))])
        runs.append(fn({k: v[s] for k, v in arrs.items()}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {k: (pt[k], *(np.nanpercentile([r[k] for r in runs], [2.5, 97.5]) if not np.isnan(pt[k]) else (np.nan, np.nan))) for k in pt}


def evaluate(gold, preds, n_boot=1000, seed=0):
    """gold: rows; preds: {id: pred}. -> list of {source, qtype, ood, block ('headline'|'cut_gold'), n, n_groups, n_cut_gold, metrics}."""
    miss = [r["_meta"]["id"] for r in gold if r["_meta"]["id"] not in preds]
    assert not miss, f"{len(miss)} rows without predictions, e.g. {miss[0]}"
    out, keys = [], sorted({(r["_meta"]["source"], r["_meta"]["qtype"]) for r in gold})
    for src, qt in keys:
        rs = [r for r in gold if r["_meta"]["source"] == src and r["_meta"]["qtype"] == qt]
        ood = rs[0]["_meta"]["ood"]
        for block in ("headline", "cut_gold"):
            sel = [r for r in rs if r["_meta"]["cut_gold"] == (block == "cut_gold")]
            if not sel:
                continue
            st = [row_stats(r, preds[r["_meta"]["id"]]) for r in sel]
            arrs = {k: np.array([s[k] for s in st]) for k in st[0]}
            grp = np.array([r["_meta"]["trace_id" if ood else "group"] for r in sel])
            out.append(dict(source=src, qtype=qt, ood=ood, block=block, n=len(sel), n_groups=len(set(grp)),
                            n_cut_gold=sum(r["_meta"]["cut_gold"] for r in rs),
                            metrics=boot(arrs, grp, choice_metrics if qt == "first_error_step" else noul_metrics, n_boot, seed)))
    return out


def fmt(res):
    lines = []
    for r in res:
        lines.append(f"{r['source']} {r['qtype']} {'ood' if r['ood'] else 'in-domain'} [{r['block']}] n={r['n']} groups={r['n_groups']} cut_gold_rows={r['n_cut_gold']}")
        lines += [f"    {k:10s} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for k, v in r["metrics"].items()]
    return "\n".join(lines)


def check():
    def row(i, g, labels, label, ood=False, cg=False, n=4):
        if labels == "choice":
            q = {"type": "choice", "criteria": {**{str(k): None for k in range(1, n + 1)}, "none": None}, "label": label}
        else:
            q = {"type": "noul", "label": label}
        return {"questions": {"q": q}, "_meta": dict(id=i, group=g, trace_id=i, source="s", qtype="first_error_step" if labels == "choice" else "step_is_error", ood=ood, cut_gold=cg)}
    oh = lambda o: {k: (1.0 if k == o else 0.0) for k in ["1", "2", "3", "4", "none"]}
    # gold: 2, 3, none, none, 1(cut_gold). preds: 2 (hit), 1 (within2 only), none (hit), 3 (miss, none is exact-only), 4
    gold = [row("a", "g1", "choice", "2"), row("b", "g1", "choice", "3"), row("c", "g2", "choice", "none"),
            row("d", "g2", "choice", "none"), row("e", "g3", "choice", "1", cg=True)]
    pr = {"a": {"probs": oh("2")}, "b": {"probs": oh("1")}, "c": {"probs": oh("none")}, "d": {"probs": oh("3")}, "e": {"probs": oh("4")}}
    res = evaluate(gold, pr, n_boot=50)
    h = {k: v[0] for k, v in res[0]["metrics"].items()}
    assert res[0]["block"] == "headline" and res[0]["n"] == 4 and res[0]["n_groups"] == 2 and res[0]["n_cut_gold"] == 1
    assert h["hit1"] == .5 and h["within2"] == .75 and h["acc_err"] == .5 and h["acc_clean"] == .5 and h["none_pred"] == .25
    assert abs(h["nll"] + np.log(EPS) * .5) < 1e-9  # 2 of 4 rows have p_gold=0 -> nll=-log(EPS)
    assert abs(h["brier"] - 1.0) < 1e-12 and abs(h["ece"] - .5) < 1e-12   # conf 1 everywhere, acc .5
    assert res[1]["block"] == "cut_gold" and res[1]["n"] == 1
    # within-2 across the "none" boundary is exact-only; |3-1|=2 counts
    g2 = [row("x", "g", "choice", "1"), row("y", "g", "choice", "none")]
    r2 = evaluate(g2, {"x": {"probs": oh("3")}, "y": {"probs": oh("2")}}, n_boot=5)[0]["metrics"]
    assert r2["within2"][0] == .5 and r2["hit1"][0] == 0
    u = evaluate([row("x", "g", "choice", "2")], {"x": {"probs": {k: .2 for k in oh("1")}}}, n_boot=5)[0]["metrics"]
    assert abs(u["hit1"][0] - .2) < 1e-12 and abs(u["none_pred"][0] - .2) < 1e-12 and abs(u["within2"][0] - .8) < 1e-12   # ties: expected value
    # noul: perfect ranking -> AUROC 1; scores 0.9,0.8 (pos) vs 0.3,0.6 (neg)
    ng = [row(c, c, "noul", y) for c, y in zip("abcd", [True, True, False, False])]
    m = evaluate(ng, {"a": {"p_true": .9}, "b": {"p_true": .8}, "c": {"p_true": .3}, "d": {"p_true": .6}}, n_boot=20)[0]["metrics"]
    assert m["auroc"][0] == 1 and m["prauc"][0] == 1 and m["acc"][0] == .75
    assert abs(m["brier"][0] - np.mean([.01, .04, .09, .36])) < 1e-12
    assert abs(m["nll"][0] - np.mean([-np.log(.9), -np.log(.8), -np.log(.7), -np.log(.4)])) < 1e-12
    assert abs(ece(np.array([.9, .9, .6, .6]), np.array([1, 1, 0, 1])) - (0.5 * .1 + .5 * abs(.6 - .5))) < 1e-12
    # bootstrap resamples groups: one group -> CI collapses to the point
    one = evaluate([row("a", "g", "noul", True), row("b", "g", "noul", False)], {"a": {"p_true": .7}, "b": {"p_true": .2}}, n_boot=10)[0]["metrics"]["acc"]
    assert one[1] == one[2] == 1.0
    print("eval.py self-check ok")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        print(fmt(evaluate(read_jsonl(sys.argv[2]), {p["id"]: p for p in read_jsonl(sys.argv[1])})))
