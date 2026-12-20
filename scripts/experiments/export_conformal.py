"""Export the LAC thresholds of results/conformal.json (made by conformal.py, same qhat) to artifacts/tagger/conformal.json.
In-domain: per-source val calibration. OOD: out-of-fold dev calibration. Test numbers are copied for reference.   python export_conformal.py"""
import os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = json.load(open(f"{ROOT}/results/conformal.json", encoding="utf8"))
ALPHAS = {"0.8": "0.2", "0.9": "0.1"}
src = {}
for key, domain, cal in (("in_domain_persource_cal", "in_domain", "val, first-error rows of this source (F predictions incl. 'none')"),
                         ("ood", "ood", "out-of-fold dev predictions of probe_p2 V3 5-fold models, 'none' removed, gate off")):
    for a in J[key]["0.2"]:
        th, ref = {}, {}
        for cov, al in ALPHAS.items():
            res = J[key][al][a]; q = res["_q"]
            th[cov] = {"qhat": q["lac"], "p_min": 1 - q["lac"]}; n = q["n_cal"]
            r = res["LAC"]; fk = next(v for m, v in res.items() if m.startswith("first-k"))
            ref[cov] = {"coverage": r["coverage"], "mean_size": r["mean_size"], "median_size": r["median_size"], "singleton": r["singleton"], "n_test": r["n"],
                        "first_k_coverage": fk["coverage"], "first_k_mean_size": fk["mean_size"]}
        src[a] = {"domain": domain, "calibration_set": cal, "n_calibration": n, "thresholds": th, "test_reference": ref,
                  **({"note": "OOD sets are large (median 5-12 steps) and low in usefulness; thresholds come from fold models, not F."} if domain == "ood" else {})}
out = {"method": "LAC split conformal on F's first-error distribution. Include option o iff p(o) >= 1 - qhat; if empty, include the top-1 option only.",
       "qhat": "level = min(1, ceil((n+1)(1-alpha))/n); qhat = np.quantile(1 - p_gold, level, method='higher') (conformal.py qhat)",
       "options": "in-domain: {none, step 1..n} with p(none)=1-gate. OOD: steps only, gate off, 'none' removed, probs clamped at 1e-6 and renormalised.",
       "target_coverages": [0.8, 0.9], "sources": src,
       "caveats": ["In-domain test coverage was measured on the test split after it had been scored once (post-hoc calibration of the frozen model).",
                   "OOD calibration used out-of-fold dev models, not F; coverage on test halves was above target.",
                   "Test reference numbers are from results/conformal.md (per-source calibration variant for in-domain)."]}
json.dump(out, open(f"{ROOT}/artifacts/tagger/conformal.json", "w", encoding="utf8"), indent=1); print(json.dumps(out, indent=1)[:3000])
