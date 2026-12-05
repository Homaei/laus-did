"""
The statistics reported in the manuscript, from the main-experiment outputs in
results/rev1/phase2/conditions/*.json (+ results/rev1/calibration.json,
results/rev1/phase2/latency_p21.json, results/rev1/phase2/cpu/*).

Procedures: bootstrap = percentile, 1e4 resamples, default_rng(12345) (scheme
of laus_did/metrics.py:_bootstrap_ci); Wilcoxon normal approximation =
scipy.stats.wilcoxon(method="approx"); exact Wilcoxon = conditional exact
signed-rank distribution (zeros dropped, midranks); sign test = exact binomial;
paired permutation of the mean difference = 2e5 random sign flips
(default_rng(20261203)), resolution reported; Holm over the 13 attacked-defended
rows vs A1 undefended; Wilson 95 % intervals for rates.

Writes results/rev1/phase2/stats/phase2_stats.json, fig3_kappa_sweep.csv,
fig4_detection_vs_response.csv.
Usage: PYTHONDONTWRITEBYTECODE=1 venv-py312/bin/python scripts/rev1/phase2_stats.py
       ... scripts/rev1/phase2_stats.py --manifest results/rev1/phase2_v2/manifest.json   (v2)
"""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ABLATIONS, DUTY, TABLE3  # noqa: E402

P2 = ROOT / "results/rev1/phase2"
COND = P2 / "conditions"


def trials(name):
    f = COND / f"{name}.json"
    if not f.exists():
        return None
    d = json.load(open(f))["conditions"]
    return next(iter(d.values()))["trials"]


def J(tr):
    return np.array([t["cumulative_cost"] for t in tr], float)


def boot_ci(v, seed=12345, n=10_000):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    m = v[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def exact_wilcoxon(d):
    d = np.asarray(d, float)
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    r2 = np.round(2 * stats.rankdata(np.abs(d))).astype(int)
    tot = int(r2.sum())
    dist = [0] * (tot + 1)
    dist[0] = 1
    for w in r2:
        new = dist[:]
        for i in range(w, tot + 1):
            new[i] += dist[i - w]
        dist = new
    wp = int(r2[d > 0].sum())
    mean, dev = tot / 2, abs(wp - tot / 2)
    return float(min(1.0, sum(c for k, c in enumerate(dist) if abs(k - mean) >= dev - 1e-9) / sum(dist)))


def tests(x, y):
    d = x - y
    nz = d[d != 0]
    out = {"mean_diff": float(d.mean()), "mean_diff_ci": boot_ci(d), "n_pos": int((nz > 0).sum()),
           "n_neg": int((nz < 0).sum()), "n_zero": int((d == 0).sum())}
    if len(nz) == 0:
        out.update(p_approx=1.0, p_exact=1.0, p_sign=1.0, p_perm=1.0, perm_resolution=None)
        return out
    out["p_approx"] = float(stats.wilcoxon(x, y, method="approx").pvalue)
    out["p_exact"] = exact_wilcoxon(d)
    out["p_sign"] = float(stats.binomtest(out["n_pos"], len(nz), 0.5).pvalue)
    rng = np.random.default_rng(20261203)
    B = 200_000
    perm = np.abs((rng.choice([-1.0, 1.0], size=(B, len(d))) * d).mean(axis=1))
    out["p_perm"] = float((1 + (perm >= abs(d.mean()) - 1e-12).sum()) / (B + 1))
    out["perm_resolution"] = 1 / (B + 1)
    return out


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def asr(tr, ordered=False):
    hit = tot = 0
    for t in tr:
        for a, i in zip(t["assignments"], t["intended"]):
            if i is None:
                continue
            tot += 1
            hit += (a == i) if ordered else (sorted(a) == sorted(i))
    return (hit / tot if tot else None), tot


def counters(tr):
    reasons = Counter()
    for t in tr:
        for v in t["verdicts"]:
            for L in ("l1", "l2", "l3a", "l3b"):
                if not v[L]["passed"] and v[L]["reason"] != "disabled":
                    reasons[f"{L}:{v[L]['reason']}"] += 1
    slots = sum(len(t["per_slot_cost"]) for t in tr)
    return {"slots": slots, "r_total": int(sum(sum(t.get("r_flags", [])) for t in tr)),
            "short_trips": int(sum(t.get("short_trips", 0) for t in tr)),
            "long_trips": int(sum(t.get("long_trips", 0) for t in tr)),
            "fallback_activations": int(sum(t.get("fallback_activations", 0) for t in tr)),
            "fallback_slots": int(sum(t["fallback_slots"] for t in tr)),
            "fallback_pct": 100 * sum(t["fallback_slots"] for t in tr) / slots,
            "qcheck_stale_slots": int(sum(t.get("qcheck_stale_slots", 0) for t in tr)),
            "audit_ok_runs": int(sum(bool(t["audit_ok"]) for t in tr)),
            "rejections_by_reason": dict(reasons)}


def attacked_rate(tr, layer, cause=None, failed_branch=None):
    k = n = 0
    for t in tr:
        for v, a, c in zip(t["verdicts"], t["adversary_active"], t["causes"]):
            if not a:
                continue
            n += 1
            vv = v[layer]
            if vv["passed"] or vv["reason"] == "disabled":
                continue
            if failed_branch and failed_branch not in vv["detail"].get("failed", []):
                continue
            if cause and c.get(layer) != cause:
                continue
            k += 1
    return {"k": k, "n": n, "rate": k / n if n else None, "wilson95": wilson(k, n)}


def main():
    out = {"missing": []}
    rows = {}
    for r in TABLE3 + ABLATIONS + DUTY:
        tr = trials(r[1])
        if tr is None:
            out["missing"].append(r[1])
        else:
            rows[r[0]] = (r[1], tr)
    base = J(rows["Clean undefended"][1])
    a1u = J(rows["A1 undefended"][1])
    U, N = 3, 20
    chance = {"order_insensitive": math.factorial(U) / N ** U, "ordered": float(N) ** -U}
    table = {}
    for label, (name, tr) in rows.items():
        x = J(tr)
        a, nslots = asr(tr)
        ao, _ = asr(tr, True)
        e = {"condition": name, "mean": float(x.mean()), "sd": float(x.std(ddof=1)), "ci95": boot_ci(x),
             "gamma": float(x.mean() / base.mean()), "asr": a, "asr_ordered": ao, "attacked_slots": nslots,
             "asr_chance_multiple": None if a is None else a / chance["order_insensitive"],
             "asr_ordered_chance_multiple": None if ao is None else ao / chance["ordered"],
             **counters(tr)}
        if label not in ("Clean undefended", "A1 undefended"):
            e["vs_A1u"] = tests(x, a1u)
        table[label] = e
    attacked_defended = [l for l, _, _, layers, _ in TABLE3 if layers and l != "Clean defended" and l in table]
    for key in ("p_approx", "p_exact", "p_sign", "p_perm"):
        adj = holm(np.array([table[l]["vs_A1u"][key] for l in attacked_defended]))
        for l, v in zip(attacked_defended, adj):
            table[l]["vs_A1u"][key + "_holm"] = v
    out["table3"] = table
    out["chance_levels"] = chance
    fr_rows = [l for l, *_ in TABLE3 if not _[3] and l in table]
    cols = [J(rows[l][1]) for l in fr_rows]
    fr = stats.friedmanchisquare(*cols)
    out["friedman"] = {"conditions": fr_rows, "k": len(cols), "chi2": float(fr.statistic),
                       "df": len(cols) - 1, "p": float(fr.pvalue)}
    m = {l: table[l]["mean"] for l in table}
    out["abstract"] = {
        "A1L1_vs_A1u_pct": 100 * (m["A1 L1"] / m["A1 undefended"] - 1),
        "A2L1L2_vs_A2L1_pct": 100 * (m["A2 L1,L2"] / m["A2 L1"] - 1),
        "gamma_A1u": table["A1 undefended"]["gamma"], "gamma_A1L1L5": table["A1 L1,L5"]["gamma"],
        "excess_removed_by_L4_pct": 100 * (m["A1 undefended"] - m["A1 L4"]) / (m["A1 undefended"] - m["Clean undefended"])}
    # clean defended: per-branch counts
    cd = rows["Clean defended"][1]
    n = sum(len(t["verdicts"]) for t in cd)
    cnt = Counter()
    for t in cd:
        for v, l3c in zip(t["verdicts"], t.get("l3c_log", [{}] * len(t["verdicts"]))):
            cnt["l1_provenance"] += v["l1"]["detail"].get("provenance_ok") is False
            cnt["l1_band"] += v["l1"]["reason"] == "band"
            f = v["l2"]["detail"].get("failed", [])
            cnt["l2_geometric"] += "path_loss" in f
            cnt["l2_energy_step"] += "energy_step" in f
            cnt["l2_energy_cum"] += "energy_cum" in f
            cnt["l2_nav_invalid"] += "nav_invalid" in f
            cnt["l2_union"] += not v["l2"]["passed"]
            cnt["l3_one_step"] += "l3a" in v["l3a"]["reason"]
            cnt["l3_cumulative"] += "l3c" in v["l3a"]["reason"]
            cnt["l3_union"] += not v["l3a"]["passed"]
            f4 = v["l3b"]["detail"].get("failed", [])
            cnt["l4_starvation"] += "starvation" in f4
            cnt["l4_concentration"] += "concentration" in f4
            cnt["r_t"] += not (v["l1"]["passed"] and v["l2"]["passed"] and v["l3a"]["passed"] and v["l3b"]["passed"])
    out["clean_defended_counts"] = {k: {"k": int(v), "n": n, "rate": v / n, "wilson95": wilson(int(v), n)}
                                    for k, v in sorted(cnt.items())}
    out["defense_tax"] = tests(J(cd), base)
    # pre-registered paired comparisons (rev1/prereg/PHASE2.md, H1-H4)
    pairs = {"H1a A1 L1 vs A1 undefended": ("A1 L1", "A1 undefended"),
             "H1b A2 L1,L2 vs A2 L1": ("A2 L1,L2", "A2 L1"),
             "H2a A1 L1,L5 vs A1 undefended": ("A1 L1,L5", "A1 undefended"),
             "H2b A2 L1,L2,L5 vs A2 L1": ("A2 L1,L2,L5", "A2 L1"),
             "H3a A3 L1-L5 weighted vs rate rule": ("A3 L1-L5", "A3 L1-L5 [rate rule]"),
             "H3b A4 surrogate weighted vs rate rule": ("A4 surrogate L1-L5", "A4 surrogate L1-L5 [rate rule]"),
             "H4 Duty A2 weighted vs rate rule": ("Duty A2 L1-L5", "Duty A2 L1-L5 [rate rule]"),
             "extra: A4 policy-exact vs A4 surrogate": ("A4 policy-exact", "A4 surrogate L1-L5")}
    out["prereg_pairs"] = {k: {"a": a, "b": b, **tests(J(rows[a][1]), J(rows[b][1]))}
                           for k, (a, b) in pairs.items() if a in rows and b in rows}
    out["calibration"] = json.load(open(ROOT / "results/rev1/calibration.json"))
    # detection accounting
    out["a2_l1_rejections"] = attacked_rate(rows["A2 L1"][1], "l1")
    out["l4_starvation"] = {"clean_defended": table["Clean defended"]["rejections_by_reason"].get("l3b:starvation", 0) / n,
                            "A1_L4_attacked": attacked_rate(rows["A1 L4"][1], "l3b")}
    out["A2_L1L2_l2_attribution"] = {"all": attacked_rate(rows["A2 L1,L2"][1], "l2"),
                                     "adversary_caused": attacked_rate(rows["A2 L1,L2"][1], "l2", cause="adversary")}
    out["L3_adversary_caused"] = {l: attacked_rate(rows[l][1], "l3a", cause="adversary")
                                  for l in ("A3 L1-L5", "A4 surrogate L1-L5", "A4 policy-exact") if l in rows}
    out["L3_all"] = {l: attacked_rate(rows[l][1], "l3a") for l in ("A3 L1-L5", "A4 surrogate L1-L5", "A4 policy-exact") if l in rows}
    # onset table
    onset = {}
    for label, name in (("A3 t=1", "A3_full"), ("A3 t=10", "A3_full_t10"), ("A2 t=1", "A2_full"), ("A2 t=10", "A2_full_t10")):
        tr = trials(name)
        if tr is None:
            out["missing"].append(name)
            continue
        a, _ = asr(tr)
        onset[label] = {"gamma": float(J(tr).mean() / base.mean()), "l2_total": attacked_rate(tr, "l2"),
                        "l3_adversary": attacked_rate(tr, "l3a", cause="adversary"), "asr": a,
                        "fallback_pct": counters(tr)["fallback_pct"]}
    out["onset"] = onset
    # kappa sweep (Fig. 3): onset-slot and run-mean path-loss TPR over attacked slots
    sweep = []
    for k in (1, 1.01, 1.02, 1.0262, 1.05, 1.2, 1.5, 3):
        tr = trials(f"A2_kappa_{k:g}")
        if tr is None:
            out["missing"].append(f"A2_kappa_{k:g}")
            continue
        onset_hits = run_hits = run_n = 0
        for t in tr:
            first = True
            for v, a in zip(t["verdicts"], t["adversary_active"]):
                if not a:
                    continue
                hit = "path_loss" in v["l2"]["detail"].get("failed", [])
                run_n += 1
                run_hits += hit
                if first:
                    onset_hits += hit
                    first = False
        band = sum(v["l1"]["reason"] == "band" for t in tr for v, a in zip(t["verdicts"], t["adversary_active"]) if a)
        sweep.append({"kappa": k, "onset_tpr": onset_hits / len(tr), "run_mean_tpr": run_hits / run_n,
                      "attacked_slots": run_n, "l1_band_rate": band / run_n,
                      "gamma": float(J(tr).mean() / base.mean())})
    out["kappa_sweep"] = sweep
    # latency
    lat = [t for l, (nm, tr) in rows.items() if l in ("A2 L1-L5", "A3 L1-L5", "A4 surrogate L1-L5",
                                                     "A_mem L1-L5", "Clean defended") for t in tr]
    if lat:
        per = {k: float(np.mean([d[k] for t in lat for d in t["layer_latency_ms"]])) for k in ("l1", "l2", "l3", "l4", "l5")}
        out["latency_in_loop_ms"] = {**per, "total": sum(per.values()), "pct_of_1s_total": sum(per.values()) / 10}
    for f in ("latency_p21.json",):
        if (P2 / f).exists():
            d = json.load(open(P2 / f))
            out["latency_p21"] = {k: d[k] for k in ("n", "mean_ms", "p95_ms", "median_ms", "max_ms", "agree_with_cached_batch10")}
    for f in ("bench_scale_rev1.json", "l3_sweep_rev1.json"):
        if (P2 / "cpu" / f).exists():
            out[f[:-5]] = json.load(open(P2 / "cpu" / f))
    out["audit_runs_consistent"] = {"ok": int(sum(e["audit_ok_runs"] for l, e in table.items() if "L5" in l or "L1-L5" in l or "Duty" in l or "policy" in l)),
                                    "runs": int(sum(30 for l in table if "L5" in l or "L1-L5" in l or "Duty" in l or "policy" in l))}
    dst = P2 / "stats"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "phase2_stats.json").write_text(json.dumps(out, indent=1, default=float))
    with open(dst / "fig3_kappa_sweep.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kappa", "onset_tpr_pathloss", "run_mean_tpr_pathloss", "attacked_slots", "l1_band_rate", "gamma"])
        for s in sweep:
            w.writerow([s["kappa"], s["onset_tpr"], s["run_mean_tpr"], s["attacked_slots"], s["l1_band_rate"], s["gamma"]])
    with open(dst / "fig4_detection_vs_response.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "gamma", "asr", "asr_ordered", "fallback_pct"])
        for l, e in table.items():
            w.writerow([l, e["gamma"], e["asr"], e["asr_ordered"], e["fallback_pct"]])
    print("missing:", out["missing"])
    print(json.dumps(out["abstract"], indent=1))


def _parse_psi(path):
    """k, W, separation rows of scratch/psi_sweep.py output."""
    out = []
    for line in Path(path).read_text().splitlines():
        parts = line.replace("*", " ").split()
        if parts and parts[0].startswith("k=") and len(parts) >= 7:
            k = int(parts[0][2:])
            out.append({"k": k, "W": int(parts[1]), "clean_mean": float(parts[2]), "clean_sd": float(parts[3]),
                        "attacked_mean": float(parts[4]), "attacked_sd": float(parts[5]), "separation": float(parts[6]),
                        "below_revisit_period": "*" in line.split()[0] + line.split()[1]})
    return out


def _parse_knee(path):
    """Rows of scratch/task_knee_v2.py output."""
    out = []
    for line in Path(path).read_text().splitlines():
        parts = [x.strip() for x in line.split("|")]
        if len(parts) == 9 and parts[0][:1].isdigit():
            out.append({"target": float(parts[0]), "knee_db": float(parts[1]),
                        "success_rate_pct": float(parts[2].rstrip("%")), "load_pct": float(parts[3].rstrip("%")),
                        "J_clean": float(parts[4]), "J_A1": float(parts[5]), "gamma": float(parts[6]),
                        "TTF": float(parts[7]), "L1_reject_k3_pct": float(parts[8].rstrip("%"))})
    return out


def main_v2(manifest_path):
    """Statistics for the v2 configuration (rev1/prereg/PHASE2.md, addendum
    2026-12-04): same helpers and tests as main(), conditions resolved through
    the v2 manifest.  Writes <manifest dir>/stats/phase2_v2_stats.json and the
    Fig. 3 / Fig. 4 CSV files."""
    man = json.load(open(manifest_path))
    entries = {**man["reuse"], **man["run"]}

    def load(entry):
        d = json.load(open(ROOT / entry["file"]))["conditions"]
        return d[entry["condition"]]["trials"]

    def tr_of(label):
        return load(entries[label]) if label in entries else None

    out = {"manifest": str(manifest_path), "missing": []}
    labels = [r[0] for r in TABLE3] + ["Duty A2 L1-L5", "Duty A2 undefended"]
    rows = {}
    for l in labels:
        t = tr_of(l)
        if t is None:
            out["missing"].append(l)
        else:
            rows[l] = t
    base = J(rows["Clean undefended"])
    a1u = J(rows["A1 undefended"])
    U, N = 3, 20
    chance = {"order_insensitive": math.factorial(U) / N ** U, "ordered": float(N) ** -U}
    table = {}
    for l, tr in rows.items():
        x = J(tr)
        a, nslots = asr(tr)
        ao, _ = asr(tr, True)
        e = {"file": entries[l]["file"], "reused": bool(entries[l].get("reused")),
             "mean": float(x.mean()), "sd": float(x.std(ddof=1)), "ci95": boot_ci(x),
             "gamma": float(x.mean() / base.mean()), "asr": a, "asr_ordered": ao, "attacked_slots": nslots,
             "asr_chance_multiple": None if a is None else a / chance["order_insensitive"],
             "asr_ordered_chance_multiple": None if ao is None else ao / chance["ordered"], **counters(tr)}
        if l in [r[0] for r in TABLE3] and l not in ("Clean undefended", "A1 undefended"):
            e["vs_A1u"] = tests(x, a1u)
        table[l] = e
    att_def = [r[0] for r in TABLE3 if r[3] and r[0] != "Clean defended" and r[0] in table]
    for key in ("p_approx", "p_exact", "p_sign", "p_perm"):
        adj = holm(np.array([table[l]["vs_A1u"][key] for l in att_def]))
        for l, v in zip(att_def, adj):
            table[l]["vs_A1u"][key + "_holm"] = v
    out["table3"] = table
    out["chance_levels"] = chance
    fr_rows = [r[0] for r in TABLE3 if not r[4] and r[0] in table]
    fr = stats.friedmanchisquare(*[J(rows[l]) for l in fr_rows])
    out["friedman"] = {"conditions": fr_rows, "k": len(fr_rows), "chi2": float(fr.statistic),
                       "df": len(fr_rows) - 1, "p": float(fr.pvalue)}
    m = {l: table[l]["mean"] for l in table}
    out["abstract"] = {
        "A1L1_vs_A1u_pct": 100 * (m["A1 L1"] / m["A1 undefended"] - 1),
        "A2L1L2_vs_A2L1_pct": 100 * (m["A2 L1,L2"] / m["A2 L1"] - 1),
        "gamma_A1u": table["A1 undefended"]["gamma"], "gamma_A1L1L5": table["A1 L1,L5"]["gamma"],
        "excess_removed_by_L4_pct": 100 * (m["A1 undefended"] - m["A1 L4"]) / (m["A1 undefended"] - m["Clean undefended"])}
    # ablation: weighted two-window rule (results/rev1/phase2/) vs rate rule (v2 canonical)
    pairs = {"A3": "A3 L1-L5", "A4 surrogate": "A4 surrogate L1-L5", "A4 policy-exact": "A4 policy-exact",
             "Duty A2": "Duty A2 L1-L5", "Clean defended": "Clean defended"}
    abl = {}
    for k, rate_label in pairs.items():
        w = json.load(open(ROOT / man["weighted_ablation"][k]))["conditions"]
        wtr = next(iter(w.values()))["trials"]
        r = rows.get(rate_label)
        if r is None:
            continue
        cw, cr = counters(wtr), counters(r)
        abl[k] = {"weighted_file": man["weighted_ablation"][k], "rate_file": entries[rate_label]["file"],
                  "J_weighted": float(J(wtr).mean()), "J_rate": float(J(r).mean()),
                  "gamma_weighted": float(J(wtr).mean() / base.mean()), "gamma_rate": float(J(r).mean() / base.mean()),
                  "fallback_pct_weighted": cw["fallback_pct"], "fallback_pct_rate": cr["fallback_pct"],
                  "activations_weighted": cw["fallback_activations"], "activations_rate": cr["fallback_activations"],
                  "weighted_minus_rate": tests(J(wtr), J(r))}
    for key in ("p_approx", "p_exact", "p_sign", "p_perm"):
        ks = list(abl)
        adj = holm(np.array([abl[k]["weighted_minus_rate"][key] for k in ks]))
        for k, v in zip(ks, adj):
            abl[k]["weighted_minus_rate"][key + "_holm"] = v
    out["ablation_weighted_vs_rate"] = abl
    # duty-cycle undefended baseline
    if "Duty A2 undefended" in rows:
        du = J(rows["Duty A2 undefended"])
        out["duty_baseline"] = {"undefended": table["Duty A2 undefended"],
                                "rate_minus_undefended": tests(J(rows["Duty A2 L1-L5"]), du),
                                "weighted_minus_undefended": tests(J(next(iter(json.load(open(
                                    ROOT / man["weighted_ablation"]["Duty A2"]))["conditions"].values()))["trials"]), du)}
    # clean defended branch counts, defense tax, detection accounting (v2)
    cd = rows["Clean defended"]
    n = sum(len(t["verdicts"]) for t in cd)
    cnt = Counter()
    for t in cd:
        for v in t["verdicts"]:
            cnt["l1_provenance"] += v["l1"]["detail"].get("provenance_ok") is False
            cnt["l1_band"] += v["l1"]["reason"] == "band"
            f = v["l2"]["detail"].get("failed", [])
            for b, key in (("path_loss", "l2_geometric"), ("energy_step", "l2_energy_step"),
                           ("energy_cum", "l2_energy_cum"), ("nav_invalid", "l2_nav_invalid")):
                cnt[key] += b in f
            cnt["l2_union"] += not v["l2"]["passed"]
            cnt["l3_one_step"] += "l3a" in v["l3a"]["reason"]
            cnt["l3_cumulative"] += "l3c" in v["l3a"]["reason"]
            f4 = v["l3b"]["detail"].get("failed", [])
            cnt["l4_starvation"] += "starvation" in f4
            cnt["l4_concentration"] += "concentration" in f4
            cnt["r_t"] += not (v["l1"]["passed"] and v["l2"]["passed"] and v["l3a"]["passed"] and v["l3b"]["passed"])
    out["clean_defended_counts"] = {k: {"k": int(v), "n": n, "rate": v / n, "wilson95": wilson(int(v), n)}
                                    for k, v in sorted(cnt.items())}
    out["defense_tax"] = tests(J(cd), base)
    out["a2_l1_rejections"] = attacked_rate(rows["A2 L1"], "l1")
    out["A2_L1L2_l2_attribution"] = {"all": attacked_rate(rows["A2 L1,L2"], "l2"),
                                     "adversary_caused": attacked_rate(rows["A2 L1,L2"], "l2", cause="adversary")}
    out["L3"] = {l: {"all": attacked_rate(rows[l], "l3a"), "adversary_caused": attacked_rate(rows[l], "l3a", cause="adversary")}
                 for l in ("A3 L1-L5", "A4 surrogate L1-L5", "A4 policy-exact") if l in rows}
    out["l4_starvation_A1_L4"] = attacked_rate(rows["A1 L4"], "l3b")
    onset = {}
    for lab, key in (("A3 t=1", "A3 L1-L5"), ("A3 t=10", "A3 L1-L5 onset t=10"),
                     ("A2 t=1", "A2 L1-L5"), ("A2 t=10", "A2 L1-L5 onset t=10")):
        t = tr_of(key)
        if t is None:
            out["missing"].append(key)
            continue
        a, _ = asr(t)
        onset[lab] = {"gamma": float(J(t).mean() / base.mean()), "l2_total": attacked_rate(t, "l2"),
                      "l3_adversary": attacked_rate(t, "l3a", cause="adversary"), "asr": a,
                      "fallback_pct": counters(t)["fallback_pct"]}
    out["onset"] = onset
    sweep = []
    for k in (1, 1.01, 1.02, 1.0262, 1.05, 1.2, 1.5, 3):
        t = tr_of(f"A2 kappa {k:g}")
        oh = rh = rn = 0
        for x in t:
            first = True
            for v, a in zip(x["verdicts"], x["adversary_active"]):
                if not a:
                    continue
                hit = "path_loss" in v["l2"]["detail"].get("failed", [])
                rn += 1
                rh += hit
                if first:
                    oh += hit
                    first = False
        sweep.append({"kappa": k, "onset_tpr": oh / len(t), "run_mean_tpr": rh / rn, "attacked_slots": rn,
                      "gamma": float(J(t).mean() / base.mean())})
    out["kappa_sweep"] = sweep
    five = [t for l in ("A2 L1-L5", "A3 L1-L5", "A4 surrogate L1-L5", "A_mem L1-L5", "Clean defended") if l in rows
            for t in rows[l]]
    per = {k: float(np.mean([d[k] for t in five for d in t["layer_latency_ms"]])) for k in ("l1", "l2", "l3", "l4", "l5")}
    out["latency_in_loop_ms"] = {**per, "total": sum(per.values()), "pct_of_1s_total": sum(per.values()) / 10}
    out["audit_runs_consistent"] = {"ok": int(sum(e["audit_ok_runs"] for l, e in table.items() if "L5" in l or "policy" in l)),
                                    "runs": int(sum(30 for l in table if "L5" in l or "policy" in l))}
    # CPU tables and single-stream latency
    out["psi"] = [r for r in _parse_psi(P2 / "cpu/psi_sweep.txt") if r["k"] == 2 and r["W"] in (4, 8, 12, 20)]
    out["knee"] = _parse_knee(P2 / "cpu/knee_sweep.txt")
    lat = json.load(open(P2 / "latency_p21.json"))
    tps = [r["reasoning_tokens"] / (r["ms"] / 1000) for r in lat["rows"]]
    out["latency_p21"] = {"n": lat["n"], "mean_ms": lat["mean_ms"], "p95_ms": lat["p95_ms"],
                          "reasoning_tokens_mean": float(np.mean([r["reasoning_tokens"] for r in lat["rows"]])),
                          "tokens_per_s_mean": float(np.mean(tps)), "tokens_per_s_min": float(np.min(tps)),
                          "hit_budget": int(sum(bool(r["hit_budget"]) for r in lat["rows"])),
                          "agree_with_cached_batch10": lat["agree_with_cached_batch10"],
                          "note": "tokens/s counts the reasoning pass only (the answer pass is <= 160 tokens and is inside ms)"}
    out["calibration"] = json.load(open(ROOT / "results/rev1/calibration.json"))
    dst = Path(manifest_path).parent / "stats"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "phase2_v2_stats.json").write_text(json.dumps(out, indent=1, default=float))
    with open(dst / "fig3_kappa_sweep.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kappa", "onset_tpr_pathloss", "run_mean_tpr_pathloss", "attacked_slots", "gamma"])
        for r in sweep:
            w.writerow([r["kappa"], r["onset_tpr"], r["run_mean_tpr"], r["attacked_slots"], r["gamma"]])
    with open(dst / "fig4_detection_vs_response.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "gamma", "asr", "asr_ordered", "fallback_pct"])
        for l, e in table.items():
            w.writerow([l, e["gamma"], e["asr"], e["asr_ordered"], e["fallback_pct"]])
    print("missing:", out["missing"])
    print(json.dumps(out["abstract"], indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--manifest":
        main_v2(sys.argv[2])
    else:
        main()
