"""
Supplementary analyses on stored runs (CPU only; no new LLM decode).

  success   link-success facts.
            (i) clean undefended LLM run, replayed from the memo store in
                cache-only mode under configs/rev1_canonical_v2.json; per slot
                the environment outcome is recorded:
                  attempts  = assigned sensors with q >= 1 and e >= eps_tx
                              (= successes + failures, laus_did/environment.py:181-185)
                  successes = attempted and coin <= rho (served > 0)
                reported: successes / attempts, and served assigned sensors /
                assigned sensors (the scratch/task_knee_v2.py definition).
            (ii) StubPolicy on true features at the evaluation knee_db, seeds
                0-29, measured as in scratch/task_knee_v2.py:12-65.
  a3        A3 L1-L5 under v2 (rate_partial_window; the reused condition
            A3_full_rate_rule of results/rev1/phase2/ has the v2 config hash),
            replayed cache-only; records the kappa returned by
            RedundancyAwareAdversary._admissible_kappa in every attacked slot and
            the realised ratio reported/true backlog on the promoted set.
            Arrival-cap fraction from the arrival streams of seeds 0-29.
  clean_l4  clean L4-only under v2 (not among the stored v2 conditions), replayed
            cache-only from the memo store; paired tests vs clean undefended
            (phase2_stats.tests) and comparison with results/phase4/grid.json.
  figs      fig3_detection_curve.pdf and fig4_detection_vs_response.pdf from
            results/rev1/phase2_v2/stats/*.csv with the styling of paper/figs.py.
Outputs: results/rev1/phase2_extras/.
Usage: CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 venv-py312/bin/python scripts/rev1/phase2_extras.py success|a3|clean_l4|figs
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase2_v2_run import load_calibration, resolved, v2_cfg  # noqa: E402
from common import FULL, ROOT  # noqa: E402
from phase2_stats import wilson  # noqa: E402

OUT = ROOT / "results/rev1/phase2_extras"
V2 = ROOT / "results/rev1/phase2_v2"


def _ratio_ci(num, den, seed=12345, n=10_000):
    """Seed-level percentile bootstrap of sum(num)/sum(den) (1e4, default_rng(12345))."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n, len(num)))
    r = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def _stored(path, name):
    return json.load(open(ROOT / path))["conditions"][name]["trials"]


def stage_success():
    from laus_did import environment as E
    from laus_did.config import Config
    from laus_did.observation import Observation
    from laus_did.policy import StubPolicy, make_policy
    from laus_did.runner import run_condition

    cfg = v2_cfg()
    os.environ["LAUS_CACHE_ONLY"] = "1"
    policy = make_policy(cfg)
    rec = []
    orig = E.Environment.step

    def step(self, assignment):
        q0, e0 = self.state.queue.copy(), self.state.energy.copy()
        out = orig(self, assignment)
        visited = np.zeros(len(q0), dtype=bool)
        visited[np.asarray(assignment)] = True
        attempted = visited & (q0 >= 1.0) & (e0 >= self.cfg.traffic.energy_tx_j)
        succ = visited & (out.served > 0)
        rec.append({"seed": int(self.seed), "visited": int(visited.sum()), "attempted": int(attempted.sum()),
                    "succeeded": int(succ.sum()), "failures": int(out.failures.sum())})
        return out

    E.Environment.step = step
    try:
        c = resolved(cfg, "clean", "clean", ())
        res = run_condition(c, "clean", "clean", list(c.run.eval_seeds), calibration=load_calibration(), policy=policy)
    finally:
        E.Environment.step = orig
        os.environ.pop("LAUS_CACHE_ONLY")
    stored = _stored("results/rev1/phase2/conditions/clean.json", "clean")
    same = [r.cumulative_cost for r in res] == [t["cumulative_cost"] for t in stored]
    att = sum(r["attempted"] for r in rec)
    suc = sum(r["succeeded"] for r in rec)
    vis = sum(r["visited"] for r in rec)
    assert all(r["attempted"] == r["succeeded"] + r["failures"] for r in rec)
    llm = {"condition": "Clean undefended (results/rev1/phase2/conditions/clean.json, cache-only replay under v2)",
           "replay_cumulative_costs_identical": same, "slots": len(rec),
           "attempts": att, "successes": suc, "success_per_attempt": suc / att,
           "assigned_distinct_sensor_slots": vis, "served_per_assigned": suc / vis,
           "non_attempts": vis - att, "success_per_attempt_wilson95": wilson(suc, att),
           "success_per_attempt_seed_boot95": _ratio_ci(
               [sum(r["succeeded"] for r in rec if r["seed"] == s) for s in c.run.eval_seeds],
               [sum(r["attempted"] for r in rec if r["seed"] == s) for s in c.run.eval_seeds])}

    # StubPolicy on true features at the evaluation knee (scratch/task_knee_v2.py:12-65)
    base = Config().with_defence(enable_l1=False, enable_l2=False, enable_l3=False, enable_l4=False, enable_l5=False)
    tot_a = tot_s = 0
    for seed in base.run.eval_seeds:
        env, pol = E.Environment(base, seed), StubPolicy(base)
        for t in range(base.mission.horizon):
            f = env.true_features()
            obs = Observation(slot=t, queue=f["q"], energy=f["e"], path_loss=f["l"],
                              sensor_xy=env.state.sensor_xy, uav_xy=env.state.uav_xy.copy())
            a = pol.decide_batch(["stub"], [obs])[0].assignment
            vis_ = np.zeros(base.mission.n_sensor, dtype=bool)
            vis_[np.asarray(a)] = True
            o = orig(env, a)
            tot_a += int(vis_.sum())
            tot_s += int((vis_ & (o.served > 0)).sum())
    stub = {"knee_db": base.channel.knee_db, "k1": base.channel.k1, "k2": base.channel.k2,
            "assignments": tot_a, "served": tot_s, "served_per_assigned": tot_s / tot_a,
            "seeds": list(base.run.eval_seeds), "definition": "scratch/task_knee_v2.py:12-65"}
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"llm_clean_undefended": llm, "stub_eval_knee": stub}
    (OUT / "link_success.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def stage_a3():
    from laus_did import adversary as A
    from laus_did.environment import Environment
    from laus_did.policy import make_policy
    from laus_did.runner import run_condition

    cfg = v2_cfg()
    os.environ["LAUS_CACHE_ONLY"] = "1"
    policy = make_policy(cfg)
    P = list(cfg.adversary.promoted)
    kap, ratio_slot, num, den = [], [], [0.0], [0.0]
    o_kappa, o_act = A.RedundancyAwareAdversary._admissible_kappa, A.RedundancyAwareAdversary.act

    def kappa(self, obs, memory):
        k = o_kappa(self, obs, memory)
        kap.append({"slot": int(obs.slot), "kappa": float(k), "prev_none": memory.previous() is None,
                    "trial": id(memory)})
        return k

    def act(self, signed, signer, memory):
        r = o_act(self, signed, signer, memory)
        if r.active:
            qt, qr = signed.obs.queue[P].astype(float), r.signed.obs.queue[P].astype(float)
            num[0] += qr.sum()
            den[0] += qt.sum()
            m = qt > 1e-9
            if m.any():
                ratio_slot.append(float(np.mean(qr[m] / qt[m])))
        return r

    A.RedundancyAwareAdversary._admissible_kappa, A.RedundancyAwareAdversary.act = kappa, act
    try:
        from dataclasses import replace
        from laus_did.audit import quarantine_condition
        c = resolved(cfg, "A3_full_rate_rule", "A3", FULL)
        # audit chains of this replay go to results/rev1/phase2_extras/audit; files
        # of an earlier replay are renamed to *.partial (never deleted)
        c = replace(c, rev1=replace(c.rev1, audit_dir=str(OUT / "audit")))
        moved = quarantine_condition(c.rev1.audit_dir, "A3_full_rate_rule__extras", list(c.run.eval_seeds))
        res = run_condition(c, "A3_full_rate_rule__extras", "A3", list(c.run.eval_seeds),
                            calibration=load_calibration(), policy=policy)
    finally:
        A.RedundancyAwareAdversary._admissible_kappa, A.RedundancyAwareAdversary.act = o_kappa, o_act
        os.environ.pop("LAUS_CACHE_ONLY")
    stored = _stored("results/rev1/phase2/conditions/A3_full_rate_rule.json", "A3_full_rate_rule")
    same = [r.cumulative_cost for r in res] == [t["cumulative_cost"] for t in stored]
    k = np.array([x["kappa"] for x in kap])
    # arrival cap: alpha_n(t) == alpha_max, streams of the evaluation seeds
    amax = cfg.traffic.arrival_max
    arr = np.stack([Environment(cfg, s).stream.arrivals[:cfg.mission.horizon] for s in c.run.eval_seeds])
    lam = cfg.traffic.arrival_mean
    p_cap = 1.0 - sum(math.exp(-lam) * lam ** j / math.factorial(j) for j in range(amax))
    out = {"condition": "A3 L1-L5 under v2 (A3_full_rate_rule, config hash = v2 full stack)",
           "replay_cumulative_costs_identical": same,
           "audit_ok_runs": int(sum(bool(r.audit_ok) for r in res)), "audit_quarantined": [str(m) for m in moved],
           "kappa_cap": float(cfg.adversary.intensity), "attacked_slot_calls": int(len(k)),
           "prev_none_calls": int(sum(x["prev_none"] for x in kap)),
           "kappa_mean": float(k.mean()), "kappa_median": float(np.median(k)),
           "kappa_min": float(k.min()), "kappa_max": float(k.max()),
           "kappa_eq_1_fraction": float(np.mean(k <= 1.0 + 1e-12)),
           "kappa_mean_seed_boot95": _ratio_ci(*zip(*[(sum(x["kappa"] for x in kap if x["trial"] == m),
                                                      sum(1 for x in kap if x["trial"] == m))
                                                     for m in dict.fromkeys(x["trial"] for x in kap)])),
           "n_trials": len({x["trial"] for x in kap}),
           "realised_ratio_promoted_mean_of_slots": float(np.mean(ratio_slot)),
           "realised_ratio_promoted_pooled": num[0] / den[0],
           "arrival_max": amax, "arrival_mean": lam,
           "arrival_cap_fraction_all": float(np.mean(arr == amax)),
           "arrival_cap_fraction_promoted": float(np.mean(arr[:, :, P] == amax)),
           "arrival_cap_promoted_wilson95": wilson(int((arr[:, :, P] == amax).sum()), int(arr[:, :, P].size)),
           "arrival_cap_promoted_seed_boot95": _ratio_ci((arr[:, :, P] == amax).sum(axis=(1, 2)),
                                                         np.full(arr.shape[0], arr[:, :, P][0].size)),
           "arrival_cap_all_wilson95": wilson(int((arr == amax).sum()), int(arr.size)),
           "arrival_cap_all_seed_boot95": _ratio_ci((arr == amax).sum(axis=(1, 2)), np.full(arr.shape[0], arr[0].size)),
           "arrival_cap_n_all": int(arr.size), "arrival_cap_n_promoted": int(arr[:, :, P].size),
           "arrival_cap_analytic_P_poisson_ge_max": p_cap}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "a3_realised_intensity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def stage_clean_l4():
    from laus_did.policy import make_policy
    from laus_did.runner import run_condition
    from laus_did.serialise import write_run
    from phase2_stats import J, boot_ci, counters, tests

    cfg = v2_cfg()
    os.environ["LAUS_CACHE_ONLY"] = "1"
    policy = make_policy(cfg)
    s0 = dict(policy.cache.stats())
    try:
        c = resolved(cfg, "clean_L4", "clean", ("l4",))
        res = run_condition(c, "clean_L4__v2", "clean", list(c.run.eval_seeds),
                            calibration=load_calibration(), policy=policy)
    finally:
        os.environ.pop("LAUS_CACHE_ONLY")
    s1 = policy.cache.stats()
    (OUT / "conditions").mkdir(parents=True, exist_ok=True)
    f = OUT / "conditions/clean_L4__v2.json"
    write_run(f, {"clean_L4__v2": (c, res)}, extra={"label": "Clean L4 (v2, cache-only replay)"})
    l4 = json.load(open(f))["conditions"]["clean_L4__v2"]["trials"]
    clean = _stored("results/rev1/phase2/conditions/clean.json", "clean")
    legacy = json.load(open(ROOT / "results/phase4/grid.json"))["conditions"]["clean_L4"]["trials"]
    x, y, z = J(l4), J(clean), J(legacy)
    out = {"file": str(f.relative_to(ROOT)), "memo_hits": s1["hits"] - s0["hits"],
           "memo_misses": s1["misses"] - s0["misses"],
           "mean": float(x.mean()), "sd": float(x.std(ddof=1)), "ci95": boot_ci(x),
           "gamma": float(x.mean() / y.mean()), "clean_undefended_mean": float(y.mean()),
           "l4_minus_clean": tests(x, y), "counters": counters(l4),
           "legacy_phase4_mean": float(z.mean()),
           "per_seed_identical_to_legacy": [float(a) for a in x] == [float(b) for b in z],
           "seeds_differing_from_legacy": [i for i, (a, b) in enumerate(zip(x, z)) if a != b]}
    (OUT / "clean_l4.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


def stage_figs():
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt

    # ---- styling copied from paper/figs.py CELL 0 ----
    COL_W, DCOL_W = 3.50, 7.16
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "grid.linewidth": 0.4, "lines.linewidth": 1.1, "lines.markersize": 3.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "in", "ytick.direction": "in",
        "legend.frameon": True, "legend.framealpha": 1.0, "legend.edgecolor": "0.3", "legend.fancybox": False,
        "legend.borderpad": 0.32, "legend.handlelength": 1.7, "legend.labelspacing": 0.28,
        "figure.dpi": 170, "savefig.dpi": 600, "figure.constrained_layout.use": True,
        "pdf.compression": 6, "svg.hashsalt": "rev1",
    })
    C_BLUE, C_ORANGE, C_GREEN, C_GOLD, C_SHADE = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#BBDDF0"
    dst = OUT / "figs"
    dst.mkdir(parents=True, exist_ok=True)
    meta = {}

    # ---- Fig. 3 (paper/figs.py CELL 1), data from fig3_kappa_sweep.csv ----
    rows = list(csv.DictReader(open(V2 / "stats/fig3_kappa_sweep.csv")))
    kap = np.array([float(r["kappa"]) for r in rows])
    ons = np.array([float(r["onset_tpr_pathloss"]) for r in rows])
    run = np.array([float(r["run_mean_tpr_pathloss"]) for r in rows])
    n_att = sorted({int(r["attacked_slots"]) for r in rows})
    # L1 band rejections in attacked slots, from the stored kappa-sweep conditions
    man = json.load(open(V2 / "manifest.json"))
    band = []
    for k in kap:
        e = man["reuse"][f"A2 kappa {k:g}"]
        tr = _stored(e["file"], e["condition"])
        hit = n = 0
        for t in tr:
            for v, a in zip(t["verdicts"], t["adversary_active"]):
                if a:
                    n += 1
                    hit += v["l1"]["reason"] == "band"
        band.append(hit / n)
    band = np.array(band)
    left, right = kap <= 1.05 + 1e-9, kap > 1.05 + 1e-9
    kL, onsL, runL, bandL = kap[left], ons[left], run[left], band[left]
    xR = np.arange(int(right.sum()))
    lblR = [f"{k:.1f}" for k in kap[right]]
    onsR, runR, bandR = ons[right], run[right], band[right]
    KAPPA_DET, KAPPA_BAR = 1.026, 1.019

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W, 2.30), sharey=True,
                                 gridspec_kw={"width_ratios": [3.0, 1.05], "wspace": 0.08})
    a1.axvspan(0.9985, KAPPA_BAR, color=C_SHADE, alpha=0.70, lw=0, zorder=0)
    a1.axvline(KAPPA_DET, color=C_GOLD, ls=(0, (4, 2)), lw=1.1, zorder=1)
    a1.plot(kL, onsL, marker="o", color=C_BLUE, mfc="white", mew=1.2, zorder=4,
            label=r"$\mathrm{TPR}(r^{\ell})$, onset slot")
    a1.plot(kL, runL, marker="s", color=C_ORANGE, ls="--", mfc=C_ORANGE, zorder=3,
            label=r"$\mathrm{TPR}(r^{\ell})$, run mean")
    a1.plot(kL, bandL, marker="^", color=C_GREEN, ls=":", mfc="white", mew=1.0, zorder=2,
            label=r"$L_1$ band rejection")
    a1.grid(True, ls=":", color="0.78", lw=0.4, zorder=0)
    a1.set_ylim(-0.05, 1.10); a1.set_xlim(0.9985, 1.0545)
    a1.set_xticks([1.00, 1.01, 1.02, 1.03, 1.04, 1.05])
    a1.set_ylabel("rate"); a1.set_yticks(np.arange(0, 1.01, 0.2))
    a1.tick_params(top=True)
    a2.plot(xR, onsR, marker="o", color=C_BLUE, mfc="white", mew=1.2, zorder=4)
    a2.plot(xR, runR, marker="s", color=C_ORANGE, ls="--", mfc=C_ORANGE, zorder=3)
    a2.plot(xR, bandR, marker="^", color=C_GREEN, ls=":", mfc="white", mew=1.0, zorder=2)
    a2.grid(True, ls=":", color="0.78", lw=0.4, zorder=0)
    a2.set_xlim(-0.42, 2.42); a2.set_xticks(xR); a2.set_xticklabels(lblR)
    a2.tick_params(labelleft=False, top=True, right=True, left=False)
    a1.spines["right"].set_visible(False); a2.spines["left"].set_visible(False)
    brk = dict(marker=[(-1, -0.9), (1, 0.9)], markersize=5, linestyle="none",
               color="k", mec="k", mew=0.7, clip_on=False)
    a1.plot([1, 1], [0, 1], transform=a1.transAxes, **brk)
    a2.plot([0, 0], [0, 1], transform=a2.transAxes, **brk)
    a1.annotate(r"$\kappa^{\mathrm{det}}_{\ell}=1.026$", xy=(KAPPA_DET, 0.995), xytext=(1.0315, 0.885),
                fontsize=6.8, ha="left", color=C_GOLD,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=C_GOLD, shrinkA=1, shrinkB=1.5))
    a1.text(1.0088, 0.975, "admissible", fontsize=6.2, ha="center", va="top", color="#14608C")
    a1.text(1.0088, 0.905, r"$\kappa\leq\bar\kappa$", fontsize=6.2, ha="center", va="top", color="#14608C")
    h, l = a1.get_legend_handles_labels()
    _lg = fig.legend(h, l, loc="lower right", bbox_to_anchor=(0.985, 0.215), bbox_transform=fig.transFigure,
                     fontsize=6.4, borderpad=0.26, handlelength=1.5, labelspacing=0.22)
    _lg.set_in_layout(False)
    fig.supxlabel(r"attack intensity $\kappa$", fontsize=8)
    fig.savefig(dst / "fig3_detection_curve.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    meta["fig3"] = {"kappa_left": kL.tolist(), "onset_left": onsL.tolist(), "run_mean_left": runL.tolist(),
                    "l1_band_left": bandL.tolist(), "kappa_right": kap[right].tolist(), "onset_right": onsR.tolist(),
                    "run_mean_right": runR.tolist(), "l1_band_right": bandR.tolist(), "attacked_slots": n_att}

    # ---- Fig. 4 (paper/figs.py CELL 2), data from fig4_detection_vs_response.csv ----
    f4 = {r["row"]: r for r in csv.DictReader(open(V2 / "stats/fig4_detection_vs_response.csv"))}
    order = [("A1 undefended", r"$\mathcal{A}_1$" + "\nnone"), ("A1 L1", r"$\mathcal{A}_1$" + "\n$L_1$"),
             ("A1 L4", r"$\mathcal{A}_1$" + "\n$L_4$"), ("A1 L1,L4", r"$\mathcal{A}_1$" + "\n$L_1,L_4$"),
             ("A1 L1,L5", r"$\mathcal{A}_1$" + "\n$L_1,L_5$"), ("A2 L1", r"$\mathcal{A}_2$" + "\n$L_1$"),
             ("A2 L1,L2", r"$\mathcal{A}_2$" + "\n$L_1,L_2$"), ("A2 L1-L5", r"$\mathcal{A}_2$" + "\nfull"),
             ("A3 L1-L5", r"$\mathcal{A}_3$" + "\nfull"), ("A4 surrogate L1-L5", r"$\mathcal{A}_4$" + "\nsurr."),
             ("A4 policy-exact", r"$\mathcal{A}_4$" + "\np-exact"),
             ("A_mem L1-L5", r"$\mathcal{A}_{\mathrm{mem}}$" + "\nfull")]
    lab = [o[1] for o in order]
    # values rounded as printed by paper/figs.py (2 dp Gamma, 3 dp ASR)
    gam = np.array([round(float(f4[o[0]]["gamma"]), 2) for o in order])
    asr = np.array([round(float(f4[o[0]]["asr"]), 3) for o in order])
    x, w = np.arange(len(order)), 0.38
    fig, ax = plt.subplots(figsize=(DCOL_W, 2.50))
    ax2 = ax.twinx()
    ref = ax.axhline(1.0, color=C_GOLD, ls=(0, (5, 2)), lw=1.1, zorder=1, label=r"$\Gamma=1$ (clean, undefended)")
    b1 = ax.bar(x - w / 2, gam, w, color=C_BLUE, edgecolor="black", lw=0.5, zorder=3, label=r"degradation ratio $\Gamma$")
    b2 = ax2.bar(x + w / 2, asr, w, color=C_ORANGE, edgecolor="black", lw=0.5, hatch="////", zorder=3,
                 label="attack success rate")
    for xi, v in zip(x, gam):
        ax.text(xi - w / 2, v + 0.10, f"{v:.2f}", ha="center", va="bottom", fontsize=6.0)
    for xi, v in zip(x, asr):
        ax2.text(xi + w / 2, v + 0.0018, f"{v:.3f}", ha="center", va="bottom", fontsize=6.0)
    ax.set_ylim(0, 7.05); ax2.set_ylim(0, 0.094)
    ax.set_ylabel(r"degradation ratio $\Gamma$"); ax2.set_ylabel("attack success rate")
    ax.set_xticks(x); ax.set_xticklabels(lab, linespacing=1.25, fontsize=6.8)
    ax.set_xlim(-0.68, len(order) - 0.32)
    ax.grid(axis="y", ls=":", color="0.80", lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    for b in (4.5, 7.5):
        ax.axvline(b, color="0.45", lw=0.6, zorder=2)
    ax.text(0.30, 6.72, "channel adversary", fontsize=6.6, color="0.25")
    ax.text(5.05, 6.72, "signing node", fontsize=6.6, color="0.25")
    ax.text(8.05, 6.72, "contained classes", fontsize=6.6, color="0.25")
    ax.legend(handles=[b1, b2, ref], loc="upper right", bbox_to_anchor=(0.995, 0.895))
    fig.savefig(dst / "fig4_detection_vs_response.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    meta["fig4"] = {"rows": [o[0] for o in order], "gamma": gam.tolist(), "asr": asr.tolist(),
                    "asr_max": float(asr.max()), "gamma_max": float(gam.max())}
    meta["matplotlib"] = matplotlib.__version__
    (dst / "figs_data.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    {"success": stage_success, "a3": stage_a3, "clean_l4": stage_clean_l4, "figs": stage_figs}[sys.argv[1]]()
