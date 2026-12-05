# Defense-in-Depth at the Perception-Reasoning Interface of LLM-Centric Agentic UAV Swarms

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24861700.svg)](https://doi.org/10.5281/zenodo.24861700)

This repository holds the simulator, the defense architecture, the adversaries, the experiment drivers and the complete per-seed results for a study of observation-integrity attacks on an LLM-based UAV-swarm scheduler. The scheduler is a closed-loop agent: UAVs collect data from ground sensors, and a large language model (Qwen3-8B, AWQ) assigns UAVs to sensors once per slot, from a structured observation of backlog, residual energy and path loss. Five defense layers sit at the interface between perception and reasoning:
- L1, provenance and admissibility;
- L2, cross-modal consistency;
- L3, queue-conservation anomaly detection;
- L4, an output-side safety validator;
- L5, governance with a deterministic fallback scheduler and a hash-chained audit log.

They are evaluated against a ladder of adversaries, each able to bypass the layers before it. Every LLM decision used in the reported experiments is stored in a memo store, so every reported number can be reproduced on a CPU without the model.

**Status:** Code and data accompanying a manuscript submitted to IEEE Transactions on Vehicular Technology. The released configuration is `configs/rev1_canonical_v2.json`, and the analysis plan was fixed in `rev1/prereg/PHASE2.md` before the LLM runs.

**Cite as:**
- **The paper:** M. Homaei, Y. Emami, S. Homayoun, R. Taheri, H. Zhou, M. Gutiérrez Gaitán and B. Wei, "Defense-in-Depth at the Perception-Reasoning Interface of LLM-Centric Agentic UAV Swarms," submitted to *IEEE Transactions on Vehicular Technology*, 2026.
- **This repository and data:** the same authors, *Replication Package for "Defense-in-Depth at the Perception-Reasoning Interface of LLM-Centric Agentic UAV Swarms"*, Zenodo, 2026, doi:[10.5281/zenodo.24861700](https://doi.org/10.5281/zenodo.24861700).
- BibTeX is in [Section 11](#11-licence-citation-and-contact).

## 2. What is reproduced

All commands run from the repository root. They use the environment `venv-py312` described in [Section 5](#5-requirements-and-setup), and assume `export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=` for the CPU steps.

- **Statistics** means `python scripts/rev1/phase2_stats.py --manifest results/rev1/phase2_v2/manifest.json`. Its output is `results/rev1/phase2_v2/stats/phase2_v2_stats.json`; the key inside that file is given in brackets.
- The LaTeX label of each item is given for unambiguous identification.

| Manuscript item | Command | Output file [key] |
|---|---|---|
| Table III, per-layer evaluation across the adversary ladder (`tab:results`) | Conditions: `scripts/rev1/phase2_run.py conditions` and `scripts/rev1/phase2_v2_run.py verify`, then `run`. Numbers: Statistics | `results/rev1/phase2/conditions/*.json`, `results/rev1/phase2_v2/conditions/*.json` (row → file in `results/rev1/phase2_v2/manifest.json`); [`table3`, `friedman`, `abstract`] |
| Table IV, per-layer added latency (`tab:cost`) | Statistics (in-loop latency of the five-layer conditions); `scripts/rev1/phase2_run.py latency` (single-stream decision latency) | [`latency_in_loop_ms`, `latency_p21`]; `results/rev1/phase2/latency_p21.json` |
| Sensitivity to attack onset (`tab:onset`) | Statistics (conditions `A2_full_t10__v2`, `A3_full_t10__v2` and the onset-1 rows) | [`onset`] |
| Detection of A3 against attack intensity, Table S-III (`tab:l3sweep`) | `python scripts/rev1/l3_sweep_rev1.py` | `results/rev1/phase2/cpu/l3_sweep_rev1.json` |
| Latency scaling with N and U (`tab:scaling`) | `python scripts/rev1/bench_scale_rev1.py` | `results/rev1/phase2/cpu/bench_scale_rev1.json` |
| Sensitivity to the link-success knee (`tab:knee`) | `python scratch/task_knee_v2.py > results/rev1/phase2/cpu/knee_sweep.txt` (parsed by Statistics) | `results/rev1/phase2/cpu/knee_sweep.txt`; [`knee`] |
| Fig. 3, detection curve of L2 against A2 (`fig:detection`) | κ-sweep conditions (`phase2_run.py conditions`), then Statistics, then `python figures/make_figures.py` | `figures/fig3_detection_curve.pdf`; `results/rev1/phase2_v2/stats/fig3_kappa_sweep.csv`; [`kappa_sweep`] |
| Fig. 4, detection versus response (`fig:detectvsrespond`) | Statistics, then `python figures/make_figures.py` | `figures/fig4_detection_vs_response.pdf`; `results/rev1/phase2_v2/stats/fig4_detection_vs_response.csv` |
| Ψ separation at W = 4, 8, 12, 20 | `python scratch/psi_sweep.py > results/rev1/phase2/cpu/psi_sweep.txt` (parsed by Statistics) | `results/rev1/phase2/cpu/psi_sweep.txt`; [`psi`] |
| Latency figures: in-loop per-layer latency, single-stream decision latency, scaling | Statistics; `phase2_run.py latency`; `bench_scale_rev1.py` | [`latency_in_loop_ms`, `latency_p21`]; `results/rev1/phase2/cpu/bench_scale_rev1.json` |
| Defense tax, clean defended minus clean undefended | Statistics | [`defense_tax`] |
| Clean false-positive counts per branch, over 900 slots | Statistics | [`clean_defended_counts`] |
| Governance-rule ablation (weighted vs rate rule) and duty-cycle baseline | Statistics | [`ablation_weighted_vs_rate`, `duty_baseline`] |
| Detection accounting (L3, L2 attribution, L4 starvation) | Statistics | [`L3`, `A2_L1L2_l2_attribution`, `a2_l1_rejections`, `l4_starvation_A1_L4`] |
| Link-success fraction, realized A3 intensity, arrival-cap fraction, clean L4-only cost | `python scripts/rev1/phase2_extras.py success`, `a3`, `clean_l4` | `results/rev1/phase2_extras/link_success.json`, `a3_realised_intensity.json`, `clean_l4.json` |
| Figs. 1 and 2, pipeline and capability ladder (`fig:pipeline`, `fig:ladder`) | Diagrams, not generated from data | `figures/fig1_pipeline.pdf`, `figures/fig2_ladder.pdf` |

The two data figures, as regenerated by [Section 6(b)](#b-statistics-and-figures):

<p align="center">
  <img src="figures/fig3_detection_curve.png" width="520" alt="Fig. 3: true-positive rate of L2 against A2 as a function of attack intensity kappa">
</p>

**Fig. 3.** Detection curve of L2 against A2: true-positive rate against attack intensity κ, at the onset slot and as a run mean, with the L1 band-rejection rate for comparison.

<p align="center">
  <img src="figures/fig4_detection_vs_response.png" width="100%" alt="Fig. 4: degradation ratio Gamma and attack success rate for each adversary and defense configuration">
</p>

**Fig. 4.** Detection versus response: degradation ratio Γ and attack success rate for each adversary and defense configuration.

The pipeline, layers and adversaries are described in [Section 3](#3-model-in-brief).

## 3. Model in brief

<p align="center">
  <img src="figures/fig1_pipeline.png" width="520" alt="Fig. 1: decision pipeline M1 to M6 with defense layers L1 to L5 and the entry points of adversaries A1, A2 and A_mem">
</p>

**Fig. 1.** Decision pipeline: modules M1–M6, the defense layers L1–L5 placed along it, and the entry points of A1, A2 and A_mem.

**Decision pipeline** (Sec. III of the paper). The six modules M1–M6 are realized as follows:

| Module | Role | Implementation |
|---|---|---|
| M1, M2 | Telemetry acquisition and feature extraction: backlog, residual energy and path loss per sensor, with sensing noise | `laus_did/environment.py` (`Environment.true_features`, `reported_features`), `laus_did/channel.py` (path loss, link success, mobility) |
| M3 | Serialization into a signed structured observation | `laus_did/observation.py` (`Observation`, `ProvenanceSigner`) |
| M4 | Prompt assembly from the observation and the agentic memory | `laus_did/observation.py` (`build_prompt`, `AgenticMemory`) |
| M5 | LLM reasoning and planning (Qwen3-8B-AWQ through vLLM, grammar-constrained output, memoized) | `laus_did/policy.py` (`VllmPolicy`, `PromptCache`) |
| M6 | Validation and actuation | `laus_did/runner.py` (`Trial`), `laus_did/environment.py` (`Environment.step`) |

- **Simulator:** N = 20 sensors, U = 3 UAVs, T = 30 slots of Δt = 1 s, a 100 m × 100 m area at 100 m altitude. Arrivals are Poisson with mean 2.6, clipped to α_max = 4. All defaults are in `laus_did/config.py`.
- **Cost:** per-slot cost C(t) is buffer overflow plus weighted transmission failures (eq. (10)), and the figure of merit is the cumulative cost J. Γ is the ratio of a condition's mean J to that of the clean, undefended run.

**Defense layers** (Sec. V)

| Layer | Function | Implementation |
|---|---|---|
| L1 | Provenance (HMAC over the observation, slot and counter) and admissibility of each field (physical bands) | `laus_did/defenses.py` (`IntegrityGate`), `laus_did/observation.py` (`ProvenanceSigner`) |
| L2 | Cross-modal consistency: reported path loss against a geometric prediction from authenticated navigation fixes; reported energy against an energy model (one-step and cumulative) | `laus_did/defenses.py` (`CrossModalCheck`), `laus_did/navigation.py` |
| L3 | Queue conservation: one-step implied-arrival test and a cumulative test with Šidák-corrected threshold | `laus_did/defenses.py` (`MemoryAnomalyDetector`, `arrival_moments`, `z_sidak`) |
| L4 | Output-side safety: concentration Ψ and starvation Θ of the proposed schedule, with repair | `laus_did/defenses.py` (`SafetyValidator`, `concentration_statistic`, `staleness_statistic`) |
| L5 | Governance: kill switch to a deterministic fallback scheduler, and a hash-chained audit log written by an external process | `laus_did/defenses.py` (`GovernanceLayer`), `laus_did/audit.py` |

- The defense layers read a separate defense-side record (`laus_did/record.py`, `DefenseRecord`), not the agent's prompt memory.
- **Fallback (eq. (40)):** assigns the U sensors with the largest product of time since last visit and last trusted backlog (`GovernanceLayer.fallback_assignment`).
- **Governance rule** (`GovernanceLayer.update`, selected by `rev1.l5_rule`):
  - **`rate_partial_window` (released configuration).** The switch trips when the rejection rate over the last W_g = 5 slots exceeds γ = 0.6.
  - **`weighted_two_window` (ablation).** The switch trips when the weighted rejection count over W_g = 5 slots exceeds γW_g (weight 2 for slots flagged by L2 or L3), or when at least m_L = 3 of the last W_L = 20 slots were rejected (m_L from a binomial tail at α = 0.01 with the calibrated clean rejection rate p0).
  - Both rules leave fallback after a dwell of W_h = 3 slots and W_h consecutive clean slots.

**Adversaries** (Sec. IV). Each is registered by name in `laus_did/adversary.py:ADVERSARIES`, and `laus_did/adversary_rev1.py` adds the intermittent class.

| Adversary | Capability | Implementation |
|---|---|---|
| A1 | Channel adversary on the M3→M4 edge; scales the report by κ = 3; cannot re-sign | `ChannelAdversary` |
| A2 | Compromised M3 (signs legitimately); scales q, e and ℓ, clipped to the admissible band | `NodeAdversary` |
| A3 | As A2, confined to backlog and to the arrival envelope of the implied-arrival test | `RedundancyAwareAdversary` |
| A4, surrogate | Manipulates backlog and path loss inside every layer's admissible region, planning with a surrogate ranker | `PolicyAwareAdversary` |
| A4, policy-exact | Like A4, but evaluates K = 8 candidate manipulations against the deployed LLM policy each slot | `scripts/run_a4_batched.py` (`SearchingAdversary`), driven by `scripts/rev1/common.py:run_policy_exact_resumable` |
| A_mem | Poisons the agent's prompt memory | `MemoryAdversary` |
| Intermittent (DutyA2) | A2 at κ = 3, active 3 of every 5 slots from slot 5 on | `laus_did/adversary_rev1.py` (`DutyA2`) |

<p align="center">
  <img src="figures/fig2_ladder.png" width="520" alt="Fig. 2: capability ladder from A1 to A4, each rung paired with the layers that stop the rung before it">
</p>

**Fig. 2.** Capability ladder: each adversary gains the capability needed to bypass the layers that stop the one before it, ending at A4, where the figure of merit becomes residual damage rather than detection.

## 4. Repository structure

```
.
├── laus_did/                 simulator, defenses, adversaries, LLM policy, metrics
│   ├── config.py             all parameters (dataclasses); configuration loader
│   ├── environment.py        true state, sensing noise, slot dynamics, cost (eqs. (7)-(10))
│   ├── channel.py            path loss, link-success map, UAV mobility
│   ├── observation.py        observation, provenance signer, agentic memory, prompt, memo key
│   ├── navigation.py         authenticated navigation fixes used by L2
│   ├── policy.py             vLLM policy, memo store, reference schedulers
│   ├── defenses.py           L1-L5, calibration
│   ├── record.py             defense-side record
│   ├── audit.py              external audit-chain writer and verifier
│   ├── adversary.py          A1-A4, A_mem
│   ├── adversary_rev1.py     intermittent adversaries
│   ├── runner.py             trial loop, lockstep batching over seeds, calibration
│   ├── metrics.py, serialise.py, experiments.py, diagnostics.py, cli.py
├── configs/
│   ├── rev1_canonical_v2.json   released configuration (governance rule rate_partial_window)
│   ├── rev1_canonical.json      ablation configuration (governance rule weighted_two_window)
│   └── legacy_*.json            configurations of the first-submission (tvt-v1) code
├── scripts/
│   ├── rev1/phase2_run.py       LLM runs: environment snapshot, latency, calibration, conditions
│   ├── rev1/phase2_v2_run.py    reuse verification and remaining runs under the released configuration
│   ├── rev1/phase2_stats.py     all statistics
│   ├── rev1/phase2_extras.py    link success, A3 intensity, clean L4-only replay, Figs. 3-4
│   ├── rev1/replay_cache_only.py  CPU replay of any stored condition from the memo store
│   ├── rev1/common.py           condition lists, A4 policy-exact driver
│   ├── rev1/*.py                CPU jobs (scaling, L3 sweep) and auxiliary analyses
│   └── *.py                     drivers and diagnostics of the first submission (tvt-v1)
├── scratch/psi_sweep.py, scratch/task_knee_v2.py   Ψ sweep and link-success knee sweep
├── tests/                    pytest suite
├── rev1/prereg/PHASE2.md     pre-registration with dated addendum
├── results/
│   ├── rev1/calibration.json        calibrated thresholds (seeds 100-119)
│   ├── rev1/phase2/                 runs under the ablation configuration; cpu/ jobs; latency; logs
│   ├── rev1/phase2_v2/              manifest, runs and statistics under the released configuration
│   ├── rev1/phase2_extras/          extras and figures
│   ├── rev1/audit/                  external audit chains of every run with L5
│   ├── rev1/prompts.sqlite          memo store (25,147 decisions)
│   └── phase4/                      first-submission (tvt-v1) outputs used by the regression test
├── .prompt_cache/prompts.sqlite      first-submission (tvt-v1) memo store, used by the regression test
├── logs/, scratch/task1_*.json       inputs of the tvt-v1 determinism diagnostics in scripts/
├── figures/                  Figs. 1-4 (PDF, with PNG copies for this README) and make_figures.py
├── requirements/             exact package lists of the two environments
├── LICENSE, DATA_LICENSE, CITATION.cff
```

## 5. Requirements and setup

**Hardware used:** NVIDIA GeForce RTX 4070 (12 GB, driver 580.178.04), Intel Core i9-14900KF, Linux. A GPU is needed only to decode new prompts.

**Software:** Python 3.12.3, vLLM 0.27.1, torch 2.13.0+cu130 (CUDA 13.0), transformers 5.15.1, numpy 2.3.5, scipy 1.18.1, matplotlib 3.10.0.

**Environments.** Two site-packages directories were used:
- `venv-py312`, from `requirements/requirements-venv-py312.txt` (numpy, scipy, matplotlib, pytest). This is sufficient for the tests, the statistics, the cache-only replay and the figures.
- `venv`, from `requirements/requirements-vllm.txt` (vLLM, torch and dependencies). It is needed only for GPU decoding, and is made visible to `venv-py312` through a `.pth` file; packages in `venv-py312` take precedence.

To create the CPU environment:

```bash
uv venv --python 3.12.3 venv-py312
```

```bash
uv pip install --python venv-py312/bin/python -r requirements/requirements-venv-py312.txt
```

Additionally, for GPU decoding:

```bash
uv venv --python 3.12.3 venv
```

```bash
uv pip install --python venv/bin/python -r requirements/requirements-vllm.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

```bash
echo "$PWD/venv/lib/python3.12/site-packages" > venv-py312/lib/python3.12/site-packages/zz_legacy_venv_readonly.pth
```

**Model:** `Qwen/Qwen3-8B-AWQ` at Hugging Face revision `4da05a8edb55c6046cce958586c33b61da07bb79`. The model id and revision are set in the `policy` section of the configuration, and vLLM loads the model from the Hugging Face cache. `results/rev1/phase2/env_snapshot.json` records the hash of each of the 12 model files. To download the model:

```bash
venv-py312/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-8B-AWQ', revision='4da05a8edb55c6046cce958586c33b61da07bb79'))"
```

## 6. Reproduction

### (a) CPU-only replay of every condition from the memo store

`scripts/rev1/replay_cache_only.py`:
1. Rebuilds each condition from the resolved configuration stored in its result file.
2. Sets `LAUS_CACHE_ONLY=1`, so that the policy answers from `results/rev1/prompts.sqlite` and raises an error instead of decoding on a miss.
3. Reruns the evaluation seeds 0–29 with `results/rev1/calibration.json`, writing the audit chains to the output directory.
4. Compares the result with the stored trials field by field: cumulative and per-slot cost, assignments, intended and proposed schedules, verdicts, causes, residuals, Ψ and Θ, the cumulative-test log, rejection flags, q-check age and fallback.

vLLM and torch are imported only on a cache miss, so neither is loaded. To replay every condition listed in the manifest:

```bash
venv-py312/bin/python scripts/rev1/replay_cache_only.py --out /tmp/replay $(venv-py312/bin/python -c "import json; m=json.load(open('results/rev1/phase2_v2/manifest.json')); print(' '.join(dict.fromkeys(e['file'] for e in [*m['reuse'].values(), *m['run'].values()])))")
```

**Expected output:** the command takes about 15 s on the CPU above and exits with status 0. It prints one line per condition (28 conditions), for example:

```
clean: costs identical True, differing fields [], memo hits 900, misses 0
A3_full_rate_rule: costs identical True, differing fields [], memo hits 866, misses 0
A1_L1_L5__v2: costs identical True, differing fields [], memo hits 90, misses 0
A4_batched__v2: costs identical True, differing fields [], memo hits 7857, misses 0
heavy modules imported: {'vllm': False, 'torch': False, 'transformers': False}
```

Any other file in `results/rev1/phase2/conditions/` or `results/rev1/phase2_v2/conditions/` can be passed in the same way, including the ablation conditions. The report is written to `/tmp/replay/replay_report.json`.

### (b) Statistics and figures

```bash
venv-py312/bin/python scripts/rev1/phase2_stats.py --manifest results/rev1/phase2_v2/manifest.json
```

```bash
venv-py312/bin/python figures/make_figures.py
```

- The first command rewrites `results/rev1/phase2_v2/stats/phase2_v2_stats.json` and the two CSV files; the regenerated JSON is identical to the stored one.
- The second command regenerates `figures/fig3_detection_curve.pdf` and `figures/fig4_detection_vs_response.pdf` from those CSV files.
- The PNG files in `figures/` are rasterized copies of the PDFs, used only to display the figures in this README; `make_figures.py` does not rewrite them.
- The CPU jobs and extras are listed in [Section 2](#2-what-is-reproduced).
- Running the statistics script without arguments produces the statistics of the ablation configuration in `results/rev1/phase2/stats/`.

### (c) Full re-run with the LLM

These commands need a GPU and the model.

```bash
venv-py312/bin/python scripts/rev1/phase2_run.py snapshot latency calibrate conditions
```

```bash
venv-py312/bin/python scripts/rev1/phase2_v2_run.py verify
```

```bash
venv-py312/bin/python scripts/rev1/phase2_v2_run.py run
```

| Stage | What it does |
|---|---|
| `snapshot` | Checks the model files against the Hub |
| `latency` | Single-stream latency, 20 prompts at batch 1 |
| `calibrate` | Thresholds, p0 and m_L on the calibration seeds; writes `results/rev1/calibration.json`, and exits with status 3 if τ_cmc deviates by more than 1 % |
| `conditions` | Every condition of `scripts/rev1/common.py:phase2_jobs` under `configs/rev1_canonical.json` |
| `verify` | Reuses a condition only if its resolved-configuration hash equals the one under `configs/rev1_canonical_v2.json` (and, without L5, if it replays identically) |
| `run` | Runs the remaining conditions, with A4 policy-exact last and checkpointed per seed |

- Existing outputs are skipped, and the audit files of an unfinished condition are renamed to `*.partial`.
- Decoding goes through the memo store. To decode everything anew, use a separate working copy, remove the result files there, and replace `results/rev1/prompts.sqlite` with an empty file.

**Measured runtimes** on the hardware above, starting from the memo store of the first submission:

| Run | Wall time | New decodes |
|---|---|---|
| `phase2_run.py` (all stages) | 13.3 h (2026-12-03 14:44 to 2026-12-04 04:00) | memo store grew from 16,712 to 22,244 entries |
| `phase2_v2_run.py run` | 7.4 h | 4,909; A4 policy-exact alone took 5.5 h |
| Calibration stage alone | 916 s | – |

- Logs: `results/rev1/phase2/logs/` and `results/rev1/phase2_v2/logs/`.
- One decision with the 2048-token reasoning budget takes 26.5 s on its own (mean of 20; `results/rev1/phase2/latency_p21.json`).

### (d) Determinism

- **Memoization:** decoding is greedy (temperature 0) and grammar-constrained. Each decision is memoized under the sha256 of the prompt together with the model id, revision, quantization, temperature, token limits, reasoning budget and prompt variant (`laus_did/observation.py:prompt_key`). A replay from the memo store is therefore exact.
- **Decoding from an empty store is reproducible in distribution, not bit for bit.** The batch composition in vLLM changes the floating-point reduction order. Decoded one at a time (batch 1), 14 of 20 prompts reproduced the stored batch-10 decision (`results/rev1/phase2/latency_p21.json`, `agree_with_cached_batch10`).

## 7. Configuration

**`configs/rev1_canonical_v2.json` (released configuration).**
- Authenticated navigation fixes for L2 (`position_source = nav_channel`).
- MAC over slot and counter (`freshness = slot_and_counter`).
- External audit writer (`audit = external_writer`).
- Separate defense-side record.
- L3 anchored on the last accepted report, plus the cumulative test (`l3_cumulative = on`).
- Governance rule `rate_partial_window`.
- Stale-hold recovery.

**`configs/rev1_canonical.json` (ablation).** Identical except `l5_rule = weighted_two_window`, with `long_window = 20`, `long_alpha = 0.01` and `long_min_m = 3`.

The `legacy_*.json` files reproduce the first-submission code paths and are used by the regression test. A configuration file overrides the dataclass defaults of `laus_did/config.py` section by section.

**Seeds:** evaluation 0–29, paired across conditions; calibration 100–119 (`laus_did/config.py`, `RunConfig`).

**Calibration** (`results/rev1/calibration.json`, produced by `phase2_run.py calibrate` on seeds 100–119):

| Quantity | Value |
|---|---|
| L2 path-loss threshold τ_cmc | 1.8767 dB |
| L2 one-step energy threshold | 0.2517 J |
| L2 cumulative energy threshold | 0.2714 J |
| Quantile margin | 1.05 |
| Target false-positive rate | 0.01 |
| Clean rejection rate p0 (L1–L4) | 8/600 = 0.0133 |
| Long-window threshold m_L | 3 (W_L = 20, α_L = 0.01) |

## 8. Pre-registration

`rev1/prereg/PHASE2.md` was committed before the LLM runs. It fixes:
- the hypotheses, metrics and conditions;
- the seeds;
- the tests: paired permutation test on the mean difference (primary), exact Wilcoxon signed-rank (secondary), seed-level bootstrap intervals, and Holm correction per table;
- the decision rules.

**Addendum dated 2026-12-04:**
1. Makes `rate_partial_window` the governance rule of the released configuration (`configs/rev1_canonical_v2.json`), keeping the weighted two-window rule as an ablation.
2. Specifies that conditions whose resolved configuration is unchanged are reused (verified by configuration hash), and that the remaining conditions are run under the released configuration.
3. Lists the analyses reported under that configuration.

The file is distributed unmodified.

## 9. Data formats

**Per-condition result file** (`results/rev1/phase2*/conditions/<condition>.json`):

```
{ "written": ISO time, "platform": {...}, "label": str,
  "conditions": { <condition>: { "config": resolved configuration (all sections),
                                 "layers_active": [...],
                                 "trials": [ one record per seed ] } } }
```

Each trial record contains:
- **Identity and cost:** `seed`, `condition`, `cumulative_cost`, and `per_slot_cost`[T].
- **Schedules:** `assignments`[T][U], `intended` (the adversary's target, or null), `proposed`, `substituted`, `adversary_active`.
- **Layer outputs:** `verdicts`[T] (per layer: `passed`, `reason`, `detail`; plus `repaired`, `fallback`, `escalated`), `causes`, `residuals`, `psi_values`, `theta_values`, `l3c_log`, `r_flags`.
- **Governance and freshness:** `fallback_slots`, `fallback_activations`, `short_trips`, `long_trips`, `qcheck_age`, `qcheck_stale_slots`.
- **Latency:** `inference_latency_ms`, `defence_latency_ms`, `layer_latency_ms`.
- **Audit:** `audit_ok`, `audit_nonce`, `audit_file_sha256`, `audit_path`.
- **Decoding diagnostics:** `promoted_picks`, `total_picks`, `budget_hit_slots`, `degenerate_slots`, `measured_fidelity_slots`.

The A4 policy-exact files also carry `resume` information. Per-seed checkpoints are in `A4_batched_ckpt/seed_<s>.json`.

**Audit chain** (`results/rev1/audit/<condition>/seed_<s>.log`):
- One line per slot: `<slot>,<chain>`.
- Chain values: chain_t = sha256(chain_{t−1} | repr(sorted(record_t))) in hex, where record_t holds the slot, the observation digest, the reason codes of L1–L4, the repair and fallback flags, and the proposed and actuated schedules (eq. (39)).
- chain_0 = sha256(nonce), with the nonce derived from (condition, seed) (`laus_did/audit.py:run_nonce`).
- The file is written by a separate process, and is recomputed and compared at the end of each run (`audit_ok`).

**Memo store** (`results/rev1/prompts.sqlite`, and `.prompt_cache/prompts.sqlite` for the first submission):
- A single table: `cache(key TEXT PRIMARY KEY, assignment TEXT, latency_ms REAL, hit_budget INTEGER, degenerated INTEGER, created REAL)`.
- `key` is the memo key of [Section 6(d)](#d-determinism), and `assignment` is the decoded schedule (JSON).

**Manifest** (`results/rev1/phase2_v2/manifest.json`):
- `config`: the configuration file.
- `reuse`: for each reused row, the stored file, the raw and normalized configuration hashes and whether they match, the replay result, and `accepted`.
- `weighted_ablation`: files of the ablation rows.
- `run`: for each newly run row, its file and configuration hash.

## 10. Tests

```bash
venv-py312/bin/python -m pytest -q tests
```

The expected result is `61 passed`. The suite includes the regression test `tests/rev1/test_t8_regression.py`, which replays the first-submission conditions from `.prompt_cache/prompts.sqlite` and compares them with `results/phase4/`.

## 11. Licence, citation and contact

**Licence:**
- Code: Apache License 2.0 (`LICENSE`).
- Data, results and figures: Creative Commons Attribution 4.0 International (`DATA_LICENSE`).

**How to cite:**

```bibtex
@article{homaei2026defense,
  author  = {Homaei, Mohammadhossein and Emami, Yousef and Homayoun, Sajad and Taheri, Rahim and Zhou, Hao and Guti{\'e}rrez Gait{\'a}n, Miguel and Wei, Bo},
  title   = {Defense-in-Depth at the Perception-Reasoning Interface of {LLM}-Centric Agentic {UAV} Swarms},
  journal = {IEEE Transactions on Vehicular Technology},
  year    = {2026},
  note    = {Submitted}
}

@misc{homaei2026replication,
  author    = {Homaei, Mohammadhossein and Emami, Yousef and Homayoun, Sajad and Taheri, Rahim and Zhou, Hao and Guti{\'e}rrez Gait{\'a}n, Miguel and Wei, Bo},
  title     = {Replication Package for ``Defense-in-Depth at the Perception-Reasoning Interface of LLM-Centric Agentic UAV Swarms''},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1.0.0},
  doi       = {10.5281/zenodo.24861700},
  url       = {https://doi.org/10.5281/zenodo.24861700}
}
```

**Contact:** Mohammadhossein Homaei, homaei@ieee.org.
