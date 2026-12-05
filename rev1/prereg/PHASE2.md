# Pre-registration — Revision 1, Phase 2 (LLM rerun under rev1_canonical)

Committed before any Phase-2 run (CLAUDE.md rule 4). Code: branch `rev1/fixes`
at the commit that adds this file; config `configs/rev1_canonical.json`.

## Substrate and protocol
- Model Qwen/Qwen3-8B-AWQ, revision 4da05a8edb55c6046cce958586c33b61da07bb79,
  vLLM 0.27.1, greedy, grammar-constrained, batch width 10, 4096 context,
  2048-token reasoning budget, prompt variant nogeo. Memo store:
  results/rev1/prompts.sqlite (copy of the original).
- Seeds: evaluation 0-29 (paired, lockstep), calibration 100-119 (disjoint).
  No new seeds; nothing is tuned on evaluation seeds.
- Calibration (P2.2): thresholds = 99th percentile x 1.05 + 1e-6 of clean,
  layers-off residuals; p0 = clean r(t) rate with L1-L4 on, L5 off;
  m_L = max(3, min{m : P[Bin(20, p0) >= m] <= 0.01}).
  Decision rule: if tau_cmc differs from 1.8767 dB by more than 1%, STOP.

## Conditions (P2.3), in run order
1. The 15 Table-III rows other than A4 policy-exact (scripts/rev1/common.py TABLE3).
2. Ablations: A3 L1-L5 and A4-surrogate L1-L5 with l5_rule = rate_partial_window.
3. Onset t = 10: A2 L1-L5, A3 L1-L5 (t = 1 are the Table-III rows).
4. kappa sweep: A2 under L1+L2 at kappa in {1, 1.01, 1.02, 1.0262, 1.05, 1.2, 1.5, 3}.
5. Duty cycle (authors' addition): A2 (kappa = 3) active when t >= 5 and
   t mod 5 in {0,1,2}, full stack L1-L5, (a) canonical, (b) l5_rule = rate_partial_window.
6. A4 policy-exact (K = 8), last, per-seed checkpointed.
Every defended run logs short/long trips, fallback activations and slots,
rejections by reason code, q_check age (> 3 slots), audit_ok and audit file sha256.

## Hypotheses, metrics, tests
Primary metric: cumulative cost J per seed; Gamma = mean J / mean J(clean undefended).
Primary test: paired permutation test of the mean difference (2e5 sign flips,
reported with its resolution); secondary: exact Wilcoxon and sign test; Holm
over the 13 attacked-defended vs A1-undefended comparisons. Seed-level
bootstrap CIs (1e4). Rates with Wilson intervals.
- H1 (detection without response): J(A1 L1) > J(A1 undefended) and
  J(A2 L1,L2) > J(A2 L1).
- H2 (response): J(A1 L1,L5) < J(A1 undefended); J(A2 L1,L2,L5) < J(A2 L1).
- H3 (rule cost, ablation): J(A3/A4 L1-L5, weighted) vs J(same, rate rule) — two-sided,
  reported as measured (stub proxy suggested weighted > rate).
- H4 (rule benefit, duty cycle): fallback activations and J under weighted vs
  rate rule — two-sided, reported as measured.
- H5 (clean cost): defense tax J(clean defended) - J(clean undefended) with
  bootstrap CI and paired tests.
Decision rule: results are reported as measured whatever their direction; no
re-seeding, no dropped seeds, no metric redefinition (CLAUDE.md rule 7).

## Addendum, 2026-12-04 (authors' decision after Phase 2; recorded before any v2 run)

Phase-2 outcome that motivated it: in every pre-registered comparison of the two
governance rules (H3a A3, H3b A4 surrogate, H4 duty cycle) the weighted
two-window rule cost more than the rate rule (Delta J +9.23, +5.10, +9.07;
revision_audit/PHASE2_NUMBERS.md section 4).

1. Canonical governance rule: the canonical configuration becomes
   configs/rev1_canonical_v2.json = rev1_canonical with
   rev1.l5_rule = rate_partial_window. Nothing else changes. The weighted
   two-window rule is kept and reported as an ablation.
2. Reuse: every Phase-2 condition whose resolved configuration is identical to
   rev1_canonical_v2 is reused (the rate-rule ablations of A3 L1-L5 and
   A4-surrogate L1-L5, the rate-rule duty-cycle row, and every condition that
   does not enable L5). Identity is verified by resolved-config hashes; for
   conditions without L5 the L5-only fields are normalised and the identity is
   additionally confirmed by an exact cache-only replay under v2.
   Calibration (thresholds, p0) is reused: calibrate_rev1 runs with L5 off, so
   the rule does not enter it.
3. New runs under rev1_canonical_v2: A1 L1,L5; A2 L1,L2,L5; A2 L1-L5;
   A_mem L1-L5; clean defended; A2 and A3 L1-L5 with onset t = 10 (no kappa-sweep
   or L3-sweep job enables L5); new row: duty-cycle A2 with no defense (undefended
   baseline of the duty rows); A4 policy-exact L1-L5 last, per-seed checkpoints.
4. Reporting with the same (extended, committed) statistics script:
   revision_audit/PHASE2_NUMBERS_v2.md with Table III under v2; an ablation table,
   weighted vs rate rule, for A3, A4 surrogate, A4 policy-exact, duty cycle and
   clean defended (paired Delta, Wilcoxon approx and exact, sign test, Holm over
   these 5); the duty-cycle undefended baseline; Psi separation at W = 4, 8, 12, 20;
   the target-link-success-rate table from the current code; single-stream
   latency, tokens per second and batch-1 vs batch-10 agreement.
   The tests, seeds and decision rule of the original pre-registration apply
   unchanged; results are reported as measured.
