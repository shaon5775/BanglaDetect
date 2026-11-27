# Paper 11 — pair R + S (zero-shot, fair G2 set) — PRE-REGISTERED 27 Nov 2026, before computing R or scoring S
Owner order: on failure, two new ideas, continue without asking.

## Lessons used (P + Q, pq_summary.json)
- P = rank-mean(BINO8, FDG8, multi-pivot CLC) 0.856 vs BINO8 0.817: +0.0389, CI [0.024, 0.052], > TEACH → NO-GO by 0.001.
- Q: the surprise-tail statistic QT alone = 0.813 macro (≈ BINO8 0.817) with ONE model; but Q ensemble only 0.829
  (QT is correlated with FDG, both use the observer's own distribution).
- Each family (Binoculars-type, FDG-type, tail, translation) carries partly different information.

## R — four-family zero-shot ensemble (no selection, no weights learned)
R = equal mean of percentile ranks of BINO_8, FDG_8, QT, MPC (MPC = rank-mean of CLC eng/hin/fra, as pre-registered in P).
Computed locally from data/pq_rows.csv + data/h3_rows.csv.

## S — cross-model surprise tail (TB), new Kaggle scoring (paper11-s)
Observer Qwen3-8B-Base, performer Qwen3-8B (4-bit NF4, as before). Per token: m_t = Σ_v p_perf(v) log p_obs(v),
s_t = sqrt(Σ_v p_perf(v) log p_obs(v)² − m_t²), u_t = (log p_obs(x_t) − m_t)/s_t. TB = mean of the lowest 20% of u_t
(higher = AI). This is the Binoculars idea (performer as reference) applied to the tail, which QT showed is informative.
Primary: S = rank-mean(BINO_8, FDG_8, TB). TB alone also reported.

Protocol for both: G2 (611 + 611), per generator (≥ 15 AI) AUROC vs all humans, macro, bootstrap 2,000 over generators.
Literature baselines: LL_8, FDG_8, BINO_8, LRANK_8, CLC_eng. GO: macro ≥ best + 0.04 AND CI of gain > 0 AND > TEACH (0.849).
Honesty note: G2 has now been used for several tests; any GO must be re-confirmed on a fresh fair set (BanglaAiDetect /
new data) before a paper claim.
