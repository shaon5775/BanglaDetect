# Paper 11 — pair T + U (label-free fusion on G2) — PRE-REGISTERED 27 Nov 2026, before computing
Owner order: on failure, two new ideas, continue without asking.

## Lessons used (S, s_summary.json; P/Q/R)
- S (rank-mean BINO8, FDG8, TB) 0.841, +0.023 → NO-GO; cross-model tail TB 0.792 < single-model tail QT 0.813.
- Every EQUAL-WEIGHT ensemble plateaus at +0.033–0.039 over BINO-8B. Detectors disagree by generator (Gemini 3 Flash:
  FDG 0.82 vs BINO 0.70). Equal weights waste the good detectors; topic may add noise to all likelihood scores.

## Pool (all zero-shot, higher = AI, already computed on G2): BINO_8, FDG_8, LL_8, LRANK_8, QT, TB, CLC_eng, CLC_hin, CLC_fra.

## T — spectral meta-learner fusion (label-free weights; Parisi et al. 2014 idea, new for AI-text detection)
Binarise each detector at its median (±1). The off-diagonal of their covariance matrix is ~rank-1, with the leading
eigenvector v_i ∝ (2·balanced accuracy − 1). Estimate v by a rank-1 fit of the off-diagonal (iterate: fill the diagonal
with the current rank-1 values, take the leading eigenvector, 50 iterations); flip the sign so that sum(v) > 0.
T = Σ_i v_i · z_i, where z_i = the standardised percentile rank of detector i. Fit on the whole unlabelled G2 set.

## U — topic-neighbour normalisation
Word TF-IDF (unigrams, min_df 2), cosine; for every text its k = 20 nearest other texts. For each detector d in
{BINO_8, FDG_8, QT, MPC}: d̃ = rank(d) − mean rank(d) over the 20 neighbours. U = rank-mean of the four d̃
(directly comparable with R = 0.855).

Protocol: per generator (≥ 15 AI) AUROC vs all G2 humans; macro; bootstrap 2,000 over generators. Literature baselines:
LL_8, FDG_8, BINO_8, LRANK_8, CLC_eng. GO: macro ≥ best + 0.04 AND CI of gain > 0 AND macro > TEACH (0.849).
Any GO must then be confirmed on a fresh fair set before a paper claim (G2 has been reused many times).
