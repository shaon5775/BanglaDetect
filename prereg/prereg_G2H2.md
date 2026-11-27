# Paper 11 — G2 + H2 — PRE-REGISTERED 26 Nov 2026 (after G/H NO-GO, before computing)
Lesson from G/H: genre control works (genre-only AUROC 0.94 → 0.46 after matching) and the task stays hard (best
zero-shot 0.79), but only 225 pairs (< 300); H gained +0.026 with CI crossing 0 (n too small).
Change: use ALL 5,281 clean Mendeley texts that have Qwen3-1.7B features (map_scores.csv, clean == True), 5 features
(LL, FDG, BINO, LRANK, LUM, 1.7B only). Everything else is identical to prereg_GH_pair.md: genre features, cross-fitted
propensity, caliper 0.2 SD, matching without replacement, LOGO with ≥ 15 AI per generator, 25% humans held out.
GO (G2): ≥ 300 pairs AND genre-only AUROC on the matched set ≤ 0.65 AND best zero-shot ≤ 0.85.
GO (H2): residualised LR macro ≥ best baseline (FDG-1.7B or raw LR) + 0.04 AND bootstrap CI over generators > 0.
If H2 = GO → rescore the matched set with Qwen3-8B on Kaggle for confirmation, then other datasets.
