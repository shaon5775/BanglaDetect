# Paper 11 — H3 + I on the G2 fair test — PRE-REGISTERED 26 Nov 2026 (owner: "Yes, run both"; before any scoring)
Test set: paper11/data/g2_matched.csv: 611 genre-propensity-matched human/AI pairs (1,222 texts; frontier generators).
Kaggle run paper11-h3 scores every text with Qwen3-8B-Base (observer) + Qwen3-8B (performer), 4-bit NF4 (same code as
map8b.py): LL, FDG, BINO, LRANK, LUM. It also computes CLC (chrF of the NLLB-600M ben→eng→ben round trip, same as
clc_pilot.py). The 1.7B features come from map_scores.csv (joined by text).

Protocol: identical to prereg_GH_pair.md H: genre features g(x); residualise each feature on g(x) using HUMAN TRAINING
texts only; logistic regression (C = 1, standardised, class-balanced); LOGO over generators with ≥ 15 AI texts; 25% of
humans held out per fold (seed = fold index); bootstrap 2,000 over generators.

- H3: residualised LR on 10 features (8B + 1.7B).
- I: residualised LR on the 10 features + CLC (11 features). This is the translation signal plus genre cleaning.
Baselines (same folds): FDG-8B and BINO-8B zero-shot; raw (non-residualised) LR on the same 10 features.
GO (each idea): macro AUROC ≥ best baseline + 0.04 AND the CI of the gain > 0. I is also reported against H3.
If either is GO → full study: more datasets, ablations, BanglaBERT/XLM-R fine-tuned baseline, paraphrase robustness.
