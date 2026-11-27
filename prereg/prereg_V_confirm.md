# Paper 11 — V: confirmation of the label-free multi-family detector on a SECOND fair set — PRE-REGISTERED 27 Nov 2026, before scoring
Owner (27 Nov): "Yes, go ahead" with the reframed paper (fair Bangla benchmark + label-free multi-family detector, target ACM TALLIP).

## Why
P (0.856) and R (0.855) beat Binoculars-8B (0.817) on G2 with CI > 0, but G2 was reused ~15 times. A paper claim needs a
second, untouched, genre-fair set. The open-model set (data/match_rows.csv) has never been scored with the 8B pipeline
or with QT / multi-pivot CLC: 500 human Bangla texts + 1,028 continuations of the SAME human prefixes (same genre) by
Qwen2.5-7B (489), Llama-3.1-8B (361), Gemma-2-9B (178). Fair by construction (prefix-matched).

## Scoring (Kaggle job paper11-v, T4 x2; texts embedded; nothing tuned)
Identical settings to G2: Qwen3-8B-Base observer + Qwen3-8B performer (4-bit NF4), max 1,024 tokens → LL_8, FDG_8, BINO_8,
LRANK_8, QT (lowest 20% of per-token z). NLLB-600M round trips ben→{eng, hin, fra}→ben (beam 4, max 256), chrF → CLC_eng/hin/fra.

## Methods (fixed before seeing any score)
- Literature baselines: LL_8, FDG_8, BINO_8, LRANK_8, CLC_eng.
- P = rank-mean(BINO_8, FDG_8, MPC), MPC = rank-mean(CLC_eng, CLC_hin, CLC_fra). **Primary.**
- R = rank-mean(BINO_8, FDG_8, QT, MPC). Secondary.

## Evaluation
Per generator: AUROC of all 500 humans vs that generator's AI texts; macro over the 3 generators.
With only 3 generators, the CI is a bootstrap over TEXTS (2,000 resamples, humans and each generator's AI resampled
separately, seed 0) of macro(P) − macro(best baseline), best baseline chosen on this set.
## Decision (paper-level, not the internal +0.04 gate)
- CONFIRMED if gain > 0 and CI lower bound > 0.
- CEILING case: if the best baseline macro ≥ 0.95, also report non-inferiority: CONFIRMED-NI if CI lower bound > −0.01.
- Otherwise NOT CONFIRMED → the paper reports the method as G2-only evidence, honestly, and leans on the benchmark contribution.
Results are reported whatever they are.
