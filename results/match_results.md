# Paper 11 — E + F results (paper11-match v4, 26 Nov 2026) — NO-GO
Kaggle shaon5775/paper11-match Version 4, about 3.6 h, finished OK. Rules: prereg_MATCH_PMCT.md (+ deviation notes).
Kept pairs: Qwen2.5-7B 489/500, Llama-3.1-8B 361/384 (70-min budget hit at 384), Gemma-2-9B 178/500 (OOM halving at
batch 32 made it slow, and many outputs failed the ≥80-word / ≥85% Bengali filter). Human 500.

## Zero-shot on matched data (all pairs, Qwen3-1.7B scorer) — open 7–9B models are EASY to detect
Llama: LL 0.957, FDG 0.986, BINO 0.981 · Qwen: LL 0.834, FDG 0.961, BINO 0.914 · Gemma: lower (see log).

## Pre-registered analysis (pmct.py; 300 train / 200 test prefixes; leave-one-generator-out)
| held-out | PMCT | POOLED | CHAR-masked | CHAR-unmasked | FDG |
|---|---|---|---|---|---|
| Llama-3.1-8B | 0.987 | 0.993 | 0.910 | 0.910 | 0.977 |
| Qwen2.5-7B | 0.934 | 0.965 | 0.954 | 0.958 | 0.954 |
| Gemma-2-9B | 0.897 | 0.901 | 0.869 | 0.870 | 0.838 |
| **macro** | **0.939** | **0.953** | 0.911 | 0.913 | 0.923 |

- F (PMCT): gain vs best baseline (POOLED) −0.014, CI [−0.023, −0.005] → **NO-GO** (the pairing made it slightly WORSE).
- E check: unmasked char macro 0.913 > 0.90 → formally "SHORTCUT-REMAINS". But here no genre shortcut exists (same
  prefix, same genre); the char signal is real open-model style. So the benchmark is valid, just EASY.

## Lessons
1. Open 7–9B models writing Bangla are easy to catch (FDG 0.92 macro). The hard problem is FRONTIER models (Gemini 3
   Flash, DeepSeek-V3.2, Grok), where FDG is 0.58–0.78. Any method must be tested on frontier text.
2. Pairing by prefix does not help a supervised detector; plain pooled logistic regression is already the best here.
3. When baselines are at 0.92–0.95, a +0.04 gain is close to impossible. Pick settings with headroom.
4. Mendeley frontier text is genre-confounded, so a hard AND fair test needs genre control → next pair (G + H).
