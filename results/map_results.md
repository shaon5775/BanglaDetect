# Paper 11 — detector MAP RESULT (25 Nov 2026): GAP REAL
Kaggle shaon5775/paper11-detect-map v2 (v1 stuck in queue, cancelled), GPU T4 x2, 2 h 22 min. Rules prereg_MAP_detect.md.
Mendeley tvtm9tkvdn, first 80 words; cleaned (bracketed Latin glosses removed): 3,000 human / 2,281 AI.
Scorers Qwen3-1.7B-Base + Qwen3-1.7B.

## Overall AUROC (cleaned; raw nearly identical)
LL 0.496 · Fast-DetectGPT 0.647 · Binoculars 0.603 · log-rank 0.492 · Luminol-style 0.535 → best 0.647 (< 0.90).

## Per generator (cleaned) — best detector < 0.85 for 9 of 10
| Generator (n) | LL | FDG | BINO | LRANK | LUM |
|---|---|---|---|---|---|
| Gemini 3 Flash (785) | 0.270 | 0.592 | 0.461 | 0.270 | 0.437 |
| DeepSeek-V3.2 (308) | 0.372 | 0.574 | 0.463 | 0.392 | 0.586 |
| Grok-4 Fast (164) | 0.358 | 0.808 | 0.648 | 0.352 | 0.479 |
| Gemini 3.1 Pro (140) | 0.406 | 0.584 | 0.584 | 0.399 | 0.405 |
| chatgpt 5.2 (145) | 0.686 | 0.728 | 0.681 | 0.669 | 0.631 |
| Gemini 1.5 Flash (179) | 0.766 | 0.610 | 0.802 | 0.742 | 0.514 |
| GPT-5 Mini (93) | 0.677 | 0.567 | 0.605 | 0.656 | 0.662 |
| Kimi K2.5 (100) | 0.784 | 0.798 | 0.714 | 0.769 | 0.298 |
| GLM 4.7 (60) | 0.770 | 0.797 | 0.812 | 0.764 | 0.820 |
| GPT-5.3 (125) | 0.982 | 0.760 | 0.967 | 0.980 | 0.904 |
Human source: news (Ittefaq) vs Wikipedia differ (LL 0.54 vs 0.40).

## Key finding: POLARITY INVERSION
For several frontier generators (Gemini 3 Flash, DeepSeek-V3.2, Grok-4, Gemini 3.1 Pro) AI Bangla text is LESS likely
under the scorer than human text (AUROC well below 0.5), while GPT-5.3 is far MORE likely (0.98). The basic zero-shot
assumption "AI text = low perplexity" flips by generator in Bangla → no one-sided threshold can work.
→ Next method: two-sided typicality (one-class, human-only reference) — prereg_TYP_pilot.md.
