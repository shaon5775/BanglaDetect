# Paper 11 — CLC pilot RESULT: COMPLEMENT-GO (25 Nov 2026) — first pass in Paper 11
Kaggle shaon5775/paper11-clc-pilot v2 (v1 stuck in queue, cancelled), GPU T4 x2, 31 min. Rules prereg_CLC_pilot.md.
Sample: 500 human + 500 AI (16 generators, stratified), cleaned 80-word Mendeley texts.
AUROC: LL 0.557 · FDG 0.662 · BINO 0.651 · LRANK 0.546 · LUM 0.560 · **CLC 0.661** · **COMBO (rank-mean CLC+FDG) 0.717**.
Primary (CLC ≥ best + 0.05): ✗ — CLC−FDG CI [−0.048, +0.046]. Secondary COMBO ≥ best + 0.05 with CI > 0: ✓
(COMBO−FDG = +0.055, CI [+0.031, +0.082]) → **COMPLEMENT-GO**.
Per generator CLC vs best baseline: Gemini 1.5 Flash 0.803 vs 0.639; chatgpt 5.2 0.774 vs 0.723; DeepSeek-V3.2 0.603 vs
0.567; Gemini 3.1 Pro 0.597 vs 0.575; Gemini 3 Flash 0.491 vs 0.623; Grok-4 Fast 0.469 vs 0.772.
Mean chrF(original, round trip): human 36.0, AI 42.6 (AI survives the round trip better, as hypothesised).
## Meaning
CLC is a signal independent of LLM likelihood (comes from an MT model) and is strong exactly where likelihood fails →
the combination is the method candidate. Next: pre-registered confirmation on held-out Mendeley texts with a
deployable combination (percentiles against a human reference set) — prereg_CLC_confirm.md.
