# Paper 11 — WLD pilot RESULT: NO-GO (24–25 Nov 2026)
Kaggle shaon5775/paper11-wld-pilot v1, GPU T4 x2, 74 min. Rules prereg_WLD_pilot.md (unchanged).
DEVIATION (reported honestly): the generator (Qwen2.5-7B-Instruct, 4-bit) often wrote < 60 words, so only 141/400 Bangla
and 125/300 English pairs were kept (pre-reg planned 400/300; no minimum was set). Tokens/word: Bangla 7.14, English 1.33.

AUROC (AI = positive):
| Detector | Bangla TOKEN | Bangla WORD | English TOKEN | English WORD |
|---|---|---|---|---|
| LL (mean log-lik.) | 0.968 | 0.967 | 0.892 | 0.926 |
| Fast-DetectGPT | 0.838 | 0.822 | 0.927 | 0.930 |
| Binoculars | 0.752 | 0.774 | 0.973 | 0.973 |
| Luminol-style shuffle | 0.820 | — | 0.948 | — |
Best WORD 0.967 vs best TOKEN/LUM 0.968, gain CI [−0.011, +0.008] → G1 ✗ G2 ✗ (G3 ✓) → **NO-GO**.

## Lessons
1. Word-level weighting does not change detection: fragmentation is NOT the bottleneck for zero-shot detectors.
2. Real gap seen: Binoculars (best on English, 0.973) collapses on Bangla (0.752); Fast-DetectGPT 0.927 → 0.838.
3. Caveat: plain LL looked strong in Bangla (0.968) because generator (Qwen2.5) and scorer (Qwen3) are the SAME FAMILY —
   self-generated data inflates likelihood detectors. Real tests must use public Bangla datasets with other generators
   (GPT, Gemini, Claude, Grok, DeepSeek) — owner instruction 25 Nov: use the latest papers' datasets for testing.
4. Generation with "continue ~80 words" prompts loses most items to short outputs; ask for longer text or cut at 40 words.
