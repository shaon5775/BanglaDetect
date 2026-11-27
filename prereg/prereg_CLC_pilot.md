# Paper 11 — CLC pilot: cross-lingual round-trip consistency for zero-shot Bangla AI-text detection — PRE-REGISTERED 25 Nov 2026

## Idea (NEXT_METHODS_detect.md, N3)
AI text uses more "canonical" wording, so a machine round trip Bangla → English → Bangla should change it LESS than
human text. Score = similarity(original, round-trip). Zero-shot: no labels, no training; uses a free MT model, so it does
not depend on how well a small LLM knows Bangla (the reason Binoculars collapsed in WLD).
Closest prior work: RAIDAR-style LLM rewriting, back-translation to spot machine-TRANSLATED text (1910.06558),
back-translation as an attack (ESPERANTO 2409.14285), trained MT-representation classifier (TACL 2026). Not found:
round-trip MT similarity as a zero-shot AI-text detector for a low-resource language.

## Data
Mendeley tvtm9tkvdn (CC BY 4.0) cleaned exactly as in prereg_MAP_detect.md (bracketed Latin glosses removed, first 80
words, texts < 80 words dropped). Sample (seed 0): 500 human (news/Wikipedia in their natural proportion) + 500 AI
(stratified by generator, proportional, at least 20 per generator where available).

## Methods in the same run
CLC: facebook/nllb-200-distilled-600M, ben_Beng → eng_Latn → ben_Beng, beam 4, max 256 tokens; score = chrF
(sacrebleu, default) between original and round trip. Higher = AI.
Baselines (Qwen3-1.7B-Base observer + Qwen3-1.7B performer, as in MAP): LL, Fast-DetectGPT, Binoculars, LRANK,
Luminol-style shuffle.
COMBO: mean of rank-normalised CLC and the best baseline (reported; secondary gate).

## GO rules (AUROC, AI = positive)
Primary GO: CLC ≥ best baseline + 0.05 AND paired bootstrap (2,000, resample texts) 95% CI of the gain > 0 AND, for every
generator with ≥ 30 sampled texts, CLC ≥ best baseline − 0.03.
Secondary "COMPLEMENT GO" (only if primary fails): COMBO ≥ best baseline + 0.05 with CI > 0.
Otherwise NO-GO → lessons, next idea (standing order). Rules fixed now.
