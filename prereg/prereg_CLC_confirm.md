# Paper 11 — CLC CONFIRMATION — PRE-REGISTERED 25 Nov 2026 (after the pilot COMPLEMENT-GO; before any confirmation run)

## Method fixed from the pilot (no changes allowed)
CLC = chrF(original, NLLB-600M round trip ben→eng→ben, beam 4). FDG = Fast-DetectGPT analytic with Qwen3-1.7B-Base.
Deployable combination RT-FUSE: for a new text, p_CLC = share of REFERENCE human texts with CLC below its CLC;
p_FDG = same for FDG; score = (p_CLC + p_FDG) / 2. REFERENCE = the 500 pilot human texts (same seed-0 sample, recomputed).

## Held-out test set (never used in the pilot)
Mendeley tvtm9tkvdn cleaned 80-word texts EXCLUDING all 1,000 pilot texts: 1,500 human (seed 1) + 1,500 AI (seed 1,
stratified by generator, proportional, ≥ 15 per generator where available).

## GO rule (confirmation)
1. RT-FUSE AUROC ≥ best single baseline (LL, FDG, BINO, LRANK, LUM, CLC) + 0.04 on the held-out set.
2. Bootstrap (2,000) 95% CI of that gain > 0.
3. RT-FUSE ≥ FDG on at least 60% of generators with ≥ 30 held-out texts.
If GO → full study: other datasets (self-generated sets with new generators; BanglaAiDetect on 30 Dec 2026; IEEE
DataPort set via owner), ablations (MT size 600M vs 1.3B, pivot language, chrF vs embedding similarity, text length),
robustness (paraphrase attack), compute cost. If NO-GO → lessons, next idea.
