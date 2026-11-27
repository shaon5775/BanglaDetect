# Paper 11 — WLD pilot: word-level scoring for zero-shot AI-text detection in Bangla — PRE-REGISTERED 24 Nov 2026

## Idea
Zero-shot detectors (log-likelihood, Fast-DetectGPT, Binoculars) average scores over TOKENS. In Bangla a word is 6–8
tokens in Qwen3 (SCREEN_ROUND5), and the later fragments of a word are almost always predictable for BOTH human and AI
text, so they add noise and dilute the signal. WLD = compute the same detector statistics with each WORD weighted
equally (mean of per-token values inside a word, then mean over words). Training-free, any detector.

## Data (built inside the notebook; no download beyond public Wikipedia)
Bangla Wikipedia (wikimedia/wikipedia 20231101.bn), skip first 3,000 articles; take paragraphs with ≥ 80 words.
Prefix = first 30 words. HUMAN = the next 60 words of the article. AI = 60-word continuation of the same prefix generated
by Qwen2.5-7B-Instruct (4-bit) prompted in Bangla to continue the text (temperature 0.7, top-p 0.95), cut to 60 words.
400 pairs: DEV 100 (used only to pick nothing — no tuning; reported), TEST 300. English control: same pipeline on English
Wikipedia, 300 pairs (harm check).

## Scoring models (different family from the generator)
Observer = Qwen/Qwen3-1.7B-Base, performer = Qwen/Qwen3-1.7B (Binoculars pair); Fast-DetectGPT uses the observer
(analytic sampling discrepancy). Only the 60 continuation words are scored, conditioned on the prefix.

## Detectors (token-level = standard; word-level = WLD)
LL (mean log-likelihood), FDG (Fast-DetectGPT analytic criterion), BINO (Binoculars). Each in TOKEN and WORD form.
Plus the strongest published multilingual fix as a rival: LUM (Luminol-style: likelihood of shuffled words vs original,
token-level), as described in arXiv 2604.25860 (our re-implementation).

## Metric and GO rule
AUROC (AI = positive) on Bangla TEST. GO if all hold:
1. Best WORD-level detector AUROC ≥ best TOKEN-level-or-LUM AUROC + 0.05.
2. Paired bootstrap (2,000 resamples of pairs) 95% CI of that AUROC gain > 0.
3. English: WORD form of the same detector is not worse than its TOKEN form by more than 0.02 AUROC.
If NO-GO: log lessons, continue (standing order). Rules fixed now.
