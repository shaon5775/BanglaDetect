# Paper 11 — two parallel ideas HREF + SGAP — PRE-REGISTERED 25 Nov 2026 (written before any of these numbers were computed)

## Lessons that produced these ideas
- CLC confirmation NO-GO (gain +0.026 < 0.04, CI [+0.012, +0.041] > 0): CLC carries real but small extra signal; the fixed
  50/50 percentile fusion is weak; Gemini 3 Flash (579 of 1,500 AI texts) dominates and every signal fails on it.
- MAP-8B: Qwen3-8B FDG 0.775 vs 1.7B 0.647 — scorer size matters a lot, still < 0.80 (LIKELIHOOD-WEAK).
  Polarity inversion persists at 8B (LL < 0.5 on 4/14 generators). One-directional scores break on inverted generators.

## Idea A — HREF: human-reference one-class detector (polarity-free)
Fit mean and covariance of the feature vector on HUMAN reference texts only; score = Mahalanobis distance (AI = far
from the human cloud in ANY direction). Zero-shot with respect to AI (no AI text used to fit), handles polarity inversion.
- A1 (primary): features [LL, FDG, BINO, LRANK, LUM, CLC] (1.7B + NLLB), reference = 500 pilot humans, test = CLC
  held-out set (1,500 human + 1,500 AI). GO: AUROC ≥ best single + 0.04, bootstrap (2,000) CI of gain > 0, and
  HREF ≥ FDG on ≥ 60% of generators with ≥ 30 texts.
- A2 (secondary): 8B + 1.7B features (10 features) on the MAP-8B set: reference = 400 random humans (seed 2), test = the
  other 400 humans + 800 AI. Same rule against the best single (8B or 1.7B) on the same test texts.

## Idea B — SGAP: scale gain of likelihood (zero-shot, no fitting)
SGAP = mean token log-prob under Qwen3-8B-Base − under Qwen3-1.7B-Base (same tokenizer). Hypothesis fixed in advance:
human text gains MORE from the bigger model (idiosyncratic knowledge/phrasing) → AI score = −SGAP.
Data: the 1,600 MAP-8B texts (all have 1.7B scores in map_scores.csv).
- Primary: −SGAP AUROC ≥ best single (any 8B or 1.7B detector) + 0.04, CI > 0.
- Secondary (COMPLEMENT): rank-mean(−SGAP, FDG-8B) ≥ best single + 0.04 with CI > 0.

If either passes → go deep (multi-dataset). If both fail → lessons, two new ideas.
