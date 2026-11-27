# Paper 11 — next pair G + H — PRE-REGISTERED 26 Nov 2026 (before computing). Owner order 26 Nov: "if it fails, go for
two new ideas and continue".

## Lesson used
E+F: open models are easy (FDG 0.92); frontier models are hard (FDG-8B 0.58–0.78) but the frontier data (Mendeley) is
genre-confounded (human news vs AI essays). We need a hard AND genre-fair test, and a method that works there.

Data: the 1,600 MAP-8B texts (800 human, 800 frontier AI, 14 generators), with Qwen3-8B and Qwen3-1.7B features.
GENRE features g(x) (surface only, no LM): rate of digits (Bengali + ASCII), brackets, em/en dash, quote marks, commas,
question marks; first-person pronoun rate (আমি, আমরা, আমাদের, আমার); reporting-verb rate (বলেন, জানান, করেছেন, তিনি);
mean word length; type-token ratio.

## G — genre-matched frontier test (evaluation idea)
Propensity model: logistic regression human-vs-AI on g(x) only (5-fold cross-fitted). Match each AI text to its nearest
unused human text on the logit propensity (caliper 0.2 SD, without replacement). On the matched set report AUROC of all
zero-shot detectors (8B and 1.7B) and of the genre-only model.
GO (G): the matched set keeps ≥ 300 pairs AND the genre-only model AUROC on it is ≤ 0.65 (genre controlled) AND the
best zero-shot AUROC on it is ≤ 0.85 (still hard = headroom for a method). If GO → this becomes the paper's fair benchmark.

## H — genre-residualised detector (method idea)
For each likelihood feature f (10 features, 8B + 1.7B): fit f ~ g(x) by linear regression on HUMAN TRAINING texts only;
use the residual r_f = f − f̂(g). Detector = logistic regression on the residuals, evaluated leave-one-generator-out
(same protocol as prereg_LOGO_pair.md: 25% humans held out per fold) on the G-matched set.
Baselines on the same folds: FDG-8B zero-shot; logistic regression on raw (unresidualised) features.
GO (H): macro AUROC ≥ best baseline + 0.04 AND bootstrap 95% CI (2,000, over generators) of the gain > 0.
