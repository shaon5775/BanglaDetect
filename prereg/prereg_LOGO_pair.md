# Paper 11 — next pair: supervised cross-generator (LOGO) — PRE-REGISTERED 25 Nov 2026 (before computing)

## Lesson from HREF + SGAP (both NO-GO)
Unsupervised fusions dilute the strongest signal (8B Fast-DetectGPT, 0.775). The pre-registered MAP-8B gate said
LIKELIHOOD-WEAK → move to supervised / cross-generator methods. SGAP sign was opposite of the hypothesis: AI text gains
MORE log-prob from 1.7B→8B (0.178 vs 0.147 nats/token) — logged as a finding, not used to tune.

## Protocol (both ideas, same splits) — Leave-One-Generator-Out (LOGO)
Data: the 1,600 MAP-8B texts (800 human, 800 AI, 14 generators with ≥ 20 texts; smaller generators stay in training only).
For each generator g (≥ 20 texts): test = all AI of g + 25% of humans (random, seed = index of g);
train = remaining humans + AI of all other generators. Model = logistic regression (C = 1, standardised features,
class-balanced). Metric = AUROC per held-out generator; macro mean over generators.
Zero-shot reference = FDG-8B on exactly the same test sets.

- Idea C — SUP-LF: features = 10 likelihood statistics (LL, FDG, BINO, LRANK, LUM from Qwen3-8B and Qwen3-1.7B).
  Two-sided by design (the classifier can learn inverted polarity).
- Idea D — CHAR: character 1–4-gram TF-IDF (max 50k features, sublinear tf) — stylometric signal, no LM.

GO (per idea): macro LOGO AUROC ≥ FDG-8B macro + 0.05, AND the 95% bootstrap CI (2,000 resamples over generators)
of the paired per-generator difference > 0. If one passes → go deep (fusion C+D, bigger data, other datasets,
recent-paper baselines such as fine-tuned BanglaBERT/XLM-R). If both fail → lessons, next pair.
