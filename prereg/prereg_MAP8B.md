# Paper 11 — MAP-8B: does a stronger scorer recover detection? — PRE-REGISTERED 25 Nov 2026
Lesson from TYP: small scorer (Qwen3-1.7B) carries too little information (oracle max 0.65).
Test: same detectors (LL, Fast-DetectGPT, Binoculars, log-rank, Luminol-style) with Qwen3-8B-Base observer +
Qwen3-8B performer (4-bit NF4, T4 x2), on a balanced cleaned subset of Mendeley tvtm9tkvdn: 800 human (seed 0) +
800 AI stratified by generator (proportional, ≥ 20 per generator where available), 80 words, glosses removed.
Gate (learning step, decides the next method family):
- If best AUROC (8B) ≥ 0.80 → scorer competence was the bottleneck → next methods use the 8B features.
- If best AUROC (8B) < 0.80 → likelihood-based zero-shot detection is weak for frontier Bangla regardless of scorer
  size → next methods move to representation-based or supervised/cross-generator signals.
Also reported: per-generator AUROC, polarity (share of generators with LL AUROC < 0.5), comparison with the 1.7B MAP
on the same texts.
