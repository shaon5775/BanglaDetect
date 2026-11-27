# Paper 11 — pair P + Q (stronger zero-shot signals on the fair G2 set) — PRE-REGISTERED 27 Nov 2026, before scoring
Owner order: on failure, two new ideas, continue without asking.

## Lessons used (N + O, no_adapt_summary.json)
- Label-free on G2: the zero-shot ensemble TEACH = mean rank(BINO-8B, FDG-8B, CLC) = 0.849 macro, above BINO-8B 0.817
  (best single detector). Self-training (N) added only +0.013 (CI includes 0); co-training (O) hurt. Char students fail
  on Gemini 3 Flash (0.53–0.60). So the gains come from the ZERO-SHOT SIGNALS, and translation (CLC) adds new info.
- Supervised in-source char n-grams reach 0.965, so our claim must be the label-free / zero-shot setting.

## Data and protocol
G2 fair frontier set (data/g2_matched.csv, 611 + 611). Kaggle job paper11-pq (T4 x2), texts embedded.
Test unit = each generator with ≥ 15 AI texts (all G2 humans vs that generator); macro over generators; bootstrap 2,000
over generators. No labels are used by any method (pure zero-shot; fixed equal-weight rank averages).
Baselines (literature zero-shot): LL-8B, FDG-8B (Fast-DetectGPT), BINO-8B (Binoculars), LRANK-8B, and CLC-eng
(single round-trip consistency, RAIDAR-like). Also reported: TEACH (our earlier ensemble).

## P — multi-pivot round-trip consistency (MPC)
NLLB-600M round trips ben→X→ben for X ∈ {eng_Latn, hin_Deva, fra_Latn} (beam 4, max 256); chrF to the original.
MPC = mean rank of the three CLCs. P = mean rank(BINO-8B, FDG-8B, MPC).

## Q — surprise-tail statistic (QT)
Qwen3-8B-Base observer (4-bit NF4), per token z_t = (log p_t − μ_t)/σ_t (the Fast-DetectGPT token terms).
QT = mean of the lowest 20% of z_t (humans make rare, surprising word choices; AI text lacks a low tail; higher = AI).
Q = mean rank(BINO-8B, FDG-8B, QT).

GO (each of P, Q): macro AUROC ≥ best literature baseline + 0.04 AND bootstrap CI of that gain > 0 AND macro > TEACH.
If GO → full study (other sources, paraphrase attack, pivot/tail ablations, compute cost).
