# Paper 11 — pair N + O (label-free adaptation to the fair frontier set) — PRE-REGISTERED 27 Nov 2026, before running
Owner order: on failure, two new ideas, continue without asking.

## Lessons used (L + M, 27 Nov, lm_transfer_summary.json)
- M (zero-shot teacher → char student on the unlabelled target) beat source CHAR by +0.112 when the teacher was good
  (open-model target, teacher 0.95) but only +0.009 when the teacher was weak (frontier target, teacher 0.72).
  Overall +0.025, CI [−0.004, 0.056] → NO-GO. Teacher quality is the lever.
- Target A (Mendeley, all clean) is genre-confounded, so B→A numbers are not trustworthy. Use the fair G2 set.
- Stronger teacher signals exist on G2: BINO-8B 0.80, FDG-8B 0.78, CLC 0.64 (CLC adds information: I vs H3 +0.017).

## Setting
Source S = match_rows.csv (500 human, 1,028 open-model AI; 1.7B features). Target T = G2 (data/h3_rows.csv, 611 + 611,
frontier, genre-matched), with 8B, 1.7B and CLC features. NO target labels are used by any method.
Test unit = each G2 generator with ≥ 15 AI texts (all G2 humans vs that generator). Macro over generators; bootstrap
2,000 over generators.
Baselines: CHAR_src (char_wb 1–4 TF-IDF + LR trained on S), LIK_src (LR on the five 1.7B features trained on S),
zero-shot FDG-8B, BINO-8B, and TEACH (below).
Teacher TEACH = mean percentile rank of BINO_8, FDG_8 and CLC (higher = AI).

## N — stronger teacher + two-round self-training
Round 1: pseudo-labels = top 30% / bottom 30% of TEACH; char student, 5-fold cross-fitted → s1;
c1 = mean(rank s1, TEACH, rank CHAR_src). Round 2: pseudo-labels from c1 (same 30/30); student s2 →
N = mean(rank s2, TEACH, rank CHAR_src).

## O — two-view co-training
View 1 = char TF-IDF LR; view 2 = LR on the 11 standardised features (F10 + CLC). Seed pool = top/bottom 15% of TEACH.
Three rounds: each view is trained on the pool (5-fold cross-fitted scores) and adds its most confident unlabelled
texts (top 5% and bottom 5% of all texts) to the pool with its labels. O = mean rank of (final view 1, final view 2, TEACH).

GO (each): macro AUROC ≥ best baseline + 0.04 AND the CI of the gain > 0.
If GO → full study (more sources; ablations: teacher parts, rounds; paraphrase robustness; in-domain supervised ceiling
CHAR = 0.965 reported honestly as the "with labels" upper bound).
