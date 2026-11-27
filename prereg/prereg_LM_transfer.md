# Paper 11 — pair L + M (cross-source transfer) — PRE-REGISTERED 27 Nov 2026, before any cross-source number
Owner order (26 Nov): "if it fails, then again, you have to go for two new idea and to continue".

## Lessons used (from H3 + I, 27 Nov)
- H3 +0.016 and I +0.033 over RAW on G2: both NO-GO, but CLC (translation) adds real signal (I vs H3 +0.017, CI > 0).
- Baseline check run after H3/I (not a method test): a character n-gram TF-IDF + LR classifier gets macro LOGO
  AUROC 0.965 on G2. In-source, supervised char models beat all likelihood methods (0.82–0.86). A likelihood method
  can only matter where char models break: a NEW SOURCE (different humans, different generators).

## Data (local, already scored with Qwen3-1.7B: LL, FDG, BINO, LRANK, LUM)
- Source A = Mendeley tvtm9tkvdn, map_scores.csv clean == True (humans ittefaq + wiki; frontier AI).
- Source B = match_rows.csv (500 human news continuations; Qwen2.5-7B / Llama-3.1-8B / Gemma-2-9B continuations).
Directions: train on A → test on B, and train on B → test on A. Test unit = one target generator with ≥ 15 AI texts
(AUROC: all target humans vs that generator's AI texts). Overall macro = mean over all test generators of both
directions; the per-direction macro is also reported.

## Baselines (all trained on the source only, unless zero-shot)
CHAR (char_wb 1–4 TF-IDF, min_df 2, sublinear, max 200k features, LR C = 1, class-balanced); LIK (LR on 5
standardised 1.7B features); zero-shot FDG and BINO (higher = AI).

## L — cross-source benchmark (evaluation idea)
GO (L): source-trained CHAR overall macro AUROC ≤ 0.85 (char models break across sources = headroom) AND
best baseline overall macro ≤ 0.90.

## M — zero-shot-teacher adaptation (method idea; uses NO target labels)
1. Teacher on the target set: T = mean of the percentile ranks of FDG and BINO.
2. Pseudo-labels: top 30% of T = AI, bottom 30% = human.
3. Student: the same CHAR model trained on the pseudo-labelled target texts with 5-fold cross-fitting (each target
   text is scored by a student that never saw it).
4. M score = mean of the percentile ranks of student, teacher and source-trained CHAR.
GO (M): overall macro AUROC ≥ best baseline + 0.04 AND bootstrap 95% CI (2,000, over test generators) of the gain > 0
AND the gain > 0 in both directions.
If M is GO → full study (more sources: BanglaAiDetect, self-generated; teacher variants; paraphrase robustness).
