# Paper 11 — TYP pilot: two-sided typicality detection for Bangla AI text — PRE-REGISTERED 25 Nov 2026
(written after seeing the MAP results; rules fixed before computing any TYP score)

## Idea
MAP showed polarity inversion: some generators' Bangla is MORE likely than human text, others LESS likely. A detector
should flag text that is ATYPICAL for human Bangla in EITHER direction. TYP = one-class detector: fit the distribution of
detector features on HUMAN text only (no AI labels), score a new text by its distance from that distribution.
Features per text (already computed in MAP): LL, FDG, BINO, LRANK, LUM (5-d). TYP = Mahalanobis distance to the human
mean with Ledoit-Wolf shrinkage covariance (sklearn). TYP1 (ablation) = |z| of LL alone.

## Data / protocol (offline on map_scores.csv, cleaned rows only — light CPU job)
Human texts split once at random (seed 0) into REFERENCE 50% (fit only) and TEST 50%. TEST = test humans + ALL AI texts.
All detectors are scored on the same TEST set. Baselines: LL, FDG, BINO, LRANK, LUM used one-sided in their standard
direction (higher = AI for LL/FDG/BINO/LRANK/LUM as defined in the MAP code). Also reported (not a rival, uses labels):
oracle sign-flip max(AUROC, 1−AUROC) per baseline.
Same with a second split by SOURCE (reference = Wikipedia humans only, test humans = Ittefaq news) to show domain robustness (reported).

## GO rule
1. TYP AUROC ≥ best one-sided baseline AUROC + 0.05 on TEST.
2. Bootstrap (2,000 resamples of TEST texts) 95% CI of the gain > 0.
3. TYP beats the best baseline on at least 6 of the 10 generators.
If GO → confirmation on a NEW human reference + new data (BanglaAiDetect when released, IEEE set via owner, self-generated
sets) before writing. If NO-GO → lessons, next idea (standing order).
