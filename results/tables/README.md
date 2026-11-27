# Paper 11 tables (made by ablate.py on 27 Nov 2026 from saved G2 scores; no new compute)
- g2_all_methods.csv: macro AUROC (8 generators with >= 15 AI texts vs all 611 humans), pooled AUROC, gain vs Binoculars-8B,
  bootstrap CI (2,000 over generators, seed 0), wins (out of 8), worst generator.
- g2_per_generator.csv, g2_spearman.csv (detector score correlations), g2_meta.json (length checks).
- Fusion convention used everywhere in the paper (same as pre-registered pq.py and v_eval.py): each detector -> percentile
  rank; MPC = mean of the three pivot ranks (NOT re-ranked); fused score = plain mean. P = 0.8561 (+0.0389, CI [0.024, 0.052]).
- Note: r_summary.json (27 Nov) re-ranked MPC inside R and reported 0.8553; under the paper convention R = 0.8536
  (+0.0365, CI [0.020, 0.052]). The paper uses the single convention.
