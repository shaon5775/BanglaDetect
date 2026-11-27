# Paper 11 — results 27 Nov 2026 (H3+I, L+M, N+O all NO-GO; P+Q running)
| Pair | Best number | Bar | Verdict |
|---|---|---|---|
| H3 (resid. LR 8B+1.7B, LOGO on G2) | 0.838 vs RAW 0.822 (+0.016) | +0.04 | NO-GO |
| I (H3 + CLC) | 0.855 (+0.033, CI [0.013, 0.051]) | +0.04 | NO-GO (closest) |
| Char n-gram LR on G2 (baseline check) | **0.965** | — | supervised in-source is solved by char models |
| L cross-source benchmark | source CHAR 0.903 | ≤ 0.85 | NO-GO |
| M teacher→char student | 0.928 vs 0.903 (+0.025, CI [−0.004, 0.056]) | +0.04 | NO-GO (A→B +0.112!) |
| N stronger teacher + self-training on G2 | 0.862 vs TEACH 0.849 | +0.04 | NO-GO |
| O co-training on G2 | 0.843 | +0.04 | NO-GO |
Summaries: h3i_summary.json, lm_transfer_summary.json, no_adapt_summary.json.
Key facts for the paper: (1) G2 = fair hard frontier test; (2) label-free zero-shot ensemble BINO8+FDG8+CLC = 0.849 vs
best single BINO8 0.817; (3) supervised char models reach 0.965 in-source, 0.90 cross-source; (4) teacher→student
adaptation gives +0.11 when the teacher is strong (open-model target).
