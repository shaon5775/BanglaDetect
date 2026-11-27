# Paper 11 — TYP pilot RESULT: NO-GO (25 Nov 2026)
Offline on MAP scores (cleaned), rules prereg_TYP_pilot.md. Reference = random 50% of humans; test = other 1,500 humans + 2,281 AI.
AUROC: TYP (Mahalanobis, Ledoit-Wolf, 5 features) 0.612 · TYP1 (|z| LL) 0.590 · best one-sided FDG 0.650 · BINO 0.605 · LL 0.490.
TYP − FDG = −0.038, CI [−0.061, −0.014]; wins 5/16 generators → G1 ✗ G2 ✗ G3 ✗ → NO-GO.
Domain split (reference Wikipedia, test news): TYP 0.590 vs FDG 0.643 (worse).
## Lessons
1. Oracle sign-flip (uses labels) max is still 0.65 → the PROBLEM IS NOT DIRECTION, it is that a small scorer
   (Qwen3-1.7B) carries little information about frontier Bangla text. All likelihood features are weak.
2. Human Bangla itself is spread out (news vs Wikipedia differ: LL AUROC 0.54 vs 0.40), so "atypical = AI" also flags
   unusual human text.
3. Next: raise scorer competence first (stronger multilingual scorer, e.g. Qwen3-8B 4-bit on T4 x2) and re-map; then
   design methods on features that carry information (or move away from likelihood to representation-based signals).
