# Paper 11 — W (paraphrase attack) + X (fine-tuned transformer baselines) — PRE-REGISTERED 27 Nov 2026, before any run
Owner (27 Nov): "yes, go with JIIS and run improvements". Both are robustness and baseline checks that reviewers will ask
for. They are not new-method tests, and every result goes into the paper whatever it shows.

## W — paraphrase attack on G2 (Kaggle paper11-w, T4 x2)
- Input: the 611 G2 AI texts. Paraphraser: unsloth/Meta-Llama-3.1-8B-Instruct, 4-bit NF4 (chosen over Gemma-2, which is unstable in fp16 on T4, before any run). It is not a G2 generator and is
  not the scorer family.
- Prompt: "Rewrite the following Bangla text in Bangla, in your own words. Keep the meaning but change the wording and
  sentence structure. Output only the rewritten Bangla text." Chat template; sampling T = 0.7, top-p 0.95, seed 0,
  max 512 new tokens.
- Keep a paraphrase only if it has ≥ 85% Bengali letters among its letters and ≥ 40 words. Keep its first 80 words. The
  drop count is reported.
- Re-score the kept paraphrases with exactly the G2 pipeline: Qwen3-8B-Base observer + Qwen3-8B performer, 4-bit;
  LL_8, FDG_8, BINO_8, LRANK_8, QT; NLLB-600M round trips eng/hin/fra → CLC. Human texts keep their existing G2 scores
  (same code, same models).
- Analysis (local, w_eval.py): per generator with ≥ 15 kept paraphrases, AUROC of all 611 humans vs that generator's
  paraphrased AI. Macro over generators. P and MPC are recomputed with ranks over the humans + paraphrased-AI collection
  (same convention as tables/README.md). Bootstrap 2,000 over generators, seed 0.
- Reported:
  - (a) each detector's macro on original vs paraphrased AI (the same kept items, so the comparison is paired);
  - (b) gain of P over Binoculars-8B under attack, with its CI.
- Pre-stated reading:
  - "P keeps its advantage under paraphrase" only if the gain > 0 AND the CI lower bound > 0.
  - Otherwise the paper reports that the advantage does not survive paraphrase, as a limitation.

## X — fine-tuned transformer baselines (Kaggle paper11-x, T4 x2)
- Models: csebuetnlp/banglabert and FacebookAI/xlm-roberta-base. Sequence classification; lr 2e-5, batch 16,
  3 epochs, max 256 tokens, weight decay 0.01, seed 0; no early stopping; no tuning on test data.
- X1, in-source LOGO on G2. Splits are identical to h3i.py:
  - for generator g (≥ 15 AI, sorted, index gi), test = all AI of g + a 25% human sample (random_state = gi);
  - train = all other texts except generator g and the test humans.
  - Also on the same folds: char_wb 1–4 TF-IDF + LR (C = 1, balanced), BINO_8 and P.
  - Metric: macro AUROC over the 8 folds.
- X2, cross-source: train on the open-model set (match_rows.csv: 500 human + 1,028 AI), test on all of G2.
  - Per G2 generator: AUROC of all 611 humans vs that generator.
  - Compared with char trained the same way (0.789 in no_adapt), BINO_8 0.817 and P 0.856.
- Pre-stated reading: no pass/fail. Expected: fine-tuned models ≈ char in-source (≥ 0.9) but weaker cross-source. If a
  fine-tuned model beats P cross-source, the paper says so plainly and changes the practical guidance.

## TPR at low FPR (local, tpr.py)
For every detector on G2 (and V, W when ready): TPR at FPR = 1% and 5%, threshold set on all humans of that set,
per generator, then macro.

## W2 — length-matched correction (added 27 Nov 2026 ~16:20 IST, AFTER seeing W results — post-hoc, reported as such)
Problem found: all G2 human texts are exactly 80 words; the Llama paraphrases are 49–80 words (mean 63). Word count alone
gives AUROC 0.998, and NLLB truncates inputs at 256 tokens, so the round-trip chrF is length-sensitive. W's round-trip and P
results are therefore confounded by length and will NOT be reported as they are.
Fix: give each human text the word count of a paraphrase (paraphrase lengths randomly permuted, seed 0, assigned to
humans), truncate the human text to that many words, and re-score the truncated humans with the identical pipeline
(Kaggle paper11-w2). Re-run w_eval with these humans. Reading rule unchanged (P keeps advantage only if gain > 0 and CI > 0).
Both the confounded and the length-matched numbers go into the test log; the paper reports the length-matched ones and
says why.
