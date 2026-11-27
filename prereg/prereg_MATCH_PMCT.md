# Paper 11 — E (genre-matched benchmark) + F (prefix-matched contrastive detector) — PRE-REGISTERED 25 Nov 2026
Owner said "Yes, start both" (25 Nov). Written before any generation or scoring.

## Why
Mendeley tvtm9tkvdn is genre-confounded (human = news, AI = essays; a char model gets 0.988 leave-one-generator-out
from digits / em-dash / reporting verbs). Detection claims need topic- and genre-matched human/AI pairs.

## Data (E) — built on Kaggle (T4 x2), paper11-match
- 500 human texts from Mendeley (Source = Human, seed 7), glosses removed; every text has ≥ 200 words.
- PREFIX = first 25 words. HUMAN continuation = words 26–105 (80 words).
- AI continuation: 3 open instruct generators, 4-bit NF4, sampling T = 0.7, top-p 0.95, each continues the SAME prefix
  ("continue this Bangla text in the same style"): G1 Qwen/Qwen2.5-7B-Instruct, G2 unsloth/Meta-Llama-3.1-8B-Instruct,
  G3 unsloth/gemma-2-9b-it. AI text = first 80 words of the continuation after cleaning (prefix echo / markdown removed).
  Pair kept only if the AI continuation has ≥ 80 words and ≥ 85% Bengali letters among letters; drops reported.
- Features per text from Qwen3-1.7B-Base (observer) + Qwen3-1.7B (performer): LL, FDG, BINO, LRANK, LUM, token log-prob
  quantiles (10/25/50/75/90), entropy mean/sd, top-1 share. (Caveat: Qwen scorer is same family as G1; reported per generator.)

## E check (benchmark validity, pre-registered expectation)
Char 1–4-gram TF-IDF logistic regression (unmasked), cross-generator (train other 2 generators, test held-out
generator), prefix-disjoint splits: if its macro AUROC ≤ 0.90 (vs 0.988 on Mendeley) → the matched design removes the
easy shortcut → benchmark VALID. Also reported: every zero-shot detector per generator on matched data.

## F method — PMCT (Prefix-Matched Contrastive Training)
Features f(x) = [standardised likelihood features (above)] ⊕ [char 1–4-gram TF-IDF on MASKED text: all digits → #,
dashes → -, all quote marks → "]. Training uses only DIFFERENCES within a prefix: f(AI) − f(human) → 1 and the negative
→ 0 (logistic regression, no intercept, C = 1), so anything the prefix/topic explains cancels out. Score = w·f(x) for a
single text (no pair needed at test time).
Baselines on identical features/splits: POOLED (same features, ordinary per-text logistic regression, class-balanced),
FDG zero-shot, CHAR-masked pooled.
Splits: prefixes split 60/40 (seed 0). For each held-out generator g: train on train-prefix pairs of the other two
generators; test on test-prefix humans + test-prefix AI of g. Macro AUROC over the 3 folds.
GO: PMCT macro ≥ best baseline + 0.04 AND bootstrap 95% CI (2,000 resamples of test prefixes) of the macro difference > 0.
If GO → go deep (more generators, Mendeley frontier texts as extra test, ablations: no-pairing, no-masking, feature
groups). If NO-GO → lessons, next pair.

## Deviation note (25 Nov, before any output was seen)
Run v1 was stopped after 18 min: at batch 25 Qwen needed ~10 min per 25 texts (7.3 tokens/Bangla word), so the
80-min budget would have kept only ~200 of 500 prefixes. v2 changes ONLY throughput: batch 48 with OOM halving,
max_new_tokens = 1.15·95·tokens-per-word + 20 (still > 80 words), generators run in parallel on the two GPUs
(GPU0: Qwen; GPU1: Llama then Gemma), budget 110 min per generator. Sampling, prompts, filters and analysis unchanged.
Because of threading, sampling seeds are not bit-reproducible.
v2 was also stopped (25 min, no batch finished: 4-bit bitsandbytes decoding ~0.5 s/step on T4, Llama OOM-retries).
v3: generators in plain fp16 split over both T4s (device_map auto, 12 GiB cap per GPU), one generator at a time,
batch 48 with OOM halving, 70-min budget per generator. Still nothing else changed; no output was seen from v1/v2.
v3 crashed (no outputs analysed): Qwen finished (485/500 kept) but its GPU memory was not released, so Llama and Gemma
OOM'd at load/prefill and scoring OOM'd. v4: each generator runs in its OWN subprocess (memory fully freed on exit),
batch 32, OOM retry outside the except block, expandable_segments. Rules, prompts, sampling and analysis unchanged.
