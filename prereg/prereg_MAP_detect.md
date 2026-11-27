# Paper 11 — detector MAP on public Bangla data (owner 25 Nov: use the latest papers' datasets, find the gap) — PRE-REGISTERED

## Datasets found (25 Nov 2026)
| Dataset | Size | Generators | Access |
|---|---|---|---|
| Mendeley "Bangla Human & Ai Text Classification" (tvtm9tkvdn v1, Aug 2026, CC BY 4.0) | 2,999 AI / 3,000 human | Gemini 3 Flash 865, DeepSeek-V3.2 487, ChatGPT 5.2 440, Grok-4 Fast 231, GPT-5.3 200, Gemini 1.5 Flash 182, Gemini 3.1 Pro 141, Kimi K2.5 100, GPT-5 Mini 99, GLM 4.7 60, others | public file URL — USED |
| BanglaAiDetect (Zenodo 17225481, 40k, GPT-4 / Gemini 2.5 Pro / Grok-4) | 20k/20k | — | embargoed until 30 Dec 2026 → confirmation set later |
| IEEE DataPort "Bangla AI-Generated and Human-Written Text" (189 KB xlsx) | ? | GPT | login (owner only) |
| BanglaTextDistinguish (ICCIT 2024; used by arXiv 2512.21709) | 6,644 (GPT-3.5 paraphrases) | GPT-3.5 | no public link found |
| Mendeley 9gffsw9mjy (4k AI-rewritten) | — | — | removed by author |
| Self-generated (WLD pilot) | 141 pairs | Qwen2.5-7B | Kaggle output (same-family bias) |

## Raw look (laptop, 25 Nov): confounds
AI mean 136 words vs human 288; human = Ittefaq news (2,041) + Wikipedia (959); AI = essays, often with English glosses in
brackets. Fair test: every text cut to its FIRST 80 words; texts with < 80 words dropped; bracketed Latin-script glosses
"(English words)" removed from ALL texts before cutting (to stop a trivial shortcut). Report both raw and cleaned AUROC.

## MAP test (descriptive gate)
Scorers: Qwen3-1.7B-Base (observer) + Qwen3-1.7B (performer), as in WLD. Detectors: LL, Fast-DetectGPT (analytic),
Binoculars, Luminol-style shuffle, plus log-rank (mean log rank of observed tokens). AUROC overall and per generator
(generators with ≥ 60 cleaned texts), plus per human source (news vs Wikipedia).
GATE for "gap is real": best zero-shot AUROC on the cleaned set < 0.90, OR at least 3 generators with best AUROC < 0.85.
If the gap is real → design the method on the weakest detector/generator cells (next pre-registration).
If not (all ≥ 0.90) → zero-shot detection of frontier Bangla text is not a gap; log and move on.
