# BanglaDetect — genre-fair evaluation of machine-generated Bangla text detection

Data, code and results for the paper *"Genre-Fair Evaluation of Zero-Shot Machine-Generated Text Detection in Bangla,
and a Label-Free Multi-Signal Detector"* (under submission).

## What is here

| Folder | Contents |
|---|---|
| `data/` | **G2** (genre-matched test set: 611 human + 611 AI texts) and every per-text detector score used in the paper |
| `kaggle/` | GPU scripts. Every score file was produced by one of these, run on a free Kaggle notebook with 2× T4 GPUs |
| `analysis/` | CPU scripts that turn the score files into every number, table and figure in the paper |
| `prereg/` | The written plan and pass/fail rule for every test, each saved **before** that test was run |
| `results/` | The summary JSON of every test (including the tests that failed), plus the paper tables |
| `figures/` | Paper figures (PDF + PNG) |

## Data files

| File | Rows | What it is |
|---|---|---|
| `g2_matched.csv` | 1,222 | **G2**: `text`, `label` (1 = AI), `gen` (generator). Built by `analysis/g2h2.py` |
| `h3_rows.csv` | 1,222 | G2 + round-trip CLC (English) + Qwen3-8B LL, Fast-DetectGPT, Binoculars, Log-rank, shuffle gap |
| `pq_rows.csv` | 1,222 | G2 + surprise-tail QT (and variants) + round-trip chrF via English, Hindi, French |
| `s_rows.csv` | 1,222 | G2 + cross-model tail TB |
| `map_scores.csv.gz` | 10,564 | Full source corpus (first 80 words) with Qwen3-1.7B detector scores; `clean` marks the 5,267 texts used |
| `map8b_rows.csv.gz` | 1,600 | 800 + 800 subset with Qwen3-8B scores (genre-confound and supervised checks) |
| `clc_confirm_rows.csv.gz` | 3,000 | Round-trip pilot on the full corpus |
| `match_rows.csv` | 1,528 | Open-model prefix-matched set: 500 human continuations + 1,028 continuations by Qwen2.5-7B, Llama-3.1-8B, Gemma-2-9B |
| `v_rows.csv` | 1,528 | The open-model set scored with the 8B pipeline (confirmation test V) |
| `w_scored.csv` | 611 | G2 AI texts paraphrased by Llama-3.1-8B-Instruct (`para80`) and their scores (test W) |
| `w2_humans.csv` | 611 | G2 human texts truncated to the paraphrase length distribution and re-scored (test W2) |

Higher score = more likely AI for every detector column.

## Reproduce the paper's numbers (CPU, a few minutes)

Run from the repository root with Python 3.10+ (`pip install -r requirements.txt`):

```
python analysis/ablate.py                                   # Table 2, Fig. 4, Fig. 5 -> results/tables/
python analysis/v_eval.py data/v_rows.csv                   # Table 3: confirmation (0.944 vs 0.921)
python analysis/w_eval.py data/w_scored.csv data/w2_humans.csv   # Table 4: paraphrase attack, length-matched
python analysis/tpr.py g2                                   # TPR at 1% / 5% false-alarm rate
python analysis/make_figs.py                                # figures/
```

The other analysis scripts reproduce the remaining tests in the order of the paper's Appendix A
(`g2h2.py` builds G2; `logo_pair.py`, `h3i.py`, `lm_transfer.py`, `no_adapt.py`, `pq.py`, `s_eval.py`, `tu.py`, ...).

## Re-score from scratch (GPU)

`python kaggle/make_notebooks.py` embeds the texts into each template and writes a one-cell notebook. On kaggle.com:
New Notebook → File → Import Notebook → Settings → Accelerator → GPU T4 ×2 → Save Version (Save & Run All).
Download the output CSV into `data/`. Models: Qwen3-8B-Base / Qwen3-8B (observer / performer, 4-bit NF4),
Qwen3-1.7B-Base / Qwen3-1.7B, facebook/nllb-200-distilled-600M, unsloth/Meta-Llama-3.1-8B-Instruct (paraphraser),
csebuetnlp/banglabert and FacebookAI/xlm-roberta-base (fine-tuned baselines).

`map_detect.py`, `map8b.py`, `clc_*.py` and `match_gen.py` download the source corpus themselves.

## The proposed detector P

For a collection of texts, convert each detector score to its percentile rank, then

P = mean( rank(Binoculars-8B), rank(Fast-DetectGPT-8B), MPC ),  MPC = mean of the ranks of the three round-trip chrF scores.

No labels and no tuned weights. See `analysis/ablate.py` and `results/tables/README.md`.

## Source data and licence

The human and frontier-AI texts come from the public corpus *Bangla Human & AI Text Classification*
(A. M. Shahariar, Mendeley Data, V1, 2026, https://doi.org/10.17632/tvtm9tkvdn.1, CC BY 4.0). G2 and all derived
text files are redistributed under the same **CC BY 4.0** licence; please cite the original corpus as well as this work.
Code is released under the MIT licence (`LICENSE`).
