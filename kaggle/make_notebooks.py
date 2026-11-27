# Embeds the input texts into each Kaggle template and writes a one-cell .ipynb (Kaggle has no file input here).
# Run from the repository root:  python kaggle/make_notebooks.py
# Then on kaggle.com: New Notebook > File > Import Notebook > Settings > Accelerator GPU T4 x2 > Save Version (Run All).
import io, gzip, lzma, base64, json, subprocess, sys
import pandas as pd
from scipy.stats import rankdata


def b64(df, comp='gzip'):
    b = io.BytesIO(); df.to_csv(b, index=False)
    raw = gzip.compress(b.getvalue()) if comp == 'gzip' else lzma.compress(b.getvalue(), preset=9 | lzma.PRESET_EXTREME)
    return base64.b64encode(raw).decode()


def write(template, out, **subs):
    src = open(f'kaggle/{template}', encoding='utf-8').read()
    for k, v in subs.items():
        src = src.replace(k, v)
    open(f'kaggle/{out}.py', 'w', encoding='utf-8').write(src)
    subprocess.run([sys.executable, 'kaggle/build_nb.py', f'kaggle/{out}.py'], check=True)


G2 = pd.read_csv('data/g2_matched.csv')                                    # text, label, gen
OM = pd.read_csv('data/match_rows.csv')                                    # open-model prefix-matched set
W = pd.read_csv('data/w_scored.csv')                                       # paraphrases (for W2 lengths)

write('h3_score_template.py', 'h3_score', __DATA__=b64(G2))
write('pq_score_template.py', 'pq_score', __DATA__=b64(G2))
write('s_score_template.py', 's_score', __DATA__=b64(G2))
write('v_score_template.py', 'v_score', __DATA__=b64(OM[['pid', 'gen', 'text']]))
write('w_score_template.py', 'w_score', __DATA__=b64(G2[G2.label == 1][['gen', 'text']].reset_index(drop=True)))

# W2: each human text truncated to a randomly assigned paraphrase length (seed 0)
import numpy as np
h = G2[G2.label == 0][['gen', 'text']].reset_index(drop=True)
L = np.random.default_rng(0).permutation(W.para80.str.split().str.len().values)
h['orig_text'] = h.text; h['wc'] = L; h['text'] = [' '.join(t.split()[:k]) for t, k in zip(h.orig_text, L)]
write('w2_score_template.py', 'w2_score', __DATA__=b64(h[['gen', 'text', 'orig_text', 'wc']]))

# X: G2 with Binoculars-8B and the fused score P, plus the open-model set (lzma keeps the notebook under 1 MB)
H = pd.read_csv('data/h3_rows.csv').drop_duplicates('text'); P = pd.read_csv('data/pq_rows.csv').drop_duplicates('text')
T = G2.merge(H[['text', 'BINO_8', 'FDG_8']], on='text').merge(P[['text', 'CLC_eng', 'CLC_hin', 'CLC_fra']], on='text')
pr = lambda x: rankdata(x) / len(x)
T['P'] = ((pr(T.BINO_8) + pr(T.FDG_8) + (pr(T.CLC_eng) + pr(T.CLC_hin) + pr(T.CLC_fra)) / 3) / 3).round(6)
T['BINO_8'] = T.BINO_8.round(6)
write('x_score_template.py', 'x_score', __G2__=b64(T[['text', 'label', 'gen', 'BINO_8', 'P']], 'lzma'),
      __OM__=b64(OM[['text', 'gen']], 'lzma'))
print('notebooks written to kaggle/*.ipynb')
