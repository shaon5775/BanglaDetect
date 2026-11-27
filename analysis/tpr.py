# Paper 11 — TPR at low FPR (prereg_W_X.md). Threshold = (1 - FPR) quantile of ALL human scores of the set;
# TPR per generator (>= 15 AI) then macro. Higher score = AI for every detector.
# Usage: python tpr.py g2   |   python tpr.py v data/v_rows.csv   |   python tpr.py w data/w_scored.csv
import sys, json
import numpy as np, pandas as pd
from scipy.stats import rankdata
sys.stdout.reconfigure(encoding='utf-8')
pr = lambda x: rankdata(x) / len(x)
mode = sys.argv[1] if len(sys.argv) > 1 else 'g2'
if mode == 'g2':
    G = pd.read_csv('data/g2_matched.csv')
    H = pd.read_csv('data/h3_rows.csv').drop_duplicates('text'); P = pd.read_csv('data/pq_rows.csv').drop_duplicates('text')
    T = G.merge(H[['text', 'LL_8', 'FDG_8', 'BINO_8', 'LRANK_8']], on='text').merge(P[['text', 'QT', 'CLC_eng', 'CLC_hin', 'CLC_fra']], on='text')
elif mode == 'v':
    T = pd.read_csv(sys.argv[2]); T['label'] = (T.gen != 'human').astype(int)
else:  # w: G2 humans (original scores) + paraphrased AI
    G = pd.read_csv('data/g2_matched.csv')
    H = pd.read_csv('data/h3_rows.csv').drop_duplicates('text'); P = pd.read_csv('data/pq_rows.csv').drop_duplicates('text')
    Hm = G[G.label == 0].merge(H[['text', 'LL_8', 'FDG_8', 'BINO_8', 'LRANK_8']], on='text').merge(P[['text', 'QT', 'CLC_eng', 'CLC_hin', 'CLC_fra']], on='text')
    A = pd.read_csv(sys.argv[2]).assign(label=1)
    T = pd.concat([Hm, A[Hm.columns.intersection(A.columns)]], ignore_index=True)
s = {k: T[k].values for k in ['LL_8', 'FDG_8', 'BINO_8', 'LRANK_8', 'QT', 'CLC_eng']}
s['MPC'] = (pr(T.CLC_eng) + pr(T.CLC_hin) + pr(T.CLC_fra)) / 3
s['P'] = (pr(T.BINO_8) + pr(T.FDG_8) + s['MPC']) / 3
y = T.label.values; hum = y == 0
gens = [g for g, c in T[y == 1].gen.value_counts().items() if c >= 15]
out = {}
for fpr in (0.01, 0.05):
    row = {}
    for k, v in s.items():
        thr = np.quantile(v[hum], 1 - fpr)
        row[k] = round(float(np.mean([(v[(T.gen.values == g) & (y == 1)] > thr).mean() for g in gens])), 4)
    out[f'TPR@{int(fpr * 100)}%FPR'] = row
print(mode, json.dumps(out, indent=1))
json.dump(out, open(f'results/tables/tpr_{mode}.json', 'w'), indent=1)
