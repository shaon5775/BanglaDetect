# Paper 11 — S analysis (prereg_RS.md). Local: data/s_rows.csv + data/h3_rows.csv.
import sys, json, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding='utf-8')
S = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'data/s_rows.csv'); H = pd.read_csv('data/h3_rows.csv').drop_duplicates('text')
T = S.merge(H[['text', 'CLC', 'LL_8', 'FDG_8', 'BINO_8', 'LRANK_8']], on='text', how='left'); assert T.BINO_8.notna().all()
pr = lambda x: rankdata(x) / len(x)
sc = {k: T[k].values for k in ['LL_8', 'FDG_8', 'BINO_8', 'LRANK_8']}; sc['CLC_eng'] = T.CLC.values
sc['TEACH'] = (pr(T.BINO_8) + pr(T.FDG_8) + pr(T.CLC)) / 3; sc['TB'] = T.TB.values; sc['S'] = (pr(T.BINO_8) + pr(T.FDG_8) + pr(T.TB)) / 3
print('BINO check corr', round(np.corrcoef(T.BINO_8, T.BINO_chk)[0, 1], 3))
y = T.label.values; hum = y == 0; rows = []
for g, c in T[T.label == 1].gen.value_counts().items():
    if c < 15: continue
    m = hum | (T.gen.values == g); rows.append(dict(gen=g, **{k: roc_auc_score(y[m], v[m]) for k, v in sc.items()}))
R = pd.DataFrame(rows); mac = R.drop(columns='gen').mean()
best = max(['LL_8', 'FDG_8', 'BINO_8', 'LRANK_8', 'CLC_eng'], key=lambda k: mac[k]); rng = np.random.default_rng(0); out = {}
for meth in ['S', 'TB']:
    d = (R[meth] - R[best]).values; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    out[meth] = dict(gain=round(float(d.mean()), 4), ci=[round(float(lo), 4), round(float(hi), 4)],
                     verdict=('GO' if (d.mean() >= 0.04 and lo > 0 and mac[meth] > mac.TEACH) else 'NO-GO') if meth == 'S' else 'info')
print(R.round(3).to_string(index=False)); print(mac.round(4).to_dict()); print('best', best, out)
json.dump(dict(per=R.round(4).to_dict('records'), macro=mac.round(4).to_dict(), best=best, **out), open('results/s_summary.json', 'w'), indent=1)
