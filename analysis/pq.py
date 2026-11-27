# Paper 11 — P + Q zero-shot analysis (prereg_PQ_zeroshot.md). Local, on data/pq_rows.csv + data/h3_rows.csv.
import sys, json
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding='utf-8')
P = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'data/pq_rows.csv')
H = pd.read_csv('data/h3_rows.csv').drop_duplicates('text')
T = P.merge(H[['text', 'CLC', 'LL_8', 'FDG_8', 'BINO_8', 'LRANK_8']], on='text', how='left')
assert len(T) == len(P) and T.BINO_8.notna().all()
pr = lambda x: rankdata(x) / len(x)
sc = {k: T[k].values for k in ['LL_8', 'FDG_8', 'BINO_8', 'LRANK_8']}; sc['CLC_eng'] = T.CLC.values
sc['TEACH'] = (pr(T.BINO_8) + pr(T.FDG_8) + pr(T.CLC)) / 3
sc['MPC'] = (pr(T.CLC_eng) + pr(T.CLC_hin) + pr(T.CLC_fra)) / 3; sc['P'] = (pr(T.BINO_8) + pr(T.FDG_8) + sc['MPC']) / 3
sc['QT'] = T.QT.values; sc['Q'] = (pr(T.BINO_8) + pr(T.FDG_8) + pr(T.QT)) / 3
print('pooled AUROC', {k: round(roc_auc_score(T.label, v), 4) for k, v in sc.items()})
y = T.label.values; hum = y == 0; rows = []
for g, c in T[T.label == 1].gen.value_counts().items():
    if c < 15: continue
    m = hum | (T.gen.values == g)
    rows.append(dict(gen=g, n=int(c), **{k: roc_auc_score(y[m], v[m]) for k, v in sc.items()}))
R = pd.DataFrame(rows); mac = R.drop(columns=['gen', 'n']).mean()
lit = ['LL_8', 'FDG_8', 'BINO_8', 'LRANK_8', 'CLC_eng']; best = max(lit, key=lambda k: mac[k]); rng = np.random.default_rng(0); out = {}
for meth in ['P', 'Q']:
    d = (R[meth] - R[best]).values
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    out[meth] = dict(gain=round(float(d.mean()), 4), ci=[round(float(lo), 4), round(float(hi), 4)], vs_TEACH=round(float(mac[meth] - mac.TEACH), 4),
                     verdict='GO' if (d.mean() >= 0.04 and lo > 0 and mac[meth] > mac.TEACH) else 'NO-GO')
print(R.round(3).to_string(index=False)); print('macro', mac.round(4).to_dict()); print('best', best, out)
json.dump(dict(per=R.round(4).to_dict('records'), macro=mac.round(4).to_dict(), best=best, **out),
          open('results/pq_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
