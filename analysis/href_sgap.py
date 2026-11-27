# Paper 11 — HREF + SGAP pilots (prereg_HREF_SGAP.md). Light, runs locally on saved scores.
import sys, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding='utf-8')
rng0 = 0

def boot_gain(y, a, b, n=2000):
    rng = np.random.default_rng(rng0); g = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        g.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return np.percentile(g, [2.5, 97.5])

def maha(ref, X):
    mu = ref.mean(0); C = np.cov(ref, rowvar=False) + 1e-6 * np.eye(ref.shape[1])
    Ci = np.linalg.inv(C); d = X - mu
    return np.einsum('ij,jk,ik->i', d, Ci, d)

def per_gen(T, cols, minimum=30):
    H = T[T.label == 0]; out = {}
    for g, G in T[T.label == 1].groupby('gen'):
        if len(G) >= minimum:
            Y = pd.concat([H, G]); out[g] = {k: round(float(roc_auc_score(Y.label, Y[k])), 3) for k in cols} | {'n': len(G)}
    return out

res = {}
# ---------------- A1
D = pd.read_csv('data/clc_confirm_rows.csv.gz')
F1 = ['LL', 'FDG', 'BINO', 'LRANK', 'LUM', 'CLC']
R = D[D.split == 'ref']; T = D[D.split == 'test'].copy()
T['HREF'] = maha(R[F1].values, T[F1].values)
y = T.label.values
auc = {k: float(roc_auc_score(y, T[k])) for k in F1 + ['HREF']}
best = max(F1, key=auc.get); lo, hi = boot_gain(y, T.HREF.values, T[best].values)
pg = per_gen(T, ['HREF', 'FDG', 'CLC']); wins = sum(v['HREF'] >= v['FDG'] for v in pg.values())
g = [auc['HREF'] >= auc[best] + 0.04, lo > 0, wins >= 0.6 * len(pg)]
res['A1'] = dict(auc={k: round(v, 4) for k, v in auc.items()}, best=best, gain=round(auc['HREF'] - auc[best], 4),
                 ci=[round(lo, 4), round(hi, 4)], wins=f'{wins}/{len(pg)}', per=pg, verdict='GO' if all(g) else 'NO-GO')

# ---------------- shared 8B + 1.7B table
A = pd.read_csv('data/map8b_rows.csv.gz'); B = pd.read_csv('data/map_scores.csv.gz')
B = B[B.clean == True].drop_duplicates('text')
K = ['LL', 'FDG', 'BINO', 'LRANK', 'LUM']
M = A[['text', 'label', 'gen'] + K].merge(B[['text'] + K], on='text', suffixes=('_8', '_17'))
assert len(M) == 1600
F2 = [k + '_8' for k in K] + [k + '_17' for k in K]

# ---------------- A2
hum = M[M.label == 0]; refi = hum.sample(400, random_state=2).index
R2 = M.loc[refi]; T2 = M.drop(index=refi).copy()
T2['HREF'] = maha(R2[F2].values, T2[F2].values)
y2 = T2.label.values
auc2 = {k: float(roc_auc_score(y2, T2[k])) for k in F2 + ['HREF']}
best2 = max(F2, key=auc2.get); lo2, hi2 = boot_gain(y2, T2.HREF.values, T2[best2].values)
pg2 = per_gen(T2, ['HREF', 'FDG_8'], 20); wins2 = sum(v['HREF'] >= v['FDG_8'] for v in pg2.values())
g2 = [auc2['HREF'] >= auc2[best2] + 0.04, lo2 > 0, wins2 >= 0.6 * len(pg2)]
res['A2'] = dict(auc={k: round(v, 4) for k, v in auc2.items()}, best=best2, gain=round(auc2['HREF'] - auc2[best2], 4),
                 ci=[round(lo2, 4), round(hi2, 4)], wins=f'{wins2}/{len(pg2)}', per=pg2, verdict='GO' if all(g2) else 'NO-GO')

# ---------------- B SGAP
M['SGAP'] = -(M.LL_8 - M.LL_17)
r = lambda s: s.rank(pct=True)
M['SGAP_FDG8'] = (r(M.SGAP) + r(M.FDG_8)) / 2
y3 = M.label.values
auc3 = {k: float(roc_auc_score(y3, M[k])) for k in F2 + ['SGAP', 'SGAP_FDG8']}
best3 = max(F2, key=auc3.get)
lo3, hi3 = boot_gain(y3, M.SGAP.values, M[best3].values)
lo4, hi4 = boot_gain(y3, M.SGAP_FDG8.values, M[best3].values)
pg3 = per_gen(M, ['SGAP', 'SGAP_FDG8', 'FDG_8', 'LL_8'], 20)
prim = auc3['SGAP'] >= auc3[best3] + 0.04 and lo3 > 0
sec = auc3['SGAP_FDG8'] >= auc3[best3] + 0.04 and lo4 > 0
res['B'] = dict(auc={k: round(v, 4) for k, v in auc3.items()}, best=best3,
                sgap_gain=round(auc3['SGAP'] - auc3[best3], 4), sgap_ci=[round(lo3, 4), round(hi3, 4)],
                combo_gain=round(auc3['SGAP_FDG8'] - auc3[best3], 4), combo_ci=[round(lo4, 4), round(hi4, 4)],
                mean_gain_by_label=M.groupby('label').apply(lambda d: round(float((d.LL_8 - d.LL_17).mean()), 4)).to_dict(),
                per=pg3, verdict='GO' if prim else ('COMPLEMENT-GO' if sec else 'NO-GO'))
json.dump(res, open('results/href_sgap_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
for k, v in res.items():
    print(k, {x: v[x] for x in v if x != 'per'})
