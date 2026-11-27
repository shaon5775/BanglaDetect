# Paper 11 — paper tables on G2 (all scores already computed; no labels used by any fused score). Local, light.
import sys, json
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding='utf-8')
G = pd.read_csv('data/g2_matched.csv')
M = pd.read_csv('data/map_scores.csv.gz'); M = M[M.clean == True].drop_duplicates('text')
H = pd.read_csv('data/h3_rows.csv').drop_duplicates('text'); P = pd.read_csv('data/pq_rows.csv').drop_duplicates('text')
S = pd.read_csv('data/s_rows.csv').drop_duplicates('text')
T = G.merge(M[['text', 'LL', 'FDG', 'BINO', 'LRANK', 'LUM']].add_suffix('_2').rename(columns={'text_2': 'text'}), on='text', how='left')
T = T.merge(H[['text', 'LL_8', 'FDG_8', 'BINO_8', 'LRANK_8', 'LUM_8']], on='text').merge(
    P[['text', 'QT', 'CLC_eng', 'CLC_hin', 'CLC_fra', 'NTOK']], on='text').merge(S[['text', 'TB']], on='text')
assert len(T) == len(G) and T.notna().all().all(), T.isna().sum()
pr = lambda x: rankdata(x) / len(x); rm = lambda *cols: np.mean([pr(T[c]) for c in cols], 0)
sc = {c: T[c].values for c in ['LL_2', 'FDG_2', 'BINO_2', 'LRANK_2', 'LUM_2', 'LL_8', 'FDG_8', 'BINO_8', 'LRANK_8', 'LUM_8',
                               'QT', 'TB', 'CLC_eng', 'CLC_hin', 'CLC_fra']}
sc['MPC'] = rm('CLC_eng', 'CLC_hin', 'CLC_fra')
fus = {'P (BINO8+FDG8+MPC)': ('BINO_8', 'FDG_8', 'MPC'), 'R (P+QT)': ('BINO_8', 'FDG_8', 'QT', 'MPC'),
       '−MPC (BINO8+FDG8)': ('BINO_8', 'FDG_8'), '−FDG (BINO8+MPC)': ('BINO_8', 'MPC'), '−BINO (FDG8+MPC)': ('FDG_8', 'MPC'),
       'eng only (BINO8+FDG8+CLC_eng)': ('BINO_8', 'FDG_8', 'CLC_eng'), 'hin only': ('BINO_8', 'FDG_8', 'CLC_hin'),
       'fra only': ('BINO_8', 'FDG_8', 'CLC_fra'), 'Q (BINO8+FDG8+QT)': ('BINO_8', 'FDG_8', 'QT'),
       'S (BINO8+FDG8+TB)': ('BINO_8', 'FDG_8', 'TB'), 'P with 1.7B scorers': ('BINO_2', 'FDG_2', 'MPC'),
       'all 1.7B+8B+MPC': ('BINO_2', 'FDG_2', 'BINO_8', 'FDG_8', 'MPC')}
for k, cols in fus.items():
    sc[k] = np.mean([sc['MPC'] if c == 'MPC' else pr(T[c]) for c in cols], 0)  # MPC used as in pq.py (mean of ranks, not re-ranked)
y = T.label.values; hum = y == 0; gens = [g for g, c in T[y == 1].gen.value_counts().items() if c >= 15]
R = pd.DataFrame([dict(gen=g, n=int((T.gen == g).sum()), **{k: roc_auc_score(y[hum | (T.gen.values == g)], v[hum | (T.gen.values == g)])
                       for k, v in sc.items()}) for g in gens])
mac = R.drop(columns=['gen', 'n']).mean(); pooled = {k: roc_auc_score(y, v) for k, v in sc.items()}
rng = np.random.default_rng(0); idx = [rng.integers(0, len(R), len(R)) for _ in range(2000)]
def ci(k, base='BINO_8'):
    d = (R[k] - R[base]).values; b = [d[i].mean() for i in idx]; lo, hi = np.percentile(b, [2.5, 97.5])
    return round(float(d.mean()), 4), round(float(lo), 4), round(float(hi), 4)
rows = []
for k in sc:
    g, lo, hi = ci(k); rows.append(dict(method=k, macro=round(float(mac[k]), 4), pooled=round(pooled[k], 4), gain_vs_BINO8=g, ci_lo=lo, ci_hi=hi,
                                        wins=int((R[k] > R['BINO_8']).sum()), worst=round(float(R[k].min()), 4)))
A = pd.DataFrame(rows); A.to_csv('results/tables/g2_all_methods.csv', index=False)
R.round(4).to_csv('results/tables/g2_per_generator.csv', index=False)
base = ['LL_8', 'FDG_8', 'BINO_8', 'LRANK_8', 'LUM_8', 'QT', 'TB', 'CLC_eng', 'CLC_hin', 'CLC_fra']
C = pd.DataFrame(spearmanr(np.column_stack([T[c] for c in base])).correlation, index=base, columns=base).round(3)
C.to_csv('results/tables/g2_spearman.csv')
# length check: does any detector just track text length?
lenc = {c: round(float(spearmanr(T[c], T.NTOK).correlation), 3) for c in ['BINO_8', 'FDG_8', 'QT', 'CLC_eng']}
lenc['P'] = round(float(spearmanr(sc['P (BINO8+FDG8+MPC)'], T.NTOK).correlation), 3)
lenc['auroc_NTOK'] = round(roc_auc_score(y, T.NTOK), 4)
json.dump(dict(n_gens=len(gens), gens=gens, length=lenc), open('results/tables/g2_meta.json', 'w'), indent=1)
pd.set_option('display.width', 250); print(A.to_string(index=False)); print(C.to_string()); print(lenc)
print(R[['gen', 'n', 'LL_8', 'FDG_8', 'BINO_8', 'LRANK_8', 'QT', 'CLC_eng', 'MPC', 'P (BINO8+FDG8+MPC)']].round(3).to_string(index=False))
