# Paper 11 — T + U label-free fusion (prereg_TU.md). Local.
import sys, json, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
sys.stdout.reconfigure(encoding='utf-8')
H = pd.read_csv('data/h3_rows.csv').drop_duplicates('text')
P = pd.read_csv('data/pq_rows.csv')[['text', 'QT', 'CLC_eng', 'CLC_hin', 'CLC_fra']].drop_duplicates('text')
S = pd.read_csv('data/s_rows.csv')[['text', 'TB']].drop_duplicates('text')
T = H.merge(P, on='text').merge(S, on='text').reset_index(drop=True); assert len(T) == 1222
pr = lambda x: rankdata(x) / len(x)
pool = ['BINO_8', 'FDG_8', 'LL_8', 'LRANK_8', 'QT', 'TB', 'CLC_eng', 'CLC_hin', 'CLC_fra']
# T: spectral meta-learner
Bn = np.stack([np.where(T[c] > T[c].median(), 1., -1.) for c in pool], 1)
C = np.cov(Bn, rowvar=False); M = C.copy(); v = np.ones(len(pool)) * 0.1
for _ in range(50):
    np.fill_diagonal(M, v ** 2); w, V = np.linalg.eigh(M); v = V[:, -1] * np.sqrt(max(w[-1], 1e-9))
if v.sum() < 0: v = -v
Z = np.stack([(pr(T[c]) - 0.5) / pr(T[c]).std() for c in pool], 1)
sc = {k: T[k].values for k in ['LL_8', 'FDG_8', 'BINO_8', 'LRANK_8']}; sc['CLC_eng'] = T.CLC_eng.values
sc['TEACH'] = (pr(T.BINO_8) + pr(T.FDG_8) + pr(T.CLC)) / 3
mpc = (pr(T.CLC_eng) + pr(T.CLC_hin) + pr(T.CLC_fra)) / 3
sc['R'] = (pr(T.BINO_8) + pr(T.FDG_8) + pr(T.QT) + pr(mpc)) / 4
sc['T'] = Z @ v
# U: topic-neighbour normalisation
X = TfidfVectorizer(min_df=2).fit_transform(T.text)
nn = NearestNeighbors(n_neighbors=21, metric='cosine').fit(X); idx = nn.kneighbors(X, return_distance=False)[:, 1:]
def norm(r): return r - r[idx].mean(1)
sc['U'] = (pr(norm(pr(T.BINO_8))) + pr(norm(pr(T.FDG_8))) + pr(norm(pr(T.QT))) + pr(norm(mpc))) / 4
print('SML weights', dict(zip(pool, np.round(v, 3))))
y = T.label.values; hum = y == 0; rows = []
for g, c in T[T.label == 1].gen.value_counts().items():
    if c < 15: continue
    m = hum | (T.gen.values == g); rows.append(dict(gen=g, **{k: roc_auc_score(y[m], s[m]) for k, s in sc.items()}))
R = pd.DataFrame(rows); mac = R.drop(columns='gen').mean()
best = max(['LL_8', 'FDG_8', 'BINO_8', 'LRANK_8', 'CLC_eng'], key=lambda k: mac[k]); rng = np.random.default_rng(0); out = {}
for meth in ['T', 'U']:
    d = (R[meth] - R[best]).values; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    out[meth] = dict(gain=round(float(d.mean()), 4), ci=[round(float(lo), 4), round(float(hi), 4)],
                     verdict='GO' if (d.mean() >= 0.04 and lo > 0 and mac[meth] > mac.TEACH) else 'NO-GO')
print(R.round(3).to_string(index=False)); print(mac.round(4).to_dict()); print('best', best, out)
json.dump(dict(weights=dict(zip(pool, np.round(v, 4).tolist())), per=R.round(4).to_dict('records'), macro=mac.round(4).to_dict(), best=best, **out),
          open('results/tu_summary.json', 'w'), indent=1)
