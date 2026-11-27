# Paper 11 — LOGO pair C (SUP-LF) + D (CHAR) — prereg_LOGO_pair.md. Light, local.
import sys, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
sys.stdout.reconfigure(encoding='utf-8')

A = pd.read_csv('data/map8b_rows.csv.gz'); B = pd.read_csv('data/map_scores.csv.gz')
B = B[B.clean == True].drop_duplicates('text')
K = ['LL', 'FDG', 'BINO', 'LRANK', 'LUM']
M = A[['text', 'label', 'gen'] + K].merge(B[['text'] + K], on='text', suffixes=('_8', '_17')).reset_index(drop=True)
F = [k + '_8' for k in K] + [k + '_17' for k in K]
H = M[M.label == 0]
gens = [g for g, c in M[M.label == 1].gen.value_counts().items() if c >= 20]

def model_C():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000))

rows = []
for gi, g in enumerate(sorted(gens)):
    th = H.sample(frac=0.25, random_state=gi).index
    te = M.index[(M.gen == g) & (M.label == 1)].union(th)
    tr = M.index.difference(te).difference(M.index[(M.gen == g)])
    ytr, yte = M.label[tr].values, M.label[te].values
    mc = model_C().fit(M.loc[tr, F], ytr); pc = mc.predict_proba(M.loc[te, F])[:, 1]
    vec = TfidfVectorizer(analyzer='char', ngram_range=(1, 4), max_features=50000, sublinear_tf=True)
    Xtr = vec.fit_transform(M.text[tr]); Xte = vec.transform(M.text[te])
    md = LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000).fit(Xtr, ytr); pd_ = md.predict_proba(Xte)[:, 1]
    rows.append(dict(gen=g, n=int((M.gen[te] == g).sum()), FDG8=roc_auc_score(yte, M.FDG_8[te]),
                     SUPLF=roc_auc_score(yte, pc), CHAR=roc_auc_score(yte, pd_)))
R = pd.DataFrame(rows)
rng = np.random.default_rng(0)
out = {'per_generator': R.round(3).to_dict('records'), 'macro': R[['FDG8', 'SUPLF', 'CHAR']].mean().round(4).to_dict()}
for k in ['SUPLF', 'CHAR']:
    d = (R[k] - R.FDG8).values
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5]); gain = d.mean()
    out[k] = dict(gain=round(gain, 4), ci=[round(lo, 4), round(hi, 4)], verdict='GO' if (gain >= 0.05 and lo > 0) else 'NO-GO')
json.dump(out, open('results/logo_pair_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(R.round(3).to_string(index=False))
print('macro', out['macro']); print('C SUP-LF', out['SUPLF']); print('D CHAR', out['CHAR'])
