# Paper 11 — G (genre-matched frontier test) + H (genre-residualised detector). prereg_GH_pair.md. Local, light.
import sys, re, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict
sys.stdout.reconfigure(encoding='utf-8')

A = pd.read_csv('data/map8b_rows.csv.gz'); B = pd.read_csv('data/map_scores.csv.gz')
B = B[B.clean == True].drop_duplicates('text')
K = ['LL', 'FDG', 'BINO', 'LRANK', 'LUM']
M = A[['text', 'label', 'gen'] + K].merge(B[['text'] + K], on='text', suffixes=('_8', '_17')).reset_index(drop=True)
F = [k + '_8' for k in K] + [k + '_17' for k in K]

def rate(pat, t):
    w = max(1, len(t.split())); return len(re.findall(pat, t)) / w
FP = re.compile(r'(?<!\S)(আমি|আমরা|আমাদের|আমার|আমাকে)(?!\S)')
RV = re.compile(r'(বলেন|জানান|করেছেন|তিনি|জানিয়েছেন|বলেছেন)')
G = pd.DataFrame({
    'dig': M.text.map(lambda t: rate(r'[0-9০-৯]', t)), 'brk': M.text.map(lambda t: rate(r'[()]', t)),
    'dash': M.text.map(lambda t: rate('[–—]', t)), 'quo': M.text.map(lambda t: rate('[‘’“”"\']', t)),
    'com': M.text.map(lambda t: rate(',', t)), 'qm': M.text.map(lambda t: rate(r'\?', t)),
    'fp': M.text.map(lambda t: len(FP.findall(t)) / max(1, len(t.split()))), 'rv': M.text.map(lambda t: rate(RV, t)),
    'wl': M.text.map(lambda t: np.mean([len(w) for w in t.split()])), 'ttr': M.text.map(lambda t: len(set(t.split())) / len(t.split()))})
GF = list(G.columns)
M = pd.concat([M, G], axis=1)
y = M.label.values

# ---------------- G: propensity matching
prop = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), M[GF], y, cv=5, method='predict_proba')[:, 1]
M['plogit'] = np.log(np.clip(prop, 1e-6, 1 - 1e-6) / np.clip(1 - prop, 1e-6, 1))
cal = 0.2 * M.plogit.std()
hum = M[M.label == 0].copy(); used = set(); pairs = []
for i, r in M[M.label == 1].sort_values('plogit').iterrows():
    cand = hum[~hum.index.isin(used)]
    if cand.empty: break
    j = (cand.plogit - r.plogit).abs().idxmin()
    if abs(hum.plogit[j] - r.plogit) <= cal:
        used.add(j); pairs.append((i, j))
idx = [i for p in pairs for i in p]
S = M.loc[idx].copy()
ys = S.label.values
genre_auc = roc_auc_score(ys, cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), S[GF], ys, cv=5, method='predict_proba')[:, 1])
zs = {f: round(float(roc_auc_score(ys, S[f])), 4) for f in F}
best_z = max(zs.values())
G_go = len(pairs) >= 300 and genre_auc <= 0.65 and best_z <= 0.85
out = {'G': dict(pairs=len(pairs), genre_auc_full=round(float(roc_auc_score(y, prop)), 4), genre_auc_matched=round(float(genre_auc), 4),
                 zero_shot_matched=zs, best_zero_shot=best_z, gens=S[S.label == 1].gen.value_counts().to_dict(),
                 verdict='GO' if G_go else 'NO-GO')}

# ---------------- H: residualised detector, LOGO on matched set
S = S.reset_index(drop=True); H_ = S[S.label == 0]
gens = [g for g, c in S[S.label == 1].gen.value_counts().items() if c >= 15]
rows = []
for gi, g in enumerate(sorted(gens)):
    th = H_.sample(frac=0.25, random_state=gi).index
    te = S.index[(S.gen == g) & (S.label == 1)].union(th)
    tr = S.index.difference(te).difference(S.index[S.gen == g])
    htr = tr[S.label[tr] == 0]
    R = pd.DataFrame(index=S.index)
    for f in F:
        lr = LinearRegression().fit(S.loc[htr, GF], S.loc[htr, f]); R[f] = S[f] - lr.predict(S[GF])
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000))
    ytr, yte = S.label[tr].values, S.label[te].values
    p_res = mk().fit(R.loc[tr, F], ytr).predict_proba(R.loc[te, F])[:, 1]
    p_raw = mk().fit(S.loc[tr, F], ytr).predict_proba(S.loc[te, F])[:, 1]
    rows.append(dict(gen=g, n=int((S.gen[te] == g).sum()), FDG8=roc_auc_score(yte, S.FDG_8[te]),
                     RAW=roc_auc_score(yte, p_raw), RESID=roc_auc_score(yte, p_res)))
Rt = pd.DataFrame(rows); mac = Rt[['FDG8', 'RAW', 'RESID']].mean()
best = 'RAW' if mac.RAW >= mac.FDG8 else 'FDG8'
d = (Rt.RESID - Rt[best]).values; rng = np.random.default_rng(0)
bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
out['H'] = dict(per=Rt.round(3).to_dict('records'), macro=mac.round(4).to_dict(), best_baseline=best, gain=round(float(d.mean()), 4),
                ci=[round(float(lo), 4), round(float(hi), 4)], verdict='GO' if (d.mean() >= 0.04 and lo > 0) else 'NO-GO')
json.dump(out, open('results/gh_pair_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('G', {k: v for k, v in out['G'].items()})
print(Rt.round(3).to_string(index=False))
print('H', {k: v for k, v in out['H'].items() if k != 'per'})
