# Paper 11 — N + O label-free adaptation to G2 (prereg_NO_adapt.md). Local, light.
import sys, json
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
sys.stdout.reconfigure(encoding='utf-8')
K = ['LL', 'FDG', 'BINO', 'LRANK', 'LUM']
S = pd.read_csv('data/match_rows.csv'); S = S[S.ok == True] if 'ok' in S else S
S = S.assign(label=(S.gen != 'human').astype(int)).drop_duplicates('text')[['text', 'label', 'gen'] + K].dropna().reset_index(drop=True)
T = pd.read_csv('data/h3_rows.csv')
Bm = pd.read_csv('data/map_scores.csv.gz'); Bm = Bm[Bm.clean == True].drop_duplicates('text')
T = T.merge(Bm[['text'] + K].rename(columns={k: k + '_17' for k in K}), on='text', how='left').reset_index(drop=True)
assert T[[k + '_17' for k in K]].notna().all().all()
F11 = [k + '_8' for k in K] + [k + '_17' for k in K] + ['CLC']
pr = lambda x: rankdata(x) / len(x)
char = lambda: make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 4), min_df=2, sublinear_tf=True, max_features=200000),
                             LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000))
lrf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000))
txt, X2 = T.text.values, T[F11].values
folds = list(KFold(5, shuffle=True, random_state=0).split(T))
def crossfit(make, X, pl):  # pl: 1/0 pseudo-label or nan; out-of-fold scores for every text
    out = np.zeros(len(T))
    for tr, te in folds:
        m = tr[~np.isnan(pl[tr])]
        out[te] = make().fit(X[m], pl[m].astype(int)).predict_proba(X[te])[:, 1]
    return out
def top_bottom(score, frac):
    pl = np.full(len(score), np.nan); lo, hi = np.quantile(score, [frac, 1 - frac])
    pl[score <= lo] = 0; pl[score >= hi] = 1; return pl
sc = {}
sc['CHAR_src'] = char().fit(S.text, S.label).predict_proba(txt)[:, 1]
sc['LIK_src'] = lrf().fit(S[K], S.label).predict_proba(T[[k + '_17' for k in K]].values)[:, 1]
sc['FDG8'], sc['BINO8'] = T.FDG_8.values, T.BINO_8.values
teach = (pr(T.BINO_8.values) + pr(T.FDG_8.values) + pr(T.CLC.values)) / 3; sc['TEACH'] = teach
# N
s1 = crossfit(char, txt, top_bottom(teach, 0.3)); c1 = (pr(s1) + teach + pr(sc['CHAR_src'])) / 3
s2 = crossfit(char, txt, top_bottom(c1, 0.3)); sc['N_student'] = s2; sc['N'] = (pr(s2) + teach + pr(sc['CHAR_src'])) / 3
# O
pool = top_bottom(teach, 0.15)
for rnd in range(3):
    v1 = crossfit(char, txt, pool); v2 = crossfit(lrf, X2, pool)
    for v in (v1, v2):
        un = np.where(np.isnan(pool))[0]
        if len(un) == 0: break
        k = min(int(0.05 * len(T)), len(un) // 2); o = un[np.argsort(v[un])]
        pool[o[:k]] = 0; pool[o[-k:]] = 1
v1 = crossfit(char, txt, pool); v2 = crossfit(lrf, X2, pool)
sc['O_v1'], sc['O_v2'] = v1, v2; sc['O'] = (pr(v1) + pr(v2) + teach) / 3
y = T.label.values; hum = y == 0; rows = []
for g, c in T[T.label == 1].gen.value_counts().items():
    if c < 15: continue
    m = hum | (T.gen.values == g)
    rows.append(dict(gen=g, n=int(c), **{k: roc_auc_score(y[m], v[m]) for k, v in sc.items()}))
R = pd.DataFrame(rows); mac = R.drop(columns=['gen', 'n']).mean()
base = ['CHAR_src', 'LIK_src', 'FDG8', 'BINO8', 'TEACH']; best = max(base, key=lambda k: mac[k]); rng = np.random.default_rng(0); out = {}
for meth in ['N', 'O']:
    d = (R[meth] - R[best]).values
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    out[meth] = dict(gain=round(float(d.mean()), 4), ci=[round(float(lo), 4), round(float(hi), 4)], verdict='GO' if (d.mean() >= 0.04 and lo > 0) else 'NO-GO')
print(R.round(3).to_string(index=False)); print('macro', mac.round(4).to_dict()); print('best', best, out)
json.dump(dict(per=R.round(4).to_dict('records'), macro=mac.round(4).to_dict(), best=best, **out),
          open('results/no_adapt_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
