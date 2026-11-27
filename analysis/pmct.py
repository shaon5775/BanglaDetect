# Paper 11 — E check + F PMCT analysis (prereg_MATCH_PMCT.md). Light, local, on match_rows.csv.
import sys, json, re
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
sys.stdout.reconfigure(encoding='utf-8')
path = sys.argv[1] if len(sys.argv) > 1 else 'data/match_rows.csv'
K = pd.read_csv(path)
LF = ['LL', 'FDG', 'BINO', 'LRANK', 'LUM', 'Q10', 'Q25', 'Q50', 'Q75', 'Q90', 'ENT', 'ENTSD', 'TOP1']
DIG = re.compile(r'[0-9০-৯]')
def mask(t):
    t = DIG.sub('#', t); t = re.sub('[‒-―−]', '-', t)
    return re.sub('[‘’“”\'`]', '"', t)
K['masked'] = K.text.map(mask)
gens = sorted(g for g in K.gen.unique() if g != 'human')
pids = np.array(sorted(K.pid.unique())); rng = np.random.default_rng(0)
perm = rng.permutation(pids); ntr = int(0.6 * len(pids))
TR, TE = set(perm[:ntr]), set(perm[ntr:])
# only prefixes whose human text exists
def feats(tr_idx, te_idx, col, use_lf=True, use_char=True):
    parts_tr, parts_te = [], []
    if use_lf:
        sc = StandardScaler().fit(K.loc[tr_idx, LF])
        parts_tr.append(sp.csr_matrix(sc.transform(K.loc[tr_idx, LF]))); parts_te.append(sp.csr_matrix(sc.transform(K.loc[te_idx, LF])))
    if use_char:
        v = TfidfVectorizer(analyzer='char', ngram_range=(1, 4), max_features=20000, sublinear_tf=True).fit(K.loc[tr_idx, col])
        parts_tr.append(v.transform(K.loc[tr_idx, col])); parts_te.append(v.transform(K.loc[te_idx, col]))
    return sp.hstack(parts_tr).tocsr(), sp.hstack(parts_te).tocsr()

folds = {}
for g in gens:
    other = [x for x in gens if x != g]
    tr_idx = K.index[K.pid.isin(TR) & K.gen.isin(other + ['human'])]
    te_idx = K.index[K.pid.isin(TE) & K.gen.isin([g, 'human'])]
    yte = (K.gen[te_idx] != 'human').astype(int).values
    Xtr, Xte = feats(tr_idx, te_idx, 'masked')
    pos = {i: k for k, i in enumerate(tr_idx)}
    # PMCT difference pairs within prefix
    Ktr = K.loc[tr_idx]
    hidx = dict(zip(Ktr.pid[Ktr.gen == 'human'], Ktr.index[Ktr.gen == 'human']))
    A_ = Ktr[(Ktr.gen != 'human') & Ktr.pid.isin(hidx)]
    ai_rows = [pos[i] for i in A_.index]; hu_rows = [pos[hidx[p]] for p in A_.pid]
    Dm = Xtr[ai_rows] - Xtr[hu_rows]
    Xp = sp.vstack([Dm, -Dm]); yp = np.r_[np.ones(Dm.shape[0]), np.zeros(Dm.shape[0])]
    pm = LogisticRegression(C=1.0, fit_intercept=False, max_iter=3000).fit(Xp, yp)
    s_pmct = Xte @ pm.coef_[0]
    ytr = (K.gen[tr_idx] != 'human').astype(int).values
    s_pool = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000).fit(Xtr, ytr).decision_function(Xte)
    Ctr, Cte = feats(tr_idx, te_idx, 'masked', use_lf=False)
    s_charm = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000).fit(Ctr, ytr).decision_function(Cte)
    Utr, Ute = feats(tr_idx, te_idx, 'text', use_lf=False)
    s_charu = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000).fit(Utr, ytr).decision_function(Ute)
    folds[g] = pd.DataFrame(dict(pid=K.pid[te_idx].values, y=yte, PMCT=s_pmct, POOLED=s_pool, CHARM=s_charm,
                                 CHAR_UNMASKED=s_charu, FDG=K.FDG[te_idx].values, LL=K.LL[te_idx].values,
                                 BINO=K.BINO[te_idx].values))
M = ['PMCT', 'POOLED', 'CHARM', 'CHAR_UNMASKED', 'FDG', 'LL', 'BINO']
per = {g: {m: round(roc_auc_score(F.y, F[m]), 4) for m in M} | {'n_ai': int(F.y.sum()), 'n_h': int((F.y == 0).sum())} for g, F in folds.items()}
macro = {m: round(float(np.mean([per[g][m] for g in gens])), 4) for m in M}
base = ['POOLED', 'CHARM', 'FDG']; best = max(base, key=macro.get)
tp = np.array(sorted(TE)); diffs = []
for _ in range(2000):
    w = rng.choice(tp, len(tp)); cnt = pd.Series(w).value_counts()
    vals = []
    for g, F in folds.items():
        Fb = F.merge(cnt.rename('w'), left_on='pid', right_index=True)
        Fb = Fb.loc[Fb.index.repeat(Fb.w)]
        if Fb.y.min() == Fb.y.max(): continue
        vals.append(roc_auc_score(Fb.y, Fb.PMCT) - roc_auc_score(Fb.y, Fb[best]))
    diffs.append(np.mean(vals))
lo, hi = np.percentile(diffs, [2.5, 97.5])
gain = macro['PMCT'] - macro[best]
out = dict(per=per, macro=macro, best_baseline=best, gain=round(gain, 4), ci=[round(lo, 4), round(hi, 4)],
           F_verdict='GO' if (gain >= 0.04 and lo > 0) else 'NO-GO',
           E_char_unmasked_macro=macro['CHAR_UNMASKED'], E_verdict='VALID' if macro['CHAR_UNMASKED'] <= 0.90 else 'SHORTCUT-REMAINS',
           n_train_prefixes=len(TR), n_test_prefixes=len(TE))
json.dump(out, open(path.replace('.csv', '_pmct_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(pd.DataFrame(per).T.to_string()); print({k: v for k, v in out.items() if k != 'per'})
