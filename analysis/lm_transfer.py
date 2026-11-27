# Paper 11 — L + M cross-source transfer (prereg_LM_transfer.md). Local, light.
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
A = pd.read_csv('data/map_scores.csv.gz'); A = A[A.clean == True].drop_duplicates('text')[['text', 'label', 'gen'] + K]
B = pd.read_csv('data/match_rows.csv')
B = B[B.ok == True] if 'ok' in B else B
B = B.assign(label=(B.gen != 'human').astype(int)).drop_duplicates('text')[['text', 'label', 'gen'] + K].dropna()
A, B = A.reset_index(drop=True), B.reset_index(drop=True)
print('A', A.label.value_counts().to_dict(), 'B', B.label.value_counts().to_dict(), B.gen.value_counts().to_dict())
pr = lambda x: rankdata(x) / len(x)
char = lambda: make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 4), min_df=2, sublinear_tf=True, max_features=200000),
                             LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000))
lik = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000))
rows = []
for name, S, T in [('A->B', A, B), ('B->A', B, A)]:
    sc = {}
    sc['CHAR'] = char().fit(S.text, S.label).predict_proba(T.text)[:, 1]
    sc['LIK'] = lik().fit(S[K], S.label).predict_proba(T[K])[:, 1]
    sc['FDG'], sc['BINO'] = T.FDG.values, T.BINO.values
    teach = (pr(T.FDG.values) + pr(T.BINO.values)) / 2
    q30, q70 = np.quantile(teach, [0.3, 0.7]); conf = (teach <= q30) | (teach >= q70); pl = (teach >= q70).astype(int)
    stu = np.zeros(len(T))
    for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(T)):
        trc = tr[conf[tr]]
        stu[te] = char().fit(T.text.values[trc], pl[trc]).predict_proba(T.text.values[te])[:, 1]
    sc['TEACH'], sc['STUDENT'] = teach, stu
    sc['M'] = (pr(stu) + teach + pr(sc['CHAR'])) / 3
    hum = T.label.values == 0
    for g, c in T[T.label == 1].gen.value_counts().items():
        if c < 15: continue
        m = hum | (T.gen.values == g)
        rows.append(dict(dir=name, gen=g, n=int(c), **{k: roc_auc_score(T.label.values[m], v[m]) for k, v in sc.items()}))
R = pd.DataFrame(rows); meth = ['CHAR', 'LIK', 'FDG', 'BINO', 'TEACH', 'STUDENT', 'M']
mac = R[meth].mean(); per_dir = R.groupby('dir')[meth].mean()
base = ['CHAR', 'LIK', 'FDG', 'BINO']; best = max(base, key=lambda k: mac[k])
d = (R.M - R[best]).values; rng = np.random.default_rng(0)
bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
dir_gain = (per_dir.M - per_dir[best]).round(4).to_dict()
L_go = mac.CHAR <= 0.85 and mac[best] <= 0.90
M_go = d.mean() >= 0.04 and lo > 0 and all(v > 0 for v in dir_gain.values())
out = dict(per=R.round(4).to_dict('records'), macro=mac.round(4).to_dict(), per_dir=per_dir.round(4).to_dict('index'),
           best_baseline=best, L='GO' if L_go else 'NO-GO',
           M=dict(gain=round(float(d.mean()), 4), ci=[round(float(lo), 4), round(float(hi), 4)], dir_gain=dir_gain, verdict='GO' if M_go else 'NO-GO'))
print(R.round(3).to_string(index=False)); print('macro', out['macro']); print(per_dir.round(3).to_string())
print('best', best, 'L', out['L'], 'M', out['M'])
json.dump(out, open('results/lm_transfer_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
