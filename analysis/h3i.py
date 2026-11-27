# Paper 11 — H3 + I analysis (prereg_H3_I.md). Local, on data/h3_rows.csv (Kaggle paper11-h3 output).
import sys, re, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.stdout.reconfigure(encoding='utf-8')
path = sys.argv[1] if len(sys.argv) > 1 else 'data/h3_rows.csv'
S = pd.read_csv(path)
B = pd.read_csv('data/map_scores.csv.gz'); B = B[B.clean == True].drop_duplicates('text')
K = ['LL', 'FDG', 'BINO', 'LRANK', 'LUM']
S = S.merge(B[['text'] + K].rename(columns={k: k + '_17' for k in K}), on='text', how='left').reset_index(drop=True)
assert S[[k + '_17' for k in K]].notna().all().all(), 'missing 1.7B features'
F10 = [k + '_8' for k in K] + [k + '_17' for k in K]; F11 = F10 + ['CLC']
def rate(pat, t):
    return len(re.findall(pat, t)) / max(1, len(t.split()))
FP = re.compile(r'(?<!\S)(আমি|আমরা|আমাদের|আমার|আমাকে)(?!\S)')
RV = re.compile(r'(বলেন|জানান|করেছেন|তিনি|জানিয়েছেন|বলেছেন)')
G = pd.DataFrame({
    'dig': S.text.map(lambda t: rate(r'[0-9০-৯]', t)), 'brk': S.text.map(lambda t: rate(r'[()]', t)),
    'dash': S.text.map(lambda t: rate('[–—]', t)), 'quo': S.text.map(lambda t: rate('[‘’“”"\']', t)),
    'com': S.text.map(lambda t: rate(',', t)), 'qm': S.text.map(lambda t: rate(r'\?', t)),
    'fp': S.text.map(lambda t: len(FP.findall(t)) / max(1, len(t.split()))), 'rv': S.text.map(lambda t: rate(RV, t)),
    'wl': S.text.map(lambda t: np.mean([len(w) for w in t.split()])), 'ttr': S.text.map(lambda t: len(set(t.split())) / len(t.split()))})
GF = list(G.columns); S = pd.concat([S, G], axis=1)
print('zero-shot on G2 set:', {f: round(roc_auc_score(S.label, S[f]), 4) for f in F11})
H_ = S[S.label == 0]
gens = [g for g, c in S[S.label == 1].gen.value_counts().items() if c >= 15]
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000))
rows = []
for gi, g in enumerate(sorted(gens)):
    th = H_.sample(frac=0.25, random_state=gi).index
    te = S.index[(S.gen == g) & (S.label == 1)].union(th)
    tr = S.index.difference(te).difference(S.index[S.gen == g])
    htr = tr[S.label[tr] == 0]
    R = pd.DataFrame(index=S.index)
    for f in F11:
        R[f] = S[f] - LinearRegression().fit(S.loc[htr, GF], S.loc[htr, f]).predict(S[GF])
    ytr, yte = S.label[tr].values, S.label[te].values
    fit = lambda X, cols: mk().fit(X.loc[tr, cols], ytr).predict_proba(X.loc[te, cols])[:, 1]
    rows.append(dict(gen=g, n=int((S.gen[te] == g).sum()), FDG8=roc_auc_score(yte, S.FDG_8[te]), BINO8=roc_auc_score(yte, S.BINO_8[te]),
                     RAW=roc_auc_score(yte, fit(S, F10)), H3=roc_auc_score(yte, fit(R, F10)), I=roc_auc_score(yte, fit(R, F11))))
Rt = pd.DataFrame(rows); mac = Rt[['FDG8', 'BINO8', 'RAW', 'H3', 'I']].mean()
best = max(['FDG8', 'BINO8', 'RAW'], key=lambda k: mac[k]); rng = np.random.default_rng(0); out = {}
for k, ref in [('H3', best), ('I', best), ('I_vs_H3', 'H3')]:
    col = 'I' if k.startswith('I') else 'H3'
    d = (Rt[col] - Rt[ref]).values
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    out[k] = dict(gain=round(float(d.mean()), 4), ci=[round(float(lo), 4), round(float(hi), 4)],
                  verdict=('GO' if (d.mean() >= 0.04 and lo > 0) else 'NO-GO') if k != 'I_vs_H3' else 'info')
print(Rt.round(3).to_string(index=False)); print('macro', mac.round(4).to_dict(), 'best baseline', best); print(out)
json.dump(dict(per=Rt.round(4).to_dict('records'), macro=mac.round(4).to_dict(), best=best, **out),
          open('results/h3i_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
