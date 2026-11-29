# Paper 11 — analyses requested by REVIEW_1 (29 Nov 2026). Local, light (CPU, a few minutes). Post-review, not pre-registered.
# A overlap between open-model-set humans and G2 humans; B char model B->G2 with/without the overlapping humans (+ adaptation N);
# C P scored against an external reference pool (deployment); D text-level bootstrap + sign test; E CI of the genre-only AUROC on G2.
import sys, re, json
import numpy as np, pandas as pd
from scipy.stats import rankdata, binomtest
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, cross_val_predict
sys.stdout.reconfigure(encoding='utf-8')
out = {}
pr = lambda x: rankdata(x) / len(x)

# ---------------- G2 table with all scores (same merge as ablate.py)
G = pd.read_csv('data/g2_matched.csv')
H = pd.read_csv('data/h3_rows.csv').drop_duplicates('text'); P = pd.read_csv('data/pq_rows.csv').drop_duplicates('text')
T = G.merge(H[['text', 'FDG_8', 'BINO_8', 'CLC']], on='text').merge(P[['text', 'CLC_eng', 'CLC_hin', 'CLC_fra']], on='text')
assert len(T) == len(G)
y = T.label.values; hum = y == 0
gens = [g for g, c in T[y == 1].gen.value_counts().items() if c >= 15]
FAM = ['BINO_8', 'FDG_8', 'CLC_eng', 'CLC_hin', 'CLC_fra']

def P_batch(D):
    return (pr(D.BINO_8.values) + pr(D.FDG_8.values) + (pr(D.CLC_eng.values) + pr(D.CLC_hin.values) + pr(D.CLC_fra.values)) / 3) / 3
def P_ref(D, Rf):  # percentile rank of each score against a fixed reference pool Rf (empirical CDF)
    r = lambda c: np.searchsorted(np.sort(Rf[c].values), D[c].values, side='right') / len(Rf)
    return (r('BINO_8') + r('FDG_8') + (r('CLC_eng') + r('CLC_hin') + r('CLC_fra')) / 3) / 3
def macro(D, s):
    yy = D.label.values; hh = yy == 0
    return float(np.mean([roc_auc_score(yy[hh | (D.gen.values == g)], s[hh | (D.gen.values == g)]) for g in gens]))
def tpr_at(D, s, fpr=0.05):
    yy = D.label.values; hh = yy == 0; v = []
    for g in gens:
        m = hh | (D.gen.values == g); f, t, _ = roc_curve(yy[m], s[m]); v.append(np.interp(fpr, f, t))
    return float(np.mean(v))

T['P'] = P_batch(T)
out['check_P_batch_macro'] = round(macro(T, T.P.values), 4)  # should be 0.8561

# ---------------- A: overlap
S = pd.read_csv('data/match_rows.csv'); S = S[S.ok == True] if 'ok' in S else S
S = S.assign(label=(S.gen != 'human').astype(int)).drop_duplicates('text').reset_index(drop=True)
def sh(x, k=8):
    w = str(x).split(); return {' '.join(w[i:i + k]) for i in range(max(0, len(w) - k + 1))}
g2sh = set().union(*[sh(x) for x in T.text[hum]])
S['overlap'] = [(lab == 0) and bool(sh(x) & g2sh) for x, lab in zip(S.text, S.label)]
out['A_overlap_humans'] = int(S.overlap.sum()); out['A_open_set_humans'] = int((S.label == 0).sum())
out['A_overlap_ai'] = int(sum(bool(sh(x) & g2sh) for x, lab in zip(S.text, S.label) if lab == 1))

# ---------------- B: char model B->G2, with and without the overlapping humans; adaptation N as in no_adapt.py
char = lambda: make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 4), min_df=2, sublinear_tf=True, max_features=200000),
                             LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000))
folds = list(KFold(5, shuffle=True, random_state=0).split(T))
def crossfit(pl):
    o = np.zeros(len(T))
    for tr, te in folds:
        m = tr[~np.isnan(pl[tr])]; o[te] = char().fit(T.text.values[m], pl[m].astype(int)).predict_proba(T.text.values[te])[:, 1]
    return o
def top_bottom(score, frac):
    pl = np.full(len(score), np.nan); lo, hi = np.quantile(score, [frac, 1 - frac]); pl[score <= lo] = 0; pl[score >= hi] = 1; return pl
teach = (pr(T.BINO_8.values) + pr(T.FDG_8.values) + pr(T.CLC.values)) / 3
for name, Sx in [('full', S), ('no_overlap', S[~S.overlap])]:
    src = char().fit(Sx.text, Sx.label).predict_proba(T.text.values)[:, 1]
    s1 = crossfit(top_bottom(teach, 0.3)); c1 = (pr(s1) + teach + pr(src)) / 3
    s2 = crossfit(top_bottom(c1, 0.3)); N = (pr(s2) + teach + pr(src)) / 3
    out[f'B_{name}'] = dict(train_texts=int(len(Sx)), char=round(macro(T, src), 4), teacher=round(macro(T, teach), 4), adapted_N=round(macro(T, N), 4))

# ---------------- C: deployment — ranks against an external reference pool (2-fold split, 20 repeats)
rng = np.random.default_rng(0); res = {k: [] for k in ['batch', 'ref_human_only', 'ref_10pct_ai', 'ref_50pct_ai', 'ref_90pct_ai']}
tp = {k: [] for k in res}
for rep in range(20):
    half = np.zeros(len(T), bool)
    for lab in (0, 1):  # split humans and each generator's AI texts in half
        for g in T.gen[T.label == lab].unique():
            ii = np.where((T.label.values == lab) & (T.gen.values == g))[0]; rng.shuffle(ii); half[ii[:len(ii) // 2]] = True
    for ref_m, test_m in [(half, ~half), (~half, half)]:
        Rf, Te = T[ref_m], T[test_m].reset_index(drop=True)
        sb = P_batch(Te); res['batch'].append(macro(Te, sb)); tp['batch'].append(tpr_at(Te, sb))
        Rh, Ra = Rf[Rf.label == 0], Rf[Rf.label == 1]
        pools = {'ref_human_only': Rh}
        for k, share in [('ref_10pct_ai', 0.1), ('ref_50pct_ai', 0.5), ('ref_90pct_ai', 0.9)]:
            n_ai = min(len(Ra), int(round(len(Rh) * share / (1 - share)))) if share < 0.9 else len(Ra)
            n_h = len(Rh) if share < 0.9 else int(round(n_ai * (1 - share) / share))
            pools[k] = pd.concat([Rh.sample(n_h, random_state=rep), Ra.sample(n_ai, random_state=rep)])
        for k, Rp in pools.items():
            s = P_ref(Te, Rp); res[k].append(macro(Te, s)); tp[k].append(tpr_at(Te, s))
out['C_deployment'] = {k: dict(macro_auroc=round(float(np.mean(v)), 4), sd=round(float(np.std(v)), 4),
                               tpr_at_5pct_fpr=round(float(np.mean(tp[k])), 4)) for k, v in res.items()}

# ---------------- D: text-level stratified bootstrap of the macro gain P - BINO_8, and a sign test over generators
def per_gen(D, s, b):
    yy = D.label.values; hh = yy == 0
    return np.array([roc_auc_score(yy[hh | (D.gen.values == g)], s[hh | (D.gen.values == g)]) -
                     roc_auc_score(yy[hh | (D.gen.values == g)], b[hh | (D.gen.values == g)]) for g in gens])
d0 = per_gen(T, T.P.values, T.BINO_8.values)
groups = [np.where(hum)[0]] + [np.where((y == 1) & (T.gen.values == g))[0] for g in T.gen[y == 1].unique()]
bs = []
for i in range(2000):
    ii = np.concatenate([rng.choice(gr, len(gr)) for gr in groups]); D = T.iloc[ii].reset_index(drop=True)
    bs.append(per_gen(D, D.P.values, D.BINO_8.values).mean())   # P fixed per text (as in the paper's interval)
lo, hi = np.percentile(bs, [2.5, 97.5])
out['D_text_bootstrap'] = dict(gain=round(float(d0.mean()), 4), ci=[round(float(lo), 4), round(float(hi), 4)])
wins = int((d0 > 0).sum()); out['D_sign_test'] = dict(wins=wins, of=len(gens), p_two_sided=round(binomtest(wins, len(gens), 0.5).pvalue, 4))

# ---------------- E: genre-only AUROC on G2 with a bootstrap CI (features as in g2h2.py)
def rate(pat, t):
    w = max(1, len(t.split())); return len(re.findall(pat, t)) / w
FP = re.compile(r'(?<!\S)(আমি|আমরা|আমাদের|আমার|আমাকে)(?!\S)'); RV = re.compile(r'(বলেন|জানান|করেছেন|তিনি|জানিয়েছেন|বলেছেন)')
X = pd.DataFrame({'dig': T.text.map(lambda t: rate(r'[0-9০-৯]', t)), 'brk': T.text.map(lambda t: rate(r'[()]', t)),
                  'dash': T.text.map(lambda t: rate('[–—]', t)), 'quo': T.text.map(lambda t: rate('[‘’“”"\']', t)),
                  'com': T.text.map(lambda t: rate(',', t)), 'qm': T.text.map(lambda t: rate(r'\?', t)),
                  'fp': T.text.map(lambda t: len(FP.findall(t)) / max(1, len(t.split()))), 'rv': T.text.map(lambda t: rate(RV, t)),
                  'wl': T.text.map(lambda t: np.mean([len(w) for w in t.split()])), 'ttr': T.text.map(lambda t: len(set(t.split())) / len(t.split()))})
gp = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X, y, cv=5, method='predict_proba')[:, 1]
ga = roc_auc_score(y, gp); gb = []
for i in range(2000):
    ii = np.concatenate([rng.choice(np.where(y == 0)[0], hum.sum()), rng.choice(np.where(y == 1)[0], (~hum).sum())]); gb.append(roc_auc_score(y[ii], gp[ii]))
out['E_genre_only_G2'] = dict(auroc=round(float(ga), 4), ci=[round(float(np.percentile(gb, 2.5)), 4), round(float(np.percentile(gb, 97.5)), 4)])

json.dump(out, open('review_fix_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
