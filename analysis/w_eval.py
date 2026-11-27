# Paper 11 — W paraphrase-attack analysis (prereg_W_X.md). Usage: python w_eval.py data/w_scored.csv
import sys, json
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding='utf-8')
pr = lambda x: rankdata(x) / len(x)
K = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'data/w_scored.csv')
G = pd.read_csv('data/g2_matched.csv')
H = pd.read_csv('data/h3_rows.csv').drop_duplicates('text'); P = pd.read_csv('data/pq_rows.csv').drop_duplicates('text')
F = G.merge(H[['text', 'LL_8', 'FDG_8', 'BINO_8', 'LRANK_8']], on='text').merge(P[['text', 'QT', 'CLC_eng', 'CLC_hin', 'CLC_fra']], on='text')
cols = ['LL_8', 'FDG_8', 'BINO_8', 'LRANK_8', 'QT', 'CLC_eng', 'CLC_hin', 'CLC_fra']
hum = F[F.label == 0][['gen', 'label'] + cols]
if len(sys.argv) > 2:  # W2: length-matched human texts re-scored (prereg_W_X.md, W2)
    hum = pd.read_csv(sys.argv[2]).assign(label=0)[['gen', 'label'] + cols]
    assert len(hum) == 611 and hum.notna().all().all()
orig = F[(F.label == 1) & F.text.isin(K.text)][['gen', 'label'] + cols]      # same kept items, original text
para = K.assign(label=1)[['gen', 'label'] + cols]


def scores(T):
    s = {k: T[k].values for k in ['LL_8', 'FDG_8', 'BINO_8', 'LRANK_8', 'QT', 'CLC_eng']}
    s['MPC'] = (pr(T.CLC_eng) + pr(T.CLC_hin) + pr(T.CLC_fra)) / 3
    s['P'] = (pr(T.BINO_8) + pr(T.FDG_8) + s['MPC']) / 3
    return s


def per_gen(T, gens):
    s = scores(T); y = T.label.values; h = y == 0
    return pd.DataFrame([dict(gen=g, **{k: roc_auc_score(y[h | (T.gen.values == g)], v[h | (T.gen.values == g)]) for k, v in s.items()}) for g in gens])


gens = [g for g, c in para.gen.value_counts().items() if c >= 15]
Ro = per_gen(pd.concat([hum, orig], ignore_index=True), gens)
Ra = per_gen(pd.concat([hum, para], ignore_index=True), gens)
mo, ma = Ro.drop(columns='gen').mean(), Ra.drop(columns='gen').mean()
rng = np.random.default_rng(0); idx = [rng.integers(0, len(Ra), len(Ra)) for _ in range(2000)]
d = (Ra['P'] - Ra['BINO_8']).values; b = [d[i].mean() for i in idx]; lo, hi = np.percentile(b, [2.5, 97.5])
out = dict(kept=int(len(K)), of=611, gens=gens, macro_original=mo.round(4).to_dict(), macro_attacked=ma.round(4).to_dict(),
           drop=(ma - mo).round(4).to_dict(), P_gain_vs_BINO8_attacked=dict(gain=round(float(d.mean()), 4), ci=[round(float(lo), 4), round(float(hi), 4)]),
           reading='P keeps advantage' if (d.mean() > 0 and lo > 0) else 'advantage not shown under paraphrase')
print(json.dumps(out, indent=1)); print(Ra.round(3).to_string(index=False))
json.dump(dict(per_attacked=Ra.round(4).to_dict('records'), per_original=Ro.round(4).to_dict('records'), **out),
          open('results/w2_summary.json' if len(sys.argv) > 2 else 'w_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
