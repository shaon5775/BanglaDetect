# Paper 11 — V confirm analysis (prereg_V_confirm.md). Usage: python v_eval.py data/v_rows.csv
import sys, json
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding='utf-8')
T = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'data/v_rows.csv')
T['label'] = (T.gen != 'human').astype(int)
pr = lambda x: rankdata(x) / len(x)
def scores(T):
    s = {k: T[k].values for k in ['LL_8', 'FDG_8', 'BINO_8', 'LRANK_8', 'QT']}; s['CLC_eng'] = T.CLC_eng.values
    s['MPC'] = (pr(T.CLC_eng) + pr(T.CLC_hin) + pr(T.CLC_fra)) / 3
    s['P'] = (pr(T.BINO_8) + pr(T.FDG_8) + s['MPC']) / 3
    s['R'] = (pr(T.BINO_8) + pr(T.FDG_8) + pr(T.QT) + s['MPC']) / 4
    return s
def macro(T):
    s = scores(T); y = T.label.values; hum = y == 0; rows = []
    for g in sorted(T.gen[T.label == 1].unique()):
        m = hum | (T.gen.values == g)
        rows.append(dict(gen=g, n=int((T.gen == g).sum()), **{k: roc_auc_score(y[m], v[m]) for k, v in s.items()}))
    return pd.DataFrame(rows)
R = macro(T); mac = R.drop(columns=['gen', 'n']).mean()
lit = ['LL_8', 'FDG_8', 'BINO_8', 'LRANK_8', 'CLC_eng']; best = max(lit, key=lambda k: mac[k])
rng = np.random.default_rng(0); groups = [np.where(T.gen.values == g)[0] for g in T.gen.unique()]; bs = {'P': [], 'R': []}
for _ in range(2000):
    idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]); Rb = macro(T.iloc[idx].reset_index(drop=True)).drop(columns=['gen', 'n']).mean()
    for m in bs: bs[m].append(Rb[m] - Rb[best])
out = {}
for m in ['P', 'R']:
    lo, hi = np.percentile(bs[m], [2.5, 97.5]); g = float(mac[m] - mac[best])
    v = 'CONFIRMED' if (g > 0 and lo > 0) else ('CONFIRMED-NI' if (mac[best] >= 0.95 and lo > -0.01) else 'NOT CONFIRMED')
    out[m] = dict(macro=round(float(mac[m]), 4), gain=round(g, 4), ci=[round(float(lo), 4), round(float(hi), 4)], verdict=v)
print(R.round(3).to_string(index=False)); print('macro', mac.round(4).to_dict()); print('best', best, out)
json.dump(dict(per=R.round(4).to_dict('records'), macro=mac.round(4).to_dict(), best=best, **out),
          open('results/v_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
