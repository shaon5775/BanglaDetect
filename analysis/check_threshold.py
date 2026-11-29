# Post-hoc check for the integration paragraph: threshold from a human-only reference pool -> false-alarm rate on new humans.
import sys, json
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
G = pd.read_csv('data/g2_matched.csv')
H = pd.read_csv('data/h3_rows.csv').drop_duplicates('text'); P = pd.read_csv('data/pq_rows.csv').drop_duplicates('text')
T = G.merge(H[['text', 'FDG_8', 'BINO_8']], on='text').merge(P[['text', 'CLC_eng', 'CLC_hin', 'CLC_fra']], on='text')
def P_ref(D, Rf):
    r = lambda c: np.searchsorted(np.sort(Rf[c].values), D[c].values, side='right') / len(Rf)
    return (r('BINO_8') + r('FDG_8') + (r('CLC_eng') + r('CLC_hin') + r('CLC_fra')) / 3) / 3
rng = np.random.default_rng(0); fpr, tpr = [], []
hum = np.where(T.label.values == 0)[0]; ai = np.where(T.label.values == 1)[0]
for rep in range(200):
    h = hum.copy(); rng.shuffle(h); pool, newh = T.iloc[h[:len(h) // 2]], T.iloc[h[len(h) // 2:]]
    thr = np.quantile(P_ref(pool, pool), 0.95)
    fpr.append(float((P_ref(newh, pool) > thr).mean())); tpr.append(float((P_ref(T.iloc[ai], pool) > thr).mean()))
out = dict(fpr_mean=round(np.mean(fpr), 4), fpr_p5_p95=[round(float(np.percentile(fpr, 5)), 4), round(float(np.percentile(fpr, 95)), 4)],
           tpr_mean_pooled=round(np.mean(tpr), 4))
json.dump(out, open('check_threshold_summary.json', 'w'), indent=1); print(out)
