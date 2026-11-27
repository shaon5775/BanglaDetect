# Paper 11 — TYP pilot (prereg_TYP_pilot.md): two-sided typicality on MAP scores. Light CPU job.
import sys, json
import numpy as np, pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
S = pd.read_csv(sys.argv[1])
S = S[S.clean.astype(str) == 'True'].reset_index(drop=True)
F = ['LL', 'FDG', 'BINO', 'LRANK', 'LUM']
S = S.dropna(subset=F)

def typ_scores(ref, test):
    X = ref[F].values
    lw = LedoitWolf().fit(X)
    d = test[F].values - lw.location_
    P = np.linalg.inv(lw.covariance_)
    maha = np.einsum('ij,jk,ik->i', d, P, d)
    z = np.abs((test.LL.values - ref.LL.mean()) / ref.LL.std())
    return maha, z

def run(ref, test, tag):
    maha, z = typ_scores(ref, test)
    T = test.copy(); T['TYP'] = maha; T['TYP1'] = z
    y = T.label.values
    auc = {k: float(roc_auc_score(y, T[k])) for k in F + ['TYP', 'TYP1']}
    oracle = {k: max(auc[k], 1 - auc[k]) for k in F}
    best = max(F, key=lambda k: auc[k])
    rng = np.random.default_rng(0); gains = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        gains.append(roc_auc_score(y[i], T.TYP.values[i]) - roc_auc_score(y[i], T[best].values[i]))
    lo, hi = np.percentile(gains, [2.5, 97.5])
    H = T[T.label == 0]; per = {}
    for g, G in T[T.label == 1].groupby('gen'):
        Y = pd.concat([H, G])
        per[g] = dict(n=len(G), TYP=round(roc_auc_score(Y.label, Y.TYP), 3),
                      BEST=round(roc_auc_score(Y.label, Y[best]), 3), TYP1=round(roc_auc_score(Y.label, Y.TYP1), 3))
    wins = sum(v['TYP'] > v['BEST'] for v in per.values())
    print(f'\n== {tag}: test humans {len(H)}, AI {int(y.sum())}')
    print('AUROC', {k: round(v, 4) for k, v in auc.items()}, '| best one-sided', best)
    print('oracle sign-flip (uses labels, not a rival)', {k: round(v, 3) for k, v in oracle.items()})
    print(f'TYP - {best}: {auc["TYP"] - auc[best]:+.4f}  CI [{lo:.4f}, {hi:.4f}]  wins {wins}/{len(per)} generators')
    print('per generator', json.dumps(per))
    return dict(auc=auc, best=best, ci=[lo, hi], wins=wins, ngen=len(per), per=per)

hum = S[S.label == 0]; ai = S[S.label == 1]
ref = hum.sample(frac=0.5, random_state=0); th = hum.drop(ref.index)
main = run(ref, pd.concat([th, ai]), 'MAIN random 50% human reference')
g1 = main['auc']['TYP'] >= main['auc'][main['best']] + 0.05; g2 = main['ci'][0] > 0; g3 = main['wins'] >= 6
print('\nG1', g1, 'G2', g2, 'G3', g3, 'VERDICT:', 'GO' if (g1 and g2 and g3) else 'NO-GO')
dom = run(hum[hum.gen == 'wiki'], pd.concat([hum[hum.gen == 'ittefaq'], ai]), 'DOMAIN reference=Wikipedia, test humans=news (reported)')
json.dump(dict(main=main, domain=dom, verdict='GO' if (g1 and g2 and g3) else 'NO-GO'), open(sys.argv[2], 'w'), indent=1)
