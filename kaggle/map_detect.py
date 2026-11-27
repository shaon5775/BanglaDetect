# Paper 11 — detector MAP on public Bangla data (prereg_MAP_detect.md). Kaggle GPU T4, internet ON.
import os, re, json, time, random, subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'openpyxl'], check=False)
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import roc_auc_score
t0 = time.time()
W = '/kaggle/working' if os.path.isdir('/kaggle/working') else './out'
os.makedirs(W, exist_ok=True)
SMOKE = os.environ.get('SMOKE') == '1'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
OBS = os.environ.get('OBS', 'Qwen/Qwen3-1.7B-Base'); PERF = os.environ.get('PERF', 'Qwen/Qwen3-1.7B')
NW = 80
URL = 'https://data.mendeley.com/public-files/datasets/tvtm9tkvdn/files/acb68616-3a66-475f-84ef-1f1f6434494c/file_downloaded'
path = os.environ.get('LOCAL_XLSX') or f'{W}/mendeley.xlsx'
if not os.path.exists(path):
    subprocess.run(['wget', '-q', '-O', path, URL], check=True)
df = pd.read_excel(path)
df = df[['source_text', 'Source', 'Source Name']].dropna(subset=['source_text'])
df['label'] = (df.Source == 'AI').astype(int)
df['gen'] = np.where(df.label == 1, df['Source Name'].astype(str), df.Source.astype(str))
GLOSS = re.compile(r'\s*\([^()]*[A-Za-z][^()]*\)')
def prep(s, clean):
    s = str(s)
    if clean: s = GLOSS.sub('', s)
    w = s.split()
    return ' '.join(w[:NW]) if len(w) >= NW else None
rows = []
for clean in (False, True):
    for _, r in df.iterrows():
        t = prep(r.source_text, clean)
        if t: rows.append(dict(clean=clean, text=t, label=r.label, gen=r.gen))
D = pd.DataFrame(rows)
if SMOKE: D = pd.concat([D[(D.clean) & (D.label == l)].head(4) for l in (0, 1)] + [D[(~D.clean) & (D.label == l)].head(4) for l in (0, 1)])
print('texts', D.groupby(['clean', 'label']).size().to_dict(), round(time.time() - t0), flush=True)

tok = AutoTokenizer.from_pretrained(OBS)
dt = torch.float16 if dev == 'cuda' else torch.float32
obs = AutoModelForCausalLM.from_pretrained(OBS, torch_dtype=dt).to(dev).eval()
perf = AutoModelForCausalLM.from_pretrained(PERF, torch_dtype=dt).to(dev).eval()

def stats(text):
    ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids[:, :1024].to(dev)
    with torch.no_grad():
        lo = obs(ids).logits[0, :-1].float(); lp_ = perf(ids).logits[0, :-1].float()
    lpo = torch.log_softmax(lo, -1); po = lpo.exp(); pp = torch.softmax(lp_, -1)
    tgt = ids[0, 1:]
    logp = lpo.gather(1, tgt[:, None])[:, 0]
    mu = (po * lpo).sum(-1); var = (po * lpo ** 2).sum(-1) - mu ** 2
    xent = -(pp * lpo).sum(-1)
    rank = (lo > lo.gather(1, tgt[:, None])).sum(-1).float() + 1
    return dict(LL=logp.mean().item(), FDG=((logp.sum() - mu.sum()) / torch.sqrt(var.sum())).item(),
                BINO=(logp.mean() / xent.mean()).item(), LRANK=-torch.log(rank).mean().item())

def shuf(t, seed):
    w = t.split(); random.Random(seed).shuffle(w); return ' '.join(w)
out = []
for i, r in enumerate(D.itertuples()):
    s = stats(r.text); s['LUM'] = s['LL'] - stats(shuf(r.text, i))['LL']
    out.append(s)
    if i % 500 == 0: print('scored', i, '/', len(D), round(time.time() - t0), flush=True)
S = pd.concat([D.reset_index(drop=True), pd.DataFrame(out)], axis=1)
S.to_csv(f'{W}/map_scores.csv', index=False)
DET = ['LL', 'FDG', 'BINO', 'LRANK', 'LUM']
res = {}
for clean in (False, True):
    X = S[S.clean == clean]
    res[f'clean={clean}'] = {d: round(float(roc_auc_score(X.label, X[d])), 4) for d in DET}
    hum = X[X.label == 0]
    per = {}
    for g, Gd in X[X.label == 1].groupby('gen'):
        if len(Gd) >= (2 if SMOKE else 60):
            Y = pd.concat([hum, Gd])
            per[g] = {d: round(float(roc_auc_score(Y.label, Y[d])), 3) for d in DET} | {'n': len(Gd)}
    res[f'per_gen clean={clean}'] = per
    ai = X[X.label == 1]
    res[f'per_human clean={clean}'] = {h: {d: round(float(roc_auc_score(pd.concat([Hd, ai]).label, pd.concat([Hd, ai])[d])), 3) for d in DET}
                                       for h, Hd in hum.groupby('gen')}
for k, v in res.items():
    print('\n', k); print(json.dumps(v, ensure_ascii=False, indent=0)[:3000])
C = res['clean=True']; best = max(C.values())
weak = [g for g, v in res['per_gen clean=True'].items() if max(v[d] for d in DET) < 0.85]
gap = best < 0.90 or len(weak) >= 3
print('\nbest cleaned AUROC', best, '| generators with best < 0.85:', weak, '| GAP REAL:', gap)
json.dump(dict(res=res, best=best, weak=weak, gap=gap), open(f'{W}/map_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('done in', round(time.time() - t0), 's')
