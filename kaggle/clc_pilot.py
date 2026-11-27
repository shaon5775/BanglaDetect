# Paper 11 — CLC pilot (prereg_CLC_pilot.md). Kaggle GPU T4, internet ON.
import os, re, json, time, random, subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'openpyxl', 'sacrebleu'], check=False)
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM
from sklearn.metrics import roc_auc_score
import sacrebleu
t0 = time.time()
W = '/kaggle/working' if os.path.isdir('/kaggle/working') else './out'
os.makedirs(W, exist_ok=True)
SMOKE = os.environ.get('SMOKE') == '1'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
OBS = os.environ.get('OBS', 'Qwen/Qwen3-1.7B-Base'); PERF = os.environ.get('PERF', 'Qwen/Qwen3-1.7B')
MT = 'facebook/nllb-200-distilled-600M'
NW, NH, NA = 80, (4 if SMOKE else 500), (4 if SMOKE else 500)
URL = 'https://data.mendeley.com/public-files/datasets/tvtm9tkvdn/files/acb68616-3a66-475f-84ef-1f1f6434494c/file_downloaded'
path = os.environ.get('LOCAL_XLSX') or f'{W}/mendeley.xlsx'
if not os.path.exists(path):
    subprocess.run(['wget', '-q', '-O', path, URL], check=True)
df = pd.read_excel(path)[['source_text', 'Source', 'Source Name']].dropna(subset=['source_text'])
df['label'] = (df.Source == 'AI').astype(int)
df['gen'] = np.where(df.label == 1, df['Source Name'].astype(str), df.Source.astype(str))
GLOSS = re.compile(r'\s*\([^()]*[A-Za-z][^()]*\)')
def prep(s):
    w = GLOSS.sub('', str(s)).split()
    return ' '.join(w[:NW]) if len(w) >= NW else None
df['text'] = df.source_text.map(prep)
df = df.dropna(subset=['text'])
hum = df[df.label == 0].sample(NH, random_state=0)
ai_all = df[df.label == 1]
# proportional stratified AI sample, at least 20 per generator where available
counts = ai_all.gen.value_counts()
alloc = {g: min(c, max(20 if not SMOKE else 1, int(round(NA * c / len(ai_all))))) for g, c in counts.items()}
while sum(alloc.values()) > NA:
    g = max(alloc, key=alloc.get); alloc[g] -= 1
ai = pd.concat([ai_all[ai_all.gen == g].sample(n, random_state=0) for g, n in alloc.items() if n > 0])
D = pd.concat([hum, ai]).reset_index(drop=True)
print('sample', D.label.value_counts().to_dict(), 'generators', ai.gen.value_counts().to_dict(), round(time.time() - t0), flush=True)

# ---------------- CLC: round-trip MT
mtok = AutoTokenizer.from_pretrained(MT)
mt = AutoModelForSeq2SeqLM.from_pretrained(MT, torch_dtype=torch.float16 if dev == 'cuda' else torch.float32).to(dev).eval()
def translate(texts, src, tgt, B=16):
    mtok.src_lang = src
    out = []
    for i in range(0, len(texts), B):
        enc = mtok(texts[i:i + B], return_tensors='pt', padding=True, truncation=True, max_length=256).to(dev)
        with torch.no_grad():
            g = mt.generate(**enc, forced_bos_token_id=mtok.convert_tokens_to_ids(tgt), num_beams=4, max_length=256)
        out += mtok.batch_decode(g, skip_special_tokens=True)
    return out
en = translate(D.text.tolist(), 'ben_Beng', 'eng_Latn')
print('bn->en done', round(time.time() - t0), flush=True)
back = translate(en, 'eng_Latn', 'ben_Beng')
print('en->bn done', round(time.time() - t0), flush=True)
D['en'] = en; D['back'] = back
D['CLC'] = [sacrebleu.sentence_chrf(b, [o]).score for o, b in zip(D.text, D.back)]
del mt; torch.cuda.empty_cache() if dev == 'cuda' else None

# ---------------- baselines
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
rows = []
for i, t in enumerate(D.text):
    s = stats(t); s['LUM'] = s['LL'] - stats(shuf(t, i))['LL']; rows.append(s)
    if i % 200 == 0: print('scored', i, round(time.time() - t0), flush=True)
D = pd.concat([D, pd.DataFrame(rows)], axis=1)
BASE = ['LL', 'FDG', 'BINO', 'LRANK', 'LUM']
auc = {k: float(roc_auc_score(D.label, D[k])) for k in BASE + ['CLC']}
best = max(BASE, key=lambda k: auc[k])
rk = lambda v: pd.Series(v).rank(pct=True).values
D['COMBO'] = (rk(D.CLC) + rk(D[best])) / 2
auc['COMBO'] = float(roc_auc_score(D.label, D.COMBO))
y = D.label.values
rng = np.random.default_rng(0)
def boot(a, b):
    g = []
    for _ in range(2000):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max(): continue
        g.append(roc_auc_score(y[idx], D[a].values[idx]) - roc_auc_score(y[idx], D[b].values[idx]))
    return np.percentile(g, [2.5, 97.5])
ci = boot('CLC', best); ci_c = boot('COMBO', best)
per = {}
H = D[D.label == 0]
for g, G in D[D.label == 1].groupby('gen'):
    if len(G) >= (1 if SMOKE else 30):
        Y = pd.concat([H, G])
        per[g] = dict(n=len(G), CLC=round(float(roc_auc_score(Y.label, Y.CLC)), 3), BEST=round(float(roc_auc_score(Y.label, Y[best])), 3))
g1 = auc['CLC'] >= auc[best] + 0.05 and ci[0] > 0 and all(v['CLC'] >= v['BEST'] - 0.03 for v in per.values())
g2 = auc['COMBO'] >= auc[best] + 0.05 and ci_c[0] > 0
print('\nAUROC:', {k: round(v, 4) for k, v in auc.items()}, '| best baseline', best)
print('CLC-best CI', np.round(ci, 4), '| COMBO-best CI', np.round(ci_c, 4))
print('per generator:', json.dumps(per, ensure_ascii=False))
print('mean chrF human %.1f AI %.1f' % (D[D.label == 0].CLC.mean(), D[D.label == 1].CLC.mean()))
verdict = 'GO' if g1 else ('COMPLEMENT-GO' if g2 else 'NO-GO')
print('VERDICT:', verdict)
D.to_csv(f'{W}/clc_rows.csv', index=False)
json.dump(dict(auc=auc, best=best, ci=list(ci), ci_combo=list(ci_c), per=per, verdict=verdict), open(f'{W}/clc_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('done in', round(time.time() - t0), 's')
