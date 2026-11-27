# Paper 11 — MAP-8B (prereg_MAP8B.md). Kaggle GPU T4, internet ON.
import os, re, json, time, random, subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'openpyxl', 'bitsandbytes'], check=False)
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM
from sklearn.metrics import roc_auc_score
t0 = time.time()
W = '/kaggle/working' if os.path.isdir('/kaggle/working') else './out'
os.makedirs(W, exist_ok=True)
SMOKE = os.environ.get('SMOKE') == '1'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
OBS = os.environ.get('OBS', 'Qwen/Qwen3-8B-Base'); PERF = os.environ.get('PERF', 'Qwen/Qwen3-8B')
MT = 'facebook/nllb-200-distilled-600M'
NW, NH, NA = 80, (4 if SMOKE else 800), (4 if SMOKE else 800)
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

# ---------------- baselines
tok = AutoTokenizer.from_pretrained(OBS)
dt = torch.float16 if dev == 'cuda' else torch.float32
from transformers import BitsAndBytesConfig
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)
obs = AutoModelForCausalLM.from_pretrained(OBS, quantization_config=q, device_map={'': 0}).eval()
perf = AutoModelForCausalLM.from_pretrained(PERF, quantization_config=q, device_map={'': 1 if torch.cuda.device_count() > 1 else 0}).eval()
def stats(text):
    ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids[:, :1024]
    with torch.no_grad():
        lo = obs(ids.to(obs.device)).logits[0, :-1].float().to('cuda:0'); lp_ = perf(ids.to(perf.device)).logits[0, :-1].float().to('cuda:0')
    ids = ids.to('cuda:0')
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
auc = {k: float(roc_auc_score(D.label, D[k])) for k in BASE}
best = max(BASE, key=lambda k: auc[k])
H = D[D.label == 0]; per = {}
for g, G in D[D.label == 1].groupby('gen'):
    if len(G) >= (1 if SMOKE else 20):
        Y = pd.concat([H, G]); per[g] = {k: round(float(roc_auc_score(Y.label, Y[k])), 3) for k in BASE} | {'n': len(G)}
inv = sum(v['LL'] < 0.5 for v in per.values())
print('8B AUROC:', {k: round(v, 4) for k, v in auc.items()}, '| best', best)
print('per generator:', json.dumps(per, ensure_ascii=False))
print('generators with LL AUROC < 0.5 (polarity inversion):', inv, 'of', len(per))
verdict = 'SCORER-BOTTLENECK (>=0.80)' if auc[best] >= 0.80 else 'LIKELIHOOD-WEAK (<0.80)'
print('GATE:', verdict)
D.to_csv(f'{W}/map8b_rows.csv', index=False)
json.dump(dict(auc=auc, best=best, per=per, inversions=inv, verdict=verdict), open(f'{W}/map8b_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('done in', round(time.time() - t0), 's')
