# Paper 11 — CLC CONFIRMATION (prereg_CLC_confirm.md). Kaggle GPU T4, internet ON.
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
NW = 80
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

def strat(ai_pool, n, seed, minimum):
    counts = ai_pool.gen.value_counts()
    alloc = {g: min(c, max(minimum, int(round(n * c / len(ai_pool))))) for g, c in counts.items()}
    while sum(alloc.values()) > n:
        g = max(alloc, key=alloc.get); alloc[g] -= 1
    return pd.concat([ai_pool[ai_pool.gen == g].sample(k, random_state=seed) for g, k in alloc.items() if k > 0])

# --- reproduce pilot sample exactly (seed 0) -> reference humans + exclusion
p_h = df[df.label == 0].sample(500, random_state=0)
p_a = strat(df[df.label == 1], 500, 0, 20)
used = set(p_h.index) | set(p_a.index)
rest = df.drop(index=list(used))
NH, NA = (4, 4) if SMOKE else (1500, 1500)
t_h = rest[rest.label == 0].sample(NH, random_state=1)
t_a = strat(rest[rest.label == 1], NA, 1, 1 if SMOKE else 15)
ref = p_h.head(6) if SMOKE else p_h
ref = ref.assign(split='ref'); test = pd.concat([t_h, t_a]).assign(split='test')
D = pd.concat([ref, test]).reset_index(drop=True)
print('ref', len(ref), 'test', test.label.value_counts().to_dict(), 'gens', t_a.gen.value_counts().to_dict(), round(time.time() - t0), flush=True)

mtok = AutoTokenizer.from_pretrained(MT)
mt = AutoModelForSeq2SeqLM.from_pretrained(MT, torch_dtype=torch.float16 if dev == 'cuda' else torch.float32).to(dev).eval()
def translate(texts, src, tgt, B=16):
    mtok.src_lang = src; out = []
    for i in range(0, len(texts), B):
        enc = mtok(texts[i:i + B], return_tensors='pt', padding=True, truncation=True, max_length=256).to(dev)
        with torch.no_grad():
            g = mt.generate(**enc, forced_bos_token_id=mtok.convert_tokens_to_ids(tgt), num_beams=4, max_length=256)
        out += mtok.batch_decode(g, skip_special_tokens=True)
        if i % 800 == 0: print(src, '->', tgt, i, round(time.time() - t0), flush=True)
    return out
en = translate(D.text.tolist(), 'ben_Beng', 'eng_Latn')
back = translate(en, 'eng_Latn', 'ben_Beng')
D['en'] = en; D['back'] = back
D['CLC'] = [sacrebleu.sentence_chrf(b, [o]).score for o, b in zip(D.text, D.back)]
del mt; torch.cuda.empty_cache() if dev == 'cuda' else None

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
    if i % 500 == 0: print('scored', i, '/', len(D), round(time.time() - t0), flush=True)
D = pd.concat([D, pd.DataFrame(rows)], axis=1)
R = D[D.split == 'ref']; T = D[D.split == 'test'].copy()
pct = lambda col: np.searchsorted(np.sort(R[col].values), T[col].values, side='right') / len(R)
T['RTFUSE'] = (pct('CLC') + pct('FDG')) / 2
BASE = ['LL', 'FDG', 'BINO', 'LRANK', 'LUM', 'CLC']
y = T.label.values
auc = {k: float(roc_auc_score(y, T[k])) for k in BASE + ['RTFUSE']}
best = max(BASE, key=lambda k: auc[k])
rng = np.random.default_rng(0); g = []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y))
    if y[i].min() == y[i].max(): continue
    g.append(roc_auc_score(y[i], T.RTFUSE.values[i]) - roc_auc_score(y[i], T[best].values[i]))
lo, hi = np.percentile(g, [2.5, 97.5])
H = T[T.label == 0]; per = {}
for gname, G in T[T.label == 1].groupby('gen'):
    if len(G) >= (1 if SMOKE else 30):
        Y = pd.concat([H, G])
        per[gname] = {k: round(float(roc_auc_score(Y.label, Y[k])), 3) for k in ['RTFUSE', 'FDG', 'CLC', 'BINO']} | {'n': len(G)}
wins = sum(v['RTFUSE'] >= v['FDG'] for v in per.values())
g1 = auc['RTFUSE'] >= auc[best] + 0.04; g2 = lo > 0; g3 = wins >= 0.6 * max(1, len(per))
print('\nHELD-OUT AUROC:', {k: round(v, 4) for k, v in auc.items()}, '| best single', best)
print(f'RTFUSE - {best}: {auc["RTFUSE"] - auc[best]:+.4f}  CI [{lo:.4f}, {hi:.4f}]  wins vs FDG {wins}/{len(per)}')
print('per generator:', json.dumps(per, ensure_ascii=False))
print('G1', g1, 'G2', g2, 'G3', g3, 'VERDICT:', 'GO' if (g1 and g2 and g3) else 'NO-GO')
D.to_csv(f'{W}/clc_confirm_rows.csv', index=False)
json.dump(dict(auc=auc, best=best, ci=[lo, hi], per=per, wins=wins, verdict='GO' if (g1 and g2 and g3) else 'NO-GO'),
          open(f'{W}/clc_confirm_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('done in', round(time.time() - t0), 's')
