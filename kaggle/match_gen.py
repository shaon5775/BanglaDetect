# Paper 11 — E+F data: genre-matched Bangla pairs + detector features (prereg_MATCH_PMCT.md). Kaggle T4 x2, internet ON.
import os, re, json, time, random, subprocess, sys
SMOKE = os.environ.get('SMOKE') == '1'
if not SMOKE:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'openpyxl', 'bitsandbytes'], check=False)
import numpy as np, pandas as pd
t0 = time.time()
W = '/kaggle/working' if os.path.isdir('/kaggle/working') else './out'
os.makedirs(W, exist_ok=True)
N = int(os.environ.get('N', 6)) if SMOKE else 500
NP, NC = 25, 80
GENS = ['Qwen/Qwen2.5-7B-Instruct', 'unsloth/Meta-Llama-3.1-8B-Instruct', 'unsloth/gemma-2-9b-it']
OBS, PERF = 'Qwen/Qwen3-1.7B-Base', 'Qwen/Qwen3-1.7B'
GEN_BUDGET = 70 * 60  # seconds per generator
URL = 'https://data.mendeley.com/public-files/datasets/tvtm9tkvdn/files/acb68616-3a66-475f-84ef-1f1f6434494c/file_downloaded'
GLOSS = re.compile(r'\s*\([^()]*[A-Za-z][^()]*\)')
log = lambda *a: print(*a, round(time.time() - t0), flush=True)

# ---------------- data
if SMOKE:
    df = pd.read_csv(os.environ['LOCAL_CSV']); df = df[df.label == 0]
else:
    path = f'{W}/mendeley.xlsx'
    if not os.path.exists(path):
        subprocess.run(['wget', '-q', '-O', path, URL], check=True)
    df = pd.read_excel(path)[['source_text', 'Source']].dropna(subset=['source_text'])
    df = df[df.Source != 'AI']
df['w'] = df.source_text.map(lambda s: GLOSS.sub('', str(s)).split())
df = df[df.w.map(len) >= NP + NC].sample(N, random_state=7).reset_index(drop=True)
P = pd.DataFrame({'pid': range(N), 'prefix': df.w.map(lambda w: ' '.join(w[:NP])),
                  'human': df.w.map(lambda w: ' '.join(w[NP:NP + NC]))})
log('prefixes', len(P))

INSTR = ('নিচে একটি বাংলা লেখার শুরুটুকু দেওয়া হলো। একই বিষয়ে এবং একই লেখার ধরনে বাংলায় লেখাটি স্বাভাবিকভাবে '
         'চালিয়ে যান, অন্তত ১২০ শব্দ। শুরুর অংশটি আবার লিখবেন না; কোনো শিরোনাম, তালিকা বা ব্যাখ্যা দেবেন না — শুধু পরের অংশটি লিখুন।\n\nশুরু:\n')
BN = re.compile(r'[ঀ-৿]')

def clean(gen, prefix):
    s = re.sub(r'[*#_`>]+', ' ', gen)
    s = re.sub(r'^\s*(শুরু|পরের অংশ|চলমান অংশ)\s*[:：]', ' ', s)
    w = s.split(); pw = prefix.split()
    if len(w) >= 5 and w[:5] == pw[:5]:
        w = w[len(pw):]
    letters = [c for c in ' '.join(w) if c.isalpha()]
    bn = sum(bool(BN.match(c)) for c in letters) / max(1, len(letters))
    return (' '.join(w[:NC]) if len(w) >= NC else None), round(bn, 3)

rows = [dict(pid=r.pid, gen='human', text=r.human, prefix=r.prefix, bn=1.0, ok=True) for r in P.itertuples()]
if SMOKE:
    for g in GENS:
        for r in P.itertuples():
            words = r.human.split(); random.Random(r.pid).shuffle(words)
            txt, bn = clean(' '.join(words + words[:30]), r.prefix)
            rows.append(dict(pid=r.pid, gen=g.split('/')[-1], text=txt, prefix=r.prefix, bn=bn, ok=txt is not None and bn >= 0.85, raw=''))
else:
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch, gc
    from transformers import AutoTokenizer, AutoModelForCausalLM
    def gen_batch(m, tok, prompts, dev, max_new):
        oom = False
        try:
            enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to(dev)
            with torch.no_grad():
                o = m.generate(**enc, do_sample=True, temperature=0.7, top_p=0.95, max_new_tokens=max_new,
                               pad_token_id=tok.pad_token_id)
            return tok.batch_decode(o[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        except torch.cuda.OutOfMemoryError:
            oom = True
        # retry OUTSIDE the except block so the failed attempt's tensors are freed first
        enc = o = None; gc.collect(); torch.cuda.empty_cache()
        log('OOM at batch', len(prompts), '-> halving')
        if len(prompts) == 1: return ['']
        h = len(prompts) // 2
        return gen_batch(m, tok, prompts[:h], dev, max_new) + gen_batch(m, tok, prompts[h:], dev, max_new)
    def run_gen(g, gpu, out_rows):
        tg = time.time(); dev = 'cuda:0'
        try:
            tok = AutoTokenizer.from_pretrained(g); tok.padding_side = 'left'
            if tok.pad_token is None: tok.pad_token = tok.eos_token
            kw = dict(attn_implementation='eager') if 'gemma' in g else {}
            mm = {i: '12GiB' for i in range(torch.cuda.device_count())}
            m = AutoModelForCausalLM.from_pretrained(g, torch_dtype=torch.float16, device_map='auto', max_memory=mm, **kw).eval()
            tpw = np.mean([len(tok(h, add_special_tokens=False).input_ids) / len(h.split()) for h in P.human[:50]])
            max_new = int(1.15 * 95 * tpw) + 20
            log(g, dev, 'tokens/word', round(tpw, 2), 'max_new', max_new)
            prompts = [tok.apply_chat_template([{'role': 'user', 'content': INSTR + p}], tokenize=False, add_generation_prompt=True)
                       for p in P.prefix]
            B = 32; outs = []
            for i in range(0, len(prompts), B):
                if time.time() - tg > GEN_BUDGET:
                    log('time budget hit for', g, 'at', i); break
                outs += gen_batch(m, tok, prompts[i:i + B], dev, max_new)
                log(g, 'generated', len(outs))
            for r, raw in zip(P.itertuples(), outs):
                txt, bn = clean(raw, r.prefix)
                out_rows.append(dict(pid=r.pid, gen=g.split('/')[-1], text=txt, prefix=r.prefix, bn=bn,
                                     ok=txt is not None and bn >= 0.85, raw=raw))
            del m; torch.cuda.empty_cache()
        except Exception as e:
            log('GENERATOR FAILED', g, repr(e)[:300])
    one = os.environ.get('GEN_ONE')
    if one:  # worker process: one generator, then exit (frees ALL GPU memory)
        part = []; run_gen(one, 0, part)
        pd.DataFrame(part).to_csv(f'{W}/raw_{one.split("/")[-1]}.csv', index=False)
        sys.exit(0)
    for g in GENS:
        f = f'{W}/raw_{g.split("/")[-1]}.csv'
        if not os.path.exists(f):
            subprocess.run([sys.executable, os.path.abspath(__file__)], env={**os.environ, 'GEN_ONE': g})
        if os.path.exists(f) and os.path.getsize(f) > 10:
            rows += pd.read_csv(f).to_dict('records')
        else:
            log('NO OUTPUT for', g)
D = pd.DataFrame(rows)
log('kept per generator', D.groupby('gen').ok.agg(['sum', 'count']).to_dict())
D.to_csv(f'{W}/match_raw.csv', index=False)

# ---------------- features (Qwen3-1.7B)
K = D[D.ok].reset_index(drop=True)
FEATS = ['LL', 'FDG', 'BINO', 'LRANK', 'LUM', 'Q10', 'Q25', 'Q50', 'Q75', 'Q90', 'ENT', 'ENTSD', 'TOP1']
if SMOKE:
    rng = np.random.default_rng(0)
    for f in FEATS: K[f] = rng.normal(size=len(K))
else:
    tok = AutoTokenizer.from_pretrained(OBS)
    obs = AutoModelForCausalLM.from_pretrained(OBS, torch_dtype=torch.float16).to('cuda:0').eval()
    perf = AutoModelForCausalLM.from_pretrained(PERF, torch_dtype=torch.float16).to('cuda:1' if torch.cuda.device_count() > 1 else 'cuda:0').eval()
    def stats(text, full=True):
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids[:, :1024]
        with torch.no_grad():
            lo = obs(ids.to(obs.device)).logits[0, :-1].float()
            lp_ = perf(ids.to(perf.device)).logits[0, :-1].float().to(lo.device) if full else None
        ids = ids.to(lo.device); tgt = ids[0, 1:]
        lpo = torch.log_softmax(lo, -1); logp = lpo.gather(1, tgt[:, None])[:, 0]
        if not full: return dict(LL=logp.mean().item())
        po = lpo.exp(); pp = torch.softmax(lp_, -1)
        mu = (po * lpo).sum(-1); var = (po * lpo ** 2).sum(-1) - mu ** 2
        xent = -(pp * lpo).sum(-1); ent = -mu
        rank = (lo > lo.gather(1, tgt[:, None])).sum(-1).float() + 1
        qs = torch.quantile(logp, torch.tensor([.1, .25, .5, .75, .9], device=logp.device)).tolist()
        return dict(LL=logp.mean().item(), FDG=((logp.sum() - mu.sum()) / torch.sqrt(var.sum())).item(),
                    BINO=(logp.mean() / xent.mean()).item(), LRANK=-torch.log(rank).mean().item(),
                    Q10=qs[0], Q25=qs[1], Q50=qs[2], Q75=qs[3], Q90=qs[4], ENT=ent.mean().item(), ENTSD=ent.std().item(),
                    TOP1=(rank == 1).float().mean().item())
    feats = []
    for i, t in enumerate(K.text):
        s = stats(t); words = t.split(); random.Random(i).shuffle(words)
        s['LUM'] = s['LL'] - stats(' '.join(words), full=False)['LL']; feats.append(s)
        if i % 300 == 0: log('scored', i, '/', len(K))
    K = pd.concat([K, pd.DataFrame(feats)[FEATS]], axis=1)
K.drop(columns=['raw'], errors='ignore').to_csv(f'{W}/match_rows.csv', index=False)
from sklearn.metrics import roc_auc_score
for g, G in K[K.gen != 'human'].groupby('gen'):
    H = K[(K.gen == 'human') & K.pid.isin(G.pid)]; Y = pd.concat([H, G]); y = (Y.gen != 'human').astype(int)
    log('zero-shot', g, len(G), {f: round(roc_auc_score(y, Y[f]), 3) for f in ['LL', 'FDG', 'BINO', 'LRANK', 'LUM']})
log('done')
