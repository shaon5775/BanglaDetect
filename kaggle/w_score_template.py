# Paper 11 — W paraphrase attack (prereg_W_X.md). Kaggle GPU T4 x2, internet ON. G2 AI texts embedded.
import io, gzip, base64, time, re, subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes', 'sacrebleu'], check=False)
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM, BitsAndBytesConfig
import sacrebleu
t0 = time.time(); W = '/kaggle/working'
log = lambda *a: print(*a, round(time.time() - t0), flush=True)
DATA = '__DATA__'
D = pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(DATA))))
log('AI texts', len(D))
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)

# ---- 1. paraphrase with Llama-3.1-8B-Instruct
PM = 'unsloth/Meta-Llama-3.1-8B-Instruct'
ptok = AutoTokenizer.from_pretrained(PM); ptok.padding_side = 'left'; ptok.pad_token = ptok.pad_token or ptok.eos_token
pm = AutoModelForCausalLM.from_pretrained(PM, quantization_config=q, device_map='auto').eval()
INS = ('Rewrite the following Bangla text in Bangla, in your own words. Keep the meaning but change the wording and '
       'sentence structure. Output only the rewritten Bangla text.\n\n')
prompts = [ptok.apply_chat_template([{'role': 'user', 'content': INS + t}], tokenize=False, add_generation_prompt=True) for t in D.text]
torch.manual_seed(0); out = []; B = 16
for i in range(0, len(prompts), B):
    enc = ptok(prompts[i:i + B], return_tensors='pt', padding=True, add_special_tokens=False).to(pm.device)
    with torch.no_grad():
        g = pm.generate(**enc, do_sample=True, temperature=0.7, top_p=0.95, max_new_tokens=512, pad_token_id=ptok.pad_token_id)
    out += ptok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    if i % 160 == 0: log('paraphrased', i + len(g), '/', len(prompts))
del pm; torch.cuda.empty_cache()
def clean(t):
    t = re.sub(r'[*#`>]+', ' ', t); t = re.sub(r'\s+', ' ', t).strip()
    return t
bn = lambda t: (lambda L: sum('ঀ' <= c <= '৿' for c in L) / max(1, len(L)))([c for c in t if c.isalpha()])
D['para'] = [clean(t) for t in out]
D['ok'] = [(bn(t) >= 0.85) and (len(t.split()) >= 40) for t in D.para]
D['para80'] = [' '.join(t.split()[:80]) for t in D.para]
D.to_csv(f'{W}/w_rows.csv', index=False); log('kept', int(D.ok.sum()), 'of', len(D))
K = D[D.ok].reset_index(drop=True)

# ---- 2. score kept paraphrases (identical to G2 pipeline)
OBS, PERF = 'Qwen/Qwen3-8B-Base', 'Qwen/Qwen3-8B'
tok = AutoTokenizer.from_pretrained(OBS)
obs = AutoModelForCausalLM.from_pretrained(OBS, quantization_config=q, device_map={'': 0}).eval()
perf = AutoModelForCausalLM.from_pretrained(PERF, quantization_config=q, device_map={'': 1 if torch.cuda.device_count() > 1 else 0}).eval()
rows = []
for i, t in enumerate(K.para80):
    ids = tok(t, return_tensors='pt', add_special_tokens=False).input_ids[:, :1024]
    with torch.no_grad():
        lo = obs(ids.to(obs.device)).logits[0, :-1].float().to('cuda:0'); lp_ = perf(ids.to(perf.device)).logits[0, :-1].float().to('cuda:0')
    ids = ids.to('cuda:0'); lpo = torch.log_softmax(lo, -1); po = lpo.exp(); pp = torch.softmax(lp_, -1)
    tgt = ids[0, 1:]; logp = lpo.gather(1, tgt[:, None])[:, 0]
    mu = (po * lpo).sum(-1); var = (po * lpo ** 2).sum(-1) - mu ** 2; xent = -(pp * lpo).sum(-1)
    rank = (lo > lo.gather(1, tgt[:, None])).sum(-1).float() + 1
    z = ((logp - mu) / var.clamp_min(1e-6).sqrt()).cpu().numpy(); zs = np.sort(z); k = max(1, int(0.2 * len(zs)))
    rows.append(dict(LL_8=logp.mean().item(), FDG_8=((logp.sum() - mu.sum()) / torch.sqrt(var.sum())).item(),
                     BINO_8=(logp.mean() / xent.mean()).item(), LRANK_8=-torch.log(rank).mean().item(), QT=zs[:k].mean()))
    if i % 200 == 0: log('scored', i, '/', len(K))
K = pd.concat([K, pd.DataFrame(rows)], axis=1)
del obs, perf; torch.cuda.empty_cache(); K.to_csv(f'{W}/w_scored.csv', index=False); log('LM done')

MT = 'facebook/nllb-200-distilled-600M'
mtok = AutoTokenizer.from_pretrained(MT)
mt = AutoModelForSeq2SeqLM.from_pretrained(MT, torch_dtype=torch.float16).to('cuda:0').eval()
def translate(texts, src, tgt, B=16):
    mtok.src_lang = src; res = []
    for i in range(0, len(texts), B):
        enc = mtok(texts[i:i + B], return_tensors='pt', padding=True, truncation=True, max_length=256).to('cuda:0')
        with torch.no_grad():
            g = mt.generate(**enc, forced_bos_token_id=mtok.convert_tokens_to_ids(tgt), num_beams=4, max_length=256)
        res += mtok.batch_decode(g, skip_special_tokens=True)
    return res
for X in ['eng_Latn', 'hin_Deva', 'fra_Latn']:
    mid = translate(K.para80.tolist(), 'ben_Beng', X); back = translate(mid, X, 'ben_Beng')
    K['CLC_' + X[:3]] = [sacrebleu.sentence_chrf(b, [o]).score for o, b in zip(K.para80, back)]
    K.to_csv(f'{W}/w_scored.csv', index=False); log('pivot done', X)
log('done')
