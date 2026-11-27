# Paper 11 — V confirm scoring (prereg_V_confirm.md). Kaggle GPU T4 x2, internet ON. Texts embedded (match_rows.csv subset).
import io, gzip, base64, time, subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes', 'sacrebleu'], check=False)
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM, BitsAndBytesConfig
import sacrebleu
t0 = time.time(); W = '/kaggle/working'
log = lambda *a: print(*a, round(time.time() - t0), flush=True)
DATA = '__DATA__'
D = pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(DATA))))
log('texts', len(D), D.gen.value_counts().to_dict())

OBS, PERF = 'Qwen/Qwen3-8B-Base', 'Qwen/Qwen3-8B'
tok = AutoTokenizer.from_pretrained(OBS)
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)
obs = AutoModelForCausalLM.from_pretrained(OBS, quantization_config=q, device_map={'': 0}).eval()
perf = AutoModelForCausalLM.from_pretrained(PERF, quantization_config=q, device_map={'': 1 if torch.cuda.device_count() > 1 else 0}).eval()
rows = []
for i, t in enumerate(D.text):
    ids = tok(t, return_tensors='pt', add_special_tokens=False).input_ids[:, :1024]
    with torch.no_grad():
        lo = obs(ids.to(obs.device)).logits[0, :-1].float().to('cuda:0'); lp_ = perf(ids.to(perf.device)).logits[0, :-1].float().to('cuda:0')
    ids = ids.to('cuda:0'); lpo = torch.log_softmax(lo, -1); po = lpo.exp(); pp = torch.softmax(lp_, -1)
    tgt = ids[0, 1:]; logp = lpo.gather(1, tgt[:, None])[:, 0]
    mu = (po * lpo).sum(-1); var = (po * lpo ** 2).sum(-1) - mu ** 2; xent = -(pp * lpo).sum(-1)
    rank = (lo > lo.gather(1, tgt[:, None])).sum(-1).float() + 1
    z = ((logp - mu) / var.clamp_min(1e-6).sqrt()).cpu().numpy(); zs = np.sort(z); k = max(1, int(0.2 * len(zs)))
    rows.append(dict(LL_8=logp.mean().item(), FDG_8=((logp.sum() - mu.sum()) / torch.sqrt(var.sum())).item(),
                     BINO_8=(logp.mean() / xent.mean()).item(), LRANK_8=-torch.log(rank).mean().item(), QT=zs[:k].mean(), NTOK=len(z)))
    if i % 200 == 0: log('scored', i, '/', len(D))
D = pd.concat([D, pd.DataFrame(rows)], axis=1)
del obs, perf; torch.cuda.empty_cache(); D.to_csv(f'{W}/v_rows.csv', index=False); log('LM done')

MT = 'facebook/nllb-200-distilled-600M'
mtok = AutoTokenizer.from_pretrained(MT)
mt = AutoModelForSeq2SeqLM.from_pretrained(MT, torch_dtype=torch.float16).to('cuda:0').eval()
def translate(texts, src, tgt, B=16):
    mtok.src_lang = src; out = []
    for i in range(0, len(texts), B):
        enc = mtok(texts[i:i + B], return_tensors='pt', padding=True, truncation=True, max_length=256).to('cuda:0')
        with torch.no_grad():
            g = mt.generate(**enc, forced_bos_token_id=mtok.convert_tokens_to_ids(tgt), num_beams=4, max_length=256)
        out += mtok.batch_decode(g, skip_special_tokens=True)
    return out
for X in ['eng_Latn', 'hin_Deva', 'fra_Latn']:
    mid = translate(D.text.tolist(), 'ben_Beng', X); back = translate(mid, X, 'ben_Beng')
    D['CLC_' + X[:3]] = [sacrebleu.sentence_chrf(b, [o]).score for o, b in zip(D.text, back)]
    D.to_csv(f'{W}/v_rows.csv', index=False); log('pivot done', X)
from sklearn.metrics import roc_auc_score
y = (D.gen != 'human').astype(int)
log('AUROC', {c: round(roc_auc_score(y, D[c]), 4) for c in ['LL_8', 'FDG_8', 'BINO_8', 'LRANK_8', 'QT', 'CLC_eng', 'CLC_hin', 'CLC_fra']})
log('done')
