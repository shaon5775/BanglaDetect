# Paper 11 — P + Q scoring (prereg_PQ_zeroshot.md). Kaggle GPU T4 x2, internet ON. Texts embedded below (g2_matched.csv).
import os, io, gzip, base64, time, subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes', 'sacrebleu'], check=False)
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM, BitsAndBytesConfig
import sacrebleu
t0 = time.time(); W = '/kaggle/working'
log = lambda *a: print(*a, round(time.time() - t0), flush=True)
DATA = '__DATA__'
D = pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(DATA))))
log('texts', len(D), D.label.value_counts().to_dict())

# ---- Q first (observer only): per-token z, tail statistics
OBS = 'Qwen/Qwen3-8B-Base'
tok = AutoTokenizer.from_pretrained(OBS)
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)
obs = AutoModelForCausalLM.from_pretrained(OBS, quantization_config=q, device_map={'': 0}).eval()
rows = []
for i, t in enumerate(D.text):
    ids = tok(t, return_tensors='pt', add_special_tokens=False).input_ids[:, :1024].to('cuda:0')
    with torch.no_grad():
        lo = obs(ids).logits[0, :-1].float()
    lp = torch.log_softmax(lo, -1); p = lp.exp(); tgt = ids[0, 1:]
    logp = lp.gather(1, tgt[:, None])[:, 0]; mu = (p * lp).sum(-1); sd = ((p * lp ** 2).sum(-1) - mu ** 2).clamp_min(1e-6).sqrt()
    z = ((logp - mu) / sd).cpu().numpy(); zs = np.sort(z); k = max(1, int(0.2 * len(zs)))
    rows.append(dict(QT=zs[:k].mean(), QT10=zs[:max(1, int(0.1 * len(zs)))].mean(), ZQ10=np.quantile(z, .1), ZQ50=np.median(z),
                     ZMEAN=z.mean(), ZSD=z.std(), LPQ10=np.quantile(logp.cpu().numpy(), .1), NTOK=len(z)))
    if i % 200 == 0: log('Q scored', i, '/', len(D))
D = pd.concat([D, pd.DataFrame(rows)], axis=1)
del obs; torch.cuda.empty_cache(); D.to_csv(f'{W}/pq_rows.csv', index=False); log('Q done')

# ---- P: multi-pivot round trips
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
    D.to_csv(f'{W}/pq_rows.csv', index=False); log('pivot done', X)
from sklearn.metrics import roc_auc_score
log('AUROC', {c: round(roc_auc_score(D.label, D[c]), 4) for c in ['QT', 'QT10', 'ZQ10', 'ZMEAN', 'CLC_eng', 'CLC_hin', 'CLC_fra']})
log('done')
