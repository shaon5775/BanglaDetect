# Paper 11 — S scoring (prereg_RS.md). Kaggle GPU T4 x2, internet ON. Texts embedded below (g2_matched.csv).
import os, io, gzip, base64, json, time, random, subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes', 'sacrebleu'], check=False)
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM, BitsAndBytesConfig
import sacrebleu
t0 = time.time(); W = '/kaggle/working'
log = lambda *a: print(*a, round(time.time() - t0), flush=True)
DATA = '__DATA__'
D = pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(DATA))))
log('texts', len(D), D.label.value_counts().to_dict())

# ---- S: cross-model surprise tail TB
OBS, PERF = 'Qwen/Qwen3-8B-Base', 'Qwen/Qwen3-8B'
tok = AutoTokenizer.from_pretrained(OBS)
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)
obs = AutoModelForCausalLM.from_pretrained(OBS, quantization_config=q, device_map={'': 0}).eval()
perf = AutoModelForCausalLM.from_pretrained(PERF, quantization_config=q, device_map={'': 1 if torch.cuda.device_count() > 1 else 0}).eval()
rows = []
for i, t in enumerate(D.text):
    ids = tok(t, return_tensors='pt', add_special_tokens=False).input_ids[:, :1024]
    with torch.no_grad():
        lo = obs(ids.to(obs.device)).logits[0, :-1].float().to('cuda:0'); lpf = perf(ids.to(perf.device)).logits[0, :-1].float().to('cuda:0')
    ids = ids.to('cuda:0'); lpo = torch.log_softmax(lo, -1); pp = torch.softmax(lpf, -1); tgt = ids[0, 1:]
    logp = lpo.gather(1, tgt[:, None])[:, 0]; m = (pp * lpo).sum(-1); s = ((pp * lpo ** 2).sum(-1) - m ** 2).clamp_min(1e-6).sqrt()
    u = ((logp - m) / s).cpu().numpy(); us = np.sort(u); k = max(1, int(0.2 * len(us)))
    rows.append(dict(TB=us[:k].mean(), TB10=us[:max(1, int(0.1 * len(us)))].mean(), UMEAN=u.mean(), BINO_chk=(logp.mean() / (-m).mean()).item()))
    if i % 200 == 0: log('scored', i, '/', len(D))
D = pd.concat([D, pd.DataFrame(rows)], axis=1); D.to_csv(f'{W}/s_rows.csv', index=False)
from sklearn.metrics import roc_auc_score
log('AUROC', {c: round(roc_auc_score(D.label, D[c]), 4) for c in ['TB', 'TB10', 'UMEAN', 'BINO_chk']})
log('done')
