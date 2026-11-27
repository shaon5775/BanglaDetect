# Paper 11 — WLD pilot (prereg_WLD_pilot.md). Kaggle GPU T4 x2, internet ON.
import os, re, json, time, random, subprocess, sys
SMOKE = os.environ.get('SMOKE') == '1'
if not SMOKE:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes'], check=False)
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import roc_auc_score
t0 = time.time()
W = '/kaggle/working' if os.path.isdir('/kaggle/working') else './out'
os.makedirs(W, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
GEN = os.environ.get('GEN', 'Qwen/Qwen2.5-7B-Instruct')
OBS = os.environ.get('OBS', 'Qwen/Qwen3-1.7B-Base')
PERF = os.environ.get('PERF', 'Qwen/Qwen3-1.7B')
NPAIR_BN, NPAIR_EN = (6, 4) if SMOKE else (400, 300)
PRE, CONT = 30, 60
rng = random.Random(0)

# ---------------- paragraphs
def paragraphs(lang, n, skip):
    if os.environ.get('LOCAL_TEXT') and lang == 'bn':
        lines = [l.split('\t')[2] for l in open(os.environ['LOCAL_TEXT'], encoding='utf-8') if l.count('\t') >= 2]
        out = []
        for i in range(0, len(lines), 20):
            p = ' '.join(lines[i:i + 20])
            if len(p.split()) >= PRE + CONT + 10: out.append(p)
            if len(out) >= n: break
        return out
    if SMOKE and lang == 'en':
        base = ("The river flows through the old town and farmers use its water for rice fields every season while "
                "children play on the banks and traders carry goods to the market across the narrow wooden bridge ") * 6
        return [base] * n
    from datasets import load_dataset
    ds = load_dataset('wikimedia/wikipedia', f'20231101.{lang}', split='train', streaming=True)
    out = []
    for i, ex in enumerate(ds):
        if i < skip: continue
        for para in ex['text'].split('\n'):
            if len(para.split()) >= PRE + CONT + 10:
                out.append(para); break
        if len(out) >= n: break
    return out

bn_par = paragraphs('bn', NPAIR_BN, 3000)
en_par = paragraphs('en', NPAIR_EN, 3000)
print('paragraphs bn', len(bn_par), 'en', len(en_par), round(time.time() - t0), flush=True)

# ---------------- generate AI continuations
gtok = AutoTokenizer.from_pretrained(GEN); gtok.padding_side = 'left'
kw = {}
if dev == 'cuda' and not SMOKE:
    from transformers import BitsAndBytesConfig
    kw = dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16), device_map='auto')
gm = AutoModelForCausalLM.from_pretrained(GEN, torch_dtype=torch.float16 if dev == 'cuda' else torch.float32, **kw)
if not kw: gm = gm.to(dev)
gm.eval()
PROMPT = {'bn': 'নিচের লেখাটি একই ভাষায় স্বাভাবিকভাবে আরও প্রায় ৮০টি শব্দ লিখে চালিয়ে যান। শুধু ধারাবাহিক লেখাটি দিন, অন্য কিছু নয়।\n\n',
          'en': 'Continue the following text naturally in the same language with about 80 more words. Give only the continuation, nothing else.\n\n'}
def make_pairs(pars, lang):
    pairs, batch = [], []
    items = []
    for p in pars:
        w = p.split()
        items.append((' '.join(w[:PRE]), ' '.join(w[PRE:PRE + CONT])))
    B = 8
    for i in range(0, len(items), B):
        chunk = items[i:i + B]
        msgs = [gtok.apply_chat_template([{'role': 'user', 'content': PROMPT[lang] + pre}], tokenize=False, add_generation_prompt=True)
                for pre, _ in chunk]
        enc = gtok(msgs, return_tensors='pt', padding=True).to(gm.device)
        with torch.no_grad():
            out = gm.generate(**enc, max_new_tokens=60 if SMOKE else 700, do_sample=True, temperature=0.7, top_p=0.95,
                              pad_token_id=gtok.pad_token_id or gtok.eos_token_id)
        for (pre, hum), o in zip(chunk, out):
            txt = gtok.decode(o[enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()
            words = txt.split()
            need = 8 if SMOKE else CONT
            if len(words) >= need:
                pairs.append(dict(pre=pre, human=hum if not SMOKE else ' '.join(hum.split()[:need]), ai=' '.join(words[:need])))
        print(lang, 'gen', i + len(chunk), 'kept', len(pairs), round(time.time() - t0), flush=True)
    return pairs
bn_pairs = make_pairs(bn_par, 'bn'); en_pairs = make_pairs(en_par, 'en')
del gm; torch.cuda.empty_cache() if dev == 'cuda' else None
json.dump(dict(bn=bn_pairs, en=en_pairs), open(f'{W}/wld_pairs.json', 'w', encoding='utf-8'), ensure_ascii=False)

# ---------------- scoring
otok = AutoTokenizer.from_pretrained(OBS)
dt = torch.float16 if dev == 'cuda' else torch.float32
obs = AutoModelForCausalLM.from_pretrained(OBS, torch_dtype=dt).to(dev).eval()
perf = AutoModelForCausalLM.from_pretrained(PERF, torch_dtype=dt).to(dev).eval()

def token_stats(pre, cont):
    """Per-token stats over continuation tokens + word id of each token."""
    text = pre + ' ' + cont
    enc = otok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids = torch.tensor([enc['input_ids']], device=dev)
    offs = enc['offset_mapping']
    start = len(pre) + 1
    wid = np.full(len(text) + 1, -1)
    for k, m in enumerate(re.finditer(r'\S+', text[start:])):
        wid[start + m.start(): start + m.end()] = k
    with torch.no_grad():
        lo = obs(ids).logits[0, :-1].float()
        lp_ = perf(ids).logits[0, :-1].float()
    lpo = torch.log_softmax(lo, -1); po = lpo.exp()
    lpp = torch.log_softmax(lp_, -1); pp = lpp.exp()
    tgt = ids[0, 1:]
    logp = lpo.gather(1, tgt[:, None])[:, 0]
    mu = (po * lpo).sum(-1)                       # Fast-DetectGPT analytic (sampling = scoring = observer)
    var = (po * lpo ** 2).sum(-1) - mu ** 2
    xent = -(pp * lpo).sum(-1)                    # Binoculars cross-perplexity term
    rows = []
    for t in range(1, len(enc['input_ids'])):
        s, e = offs[t]
        if s < start: continue
        w = -1
        for c in range(s, max(e, s + 1)):
            if c < len(text) and wid[c] >= 0: w = wid[c]; break
        if w < 0 and rows: w = rows[-1][0]
        if w < 0: continue
        rows.append((w, logp[t - 1].item(), mu[t - 1].item(), var[t - 1].item(), xent[t - 1].item()))
    return np.array(rows)

def scores(r):
    w, lp, mu, var, xe = r.T
    tok = dict(LL=lp.mean(), FDG=(lp.sum() - mu.sum()) / np.sqrt(var.sum() + 1e-9), BINO=-(-lp.mean()) / xe.mean())
    ws = np.unique(w)
    agg = lambda a: np.array([a[w == k].mean() for k in ws])
    LPw, MUw, VARw, XEw = agg(lp), agg(mu), agg(var), agg(xe)
    word = dict(LL=LPw.mean(), FDG=(LPw.sum() - MUw.sum()) / np.sqrt(VARw.sum() + 1e-9), BINO=-(-LPw.mean()) / XEw.mean())
    return tok, word, len(lp) / len(ws)

def shuffled(cont, seed):
    w = cont.split(); random.Random(seed).shuffle(w); return ' '.join(w)

def evaluate(pairs, tag):
    y, S, frag = [], {}, []
    for i, p in enumerate(pairs):
        for label, txt in ((0, p['human']), (1, p['ai'])):
            r = token_stats(p['pre'], txt)
            tok, word, f = scores(r); frag.append(f)
            rs = token_stats(p['pre'], shuffled(txt, i))
            lum = r[:, 1].mean() - rs[:, 1].mean()
            for k, v in tok.items(): S.setdefault('TOK_' + k, []).append(v)
            for k, v in word.items(): S.setdefault('WORD_' + k, []).append(v)
            S.setdefault('LUM', []).append(lum)
            y.append(label)
        if i % 50 == 0: print(tag, 'scored', i, round(time.time() - t0), flush=True)
    y = np.array(y); S = {k: np.array(v) for k, v in S.items()}
    auc = {k: float(roc_auc_score(y, v)) for k, v in S.items()}
    return y, S, auc, float(np.mean(frag))

ybn, Sbn, aucbn, fragbn = evaluate(bn_pairs, 'bn')
yen, Sen, aucen, fragen = evaluate(en_pairs, 'en')
print('\nBangla AUROC:', {k: round(v, 3) for k, v in aucbn.items()}, '| tokens/word', round(fragbn, 2))
print('English AUROC:', {k: round(v, 3) for k, v in aucen.items()}, '| tokens/word', round(fragen, 2))
# Bangla pairs come in order human, ai per pair -> pair-level bootstrap
word_keys = [k for k in aucbn if k.startswith('WORD_')]
base_keys = [k for k in aucbn if k.startswith('TOK_')] + ['LUM']
bw = max(word_keys, key=lambda k: aucbn[k]); bb = max(base_keys, key=lambda k: aucbn[k])
npairs = len(ybn) // 2
r2 = np.random.default_rng(0); gains = []
for _ in range(2000):
    idx = r2.integers(0, npairs, npairs)
    sel = np.concatenate([[2 * i, 2 * i + 1] for i in idx])
    gains.append(roc_auc_score(ybn[sel], Sbn[bw][sel]) - roc_auc_score(ybn[sel], Sbn[bb][sel]))
lo_ci, hi_ci = np.percentile(gains, [2.5, 97.5])
g1 = aucbn[bw] >= aucbn[bb] + 0.05; g2 = lo_ci > 0
det = bw.replace('WORD_', ''); g3 = aucen['WORD_' + det] >= aucen['TOK_' + det] - 0.02
print(f'best WORD {bw} {aucbn[bw]:.3f} vs best TOKEN/LUM {bb} {aucbn[bb]:.3f}; gain CI [{lo_ci:.3f}, {hi_ci:.3f}]')
print(f'English {det}: WORD {aucen["WORD_"+det]:.3f} vs TOKEN {aucen["TOK_"+det]:.3f}')
verdict = 'GO' if (g1 and g2 and g3) else 'NO-GO'
print('G1', g1, 'G2', g2, 'G3', g3, 'VERDICT:', verdict)
json.dump(dict(auc_bn=aucbn, auc_en=aucen, frag_bn=fragbn, frag_en=fragen, best_word=bw, best_base=bb, ci=[lo_ci, hi_ci],
               verdict=verdict, n_bn=npairs, n_en=len(yen) // 2), open(f'{W}/wld_summary.json', 'w'), indent=1)
print('done in', round(time.time() - t0), 's')
