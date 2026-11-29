# X2b (post-review, 29 Nov 2026): same placeholders __G2__/__OM__ as x_score_template.py; embed data the same way (see make_notebooks.py).
# Paper 11 — X fine-tuned transformer baselines (prereg_W_X.md). Kaggle GPU T4 x2, internet ON. Data embedded.
import io, lzma, base64, time, json, subprocess, sys
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
t0 = time.time(); W = '/kaggle/working'
log = lambda *a: print(*a, round(time.time() - t0), flush=True)
G2 = pd.read_csv(io.BytesIO(lzma.decompress(base64.b64decode('__G2__'))))      # text, label, gen, BINO_8, P
OM = pd.read_csv(io.BytesIO(lzma.decompress(base64.b64decode('__OM__'))))      # text, gen (open-model set)
OM['label'] = (OM.gen != 'human').astype(int)
log('G2', len(G2), 'OM', len(OM))
dev = 'cuda:0'

def finetune_predict(name, tr_text, tr_y, te_text, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(dev)
    enc = lambda T: tok(list(T), truncation=True, max_length=256, padding=True, return_tensors='pt')
    Xtr = enc(tr_text); ytr = torch.tensor(np.asarray(tr_y))
    idx = list(range(len(ytr))); E, B = 3, 16
    opt = torch.optim.AdamW(m.parameters(), lr=2e-5, weight_decay=0.01)
    steps = E * ((len(idx) + B - 1) // B); sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    w = torch.tensor([len(ytr) / (2 * (ytr == 0).sum().item()), len(ytr) / (2 * (ytr == 1).sum().item())], dtype=torch.float).to(dev)
    lossf = torch.nn.CrossEntropyLoss(weight=w); m.train()
    g = torch.Generator().manual_seed(seed)
    for e in range(E):
        for b in DataLoader(idx, batch_size=B, shuffle=True, generator=g):
            b = torch.tensor(b)
            out = m(input_ids=Xtr['input_ids'][b].to(dev), attention_mask=Xtr['attention_mask'][b].to(dev))
            loss = lossf(out.logits, ytr[b].to(dev)); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad()
    m.eval(); Xte = enc(te_text); ps = []
    with torch.no_grad():
        for i in range(0, len(te_text), 64):
            o = m(input_ids=Xte['input_ids'][i:i + 64].to(dev), attention_mask=Xte['attention_mask'][i:i + 64].to(dev))
            ps += torch.softmax(o.logits.float(), -1)[:, 1].cpu().tolist()
    del m; torch.cuda.empty_cache(); return np.array(ps)

def char_predict(tr_text, tr_y, te_text):
    v = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 4), min_df=2, sublinear_tf=True, max_features=200000)
    clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000).fit(v.fit_transform(tr_text), tr_y)
    return clf.predict_proba(v.transform(te_text))[:, 1]

MODELS = {'BanglaBERT': 'csebuetnlp/banglabert', 'XLM-R': 'FacebookAI/xlm-roberta-base'}

# ---- X2b (REVIEW_1 major 1, post-review): cross-source again, but drop open-model-set humans that share an
# 8-word span with any G2 human text (they come from the same source articles). Also count NLLB tokens of G2 texts.
def sh(x, k=8):
    w = str(x).split(); return {' '.join(w[i:i + k]) for i in range(max(0, len(w) - k + 1))}
g2sh = set().union(*[sh(x) for x in G2.text[G2.label == 0]])
ov = np.array([(l == 0) and bool(sh(x) & g2sh) for x, l in zip(OM.text, OM.label)])
log('overlapping open-set humans', int(ov.sum()), 'of', int((OM.label == 0).sum()))
OMc = OM[~ov].reset_index(drop=True)
gens = [g for g, c in G2[G2.label == 1].gen.value_counts().items() if c >= 15]
preds = {'CHAR': char_predict(OMc.text, OMc.label, G2.text)}
for k, name in MODELS.items():
    preds[k] = finetune_predict(name, OMc.text, OMc.label.values, G2.text)
y = G2.label.values; hum = y == 0; rows = []
for g in sorted(gens):
    msk = hum | (G2.gen.values == g)
    rows.append(dict(gen=g, n=int((G2.gen == g).sum()), **{k: roc_auc_score(y[msk], v[msk]) for k, v in preds.items()},
                     BINO_8=roc_auc_score(y[msk], G2.BINO_8.values[msk]), P=roc_auc_score(y[msk], G2.P.values[msk])))
X2 = pd.DataFrame(rows); X2.to_csv(f'{W}/x2b_cross_no_overlap.csv', index=False)
log('X2b macro (no overlap)', X2.drop(columns=['gen', 'n']).mean().round(4).to_dict())
from transformers import AutoTokenizer as _AT
nt = _AT.from_pretrained('facebook/nllb-200-distilled-600M', src_lang='ben_Beng')
L = [len(nt(t)['input_ids']) for t in G2.text]
log('NLLB tokens on G2: max', max(L), 'mean', round(float(np.mean(L)), 1), 'n>256', int(sum(l > 256 for l in L)))
log('done')
