"""Name That LLM submission: average of 10 models, runs offline.

Components (each gives 18-class probabilities; the final answer is their plain average, which scored
0.492 balanced accuracy in grouped 5-fold CV):
  LoRA 2B (flat), LoRA 2B family (two-level), LoRA 4B (flat + two-level), LoRA 9B (flat + two-level)
      -> 5 fold adapters each, test probabilities averaged over folds (as in CV)
  Frozen Qwen3.5-4B / 9B layer-16 mean-pooled embeddings + logistic regression
  TF-IDF logistic regression, NB-LR (NB-SVM)

Inputs (mounted notebook outputs): qwen-offline-a / qwen-offline-b (truncated base models + wheels),
qwen-lora, qwen-lora-family, qwen-lora-4b, qwen-lora-9b (adapters + saved out-of-fold predictions),
qwen-embeddings (train-row embeddings). Before predicting the test set, every component re-predicts a
few training rows and is checked against the saved out-of-fold results; a mismatch stops the run.
"""
import gc, json, os, pathlib, re, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from peft import PeftModel
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

T0 = time.time()
INPUT = pathlib.Path(os.environ.get('INPUT_ROOT', '/kaggle/input'))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
AMP = DEV == 'cuda'                                     # training ran fp16 base + fp16 autocast on T4
MAX_LEN = int(os.environ.get('MAX_LEN', 512))
EMB_LAYER = int(os.environ.get('EMB_LAYER', 16))
CHECK_ROWS = int(os.environ.get('CHECK_ROWS', 8))
EMB_MAX_LEN = 512                                       # as in the embedding notebook
log = lambda *a: print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


def find(slug):
    """Mounted input folder by name (Kaggle mounts at /kaggle/input/<slug> or deeper)."""
    for depth in range(4):
        for p in INPUT.glob('/'.join(['*'] * depth + [slug])):
            if p.is_dir():
                return p
    raise FileNotFoundError(f'input {slug!r} not mounted under {INPUT}')


DATA = find('name-that-llm')
train, test = pd.read_csv(DATA / 'train.csv'), pd.read_csv(DATA / 'test.csv')
texts, test_texts = train['text'].fillna('').tolist(), test['text'].fillna('').tolist()
classes = np.array(sorted(train['model'].unique()))
y = np.searchsorted(classes, train['model'].values)
family = lambda m: re.match(r'[a-z]+', m).group()
fams = np.array(sorted({family(c) for c in classes}))
CF = torch.tensor(np.searchsorted(fams, [family(c) for c in classes]))
SAME = CF[:, None] == CF[None, :]
log(f'train {len(train)}  test {len(test)}  device {DEV}')

BASES = {'2b': ('qwen-offline-a', 'qwen35_2b_t14'), '4b': ('qwen-offline-a', 'qwen35_4b_t19'),
         '9b': ('qwen-offline-b', 'qwen35_9b_t16')}
LORAS = [('lora_qwen35_2b', '2b', 'qwen-lora', ['flat']),          # (name, base, input, outputs used)
         ('lora_family', '2b', 'qwen-lora-family', ['hier']),
         ('lora4b', '4b', 'qwen-lora-4b', ['flat', 'hier']),
         ('lora9b', '9b', 'qwen-lora-9b', ['flat', 'hier'])]
EMBS = {'4b': 'qwen35_4b_L16', '9b': 'qwen35_9b_L16'}               # base -> train-row embedding file
probs, train_emb, test_emb = {}, {}, {}


def batches(txts, tok, bs=8, max_len=None):
    order = np.argsort([len(t) for t in txts])                       # similar lengths together
    for s in range(0, len(txts), bs):
        idx = order[s:s + bs]
        enc = tok([txts[i] for i in idx], padding=True, truncation=True, max_length=max_len or MAX_LEN, return_tensors='pt')
        yield idx, enc['input_ids'].to(DEV), enc['attention_mask'].to(DEV)


def pool(h, mask):
    m = mask.unsqueeze(-1).float()
    return (h.float() * m).sum(1) / m.sum(1)


@torch.no_grad()
def embed(model, tok, txts):
    """Mean-pooled output of decoder layer EMB_LAYER (= hidden_states[EMB_LAYER] of the full model)."""
    cap = {}
    hook = model.layers[EMB_LAYER - 1].register_forward_hook(
        lambda mod, i, o: cap.__setitem__('h', o[0] if isinstance(o, tuple) else o))
    out = np.zeros((len(txts), model.config.hidden_size), np.float32)
    for idx, ids, mask in batches(txts, tok, max_len=EMB_MAX_LEN):
        model(input_ids=ids, attention_mask=mask)
        out[idx] = pool(cap['h'], mask).cpu().numpy()
    hook.remove()
    return out


@torch.no_grad()
def lora_predict(model, head, tok, txts):
    flat = np.zeros((len(txts), len(classes)), np.float32); hier = np.zeros_like(flat)
    for idx, ids, mask in batches(txts, tok):
        with torch.autocast('cuda', dtype=torch.float16, enabled=AMP):
            h = model(input_ids=ids, attention_mask=mask).last_hidden_state
        logits = head(pool(h, mask)).float()
        m = logits[:, :len(classes)]
        flat[idx] = torch.softmax(m, -1).cpu().numpy()
        if logits.shape[1] > len(classes):                             # family head: P(family) * P(model | family)
            pf = torch.softmax(logits[:, len(classes):], -1)[:, CF.to(m.device)]
            w = torch.softmax(m.unsqueeze(1).masked_fill(~SAME.to(m.device)[None], -1e4), -1)
            hier[idx] = (pf * w[:, torch.arange(len(classes)), torch.arange(len(classes))]).cpu().numpy()
    return flat, hier


def check(name, got, want, cos=False):
    if cos:
        sim = (got * want).sum(1) / np.linalg.norm(got, axis=1) / np.linalg.norm(want, axis=1)
        ok, msg = sim.min() > 0.99, f'min cosine {sim.min():.4f}'
    else:
        agree, diff = (got.argmax(1) == want.argmax(1)).mean(), np.abs(got - want).mean()
        ok, msg = agree >= 0.75 and diff < 0.03, f'argmax agreement {agree:.2f}, mean |diff| {diff:.4f}'
    log(f'check {name}: {msg}', 'OK' if ok else 'MISMATCH')
    if not ok:
        raise RuntimeError(f'{name} does not reproduce its saved out-of-fold predictions ({msg})')


for key, (slug, sub) in BASES.items():
    path = find(slug) / sub
    tok = AutoTokenizer.from_pretrained(path); tok.padding_side = 'right'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if key in EMBS:                     # frozen embeddings first, in bf16 like the embedding notebook
        model = AutoModel.from_pretrained(path, dtype=torch.bfloat16 if DEV == 'cuda' else torch.float32).to(DEV).eval()
        model = getattr(model, 'language_model', model)
        train_emb[key] = np.load(find('qwen-embeddings') / f'{EMBS[key]}.npy')[:len(train)]
        check(f'{key} embeddings', embed(model, tok, texts[:CHECK_ROWS]), train_emb[key][:CHECK_ROWS], cos=True)
        test_emb[key] = embed(model, tok, test_texts)
        del model; gc.collect(); torch.cuda.empty_cache()
    model = AutoModel.from_pretrained(path, dtype=torch.float16 if DEV == 'cuda' else torch.float32).to(DEV).eval()
    model = getattr(model, 'language_model', model)
    log(f'base {key}: {len(model.layers)} layers')
    for name, base, out_slug, outputs in LORAS:
        if base != key:
            continue
        root = find(out_slug)
        acc = {o: [] for o in outputs}
        for f in range(5):
            adir = root / f'adapter_fold{f}'
            pm = PeftModel.from_pretrained(model, adir).eval()
            w = torch.load(adir / 'head.pt', map_location=DEV)
            head = nn.Linear(w['weight'].shape[1], w['weight'].shape[0]).to(DEV); head.load_state_dict(w)
            if f == 0:                  # reproduce saved out-of-fold predictions on a few validation rows
                va = np.load(root / 'val_idx_fold0.npy')[:CHECK_ROWS]
                fl, hi = lora_predict(pm, head, tok, [texts[i] for i in va])
                for o in outputs:
                    saved = np.load(root / ('oof_fold0.npy' if o == 'flat' else 'oof_hier_fold0.npy'))[:len(va)]
                    check(f'{name} {o}', fl if o == 'flat' else hi, saved)
            fl, hi = lora_predict(pm, head, tok, test_texts)
            for o in outputs:
                acc[o].append(fl if o == 'flat' else hi)
            model = pm.unload()         # remove this fold's adapter, keep the base
            del pm, head
        for o in outputs:
            probs[f'{name}_{o}'] = np.mean(acc[o], 0)
        log(f'{name}: done')
    del model; gc.collect(); torch.cuda.empty_cache()

# ---- CPU models, fit on all training rows --------------------------------------------------------
for key in EMBS:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.003, max_iter=3000))
    probs[f'emb_{key}'] = clf.fit(train_emb[key], y).predict_proba(test_emb[key])
tfidf = make_pipeline(FeatureUnion([
    ('w', TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True)),
    ('c', TfidfVectorizer(analyzer='char', ngram_range=(3, 5), max_features=35000, sublinear_tf=True))]),
    LogisticRegression(C=2.0, max_iter=1000))
probs['tfidf'] = tfidf.fit(texts, y).predict_proba(test_texts)
vs = [TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
      TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200000)]
Xtr = sparse.hstack([v.fit_transform(texts) for v in vs]).tocsr()
Xte = sparse.hstack([v.transform(test_texts) for v in vs]).tocsr()
P = np.zeros((len(test), len(classes)))
for k in range(len(classes)):                                         # NB-LR, one-vs-rest
    pos = y == k
    p, q = np.asarray(Xtr[pos].sum(0)).ravel() + 1, np.asarray(Xtr[~pos].sum(0)).ravel() + 1
    r = np.log((p / p.sum()) / (q / q.sum()))
    P[:, k] = LogisticRegression(C=4.0, max_iter=2000).fit(Xtr.multiply(r).tocsr(), pos).predict_proba(Xte.multiply(r).tocsr())[:, 1]
probs['nbsvm'] = P
log('CPU models: done')

# ---- blend ---------------------------------------------------------------------------------------
assert len(probs) == 10, sorted(probs)
blend = sum(p / p.sum(1, keepdims=True) for p in probs.values()) / len(probs)
np.save('component_probs.npy', np.stack([probs[k] for k in sorted(probs)]))
sub = pd.DataFrame({'id': test['id'], 'model': classes[blend.argmax(1)]})
sub.to_parquet('submission.parquet', index=False)
log(f'submission.parquet: {len(sub)} rows')
print(sub['model'].value_counts().head(18).to_string())
