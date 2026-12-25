"""LoRA fine-tuning of Qwen3.5-2B-Base as an 18-way classifier, with grouped 5-fold CV.

Each fold trains on 4/5 of the prompts and predicts the held-out 1/5 (out-of-fold, OOF),
so the OOF probabilities are scored exactly like the frozen-embedding models and can be blended.
The backbone is cut to its first ~60% of layers (frozen probing showed middle layers carry the
author-style signal best), mean-pooled, and fed to a linear head. LoRA adapters on every linear
layer (attention + MLP), learning rate ~10x a full fine-tune (course notes, lecture 15).

Two-level option (--family_weight > 0): the head also predicts the LLM family
(claude/gemini/gpt/glm/kimi/qwen) and, within the true family, the model. The extra losses are
auxiliary tasks that shape what LoRA learns; predictions are saved both flat (18-way softmax) and
two-level, P(model) = P(family) * P(model | family).

Usage: python train.py --folds 0 2 4   (one process per GPU)
"""
import argparse, json, math, os, pathlib, re, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

p = argparse.ArgumentParser()
p.add_argument('--folds', type=int, nargs='+', required=True)
p.add_argument('--model', default='Qwen/Qwen3.5-2B-Base')
p.add_argument('--keep', type=float, default=0.6)       # fraction of layers kept
p.add_argument('--epochs', type=int, default=3)
p.add_argument('--bs', type=int, default=2)
p.add_argument('--accum', type=int, default=4)   # effective batch = bs * accum
p.add_argument('--lr', type=float, default=2e-4)
p.add_argument('--r', type=int, default=16)
p.add_argument('--max_len', type=int, default=512)
p.add_argument('--family_weight', type=float, default=0.5)  # 0 = plain 18-way model
a = p.parse_args()
torch.manual_seed(0)

CANDIDATES = [pathlib.Path('/kaggle/input/competitions/name-that-llm'), pathlib.Path('/kaggle/input/name-that-llm')]
DATA = next(q for q in CANDIDATES if (q / 'train.csv').exists())
train, test = pd.read_csv(DATA / 'train.csv'), pd.read_csv(DATA / 'test.csv')
classes = np.array(sorted(train['model'].unique()))
y = np.searchsorted(classes, train['model'].values)
family = lambda m: re.match(r'[a-z]+', m).group()
fams = np.array(sorted({family(c) for c in classes}))
cls_fam = np.searchsorted(fams, [family(c) for c in classes])  # family index of each of the 18 classes
texts = train['text'].fillna('').tolist()
test_texts = test['text'].fillna('').tolist()
folds = list(GroupKFold(n_splits=5).split(texts, y, train['prompt_id'].values))
dev = 'cuda'
tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = 'right'
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


class Classifier(nn.Module):
    def __init__(self, backbone, hidden, n):
        super().__init__()
        # one linear head: 18 model logits followed by the family logits
        self.bb, self.head = backbone, nn.Linear(hidden, n + len(fams))

    def forward(self, ids, mask):
        h = self.bb(input_ids=ids, attention_mask=mask).last_hidden_state.float()  # pool in fp32: no overflow
        m = mask.unsqueeze(-1).to(h.dtype)
        return self.head(((h * m).sum(1) / m.sum(1)).float())


def build(half=True):
    # frozen base in fp16 (halves weight memory on the 15 GB T4); LoRA adapters and head stay fp32
    bb = AutoModel.from_pretrained(a.model, dtype=torch.float16 if (half and dev == 'cuda') else torch.float32)
    bb = getattr(bb, 'language_model', bb)  # Qwen3.5 is vision-language: keep only the text decoder
    n_layers = len(bb.layers)
    k = max(1, round(a.keep * n_layers))
    bb.layers = bb.layers[:k]
    bb.config.num_hidden_layers = k
    if getattr(bb.config, 'layer_types', None):
        bb.config.layer_types = bb.config.layer_types[:k]
    # recompute activations in the backward pass instead of storing them (memory for compute)
    bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    bb = get_peft_model(bb, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, target_modules='all-linear'))
    print(f'layers kept {k}/{n_layers}', flush=True)
    bb.print_trainable_parameters()
    return Classifier(bb, bb.config.hidden_size, len(classes)).to(dev)


CF = torch.tensor(cls_fam)
SAME_FAM = torch.tensor(cls_fam[:, None] == cls_fam[None, :])  # [true class, class]: same family?


def losses(logits, yb):
    m, fl = logits[:, :len(classes)], logits[:, len(classes):]
    loss = nn.functional.cross_entropy(m, yb, label_smoothing=0.05)        # flat 18-way
    if a.family_weight > 0:
        within = m.masked_fill(~SAME_FAM.to(m.device)[yb], -1e4)          # only the true family's models
        loss = loss + a.family_weight * (nn.functional.cross_entropy(fl, CF.to(m.device)[yb])
                                         + nn.functional.cross_entropy(within, yb))
    return loss


def two_level(logits):
    m, fl = logits[:, :len(classes)].float(), logits[:, len(classes):].float()
    pf = torch.softmax(fl, -1)[:, CF.to(m.device)]                           # P(family of each class)
    w = m.unsqueeze(1).masked_fill(~SAME_FAM.to(m.device)[None], -1e4)       # [batch, family-of, class]
    within = torch.softmax(w, -1)                                             # P(class | family)
    return pf * within[:, torch.arange(len(classes)), torch.arange(len(classes))]


def batches(idx, txts, shuffle):
    idx = np.array(idx)
    if shuffle:
        idx = np.random.permutation(idx)
    else:  # sort by length at inference: less padding
        idx = idx[np.argsort([len(txts[i]) for i in idx])]
    for s in range(0, len(idx), a.bs):
        b = idx[s:s + a.bs]
        enc = tok([txts[i] for i in b], padding=True, truncation=True, max_length=a.max_len, return_tensors='pt')
        yield b, enc['input_ids'].to(dev), enc['attention_mask'].to(dev)


@torch.no_grad()
def predict(model, idx, txts, amp):
    model.eval()
    out = np.zeros((len(txts), len(classes)), dtype=np.float32)
    hier = np.zeros_like(out)
    for b, ids, mask in batches(idx, txts, False):
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            logits = model(ids, mask).float()
        out[b] = torch.softmax(logits[:, :len(classes)], -1).cpu().numpy()
        hier[b] = two_level(logits).cpu().numpy()
    return out, hier


def fp16_ok(model):
    """T4 has fast fp16 but no bf16; check that fp16 autocast does not overflow for this model."""
    _, ids, mask = next(batches(range(16), texts, False))
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        o = model(ids, mask)
    return bool(torch.isfinite(o).all())


for f in a.folds:
    t0 = time.time()
    tr, va = folds[f]
    np.random.seed(f)
    model = build()
    amp = fp16_ok(model)
    if not amp:  # fp16 overflowed: reload the base in fp32 and train without autocast
        del model; torch.cuda.empty_cache(); model = build(half=False)
    print(f'fold {f}: fp16 autocast {"on" if amp else "OFF (overflow) - using fp32"}', flush=True)
    params = [{'params': [q for n, q in model.named_parameters() if q.requires_grad and not n.startswith('head')], 'lr': a.lr},
              {'params': model.head.parameters(), 'lr': 1e-3}]
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(tr) / (a.bs * a.accum))
    sched = get_cosine_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=amp)
    yt = torch.tensor(y, device=dev)
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        opt.zero_grad(set_to_none=True)
        for i, (b, ids, mask) in enumerate(batches(tr, texts, True), 1):
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                loss = losses(model(ids, mask).float(), yt[b])
            scaler.scale(loss / a.accum).backward()
            tot += loss.item() * len(b)
            if i % a.accum == 0 or i * a.bs >= len(tr):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([q for g in params for q in g['params']], 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
        P, H = predict(model, va, texts, amp)
        acc = balanced_accuracy_score(y[va], P[va].argmax(1))
        acc_h = balanced_accuracy_score(y[va], H[va].argmax(1))
        print(f'fold {f} epoch {ep + 1}: train loss {tot / len(tr):.3f}  val bal-acc flat {acc:.4f}  two-level {acc_h:.4f}  ({time.time() - t0:.0f}s)', flush=True)
    np.save(f'oof_fold{f}.npy', P[va]); np.save(f'oof_hier_fold{f}.npy', H[va]); np.save(f'val_idx_fold{f}.npy', va)
    Pt, Ht = predict(model, range(len(test_texts)), test_texts, amp)
    np.save(f'test_fold{f}.npy', Pt); np.save(f'test_hier_fold{f}.npy', Ht)
    model.bb.save_pretrained(f'adapter_fold{f}')
    torch.save(model.head.state_dict(), f'adapter_fold{f}/head.pt')
    json.dump({'classes': classes.tolist(), 'families': fams.tolist(), 'args': vars(a)}, open(f'adapter_fold{f}/meta.json', 'w'))
    del model, opt; torch.cuda.empty_cache()
