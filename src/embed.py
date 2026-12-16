"""Step 1 of the transformer plan: embed every paragraph with frozen pretrained models.

Saves one .npy per (model, layer) in data/emb/, rows aligned with data/train.csv then data/test.csv.
Usage: python src/embed.py [--models mpnet style roberta]
"""
import argparse
import pathlib
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

MODELS = {
    'mpnet': ('sentence-transformers/all-mpnet-base-v2', [-1]),   # general meaning
    'style': ('AnnaWegmann/Style-Embedding', [-1]),               # trained for writing style
    'roberta': ('FacebookAI/roberta-base', [6, -1]),              # plain encoder: middle + last layer
    'qwen35': ('Qwen/Qwen3.5-0.8B-Base', [6, 12, 18, -1]),        # decoder LLM (24 layers), several depths
}


@torch.no_grad()
def embed(texts, name, layers, batch_size=8, max_len=512):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = 'right'  # causal models: right padding keeps real tokens unaffected by pads
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(name, dtype=torch.float32).eval()
    out = {l: [] for l in layers}
    order = np.argsort([len(t) for t in texts])  # batch similar lengths together: less padding, faster
    for s in range(0, len(texts), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_len, return_tensors='pt')
        hs = model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'], output_hidden_states=True).hidden_states
        mask = enc['attention_mask'].unsqueeze(-1).float()
        for l in layers:  # mean over real tokens (mean pooling)
            out[l].append((idx, ((hs[l] * mask).sum(1) / mask.sum(1)).numpy()))
    res = {}
    for l in layers:
        arr = np.zeros((len(texts), out[l][0][1].shape[1]), dtype=np.float32)
        for idx, v in out[l]:
            arr[idx] = v
        res[l] = arr
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', default=list(MODELS))
    p.add_argument('--data-dir', type=pathlib.Path, default=pathlib.Path('data'))
    a = p.parse_args()
    texts = pd.concat([pd.read_csv(a.data_dir / 'train.csv'), pd.read_csv(a.data_dir / 'test.csv')])['text'].fillna('').tolist()
    (a.data_dir / 'emb').mkdir(exist_ok=True)
    torch.set_num_threads(4)
    for key in a.models:
        name, layers = MODELS[key]
        t = time.time()
        for l, arr in embed(texts, name, layers).items():
            np.save(a.data_dir / 'emb' / f'{key}_L{l}.npy', arr)
        print(f'{key}: {name} layers {layers} -> {arr.shape} in {time.time() - t:.0f}s', flush=True)


if __name__ == '__main__':
    main()
