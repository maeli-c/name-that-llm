"""Poster figures, drawn at their printed size (inches) so 44 pt in matplotlib = 44 pt on the poster."""
import re, sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

REPO = '/home/user/name-that-llm'
OUT = '/tmp/claude-0/s/365220237148/scratchpad/poster/out'
import os; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 44, 'axes.edgecolor': '#B9B3BF',
                     'axes.labelcolor': '#1F1A24', 'xtick.color': '#1F1A24', 'ytick.color': '#1F1A24',
                     'text.color': '#1F1A24'})
INK, MUTED, GRID = '#1F1A24', '#5A5560', '#E4DFE8'
PURPLE = LinearSegmentedColormap.from_list('p', ['#F6EEF8', '#C9A3D6', '#82318E', '#3E0F4C'])

train = pd.read_csv(f'{REPO}/data/train.csv')
fam = lambda m: re.match(r'[a-z]+', m).group()
train['family'] = train['model'].map(fam)
FAMS = ['claude', 'gemini', 'glm', 'gpt', 'kimi', 'qwen']
NICE = {'claude': 'Claude', 'gemini': 'Gemini', 'glm': 'GLM', 'gpt': 'GPT', 'kimi': 'Kimi', 'qwen': 'Qwen'}

# ---------- 1. style fingerprint per family -------------------------------------------------------
def feats(t):
    w = t.split(); nw = max(len(w), 1)
    sents = [s for s in re.split(r'(?<=[.!?])\s+', t) if s.strip()]
    per = lambda pat: 100 * len(re.findall(pat, t)) / nw
    return {'Commas': per(','), 'Dashes': per('[—–]'), 'Brackets': per(r'\('), 'Semicolons': per(';'),
            'Word length': np.mean([len(x) for x in w]), 'Sentence\nlength': nw / max(len(sents), 1)}
F = pd.DataFrame([feats(t) for t in train['text'].fillna('')]); F['family'] = train['family']
M = F.groupby('family').mean().loc[FAMS]
Z = (M - M.min()) / (M.max() - M.min())
Zt = Z.T; Zt.index = ['Commas', 'Dashes', 'Brackets', 'Semicolons', 'Word len.', 'Sent. len.']
fig, ax = plt.subplots(figsize=(16.3, 6.0))
ax.imshow(Zt.values, cmap=PURPLE, aspect='auto', vmin=0, vmax=1)
ax.set_yticks(range(len(Zt)), Zt.index)
ax.xaxis.tick_top(); ax.set_xticks(range(6), [NICE[f] for f in FAMS], rotation=30, ha='left', rotation_mode='anchor')
ax.tick_params(length=0)
for sp_ in ax.spines.values(): sp_.set_visible(False)
ax.set_xticks(np.arange(-.5, 6), minor=True); ax.set_yticks(np.arange(-.5, len(Zt)), minor=True)
ax.grid(which='minor', color='white', linewidth=6); ax.tick_params(which='minor', length=0)
fig.tight_layout(); fig.savefig(f'{OUT}/style.png', dpi=150); plt.close(fig)
print(M.round(2).to_string())

# ---------- 2. StyleDistance (centred) PaCMAP, one panel per family -------------------------------
import pacmap
E = np.load('/tmp/claude-0/s/365220237148/scratchpad/poster/sd.npy')
E = E - E.mean(0)
xy = pacmap.PaCMAP(n_components=2, random_state=0).fit_transform(E)
from sklearn.neighbors import NearestNeighbors
d, _ = NearestNeighbors(n_neighbors=20).fit(xy).kneighbors(xy)
keep = d[:, -1] < 5 * np.median(d[:, -1])            # hide a tiny far-away clump (identical embeddings)
print('isolated texts', train.loc[~keep, 'text'].str[:60].tolist())
print('pacmap outliers hidden', (~keep).sum())
fig, axes = plt.subplots(2, 3, figsize=(16.3, 5.6))
for ax, f in zip(axes.ravel(), FAMS):
    m = (train['family'] == f).values
    ax.scatter(xy[~m & keep, 0], xy[~m & keep, 1], s=10, c='#D6D1DA', linewidths=0)
    ax.scatter(xy[m & keep, 0], xy[m & keep, 1], s=16, c='#82318E', linewidths=0)
    ax.set_title(NICE[f], fontsize=44, fontweight='bold', pad=8)
    ax.set_xticks([]); ax.set_yticks([])
    for k, setlim in ((0, ax.set_xlim), (1, ax.set_ylim)):
        lo, hi = xy[keep, k].min(), xy[keep, k].max(); pad = 0.06 * (hi - lo); setlim(lo - pad, hi + pad)
    for s in ax.spines.values(): s.set_color('#E4DFE8')
fig.tight_layout(h_pad=1.0, w_pad=0.6); fig.savefig(f'{OUT}/pacmap.png', dpi=150); plt.close(fig)

# ---------- 3. family confusion of the final 10-model blend (out-of-fold) -------------------------
P = f'{REPO}/data/probs/'
sets = ['oof_p_lora4b_family_flat', 'oof_p_lora4b_family_hier', 'oof_p_lora_qwen35_2b', 'oof_p_lora_family_hier',
        'oof_qwen35_4b_L16', 'oof_qwen35_9b_L16', 'oof_tfidf', 'oof_p_nbsvm', 'lora9b_family_flat', 'lora9b_family_hier']
n = len(train)
B = sum((lambda p: p / p.sum(1, keepdims=True))(np.load(P + s + '.npy')[:n].astype(float)) for s in sets) / len(sets)
classes = np.array(sorted(train['model'].unique()))
pred = classes[B.argmax(1)]
from sklearn.metrics import balanced_accuracy_score, recall_score
print('blend bal-acc', balanced_accuracy_score(train['model'], pred))
pf = np.array([fam(p) for p in pred])
C = pd.crosstab(train['family'], pf).reindex(index=FAMS, columns=FAMS, fill_value=0)
R = C.div(C.sum(1), axis=0)
fig, ax = plt.subplots(figsize=(8.4, 7.6))
ax.imshow(R.values, cmap=PURPLE, vmin=0, vmax=1)
for i in range(6):
    for j in range(6):
        v = R.values[i, j]
        if v >= 0.05:
            ax.text(j, i, f'{100 * v:.0f}', ha='center', va='center', fontsize=40,
                    color='white' if v > 0.45 else INK, fontweight='bold' if i == j else 'normal')
ax.set_xticks(range(6), [NICE[f] for f in FAMS], rotation=60, ha='right', rotation_mode='anchor')
ax.set_yticks(range(6), [NICE[f] for f in FAMS])
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks(np.arange(-.5, 6), minor=True); ax.set_yticks(np.arange(-.5, 6), minor=True)
ax.grid(which='minor', color='white', linewidth=6); ax.tick_params(which='minor', length=0)
fig.tight_layout(); fig.savefig(f'{OUT}/confusion.png', dpi=150); plt.close(fig)
famacc = (pf == train['family'].values).mean()
wrong = pred != train['model'].values
within = (wrong & (pf == train['family'].values)).sum() / wrong.sum()
rec = dict(zip(classes, recall_score(train['model'], pred, average=None)))
json.dump({'family_acc': famacc, 'within_family_share_of_errors': within, 'recall': rec,
           'glm_as_claude': R.loc['glm', 'claude'], 'kimi_as_gpt': R.loc['kimi', 'gpt'], 'qwen_as_gpt': R.loc['qwen', 'gpt'],
           'words_median': float(train['text'].str.split().str.len().median()),
           'words_min': int(train['text'].str.split().str.len().min()), 'words_max': int(train['text'].str.split().str.len().max())},
          open(f'{OUT}/stats.json', 'w'), indent=1)
print(json.load(open(f'{OUT}/stats.json')))
