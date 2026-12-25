"""Specialist for one confused family group (default: claude vs glm), grouped 5-fold CV.

A binary classifier trained ONLY on texts whose true family is in the group decides which family a
text belongs to; the 18-way blend still decides the model inside the family. At prediction time it
is applied to every text whose blend puts most of its mass on the group:
    P(model) = P(group) * P(family | group, specialist) * P(model | family, blend)
Feature sources tried: embeddings, TF-IDF, the base models' probabilities, and simple style counts
(markdown, punctuation, sentence length...).

Usage: python src/pair_specialist.py [claude,glm] [gpt,kimi,qwen] ...
"""
import pathlib, re, sys, warnings
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler
import eval_blend as eb
warnings.filterwarnings('ignore')

DATA = pathlib.Path('data')
train = pd.read_csv(DATA / 'train.csv'); n = len(train)
classes = np.array(sorted(train['model'].unique()))
y = np.searchsorted(classes, train['model'].values)
family = lambda m: re.match(r'[a-z]+', m).group()
fams = np.array(sorted({family(c) for c in classes}))
cls_fam = np.searchsorted(fams, [family(c) for c in classes])
yf = cls_fam[y]
folds = list(GroupKFold(5).split(np.zeros(n), y, train['prompt_id']))
texts = train['text'].fillna('').values

BASE = ['p_lora4b_family_flat', 'p_lora4b_family_hier', 'p_lora_qwen35_2b', 'p_lora_family_hier',
        'qwen35_4b_L16', 'qwen35_9b_L16', 'tfidf', 'p_nbsvm']   # cached by family_split.py
P = [np.load(DATA / 'probs' / f'oof_{b}.npy') for b in BASE]
blend = sum(P) / len(P)
Z = np.hstack([np.log(np.clip(p, 1e-6, 1)) for p in P])
EMB = np.hstack([eb.load('qwen35_4b_L16'), eb.load('qwen35_9b_L16')])


def style(t):
    words = t.split(); sents = [s for s in re.split(r'[.!?]+\s', t) if s.strip()]
    lines = t.split('\n')
    c = lambda pat: len(re.findall(pat, t))
    return [len(words), np.log1p(len(t)), len(t) / max(len(words), 1), len(words) / max(len(sents), 1),
            c(r'\*\*'), c(r'^#+ ', ) + c(r'\n#+ '), c(r'\n\s*[-*] '), c(r'\n\s*\d+\. '), len(lines),
            c('—'), c('–'), c(' - '), c(';'), c(':'), c(r'\('), c('!'), c(r'\?'), c('"'), c('[“”]'), c('[‘’]'), c("'"),
            c(r'[\U0001F300-\U0001FAFF]'), c(r'[\u4e00-\u9fff]'), c(r'\b[A-Z]{2,}\b'), c(','), c('`'),
            c(r'\bI\b'), c(r'\byou\b'), c(r'\bHowever\b'), c(r'\bactually\b'), c(r'\breally\b')]


STY = np.array([style(t) for t in texts], float)
STY_N = STY / np.maximum(STY[:, :1], 1) * 100      # counts per 100 words (first column = word count)
STY_N[:, :4] = STY[:, :4]
lr = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
tfidf = lambda: make_pipeline(FeatureUnion([
    ('w', TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True)),
    ('c', TfidfVectorizer(analyzer='char', ngram_range=(2, 5), max_features=40000, sublinear_tf=True))]),
    LogisticRegression(C=4.0, max_iter=2000))
SOURCES = {'embeddings 4B+9B': (lambda: lr(0.003), EMB), 'tfidf': (tfidf, texts),
           'model probs': (lambda: lr(0.03), Z), 'style counts': (lambda: lr(0.1), STY_N)}


def run(group):
    g = np.searchsorted(fams, group)
    in_g = np.isin(yf, g)
    cls_in = np.isin(cls_fam, g)
    # what the blend already says: share of each family inside the group
    fam_mass = np.stack([blend[:, cls_fam == f].sum(1) for f in g], 1)
    base = fam_mass / fam_mass.sum(1, keepdims=True)
    yb = np.searchsorted(g, yf[in_g])
    out = {'blend (no specialist)': base}
    for name, (make, X) in SOURCES.items():
        Q = np.zeros((n, len(g)))
        for tr, te in folds:
            m = tr[in_g[tr]]
            Q[te] = make().fit(X[m], np.searchsorted(g, yf[m])).predict_proba(X[te])
        out[name] = Q
    out['avg of specialists'] = sum(out[k] for k in SOURCES) / len(SOURCES)
    out['avg + blend'] = (out['avg of specialists'] + base) / 2

    print(f'\n=== {" vs ".join(group)}  ({in_g.sum()} texts) ===')
    print(f'{"source":24s} family bal-acc inside group | overall 18-way bal-acc after swap-in')
    ref = balanced_accuracy_score(y, blend.argmax(1))
    for name, Q in out.items():
        acc_g = balanced_accuracy_score(yb, Q[in_g].argmax(1))
        # rebuild the 18-way probabilities: keep the group's total, redistribute it by the specialist
        new = blend.copy()
        within = np.zeros_like(blend)
        for j, f in enumerate(g):
            c = cls_fam == f
            within[:, c] = blend[:, c] / blend[:, c].sum(1, keepdims=True) * Q[:, [j]]
        new[:, cls_in] = blend[:, cls_in].sum(1, keepdims=True) * within[:, cls_in]
        tot = balanced_accuracy_score(y, new.argmax(1))
        d = [balanced_accuracy_score(y[te], new[te].argmax(1)) - balanced_accuracy_score(y[te], blend[te].argmax(1)) for _, te in folds]
        print(f'{name:24s} {acc_g:.3f}                      | {tot:.4f} ({tot - ref:+.4f}; folds {" ".join(f"{x:+.3f}" for x in d)})')
    return out


if __name__ == '__main__':
    groups = [a.split(',') for a in sys.argv[1:]] or [['claude', 'glm']]
    print(f'reference flat blend 18-way bal-acc {balanced_accuracy_score(y, blend.argmax(1)):.4f}')
    for grp in groups:
        run(grp)
