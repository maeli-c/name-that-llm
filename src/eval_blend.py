"""Evaluate frozen-embedding feature sets and their blends with grouped CV.

Each feature set gets a standardised logistic regression; C is picked from a small grid
(note: picked on the same folds that are reported, so scores are slightly optimistic).
Blends average the out-of-fold class probabilities.

Usage:
    python src/eval_blend.py --sets qwen35_2b_L14 roberta_L6+roberta_L-1 tfidf
A set is an .npy stem found in data/emb*/ ; join stems with '+' to concatenate them;
'tfidf' is the word+char TF-IDF logistic regression baseline.
'p:<stem>' loads saved out-of-fold class probabilities (e.g. p:nbsvm, p:lora_qwen35_2b) instead of features.

--stack also learns the blend: a logistic regression on the log-probabilities of all sets
(learns how much to trust each source and rescales over/under-confident ones, i.e. temperature).
It is scored with the same grouped folds; the base sets' C choice still uses those folds, so it is
slightly optimistic like everything else here.
"""
import argparse
import itertools
import pathlib
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore', category=FutureWarning)
DATA = pathlib.Path('data')
train = pd.read_csv(DATA / 'train.csv')
y, groups, n = train['model'].values, train['prompt_id'].values, len(train)
classes = np.unique(y)
cv = GroupKFold(n_splits=5)


def score(P):
    folds = [balanced_accuracy_score(y[te], classes[P[te].argmax(1)]) for _, te in cv.split(P, y, groups)]
    return balanced_accuracy_score(y, classes[P.argmax(1)]), np.std(folds)


def oof(model, X):
    return cross_val_predict(model, X, y, groups=groups, cv=cv, method='predict_proba', n_jobs=5)


def load(stem):
    hits = list(DATA.glob(f'**/{stem}.npy'))
    if not hits:
        raise SystemExit(f'No embedding file named {stem}.npy under data/emb*/')
    return np.load(hits[0])[:n]


def evaluate(name, Cs):
    if name.startswith('p:'):
        P = load(name[2:]).astype(float)
        return 'saved', P / P.sum(1, keepdims=True)
    if name == 'tfidf':
        model = make_pipeline(
            FeatureUnion([
                ('w', TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True)),
                ('c', TfidfVectorizer(analyzer='char', ngram_range=(3, 5), max_features=35000, sublinear_tf=True)),
            ]),
            LogisticRegression(C=2.0, max_iter=1000),
        )
        return 'n/a', oof(model, train['text'].fillna(''))
    X = np.hstack([load(s) for s in name.split('+')])
    best = None
    for C in Cs:
        P = oof(make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)), X)
        if best is None or score(P)[0] > score(best[1])[0]:
            best = (C, P)
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sets', nargs='+', required=True)
    p.add_argument('--C', type=float, nargs='+', default=[0.003, 0.01, 0.03])
    p.add_argument('--no-blends', action='store_true')
    p.add_argument('--stack', action='store_true', help='learn the blend with a logistic regression on log-probs')
    a = p.parse_args()
    probs = {}
    for name in a.sets:
        C, probs[name] = evaluate(name, a.C)
        s, sd = score(probs[name])
        print(f'{name:40s} C={C!s:<6} {s:.4f} +/- {sd:.4f}', flush=True)
    if not a.no_blends:
        for k in range(2, len(a.sets) + 1):
            for combo in itertools.combinations(a.sets, k):
                s, sd = score(sum(probs[c] for c in combo))
                print(f'{"blend: " + " | ".join(combo):40s}        {s:.4f} +/- {sd:.4f}')
    if a.stack and len(a.sets) > 1:
        Z = np.hstack([np.log(np.clip(probs[k], 1e-6, 1)) for k in a.sets])
        for C in (0.003, 0.01, 0.03, 0.1):
            s, sd = score(oof(make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)), Z))
            print(f'{"stack (C=" + str(C) + "): all sets":40s}        {s:.4f} +/- {sd:.4f}')


if __name__ == '__main__':
    main()
