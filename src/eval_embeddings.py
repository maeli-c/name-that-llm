"""Step 1 evaluation: logistic regression on frozen transformer embeddings (from src/embed.py).

Same protocol as the baselines: 5-fold GroupKFold on prompt_id, balanced accuracy.
Also checks whether averaging the embedding model's probabilities with the TF-IDF
logistic regression helps, i.e. whether the embeddings carry signal the n-grams miss.
Usage: python src/eval_embeddings.py
"""
import pathlib

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = pathlib.Path('data')
train = pd.read_csv(DATA / 'train.csv')
y, groups, n = train['model'].values, train['prompt_id'].values, len(train)
classes = np.unique(y)
cv = GroupKFold(n_splits=5)


def cv_proba(model, X):
    P = cross_val_predict(model, X, y, groups=groups, cv=cv, method='predict_proba', n_jobs=5)
    folds = [balanced_accuracy_score(y[te], classes[P[te].argmax(1)]) for _, te in cv.split(X, y, groups)]
    return P, balanced_accuracy_score(y, classes[P.argmax(1)]), np.std(folds)


# TF-IDF logistic regression (starter baseline) for reference and for the blend
tfidf = make_pipeline(
    FeatureUnion([
        ('w', TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True)),
        ('c', TfidfVectorizer(analyzer='char', ngram_range=(3, 5), max_features=35000, sublinear_tf=True)),
    ]),
    LogisticRegression(C=2.0, max_iter=1000),
)
P_tfidf, s, sd = cv_proba(tfidf, train['text'].fillna(''))
print(f'{"TF-IDF + LR (reference)":28s} {s:.4f} +/- {sd:.4f}')

for f in sorted((DATA / 'emb').glob('*.npy')):
    X = np.load(f)[:n]
    best = None
    for C in [0.01, 0.03, 0.1, 0.3]:
        P, s, sd = cv_proba(make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)), X)
        if best is None or s > best[1]:
            best = (C, s, sd, P)
    C, s, sd, P = best
    blend = balanced_accuracy_score(y, classes[(P + P_tfidf).argmax(1)])
    print(f'{f.stem + f" (C={C})":28s} {s:.4f} +/- {sd:.4f} | blended with TF-IDF: {blend:.4f}')
