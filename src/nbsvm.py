"""NB-SVM / NB-LR (Wang & Manning, 2012): logistic regression on TF-IDF features scaled by
Naive Bayes log-count ratios, one binary model per class (one-vs-rest).

For class k: r_k = log( (p_k/|p_k|_1) / (q_k/|q_k|_1) ), where p_k / q_k are feature sums (+alpha)
over documents in / not in class k. The NB ratio tells the linear model up front which n-grams are
typical of each LLM, which helps when there are only ~150 examples per class.

Writes out-of-fold probabilities (grouped 5-fold CV) for train rows, then full-fit probabilities
for test rows, to data/probs/nbsvm.npy.
"""
import pathlib
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

DATA = pathlib.Path('data')
train, test = pd.read_csv(DATA / 'train.csv'), pd.read_csv(DATA / 'test.csv')
classes = np.array(sorted(train['model'].unique()))
y = np.searchsorted(classes, train['model'].values)


def features(fit_texts, *other):
    vs = [TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
          TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200000)]
    X = sparse.hstack([v.fit_transform(fit_texts) for v in vs]).tocsr()
    return [X] + [sparse.hstack([v.transform(t) for v in vs]).tocsr() for t in other]


def nblr(Xtr, ytr, Xte, C=4.0, alpha=1.0):
    P = np.zeros((Xte.shape[0], len(classes)))
    for k in range(len(classes)):
        pos = ytr == k
        p = np.asarray(Xtr[pos].sum(0)).ravel() + alpha
        q = np.asarray(Xtr[~pos].sum(0)).ravel() + alpha
        r = np.log((p / p.sum()) / (q / q.sum()))
        m = LogisticRegression(C=C, max_iter=2000).fit(Xtr.multiply(r).tocsr(), pos)
        P[:, k] = m.predict_proba(Xte.multiply(r).tocsr())[:, 1]
    return P / P.sum(1, keepdims=True)


texts, test_texts = train['text'].fillna(''), test['text'].fillna('')
oof = np.zeros((len(train), len(classes)))
for tr, te in GroupKFold(5).split(texts, y, train['prompt_id']):
    Xtr, Xte = features(texts.iloc[tr], texts.iloc[te])
    oof[te] = nblr(Xtr, y[tr], Xte)
print('NB-LR OOF balanced accuracy:', round(balanced_accuracy_score(y, oof.argmax(1)), 4))
Xtr, Xte = features(texts, test_texts)
(DATA / 'probs').mkdir(exist_ok=True)
np.save(DATA / 'probs' / 'nbsvm.npy', np.vstack([oof, nblr(Xtr, y, Xte)]).astype(np.float32))
