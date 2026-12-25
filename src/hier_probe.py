"""Two-level (family -> model) classifier vs flat 18-way, on frozen embeddings, grouped 5-fold CV.

P(model) = P(family) * P(model | family): one logistic regression over the 6 families
(~450 examples each) and one per family over its own models. Usage:
    python src/hier_probe.py qwen35_4b_L16 [C]
"""
import re, sys, pathlib, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

DATA = pathlib.Path('data')
train = pd.read_csv(DATA / 'train.csv')
classes = np.array(sorted(train['model'].unique()))
y = np.searchsorted(classes, train['model'].values)
family = lambda m: re.match(r'[a-z]+', m).group()
fams = np.array(sorted({family(c) for c in classes}))
cls_fam = np.searchsorted(fams, [family(c) for c in classes])   # family index of each class
yf = cls_fam[y]
X = np.load(next(DATA.glob(f'**/{sys.argv[1]}.npy')))[:len(train)]
C = float(sys.argv[2]) if len(sys.argv) > 2 else 0.003
lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))

flat, hier = np.zeros((len(y), len(classes))), np.zeros((len(y), len(classes)))
for tr, te in GroupKFold(5).split(X, y, train['prompt_id']):
    flat[te] = lr().fit(X[tr], y[tr]).predict_proba(X[te])
    Pf = lr().fit(X[tr], yf[tr]).predict_proba(X[te])            # P(family)
    for f in range(len(fams)):
        members = np.where(cls_fam == f)[0]
        if len(members) == 1:
            hier[te, members[0]] = Pf[:, f]; continue
        m = np.isin(y[tr], members)
        clf = lr().fit(X[tr][m], y[tr][m])                       # P(model | family)
        hier[np.ix_(te, clf.classes_)] = Pf[:, [f]] * clf.predict_proba(X[te])

for name, P in [('flat 18-way', flat), ('two-level', hier), ('average of both', (flat + hier) / 2)]:
    pred = P.argmax(1)
    print(f'{name:16s} model bal-acc {balanced_accuracy_score(y, pred):.4f}   family acc {(cls_fam[pred] == yf).mean():.3f}')
