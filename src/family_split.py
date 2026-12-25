"""Family classifier + one specialist classifier per family, vs the flat blend. Grouped 5-fold CV.

Step 1  family classifier: logistic regression over the 6 families, trained on the out-of-fold
        log-probabilities of every base model (LoRAs, embedding LRs, TF-IDF, NB-SVM).
Step 2  within-family specialists: for each family with >1 model, classifiers trained ONLY on that
        family's rows, so all their capacity goes to the fine differences (e.g. gpt-5.6-luna/sol/terra).
        Several feature sources are tried: embeddings, TF-IDF, and the base models' probabilities.
Decoding: hard  = pick the family, then the best model inside it
          soft  = P(model) = P(family) * P(model | family)
Also prints the oracle: accuracy if the family were known perfectly (upper bound for step 2 alone).

Usage: python src/family_split.py
"""
import pathlib, re, warnings
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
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
texts = train['text'].fillna('')


def cached(name):  # out-of-fold 18-way probabilities of each base model (cached for speed)
    path = DATA / 'probs' / f'oof_{name.replace(":", "_")}.npy'
    if not path.exists():
        np.save(path, eb.evaluate(name, [0.003])[1])
    return np.load(path)


BASE = ['p:lora4b_family_flat', 'p:lora4b_family_hier', 'p:lora_qwen35_2b', 'p:lora_family_hier',
        'qwen35_4b_L16', 'qwen35_9b_L16', 'tfidf', 'p:nbsvm']
P = {k: cached(k) for k in BASE}
Z = np.hstack([np.log(np.clip(P[k], 1e-6, 1)) for k in BASE])   # stacked log-probs, 144 columns
blend = sum(P.values()) / len(P)                                  # current best simple blend
EMB = {k: eb.load(k) for k in ['qwen35_4b_L16', 'qwen35_9b_L16']}

lr = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
tfidf = lambda: make_pipeline(FeatureUnion([
    ('w', TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True)),
    ('c', TfidfVectorizer(analyzer='char', ngram_range=(3, 5), max_features=35000, sublinear_tf=True))]),
    LogisticRegression(C=4.0, max_iter=2000))
bal = lambda pred: balanced_accuracy_score(y, pred)
famacc = lambda pred: (cls_fam[pred] == yf).mean()


def within(Pm):  # renormalise 18-way probabilities inside each family -> P(model | family)
    out = np.zeros_like(Pm)
    for f in range(len(fams)):
        c = cls_fam == f
        out[:, c] = Pm[:, c] / Pm[:, c].sum(1, keepdims=True)
    return out


# ---- step 1: family classifiers -------------------------------------------------------------
fam_from_blend = np.stack([blend[:, cls_fam == f].sum(1) for f in range(len(fams))], 1)
fam_stack = np.zeros((n, len(fams)))
for tr, te in folds:
    fam_stack[te] = lr(0.01).fit(Z[tr], yf[tr]).predict_proba(Z[te])
print('family accuracy (6 classes)')
print(f'  summed from flat blend     {(fam_from_blend.argmax(1) == yf).mean():.3f}')
print(f'  dedicated family LR        {(fam_stack.argmax(1) == yf).mean():.3f}')

# ---- step 2: within-family specialists ------------------------------------------------------
spec = {name: np.zeros((n, len(classes))) for name in ['emb 4B', 'emb 9B', 'tfidf', 'probs']}
for tr, te in folds:
    for f in range(len(fams)):
        members = np.where(cls_fam == f)[0]
        if len(members) == 1:
            for S in spec.values():
                S[te, members[0]] = 1.0
            continue
        m = tr[np.isin(y[tr], members)]                     # training rows of this family only
        cols = np.concatenate([members + 18 * j for j in range(len(BASE))])  # its classes' log-probs
        fits = {'emb 4B': (lr(0.003), EMB['qwen35_4b_L16']), 'emb 9B': (lr(0.003), EMB['qwen35_9b_L16']),
                'tfidf': (tfidf(), texts.values), 'probs': (lr(0.03), Z[:, cols])}
        for name, (clf, X) in fits.items():
            clf.fit(X[m], y[m])
            spec[name][np.ix_(te, clf.classes_)] = clf.predict_proba(X[te])
spec['blend renorm'] = within(blend)
spec['all specialists avg'] = sum(spec[k] for k in ['emb 4B', 'emb 9B', 'tfidf', 'probs', 'blend renorm']) / 5


def hard(Pf, Pw):  # family argmax, then best model inside it
    f = Pf.argmax(1)
    return np.where(cls_fam[None] == f[:, None], Pw, -1).argmax(1)


soft = lambda Pf, Pw: Pf[:, cls_fam] * Pw
oracle = np.eye(len(fams))[yf]

print('\nwithin-family accuracy (balanced, 18 classes)     oracle family | hard | soft    (family from dedicated LR)')
for name, Pw in spec.items():
    print(f'  {name:22s}  {bal(hard(oracle, Pw)):.4f} | {bal(hard(fam_stack, Pw)):.4f} | {bal(soft(fam_stack, Pw).argmax(1)):.4f}')

print(f'\nflat blend (reference)       {bal(blend.argmax(1)):.4f}   family acc {famacc(blend.argmax(1)):.3f}')
best = soft(fam_stack, spec['all specialists avg'])
print(f'two-stage best soft          {bal(best.argmax(1)):.4f}   family acc {famacc(best.argmax(1)):.3f}')
mix = (best + blend) / 2
print(f'average of both              {bal(mix.argmax(1)):.4f}')
print('per-fold two-stage vs flat:', ' '.join(f'{balanced_accuracy_score(y[te], best[te].argmax(1)) - balanced_accuracy_score(y[te], blend[te].argmax(1)):+.3f}' for _, te in folds))
print('\nper family: family recall | within-family acc given correct family (blend renorm -> specialists avg)')
pf = fam_stack.argmax(1)
for f in range(len(fams)):
    r = yf == f
    a0 = (hard(oracle, spec['blend renorm'])[r] == y[r]).mean()
    a1 = (hard(oracle, spec['all specialists avg'])[r] == y[r]).mean()
    print(f'  {fams[f]:7s} {(cls_fam == f).sum()} models   {(pf[r] == f).mean():.2f} | {a0:.2f} -> {a1:.2f}')
