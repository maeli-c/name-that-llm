"""Name That LLM: linear SVM baseline (18-class) on word + char TF-IDF features.

Usage:
    python src/svm_baseline.py                 # uses ./data or Kaggle input dirs
    python src/svm_baseline.py --data-dir path --C 0.1 0.5 1.0

Evaluation mirrors the starter notebook: 5-fold GroupKFold on prompt_id
(test prompts are unseen), scored with balanced accuracy (leaderboard metric).
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

CANDIDATES = [
    pathlib.Path('data'),
    pathlib.Path('/kaggle/input/competitions/name-that-llm'),
    pathlib.Path('/kaggle/input/name-that-llm'),
]


def build_pipeline(C: float) -> Pipeline:
    features = FeatureUnion(
        [
            ('word_tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True)),
            ('char_tfidf', TfidfVectorizer(analyzer='char', ngram_range=(3, 5), max_features=35000, sublinear_tf=True)),
        ]
    )
    # LinearSVC handles the 18 classes with one-vs-rest (18 binary SVMs)
    return Pipeline([('features', features), ('clf', LinearSVC(C=C, max_iter=5000))])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=pathlib.Path)
    parser.add_argument('--C', type=float, nargs='+', default=[0.1, 0.3, 1.0])
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--report', action='store_true', help='print per-class report for best C')
    args = parser.parse_args()

    data_dir = args.data_dir or next(p for p in CANDIDATES if (p / 'train.csv').exists())
    train_df = pd.read_csv(data_dir / 'train.csv')
    test_df = pd.read_csv(data_dir / 'test.csv')
    X, y, groups = train_df['text'].fillna(''), train_df['model'], train_df['prompt_id']
    print(f'Train {train_df.shape} | classes: {y.nunique()} | prompts: {groups.nunique()} | test {test_df.shape}')

    cv = GroupKFold(n_splits=args.folds)
    results = {}
    for C in args.C:
        preds = cross_val_predict(build_pipeline(C), X, y, groups=groups, cv=cv, n_jobs=-1)
        fold_bacc = [balanced_accuracy_score(y.iloc[te], preds[te]) for _, te in cv.split(X, y, groups)]
        results[C] = (balanced_accuracy_score(y, preds), accuracy_score(y, preds), np.std(fold_bacc), preds)
        print(f'C={C:<6} balanced acc {results[C][0]:.4f} +/- {results[C][2]:.4f} | accuracy {results[C][1]:.4f}')

    best_C = max(results, key=lambda c: results[c][0])
    print(f'Best C = {best_C} (balanced acc {results[best_C][0]:.4f})')
    if args.report:
        print(classification_report(y, results[best_C][3], digits=3))

    model = build_pipeline(best_C).fit(X, y)
    submission = pd.DataFrame({'id': test_df['id'], 'model': model.predict(test_df['text'].fillna(''))})
    submission.to_parquet('submission.parquet', index=False)
    print(f'Saved submission.parquet with {len(submission)} rows.')


if __name__ == '__main__':
    main()
