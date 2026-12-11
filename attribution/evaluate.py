"""Baselines first, then the full timing model, with folds split by actor.

No actor appears in both the training and the test side of a fold, so the model cannot win by
recognising an account it has already seen.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import LATENCY_ONLY, NAMES
from .labels import CLASSES

HIST_BINS = [(1, 1, 'first event'), (2, 4, '2-4 events'), (5, 19, '5-19 events'), (20, 10**9, '20+ events')]


def models():
    return {
        'majority': (DummyClassifier(strategy='most_frequent'), []),
        'latency_logistic': (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')), LATENCY_ONLY),
        'full_timing_gbm': (HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight='balanced', random_state=0), NAMES),
    }


def weights(y):
    # Every class counts equally, so 2.5K machine sessions are not drowned by 430K async ones.
    counts = y.value_counts()
    return y.map(lambda c: len(y) / (len(counts) * counts[c])).to_numpy()


def score(y, p):
    return {
        'macro_f1': f1_score(y, p, labels=CLASSES, average='macro', zero_division=0),
        'balanced_acc': balanced_accuracy_score(y, p),
        **{f'recall_{c}': recall_score(y, p, labels=[c], average='macro', zero_division=0) for c in CLASSES},
    }


def run(df, folds=5, seed=0):
    df = df[df.label.isin(CLASSES)].reset_index(drop=True)
    y = df.label
    n_events = np.rint(10 ** df.n_hist).astype(int)
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    res = {m: [] for m in models()}
    pooled = {m: np.empty(len(df), dtype=object) for m in models()}
    for k, (tr, te) in enumerate(cv.split(df, y, groups=df.actor)):
        for name, (model, cols) in models().items():
            X = df[cols].to_numpy() if cols else np.zeros((len(df), 1))
            Xtr, Xte = X[tr], X[te]
            if name == 'latency_logistic':
                Xtr, Xte = np.nan_to_num(Xtr, nan=-1), np.nan_to_num(Xte, nan=-1)
            model.fit(Xtr, y.iloc[tr]) if name != 'full_timing_gbm' else model.fit(Xtr, y.iloc[tr])
            p = model.predict(Xte)
            pooled[name][te] = p
            res[name].append(score(y.iloc[te], p))
        print(f'fold {k} done', file=sys.stderr)
    summary = {}
    for name, rows in res.items():
        r = pd.DataFrame(rows)
        summary[name] = {c: {'mean': float(r[c].mean()), 'std': float(r[c].std())} for c in r.columns}
        cm = confusion_matrix(y, pooled[name], labels=CLASSES)
        summary[name]['confusion'] = {'labels': CLASSES, 'rows_true': cm.tolist()}
        by = {}
        for lo, hi, tag in HIST_BINS:
            m = (n_events >= lo) & (n_events <= hi)
            if m.sum():
                by[tag] = {'n': int(m.sum()), **score(y[m], pooled[name][m])}
        summary[name]['by_history'] = by
    return summary, pooled


if __name__ == '__main__':
    df = pd.read_parquet(sys.argv[1])
    summary, _ = run(df)
    json.dump(summary, open(sys.argv[2], 'w'), indent=1)
    for name, s in summary.items():
        print(name, {k: f"{v['mean']:.3f}±{v['std']:.3f}" for k, v in s.items() if isinstance(v, dict) and 'mean' in v})
