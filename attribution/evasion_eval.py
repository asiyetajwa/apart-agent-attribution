"""Train on people versus naive machines, test on every tier, then retrain with mimics seen.

Folds are split by base stream: a human stream and the machine streams built on its runs are
always on the same side, so no run duration or thread layout leaks across.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from .evasion import TIERS, build
from .features import LATENCY_ONLY, NAMES

SEEN = {'naive': ['cron', 'cron_jitter', 'event_bot'], 'all': TIERS}
POS = [1, 3, 5, 10, 20, 40]


def evaluate(sim, feats, seen, folds=5):
    out = {t: [] for t in TIERS}
    early = {t: {p: [] for p in POS} for t in TIERS}
    for tr, te in GroupKFold(n_splits=folds).split(sim, groups=sim.group):
        a, b = sim.iloc[tr], sim.iloc[te]
        a = a[(a.kind == 'human') | a.tier.isin(seen)]
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0)
        m.fit(a[feats].to_numpy(), (a.kind == 'machine').astype(int), sample_weight=np.where(a.kind == 'machine', (a.kind == 'human').sum() / (a.kind == 'machine').sum(), 1.0))
        p = m.predict_proba(b[feats].to_numpy())[:, 1]
        b = b.assign(p=p)
        for tier in TIERS:
            x = b[(b.kind == 'human') | (b.tier == tier)]
            out[tier].append(roc_auc_score(x.kind == 'machine', x.p))
            for pos in POS:
                y = x[x.pos == pos]
                if y.kind.nunique() == 2:
                    early[tier][pos].append(roc_auc_score(y.kind == 'machine', y.p))
    return ({t: {'mean': float(np.mean(v)), 'std': float(np.std(v))} for t, v in out.items()},
            {t: {str(p): float(np.mean(v)) for p, v in d.items() if v} for t, d in early.items()})


COUPLING = ['lat_task', 'first_in_task', 'overlap', 'lat_actor', 'coupled_now', 'coupled_frac']
FEATURE_SETS = [('latency_only', LATENCY_ONLY), ('coupling_only', COUPLING),
                ('timing_without_coupling', [f for f in NAMES if f not in COUPLING]), ('full_timing', NAMES)]

if __name__ == '__main__':
    df = pd.read_parquet(sys.argv[1])
    seeds = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '0').split(',')]
    res = {}
    for seed in seeds:
        sim = build(df, seed=seed)
        if seed == seeds[0]:
            sim.to_parquet(sys.argv[2].replace('.json', '.parquet'))
        for fs_name, feats in FEATURE_SETS:
            for seen_name, seen in SEEN.items():
                auc, early = evaluate(sim, feats, seen)
                res[f'seed{seed}/{fs_name}/trained_on_{seen_name}'] = {'auroc': auc, 'auroc_by_event_position': early}
                print(seed, fs_name, seen_name, {t: f"{v['mean']:.3f}" for t, v in auc.items()}, flush=True)
    json.dump(res, open(sys.argv[2], 'w'), indent=1)
