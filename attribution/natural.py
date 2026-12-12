"""Natural experiment on real AgentLogs follow-ups: do people pause longer after longer runs?

For every instruction that follows an earlier one in the same task and arrives after that
earlier run finished, we pair the earlier run's duration with the reply latency (time from the
run finishing to the follow-up). A person reviewing the work should take longer after a longer
run; a controller that ignores the result should not. Spearman correlation per starter class,
with a bootstrap 95% interval over accounts.

Usage: python3 -m attribution.natural <al_account_v2.parquet> <out.json>
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def pairs(df):
    d = df.sort_values(['task_id', 't'])
    prev_t, prev_done = d.groupby('task_id').t.shift(), d.groupby('task_id').done.shift()
    ok = prev_t.notna() & (d.t >= prev_done)
    return pd.DataFrame({'label': d.label[ok], 'actor': d.actor[ok],
                         'run': (prev_done - prev_t)[ok], 'lat': (d.t - prev_done)[ok]})


def main(src, out, boots=500, seed=0):
    p = pairs(pd.read_parquet(src, columns=['actor', 'task_id', 'label', 't', 'done']))
    p = p[(p.run > 0) & (p.lat > 0)]
    rng = np.random.default_rng(seed)
    res = {}
    for lab, g in p.groupby('label'):
        rho = spearmanr(g.run, g.lat).statistic
        actors = g.actor.unique()
        idx = g.groupby('actor').indices
        bs = []
        for _ in range(boots):
            pick = np.concatenate([idx[a] for a in rng.choice(actors, len(actors))])
            s = g.iloc[pick]
            bs.append(spearmanr(s.run, s.lat).statistic)
        res[lab] = {'spearman': round(float(rho), 3), 'ci95': [round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])],
                    'pairs': int(len(g)), 'accounts': int(len(actors)),
                    'median_latency_s': round(float(g.lat.median()), 1)}
        print(lab, res[lab], flush=True)
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
