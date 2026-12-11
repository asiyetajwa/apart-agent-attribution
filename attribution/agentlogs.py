"""Build the labelled event table from AgentLogs (risenlab/agentlogs, CC BY 4.0).

One row per agent session: who started it (actor = the GitHub account on the session), when,
which task (thread) it belongs to, when the agent finished, and the trigger surface label.
"""
import glob
import sys

import numpy as np
import pandas as pd

from .features import NAMES, actor_features
from .labels import SURFACE, UNCERTAIN_PROGRAMMATIC


def load(root):
    cols = ['id', 'task', 'user', 'event', 'created_at', 'completed_at']
    s = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(f'{root}/agent_sessions/*.parquet'))])
    t = pd.read_parquet(glob.glob(f'{root}/agent_tasks/*.parquet')[0], columns=['id', 'repository', 'custom_agent', 'automation_id'])
    t = t.rename(columns={'id': 'task_id'})
    t['repo'] = [r['full_name'] if r is not None else None for r in t.repository]
    t['automation'] = t.automation_id.notna().to_numpy() | np.array([bool(c and c.get('is_automation')) for c in t.custom_agent])
    s['task_id'] = [x['id'] if x is not None else None for x in s.task]
    s['actor'] = [u['id'] if u is not None else None for u in s.user]
    s['surface'] = [e['type'] if e is not None else None for e in s.event]
    s = s.merge(t[['task_id', 'repo', 'automation']], on='task_id', how='left')
    s['label'] = s.surface.map(SURFACE)
    # A task GitHub marks as an automation is machine-started whatever surface it reports.
    s.loc[s.automation.fillna(False).astype(bool), 'label'] = 'machine'
    s['programmatic'] = s.surface.isin(UNCERTAIN_PROGRAMMATIC)
    s = s.dropna(subset=['actor', 'created_at'])
    s['t'] = s.created_at.astype('int64') / 1e3
    s['done'] = s.completed_at.astype('int64').where(s.completed_at.notna()) / 1e3
    return s[['id', 'actor', 'task_id', 'repo', 'surface', 'label', 'programmatic', 't', 'done']]


def featurize(s, split_credentials=False):
    """split_credentials=False: one timing stream per GitHub account, as a defender sees it.
    True: machine-started runs form their own stream, as if the automation had its own credential."""
    s = s.copy()
    s['stream'] = s.actor.astype(str)
    if split_credentials:
        s.loc[s.label == 'machine', 'stream'] = s.stream + '|machine'
    s = s.sort_values(['stream', 't']).reset_index(drop=True)
    parts = []
    for _, g in s.groupby('stream', sort=False):
        parts.append(actor_features(g.t.to_numpy(), g.done.to_numpy(dtype=float), g.task_id.to_numpy()))
    X = pd.DataFrame(np.vstack(parts), columns=NAMES)
    return pd.concat([s, X], axis=1)


if __name__ == '__main__':
    root, out = sys.argv[1], sys.argv[2]
    df = featurize(load(root), split_credentials=len(sys.argv) > 3 and sys.argv[3] == 'split')
    df.to_parquet(out)
    print(df.label.value_counts(dropna=False).to_string())
    print(df.groupby('label').actor.nunique().to_string())
