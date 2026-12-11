"""Evasion ladder: machine controllers of rising skill drive real agent runs.

Every simulated stream borrows a real human stream from AgentLogs: its agent run durations and
its thread (task) structure. Only who decides *when* to send the next instruction changes. So
the ground truth is known by design (Track 2 style) and everything else stays real.

Tiers, from naive to evasive:
  cron            fixed period, aligned to the clock
  cron_jitter     fixed period with uniform jitter of a quarter period
  event_bot       reacts to each finished run after a few seconds
  delay_mimic     reacts to each finished run after a delay drawn from real human latencies
  full_mimic      replays a specific real person's latencies and only acts in that person's
                  active hours of the day
  parallel_mimic  full_mimic, and also dispatches new work while a run is still going as often as
                  the donor did, with the donor's own gaps between such back-to-back instructions
  replay          copies a real person's instruction times outright (shifted to start with the
                  base stream), so its rhythm is human by construction, but it does not watch
                  these runs: only coupling to this agent's own runs can give it away
"""
import numpy as np
import pandas as pd

from .features import NAMES, actor_features

TIERS = ['cron', 'cron_jitter', 'event_bot', 'delay_mimic', 'full_mimic', 'parallel_mimic', 'replay']
MAX_EVENTS = 60


def human_streams(df, min_events=10, n=3000, seed=0):
    h = df[df.label.isin(['live_human', 'async_human'])]
    sizes = h.groupby('stream').size()
    keep = sizes[sizes >= min_events].index.to_numpy()
    rng = np.random.default_rng(seed)
    keep = rng.choice(keep, size=min(n, len(keep)), replace=False)
    out = []
    for sid, g in h[h.stream.isin(keep)].sort_values('t').groupby('stream'):
        g = g.head(MAX_EVENTS)
        dur = (g.done - g.t).to_numpy(dtype=float)
        dur = np.where(np.isfinite(dur) & (dur > 0), dur, np.nanmedian(dur[dur > 0]) if np.any(dur > 0) else 600.0)
        out.append({'stream': sid, 't': g.t.to_numpy(), 'dur': dur, 'thread': g.task_id.to_numpy()})
    return out


def human_latencies(streams):
    """Gaps between a run finishing and the same person's next instruction (positive only)."""
    lat = []
    for s in streams:
        done = s['t'] + s['dur']
        gap = s['t'][1:] - done[:-1]
        lat.append(gap[gap > 0])
    return np.concatenate(lat)


def simulate(tier, base, donor, lat_pool, rng):
    """Instruction times for one machine stream on the base stream's runs."""
    n, dur, t0 = len(base['t']), base['dur'], base['t'][0]
    t = np.empty(n)
    if tier in ('cron', 'cron_jitter'):
        period = float(np.clip(np.median(np.diff(base['t'])), 300, 7 * 86400))
        period = min([300, 600, 900, 1800, 3600, 7200, 21600, 43200, 86400, 604800], key=lambda p: abs(p - period))
        start = np.ceil(t0 / period) * period
        t = start + period * np.arange(n)
        if tier == 'cron_jitter':
            t = t + rng.uniform(-period / 4, period / 4, n)
        return np.sort(t)
    if tier == 'replay':
        d = donor['t'] - donor['t'][0]
        if len(d) < n:  # loop the donor's gaps if it is shorter
            gaps = np.diff(donor['t'])
            d = np.concatenate([[0.0], np.cumsum(np.resize(gaps, n - 1))])
        return t0 + d[:n]
    t[0] = t0
    donor_lat = human_latencies([donor]) if tier in ('full_mimic', 'parallel_mimic') else None
    if donor_lat is not None and len(donor_lat) < 3:
        donor_lat = lat_pool
    d_done = donor['t'] + donor['dur']
    early = donor['t'][1:] < d_done[:-1]  # donor sent the next instruction before the run finished
    p_par = float(early.mean()) if len(early) else 0.0
    par_gaps = np.diff(donor['t'])[early] if early.any() else np.array([30.0])
    hours = ((donor['t'] % 86400) // 3600).astype(int)
    active = np.bincount(hours, minlength=24) > 0
    for i in range(1, n):
        ready = t[i - 1] + dur[i - 1]
        if tier == 'parallel_mimic' and rng.random() < p_par:
            t[i] = t[i - 1] + rng.choice(par_gaps)
            continue
        if tier == 'event_bot':
            d = rng.lognormal(np.log(5.0), 0.5)
        elif tier == 'delay_mimic':
            d = rng.choice(lat_pool)
        else:
            d = rng.choice(donor_lat)
        nxt = ready + d
        if tier in ('full_mimic', 'parallel_mimic'):
            for _ in range(48):  # wait until the donor's active hours
                if active[int((nxt % 86400) // 3600)]:
                    break
                nxt += 3600
        t[i] = nxt
    return t


def build(df, seed=0, n=3000):
    rng = np.random.default_rng(seed)
    streams = human_streams(df, n=n, seed=seed)
    lat_pool = human_latencies(streams)
    rows = []

    def add(kind, tier, base_id, t, s):
        done = t + s['dur']
        X = actor_features(t, done, s['thread'])
        f = pd.DataFrame(X, columns=NAMES)
        f['kind'], f['tier'], f['group'], f['pos'] = kind, tier, base_id, np.arange(len(t)) + 1
        rows.append(f)

    for i, s in enumerate(streams):
        add('human', 'human', i, s['t'], s)
    for i, s in enumerate(streams):
        donor = streams[(i + 1 + rng.integers(len(streams) - 1)) % len(streams)]
        for tier in TIERS:
            add('machine', tier, i, simulate(tier, s, donor, lat_pool, rng), s)
    return pd.concat(rows, ignore_index=True)
