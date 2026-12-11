"""Causal timing features for one inbound instruction to an agent.

Every feature for an event uses only that event's own timestamp and what happened before it
(the same actor's earlier instructions and the agent's earlier completions). Nothing reads
message text, model names or the trigger surface. So a feature vector exists from the very
first event, and the same code scores a live stream as it arrives.
"""
import bisect
import math

import numpy as np

HIST = 50  # earlier events of the same actor that a feature may look back over
PERIODS = {'p60s': 60.0, 'p1h': 3600.0, 'p1d': 86400.0, 'p1w': 604800.0}
NAMES = [
    'lat_task', 'first_in_task', 'overlap',  # latency after the agent's previous output in this thread
    'lat_actor', 'coupled_now',  # latency after any of this actor's agent runs finished
    'gap_actor', 'n_hist', 'review_corr',
    'gap_mean', 'gap_std', 'burstiness', 'frac_fast',
    'hour_entropy', 'sleep_gap_h', 'weekend_frac', 'coupled_frac',
    *[f'tick_{k}' for k in PERIODS],
]
LATENCY_ONLY = ['lat_task', 'first_in_task', 'overlap']


def _log(x):
    return math.log10(max(x, 0.0) + 1.0)


def _rayleigh(times, period):
    if len(times) < 3:
        return np.nan
    ang = 2 * np.pi * (np.asarray(times) % period) / period
    return float(np.hypot(np.cos(ang).mean(), np.sin(ang).mean()))


def actor_features(created, completed, thread):
    """Features for one actor's events, given in time order.

    created: start times (epoch seconds) of each inbound instruction.
    completed: when the agent run it started finished (nan if unknown).
    thread: id of the conversation or task each instruction belongs to.
    Returns an (n, len(NAMES)) array.
    """
    n = len(created)
    out = np.full((n, len(NAMES)), np.nan)
    last_done_in_thread = {}
    review = []  # (length of the run just finished, pause before the next instruction)
    done_sorted = []  # completion times seen so far (all earlier runs of this actor)
    for i in range(n):
        t = created[i]
        f = {}
        prev = last_done_in_thread.get(thread[i])
        if prev is None:
            f['lat_task'], f['first_in_task'], f['overlap'] = -1.0, 1.0, 0.0
        else:
            f['lat_task'] = _log(t - prev)
            f['first_in_task'] = 0.0
            f['overlap'] = 1.0 if t < prev else 0.0
        k = bisect.bisect_right(done_sorted, t)
        if k:
            lat = t - done_sorted[k - 1]
            f['lat_actor'] = _log(lat)
            f['coupled_now'] = 1.0 if lat <= 600 else 0.0
        else:
            f['lat_actor'], f['coupled_now'] = -1.0, 0.0
        lo = max(0, i - HIST)
        past = created[lo:i + 1]
        f['n_hist'] = math.log10(i + 1)
        f['gap_actor'] = _log(t - created[i - 1]) if i > 0 else -1.0
        if i >= 2:
            gaps = np.diff(past)
            lg = np.log10(gaps + 1.0)
            f['gap_mean'], f['gap_std'] = float(lg.mean()), float(lg.std())
            m, s = gaps.mean(), gaps.std()
            f['burstiness'] = float((s - m) / (s + m)) if s + m > 0 else 0.0
            f['frac_fast'] = float((gaps < 60).mean())
        if i >= 4:
            hours = ((np.asarray(past) % 86400) // 3600).astype(int)
            counts = np.bincount(hours, minlength=24) / len(hours)
            nz = counts[counts > 0]
            f['hour_entropy'] = float(-(nz * np.log(nz)).sum() / np.log(24))
            occupied = np.flatnonzero(np.bincount(hours, minlength=24))
            ring = np.concatenate([occupied, occupied[:1] + 24])
            f['sleep_gap_h'] = float(np.diff(ring).max() - 1)
            wd = ((np.asarray(past) // 86400) + 3) % 7  # 1970-01-01 was a Thursday; 5,6 = Sat,Sun
            f['weekend_frac'] = float((wd >= 5).mean())
            for k, p in PERIODS.items():
                f[f'tick_{k}'] = _rayleigh(past, p)
        # Share of this actor's earlier instructions that came within 10 minutes of a run finishing.
        # Review time: people pause longer after longer runs (AgentLogs: +0.44 to +0.68 s per second
        # of run, results/README). A controller that draws its delays blind to the run does not.
        if prev is not None and i > 0 and not math.isnan(completed[i - 1]) and t >= completed[i - 1]:
            review.append((completed[i - 1] - created[i - 1], t - completed[i - 1]))
        recent = review[-HIST:]
        if len(recent) >= 4:
            a = np.argsort(np.argsort([r[0] for r in recent]))
            b = np.argsort(np.argsort([r[1] for r in recent]))
            c = np.corrcoef(a, b)[0, 1]
            f['review_corr'] = float(c) if np.isfinite(c) else 0.0
        f['coupled_frac'] = np.nan
        out[i] = [f.get(k, np.nan) for k in NAMES]
        if i >= 1:
            out[i, NAMES.index('coupled_frac')] = np.nanmean(out[lo:i + 1, NAMES.index('coupled_now')])
        if not math.isnan(completed[i]):
            bisect.insort(done_sorted, completed[i])
        last_done_in_thread[thread[i]] = completed[i] if not math.isnan(completed[i]) else t
    return out
