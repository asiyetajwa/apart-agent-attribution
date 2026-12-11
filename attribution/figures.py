"""Report figures from results/*.json. Every number plotted is read from our own run output.

Bars: mean and spread over three seeds (results/ladder_summary.json). Curves: seed 0."""
import json
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
LABEL = {'cron': 'Cron', 'cron_jitter': 'Cron + jitter', 'event_bot': 'Event bot',
         'delay_mimic': 'Delay mimic', 'full_mimic': 'Full mimic', 'parallel_mimic': 'Parallel mimic', 'replay': 'Replay'}
MARKERS = ['o', 's', 'D', '^', 'v', 'X', 'P']

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})


def ladder(summary, out):
    tiers = list(LABEL)
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    w = 0.38
    for j, (key, name) in enumerate([('full_timing/naive', 'Trained on naive machines only'),
                                     ('full_timing/all', 'Trained with mimics')]):
        vals = [summary[f'{key}/{t}'][0] for t in tiers]
        errs = [summary[f'{key}/{t}'][1] for t in tiers]
        xs = [i + (j - 0.5) * (w + 0.02) for i in range(len(tiers))]
        ax.bar(xs, [v - 0.5 for v in vals], bottom=0.5, width=w, color=SERIES[j], yerr=errs, ecolor=INK2, label=name)
        for x, v in zip(xs, vals):
            ax.text(x, max(v, 0.5) + 0.012, f'{v:.2f}', ha='center', va='bottom', fontsize=7, color=INK)
    ax.axhline(0.5, color=INK2, lw=0.8)
    ax.set_xlim(-1.05, len(tiers) - 0.45)
    ax.text(-1.0, 0.505, 'chance', color=INK2, fontsize=7, ha='left', va='bottom')
    ax.set_xticks(range(len(tiers)), [LABEL[t].replace(' ', chr(10), 1) if ' ' in LABEL[t] else LABEL[t] for t in tiers])
    ax.set_ylim(0.4, 1.07)
    ax.set_ylabel('AUROC, machine vs person')
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def early(res, out):
    key = 'seed0/full_timing/trained_on_all'
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for i, (t, name) in enumerate(LABEL.items()):
        d = res[key]['auroc_by_event_position'][t]
        xs = [int(p) for p in d]
        ys = list(d.values())
        ax.plot(xs, ys, color=SERIES[i], lw=2, marker=MARKERS[i], ms=5, markeredgecolor='white', markeredgewidth=1, label=name)
    ax.legend(frameon=False, fontsize=7.5, loc='lower right', ncol=2)
    ax.set_xscale('log')
    ax.set_xticks([1, 3, 5, 10, 20, 40], ['1', '3', '5', '10', '20', '40'])
    ax.set_xlim(0.9, 48)
    ax.set_ylim(0.45, 1.03)
    ax.axhline(0.5, color=INK2, lw=0.8)
    ax.set_xlabel('Instructions seen from the stream so far')
    ax.set_ylabel('AUROC at that instruction')
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


if __name__ == '__main__':
    res = json.load(open(sys.argv[1] + '/evasion_seeds.json'))
    summary = json.load(open(sys.argv[1] + '/ladder_summary.json'))
    ladder(summary, sys.argv[2] + '/fig_ladder.png')
    early(res, sys.argv[2] + '/fig_early.png')
