from pathlib import Path
OUT = Path(__file__).resolve().parents[2] / "outputs" / "dg2027"
D = str(OUT) + "/"

import json, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C1, C2, C3 = '#257de0', '#f47230', '#00b894'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'lines.linewidth': 1.4})
W = 3.45


def style(ax):
    ax.grid(axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(length=2, width=0.5)


# Fig 1: per-year naive RMSE, original vs corrected index
b = json.load(open(D + 'results_forecast_base.json'))['rolling_peryear']['naive']
c = json.load(open(D + 'results_forecast_clean.json'))['rolling_peryear']['naive']
yrs = sorted(int(y) for y in b)
fig, ax = plt.subplots(figsize=(W, 1.9))
ax.plot(yrs, [b[str(y)] for y in yrs], color=C2, marker='o', ms=3)
ax.plot(yrs, [c[str(y)] for y in yrs], color=C1, marker='o', ms=3)
ax.text(2023.15, b['2023'], 'Renormalized index\n(preprint rule)', color=INK, va='center', ha='left', fontsize=7.5)
ax.text(2024.3, c['2024'] - 0.2, 'Corrected index', color=INK, va='top', ha='right', fontsize=7.5)
ax.set_ylabel('Naive error, RMSE (index points)'); ax.set_ylim(0, 10); ax.set_xticks(yrs[::2]); ax.set_xlim(2011.5, 2026.8)
style(ax); fig.tight_layout(pad=0.3); fig.savefig(D + 'fig1.pdf'); fig.savefig(D + 'fig1.png', dpi=200)

# Fig 2: income-group mean Internet use (balanced panel) - ordered groups, one hue light->dark
g = pd.read_csv(D + 'group_means.csv', index_col=0); g.index = g.index.astype(int)
shade = {'HIC': '#0d3b75', 'UMC': '#1f5fae', 'LMC': '#4f8fdb', 'LIC': '#8fbaf0'}
lab = {'HIC': 'High income', 'UMC': 'Upper-middle', 'LMC': 'Lower-middle', 'LIC': 'Low income'}
fig, ax = plt.subplots(figsize=(W, 2.0))
for k in ['HIC', 'UMC', 'LMC', 'LIC']:
    ax.plot(g.index, g[k], color=shade[k])
    off = {'HIC': -3.5, 'LMC': 3.5}.get(k, 0)
    ax.text(2024.4, g.loc[2024, k] + off, lab[k], va='center', fontsize=7.5, color=INK)
net = pd.read_csv(D + 'index_panel.csv').pivot(index='year', columns='iso', values='net')
for iso, ls in [('KAZ', '-'), ('TJK', '--')]:
    s = net[iso].loc[2005:2024]
    ax.plot(s.index, s.values, color=C2, lw=1.1, ls=ls)
    ax.text(2024.4, s.iloc[-1] + (3 if iso == 'KAZ' else -4.5), 'Kazakhstan' if iso == 'KAZ' else 'Tajikistan',
            va='center', fontsize=7.5, color=INK)
ax.set_ylabel('Internet users (percent of population)'); ax.set_ylim(0, 100); ax.set_xlim(2005, 2030.5)
ax.set_xticks([2005, 2010, 2015, 2020, 2024])
style(ax); fig.tight_layout(pad=0.3); fig.savefig(D + 'fig2.pdf'); fig.savefig(D + 'fig2.png', dpi=200)

# Fig 3: hindcast RMSE by horizon
H = pd.read_csv(D + 'hindcast.csv')
hc = H.groupby(['model', 'h'])['e'].apply(lambda e: np.sqrt(np.mean(e ** 2))).unstack(0)
fig, ax = plt.subplots(figsize=(W, 1.9))
for m, col, name in [('flat', C2, 'No change'), ('linear', C3, 'Recent linear trend'), ('logistic', C1, 'Logistic')]:
    ax.plot(hc.index, hc[m], color=col, marker='o', ms=2.5)
    ax.text(12.3, hc.loc[12, m], name, va='center', fontsize=7.5, color=INK)
ax.set_xlabel('Forecast horizon (years after 2012)'); ax.set_ylabel('Forecast error, RMSE (index points)')
ax.set_xlim(0.5, 16.2); ax.set_ylim(0, 20); ax.set_xticks([1, 3, 5, 8, 12])
style(ax); fig.tight_layout(pad=0.3); fig.savefig(D + 'fig3.pdf'); fig.savefig(D + 'fig3.png', dpi=200)
print('ok')
