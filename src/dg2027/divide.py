"""Convergence analysis and scenario hindcast."""
from pathlib import Path
OUT = Path(__file__).resolve().parents[2] / "outputs" / "dg2027"
D = str(OUT) + "/"

import json, warnings
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
P = pd.read_csv(D + 'index_panel.csv').sort_values(['iso', 'year'])
CA = ['KAZ', 'UZB', 'KGZ', 'TJK', 'TKM']
OUT = {}

# ---------------- sigma convergence on absolute Internet use (balanced panel 2005-2024)
net = P.pivot(index='iso', columns='year', values='net')
bal = net.loc[:, 2005:2024].dropna()
OUT['balanced_n'] = len(bal)


def gini(x):
    x = np.sort(np.asarray(x)); n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


sig = pd.DataFrame({'sd': bal.std(), 'cv': bal.std() / bal.mean(), 'gini': bal.apply(gini),
                    'mean': bal.mean()})
OUT['sigma'] = sig.loc[[2005, 2010, 2015, 2020, 2024]].round(3).to_dict()
OUT['sd_peak_year'] = int(sig['sd'].idxmax()); OUT['sd_peak'] = float(sig['sd'].max())
inc = P[['iso', 'income']].drop_duplicates().set_index('iso')['income']
grp = bal.groupby(inc.reindex(bal.index)).mean()
OUT['group_means'] = grp[[2005, 2015, 2024]].round(1).to_dict()
OUT['gap_hic_lic'] = {int(y): float(grp.loc['HIC', y] - grp.loc['LIC', y]) for y in [2005, 2010, 2015, 2020, 2024]}
OUT['gap_hic_lmc'] = {int(y): float(grp.loc['HIC', y] - grp.loc['LMC', y]) for y in [2005, 2010, 2015, 2020, 2024]}
OUT['ca_net'] = net.loc[CA, [2005, 2015, 2024]].round(1).to_dict()
sig.to_csv(D + 'sigma.csv')
grp.T.to_csv(D + 'group_means.csv')

# ---------------- beta convergence on logit Internet use, 2005 -> 2024
eps = 0.5


def logit(p):
    p = np.clip(p, eps, 100 - eps) / 100
    return np.log(p / (1 - p))


b = pd.DataFrame({'l0': logit(bal[2005]), 'g': (logit(bal[2024]) - logit(bal[2005])) / 19,
                  'raw0': bal[2005], 'rawg': (bal[2024] - bal[2005]) / 19})
b['income'] = inc.reindex(b.index)
b['ca'] = b.index.isin(CA).astype(int)
m1 = smf.ols('g ~ l0', b).fit(cov_type='HC1')
m2 = smf.ols('g ~ l0 + C(income, Treatment("HIC"))', b).fit(cov_type='HC1')
m3 = smf.ols('g ~ l0 + ca', b).fit(cov_type='HC1')
OUT['beta'] = dict(b=float(m1.params['l0']), se=float(m1.bse['l0']), p=float(m1.pvalues['l0']), r2=float(m1.rsquared),
                   n=int(m1.nobs), halflife=float(np.log(2) / -m1.params['l0']) if m1.params['l0'] < 0 else None,
                   b_cond=float(m2.params['l0']), p_cond=float(m2.pvalues['l0']),
                   ca=float(m3.params['ca']), ca_p=float(m3.pvalues['ca']))
print(m1.summary().tables[1]); print(m3.params, m3.pvalues)
b.to_csv(D + 'beta.csv')

# relative position of Central Asia in the clean index
ci = P.pivot(index='iso', columns='year', values='CI_clean')
OUT['ca_ci'] = ci.loc[CA, [2005, 2015, 2024]].round(1).to_dict()
OUT['ci_sd'] = {int(y): float(ci[y].std()) for y in [2005, 2010, 2015, 2020, 2024]}
rank = ci.rank(ascending=False)
OUT['ca_rank'] = {c: {int(y): (int(rank.loc[c, y]) if not np.isnan(rank.loc[c, y]) else None) for y in [2005, 2015, 2024]}
                  for c in CA}
OUT['ci_n'] = {int(y): int(ci[y].notna().sum()) for y in [2005, 2015, 2024]}

# ---------------- scenario hindcast: fit to <=2012, score 2013-2024 on clean index
def logistic(t, K, r, t0):
    return K / (1 + np.exp(-r * (t - t0)))


def scen(s, end, horizon):
    h = s[s.index <= end].dropna()
    t = h.index.values.astype(float); y = h.values
    out = {}
    yrs = np.arange(end + 1, end + horizon + 1)
    out['flat'] = np.repeat(y[-1], len(yrs))
    # recent-trend linear on last 7 years, bounded to [0,100]
    k = min(7, len(y))
    c = np.polyfit(t[-k:], y[-k:], 1)
    out['linear'] = np.clip(np.polyval(c, yrs), 0, 100)
    try:
        p, _ = curve_fit(logistic, t, y, p0=[min(100, y.max() * 1.1), 0.3, t.mean()],
                         bounds=([y.max(), 0.01, 1980], [100, 3, 2060]), maxfev=20000)
        out['logistic'] = logistic(yrs, *p)
    except Exception:
        out['logistic'] = np.full(len(yrs), np.nan)
    return yrs, out


rows = []
for iso, s in ci.iterrows():
    s = s.dropna()
    if s.index.min() > 2004 or 2012 not in s.index or len(s[s.index <= 2012]) < 8:
        continue
    yrs, o = scen(s, 2012, 12)
    for m, v in o.items():
        for yy, vv in zip(yrs, v):
            if yy in s.index:
                rows.append((iso, m, yy - 2012, s[yy] - vv))
H = pd.DataFrame(rows, columns=['iso', 'model', 'h', 'e'])
hc = H.groupby(['model', 'h'])['e'].apply(lambda e: np.sqrt(np.mean(e ** 2))).unstack(0)
OUT['hindcast_rmse'] = hc.loc[[1, 3, 5, 8, 12]].round(2).to_dict()
OUT['hindcast_n'] = int(H.iso.nunique())
kz = H[H.iso == 'KAZ'].pivot(index='h', columns='model', values='e')
OUT['hindcast_kaz'] = kz.loc[[5, 12]].round(2).to_dict()
print(hc.round(2)); print(kz.round(2))
H.to_csv(D + 'hindcast.csv', index=False)

# empirical error bands by horizon (pooled across countries & scenario = flat)
q = H[H.model == 'flat'].groupby('h')['e'].quantile([0.1, 0.9]).unstack()
OUT['band_flat_h12'] = q.loc[12].round(2).to_dict()

# Kazakhstan 2025-2035 scenarios on the clean index
s = ci.loc['KAZ'].dropna()
yrs, o = scen(s, 2024, 11)
OUT['kaz_2035'] = {m: float(v[-1]) for m, v in o.items()}
OUT['kaz_2030'] = {m: float(v[5]) for m, v in o.items()}
OUT['kaz_ci_2024'] = float(s[2024])
pd.DataFrame(o, index=yrs).to_csv(D + 'kaz_scen.csv')
# preprint-style full-history logistic and pre-2018 logistic on the original index for reference
s0 = P[P.iso == 'KAZ'].set_index('year')['CI_baseline']
def logi_end(s, end, until):
    h = s[s.index <= end]; t = h.index.values.astype(float)
    p, _ = curve_fit(logistic, t, h.values, p0=[80, 0.3, 2010], bounds=([h.max(), 0.01, 1980], [100, 3, 2060]), maxfev=20000)
    return float(logistic(until, *p)), [float(x) for x in p]
OUT['kaz_logistic_full'] = logi_end(s0, 2024, 2049)
OUT['kaz_logistic_pre2018'] = logi_end(s0, 2017, 2049)
print(json.dumps({k: OUT[k] for k in ['beta', 'kaz_2035', 'kaz_logistic_full', 'kaz_logistic_pre2018', 'ca_rank', 'gap_hic_lic']}, indent=1))
json.dump(OUT, open(D + 'results_divide.json', 'w'), indent=1, default=float)
