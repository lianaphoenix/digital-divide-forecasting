"""Forecasting experiments: replication, leakage check, rolling origin, baselines, significance."""
from pathlib import Path
OUT = Path(__file__).resolve().parents[2] / "outputs" / "dg2027"
D = str(OUT) + "/"

import warnings, json
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
warnings.filterwarnings('ignore')
rng = np.random.default_rng(0)

P = pd.read_csv(D + 'index_panel.csv').sort_values(['iso', 'year'])
SOC = ['lgdp', 'elec', 'mob', 'enr', 'urb']
import os
CI = os.environ.get('CI', 'CI_baseline')
TAG = os.environ.get('TAG', 'base')
OUT = {'ci': CI}


def make(ci=None, contemporaneous=False):
    ci = ci or CI
    d = P[['iso', 'year', 'region', 'income', ci] + SOC].rename(columns={ci: 'y'}).copy()
    d[SOC] = d.groupby('iso')[SOC].ffill()  # past-only fill
    g = d.groupby('iso')
    d['l1'], d['l2'] = g['y'].shift(1), g['y'].shift(2)
    for s in SOC:
        d[s + '_x'] = d[s] if contemporaneous else g[s].shift(1)
    feats = ['l1', 'l2'] + [s + '_x' for s in SOC]
    d = d.dropna(subset=['y', 'l1', 'l2'] + feats)
    # mean past change for drift
    d['dm'] = g['y'].transform(lambda s: s.diff().expanding().mean().shift(1)).loc[d.index]
    return d, feats


def models():
    return {
        'linear': LinearRegression(),
        'rf': RandomForestRegressor(300, min_samples_leaf=5, max_features=0.5, n_jobs=2, random_state=0),
        'xgb': XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, n_jobs=2, random_state=0, verbosity=0),
    }


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def fit_predict(tr, te, feats, delta=False):
    out = {'naive': te['l1'].values,
           'drift': (te['l1'] + te['dm'].fillna(0)).values}
    ar = LinearRegression().fit(tr[['l1', 'l2']], tr['y'])
    out['ar2'] = ar.predict(te[['l1', 'l2']])
    for k, m in models().items():
        if delta:
            m.fit(tr[feats], tr['y'] - tr['l1'])
            out[k] = te['l1'].values + m.predict(te[feats])
        else:
            m.fit(tr[feats], tr['y'])
            out[k] = m.predict(te[feats])
    return out


# ---------- 1. Replicate the preprint split (train<=2017, val 2018-21, test 2022-24)
def fixed_split(ci=None, contemporaneous=False, delta=False):
    d, feats = make(ci, contemporaneous)
    tr, te = d[d.year <= 2021], d[d.year >= 2022]  # refit on train+val as final model
    pr = fit_predict(tr, te, feats, delta)
    res = {k: dict(rmse=rmse(te['y'] - v), mae=float(np.mean(np.abs(te['y'] - v)))) for k, v in pr.items()}
    return res, len(te), d, te, pr


res_leak, n_leak, d_all, _, _ = fixed_split(contemporaneous=True)
res_hon, n_hon, d_hon, te_hon, pr_hon = fixed_split(contemporaneous=False)
OUT['sample'] = dict(n_rows=len(d_hon), n_countries=int(d_hon.iso.nunique()),
                     years=[int(d_hon.year.min()), int(d_hon.year.max())], n_test=n_hon)
OUT['fixed_contemporaneous'] = res_leak
OUT['fixed_lagged'] = res_hon
print('sample', OUT['sample'])
print('LEAKY (t predictors)', {k: round(v['rmse'], 3) for k, v in res_leak.items()}, n_leak)
print('HONEST (t-1 predictors)', {k: round(v['rmse'], 3) for k, v in res_hon.items()}, n_hon)

# ---------- 2. Rolling-origin evaluation, one-year ahead, test years 2012..2024
def ets_arima(d, years):
    """Per-country Holt (damped) and ARIMA(1,1,0)+drift by conditional least squares, fit on history < year."""
    rows = []
    s_all = {iso: g.set_index('year')['y'] for iso, g in P[['iso', 'year', CI]].rename(
        columns={CI: 'y'}).dropna().groupby('iso')}
    for Y in years:
        for iso, s in s_all.items():
            h = s[s.index < Y]
            if Y not in s.index or len(h) < 6:
                continue
            try:
                f = ExponentialSmoothing(h.values, trend='add', damped_trend=True,
                                         initialization_method='estimated').fit()
                ets = float(f.forecast(1)[0])
            except Exception:
                ets = np.nan
            dy = np.diff(h.values)
            X = np.c_[np.ones(len(dy) - 1), dy[:-1]]
            b = np.linalg.lstsq(X, dy[1:], rcond=None)[0]
            ari = float(h.values[-1] + b[0] + b[1] * dy[-1])
            rows.append((iso, Y, ets, ari))
    return pd.DataFrame(rows, columns=['iso', 'year', 'ets', 'arima'])


def rolling(ci=None, years=range(2012, 2025), delta=False, with_ts=True):
    d, feats = make(ci)
    parts = []
    for Y in years:
        tr, te = d[d.year < Y], d[d.year == Y]
        pr = fit_predict(tr, te, feats, delta)
        t = te[['iso', 'year', 'y', 'region', 'income']].copy()
        for k, v in pr.items():
            t[k] = v
        parts.append(t)
    r = pd.concat(parts)
    if with_ts:
        r = r.merge(ets_arima(d, years), on=['iso', 'year'], how='left')
    return r


R = rolling()
R.to_csv(D + f'rolling_preds_{TAG}.csv', index=False)
MODELS = ['naive', 'drift', 'ar2', 'ets', 'arima', 'linear', 'rf', 'xgb']
Rc = R.dropna(subset=MODELS)
OUT['rolling_n'] = dict(rows=len(Rc), countries=int(Rc.iso.nunique()), dropped=len(R) - len(Rc))
err = {m: Rc['y'] - Rc[m] for m in MODELS}
roll = {m: dict(rmse=rmse(e), mae=float(np.mean(np.abs(e))),
                rel=rmse(e) / rmse(err['naive'])) for m, e in err.items()}
# per-year RMSE
peryear = Rc.groupby('year').apply(lambda g: pd.Series({m: rmse(g['y'] - g[m]) for m in MODELS}))
OUT['rolling'] = roll
OUT['rolling_peryear'] = peryear.round(3).to_dict()
print('ROLLING', OUT['rolling_n'])
print(pd.DataFrame(roll).T.round(3))
print(peryear.round(2))

# years in which linear beats naive
OUT['linear_beats_naive_years'] = int((peryear['linear'] < peryear['naive']).sum())
OUT['n_years'] = len(peryear)

# ---------- 3. Significance: country-cluster bootstrap and DM on yearly loss differential
def cluster_boot(a, b, B=2000):
    se_a, se_b = (Rc['y'] - Rc[a]) ** 2, (Rc['y'] - Rc[b]) ** 2
    df = pd.DataFrame({'iso': Rc['iso'], 'a': se_a, 'b': se_b})
    g = df.groupby('iso')[['a', 'b']].agg(['sum', 'count'])
    sa, sb, n = g[('a', 'sum')].values, g[('b', 'sum')].values, g[('a', 'count')].values
    k = len(n)
    obs = np.sqrt(sa.sum() / n.sum()) - np.sqrt(sb.sum() / n.sum())
    bs = []
    for _ in range(B):
        i = rng.integers(0, k, k)
        bs.append(np.sqrt(sa[i].sum() / n[i].sum()) - np.sqrt(sb[i].sum() / n[i].sum()))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(diff=float(obs), lo=float(lo), hi=float(hi))


def dm_yearly(a, b):
    ld = Rc.assign(d=(Rc['y'] - Rc[a]) ** 2 - (Rc['y'] - Rc[b]) ** 2).groupby('year')['d'].mean()
    T = len(ld); m = ld.mean(); v = ld.var(ddof=1)
    g1 = np.cov(ld.values[1:], ld.values[:-1])[0, 1]
    var = (v + 2 * g1) / T if v + 2 * g1 > 0 else v / T
    from scipy.stats import t as tdist
    stat = m / np.sqrt(var)
    return dict(stat=float(stat), p=float(2 * (1 - tdist.cdf(abs(stat), T - 1))), T=T)


sig = {}
for a in ['linear', 'rf', 'xgb', 'ar2', 'drift', 'ets', 'arima']:
    sig[a] = dict(boot=cluster_boot(a, 'naive'), dm=dm_yearly(a, 'naive'))
sig['linear_vs_ar2'] = dict(boot=cluster_boot('linear', 'ar2'), dm=dm_yearly('linear', 'ar2'))
OUT['significance'] = sig
for k, v in sig.items():
    print(k, {kk: round(vv, 3) for kk, vv in v['boot'].items()}, 'DM p=', round(v['dm']['p'], 3))

# ---------- 4. Delta target for the tree models
Rd = rolling(delta=True, with_ts=False).dropna(subset=['rf', 'xgb'])
Rd = Rd.merge(Rc[['iso', 'year']], on=['iso', 'year'])
OUT['delta'] = {m: dict(rmse=rmse(Rd['y'] - Rd[m]), rel=rmse(Rd['y'] - Rd[m]) / rmse(Rd['y'] - Rd['naive']))
                for m in ['naive', 'linear', 'rf', 'xgb']}
print('DELTA target', {k: round(v['rmse'], 3) for k, v in OUT['delta'].items()})

# ---------- 5. Weight sensitivity: errors relative to each index's own naive baseline
ws = {}
base = P[P.year.between(2002, 2024)]
WS = ['baseline', 'equal', 'internet', 'infra', 'fixed'] if CI == 'CI_baseline' else ['clean', 'clean_equal', 'clean_internet', 'clean_infra', 'clean_fixed']
for w in WS:
    r = rolling('CI_' + w, with_ts=False).dropna(subset=['linear', 'rf', 'xgb'])
    ws[w] = dict(
        corr=float(base[[CI, 'CI_' + w]].dropna().corr().iloc[0, 1]),
        sd=float(base['CI_' + w].std()),
        naive=rmse(r['y'] - r['naive']),
        linear=rmse(r['y'] - r['linear']),
        rel_linear=rmse(r['y'] - r['linear']) / rmse(r['y'] - r['naive']),
        rel_rf=rmse(r['y'] - r['rf']) / rmse(r['y'] - r['naive']),
        kz_mad=float((base[base.iso == 'KAZ']['CI_' + w] - base[base.iso == 'KAZ'][CI]).abs().mean()),
        uz_mad=float((base[base.iso == 'UZB']['CI_' + w] - base[base.iso == 'UZB'][CI]).abs().mean()),
    )
    # also the preprint fixed split for comparison
    rs, _, _, _, _ = fixed_split('CI_' + w)
    ws[w]['fixed_linear'] = rs['linear']['rmse']
    ws[w]['fixed_naive'] = rs['naive']['rmse']
OUT['weights'] = ws
print(pd.DataFrame(ws).T.round(3))

# ---------- 6. Importance and ablation (fixed split, lagged predictors)
d, feats = make()
tr, te = d[d.year <= 2021], d[d.year >= 2022]
lin = LinearRegression().fit(tr[feats], tr['y'])
rf = models()['rf'].fit(tr[feats], tr['y'])
pi_lin = permutation_importance(lin, te[feats], te['y'], n_repeats=30, random_state=0,
                                scoring='neg_root_mean_squared_error')
pi_rf = permutation_importance(rf, te[feats], te['y'], n_repeats=30, random_state=0,
                               scoring='neg_root_mean_squared_error')
OUT['importance'] = {f: dict(lin=float(a), rf=float(b)) for f, a, b in
                     zip(feats, pi_lin.importances_mean, pi_rf.importances_mean)}
OUT['coef'] = dict(zip(feats, map(float, lin.coef_)))
nolag = [f for f in feats if f not in ('l1', 'l2')]
lin_nl = LinearRegression().fit(tr[nolag], tr['y'])
OUT['ablation'] = dict(with_lags=rmse(te['y'] - lin.predict(te[feats])),
                       no_lags=rmse(te['y'] - lin_nl.predict(te[nolag])))
print('importance', {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in OUT['importance'].items()})
print('ablation', OUT['ablation'])

# ---------- 7. Focal countries in rolling evaluation
foc = {}
for iso in ['KAZ', 'UZB', 'KGZ', 'TJK', 'TKM']:
    g = Rc[Rc.iso == iso]
    if len(g):
        foc[iso] = {m: rmse(g['y'] - g[m]) for m in ['naive', 'ar2', 'linear', 'rf', 'ets']} | {'n': len(g)}
OUT['focal'] = foc
print(pd.DataFrame(foc).T.round(2))

json.dump(OUT, open(D + f'results_forecast_{TAG}.json', 'w'), indent=1, default=float)
