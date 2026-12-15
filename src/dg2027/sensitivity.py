from pathlib import Path
OUT = Path(__file__).resolve().parents[2] / "outputs" / "dg2027"
D = str(OUT) + "/"
import numpy as np, pandas as pd, json
from sklearn.linear_model import LinearRegression
import build_index as B
raw = B.raw
yrs, _ = B.coverage_years(raw)
SOC = ['lgdp', 'elec', 'mob', 'enr', 'urb']
def idx(limit):
    rc = raw.copy()
    if limit:
        for c in B.COMP.values():
            rc[c] = rc.groupby('iso')[c].ffill(limit=limit)
    dc = B.normalise(rc, yrs)
    full = dc[list(B.COMP)].notna().all(axis=1)
    dc['y'] = B.index(dc, B.WEIGHTS['baseline']).where(full)
    return dc
def roll(dc):
    d = dc[['iso', 'year', 'y']].merge(raw[['iso', 'year'] + SOC], on=['iso', 'year']).sort_values(['iso', 'year'])
    d[SOC] = d.groupby('iso')[SOC].ffill()
    g = d.groupby('iso')
    d['l1'], d['l2'] = g['y'].shift(1), g['y'].shift(2)
    F = ['l1', 'l2'] + [s + '_x' for s in SOC]
    for s in SOC: d[s + '_x'] = g[s].shift(1)
    d = d.dropna(subset=['y'] + F)
    out = []
    for Y in range(2012, 2025):
        tr, te = d[d.year < Y], d[d.year == Y]
        p = LinearRegression().fit(tr[F], tr['y']).predict(te[F])
        out.append(pd.DataFrame({'e_n': te['y'] - te['l1'], 'e_l': te['y'] - p, 'iso': te['iso']}))
    o = pd.concat(out); r = lambda e: float(np.sqrt(np.mean(e ** 2)))
    return dict(n=len(o), countries=int(o.iso.nunique()), naive=r(o.e_n), linear=r(o.e_l), rel=r(o.e_l) / r(o.e_n))
res = {k: roll(idx(k)) for k in [0, 1, 3, 5]}
print(pd.DataFrame(res).T.round(3))
P = pd.read_csv(D + 'index_panel.csv')
ci = P.pivot(index='iso', columns='year', values='CI_clean')
pct = {c: {y: round(100 * (ci[y] < ci.loc[c, y]).sum() / ci[y].notna().sum(), 0) for y in [2005, 2015, 2024]} for c in ['KAZ', 'UZB', 'KGZ', 'TJK']}
print('percentile (share of economies scoring lower)', pct)
json.dump({'carry_forward': res, 'percentiles': pct}, open(D + 'results_sensitivity.json', 'w'), indent=1)
