"""Build the Connectivity Index panel from the decoded WDI extract."""
from pathlib import Path
OUT = Path(__file__).resolve().parents[2] / "outputs" / "dg2027"
D = str(OUT) + "/"

import pandas as pd, numpy as np

import os
# Snapshot of WDI release 2026-11-11 (percentages to 0.1, log GDP to 0.01). Set WDI_FILE to use a fresh download from fetch_wdi.py.
raw = pd.read_csv(os.environ.get('WDI_FILE', D + 'wdi_snapshot_2026-11-11.csv')).sort_values(['iso', 'year']).reset_index(drop=True)
raw['mob_c'] = raw['mob'].clip(upper=150)

COMP = {'I': 'net', 'M': 'mob_c', 'B': 'bb', 'E': 'elec'}
WEIGHTS = {
    'baseline': dict(I=.40, M=.20, B=.20, E=.20),
    'equal': dict(I=.25, M=.25, B=.25, E=.25),
    'internet': dict(I=.50, M=1/6, B=1/6, E=1/6),
    'infra': dict(I=.30, M=.15, B=.25, E=.30),
}


def coverage_years(df, thr=100):
    cnt = df.groupby('year')[[c for c in COMP.values()]].count()
    ok = (cnt >= thr).all(axis=1)
    return sorted(cnt.index[ok]), cnt


def normalise(df, years, mode='within'):
    d = df[df.year.isin(years)].copy()
    for k, c in COMP.items():
        if mode == 'within':
            g = d.groupby('year')[c]
            mn, mx = g.transform('min'), g.transform('max')
        else:  # fixed base: pooled min/max over all index years
            mn, mx = d[c].min(), d[c].max()
        d[k] = 100 * (d[c] - mn) / (mx - mn)
    return d


def index(d, w):
    num = sum(w[k] * d[k].fillna(0) for k in COMP)
    den = sum(w[k] * d[k].notna() for k in COMP)
    ci = num / den
    ci[den == 0] = np.nan
    return ci


if __name__ == '__main__':
    yrs, cnt = coverage_years(raw)
    print('index years', yrs[0], '-', yrs[-1], len(yrs))
    print(cnt.loc[[2000, 2001, 2002, 2023, 2024]])
    d = normalise(raw, yrs)
    for name, w in WEIGHTS.items():
        d['CI_' + name] = index(d, w)
    dfx = normalise(raw, yrs, mode='fixed')
    d['CI_fixed'] = index(dfx, WEIGHTS['baseline']).values
    # corrected index: past-only carry-forward of each raw component (max 3 yrs), complete cases only
    rc = raw.copy()
    for c in COMP.values():
        rc[c] = rc.groupby('iso')[c].ffill(limit=3)
    dc = normalise(rc, yrs)
    full = dc[list(COMP)].notna().all(axis=1)
    for name, w in WEIGHTS.items():
        tag = 'clean' if name == 'baseline' else 'clean_' + name
        d['CI_' + tag] = index(dc, w).where(full).values
    dcf = normalise(rc, yrs, mode='fixed')
    d['CI_clean_fixed'] = index(dcf, WEIGHTS['baseline']).where(full).values
    d['ncomp'] = d[list(COMP)].notna().sum(axis=1)
    d.to_csv(D + 'index_panel.csv', index=False)
    print(d[d.iso == 'KAZ'][['year', 'net', 'mob', 'bb', 'elec', 'CI_baseline', 'CI_fixed']].to_string())
    print('countries with CI', d.dropna(subset=['CI_baseline']).iso.nunique())
