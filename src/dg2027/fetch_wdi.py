"""Download the seven WDI series used by the DG 2027 analysis into a fresh snapshot.

Usage:  python src/dg2027/fetch_wdi.py            -> outputs/dg2027/wdi_fresh.csv
        WDI_FILE=outputs/dg2027/wdi_fresh.csv python src/dg2027/build_index.py
Values are rounded like the committed snapshot (percentages 0.1, log GDP 0.01) so results are comparable.
"""
from pathlib import Path
import numpy as np, pandas as pd, requests

OUT = Path(__file__).resolve().parents[2] / "outputs" / "dg2027"
API = "https://api.worldbank.org/v2"
SERIES = {'IT.NET.USER.ZS': 'net', 'IT.CEL.SETS.P2': 'mob', 'IT.NET.BBND.P2': 'bb', 'EG.ELC.ACCS.ZS': 'elec',
          'NY.GDP.PCAP.KD': 'lgdp', 'SE.SEC.ENRR': 'enr', 'SP.URB.TOTL.IN.ZS': 'urb'}


def get(url):
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return r.json()


def main():
    meta = get(f"{API}/country?format=json&per_page=400")[1]
    meta = pd.DataFrame([(c['id'], c['region']['id'], c['incomeLevel']['id']) for c in meta],
                        columns=['iso', 'region', 'income'])
    meta = meta[meta.region != 'NA']  # drop aggregates
    frames = []
    for code, name in SERIES.items():
        rows = get(f"{API}/country/all/indicator/{code}?format=json&per_page=20000&date=2000:2024")[1]
        df = pd.DataFrame([(d['countryiso3code'], int(d['date']), d['value']) for d in rows if d['value'] is not None],
                          columns=['iso', 'year', name])
        if name == 'lgdp':
            df[name] = np.log(df[name]).round(2)
        else:
            df[name] = df[name].clip(upper=409.5).round(1)
        frames.append(df.set_index(['iso', 'year']))
    panel = pd.concat(frames, axis=1).reset_index()
    grid = pd.MultiIndex.from_product([meta.iso, range(2000, 2025)], names=['iso', 'year']).to_frame(index=False)
    out = grid.merge(panel, on=['iso', 'year'], how='left').merge(meta, on='iso')
    out = out[out[list(SERIES.values())].notna().any(axis=1).groupby(out.iso).transform('any')]
    cols = ['iso', 'region', 'income', 'year'] + list(SERIES.values())
    OUT.mkdir(parents=True, exist_ok=True)
    out[cols].to_csv(OUT / 'wdi_fresh.csv', index=False)
    print('saved', OUT / 'wdi_fresh.csv', out.iso.nunique(), 'economies')


if __name__ == '__main__':
    main()
