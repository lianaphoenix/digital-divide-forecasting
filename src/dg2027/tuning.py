from pathlib import Path
OUT = Path(__file__).resolve().parents[2] / "outputs" / "dg2027"
D = str(OUT) + "/"
import numpy as np, pandas as pd, json, itertools
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
P = pd.read_csv(D + 'index_panel.csv').sort_values(['iso', 'year'])
SOC = ['lgdp', 'elec', 'mob', 'enr', 'urb']
d = P[['iso', 'year', 'CI_clean'] + SOC].rename(columns={'CI_clean': 'y'}).copy()
d[SOC] = d.groupby('iso')[SOC].ffill(); g = d.groupby('iso')
d['l1'], d['l2'] = g['y'].shift(1), g['y'].shift(2)
for s in SOC: d[s + '_x'] = g[s].shift(1)
F = ['l1', 'l2'] + [s + '_x' for s in SOC]
d = d.dropna(subset=['y'] + F)
cfg = {}
for leaf, mf in itertools.product([1, 5, 20], [0.33, 1.0]):
    cfg[f'rf_leaf{leaf}_mf{mf}'] = lambda leaf=leaf, mf=mf: RandomForestRegressor(300, min_samples_leaf=leaf, max_features=mf, n_jobs=2, random_state=0)
for depth, lr in itertools.product([2, 4, 6], [0.03, 0.1]):
    cfg[f'xgb_d{depth}_lr{lr}'] = lambda depth=depth, lr=lr: XGBRegressor(n_estimators=400, max_depth=depth, learning_rate=lr, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=0, verbosity=0)
res = {}
for name, mk in cfg.items():
    for target in ['level', 'delta']:
        e = []; en = []
        for Y in range(2012, 2025):
            tr, te = d[d.year < Y], d[d.year == Y]
            m = mk()
            if target == 'level':
                m.fit(tr[F], tr['y']); p = m.predict(te[F])
            else:
                m.fit(tr[F], tr['y'] - tr['l1']); p = te['l1'].values + m.predict(te[F])
            e.append(te['y'].values - p); en.append(te['y'].values - te['l1'].values)
        e, en = np.concatenate(e), np.concatenate(en)
        res[f'{name}_{target}'] = float(np.sqrt(np.mean(e ** 2)) / np.sqrt(np.mean(en ** 2)))
s = pd.Series(res).sort_values()
print(s.head(6).round(3)); print('worst', s.tail(2).round(3))
json.dump(res, open(D + 'results_tuning.json', 'w'), indent=1)
