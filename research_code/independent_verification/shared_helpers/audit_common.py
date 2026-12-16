import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy.optimize import brentq, least_squares
from scipy.stats import norm


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs'
JST = OUT / 'jst_panel_20261113'
ARCHIVE = OUT / 'hao_wang_archival_20261113' / 'PredictorData2017.xlsx'
VINTAGE25 = ROOT / 'data/raw/goyal_hao_wang/PredictorData2025.xlsx'
SEED = 20261114
DRAWS = 4999
ASSETS = {'equity': 'eq_tr', 'housing': 'housing_tr', 'bonds': 'bond_tr'}
FEATURES = ['DP', 'DY', 'EP', 'BM', 'NTIS', 'TBL', 'LTY', 'LTR', 'DFY', 'DFR', 'INFL', 'SVAR']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocols(folder):
    out = {p.name: json.loads(p.read_text()) for p in sorted(folder.glob('PROTOCOL*.json'))}
    assert out and (folder / 'RESULT_RU.md').is_file()
    return out


def result_json(dest, value):
    (dest / 'Verification.json').write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def read_book(path, sheet):
    with path.open('rb') as source:
        workbook = load_workbook(source, read_only=True, data_only=True)
        header, *data = workbook[sheet].values
        workbook.close()
    return pd.DataFrame(data, columns=header)


@lru_cache
def jst():
    p = json.loads((JST / 'PROTOCOL_BEFORE_RUN.json').read_text())
    raw = JST / p['Source']['Workbook']
    assert digest(raw) == p['Source']['SHA256']
    d = read_book(raw, p['Source']['Sheet'])
    return d[d.iso.isin(p['EligibleCountries'])].sort_values(['iso', 'year'])


def asset_cell(asset, log_convention='on_excess'):
    d = jst()[['iso', 'year', ASSETS[asset], 'bill_rate']].dropna().copy()
    d.columns = ['Country', 'Year', 'gross_asset', 'bill']
    d.Year = d.Year.astype(int)
    d['Simple'] = d.gross_asset - d.bill
    if log_convention == 'on_excess':
        assert d.Simple.min() > -1
        d['Log'] = np.log1p(d.Simple)
    elif log_convention == 'difference':
        d['Log'] = np.log1p(d.gross_asset) - np.log1p(d.bill)
    else:
        raise ValueError(log_convention)
    return d


@lru_cache
def goyal(vintage=2017):
    p = ARCHIVE if vintage == 2017 else VINTAGE25
    d = read_book(p, 'Monthly')
    key = d.yyyymm.astype(str).str.fullmatch(r'[0-9]{6}')
    d = d[key].copy()
    d.index = pd.PeriodIndex(d.yyyymm.astype(str), freq='M')
    assert d.index.is_unique and d.index.is_monotonic_increasing
    d = d.apply(pd.to_numeric, errors='coerce')
    f = pd.DataFrame(index=d.index)
    f['Simple'] = d.CRSP_SPvw - d.Rfree
    f['Log'] = np.log1p(d.CRSP_SPvw) - np.log1p(d.Rfree)
    f['LogOnExcess'] = np.log1p(f.Simple)
    f['Gross'] = d.CRSP_SPvw
    f['RF'] = d.Rfree
    f['DP'] = np.log(d.D12) - np.log(d.Index)
    f['DY'] = np.log(d.D12) - np.log(d.Index.shift(1))
    f['EP'] = np.log(d.E12) - np.log(d.Index)
    f['BM'] = d['b/m']
    f['NTIS'] = d.ntis
    f['TBL'] = d.tbl
    f['LTY'] = d.lty
    f['LTR'] = d.ltr
    f['DFY'] = d.BAA - d.AAA
    f['DFR'] = d.corpr - d.ltr
    f['INFL'] = d.infl.shift(1)
    f['SVAR'] = d.svar
    return f


def cutoff(values, multiple=1.345):
    return multiple * np.median(np.abs(values - np.median(values))) / .6745


def location(values):
    c = cutoff(values)
    if c <= 1e-14:
        return float(np.median(values))
    return brentq(lambda x: np.clip(values-x, -c, c).sum(), values.min(), values.max(), xtol=1e-14)


def ols(x, y):
    centered = x - x.mean()
    sd = centered.std()
    assert sd > 0
    design = np.column_stack((np.ones(len(y)), centered / sd))
    return design, np.linalg.lstsq(design, y, rcond=None)[0], sd


def fit_huber(design, y, beta, c, penalty=0.):
    if np.isinf(c):
        ridge = design.T @ design + np.diag([0., penalty])
        return np.linalg.solve(ridge, design.T @ y)
    assert c > 0
    ridge = np.diag([0., penalty])

    def score(theta):
        return design.T @ np.clip(y-design@theta, -c, c) - ridge @ theta

    def jac(theta):
        inside = np.abs(y-design@theta) < c
        return -design[inside].T @ design[inside] - ridge

    opt = least_squares(score, beta, jac=jac, ftol=1e-13, xtol=1e-13, gtol=1e-13)
    assert max(np.abs(score(opt.x))) < 5e-7
    return opt.x


def compare(ours, original, keys, tol=1e-7):
    a = ours.set_index(keys).sort_index()
    b = original.set_index(keys).sort_index()
    assert a.index.is_unique and b.index.is_unique
    same = a.index.equals(b.index)
    left, right = a.align(b, join='inner', axis=0)
    errors = []
    for name in left.columns.intersection(right.columns):
        x, y = left[name], right[name]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            valid = np.isfinite(x) & np.isfinite(y)
            delta = x[valid].astype(float)-y[valid].astype(float)
            err = float(abs(delta).max()) if valid.any() else 0.
            if (~valid).any():
                undef = (~valid) & ~(x.eq(y) | (x.isna() & y.isna()))
            else:
                undef = np.zeros(len(x), dtype=bool)
            different = int((abs(delta) > tol).sum() + np.sum(undef))
        else:
            different = int((~(x.eq(y) | (x.isna() & y.isna()))).sum())
            err = None
        errors.append({'Field': name, 'RowsCompared': len(x), 'MaxAbsError': err, 'OutsideTolerance': different})
    return pd.DataFrame(errors), {'KeysAgree': same, 'Ours': len(a), 'Original': len(b), 'Matched': len(left)}


def block_indices(n, block, seed=SEED, draws=DRAWS, circular=False, shared_rng=None):
    rng = np.random.default_rng(seed) if shared_rng is None else shared_rng
    high = n if circular else n-block+1
    starts = rng.integers(0, high, (draws, (n+block-1)//block))
    return ((starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n] % n)


def calendar_mean(d, columns, time):
    return d.groupby(time, sort=True)[columns].mean()


def gain(cal, model, base, idx):
    values = cal[[model, base]].to_numpy()
    point = 100*(1-values[:, 0].mean()/values[:, 1].mean())
    totals = values[idx].sum(1)
    sims = 100*(1-totals[:, 0]/totals[:, 1])
    return float(point), *np.quantile(sims, (.025, .975)), sims


def block_counts(idx, n):
    tagged=idx+np.arange(len(idx))[:,None]*n
    return np.bincount(tagged.ravel(),minlength=len(idx)*n).reshape(len(idx),n).astype(float)


def path_gain(d, model, base, time, cell, idx, times=None):
    """Each path's normalized MSPE receives the same weight in each draw."""
    a = d.pivot(index=time, columns=cell, values=model)
    b = d.pivot(index=time, columns=cell, values=base)
    if times is not None:
        a, b = a.reindex(times), b.reindex(times)
    assert a.index.equals(b.index) and a.columns.equals(b.columns)
    x, y = a.fillna(0).to_numpy(), b.fillna(0).to_numpy()
    w = block_counts(idx,len(a))
    xx, yy = w@x, w@y
    ratio = np.divide(xx, yy, out=np.full_like(yy, np.nan), where=yy>0)
    sims = 100*(1-np.nanmean(ratio, axis=1))
    return float(100*(1-np.mean(x.sum(0)/y.sum(0)))), *np.nanquantile(sims, (.025, .975)), sims


def path_bias(d, err, time, cell, idx, times=None):
    a = d.pivot(index=time, columns=cell, values=err)
    if times is not None:
        a = a.reindex(times)
    w = block_counts(idx,len(a))
    count, total = w@a.notna().to_numpy(float), w@a.fillna(0).to_numpy()
    sims = np.nanmean(np.divide(total, count, out=np.full_like(total,np.nan), where=count>0), axis=1)
    return float(a.mean().mean()), *np.quantile(sims,(.025,.975)), sims


def mde(sims):
    return (norm.ppf(.95) + norm.ppf(.8))*np.std(sims, ddof=1)


