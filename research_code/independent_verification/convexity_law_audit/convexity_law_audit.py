import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared_helpers'))

import numpy as np
import pandas as pd
from scipy.stats import skew, spearmanr, theilslopes

from audit_common import ASSETS, OUT, SEED, asset_cell, block_indices, calendar_mean, compare, gain, location, path_bias, path_gain, protocols, result_json

DEST = Path(__file__).resolve().parent
ORIGINAL = OUT / 'convexity_law_20261114'


def law():
    cells = []
    for asset in ASSETS:
        for country, rows in asset_cell(asset).groupby('Country'):
            simple = rows.Simple.to_numpy()
            huber = location(simple)
            cells.append(dict(Asset=asset, Country=country, N=len(simple), Mean=100*simple.mean(),
                              Huber=100*huber, Gap=100*(huber-simple.mean()), HV=50*simple.var(),
                              SkewLog=skew(rows.Log, bias=False)))
    bank = pd.DataFrame(cells)
    estimates = []
    for name in ('housing+bonds', *ASSETS, 'equity ex DEU'):
        if name == 'housing+bonds':
            d = bank[bank.Asset.isin(['housing', 'bonds'])]
        elif name == 'equity ex DEU':
            d = bank[(bank.Asset == 'equity') & (bank.Country != 'DEU')]
        else:
            d = bank[bank.Asset.eq(name)]
        slope = theilslopes(d.Gap, d.HV)
        estimates.append(dict(Sample=name, N=len(d), Slope=slope.slope, Lo=slope.low_slope,
                              Hi=slope.high_slope, Spearman=spearmanr(d.Gap, d.HV).statistic, MeanGap=d.Gap.mean()))
    return bank, pd.DataFrame(estimates)


def law_uncertainty(cells, rng, clustered=False):
    d = cells[cells.Asset.ne('equity')]
    if clustered:
        d = d.sort_values(['Country','Asset'])
    x, y = d.HV.to_numpy(), d.Gap.to_numpy()
    if clustered:
        start = 2*rng.integers(0, len(d)//2, (9999, len(d)//2))
        ids = np.column_stack([start, start+1])
    else:
        ids = rng.integers(0, len(d), (1999, len(d)))
    i,j = np.triu_indices(len(d),1)
    dx, dy = x[ids[:,i]]-x[ids[:,j]], y[ids[:,i]]-y[ids[:,j]]
    slopes = np.nanmedian(np.divide(dy, dx, out=np.full_like(dy,np.nan), where=dx!=0),axis=1)
    return np.quantile(slopes,(.025,.975)).tolist()


def forecasts(min_n, windows, log_convention='difference'):
    build = []
    for asset in ASSETS:
        for country, d in asset_cell(asset, log_convention).groupby('Country'):
            y, logy, yrs = d.Simple.to_numpy(), d.Log.to_numpy(), d.Year.to_numpy()
            for i in range(min_n, len(d)):
                for win in windows:
                    start = i-30 if win == 'rolling30' else 0
                    trains = slice(start, i)
                    train, logtrain = y[trains], logy[trains]
                    assert yrs[i-1] < yrs[i] and len(train) >= min_n
                    variance = logtrain.var(ddof=1)
                    build.append(dict(asset=asset, c=f'{asset}_{country}', win=win, t=yrs[i], y=100*y[i],
                                      PM=100*train.mean(), HS=100*location(train),
                                      CRM=100*np.expm1(location(logtrain)+variance/2),
                                      LMC=100*np.expm1(logtrain.mean()+variance/2),
                                      TrainFrom=yrs[start], TrainThrough=yrs[i-1], NTrain=len(train)))
    return pd.DataFrame(build)


def losses(d):
    out = d.assign(**{f'L{m}': (d.y-d[m])**2 for m in ['PM', 'HS', 'CRM', 'LMC']},
                   **{f'E{m}': d.y-d[m] for m in ['PM', 'HS', 'CRM', 'LMC']})
    return out


def times(d):
    return calendar_mean(d, ['LPM', 'LHS', 'LCRM', 'LLMC', 'EPM', 'EHS', 'ECRM', 'ELMC'], 't')


def comparison_cal(d, weights):
    if weights == 'calendar':
        return times(d)
    if weights == 'equal_cells':
        # Weight each complete country×asset path equally, preserving year draws.
        cols = ['LPM', 'LHS', 'LCRM', 'LLMC']
        n = d.groupby('c').t.transform('size')
        return d.assign(**{k:d[k]/n for k in cols}).groupby('t')[cols].sum()
    raise ValueError(weights)


def build_blocks(frame, circular=False, rng=None):
    return block_indices(len(frame), 5, circular=circular, shared_rng=rng)


def stages(main, roll, rng_ab):
    fix = main[main.asset.eq('equity')]
    calendar = range(fix.t.min(),fix.t.max()+1)
    idx = block_indices(len(calendar),5,shared_rng=rng_ab)
    b = []
    for m, display in [('PM', 'pm'), ('HS', 'hs'), ('CRM', 'hc')]:
        v, lo, hi, _ = path_bias(fix, 'E'+m, 't', 'c', idx, calendar)
        b.append(dict(Forecast=display, Bias=v, Lo=lo, Hi=hi))
    links = [('CRM', 'PM', 'hc vs pm'), ('HS', 'PM', 'hs vs pm'), ('CRM', 'HS', 'hc vs hs')]
    for m, base, label in links:
        v, lo, hi, _ = path_gain(fix, 'L'+m, 'L'+base, 't', 'c', idx, calendar)
        b.append(dict(Forecast='MSE gain '+label, Bias=v, Lo=lo, Hi=hi))
    c, e, stage_d_primary_draws = [], [], None
    rng_c, rng_d = np.random.default_rng(SEED), np.random.default_rng(SEED)
    for label, sub in [('housing+bonds (primary)', main[main.asset.ne('equity')]),
                       ('housing', main[main.asset.eq('housing')]), ('bonds', main[main.asset.eq('bonds')])]:
        cal = range(sub.t.min(),sub.t.max()+1); idx = block_indices(len(cal),5,shared_rng=rng_c)
        for m, base, tag in links:
            v, lo, hi, _ = path_gain(sub, 'L'+m, 'L'+base, 't', 'c', idx, cal)
            c.append(dict(Sample=label, Stat='MSE gain '+tag, Value=v, Lo=lo, Hi=hi))
        for m, display in [('PM', 'pm'), ('HS', 'hs'), ('CRM', 'hc')]:
            c.append(dict(Sample=label, Stat='bias '+display,
                          Value=sub.groupby('c')['E'+m].mean().mean(), Lo=np.nan, Hi=np.nan))
    for win, d in roll.groupby('win', sort=False):
        for tag, sub in [('housing+bonds', d[d.asset.ne('equity')]), ('equity', d[d.asset.eq('equity')]),
                         ('housing', d[d.asset.eq('housing')]), ('bonds', d[d.asset.eq('bonds')])]:
            name = tag+' '+win+{'housing+bonds':' (primary)', 'equity':' (discovery)'}.get(tag,'')
            cal = range(sub.t.min(),sub.t.max()+1); idx = block_indices(len(cal),5,shared_rng=rng_d)
            if win == 'rolling30' and tag == 'housing+bonds':
                stage_d_primary_draws = idx
            for m in ['CRM', 'LMC', 'HS']:
                v, lo, hi, _ = path_gain(sub, 'L'+m, 'LPM', 't', 'c', idx, cal)
                e.append(dict(Sample=name, Model=m, GainVsPM=v, Lo=lo, Hi=hi))
    assert stage_d_primary_draws is not None
    return pd.DataFrame(b), pd.DataFrame(c), pd.DataFrame(e), stage_d_primary_draws


def primary_checks(roll, replay):
    d = roll[roll.win.eq('rolling30') & roll.asset.ne('equity')]
    result = []
    calendar = range(d.t.min(),d.t.max()+1)
    for scheme, circular in [('replayed', False), ('reset',False), ('circular', True)]:
        idx = replay if scheme == 'replayed' else block_indices(len(calendar),5,circular=circular)
        for m, base in [('CRM', 'PM'), ('LMC', 'PM'), ('CRM', 'LMC')]:
            val, lo, hi, sims = path_gain(d, 'L'+m, 'L'+base, 't', 'c', idx, calendar)
            result.append(dict(Weights='equal_normalized_cells', Scheme=scheme, Model=m, Base=base,
                               Gain=val, Lo=lo, Hi=hi))
            if m == 'CRM' and base == 'PM':
                crm = sims
            elif m == 'LMC':
                lo, hi = np.quantile(crm-sims,(.025,.975))
                point = path_gain(d, 'LCRM', 'LPM', 't', 'c', idx, calendar)[0]-val
                result.append(dict(Weights='common_denominator_increment', Scheme=scheme, Model='CRM', Base='LMC',
                                   Gain=point, Lo=lo, Hi=hi))
    for weights in ('calendar', 'equal_cells'):
        cal = comparison_cal(d, weights)
        for circular in [False, True]:
            idx = build_blocks(cal, circular=circular)
            for m, base in [('CRM', 'PM'), ('LMC', 'PM'), ('CRM', 'LMC')]:
                val, lo, hi, _ = gain(cal, 'L'+m, 'L'+base, idx)
                result.append(dict(Weights=weights, Scheme='circular' if circular else 'reset', Model=m, Base=base,
                                   Gain=val, Lo=lo, Hi=hi))
    return pd.DataFrame(result)


def main():
    protocol = protocols(ORIGINAL)
    cells, a = law()
    rng_ab=np.random.default_rng(SEED)
    a_lo,a_hi=law_uncertainty(cells,rng_ab)
    a['ReplayedLo'],a['ReplayedHi']=np.nan,np.nan
    a.loc[a.Sample.eq('housing+bonds'),['ReplayedLo','ReplayedHi']]=[a_lo,a_hi]
    expanding = forecasts(20, ['expanding'])
    windows = forecasts(30, ['expanding', 'rolling30'])
    assert windows.loc[windows.win.eq('rolling30'), 'NTrain'].eq(30).all()
    b, c, e, stage_d_primary_draws = stages(losses(expanding), losses(windows),rng_ab)
    p = primary_checks(losses(windows),stage_d_primary_draws)
    exp_alias = expanding.rename(columns={'PM':'pm','HS':'hs','CRM':'hc','asset':'a'})
    fx = exp_alias[exp_alias.a.eq('equity')].copy()
    fx.c = fx.c.str.replace('equity_', '', regex=False)
    checks = [
        ('Law_Cells', cells, ['Asset', 'Country']),
        ('Fix_Forecasts', fx, ['c', 't']),
        ('ConfirmFix_Forecasts', exp_alias[exp_alias.a.ne('equity')], ['a', 'c', 't']),
        ('StageD_Forecasts', windows, ['asset', 'c', 'win', 't']),
        ('Fix_Results', b, ['Forecast']), ('ConfirmFix_Results', c, ['Sample', 'Stat']),
        ('StageD_Results', e, ['Sample','Model']),
    ]
    quality, numerical = {}, []
    for name, table, keys in checks:
        differences, info = compare(table, pd.read_csv(ORIGINAL/(name+'.csv')), keys)
        numerical.append(differences.assign(Table=name))
        quality[name] = info
    all_diffs = pd.concat(numerical, ignore_index=True)
    all_diffs.to_csv(DEST/'Discrepancies.csv', index=False)
    for name, data in [('StageA', a), ('StageB', b), ('StageC', c), ('StageD', e), ('StageD_Primary_Weights', p)]:
        data.to_csv(DEST/(name+'.csv'), index=False)
    windows.to_csv(DEST/'Independent_StageD_Forecasts.csv', index=False)
    result_json(DEST, {'Protocols':list(protocol), 'Keys':quality,
                      'StageA_Independent_CountryCluster95':law_uncertainty(cells,np.random.default_rng(SEED),clustered=True),
                      'MainWindowStrictlyPast':bool((windows.TrainThrough < windows.t).all()),
                      'Last30AvailableNotCalendar':int(((windows.t-windows.TrainFrom) > 30)[windows.win.eq('rolling30')].sum())})
    print(a.to_string(index=False)); print(b.to_string(index=False)); print(p.to_string(index=False))
    print(all_diffs[all_diffs.OutsideTolerance.gt(0)].to_string(index=False))


if __name__ == '__main__':
    main()
