import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared_helpers'))

import numpy as np
import pandas as pd
from scipy.stats import skew, spearmanr

from audit_common import OUT, SEED, asset_cell, block_indices, compare, goyal, jst, location, path_bias, path_gain, protocols, result_json

DEST = Path(__file__).resolve().parent
ORIGINAL = OUT / 'disaster_share_20261114'


def exploration(eq):
    cases, logs, rolling = [], [], []
    for country, d in eq.groupby('Country'):
        y, z, yrs = d.Simple.to_numpy(), d.Log.to_numpy(), d.Year.to_numpy()
        hub, raw = location(y), y.mean()
        cases.append(dict(Country=country, N=len(y), Mean=100*raw, Median=100*np.median(y),
                          Huber=100*hub, Gap=100*(hub-raw), Share=(hub-raw)/hub,
                          Skew=skew(y,bias=False), CrashFreq=np.mean(y<=-.2)))
        logs.append(dict(Country=country, GapSimple=100*(hub-raw), HalfVar=50*y.var(),
                         GapLog=100*(location(z)-z.mean()), SkewLog=skew(z,bias=False)))
        for t in range(eq.Year.min()+29,yrs[-1]+1):
            w=y[(yrs>=t-29)&(yrs<=t)]
            if len(w)>=25:
                rolling.append(dict(Country=country, End=t, Gap=100*(location(w)-w.mean())))
    return pd.DataFrame(cases), pd.DataFrame(logs), pd.DataFrame(rolling)


def paths(eq):
    records = []
    for country, d in eq.groupby('Country'):
        years=d.Year.to_numpy()
        for typ in ['simple','log']:
            values = d[typ.capitalize()].to_numpy()*100
            for i in range(20,len(d)):
                y=values[:i]
                assert years[i-1]<years[i]
                f, h = y.mean(), location(y)
                records.append(dict(Country=country,Target=typ,Year=years[i],TrainThrough=years[i-1],Y=values[i],
                                    PMError=values[i]-f, HubError=values[i]-h, Shift=h-f))
    a=pd.DataFrame(records)
    return a.assign(PMLoss=a.PMError**2,HubLoss=a.HubError**2,ErrorDiff=-a.Shift)


def by_country(data, typ):
    p = data.groupby('Country').agg(Var=('Y','var'),Shift=('Shift','mean'),
                                    PMLoss=('PMLoss','mean'),HubLoss=('HubLoss','mean'),ErrorDiff=('ErrorDiff','mean'))
    return p.assign(Gain=100*(1-p.HubLoss/p.PMLoss),Target=typ).reset_index()


def evaluate(p):
    confirm, b, country = [], [], {}
    rc, rb = np.random.default_rng(SEED), np.random.default_rng(SEED)
    for typ in ['simple','log']:
        main=p[p.Target.eq(typ)]
        years=range(main.Year.min(),main.Year.max()+1)
        ix = block_indices(len(years),5,shared_rng=rc)
        g, lo, hi, _ = path_gain(main,'HubLoss','PMLoss','Year','Country',ix,years)
        c=by_country(main,typ)
        country[typ]=c
        confirm.append(dict(Target=typ,Years=main.Year.nunique(),Gain=g,Lo=lo,Hi=hi,
                            MeanShift=main.Shift.mean(),
                            Spearman_loss_var=spearmanr(-c.Gain,c.Var).statistic,Share_neg_countries=np.mean(c.Gain<0)))
        for sample, sub in [('all',main),('excl DEU',main[main.Country.ne('DEU')]),
                            ('excl wars',main[~(main.Year.between(1914,1918) | main.Year.between(1939,1945))])]:
            # Recovered RNG order includes one draw bank for the unprinted PM interval.
            # The war sensitivity in the source uses only the remaining calendar labels.
            dates=sorted(sub.Year.unique())
            ih,ip,idiff=(block_indices(len(dates),5,shared_rng=rb) for _ in range(3))
            hb,hlo,hhi,_=path_bias(sub,'HubError','Year','Country',ih,dates)
            pm,plo,phi,_=path_bias(sub,'PMError','Year','Country',ip,dates)
            diff,dlo,dhi,_=path_bias(sub,'ErrorDiff','Year','Country',idiff,dates)
            v=by_country(sub,typ)
            beta=np.linalg.lstsq(np.column_stack([np.ones(len(v)),v.Var/200]),v.ErrorDiff,rcond=None)[0][1]
            b.append(dict(Target=typ,Sample=sample,HuberBias=hb,HB_Lo=hlo,HB_Hi=hhi,PMBias=pm,PM_Lo=plo,PM_Hi=phi,
                          Diff=diff,D_Lo=dlo,D_Hi=dhi,Slope_on_halfvar=beta, Spearman=spearmanr(v.Var,v.ErrorDiff).statistic))
    return pd.DataFrame(confirm),pd.DataFrame(b),country


def block_gap(y, rng, disjoint):
    if not disjoint:
        samples=y[block_indices(len(y),5,draws=2999,shared_rng=rng)]
        sims=[100*(series.mean()-location(series)) for series in samples]
        return np.quantile(sims,(.025,.975))
    pieces = [y[i:i+5] for i in range(0,len(y),5)]
    chosen = rng.integers(0,len(pieces),(2999,len(pieces)))
    sims = []
    for row in chosen:
        series = np.concatenate([pieces[i] for i in row])
        sims.append(100*(series.mean()-location(series)))
    return np.quantile(sims,(.025,.975))


def horizons(disjoint):
    raw = goyal().loc['1927-01':'2017-12']
    assert len(raw)==1092 and raw.index.equals(pd.period_range('1927-01','2017-12',freq='M'))
    bank = []
    rng=np.random.default_rng(SEED)
    for h in (1,3,6,12,24,36):
        d=raw.iloc[:len(raw)//h*h]
        ys = (1+d.Gross.to_numpy()).reshape(-1,h).prod(1)-(1+d.RF.to_numpy()).reshape(-1,h).prod(1)
        zl = d.Log.to_numpy().reshape(-1,h).sum(1)
        for typ, vals in [('simple',ys),('log',zl)]:
            lo,hi = block_gap(vals,rng,disjoint)
            bank.append(dict(h=h,Target=typ,N=len(vals),Gap_mean_minus_Huber=100*(vals.mean()-location(vals)),
                             Lo=lo,Hi=hi,HalfVar=50*vals.var(),Skew=skew(vals,bias=False)))
    return pd.DataFrame(bank)


def main():
    log = protocols(ORIGINAL)
    raw=asset_cell('equity','difference')
    countries, simplelog, rolling = exploration(raw)
    past=paths(raw)
    confirm, bias, country = evaluate(past)
    horizon=horizons(disjoint=False)
    literal=horizons(disjoint=True)
    literal.to_csv(DEST/'Horizon_NonOverlapping_Bootstrap.csv',index=False)
    checks = [
        ('By_Country',countries,['Country']),('Simple_vs_Log',simplelog,['Country']),
        ('Rolling30_Gap',rolling,['Country','End']),('Confirm_Results',confirm,['Target']),
        ('Confirm_ByCountry_simple',country['simple'],['Country']),('Confirm_ByCountry_log',country['log'],['Country']),
        ('Bias_Results',bias,['Target','Sample']),('Horizon_Results',horizon,['Target','h']),
    ]
    numerical, quality = [], {}
    for name, new, keys in checks:
        new.to_csv(DEST/(name+'.csv'),index=False)
        original=pd.read_csv(ORIGINAL/(name+'.csv'))
        differences, info=compare(new,original,keys)
        numerical.append(differences.assign(Table=name)); quality[name]=info
    dd=pd.concat(numerical,ignore_index=True)
    dd.to_csv(DEST/'Discrepancies.csv',index=False)
    ex=simplelog[simplelog.Country.ne('DEU')]
    germany=past[past.Country.eq('DEU') & past.Target.eq('simple')]
    biggest=germany.loc[germany.Y.abs().idxmax()]
    g1923=jst().loc[lambda u:u.iso.eq('DEU') & u.year.eq(1923)].iloc[0]
    out = {'Protocols':list(log),'Coverage':quality,'Exploration':{
        'RightSkewCountries':int(countries.Skew.gt(0).sum()), 'MeanGap':countries.Gap.mean(),
        'MeanGapExDEU':ex.GapSimple.mean(),'PearsonExDEU':np.corrcoef(ex.GapSimple,-ex.HalfVar)[0,1],
        'PositiveLogGapCountries':int(simplelog.GapLog.gt(0).sum()),
        'GapVersusCrashSpearman':spearmanr(countries.Gap,countries.CrashFreq).statistic,
        'GapVersusSkewSpearman':spearmanr(countries.Gap,countries.Skew).statistic},
        'Germany':{'1923_CashRateMissing':bool(pd.isna(g1923.bill_rate)),
                   'LargestAbsoluteOOSYear':int(biggest.Year),'LargestAbsoluteOOSReturnPP':float(biggest.Y),
                   'VarianceRatioWithVersusWithoutMax':float(germany.Y.var()/germany.loc[germany.Year.ne(biggest.Year),'Y'].var())},
        'MaxTrainThroughDifference':int((past.TrainThrough-past.Year).max()),
        'HorizonNonMonotoneSteps':int(horizon.query('Target=="simple"').Gap_mean_minus_Huber.diff().lt(0).sum())}
    result_json(DEST,out)
    print(confirm.to_string(index=False)); print(bias.to_string(index=False)); print(dd[dd.OutsideTolerance.gt(0)].to_string(index=False))


if __name__=='__main__':
    main()
