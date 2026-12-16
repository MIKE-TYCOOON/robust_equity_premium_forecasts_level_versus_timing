from functools import lru_cache

import numpy as np
import pandas as pd

from audit_common import FEATURES, JST, OUT, cutoff, fit_huber, goyal, ols


def dates(values):
    return pd.PeriodIndex(values.astype(str).str.slice(0,7),freq='M')


@lru_cache
def fixed_us(target='Log'):
    """Re-estimate the 12 univariate paths from the 2017 workbook."""
    d = goyal().loc['1927-01':'2017-12']
    assert d.index.equals(pd.period_range('1927-01','2017-12',freq='M'))
    y = 100*d[target].to_numpy()
    rows = []
    for col in FEATURES:
        x = d[col].to_numpy()
        assert np.isfinite(x).all(),col
        for k in range(d.index.get_loc('1947-01'),len(d)):
            train_x = x[:k-1]
            train_y = y[1:k]
            z, beta, sd = ols(train_x,train_y)
            q = np.array([1.,(x[k-1]-train_x.mean())/sd])
            h = fit_huber(z,train_y,beta,cutoff(train_y-z@beta))
            rows.append(dict(Predictor=col,Month=str(d.index[k]),Origin=str(d.index[k-1]),
                             LastTrainTarget=str(d.index[k-1]),Actual=y[k],OLS=q@beta,Huber=q@h,dL=h[0]-beta[0]))
    return pd.DataFrame(rows)


@lru_cache
def tuned_us():
    ledger = OUT/'hao_wang_level_controls/Free_Intercept_Forecasts_Local.csv'
    f = pd.read_csv(ledger)
    d = goyal(2025).loc['1927-01':'2017-12']
    months=dates(f.Date)
    position=d.index.get_indexer(months)
    assert (position>=0).all()
    assert np.all(position==f.TrainN+1)
    np.testing.assert_allclose(f.Actual,d.Log.to_numpy()[position],rtol=0,atol=1e-12)
    assert (dates(f.ValidationLast)==dates(f.Origin)).all() and (dates(f.Origin)+1==months).all()
    covariate_means={c:np.cumsum(d[c])/(1+np.arange(len(d))) for c in FEATURES}
    xbar=np.array([covariate_means[c].iloc[k-2] for c,k in zip(f.Predictor,position)])
    query=np.array([d[c].iloc[k-1] for c,k in zip(f.Predictor,position)])
    np.testing.assert_allclose(f.Query,query,rtol=0,atol=1e-12)
    groups=[]
    for name, base, rob in [('Huber vs OLS (primary)','OLS','Huber'),('HuberRidge free vs Ridge free','Ridge','HuberRidge')]:
        dL=f[rob+'Intercept']-f[base+'Intercept']+(f[rob+'Beta']-f[base+'Beta'])*xbar
        rows=pd.DataFrame(dict(Predictor=f.Predictor,Month=f.Date,Origin=f.Origin,Actual=100*f.Actual,
                               OLS=100*f[base],Huber=100*f[rob],dL=100*dL,Pair=name))
        groups.append(rows)
    return pd.concat(groups,ignore_index=True)


@lru_cache
def five_pair(col):
    f = pd.read_csv(OUT/'huber_target_audit_20261014/Empirical_Forecasts.csv',
                    usecols=['Country','Origin','Date','Horizon','Target','Actual',col+'_OLS50',col+'_Huber50'])
    f = f[f.Horizon.eq(3) & f.Target.eq('Excess')].copy()
    f = f.rename(columns={'Country':'Predictor',col+'_OLS50':'OLS',col+'_Huber50':'Huber'})
    f['Origin']=dates(f.Origin).astype(str)
    f['Month']=dates(f.Date).astype(str)
    assert (dates(f.Month)==dates(f.Origin)+3).all()
    assert len(f)==1465 and f.Predictor.nunique()==5
    return f


@lru_cache
def annual_pair():
    source = pd.read_csv(JST/'Forecast_Ledger.csv',usecols=['Sample','Country','Predictor','Family','Origin','Year','Target','Original','Timing'])
    d = source[source.Sample.eq('Main') & source.Family.isin(['OLS','Huber'])]
    key = ['Country','Predictor','Origin','Year','Target']
    p = d.pivot(index=key,columns='Family',values=['Original','Timing']).reset_index()
    r = pd.DataFrame(dict(Predictor=p.Country+'_'+p.Predictor,Origin=p.Origin,Month=p.Year,Actual=p.Target,
                          OLS=p.Original.OLS,Huber=p.Original.Huber,
                          dL=(p.Original.Huber-p.Timing.Huber)-(p.Original.OLS-p.Timing.OLS)))
    assert r.Predictor.nunique()==64 and len(r)==1739*4 and (r.Origin+1==r.Month).all()
    return r
