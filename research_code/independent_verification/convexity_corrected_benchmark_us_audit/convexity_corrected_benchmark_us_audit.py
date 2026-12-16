import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'shared_helpers'))

import numpy as np
import pandas as pd

from audit_common import OUT, SEED, FEATURES, block_indices, compare, gain, goyal, location, ols, protocols, result_json

DEST=Path(__file__).resolve().parent
ORIGINAL=OUT/'benchmark_crm_us_20261114'


def build(data):
    f=[]
    s,l=data.Simple.to_numpy(), data.Log.to_numpy()
    X = data[FEATURES].to_numpy()
    for i in range(data.index.get_loc('1947-01'),len(data)):
        lo=max(0,i-360)
        u, r = l[:i], l[lo:i]
        assert data.index[i-1]<data.index[i]
        scale=0.5*r.var(ddof=1)
        pred = dict(t=str(data.index[i]),y=100*s[i],PM_exp=100*s[:i].mean(),PM_roll=100*s[lo:i].mean(),
                    CRM_exp=100*np.expm1(location(u)+0.5*u.var(ddof=1)),
                    CRM_roll=100*np.expm1(location(r)+scale),LMC_roll=100*np.expm1(r.mean()+scale),
                    TrainLast=str(data.index[i-1]),RollN=len(r))
        for j,k in enumerate(FEATURES):
            x=X[:i-1,j]
            _,b,sd=ols(x,100*s[1:i]);q=(X[i-1,j]-x.mean())/sd
            pred[k]=b[0]+b[1]*q
        f.append(pred)
    return pd.DataFrame(f)


def main():
    p=protocols(ORIGINAL)
    data=goyal().loc['1927-01':'2017-12']
    d=build(data)
    assert len(d)==852
    assert d.iloc[0].RollN==240 and d.iloc[-1].RollN==360
    models=['PM_exp','PM_roll','CRM_exp','CRM_roll','LMC_roll']; L=pd.DataFrame({m:(d.y-d[m])**2 for m in models+FEATURES})
    ix=block_indices(len(L),24)
    test=[]
    for m in models[1:]:
        point,lo,hi,_=gain(L,m,'PM_exp',ix)
        test.append(dict(Benchmark=m,GainVsPMexp=point,Lo=lo,Hi=hi))
    b=pd.DataFrame(test)
    r2=pd.DataFrame(dict(Predictor=k,R2_vs_PMexp=100*(1-L[k].sum()/L.PM_exp.sum()),
                         R2_vs_CRMroll=100*(1-L[k].sum()/L.CRM_roll.sum())) for k in FEATURES)
    diffs=[];quality={}
    for name,table,key in [('Forecasts_Local',d,['t']),('Benchmark_Results',b,['Benchmark']),('Predictor_R2',r2,['Predictor'])]:
        comp, meta=compare(table,pd.read_csv(ORIGINAL/(name+'.csv')),key)
        diffs.append(comp.assign(Table=name)); quality[name]=meta
        table.to_csv(DEST/(name+'.csv'),index=False)
    tab=pd.concat(diffs,ignore_index=True)
    tab.to_csv(DEST/'Discrepancies.csv',index=False)
    row=b[b.Benchmark.eq('CRM_roll')].iloc[0]
    decision='Not' if row.GainVsPMexp<=0 else 'Weak' if row.Lo>0 else 'Partial'
    result_json(DEST,{'Protocols':list(p),'Coverage':quality,'Decision':decision,
                      'AvgR2':r2.iloc[:,1:].mean().to_dict(),'PositiveR2':r2.iloc[:,1:].gt(0).sum().to_dict(),
                      'FullyPopulated360MonthWindows':int(d.RollN.eq(360).sum())})
    print(b.to_string(index=False));print(r2.to_string(index=False));print(tab[tab.OutsideTolerance.gt(0)].to_string(index=False))


if __name__=='__main__':
    main()
