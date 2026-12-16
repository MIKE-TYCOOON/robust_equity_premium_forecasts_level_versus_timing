"""Standalone public-data replication."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from models import P, CS, MS, ELIGIBLE, predictors, raw_candidates, free_candidates, select, components, r2_table

SIGNS={'DP':1,'DY':1,'EP':1,'BM':1,'NTIS':-1,'TBL':-1,'LTY':-1,'LTR':0,'DFY':1,'DFR':0,'INFL':-1,'SVAR':0}


def worker(args):
    name, dates, x, y, periods = args
    first=dates.index('1947-01')
    history={label:[] for label in ('Eq7','Free')}
    result=[]
    for t in range(first-max(periods),len(y)):
        raw,_,_,mad,_,_=raw_candidates(x[:t-1],y[1:t],'Raw')
        free,cut,_=free_candidates(x[:t-1],y[1:t])
        q=x[t-1]
        for label,b,delta in [('Eq7',raw,np.repeat(CS*mad,len(MS))),('Free',free,cut)]:
            predictions=b[:,0]+b[:,1]*q
            history[label].append(predictions)
            if t<first:
                continue
            for p in periods:
                validation=np.array(history[label][-p-1:-1])
                score=np.mean((100*(validation-y[t-p:t,None]))**2,axis=0)
                row=dict(Predictor=name,Date=dates[t],Query=q,Actual=y[t],Mean=y[:t].mean(),Policy=label,P=p)
                for model,eligible in ELIGIBLE.items():
                    i=select(score,eligible)
                    row.update({model:predictions[i],model+'Intercept':b[i,0],model+'Beta':b[i,1],
                                model+'Slope':b[i,1]*q,model+'M':MS[i%6],model+'Delta':delta[i]})
                result.append(row)
    return result


def paths(data,periods=(12,)):
    dates=data.index.astype(str).tolist()
    with ProcessPoolExecutor(max_workers=5) as pool:
        records=pool.map(worker,[(p,dates,data[p].to_numpy(),data.RET.to_numpy(),periods) for p in P['PredictorOrder']])
        return pd.DataFrame([r for batch in records for r in batch])


def controls(data):
    dates=data.index.astype(str)
    y=data.RET.to_numpy()
    hist=np.r_[np.nan,np.cumsum(y)[:-1]/np.arange(1,len(y))]
    rows=[]
    for t in range(list(dates).index('1947-01'),len(y)):
        row=dict(Date=dates[t],Mean=hist[t],Actual=y[t])
        for label,w in [('Primary',np.arange(5)/4),('Wide',.5+np.arange(5)/4)]:
            score=np.mean((100*(hist[t-12:t,None]*w-y[t-12:t,None]))**2,axis=0)
            row[label]=hist[t]*w[select(score,np.arange(len(w)))]
        rows.append(row)
    return pd.DataFrame(rows)


def legacy(paths_,controls_):
    eq=paths_.query("Policy=='Eq7'").copy()
    fr=paths_.query("Policy=='Free'").copy()
    m=eq.merge(fr[['Predictor','Date','Ridge','HuberRidge']],on=['Predictor','Date'],suffixes=('Eq7','Free'))
    m['CT']=np.maximum(0,np.where(m.Predictor.map(SIGNS)*m.OLSBeta<0,m.Mean,m.OLS))
    m['RSZ']=m.groupby('Date').OLS.transform('mean')
    return m.merge(controls_[['Date','Primary','Wide']],on='Date',validate='many_to_one')


def nw(x,lag):
    z=x-x.mean()
    return np.sqrt((z@z+2*sum((1-j/(lag+1))*(z[j:]@z[:-j]) for j in range(1,lag+1))))/len(z)


def block(n,draws=5000,seed=20261112,circular=True):
    start=np.random.default_rng(seed).integers(n if circular else n-23,size=(draws,(n+23)//24))
    return ((start[:,:,None]+np.arange(24))%n).reshape(draws,-1)[:,:n]


def mde(d):
    rows=[]
    for model in ['OLS','RidgeEq7','RidgeFree','HuberRidgeEq7','HuberRidgeFree','CT','RSZ']:
        l=(d.Actual-d.Primary)**2
        e=(d.Actual-d[model])**2
        x=(100*(l-e)/l.mean()).groupby(d.Date).mean().to_numpy()
        draws=block(len(x),circular=False)
        rows.append(dict(Model=model,N=len(x),LA_R2=x.mean(),MDE_NW=2.4865*nw(x,6),
                         MDE_Block24=2.4865*x[draws].mean(1).std(ddof=1)))
    return pd.DataFrame(rows)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--workbook',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--validation',type=int,nargs='+',default=[12])
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data=predictors(args.workbook)
    forecasts=paths(data,tuple(args.validation))
    forecasts.to_csv(args.out/'Forecasts.csv',index=False)
    c=controls(data)
    c.to_csv(args.out/'Controls.csv',index=False)
    main_=forecasts.query("P==12 and Date<'2018'")
    gates={}
    for label in ('Eq7','Free'):
        d=main_.query('Policy==@label')
        table=r2_table(d,'Raw1947_2017')
        table.to_csv(args.out/f'Table2_{label}.csv',index=False)
        hr=table[table.Model.eq('HuberRidge')]
        mean=hr.R2OoS.mean()
        signs=int((np.sign(hr.R2OoS)==np.sign(hr.PublishedR2)).sum())
        gates[label]=dict(MeanR2=mean,MatchingSigns=signs,Passed=bool(abs(mean-.55)<=.30 and signs>=7))
    (args.out/'Gate.json').write_text(json.dumps(gates,indent=2))
    comp=components(main_.query("Policy=='Eq7'"),main_.query("Policy=='Free'"),data)
    comp.to_csv(args.out/'Decomposition.csv',index=False)
    mde(legacy(main_,c)).to_csv(args.out/'MDE.csv',index=False)

if __name__=='__main__':
    main()
