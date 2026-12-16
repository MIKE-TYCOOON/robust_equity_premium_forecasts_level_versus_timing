"""Hao–Wang Table 2 gate on the public Goyal workbook."""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/hao_wang_goyal_replication'
P=json.loads((OUT/'PROTOCOL_BEFORE_RUN.json').read_text())
CS=np.array([.5,1.,1.345,2.,3.,5.,np.inf])
MS=np.array([0.,.25,.5,1.,2.,4.])
MODELS=['OLS','Ridge','Huber','HuberRidge']
SOURCE=ROOT/'data/raw/goyal_hao_wang/PredictorData2025.xlsx'


def verify_files():
    for name,digest in P['Files'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name


def predictors():
    d=pd.read_excel(SOURCE,sheet_name='Monthly')
    cal=pd.PeriodIndex(d.yyyymm.astype(str),freq='M')
    a=pd.DataFrame(dict(RET=np.log1p(d.CRSP_SPvw)-np.log1p(d.Rfree),
        DP=np.log(d.D12/d.Index),DY=np.log(d.D12/d.Index.shift()),EP=np.log(d.E12/d.Index),
        BM=d['b/m'],NTIS=d.ntis,TBL=d.tbl,LTY=d.lty,LTR=d.ltr,DFY=d.BAA-d.AAA,
        DFR=d.corpr-d.ltr,INFL=d.infl.shift(),SVAR=d.svar))
    a.index=cal
    return a.loc['1927-01':]


def solve_2(x,xx,s,y,xy,lam):
    """2x2 normal system with raw-unit intercept and slope both penalized."""
    a,b,c=s+lam,x,xx+lam
    det=a*c-b*b
    assert np.all(det>0)
    return np.column_stack([(c*y-b*xy)/det,(a*xy-b*y)/det])


def raw_candidates(x,y,mode):
    if mode=='Standardized':
        mu,sd=x.mean(),x.std()
        z=(x-mu)/sd
    else:
        mu,sd=0.,1.
        z=x
    n=len(x)
    z2=z*z; zy=z*y
    lam=n*np.tile(MS,len(CS))
    initial=solve_2(z.sum(),z2.sum(),n,y.sum(),zy.sum(),lam)
    error=y-initial[0,0]-initial[0,1]*z
    scale=max(float(np.median(abs(error-np.median(error))))/.674489750196,1e-10)
    cuts=np.repeat(CS*scale,len(MS))
    finite=np.isfinite(cuts)
    beta=initial[finite].copy()
    c=cuts[finite]
    l=lam[finite]
    moments=np.column_stack([np.ones(n),z,z2,y,zy])
    for count in range(1,3001):
        residual=y-beta[:,0,None]-beta[:,1,None]*z
        weight=np.minimum(1.,c[:,None]/np.maximum(abs(residual),1e-200))
        v=weight@moments
        update=solve_2(v[:,1],v[:,2],v[:,0],v[:,3],v[:,4],l)
        done=np.max(abs(update-beta)/(1+abs(update)))<1e-12
        beta=update
        if done:break
    else:
        raise RuntimeError('IRLS failed for this fixed grid')
    residual=y-beta[:,0,None]-beta[:,1,None]*z
    inside=abs(residual)<=c[:,None]
    a=inside.astype(float)@moments
    tail=np.where(inside,0.,np.sign(residual)*c[:,None])
    solved=solve_2(a[:,1],a[:,2],a[:,0],a[:,3]+tail.sum(1),a[:,4]+tail@z,l)
    residual=y-solved[:,0,None]-solved[:,1,None]*z
    psi=np.clip(residual,-c[:,None],c[:,None])
    check=np.column_stack([psi.sum(1),psi@z])-l[:,None]*solved
    max_score=float(np.max(abs(check))/n)
    assert max_score<1e-9 and np.max(abs(solved-beta)/(1+abs(solved)))<1e-7
    initial[finite]=solved
    return initial,mu,sd,scale,max_score,count


def select(loss,eligible):
    minimum=np.min(loss[eligible])
    return int(eligible[loss[eligible]<=minimum+1e-10*max(1.,minimum)][-1])


def forecast(task):
    name, mode, dates, x, y=task
    eligibility={'OLS':np.array([36]),'Ridge':np.arange(36,42),'Huber':np.arange(0,42,6),'HuberRidge':np.arange(42)}
    grid=[]; results=[]; max_score=0.; max_iters=0
    first=dates.index('1947-01')
    for t in range(first-12,len(y)):
        # t names a return month; only y[:t] is known. Match Eq. 8 pairs.
        n=t-1
        coefs,mu,sd,scale,score,iters=raw_candidates(x[:t-1],y[1:t],mode)
        q=(x[t-1]-mu)/sd
        pred=coefs[:,0]+coefs[:,1]*q
        assert n==len(y[1:t])
        grid.append(dict(t=t,pred=pred,beta=coefs,query=q,scale=scale))
        max_score=max(max_score,score);max_iters=max(max_iters,iters)
        if t<first:continue
        assert grid[-13]['t']==t-12 and grid[-2]['t']==t-1
        pre=np.array([g['pred'] for g in grid[-13:-1]])
        loss=np.mean(((pre-y[t-12:t,None])*100)**2,axis=0)
        output=dict(Predictor=name,Mode=mode,Date=dates[t],Origin=dates[t-1],Actual=y[t],Mean=y[:t].mean(),
            TrainN=n,ValidationFirst=dates[t-12],ValidationLast=dates[t-1],Query=q)
        for model,candidates in eligibility.items():
            i=select(loss,candidates)
            output[model]=pred[i]
            output[model+'Intercept']=coefs[i,0]
            output[model+'Slope']=coefs[i,1]*q
            output[model+'C']=CS[i//6]
            output[model+'M']=MS[i%6]
            output[model+'Delta']=CS[i//6]*scale
            output[model+'ValidationMSPE']=loss[i]
            if mode=='Standardized':
                output[model+'RawIntercept']=coefs[i,0]-coefs[i,1]*mu/sd
                output[model+'RawSlope']=coefs[i,1]*x[t-1]/sd
        results.append(output)
    return results,max_score,max_iters


def run(mode,last):
    data=predictors().loc[:last]
    assert data.index.equals(pd.period_range('1927-01',last,freq='M'))
    assert np.isfinite(data.to_numpy()).all()
    dates=list(data.index.astype(str));y=data.RET.to_numpy()
    rows=[];max_score=0.; max_iters=0
    args=[(p,mode,dates,data[p].to_numpy(),y) for p in P['PredictorOrder']]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for name,(part,score,iters) in zip(P['PredictorOrder'],pool.map(forecast,args)):
            rows.extend(part);max_score=max(max_score,score);max_iters=max(max_iters,iters)
            print(name,mode,last,len(part),'complete',flush=True)
    return pd.DataFrame(rows),max_score,max_iters


def r2_table(d,window):
    rows=[]
    for name in P['PredictorOrder']:
        group=d[d.Predictor.eq(name)]
        y=group.Actual.to_numpy();base=group.Mean.to_numpy()
        loss=(y-base)**2
        for m in MODELS:
            f=group[m].to_numpy();err=(y-f)**2
            diff=loss-err+(f-base)**2
            cw=diff.mean()/(diff.std(ddof=1)/np.sqrt(len(diff))) if diff.std(ddof=1)>0 else 0.
            r2=100*(1-err.mean()/loss.mean())
            pub=P['PublishedTable2'][name][m] if window=='Raw1947_2017' else np.nan
            rows.append(dict(Stage='HaoWangGoyalTable2',Sample=window,Predictor=name,Model=m,N=len(y),
                R2OoS=r2,PublishedR2=pub,Difference=r2-pub,MSPE=err.mean(),BenchmarkMSPE=loss.mean(),
                CWStatistic=cw,PValue=float(ndtr(-cw)),Metric='CWvsPrevailingMean',Horizon=1,Country='US'))
    return pd.DataFrame(rows)


def main():
    verify_files()
    d,score,iterations=run('Raw','2017-12')
    assert len(d)==12*852 and d.Date.min()=='1947-01' and d.Date.max()=='2017-12'
    for model in MODELS:
        assert abs(d[model]-d[model+'Intercept']-d[model+'Slope']).max()<1e-12
    assert d.Origin.eq(d.ValidationLast).all()
    t=r2_table(d,'Raw1947_2017')
    mean=t.groupby('Model').R2OoS.mean()
    signs=(np.sign(t.R2OoS)==np.sign(t.PublishedR2)).groupby(t.Model).sum()
    passed=bool(abs(mean['HuberRidge']-.55)<=.3 and signs['HuberRidge']>=7)
    gate=dict(Passed=passed,MeanR2=mean.to_dict(),MatchingSignCounts=signs.to_dict(),
        HuberRidgePublishedMean=.55,HuberRidgeMeanDifference=float(mean['HuberRidge']-.55),
        NMonths=852,Predictors=12,ForecastRows=len(d),MaxScorePerObservation=score,MaxIRLSIterations=iterations,
        SecondaryAndDecompositionPending=passed,StoppedBeforeDecomposition=not passed)
    d.to_csv(OUT/'Gate_Forecasts_Local.csv',index=False)
    t.to_csv(OUT/'Table2_Results.csv',index=False)
    (OUT/'REPLICATION_GATE.json').write_text(json.dumps(gate,indent=2)+'\n')
    verify_files()
    print(json.dumps(gate,indent=2))


if __name__=='__main__':
    main()
