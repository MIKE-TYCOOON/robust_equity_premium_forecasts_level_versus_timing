"""Pre-specified intercept penalty and level-control extension of Hao–Wang."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from check_hao_wang_goyal_replication import CS, MS, MODELS, select, predictors

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/hao_wang_level_controls'
PARENT=ROOT/'outputs/hao_wang_goyal_replication'
P=json.loads((OUT/'PROTOCOL_BEFORE_RUN.json').read_text())
W=np.array([0.,.25,.5,.75,1.])
ELIGIBLE={'OLS':np.array([36]),'Ridge':np.arange(36,42),'Huber':np.arange(0,42,6),'HuberRidge':np.arange(42)}


def check_inputs():
    for name,digest in P['Inputs'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name


def solve_free(stats, lam):
    n,sx,sxx,sy,sxy=stats.T
    slope=(sxy-sx*sy/n)/(sxx-sx*sx/n+lam)
    return np.column_stack([(sy-slope*sx)/n,slope])


def free_candidates(x,y):
    """Solve in centered coordinates; leave the penalty on the raw slope."""
    n=len(y)
    ref=x.mean()
    z=x-ref
    moments=np.column_stack([np.ones(n),z,z*z,y,y*z])
    lam=n*np.tile(MS,len(CS))
    coef=solve_free(np.broadcast_to(moments.sum(0),(42,5)),lam)
    r=y-coef[36,0]-coef[36,1]*z
    mad=max(np.median(abs(r-np.median(r)))/.674489750196,1e-10)
    cut=np.repeat(CS*mad,len(MS))
    finite=np.isfinite(cut)
    c=cut[finite]
    work=coef[finite].copy()
    for _ in range(3000):
        r=y-work[:,0,None]-work[:,1,None]*z
        weight=np.minimum(1.,c[:,None]/np.maximum(abs(r),1e-200))
        update=solve_free(weight@moments,lam[finite])
        done=np.max(abs(update-work)/(1+abs(update)))<1e-12
        work=update
        if done:
            break
    else:
        raise RuntimeError('Free-intercept IRLS convergence gate failed')
    r=y-work[:,0,None]-work[:,1,None]*z
    inner=abs(r)<=c[:,None]
    tail=np.where(inner,0.,np.sign(r)*c[:,None])
    stat=inner.astype(float)@moments
    stat[:,3]+=tail.sum(1)
    stat[:,4]+=tail@z
    exact=solve_free(stat,lam[finite])
    assert np.max(abs(exact-work)/(1+abs(exact)))<1e-7
    coef[finite]=exact
    psi=np.clip(y-coef[:,0,None]-coef[:,1,None]*z,-cut[:,None],cut[:,None])
    err=float(np.max(abs(np.column_stack([psi.sum(1),psi@z-lam*coef[:,1]])))/n)
    assert err<1e-9
    coef[:,0]-=ref*coef[:,1]
    return coef,cut,err


def fit_predictor(task):
    name, dates, x, y=task
    first=dates.index('1947-01')
    grid=[]; records=[]; max_score=0.
    for t in range(first-12,len(y)):
        coef,cut,err=free_candidates(x[:t-1],y[1:t])
        query=x[t-1]
        prediction=coef[:,0]+query*coef[:,1]
        grid.append(prediction)
        max_score=max(max_score,err)
        if t<first:
            continue
        assert len(grid)==t-first+13
        loss=np.mean((100*(np.asarray(grid[-13:-1])-y[t-12:t,None]))**2,axis=0)
        row=dict(Predictor=name,Date=dates[t],Origin=dates[t-1],ValidationFirst=dates[t-12],
                 ValidationLast=dates[t-1],TrainN=t-1,Query=query,Actual=y[t],Mean=y[:t].mean())
        for label, ids in ELIGIBLE.items():
            i=select(loss,ids)
            row[label]=prediction[i]
            row[label+'Intercept']=coef[i,0]
            row[label+'Beta']=coef[i,1]
            row[label+'Slope']=coef[i,1]*query
            row[label+'C']=CS[i//6]
            row[label+'M']=MS[i%6]
            row[label+'Delta']=cut[i]
            row[label+'ValidationMSPE']=loss[i]
        records.append(row)
    return records,max_score


def controls(dates,y):
    first=dates.index('1947-01')
    history=np.r_[np.nan,np.cumsum(y)[:-1]/np.arange(1,len(y))]
    out=[]
    for t in range(first,len(y)):
        pre=history[t-12:t,None]*W[None,:]
        loss=np.mean((100*(pre-y[t-12:t,None]))**2,axis=0)
        i=select(loss,np.arange(len(W)))
        row=dict(Date=dates[t],Origin=dates[t-1],Actual=y[t],HistoricalMean=history[t],
            ValidationFirst=dates[t-12],ValidationLast=dates[t-1],Weight=W[i],
            TunedLevel=history[t]*W[i],ValidationMSPE=loss[i])
        row.update({f'Weight{j}':history[t]*w for j,w in enumerate(W)})
        out.append(row)
    return pd.DataFrame(out)


def components(main,free,source):
    dates=list(source.index.astype(str))
    index={v:i for i,v in enumerate(dates)}
    y=source.RET.to_numpy()
    rows=[]
    for predictor in main.Predictor.unique():
        x=source[predictor].to_numpy()
        for policy,frame in [('LiteralEq7',main),('FreeIntercept',free)]:
            g=frame[frame.Predictor.eq(predictor)]
            for r in g.itertuples():
                t=index[r.Date]
                yy=y[1:t];xx=x[:t-1];n=len(yy)
                sx,xx2=xx.sum(),xx@xx
                sy,xy=yy.sum(),xx@yy
                lam=r.HuberRidgeM*n
                # Closed form plus an independent normal-equation check.
                det=(n+lam)*(xx2+lam)-sx*sx
                penalized=((xx2+lam)*sy-sx*xy)/det
                penalized_slope=((n+lam)*xy-sx*sy)/det
                free_slope=(xy-sx*sy/n)/(xx2-sx*sx/n+lam)
                free_intercept=(sy-sx*free_slope)/n
                X=np.column_stack([np.ones(n),xx])
                p2=np.linalg.solve(X.T@X+np.diag([lam,lam]),X.T@yy)
                f2=np.linalg.solve(X.T@X+np.diag([0.,lam]),X.T@yy)
                assert max(abs(p2[0]-penalized),abs(p2[1]-penalized_slope),abs(f2[0]-free_intercept))<1e-9
                ref=sx/n
                ols_slope=(xy-sx*sy/n)/(xx2-sx*sx/n)
                mean_level=sy/n
                assert abs(r.OLSIntercept+ref*ols_slope-mean_level)<1e-9
                if policy=='FreeIntercept':
                    huber_slope=r.HuberRidgeBeta
                elif r.Query!=0:
                    huber_slope=r.HuberRidgeSlope/r.Query
                else:
                    delta=r.HuberRidgeDelta
                    def slope_score(b):
                        return float(xx@np.clip(yy-r.HuberRidgeIntercept-b*xx,-delta,delta)-lam*b)
                    bound=1.
                    while slope_score(-bound)*slope_score(bound)>0:
                        bound*=2
                        assert bound<1e8
                    huber_slope=brentq(slope_score,-bound,bound,xtol=1e-14)
                    psi=np.clip(yy-r.HuberRidgeIntercept-huber_slope*xx,-delta,delta)
                    assert abs(psi.sum()-lam*r.HuberRidgeIntercept)/n<1e-9
                ordinary_raw=penalized if policy=='LiteralEq7' else free_intercept
                ordinary_level=penalized+ref*penalized_slope if policy=='LiteralEq7' else mean_level
                shrink=ordinary_level-mean_level
                loss=r.HuberRidgeIntercept+ref*huber_slope-ordinary_level
                slope=(huber_slope-ols_slope)*(r.Query-ref)
                total=r.HuberRidge-r.OLS
                assert abs(total-shrink-loss-slope)<1e-10
                raw=[ordinary_raw-free_intercept,r.HuberRidgeIntercept-ordinary_raw,
                     r.HuberRidgeSlope-r.OLSSlope,free_intercept-r.OLSIntercept]
                assert abs(sum(raw)-total)<1e-10
                rows.append(dict(Policy=policy,Predictor=predictor,Date=r.Date,SelectedM=r.HuberRidgeM,
                    RidgePenalizedAtMatchedM=100*penalized,RidgeFreeAtMatchedM=100*free_intercept,
                    InterceptShrink=100*shrink,HuberLossLevel=100*loss,Slope=100*slope,Total=100*total,
                    RawInterceptShrink=100*raw[0],RawHuberLossLevel=100*raw[1],
                    RawQuerySlopeDifference=100*raw[2],RawSlopeInducedInterceptGap=100*raw[3],
                    RidgeError=100*(r.Ridge-r.Actual)))
    return pd.DataFrame(rows)


def main():
    check_inputs()
    source=predictors().loc[:'2017-12']
    dates=list(source.index.astype(str));y=source.RET.to_numpy()
    assert source.index.equals(pd.period_range('1927-01','2017-12',freq='M')) and np.isfinite(source.to_numpy()).all()
    main=pd.read_csv(PARENT/'Gate_Forecasts_Local.csv')
    tasks=[(p,dates,source[p].to_numpy(),y) for p in main.Predictor.unique()]
    rows=[];score=0.
    with ProcessPoolExecutor(max_workers=5) as pool:
        for (name,*_), (items,err) in zip(tasks,pool.map(fit_predictor,tasks)):
            rows.extend(items);score=max(score,err)
            print(name,'free-intercept fit completed',flush=True)
    free=pd.DataFrame(rows)
    ctrl=controls(dates,y)
    z=free.merge(main,on=['Predictor','Date'],validate='one_to_one',suffixes=('_free','_main'))
    assert len(z)==10224 and len(ctrl)==852
    err={k:float(abs(z[k+'_free']-z[k+'_main']).max()) for k in ['Actual','Mean','OLS','Huber']}
    assert max(err.values())<1e-9 and z.HuberC_free.eq(z.HuberC_main).all()
    decomp=components(main,free,source)
    assert len(decomp)==20448
    free.to_csv(OUT/'Free_Intercept_Forecasts_Local.csv',index=False)
    ctrl.to_csv(OUT/'Level_Control_Forecasts_Local.csv',index=False)
    decomp.to_csv(OUT/'Decomposition_Local.csv',index=False)
    (OUT/'COMPUTATION.json').write_text(json.dumps(dict(ForecastRows=len(free),LevelMonths=len(ctrl),
        DecompositionRows=len(decomp),MaxScorePerObservation=score,SourcePathErrors=err),indent=2)+'\n')
    check_inputs()


if __name__=='__main__':
    main()
