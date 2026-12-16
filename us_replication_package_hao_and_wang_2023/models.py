import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr
CS=np.array([.5,1.,1.345,2.,3.,5.,np.inf])
MS=np.array([0.,.25,.5,1.,2.,4.])
MODELS=['OLS','Ridge','Huber','HuberRidge']
ELIGIBLE={'OLS':np.array([36]),'Ridge':np.arange(36,42),'Huber':np.arange(0,42,6),'HuberRidge':np.arange(42)}
P={'PredictorOrder': ['DP', 'DY', 'EP', 'BM', 'NTIS', 'TBL', 'LTY', 'LTR', 'DFY', 'DFR', 'INFL', 'SVAR'], 'PublishedTable2': {'DP': {'OLS': -0.12, 'Ridge': 0.49, 'Huber': 0.33, 'HuberRidge': 0.45}, 'DY': {'OLS': -0.44, 'Ridge': 0.55, 'Huber': 0.41, 'HuberRidge': 0.88}, 'EP': {'OLS': -1.53, 'Ridge': 0.07, 'Huber': -1.15, 'HuberRidge': 0.31}, 'BM': {'OLS': -1.55, 'Ridge': -0.91, 'Huber': -0.45, 'HuberRidge': 0.74}, 'NTIS': {'OLS': -0.52, 'Ridge': 0.23, 'Huber': -0.6, 'HuberRidge': 0.53}, 'TBL': {'OLS': 0.08, 'Ridge': 0.51, 'Huber': 0.07, 'HuberRidge': 0.94}, 'LTY': {'OLS': -0.68, 'Ridge': 0.37, 'Huber': -0.87, 'HuberRidge': 0.28}, 'LTR': {'OLS': -0.76, 'Ridge': -0.41, 'Huber': -0.96, 'HuberRidge': 0.55}, 'DFY': {'OLS': -0.17, 'Ridge': 0.02, 'Huber': -0.22, 'HuberRidge': 0.46}, 'DFR': {'OLS': -0.24, 'Ridge': -0.25, 'Huber': -0.02, 'HuberRidge': 0.26}, 'INFL': {'OLS': -0.04, 'Ridge': -0.09, 'Huber': -0.05, 'HuberRidge': 0.72}, 'SVAR': {'OLS': 0.16, 'Ridge': 0.1, 'Huber': 0.3, 'HuberRidge': 0.42}, 'Mean': {'OLS': -0.48, 'Ridge': 0.06, 'Huber': -0.27, 'HuberRidge': 0.55}}}

def predictors(source):
    d=pd.read_excel(source,sheet_name='Monthly')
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
