"""Evaluate frozen annual JST forecasts, power, and Huber intercept accounting."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize, least_squares
from scipy.stats import norm

from jst_panel_design_20261113 import (
    ROOT, OUT, BOOK, FEATURES, PRIMARY, GAMMA, MDE_FACTOR, blocks, digest, get_panel,
    inputs, nw_se, wartime,
)

sys.path.insert(0,str(ROOT/'replication_package'))
from models import CS, MS, raw_candidates, free_candidates, select

FAMILIES=['OLS','RidgeFree','RidgeEq7','Huber','HuberRidgeFree','HuberRidgeEq7']
RIDGE=np.arange(36,42)
REGISTRY=json.loads((OUT/'PROTOCOL_BEFORE_RUN.json').read_text())
PILOT=2


def layout(tuned):
    huber=np.arange(0,42,6) if tuned else np.array([PILOT*6])
    regularized=np.arange(42) if tuned else np.arange(PILOT*6,(PILOT+1)*6)
    return dict(OLS=('Eq7',[36],36),RidgeFree=('Free',RIDGE,39),
                RidgeEq7=('Eq7',RIDGE,39),Huber=('Free',huber,PILOT*6),
                HuberRidgeFree=('Free',regularized,PILOT*6+3),
                HuberRidgeEq7=('Eq7',regularized,PILOT*6+3))


def fallback_candidates(x,y,free):
    """Solve the unchanged convex objective when the IRLS active set is singular."""
    center=x.mean() if free else 0.
    unit=x.std()
    z=(x-center)/unit
    X=np.column_stack([np.ones(len(x)),z])
    pilot=np.linalg.lstsq(X,y,rcond=None)[0]
    e=y-X@pilot
    mad=max(np.median(abs(e-np.median(e)))/.674489750196,1e-10)
    coefs=[]
    for c in CS:
        delta=c*mad
        for m in MS:
            penalty=m*np.array([0. if free else 1.,1/unit**2])
            if np.isinf(c):
                augmented=np.vstack([X,np.diag(np.sqrt(len(x)*penalty))])
                b=np.linalg.lstsq(augmented,np.r_[y,0.,0.],rcond=None)[0]
            else:
                def objective(b):
                    r=y-X@b
                    q=np.minimum(abs(r),delta)
                    loss=np.mean(.5*q*q+delta*(abs(r)-q))+.5*(penalty*b)@b
                    grad=-(X.T@np.clip(r,-delta,delta))/len(x)+penalty*b
                    return loss,grad
                opt=minimize(objective,pilot,jac=True,method='BFGS',options={'gtol':1e-13,'maxiter':600})
                b=opt.x
                if abs(objective(b)[1]).max()>1e-10:
                    # A Huber loss is the squared distance to a bounded score
                    # plus the linear tail. Its score is continuous even on a flat optimum.
                    def jac(beta):
                        inside=abs(y-X@beta)<delta
                        return X[inside].T@X[inside]/len(x)+np.diag(penalty)
                    polished=least_squares(lambda v:objective(v)[1],b,jac=jac,gtol=1e-15,
                                           ftol=1e-14,xtol=1e-14,max_nfev=300)
                    b=polished.x
                raw_error=np.array([np.ones(len(x)),x])@np.clip(y-X@b,-delta,delta)/len(x)
                raw_beta=np.array([b[0]-center*b[1]/unit,b[1]/unit])
                raw_error-=m*raw_beta*np.array([not free,True])
                assert abs(raw_error).max()<1e-8,(c,m,raw_error)
            slope=b[1]/unit
            coefs.append([b[0]-center*slope,slope])
    return np.array(coefs),mad


def candidate_paths(pairs, predictor, window):
    x=pairs[predictor].to_numpy()/100
    y=pairs.ReturnNext.to_numpy()/100
    banks={}
    for t in range(10,len(y)):
        start=0 if window is None else max(0,t-window)
        xx,yy=x[start:t],y[start:t]
        try:
            eq,_,_,mad,_,_=raw_candidates(xx,yy,'Raw')
            free,_,_=free_candidates(xx,yy)
        except (AssertionError,RuntimeError,np.linalg.LinAlgError):
            eq,mad=fallback_candidates(xx,yy,False)
            free,_=fallback_candidates(xx,yy,True)
            print('Convex fallback',predictor,int(pairs.year.iloc[t]),window,flush=True)
        banks[t]=dict(Eq7=eq,Free=free,Mean=xx.mean(),Mad=100*mad)
    return x,y,banks


def displacement(b, ridge, xx, yy, cut, penalty, raw_penalty):
    design = np.column_stack((np.ones(len(xx)),xx))
    base_resid=yy-design@ridge
    robust_resid=yy-design@b
    actual=(b-ridge)@np.array([1.,xx.mean()])
    clipped=np.clip(base_resid,-cut,cut)
    score=clipped.mean()-raw_penalty*ridge[0]
    derivative=np.mean(abs(base_resid)<=cut)+raw_penalty
    a=score/derivative if derivative>0 else np.nan
    if np.isfinite(cut):
        def root(theta):
            return np.clip(base_resid-theta,-cut,cut).mean()-raw_penalty*(ridge[0]+theta)
        span=max(abs(base_resid))+abs(ridge[0])+cut+1
        exact=brentq(root,-span,span,xtol=1e-12)
    else:
        exact=(base_resid.mean()-raw_penalty*ridge[0])/(1+raw_penalty)
    tail=lambda r:np.maximum(-r-cut,0).mean()-np.maximum(r-cut,0).mean()
    fitted_tail=tail(robust_resid)
    equation=np.clip(robust_resid,-cut,cut).mean()-raw_penalty*b[0]
    if raw_penalty==0:
        assert abs(actual-fitted_tail)<1e-7
    return dict(ActualShift=actual,A=a,FrozenRoot=exact,Tail=tail(base_resid),
                FittedTail=fitted_tail,InterceptScore=equation,Cutoff=cut,Lambda=penalty)


def experiment(country,pairs,predictor,bank,level,window,tuned,record_h3):
    x,y,banks=bank
    y=100*y
    origin=pairs.year.to_numpy()
    baseline=level.set_index('Index')
    models=layout(tuned)
    history={}
    rows,mechanism=[],[]
    sample=level.Sample.iloc[0]
    for t,current in banks.items():
        r=baseline.loc[t]
        prior=np.flatnonzero(origin[:t]>=origin[t]-10)
        prior=prior[prior>=10]
        assert len(prior)<=10 and (origin[prior]+1<=origin[t]).all()
        full=len(prior)==10
        selected={}
        for family,(policy,grid,default) in models.items():
            grid=np.asarray(grid)
            if full:
                issued=np.array([(banks[j][policy][grid,0]+banks[j][policy][grid,1]*x[j])*100 for j in prior])
                mse=np.mean((issued-y[prior,None])**2,axis=0)
                i=int(grid[select(mse,np.arange(len(grid)))])
            else:
                i=default
            b=current[policy][i]*100
            selected[family]=(b[0]+b[1]*x[t], b[1]*(x[t]-current['Mean']), i)
        history[t]=selected
        if not r.Eval:
            continue
        for family,(original,timing,i) in selected.items():
            if full:
                a=np.array([history[j][family][1] for j in prior])
                past_l=baseline.loc[prior,'Level'].to_numpy()
                loss=np.mean((past_l[:,None]+a[:,None]*PRIMARY-y[prior,None])**2,axis=0)
                s=PRIMARY[np.flatnonzero(loss<=loss.min()+1e-10*max(1,loss.min()))[0]]
            else:
                s=0.
            rows.append(dict(Sample=sample,Country=country,Predictor=predictor,Family=family,
                             Origin=int(r.Origin),Year=int(r.Year),NTrain=int(r.NTrain),Validation=len(prior),
                             LastValidationYear=int(origin[prior[-1]]+1) if len(prior) else np.nan,
                             Target=r.Target,PM=r.PM,Level=r.Level,LevelWeight=r.Weight,Variance=r.Variance,
                             Original=original,Timing=timing,LT=r.Level+s*timing,S=s,Choice=i))
            if record_h3 and family.startswith('Huber'):
                policy=models[family][0]
                coef=current[policy]
                start=0 if window is None else max(0,t-window)
                penalty=r.NTrain*MS[i%6]
                cut=CS[i//6]*current['Mad']
                stats=displacement(100*coef[i],100*coef[36+i%6],x[start:t],y[start:t],
                                   cut,penalty,penalty/r.NTrain if policy=='Eq7' else 0.)
                mechanism.append(dict(Sample=sample,Country=country,Predictor=predictor,Family=family,
                                      Year=int(r.Year),**stats))
    return rows,mechanism


def one_country(task):
    c,pairs,country=task
    rows,mechanism=[],[]
    for predictor in FEATURES:
        for window,names in [(None,['Main','WideLevel','TunedCutoff']),(30,['Rolling30'])]:
            bank=candidate_paths(pairs,predictor,window)
            for name in names:
                use=country[country.Sample.eq('Main' if name=='TunedCutoff' else name)].copy()
                use['Sample']=name
                x,h3=experiment(c,pairs,predictor,bank,use,window,name=='TunedCutoff',name!='WideLevel')
                rows.extend(x)
                mechanism.extend(h3)
    print(c,'finished',flush=True)
    return rows,mechanism


def panel_rows():
    _,panels=get_panel()
    level=pd.read_csv(OUT/'Level_Paths.csv')
    annual=inputs().set_index(['iso','year']).Return
    variance={}
    for r in level[['Country','Origin']].drop_duplicates().itertuples():
        values=annual.loc[r.Country].loc[r.Origin-9:r.Origin]
        variance[(r.Country,r.Origin)]=values.var(ddof=1)
    level['Variance']=[variance[(c,t)] for c,t in zip(level.Country,level.Origin)]
    tasks=[(c,pairs,level[level.Country.eq(c)]) for c,(_,pairs) in panels.items()]
    with ProcessPoolExecutor(max_workers=5) as pool:
        parts=list(pool.map(one_country,tasks))
    d=pd.DataFrame([row for rows,_ in parts for row in rows])
    h=pd.DataFrame([row for _,rows in parts for row in rows])
    assert (d.Year==d.Origin+1).all() and (d.LastValidationYear.dropna()<=d.loc[d.LastValidationYear.notna(),'Origin']).all()
    assert np.isfinite(d[['Target','PM','Level','Original','LT','Variance']]).all().all()
    assert (d.Variance>0).all()
    return d,h


def comparisons(d):
    e=d.Target-d.Level
    m=d.Target-d.Original
    lt=d.Target-d.LT
    vals=d.assign(L=e**2,M=m**2,T=lt**2,P=(d.Target-d.PM)**2,
                  HLN_M=e*(e-m),HLN_T=e*(e-lt))
    return vals


def utility(d,col):
    gross=np.clip(100*d[col]/(GAMMA*d.Variance),0,1.5)*d.Target
    r=d.assign(R=gross)
    group=r.groupby(['Country','Predictor','Family']).R
    return (group.mean()-GAMMA/200*group.var(ddof=0)).mean()


def estimate(d):
    daily=comparisons(d).groupby('Year')[['L','M','T','P','HLN_M','HLN_T']].mean()
    year=np.arange(daily.index.min(),daily.index.max()+1)
    bank=daily.reindex(year)
    keep=bank.L.notna().to_numpy()
    a=bank.fillna(0).to_numpy()
    ix=blocks(len(bank))
    L,M,T,P,HM,HT=a.T
    bs_l=L[ix].sum(1)
    n=keep.sum()
    out=dict(NYears=int(n),Countries=d.Country.nunique(),CountryYears=len(d[['Country','Year']].drop_duplicates()),
             First=int(year[0]),Last=int(year[-1]),LevelR2=100*(1-L.sum()/P.sum()),
             R2_M=100*(1-M.sum()/P.sum()),R2_LT=100*(1-T.sum()/P.sum()),
             LT_VsM=100*(1-T.sum()/M.sum()))
    out['LevelShare']=out['LevelR2']/out['R2_M'] if out['R2_M']>0 else np.nan
    for name,candidate,score,col in [('M',M,HM,'Original'),('LT',T,HT,'LT')]:
        delta=L-candidate
        point=100*delta.sum()/L.sum()
        boot=100*delta[ix].sum(1)/bs_l
        se=100*nw_se(delta)/keep.mean()/(L.sum()/n)
        hln_se=nw_se(score)/keep.mean()
        p=norm.sf((delta.sum()/n)/(nw_se(delta)/keep.mean())) if se else np.nan
        hln=norm.sf((score.sum()/n)/hln_se) if hln_se else np.nan
        lo,hi=np.quantile(boot,[.025,.975])
        out.update({f'{name}_LA':point,f'{name}_BlockLow':lo,f'{name}_BlockHigh':hi,
                    f'{name}_NWLow':point-norm.ppf(.975)*se,f'{name}_NWHigh':point+norm.ppf(.975)*se,
                    f'{name}_NW_P':p,f'{name}_HLN_P':hln,f'{name}_MDE':MDE_FACTOR*se,
                    f'{name}_CER_PM':utility(d,col)-utility(d,'PM'),f'{name}_CER_Level':utility(d,col)-utility(d,'Level')})
    return out,daily.reset_index()


def h3_summary(h):
    out=[]
    for (sample,family),g in h.groupby(['Sample','Family']):
        g=g.dropna(subset=['A'])
        x=g.A.to_numpy()
        y=g.ActualShift.to_numpy()
        intercept,slope=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0]
        r2=1-np.sum((y-intercept-slope*x)**2)/np.sum((y-y.mean())**2)
        nz=g[g.ActualShift.abs()>1e-8]
        matches=(np.sign(nz.ActualShift)==np.sign(nz.Tail)).mean()
        out.append(dict(Sample=sample,Family=family,N=len(g),Nonzero=len(nz),Slope=slope,Intercept=intercept,
                        R2=r2,SignShare=matches,MeanShift=y.mean(),MAE=np.mean(abs(x-y)),
                        FrozenRootMAE=(g.FrozenRoot-g.ActualShift).abs().mean(),
                        Pass=.8<=slope<=1.2 and r2>=.8 and matches>=.8))
    return pd.DataFrame(out)


def main():
    assert digest(BOOK)==REGISTRY['Source']['SHA256']
    assert digest(ROOT/'publication_working/main.tex')==REGISTRY['ManuscriptSHA256']
    d,h=panel_rows()
    summarize(d,h)


def summarize(d,h):
    # Fixed family/country/feature grids are balanced within each active country-year.
    assert d.groupby(['Sample','Country','Year']).size().eq(24).all()
    d=pd.concat([d,wartime(d[d.Sample.eq('Main')]).assign(Sample='WarExcluded')],ignore_index=True)
    h=pd.concat([h,wartime(h[h.Sample.eq('Main')]).assign(Sample='WarExcluded')],ignore_index=True)
    d.to_csv(OUT/'Forecast_Ledger.csv',index=False)
    h.to_csv(OUT/'Mechanism_Ledger.csv',index=False)
    summary,calendar=[],[]
    for sample,g in d.groupby('Sample'):
        for family,rows in [('Pooled',g),*list(g.groupby('Family'))]:
            stats,daily=estimate(rows)
            summary.append(dict(Sample=sample,Family=family,**stats))
            calendar.append(daily.assign(Sample=sample,Family=family))
    countries=[]
    for (sample,country,family),g in d.groupby(['Sample','Country','Family']):
        l=(g.Target-g.Level)**2
        m=(g.Target-g.Original)**2
        t=(g.Target-g.LT)**2
        p=(g.Target-g.PM)**2
        countries.append(dict(Sample=sample,Country=country,Family=family,Years=g.Year.nunique(),
                              First=g.Year.min(),Last=g.Year.max(),R2_M=100*(1-m.mean()/p.mean()),
                              M_LA=100*(1-m.mean()/l.mean()),LT_LA=100*(1-t.mean()/l.mean()),
                              LT_CER_Level=utility(g,'LT')-utility(g,'Level')))
    result=pd.DataFrame(summary)
    mech=h3_summary(h)
    result.to_csv(OUT/'Comparison_Ledger.csv',index=False)
    pd.concat(calendar).to_csv(OUT/'Calendar_Losses.csv',index=False)
    pd.DataFrame(countries).to_csv(OUT/'By_Country.csv',index=False)
    mech.to_csv(OUT/'Mechanism_Summary.csv',index=False)
    print(result.query("Family=='Pooled'")[['Sample','NYears','LT_LA','LT_BlockLow','LT_BlockHigh','LT_NWLow','LT_NWHigh','LT_MDE']].to_string(index=False))
    print(mech.query("Sample=='Main'").to_string(index=False))


if __name__=='__main__':
    main()
