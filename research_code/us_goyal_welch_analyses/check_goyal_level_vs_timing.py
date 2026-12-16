"""Matched monthly Goyal forecasts and recursive level controls."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from check_hao_wang_goyal_replication import forecast, predictors, r2_table, select
from check_hao_wang_level_controls import fit_predictor

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/goyal_level_vs_timing'
P=json.loads((OUT/'PROTOCOL_BEFORE_RUN.json').read_text())
PRED=list(P['CTSlopeSigns'])
REPAIR=json.loads((OUT/'IMPLEMENTATION_REPAIR.json').read_text())
WEIGHTS=REPAIR['NumericWeights']


def inputs():
    assert hashlib.sha256((OUT/'PROTOCOL_BEFORE_RUN.json').read_bytes()).hexdigest()==REPAIR['OriginalProtocolSHA256']
    for name,digest in P['Files'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name


def worker(args):
    name,dates,x,y=args
    main,main_score,iterations=forecast((name,'Raw',dates,x,y))
    free,free_score=fit_predictor((name,dates,x,y))
    return main,free,main_score,free_score


def build_controls(dates,y):
    history=np.r_[np.nan,np.cumsum(y)[:-1]/np.arange(1,len(y))]
    rows=[]
    for t in range(dates.index('1947-01'),len(y)):
        row=dict(Date=dates[t],Origin=dates[t-1],Actual=y[t],Mean=history[t],
                 ValidationFirst=dates[t-12],ValidationLast=dates[t-1])
        for label,weights in WEIGHTS.items():
            w=np.array(weights)
            candidate=history[t-12:t,None]*w
            scores=np.mean((100*(candidate-y[t-12:t,None]))**2,axis=0)
            i=select(scores,np.arange(len(w)))
            row[label]=w[i]*history[t]
            row[label+'Weight']=w[i]
            row[label+'ValidationMSPE']=scores[i]
        rows.append(row)
    return pd.DataFrame(rows)


def compare_parent(a,b,controls):
    key=['Predictor','Date']
    errors={}
    for new,file,name in [(a,'outputs/hao_wang_goyal_replication/Gate_Forecasts_Local.csv','Eq7'),
                          (b,'outputs/hao_wang_level_controls/Free_Intercept_Forecasts_Local.csv','Free')]:
        old=pd.read_csv(ROOT/file)
        z=old.merge(new,on=key,suffixes=('_old','_new'),validate='one_to_one')
        assert len(z)==10224
        for m in ['OLS','Huber','Ridge','HuberRidge']:
            errors[name+m]=float(abs(z[m+'_old']-z[m+'_new']).max())
            for k in ['C','M']:
                assert z[m+k+'_old'].eq(z[m+k+'_new']).all()
    post=r2_table(a[a.Date.ge('2018-01')],'RawPost2017')
    saved=pd.read_csv(ROOT/'outputs/hao_wang_goyal_replication/RawPost2017_Performance.csv')
    cross=post.merge(saved,on=['Model','Predictor'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(cross)==48
    errors['Eq7PostR2']=float(abs(cross.R2OoS_new-cross.R2OoS_old).max())
    old_l=pd.read_csv(ROOT/'outputs/hao_wang_level_controls/Level_Control_Forecasts_Local.csv')
    paired=controls.merge(old_l,on='Date',validate='one_to_one')
    assert len(paired)==852 and paired.PrimaryWeight.eq(paired.Weight).all()
    errors['Level']=float(abs(paired.Primary-paired.TunedLevel).max())
    assert max(errors.values())<1e-9
    return errors


def make_paths(a,b,controls,source):
    key=['Predictor','Date']
    a=a.merge(b[key+['Ridge','HuberRidge','OLS','Actual','Mean']],on=key,suffixes=('_eq','_free'),
              validate='one_to_one')
    assert len(a)==12*len(controls)
    assert max(abs(a[k+'_eq']-a[k+'_free']).max() for k in ['Actual','Mean','OLS'])<1e-9
    paths=a[key+['Actual_eq','Mean_eq','OLS_eq','Ridge_eq','Ridge_free','HuberRidge_eq','HuberRidge_free']].rename(
        columns=dict(Actual_eq='Actual',Mean_eq='Mean',OLS_eq='OLS',Ridge_eq='RidgeEq7',
                     Ridge_free='RidgeFree',HuberRidge_eq='HuberRidgeEq7',HuberRidge_free='HuberRidgeFree')).copy()
    dates=list(source.index.astype(str)); loc={d:i for i,d in enumerate(dates)}
    y=source.RET.to_numpy()
    rows=[]
    for p,sub in paths.groupby('Predictor',sort=False):
        x=source[p].to_numpy()
        sign=P['CTSlopeSigns'][p]
        for r in sub.itertuples():
            t=loc[r.Date]
            train_x,train_y=x[:t-1],y[1:t]
            xc=train_x-train_x.mean()
            beta=np.dot(xc,train_y-train_y.mean())/np.dot(xc,xc)
            fit=train_y.mean()+beta*(x[t-1]-train_x.mean())
            assert abs(fit-r.OLS)<1e-9
            blocked=bool(sign*beta<0.)
            before_floor=r.Mean if blocked else r.OLS
            rows.append(dict(Predictor=p,Date=r.Date,CT=max(before_floor,0.),
              CTSlope=beta,CTSign=sign,CTSignBlocked=blocked,CTForecastFloor=before_floor<0.))
    paths=paths.merge(pd.DataFrame(rows),on=key,validate='one_to_one')
    combo=paths.groupby('Date').OLS.mean().rename('RSZ').reset_index()
    assert len(combo)==len(controls) and paths.groupby('Date').size().eq(12).all()
    return paths,combo


def main():
    inputs()
    source=predictors()
    assert source.index.equals(pd.period_range('1927-01','2025-12',freq='M'))
    assert np.isfinite(source.to_numpy()).all()
    dates=list(source.index.astype(str));y=source.RET.to_numpy()
    eq,free=[],[]
    gradient_eq=gradient_free=0.
    tasks=[(p,dates,source[p].to_numpy(),y) for p in PRED]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for task,(a,b,g,h) in zip(tasks,pool.map(worker,tasks)):
            eq.extend(a);free.extend(b)
            gradient_eq=max(gradient_eq,g);gradient_free=max(gradient_free,h)
            print(task[0],'both intercept policies complete',flush=True)
    a,b=pd.DataFrame(eq),pd.DataFrame(free)
    l=build_controls(dates,y)
    replay=compare_parent(a,b,l)
    paths,combo=make_paths(a,b,l,source)
    assert len(l)==948 and l.Date.min()=='1947-01' and l.Date.max()=='2025-12'
    paths.to_csv(OUT/'Univariate_Forecasts_Local.csv',index=False)
    combo.to_csv(OUT/'Combination_Forecasts_Local.csv',index=False)
    l.to_csv(OUT/'Level_Controls_Local.csv',index=False)
    computation=dict(ForecastMonths=len(l),UnivariateRows=len(paths),OriginalPathAndPerformanceReplay=replay,
                     MaximumEq7Score=gradient_eq,MaximumFreeScore=gradient_free)
    (OUT/'COMPUTATION.json').write_text(json.dumps(computation,indent=2)+'\n')
    inputs()


if __name__=='__main__':
    main()
