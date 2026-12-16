"""Frozen last-12 validation of Huber/Ridge, with intercept/slope accounting."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/huber_tuning_displacement'
P = json.loads((OUT / 'PROTOCOL_BEFORE_RUN.json').read_text())
C = np.array([.5, 1., 1.345, 2., 3., 5., np.inf])
M = np.array([0., .25, .5, 1., 2., 4.])


def check_inputs():
    for name, digest in P['Inputs'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


def design(train, query):
    mean, sd = train.mean(0), train.std(0)
    assert np.all(sd > 1e-8)
    return np.column_stack([np.ones(len(train)), (train-mean)/sd]), np.column_stack([np.ones(len(query)), (query-mean)/sd])


def scale(X, y):
    error = y-X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return max(float(np.median(abs(error-np.median(error))))/.674489750196, 1e-8)


def fits(X, y, cuts, penalties):
    """Batched IRLS and a score-equation check for all grid entries."""
    k = X.shape[1]
    diag = np.diag([0.] + [1.]*(k-1))
    Pmat = penalties[:, None, None]*diag
    xx = np.einsum('ni,nj->nij', X, X).reshape(len(X), -1)
    xy = X*y[:, None]
    beta = np.linalg.solve(X.T @ X + Pmat, np.broadcast_to(X.T @ y, (len(cuts),k))[...,None])[...,0]
    finite = np.isfinite(cuts)
    if finite.any():
        selected = beta[finite].copy()
        fcuts, fpen = cuts[finite], Pmat[finite]
        for count in range(1,2001):
            error = y-selected @ X.T
            weight = np.minimum(1., fcuts[:,None]/np.maximum(abs(error),1e-200))
            update = np.linalg.solve((weight @ xx).reshape(-1,k,k)+fpen,(weight @ xy)[...,None])[...,0]
            converged = np.max(abs(update-selected)/(1+abs(update))) < 2e-12
            selected = update
            if converged:
                break
        else:
            raise RuntimeError('IRLS convergence gate failed')
        # On a stable active set the Huber score is affine in beta.
        error = y-selected @ X.T
        inside = abs(error)<=fcuts[:,None]
        rhs = inside @ xy + np.where(inside,0.,np.sign(error)*fcuts[:,None]) @ X
        solved = np.linalg.solve((inside.astype(float) @ xx).reshape(-1,k,k)+fpen,rhs[...,None])[...,0]
        assert np.max(abs(solved-selected)/(1+abs(solved))) < 1e-8
        beta[finite] = solved
    else:
        count = 0
    error = y-beta @ X.T
    clipped = np.clip(error,-cuts[:,None],cuts[:,None])
    grad = clipped @ X - np.einsum('nij,nj->ni',Pmat,beta)
    score = float(np.max(abs(grad))/len(y))
    assert score < 2e-8
    return beta, score, count


def choose(loss):
    best = float(loss.min())
    return np.argwhere(loss<=best+1e-10*max(1.,best))[-1]


def country_block(task):
    country, window, features = task
    raw = pd.read_csv(ROOT / f'data/international/{country.lower()}_predictability_data.csv')
    x = raw[P['Features'][features]].to_numpy()
    s, f = raw.stock_ret.to_numpy()/100, raw.rf_m.to_numpy()/100
    y = 100*(np.prod(np.lib.stride_tricks.sliding_window_view(1+s[1:],3),axis=1)
             -np.prod(np.lib.stride_tricks.sliding_window_view(1+f[1:],3),axis=1))
    rows, grids = [], []
    for t, date in enumerate(raw.date.iloc[:len(y)]):
        if not P['Dates'][0]<=date<=P['Dates'][1]:
            continue
        start = t-122 if window=='Rolling120' else 0
        vend, vstart = t-2, t-14
        stop = vstart-2
        W = vend-start
        assert vend-vstart==12 and stop+2==vstart and stop-1+3==vstart and vend-1+3==t
        X,Q = design(x[start:stop],x[vstart:vend])
        fit_y = y[start:stop]
        pilot = scale(X,fit_y)
        lam = W*M
        beta, g1, i1 = fits(X,fit_y,np.repeat(C*pilot,len(M)),np.tile(lam,len(C)))
        scores = ((beta @ Q.T - y[vstart:vend])**2).mean(1).reshape(len(C),len(M))
        ci, li = choose(scores)
        ri = choose(scores[-1:])[1]
        grids.extend((country,window,features,date,float(c),float(m),float(scores[i,j]))
            for i,c in enumerate(C) for j,m in enumerate(M))
        X,Q = design(x[start:vend],x[t:t+1])
        q=Q[0]
        train=y[start:vend]
        fullscale=scale(X,train)
        cut=C[ci]*fullscale
        beta, g2, i2 = fits(X,train,np.array([cut,np.inf,1.345*fullscale,np.inf,np.inf]),
                             np.array([lam[li],lam[ri],W,W,lam[li]]))
        hr,r,fh,fr,matched=beta
        diff=hr-r
        resid=train-X@hr
        imbalance=float(np.mean(np.maximum(-resid-cut,0)-np.maximum(resid-cut,0))) if np.isfinite(cut) else 0.
        assert abs(diff[0]-imbalance)<2e-8 and abs(r[0]-train.mean())<2e-8
        loss_slope=(hr[1:]-matched[1:])@q[1:]
        penalty_slope=(matched[1:]-r[1:])@q[1:]
        slope=diff[1:]@q[1:]
        assert abs(slope-loss_slope-penalty_slope)<1e-9
        rows.append(dict(Country=country,Window=window,Features=features,Origin=date,
            TrainingStart=raw.date.iloc[start],FinalTrainingEndpoint=raw.date.iloc[vend+2],
            PrefixEndpoint=raw.date.iloc[stop+2],ValidationFirstOrigin=raw.date.iloc[vstart],
            ValidationLastOrigin=raw.date.iloc[vend-1],NTrain=W,NPrefix=len(fit_y),
            Actual=y[t],HuberTuned=hr@q,RidgeTuned=r@q,HuberFixed=fh@q,RidgeFixed=fr@q,
            HistoricalMean=train.mean(),C=float(C[ci]),HuberLambda=float(lam[li]),RidgeLambda=float(lam[ri]),
            PrefixCutoff=float(C[ci]*pilot),FinalCutoff=float(cut),ClippedTrainingCount=int((abs(resid)>cut).sum()),
            Total=float(diff@q),Intercept=float(diff[0]),Slope=float(slope),
            SlopeLossAtMatchedLambda=float(loss_slope),SlopeFromLambdaChange=float(penalty_slope),
            FixedTotal=float((fh-fr)@q),FixedIntercept=float(fh[0]-fr[0]),FixedSlope=float((fh-fr)[1:]@q[1:]),
            HuberValidationMSPE=float(scores[ci,li]),RidgeValidationMSPE=float(scores[-1,ri]),
            MaxGradient=max(g1,g2),MaxIterations=max(i1,i2)))
    return rows,grids


def main():
    check_inputs()
    tasks = [(c,w,f) for c in P['Countries'] for w in P['Windows'] for f in P['Features']]
    rows, grids = [], []
    with ProcessPoolExecutor(max_workers=5) as pool:
        for task, result in zip(tasks,pool.map(country_block,tasks)):
            rows.extend(result[0]); grids.extend(result[1])
            print(*task,'complete',flush=True)
    d = pd.DataFrame(rows)
    assert len(d)==5860 and len(grids)==246120
    oldsr = pd.read_csv(ROOT/'outputs/huber_target_audit_20261014/Shift_Decomposition.csv')
    old = pd.read_csv(ROOT/'outputs/huber_target_audit_20261014/Empirical_Forecasts.csv')
    anchor = oldsr[['Country','Origin']].merge(old[['Country','Origin','SR_OLS50','SR_HuberRidge','Actual']],validate='one_to_one')
    a = d[d.Window.eq('Rolling120')&d.Features.eq('SR')].merge(anchor,on=['Country','Origin'],validate='one_to_one')
    b = d[d.Window.eq('Rolling120')&d.Features.eq('Full')].merge(
        pd.read_csv(ROOT/'outputs/multivariate_attribution_20261028/Forecasts.csv').query("FeatureSet=='Full'")
          [['Country','Origin','Ridge','HuberRidge','Actual']],on=['Country','Origin'],validate='one_to_one')
    assert len(a)==len(b)==1465
    errors=[abs(a.HuberFixed-a.SR_HuberRidge).max(),abs(a.RidgeFixed-a.SR_OLS50).max(),
            abs(b.HuberFixed-b.HuberRidge).max(),abs(b.RidgeFixed-b.Ridge).max(),
            abs(a.Actual_x-a.Actual_y).max(),abs(b.Actual_x-b.Actual_y).max()]
    assert max(errors)<2e-5, errors
    assert d.FinalTrainingEndpoint.eq(d.Origin).all() and d.PrefixEndpoint.eq(d.ValidationFirstOrigin).all()
    assert abs(d.Total-d.Intercept-d.Slope).max()<1e-9
    d.to_csv(OUT/'Forecasts_Local.csv',index=False)
    pd.DataFrame(grids,columns=['Country','Window','Features','Origin','C','LambdaMultiplier','ValidationMSPE']).to_csv(
        OUT/'All_Validation_Scores_Local.csv',index=False)
    (OUT/'COMPUTATION.json').write_text(json.dumps(dict(CountryOrigins=len(d),ValidationScores=len(grids),FixedAnchorErrors=errors,
        MaxGradient=float(d.MaxGradient.max()),MaxIterations=int(d.MaxIterations.max())),indent=2)+'\n')
    check_inputs()


if __name__=='__main__':
    main()
