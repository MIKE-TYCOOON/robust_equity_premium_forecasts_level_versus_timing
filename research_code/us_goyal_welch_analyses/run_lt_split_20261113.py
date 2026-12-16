"""Run the frozen LT-split forecast experiment on local inputs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNet

from check_huber_tuning_displacement import fits, scale

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/lt_split_20261113'
sys.path.insert(0, str(ROOT / 'replication_package'))
from models import CS, MS, ELIGIBLE, P, free_candidates, predictors, raw_candidates, select
from run import SIGNS, block, nw

PROTOCOL = json.loads((OUT / 'PROTOCOL_BEFORE_RUN.json').read_text())
S_GRID = np.asarray(PROTOCOL['SGrid'])
LEVEL_GRID = np.asarray(PROTOCOL['LevelGrid'])
FAMILIES = PROTOCOL['Families']
UNIVARIATE = FAMILIES[:6]
COUNTRIES = ['UK', 'Japan', 'Germany', 'France', 'US']
GWZ = PROTOCOL['GWZ']['Predictors']
ARCHIVE = ROOT / 'outputs/hao_wang_archival_20261113/PredictorData2017.xlsx'
CURRENT = ROOT / 'data/raw/goyal_hao_wang/PredictorData2025.xlsx'
COMBINED = OUT / 'GWZ_Data2025.xlsx'
VALIDATION = 12
GAMMA = 3
ALPHA_GRID = [.01, .05, .1, .25, .5, 1.]


def check_hashes():
    for name, digest in PROTOCOL['Inputs'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


def last_completed(t, h, length):
    return slice(t-h-length+1, t-h+1)


def leading(values, h):
    return np.r_[values[h:], np.full(h, np.nan)]


def realized(stock, cash, h):
    if h == 1:
        return leading(stock-cash, 1)
    windows = np.lib.stride_tricks.sliding_window_view
    excess = np.prod(windows(1+stock[1:], h), axis=1) - np.prod(windows(1+cash[1:], h), axis=1)
    return np.r_[excess, np.full(h, np.nan)]


def dates_from_workbook(raw):
    return pd.PeriodIndex(raw.yyyymm.astype(str), freq='M')


def predictor_pack(label):
    source = {'Calibration': ARCHIVE, 'GWZ': COMBINED, 'US2018': CURRENT}[label]
    raw = pd.read_excel(source, sheet_name='Monthly')
    raw.index = dates_from_workbook(raw)
    if label == 'GWZ':
        data = raw.rename(columns={'ret': 'CRSP_SPvw', 'price': 'Index', 'd12': 'D12', 'e12': 'E12'})
        data = data.assign(RET=np.log1p(data.CRSP_SPvw)-np.log1p(data.Rfree))
        features = GWZ
        signs = np.zeros(len(features))
    else:
        data = raw.join(predictors(source))
        features = P['PredictorOrder']
        signs = np.array([SIGNS[p] for p in features])
    end = '2025-12' if label == 'US2018' else '2017-12'
    data = data.loc['1927-01':end]
    assert data.index.equals(pd.period_range('1927-01',end,freq='M'))
    stock, cash = data.CRSP_SPvw.to_numpy(), data.Rfree.to_numpy()
    y = leading(data.RET.to_numpy(),1)
    simple = realized(stock,cash,1)
    hist = data.RET.expanding().mean().to_numpy()
    variance = pd.Series(stock-cash).rolling(60).var().to_numpy()
    yield_cash = np.log1p(data.D12/data.Index/12)-np.log1p(data.tbl/1200)
    earnings = np.log(data.E12).diff().expanding().mean().to_numpy()
    target_begin = '2018-01' if label == 'US2018' else '1947-01'
    return dict(label=label, country='US', features=features, dates=data.index,
                x=data[features].to_numpy(), y=y, simple=simple, pm=hist, variance=variance,
                sop_index=yield_cash.to_numpy(), earnings=earnings, project_sop=label=='GWZ',
                signs=signs, h=1, w=None, target_begin=target_begin)


def price_and_earnings(country, data):
    """Recover original index scale by the same continuity rule as the cleaning audit."""
    source = Path.home() / 'Desktop/Data' / f'{country}.csv'
    fields = (3,4,1) if country=='UK' else (4,1,3)
    dates, prices, returns, pe = [], [], [], []
    def number(raw, previous):
        if not previous:
            return float(raw)
        digits = int(raw.replace('.',''))
        return min((digits/10**power for power in range(10)),
                   key=lambda v:abs(np.log(v/previous[-1])))
    for line in source.read_text(encoding='utf-8-sig').splitlines()[2:]:
        row = line.split(';')
        day = pd.to_datetime(row[0],format='%d/%m/%Y',errors='coerce')
        if pd.isna(day):
            continue
        dates.append(day.to_period('M'))
        prices.append(number(row[fields[0]],prices))
        returns.append(number(row[fields[1]],returns))
        pe.append(float(row[fields[2]]))
    assert pd.PeriodIndex(dates[1:],freq='M').equals(data.index)
    assert np.max(abs(np.asarray(returns[1:])/returns[:-1]-1-data.stock_ret.to_numpy()/100)) < 1e-10
    assert np.max(abs(-np.log(np.asarray(pe[1:]))-data.EY.to_numpy())) < 1e-8
    return np.diff(np.log(np.asarray(prices)/pe))


def five_pack(country, full):
    raw = pd.read_csv(ROOT / f'data/international/{country.lower()}_predictability_data.csv')
    raw.index = pd.PeriodIndex(raw.date,freq='M')
    assert raw.index.equals(pd.period_range('1985-01','2024-12',freq='M'))
    stock, cash = raw.stock_ret.to_numpy()/100,raw.rf_m.to_numpy()/100
    y = realized(stock,cash,3)
    hist = np.r_[np.full(3,np.nan), pd.Series(y).rolling(120).mean().to_numpy()[:-3]]
    variance = np.r_[np.full(3,np.nan), pd.Series(y).rolling(60).var().to_numpy()[:-3]]
    earnings = pd.Series(price_and_earnings(country,raw)).rolling(120,min_periods=1).mean().to_numpy()
    yield_cash = np.log1p(np.exp(raw.DY)/12)-np.log1p(raw.SR/1200)
    names = ['DY','EY','SR'] if full else ['SR']
    return dict(label='FiveFull' if full else 'FiveSR',country=country,features=names,dates=raw.index,
                x=raw[names].to_numpy(),y=y,simple=y,pm=hist,variance=variance,
                sop_index=3*yield_cash.to_numpy(),earnings=3*earnings,project_sop=True,
                signs=np.array([1,1,-1]) if full else np.array([-1]),h=3,w=120,target_begin='2000-08')


def level_path(pm, y, h):
    level = np.full(len(y),np.nan)
    chosen = np.full(len(y),np.nan)
    for t in range(h+VALIDATION-1,len(y)):
        prev = last_completed(t,h,VALIDATION)
        if not np.isfinite(pm[prev]).all():
            continue
        loss = np.mean((100*(pm[prev,None]*LEVEL_GRID-y[prev,None]))**2,axis=0)
        i = select(loss,np.arange(len(LEVEL_GRID))) if h==1 else int(np.argmin(loss))
        chosen[t] = LEVEL_GRID[i]
        level[t] = pm[t]*chosen[t]
    return level,chosen


def penalized_intercept(x, y, cuts, penalties):
    """Five-country Eq. 7 on the frozen standardized design."""
    diagonal = penalties[:,None,None]*np.eye(x.shape[1])
    gram = x.T@x
    rhs = x.T@y
    beta = np.linalg.solve(gram+diagonal,np.broadcast_to(rhs,(len(cuts),len(rhs)))[...,None])[...,0]
    finite = np.isfinite(cuts)
    weights_design = np.einsum('ni,nj->nij',x,x).reshape(len(x),-1)
    cross = x*y[:,None]
    work = beta[finite].copy()
    for _ in range(2000):
        error = y-work@x.T
        weights = np.minimum(1,cuts[finite,None]/np.maximum(abs(error),1e-200))
        updated = np.linalg.solve((weights@weights_design).reshape(-1,x.shape[1],x.shape[1])+diagonal[finite],
                                  (weights@cross)[...,None])[...,0]
        if np.max(abs(updated-work))<1e-12:
            work = updated
            break
        work = updated
    else:
        raise RuntimeError('Centered Eq. 7 IRLS failed')
    error = y-work@x.T
    inside = abs(error)<=cuts[finite,None]
    tail = np.where(inside,0,np.sign(error)*cuts[finite,None])
    rhs = inside@cross+tail@x
    beta[finite] = np.linalg.solve((inside.astype(float)@weights_design).reshape(-1,x.shape[1],x.shape[1])+diagonal[finite],
                                   rhs[...,None])[...,0]
    gradient = np.clip(y-beta@x.T,-cuts[:,None],cuts[:,None])@x-penalties[:,None]*beta
    assert np.max(abs(gradient))/len(y)<2e-9
    return beta


def candidate_projection(eq, free, xbar, query, names, signs, pm, joint):
    """Map raw coefficient arrays to matched forecast/mean-X candidate pairs."""
    eq_level = eq[:,0]+eq[:,1:]@xbar
    fr_level = free[:,0]+free[:,1:]@xbar
    eq_signal = eq[:,1:]@(query-xbar)
    fr_signal = free[:,1:]@(query-xbar)
    r,h = ELIGIBLE['Ridge'],ELIGIBLE['HuberRidge']
    o = ELIGIBLE['OLS'][0]
    def pair(level,signal,indices):
        return np.column_stack((level[indices]+signal[indices],level[indices]))
    ols = pair(eq_level,eq_signal,[o])
    wrong = signs*eq[o,1:] < 0
    if joint:
        constrained = (eq[o,1:]*~wrong)@(query-xbar)
        ct = np.array([[max(0,eq_level[o]+constrained),max(0,eq_level[o])]])
    else:
        ct = np.maximum(0, np.array([[pm,pm]]) if wrong[0] else ols)
    return {('OLS',names):ols,('RidgeEq7',names):pair(eq_level,eq_signal,r),
            ('RidgeFree',names):pair(fr_level,fr_signal,r),('HuberRidgeEq7',names):pair(eq_level,eq_signal,h),
            ('HuberRidgeFree',names):pair(fr_level,fr_signal,h),('CT',names):ct}


def panel_candidates(z, q, y, index_train, index_query, earnings, project_sop):
    """The six family-level predictions and their projections at mean X."""
    x = z.shape[1]
    center = y.mean()
    yc = y-center
    ols_slopes = z.T@yc/np.sum(z*z,axis=0)
    results = {('RSZ','Panel'):np.array([[center+np.mean(q*ols_slopes),center]])}
    for label, ratio in [('Lasso',1.),('ElasticNet',.5)]:
        alpha = np.max(abs(z.T@yc))/(len(y)*ratio)
        predictions = []
        for a in ALPHA_GRID:
            fit = ElasticNet(alpha=alpha*a,l1_ratio=ratio,max_iter=10000,tol=1e-8).fit(z,y)
            predictions.append([fit.intercept_+q@fit.coef_,fit.intercept_])
        results[(label,'Panel')] = np.array(predictions)
    _,_,right = np.linalg.svd(z,full_matrices=False)
    pls,pca = [],[]
    for k in sorted({min(j,x) for j in [1,2,3]}):
        fit = PLSRegression(n_components=k,scale=False).fit(z,y)
        pls.append(fit.predict(np.vstack((q,np.zeros(x)))).ravel())
    for k in sorted({min(j,x) for j in [1,2,3,5]}):
        basis = right[:k].T
        beta = np.linalg.lstsq(z@basis,yc,rcond=None)[0]
        pca.append([center+q@basis@beta,center])
    results[('PLS','Panel')] = np.array(pls)
    results[('PCA','Panel')] = np.array(pca)
    wls = []
    for half_life in [60,120,240]:
        weight = np.exp2(-np.arange(len(y)-1,-1,-1)/half_life)
        mx = weight@z/weight.sum()
        my = weight@y/weight.sum()
        slope = (weight*(y-my))@(z-mx)/(weight@(z-mx)**2)
        wls.append([np.mean(my+(q-mx)*slope),np.mean(my-mx*slope)])
    results[('TWLS','Panel')] = np.array(wls)
    sop_level = earnings+index_train.mean()
    if project_sop:
        slopes = np.linalg.lstsq(z,index_train-index_train.mean(),rcond=None)[0]
        index_query = index_train.mean()+q@slopes
    results[('SOP','Panel')] = np.array([[earnings+index_query,sop_level]])
    return results


def run_forecasts(data):
    h,w = data['h'],data['w']
    label,country,dates = data['label'],data['country'],data['dates']
    x,y,pm = data['x'],data['y'],data['pm']
    level,level_weight = level_path(pm,y,h)
    first_eval = dates.get_loc(data['target_begin'])-h
    first_selected = first_eval-(h+VALIDATION-1)
    first_candidate = first_selected-(h+VALIDATION-1)
    candidates,selected,rows = {},{},[]
    for t in range(first_candidate,len(y)-h):
        stop = t-h+1
        start = 0 if w is None else stop-w
        xx,yy = x[start:stop],y[start:stop]
        assert start>=0 and len(yy)==len(xx) and stop-1+h==t
        xbar,sd = xx.mean(0),xx.std(0)
        assert np.all(sd>1e-12) and np.isfinite(xx).all() and np.isfinite(yy).all()
        z,q = (xx-xbar)/sd,(x[t]-xbar)/sd
        if w is None:
            base = {}
            for j,name in enumerate(data['features']):
                eq,_,_,_,_,_ = raw_candidates(xx[:,j],yy,'Raw')
                free,_,_ = free_candidates(xx[:,j],yy)
                base.update(candidate_projection(eq,free,xbar[j:j+1],x[t,j:j+1],name,data['signs'][j:j+1],pm[t],False))
        else:
            design = np.column_stack((np.ones(len(yy)),z))
            yy_pp = 100*yy
            cut = np.repeat(CS*scale(design,yy_pp),len(MS))
            penalty = len(yy)*np.tile(MS,len(CS))
            eq = penalized_intercept(design,yy_pp,cut,penalty)/100
            free = fits(design,yy_pp,cut,penalty)[0]/100
            base = candidate_projection(eq,free,np.zeros(len(q)),q,'Joint',data['signs'],pm[t],True)
        base.update(panel_candidates(z,q,yy,data['sop_index'][start:stop],data['sop_index'][t],
                                     data['earnings'][t],data['project_sop']))
        candidates[t] = base
        if t<first_selected:
            continue
        prev = last_completed(t,h,VALIDATION)
        pairs = {}
        for key,a in base.items():
            past = np.asarray([candidates[j][key][:,0] for j in range(prev.start,prev.stop)])
            loss = np.mean((100*(past-y[prev,None]))**2,axis=0)
            pick = select(loss,np.arange(len(a))) if key[0] in UNIVARIATE else int(np.argmin(loss))
            f,l = a[pick]
            pairs[key] = (f,l,int(pick))
        selected[t] = pairs
        for (family,member),(original,base_level,pick) in pairs.items():
            timing = original-base_level
            row = dict(Sample=label,Country=country,Origin=str(dates[t]),Date=str(dates[t+h]),
                       Family=family,Member=member,Horizon=h,Eval=t>=first_eval,Target=y[t],
                       Simple=data['simple'][t],Variance=data['variance'][t],PM=pm[t],Level=level[t],
                       LevelWeight=level_weight[t],Base=original,BaseAtMean=base_level,Timing=timing,BaseChoice=pick)
            if t>=first_eval:
                past_timing = np.array([selected[j][(family,member)][0]-selected[j][(family,member)][1]
                                        for j in range(prev.start,prev.stop)])
                loss = np.mean((100*(level[prev,None]+past_timing[:,None]*S_GRID-y[prev,None]))**2,axis=0)
                s = S_GRID[np.flatnonzero(loss<=loss.min()+1e-10*max(1.,loss.min()))[0]]
                row.update(S=float(s),LT=level[t]+s*timing,LastValidationEndpoint=str(dates[prev.stop-1+h]))
            rows.append(row)
    print(label,country,'issued rows',len(rows),flush=True)
    return pd.DataFrame(rows)


def country_task(pair):
    return run_forecasts(five_pack(*pair))


def calendar_losses(d, combined):
    values = d.assign(**{'Loss'+k:(d.Target-d[k])**2 for k in ['LT','Base','PM','Level']})
    columns = ['LossLT','LossBase','LossPM','LossLevel']
    grouping = ['Date','Sample','Country','Family']
    # A family with several univariate members has the same weight as a panel family.
    losses = values.groupby(grouping)[columns].mean().reset_index()
    date = losses.groupby('Date')[columns].mean()
    assert pd.PeriodIndex(date.index,freq='M').equals(pd.period_range(date.index[0],date.index[-1],freq='M'))
    expected_groups = (10 if combined else d.Country.nunique())*len(FAMILIES)
    assert losses.groupby('Date').size().eq(expected_groups).all()
    return losses,date


def cer_paths(d):
    paths = d.sort_values(['Date','Sample','Country','Family','Member'])
    n = d.Date.nunique()
    series = len(d)//n
    assert series*n==len(d) and d.groupby('Date').size().eq(series).all()
    count = paths.groupby(['Sample','Country','Family','Member']).size()
    assert count.eq(n).all()
    h = d.Horizon.iloc[0]
    utility = {}
    for name in ['LT','Level','Base','PM']:
        r = (np.clip(paths[name]/(GAMMA*paths.Variance),0,1.5)*paths.Simple).to_numpy().reshape(n,series)
        utility[name] = (1200/h)*(r.mean(0)-GAMMA/2*r.var(0))
    keys = paths.iloc[:series][['Sample','Country','Family','Member']].reset_index(drop=True)
    return keys.assign(**utility)


def bootstrap_range(candidate, base, idx):
    values = 100*(1-candidate[idx].mean(1)/base[idx].mean(1))
    return np.quantile(values,[.025,.975])


def ratio(m,b):
    return 100*(1-np.mean(m)/np.mean(b))


def evaluation(d, name):
    losses,cal = calendar_losses(d,name=='FiveCombined')
    utility = cer_paths(d)
    n = len(cal)
    idx = block(n,draws=9999,seed=2026111324)
    rows=[]
    for fam in [None]+FAMILIES:
        if fam is None:
            loss = cal
            cer = utility
        else:
            loss = losses[losses.Family.eq(fam)].groupby('Date')[cal.columns].mean()
            cer = utility[utility.Family.eq(fam)]
        m,b,p,l = loss.to_numpy().T
        delta = l-m
        se = nw(delta,min(23,n-1))
        norm_se = 100*se/l.mean()
        mde_multiplier = norm.ppf(.95)+norm.ppf(.80)
        low,high = bootstrap_range(m,l,idx)
        row = dict(Sample=name,Family=fam or 'Pooled',N=n,First=cal.index[0],Last=cal.index[-1],
                   LA_R2=ratio(m,l),BlockLow=low,BlockHigh=high,
                   NW_SE=norm_se,NW_Low=ratio(m,l)-norm.ppf(.975)*norm_se,
                   NW_High=ratio(m,l)+norm.ppf(.975)*norm_se,
                   NW_P=norm.sf(delta.mean()/se) if se>0 else np.nan,
                   MDE_NW=mde_multiplier*norm_se,
                   MDE_Block24=mde_multiplier*100*delta[idx].mean(1).std(ddof=1)/l.mean(),
                   VsBase_R2=ratio(m,b),VsPM_R2=ratio(m,p),BaseVsLevel_R2=ratio(b,l))
        for bench in ['Level','Base','PM']:
            # First average univariate members within family, then country and specification.
            net = cer.LT-cer[bench]
            row['CER_'+bench] = net.groupby([cer.Sample,cer.Country,cer.Family]).mean().mean()
        rows.append(row)
    result = pd.DataFrame(rows)
    count = int((result.loc[result.Family.ne('Pooled'),'VsBase_R2']>0).sum())
    result.loc[result.Family.eq('Pooled'),'FamilyWins'] = count
    result.loc[result.Family.eq('Pooled'),'FamilyTotal'] = len(FAMILIES)
    return result,cal.reset_index().assign(Sample=name)


def main():
    check_hashes()
    assert len(GWZ)==7 and not set(GWZ)&set(P['PredictorOrder'])
    with ProcessPoolExecutor(max_workers=5) as pool:
        public = list(pool.map(run_forecasts,[predictor_pack(s) for s in ['Calibration','GWZ','US2018']]))
        international = list(pool.map(country_task,[(c,full) for full in [False,True] for c in COUNTRIES]))
    paths = pd.concat(public+international,ignore_index=True)
    assert np.isfinite(paths.loc[paths.Eval,['LT','Target','Base','PM','Level','Simple','Variance']]).all().all()
    assert (paths.loc[paths.Eval,'Variance']>0).all()
    assert paths.loc[paths.Eval,'LastValidationEndpoint'].eq(paths.loc[paths.Eval,'Origin']).all()
    paths.to_csv(OUT/'Forecast_Ledger_Local.csv',index=False)
    d = paths[paths.Eval]
    result,calendar = [],[]
    for label,frame in [*list(d.groupby('Sample')),('FiveCombined',d[d.Sample.str.startswith('Five')])]:
        r,c = evaluation(frame,label)
        result.append(r)
        calendar.append(c)
    all_results = pd.concat(result,ignore_index=True)
    all_results.to_csv(OUT/'Comparison_Ledger.csv',index=False)
    pd.concat(calendar).to_csv(OUT/'Calendar_Losses_Local.csv',index=False)
    summary = all_results[all_results.Family.eq('Pooled')].drop(columns='Family')
    assert summary.set_index('Sample').N.to_dict()=={'Calibration':852,'FiveFull':293,'FiveSR':293,'GWZ':852,'US2018':96,'FiveCombined':293}
    summary.to_csv(OUT/'Results.csv',index=False)
    check_hashes()
    print(summary.to_string(index=False))


if __name__=='__main__':
    main()
