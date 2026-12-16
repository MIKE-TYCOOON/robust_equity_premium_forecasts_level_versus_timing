"""Freeze the JST crash calendar, then attribute saved forecasts."""
import argparse
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd

from jst_panel_design_20261113 import (
    ROOT, OUT as JST, BOOK, FEATURES, BLOCK, DRAWS, SEED, MDE_FACTOR, blocks,
    digest, get_panel, inputs, nw_se,
)

OUT = ROOT/'outputs/jst_crash_level_20261114'
PROTOCOL = OUT/'PROTOCOL_BEFORE_RUN.json'
KEYS = ['Country','Origin','Year']
PAIRS = {'Huber vs OLS': ('Huber','OLS'),
         'HuberRidge Free vs Ridge Free': ('HuberRidgeFree','RidgeFree')}
DESIGNS = [
    ('Main','Main',-20,False),
    ('Threshold15','Main',-15,False),
    ('Threshold25','Main',-25,False),
    ('WarExcluded','Main',-20,True),
    ('Rolling30','Rolling30',-20,False),
]
METRICS = ['Gain','LevelGain','SlopeGain','CrossGain']
PHASES = ['PostCrash','Normal']


def base_calendar():
    """Verify that each event year really is a completed training outcome."""
    raw = inputs().set_index(['iso','year']).Return
    _, panel = get_panel()
    level = pd.read_csv(JST/'Level_Paths.csv',float_precision='round_trip')
    level = level[level.Eval & level.Sample.isin(['Main','Rolling30'])].copy()
    assert len(panel)==16 and level.Sample.value_counts().to_dict()=={'Main':1739,'Rolling30':1579}
    ranges = {s:(int(g.Year.min()),int(g.Year.max())) for s,g in level.groupby('Sample')}
    outcomes = []
    for row in level.itertuples(index=False):
        _, pairs = panel[row.Country]
        train = pairs.iloc[row.Index-row.NTrain:row.Index]
        query = pairs.iloc[row.Index]
        prior = raw.loc[row.Country,row.Origin]
        assert len(train)==row.NTrain and train.TargetYear.max()<=row.Origin
        assert query.year==row.Origin and query.TargetYear==row.Year==row.Origin+1
        assert np.isclose(query.Return,prior,atol=1e-12) and np.isclose(query.ReturnNext,row.Target,atol=1e-12)
        assert np.isclose(train.ReturnNext.mean(),row.PM,rtol=0,atol=1e-11)
        trained = bool(train.TargetYear.eq(row.Origin).any())
        if trained:
            assert abs(train.ReturnNext.iloc[-1]-prior)<1e-11
        outcomes.append((prior,trained,int(train.TargetYear.max())))
    level[['OriginReturn','OriginInTrain','LastTrainTarget']]=pd.DataFrame(outcomes,index=level.index)
    return level,raw,ranges


def power_terms(delta, denominator, present, draws):
    """Benchmark-only power proxy, or the same SE rule on observed contrasts."""
    valid = present[draws].sum(axis=1)
    mean_b = denominator.sum()/present.sum()
    sampled = delta[draws].sum(axis=1)[valid>0]/valid[valid>0]
    scale = 100*MDE_FACTOR/mean_b
    return dict(MDE_NW=scale*nw_se(delta)/present.mean(),
                MDE_Block5=scale*sampled.std(ddof=1), ValidPowerDraws=int(np.sum(valid>0)))


def group_calendar(frame, first, last, columns):
    calendar = frame.groupby('Year')[columns].mean().reindex(range(first,last+1))
    present = calendar.iloc[:,0].notna().to_numpy()
    return calendar.fillna(0),present


def freeze():
    if PROTOCOL.exists():
        raise FileExistsError(f'Existing frozen design at {PROTOCOL}')
    OUT.mkdir(parents=True,exist_ok=True)
    level,raw,ranges = base_calendar()
    plans,events,power,case_meta = [],[],[],{}
    for name,window,threshold,war in DESIGNS:
        base = level[level.Sample.eq(window)].copy()
        base['Design'] = name
        base['Threshold'] = threshold
        base['CrashAtOrigin'] = base.OriginReturn.le(threshold)
        base['CrashAtTarget'] = base.Target.le(threshold)
        base['Phase'] = np.select(
            [base.CrashAtOrigin & base.OriginInTrain, ~base.CrashAtOrigin & ~base.CrashAtTarget],
            ['PostCrash','Normal'], default='Other')
        base['WarOmitted'] = war & (base.Year.between(1914,1918)|base.Year.between(1939,1945))
        post = base[base.Phase.eq('PostCrash') & ~base.WarOmitted]
        first,last = ranges[window]
        d=post.assign(PMLoss=(post.Target-post.PM)**2,LevelLoss=(post.Target-post.Level)**2)
        calendar,present = group_calendar(d,first,last,['PMLoss','LevelLoss'])
        p,l = calendar.to_numpy().T
        est = power_terms(p-l,l,present,blocks(len(calendar)))
        power.append(dict(Design=name,Count=len(post),Years=int(present.sum()),Countries=post.Country.nunique(),**est))
        metadata = base.set_index(['Country','Origin'])
        roster = set(base.Country)
        lookup = set(metadata.index)
        for (country,year),ret in raw[raw.le(threshold)].items():
            if country not in roster:
                continue
            why = 'No eligible OOS forecast'
            latest = None
            if (country,year) in lookup:
                r = metadata.loc[(country,year)]
                latest = int(r.LastTrainTarget)
                why = ('Outside war-exclusion score sample' if r.WarOmitted else
                       'Included' if r.OriginInTrain else 'Crash outcome absent from the training pairs')
            events.append(dict(Design=name,Country=country,CrashYear=int(year),ForecastYear=int(year+1),
                               CrashReturn=ret,Included=why=='Included',Reason=why,
                               LastTrainTarget=latest))
        normal = base[base.Phase.eq('Normal') & ~base.WarOmitted]
        case_meta[name] = dict(Window=window,Threshold=threshold,Calendar=[first,last],
                               CountryYearsPost=len(post), CalendarYearsPost=int(present.sum()),
                               CountryYearsNormal=len(normal),
                               ConsecutiveCrashTargets=int(post.CrashAtTarget.sum()),
                               EventIDs=[f'{r.Country}:{r.Origin}' for r in post.itertuples()])
        plans.append(base)
    events = pd.DataFrame(events).sort_values(['Design','CrashYear','Country'])
    for row in power:
        listed = events.loc[events.Design.eq(row['Design']) & events.Included]
        assert len(listed)==row['Count']
    events.to_csv(OUT/'Event_Registry_Before_Run.csv',index=False)
    pd.concat(plans).to_csv(OUT/'Phase_Calendar_Before_Run.csv',index=False)
    pd.DataFrame(power).to_csv(OUT/'Power_Before_Models.csv',index=False)
    source_parent = json.loads((JST/'PROTOCOL_BEFORE_RUN.json').read_text())
    us_parent = json.loads((ROOT/'outputs/crisis_channel_20261114/PROTOCOL_BEFORE_RUN.json').read_text())
    hash_paths = [BOOK,JST/'PROTOCOL_BEFORE_RUN.json',JST/'Level_Paths.csv',JST/'Forecast_Ledger.csv',
                  JST/'Mechanism_Ledger.csv', ROOT/'outputs/crisis_channel_20261114/PROTOCOL_BEFORE_RUN.json',
                  ROOT/'publication_working/main.tex',OUT/'Event_Registry_Before_Run.csv',
                  OUT/'Phase_Calendar_Before_Run.csv',OUT/'Power_Before_Models.csv']
    assert digest(BOOK)==source_parent['Source']['SHA256']
    protocol = dict(FrozenUTC=datetime.now(timezone.utc).isoformat(),Source=source_parent['Source'],
        Countries=source_parent['EligibleCountries'],Features=FEATURES,Pairs=PAIRS,Designs=case_meta,
        DataAndModels='Identical JST annual data, countries, transforms, 1-year target, cutoff 1.345, penalty grid and 10-year retrospective validation. Main expanding starts at 20 pairs and Rolling30 reuses the prior 30-pair design. Use saved forecasts and the saved centered slope contributions, without a new tuning or selection. Matching controls read before the forecast ledger.',
        Phases='For realization Y the post-crash phase includes all origins Y-1 with excess return <= threshold and this exact outcome present among completed fitted pairs; retain successive crashes. Normal requires returns in Y and Y-1 both > threshold. Normal is an ex-post comparison. Other rows (including a previous crash that is absent from the training pairs) are excluded from these comparisons. No pseudo-events or synthesized rows.',
        War='The same prior JST score-only convention, applied to target years 1914–18 and 1939–45. No changes to training or event threshold. No separate Germany exclusion.',
        Bootstrap=dict(BlockYears=BLOCK,Draws=DRAWS,Seed=SEED,Type='Circular common calendar',
            Pool='Equal across four predictors within available country-year and equal country weights within date, then equal represented years. Zero weight in empty calendar years. Resample full calendar as a unit and jointly move all countries, phases and forecasts. No refitting. Recompute ratio using the resample denominator. Two-sided percentile 95% CI.'),
        PreModelPower=dict(Estimates=power,
            Method='Same PM-minus-L* squared-loss proxy as prior JST, with baseline L* MSPE, both NW Bartlett lag4 and paired block5 SD. MDE=(z.95+z.80)*SE in points of MSPE reduction, one-sided 5%, 80% power. Threshold compares max(NW,block5) to US benchmark. Ex-post model-path MDE is recorded separately; proxy power is not actual power for a model pair.',
            USArchiveGain=us_parent['PrimarySource']['HistoricalResult']['After_12m']),
        LossDecomposition='Use issued base forecasts, not LT. L=Original−Timing, u=L_R−L_C, v=Timing_R−Timing_C, e=y−Original_C. Diff=2eu−u² + 2ev−v² −2uv. Scale components by the same classic MSPE. Report signed share when total is not numerically zero. Bootstrap of PostCrash minus Normal also recorded with common draws as descriptive precision.',
        Mechanism='One row per distinct post-crash country-year. Average actual Huber−OLS level and pre-fit OLS residual Tail from four predictors. Fit two simple regressions with intercept (shift on positive crash magnitude per 10 pp, and shift on pre-fit tail imbalance per pp), equal event weights. Bootstrap calendar-year sufficient statistics with synchronous countries. Tail is known at origin and shares the training window; associations are descriptive. No leave-crash-out refit.',
        Decision='Per pair on Main only. Support if post gain positive with lower CI >0 and level share >=.5 and normal gain either its CI includes 0 or point estimate is smaller. Oppose by stated rule if post gain <=0, or CI includes 0 and max prespecified proxy MDE is below original USA after-crisis point gain. Otherwise inconclusive. Distinct pair verdicts retained. Report all sensitivities without selection.',
        Verification='Independently reconstruct phase membership, window chronology and coefficients on GBR, DEU, JPN. Independently replay calendar inferential statistics and verify master hashes. Preserve all prior outputs and manuscript.',
        Inputs={str(p.relative_to(ROOT)):digest(p) for p in hash_paths})
    with PROTOCOL.open('x') as f:
        json.dump(protocol,f,indent=2,ensure_ascii=False)
        f.write('\n')
    print(pd.DataFrame(power).to_string(index=False))
    print('Protocol',digest(PROTOCOL))


def check_inputs(protocol):
    for name,expected in protocol['Inputs'].items():
        assert digest(ROOT/name)==expected, name


def split_losses(saved,phase_bank,name,robust,classic):
    keys = KEYS+['Predictor']
    cols = ['Original','Timing','Choice','Target','NTrain']
    rob = saved[saved.Family.eq(robust)][keys+cols]
    base = saved[saved.Family.eq(classic)][keys+cols]
    d = rob.merge(base,on=keys,suffixes=('_R','_C'),validate='one_to_one')
    d = phase_bank.merge(d,on=KEYS,validate='one_to_many')
    assert len(d)==len(phase_bank)*len(FEATURES)
    assert np.allclose(d.Target_R,d.Target) and np.allclose(d.Target_C,d.Target)
    assert d.NTrain_R.eq(d.NTrain).all() and d.NTrain_C.eq(d.NTrain).all()
    e = d.Target-d.Original_C
    l0,l1 = d.Original_C-d.Timing_C,d.Original_R-d.Timing_R
    u,v = l1-l0,d.Timing_R-d.Timing_C
    d = d.assign(Pair=name,ClassicLevel=l0,RobustLevel=l1,LevelShift=u,TimingShift=v,
                 ClassicLoss=e**2,RobustLoss=(d.Target-d.Original_R)**2,
                 LevelGain=2*e*u-u**2,SlopeGain=2*e*v-v**2,CrossGain=-2*u*v)
    d['Gain'] = d.ClassicLoss-d.RobustLoss
    assert np.max(abs(d.Gain-d[['LevelGain','SlopeGain','CrossGain']].sum(axis=1)))<1e-9
    return d.drop(columns=['Target_R','Target_C','NTrain_R','NTrain_C'])


def estimate(frame,first,last,idx):
    calendar,present = group_calendar(frame,first,last,['ClassicLoss']+METRICS)
    loss,*values = calendar.to_numpy().T
    values = np.column_stack(values)
    denominator = loss[idx].sum(1)
    use = denominator>0
    drawn = np.full((len(idx),len(METRICS)),np.nan)
    drawn[use] = 100*values[idx[use]].sum(1)/denominator[use,None]
    estimates = 100*values.sum(0)/loss.sum()
    lo,hi = np.quantile(drawn[use],[.025,.975],axis=0)
    result = dict(CountryYears=frame[['Country','Year']].drop_duplicates().shape[0],
                  CalendarYears=int(present.sum()),Countries=frame.Country.nunique(),ValidDraws=int(use.sum()),
                  ClassicMSPE=loss.sum()/present.sum())
    for key,point,lower,upper in zip(METRICS,estimates,lo,hi):
        result.update({key:point,key+'Low':lower,key+'High':upper})
    for key,point in zip(METRICS[1:],estimates[1:]):
        result[key+'Share'] = point/estimates[0] if abs(estimates[0])>1e-10 else np.nan
    a = power_terms(values[:,0],loss,present,idx)
    result['PathMDE_NW'] = a['MDE_NW']
    result['PathMDE_Block5'] = a['MDE_Block5']
    assert abs(estimates[0]-sum(estimates[1:]))<1e-9
    return result,drawn[:,0]


def event_regression(d,variable,first,last,idx):
    x,y = d[variable].to_numpy(),d.LevelShift.to_numpy()
    X = np.column_stack([np.ones(len(x)),x])
    a,b = np.linalg.lstsq(X,y,rcond=None)[0]
    r2 = 1-((y-a-b*x)**2).sum()/((y-y.mean())**2).sum()
    sufficient = pd.DataFrame({'Year':d.Year,'N':1,'X':x,'Y':y,'XX':x*x,'XY':x*y})
    bank = sufficient.groupby('Year').sum().reindex(range(first,last+1),fill_value=0).to_numpy()
    n,sx,sy,sxx,sxy = bank[idx].sum(1).T
    denom = n*sxx-sx*sx
    valid = denom>1e-12
    bs = (n[valid]*sxy[valid]-sx[valid]*sy[valid])/denom[valid]
    lo,hi = np.quantile(bs,[.025,.975])
    return dict(Regressor=variable,Events=len(d),CalendarYears=d.Year.nunique(),Slope=b,
                Intercept=a,R2=r2,Low=lo,High=hi,ValidDraws=len(bs))


def verdict(post,normal,power,us):
    normal_includes_zero = normal['GainLow']<=0<=normal['GainHigh']
    if post['Gain']>0 and post['GainLow']>0 and post['LevelGainShare']>=.5 and (
        normal_includes_zero or normal['Gain']<post['Gain']
    ):
        return 'Support'
    if post['Gain']<=0 or (post['GainLow']<=0<=post['GainHigh'] and
        max(power['MDE_NW'],power['MDE_Block5'])<us):
        return 'Against'
    return 'Inconclusive'


def run():
    protocol = json.loads(PROTOCOL.read_text())
    check_inputs(protocol)
    phase = pd.read_csv(OUT/'Phase_Calendar_Before_Run.csv',float_precision='round_trip')
    old = pd.read_csv(JST/'Forecast_Ledger.csv',float_precision='round_trip')
    tails = pd.read_csv(JST/'Mechanism_Ledger.csv',float_precision='round_trip',
                        usecols=['Sample','Country','Predictor','Family','Year','ActualShift','Tail','FittedTail'])
    rows,detail,regressions,by_event,decisions,contrasts = [],[],[],[],{},[]
    power = {r['Design']:r for r in protocol['PreModelPower']['Estimates']}
    for name,window,_,_ in DESIGNS:
        first,last = protocol['Designs'][name]['Calendar']
        idx = blocks(last-first+1)
        phases = phase[phase.Design.eq(name) & ~phase.WarOmitted & phase.Phase.isin(PHASES)]
        saved = old[old.Sample.eq(window)]
        for pair,(rob,base) in PAIRS.items():
            d = split_losses(saved,phases,pair,rob,base)
            info = tails[tails.Sample.eq(window) & tails.Family.eq(rob)]
            d = d.merge(info[['Country','Year','Predictor','ActualShift','Tail','FittedTail']],
                        on=['Country','Year','Predictor'],validate='one_to_one')
            # Both baselines have free intercepts. Matched-lambda Ridge and
            # the separately tuned Ridge share exactly the same mean-X level.
            assert abs(d.LevelShift-d.ActualShift).max()<1e-8
            assert abs(d.LevelShift-d.FittedTail).max()<1e-8
            detail.append(d)
            per_phase = {}
            reps = {}
            for tag in PHASES:
                per_phase[tag],reps[tag] = estimate(d[d.Phase.eq(tag)],first,last,idx)
                rows.append(dict(Design=name,Window=window,Phase=tag,Pair=pair,**per_phase[tag]))
            diff = reps['PostCrash']-reps['Normal']
            valid = np.isfinite(diff)
            q = np.quantile(diff[valid],[.025,.975])
            contrasts.append(dict(Design=name,Pair=pair,PostMinusNormal=per_phase['PostCrash']['Gain']-per_phase['Normal']['Gain'],
                                  Low=q[0],High=q[1],ValidDraws=int(valid.sum())))
            if name=='Main':
                decisions[pair] = verdict(per_phase['PostCrash'],per_phase['Normal'],power[name],
                                          protocol['PreModelPower']['USArchiveGain'])
            post = d[d.Phase.eq('PostCrash')].groupby(KEYS,as_index=False)[
                ['OriginReturn','Target','ClassicLoss','RobustLoss','LevelShift','TimingShift','Tail',
                 'FittedTail']+METRICS].mean()
            post['CrashMagnitude10pp'] = -post.OriginReturn/10
            post['GainPct']=100*post.Gain/post.ClassicLoss
            by_event.append(post.assign(Design=name,Window=window,Pair=pair))
            if rob=='Huber':
                for var in ('CrashMagnitude10pp','Tail'):
                    regressions.append(dict(Design=name,**event_regression(post,var,first,last,idx)))
    pd.DataFrame(rows).to_csv(OUT/'Phase_Results.csv',index=False)
    pd.DataFrame(contrasts).to_csv(OUT/'Phase_Contrasts.csv',index=False)
    pd.DataFrame(regressions).to_csv(OUT/'Mechanism_Results.csv',index=False)
    pd.concat(by_event,ignore_index=True).to_csv(OUT/'Results_By_Event.csv',index=False)
    pd.concat(detail,ignore_index=True).to_csv(OUT/'Comparison_Ledger.csv',index=False)
    (OUT/'Decision.json').write_text(json.dumps(decisions,indent=2)+'\n')
    check_inputs(protocol)
    print(pd.DataFrame(rows).query("Design=='Main'")[['Phase','Pair','CountryYears','Gain','GainLow','GainHigh',
                                                       'LevelGain','SlopeGain','CrossGain','PathMDE_Block5']].to_string(index=False))
    print(pd.DataFrame(regressions).query("Design=='Main'").to_string(index=False))
    print(decisions)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=['freeze','run'])
    args = parser.parse_args()
    {'freeze':freeze,'run':run}[args.step]()
