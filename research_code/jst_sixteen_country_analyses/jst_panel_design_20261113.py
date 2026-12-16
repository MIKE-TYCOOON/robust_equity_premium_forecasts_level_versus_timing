"""Freeze JST eligibility, chronological controls, and pre-model power."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/jst_panel_20261113'
BOOK = OUT/'JSTdatasetR6.xlsx'
FEATURES = ['DY','Bill','Term','Inflation']
PRIMARY = np.arange(5)/4
WIDE = .5+PRIMARY
DRAWS = 9999
SEED = 202611135
BLOCK = 5
GAMMA = 3
MDE_FACTOR = norm.ppf(.95)+norm.ppf(.8)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    d = pd.read_excel(BOOK,sheet_name='Sheet1').sort_values(['iso','year'])
    assert len(d)==2718 and d.iso.nunique()==18 and not d.duplicated(['iso','year']).any()
    d['Return'] = 100*(d.eq_tr-d.bill_rate)
    d['DY'] = 100*d.eq_dp
    d['Bill'] = 100*d.bill_rate
    d['Term'] = d.ltrate-d.Bill
    d['Inflation'] = 100*(d.cpi/d.groupby('iso').cpi.shift()-1)
    return d


def get_panel():
    d = inputs()
    countries, setups = [], {}
    for country,g in d.groupby('iso'):
        good=g.dropna(subset=['Return']+FEATURES)
        periods=[(int(b.year.min()),int(b.year.max()),len(b))
                 for _,b in good.groupby(good.year.diff().ne(1).cumsum())]
        eligible=bool(periods and max(p[2] for p in periods)>=40)
        countries.append(dict(Country=country,Included=eligible,CompleteYears=len(good),
                              LongestRun=max((p[2] for p in periods),default=0),
                              CompleteSpells=' / '.join(f'{a}–{b}' for a,b,_ in periods)))
        if eligible:
            g=good[['year','Return']+FEATURES].reset_index(drop=True)
            pairs=g.merge(g[['year','Return']].assign(year=lambda a:a.year-1),
                          on='year',suffixes=('','Next'),validate='one_to_one')
            pairs['TargetYear']=pairs.year+1
            setups[country]=(g,pairs)
    return pd.DataFrame(countries),setups


def blocks(n):
    rng=np.random.default_rng(SEED)
    start=rng.integers(n,size=(DRAWS,(n+BLOCK-1)//BLOCK))
    return ((start[:,:,None]+np.arange(BLOCK))%n).reshape(DRAWS,-1)[:,:n]


def nw_se(d):
    z=d-d.mean()
    lrv=(z@z+2*sum((1-j/BLOCK)*(z[j:]@z[:-j]) for j in range(1,BLOCK)))/len(z)
    return np.sqrt(max(lrv,0)/len(z))


def controls(country,g,pairs,window,wide):
    y=pairs.ReturnNext.to_numpy()
    p=pairs.year.to_numpy()
    grid=WIDE if wide else PRIMARY
    pm=np.full(len(y),np.nan)
    rows=[]
    for t,origin in enumerate(p):
        if t<10:
            continue
        start=0 if window is None else max(0,t-window)
        pm[t]=y[start:t].mean()
        prior=np.flatnonzero(np.isfinite(pm[:t]) & (p[:t]>=origin-10))
        if len(prior)<10:
            weight=1.
        else:
            score=np.mean((y[prior,None]-pm[prior,None]*grid)**2,axis=0)
            weight=grid[np.flatnonzero(score<=score.min()+1e-10*max(1,score.min()))[-1]]
        vol=g.loc[g.year.between(origin-9,origin),'Return']
        rows.append(dict(Country=country,Index=t,Origin=origin,Year=origin+1,Target=y[t],
                         PM=pm[t],Level=weight*pm[t],Weight=weight,
                         Variance=vol.var(ddof=1),NTrain=t-start,
                         LevelValidation=len(prior),Eval=t>=(20 if window is None else window)))
    return pd.DataFrame(rows)


def wartime(d):
    return d[~(d.Year.between(1914,1918)|d.Year.between(1939,1945)|
               (d.Country.eq('DEU') & d.Year.eq(1923)))]


def power(d,name):
    z=d.assign(L=(d.Target-d.Level)**2,P=(d.Target-d.PM)**2).groupby('Year')[['L','P']].mean()
    # Hold the historical year sequence in the resampling bank, including a zero weight
    # for empty years in an exclusion sensitivity.
    years=np.arange(z.index.min(),z.index.max()+1)
    z=z.reindex(years)
    present=z.L.notna().to_numpy()
    d=(z.P-z.L).fillna(0).to_numpy()
    base=z.L.mean()
    ix=blocks(len(z))
    draw=d[ix].sum(1)/present[ix].sum(1)
    se=nw_se(d)/present.mean()
    return dict(Sample=name,Years=int(present.sum()),Countries=int(z.shape[1]*0),
                MDE_NW=100*MDE_FACTOR*se/base,MDE_Block5=100*MDE_FACTOR*draw.std(ddof=1)/base,
                LevelVsPM=100*(1-z.L.mean()/z.P.mean()))


def main():
    frame,panels=get_panel()
    assert len(panels)==16
    outputs={}
    for name,w,wide in [('Main',None,False),('Rolling30',30,False),('WideLevel',None,True)]:
        outputs[name]=pd.concat([controls(c,*data,w,wide) for c,data in panels.items()],ignore_index=True)
    evals={k:v[v.Eval] for k,v in outputs.items()}
    evals['WarExcluded']=wartime(evals['Main'])
    estimates=[]
    for name,g in evals.items():
        result=power(g,name)
        result.update(Countries=g.Country.nunique(),CountryYears=len(g),First=int(g.Year.min()),Last=int(g.Year.max()))
        estimates.append(result)
    roster=frame.merge(evals['Main'].groupby('Country').Year.agg(OOSFirst='min',OOSLast='max',OOSYears='size'),
                       left_on='Country',right_index=True,how='left')
    roster.to_csv(OUT/'Country_Eligibility_Before_Run.csv',index=False)
    pd.DataFrame(estimates).to_csv(OUT/'Power_Before_Models.csv',index=False)
    pd.concat([v.assign(Sample=k) for k,v in outputs.items()]).to_csv(OUT/'Level_Paths.csv',index=False)
    protocol=dict(FrozenUTC=datetime.now(timezone.utc).isoformat(),
       Source=dict(Version='Release 6 (2022)',DownloadDateEuropeZurich='2026-11-13',Workbook='JSTdatasetR6.xlsx',
                   URL='https://www.macrohistory.net/app/download/9834512569/JSTdatasetR6.xlsx?t=1763503850',
                   SourcePage='https://www.macrohistory.net/database/',SHA256=digest(BOOK),
                   Sheet='Sheet1',RawYears=[1870,2020],RawCountries=18),
       PriorUse='No JST/Macrohistory modeling or data files found in RESEARCH_RUNBOOK.md, prior handoffs, tracked research code and output metadata before this download. The same markets and some calendar periods overlap prior data; this is a new database and annual design.',
       Data='Return=100*(eq_tr-bill_rate); DY=100*eq_dp; Bill=100*bill_rate; Term=ltrate-100*bill_rate (ltrate is already percent); Inflation=100*(cpi_t/cpi_t-1-1). Keep raw noninterpolated columns. Indicators are dated t; public final-vintage data do not verify publication-date revisions.',
       CountryRule='Longest complete run at least 40 calendar years. Keep all complete rows of eligible countries across spells; form adjacent pairs only if both years are complete, no bridging one-year labels over gaps. Windows use most recent eligible pairs, with OOS at n=20 or rolling n=30. Country roster and all spells in Country_Eligibility_Before_Run.csv.',
       EligibleCountries=list(panels),PowerBeforeModels=estimates,
       Power='Proxy from calendar mean of squared PM errors minus squared L* errors, with denominator mean L* loss, common country/year resampling, Bartlett NW4 and circular block5, B=9999, seed 202611135, one-sided alpha .05 and power .80. Predictor repetition has no effect on common controls. This is a prespecified proxy, not LT loss variance. Also report model-path MDE after the run as a separate diagnostic.',
       Model='One univariate fit per country/predictor. Raw rate/return units are percentage points for reporting; regressions use decimals for yields/rates/inflation and return, matching the raw-unit US protocol. Eq.7 penalizes raw intercept and slope, free only slope. lambda=n*m with m=[0,.25,.5,1,2,4], cutoff multiples [0.5,1,1.345,2,3,5,inf] of OLS MAD/.674489750196. Main Huber and HuberRidge fix 1.345, tuning cutoff is separate. Ridge and HuberRidge tune lambda.',
       Chronology='Candidate forecasts start at 10 training pairs to seed validation. Validation considers only previous issued forecasts with target already observed and origin within last 10 calendar years. If fewer than 10, defaults w=1, s=0, lambda=n, Huber cutoff=1.345; OLS and unpenalized Huber have zero lambda. Applies at inception and after gaps without excluding rows. Base ties largest cutoff then largest penalty, L largest w, LT smallest s, using 1e-10*max(1,min MSPE) in pp squared.',
       LevelGrid=PRIMARY.tolist(),WideGrid=WIDE.tolist(),TimingGrid=PRIMARY.tolist(),
       Windows='Expanding main; rolling last 30 eligible pairs as sensitivity. PM and L* use matching fit window.',
       War='Score exclusion only, based on target year 1914–18, 1939–45 or DEU 1923. Historical data remain in the information set. No gap-closing in inference, missing calendar years have zero bootstrap weight.',
       Pool='Equal mean of active countries and four predictor losses per year, then equal years. LT main averages six model families before testing, excluding PM and L as separate baselines. Country counts vary; bootstrap all countries together. CER per country/predictor path, averaged equally, using past-ten-calendar-year simple excess variance with available raw return observations (ddof1), fixed γ=3 and [0,1.5], annual pp.',
       H1='On the six primary model families including OLS and Huber, among families with strictly positive R² vs PM, pass if >=2/3 have LevelR2/R2>=.5; report zero denominator explicitly if needed.',
       H2='Pass only if positive pooled LT LA-R² with both block and NW two-sided 95% lower>0. If intervals cross zero and max of prespecified NW and block5 proxy MDE<=.5, apply user sufficient-power label while distinguishing proxy limitation. Otherwise inconclusive under prespecified criterion. HLN one-sided e_L*(e_L−e_m) score with NW4.',
       H3='Primary HuberRidge Free vs matched-lambda Ridge; additional Huber vs OLS and HuberRidge Eq7 vs matched Eq7 Ridge. A is one Newton step on frozen-slope ridge residuals, fixed c, and denominator unclipped fraction; for Eq7 include raw intercept penalty in both score and derivative. Compare actual level at mean X to A over country/predictor windows. Tail sign from centered ridge residuals for free policies (already centered), compare only abs(actual)>1e-8 pp; zeros in tail count as no match. Exact frozen-slope root and actual fitted tail identity recorded separately. Pass primary if slope [0.8,1.2], R²>=.8 and sign>=.8.',
       Sensitivities=['WarExcluded','Rolling30','WideLevel','TunedCutoff'],
       ManuscriptSHA256=digest(ROOT/'publication_working/main.tex'))
    with (OUT/'PROTOCOL_BEFORE_RUN.json').open('x') as f:
        json.dump(protocol,f,indent=2,ensure_ascii=False)
    print(pd.DataFrame(estimates).to_string(index=False))


if __name__=='__main__':
    main()
