"""Replay original Hao–Wang protocol with an archived public workbook."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import check_hao_wang_goyal_replication as base
from check_hao_wang_level_controls import fit_predictor

OUT = base.ROOT/'outputs/hao_wang_archival_20261113'

def main():
    base.SOURCE = OUT/'PredictorData2017.xlsx'
    digest = hashlib.sha256(base.SOURCE.read_bytes()).hexdigest()
    assert digest=='0331d045c1f0b92c64d7f5a99173db90caf6cc9024b18bdd5e020fff2aaf1f49'
    data = base.predictors().loc[:'2017-12']
    assert data.index.equals(pd.period_range('1927-01','2017-12',freq='M'))
    assert np.isfinite(data.to_numpy()).all()
    dates,y = data.index.astype(str).tolist(),data.RET.to_numpy()
    pred = base.P['PredictorOrder']
    with ProcessPoolExecutor(max_workers=5) as pool:
        eq = list(pool.map(base.forecast,[(p,'Raw',dates,data[p].to_numpy(),y) for p in pred]))
        fr = list(pool.map(fit_predictor,[(p,dates,data[p].to_numpy(),y) for p in pred]))
    all_rows, verdict = [], {}
    for label, group in [('Eq7',eq),('Free',fr)]:
        d = pd.DataFrame([r for result in group for r in result[0]])
        assert len(d)==852*12 and d.Origin.eq(d.ValidationLast).all()
        t = base.r2_table(d,'Raw1947_2017')
        t['Policy'] = label
        all_rows.append(t)
        avg = t.groupby('Model').R2OoS.mean()
        hit = (np.sign(t.R2OoS)==np.sign(t.PublishedR2)).groupby(t.Model).sum()
        verdict[label] = dict(Passed=bool(abs(avg.HuberRidge-.55)<=.3 and hit.HuberRidge>=7),
                              MeanR2=avg.to_dict(),Signs=hit.to_dict(),MaxScore=max(r[1] for r in group))
    pd.concat(all_rows).to_csv(OUT/'Table2_Comparison.csv',index=False)
    (OUT/'Gate.json').write_text(json.dumps(verdict,indent=2))
    print(json.dumps(verdict,indent=2))

if __name__=='__main__':
    main()
