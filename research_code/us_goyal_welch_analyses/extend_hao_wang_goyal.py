"""Run only the two secondary comparisons after the frozen raw Table 2 gate."""
import json
from check_hao_wang_goyal_replication import OUT, predictors, r2_table, run, verify_files


def main():
    verify_files()
    assert json.loads((OUT/'REPLICATION_GATE.json').read_text())['Passed']
    data=predictors()
    last=str(data.index[-1])
    for mode,end,sample in [('Standardized','2017-12','Standardized1947_2017'),('Raw',last,'RawPost2017')]:
        forecast,gradient,iterations=run(mode,end)
        if sample=='RawPost2017':
            forecast=forecast[forecast.Date.gt('2017-12')].copy()
        metrics=r2_table(forecast,sample)
        assert len(metrics)==48
        metrics.to_csv(OUT/f'{sample}_Performance.csv',index=False)
        print(sample,forecast.Date.min(),forecast.Date.max(),'max gradient',gradient,flush=True)
    verify_files()


if __name__=='__main__':
    main()
