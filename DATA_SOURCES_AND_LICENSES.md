# Data sources and licenses

No data files are stored in this repository. Public data must be downloaded from the original providers. Licensed data cannot be redistributed.

## Public data

| Data | Used for | Source | SHA-256 of the file used |
|---|---|---|---|
| Goyal-Welch monthly predictors, 2017 vintage (`PredictorData2017.xlsx`) | Replication of Hao and Wang (2023), decomposition, level controls | [Research mirror](https://raw.githubusercontent.com/yniu87/EquityPremium/master/PredictorData2017.xlsx) | `0331d045c1f0b92c64d7f5a99173db90caf6cc9024b18bdd5e020fff2aaf1f49` |
| Goyal-Welch monthly predictors, 2025 vintage (`PredictorData2025.xlsx`) | Same analyses on the current vintage | [Amit Goyal's public workbook](https://docs.google.com/spreadsheets/d/1qwpl2R_DNujpU5YUkk8lacP1tTeMb9iJ/export?format=xlsx) | `8d210b779442a5a9206702060aac67c1de4283186c0f167ebdb4488d149be872` |
| Goyal-Welch-Zafirov (2024) predictors | Level-timing split on newer predictors | Amit Goyal's website | `be74347c37d387fcdeeaf1f24a1332a6382f47943dd331906a5f9de0a30fe480` |
| Jordà-Schularick-Taylor Macrohistory Database, Release 6 (`JSTdatasetR6.xlsx`) | 16-country annual analyses of equity, housing and bond returns | [macrohistory.net](https://www.macrohistory.net/database/) | `c1bb91fe56ea50d4f27af5c0fc897d481e89ae38ce41eaecab62134c9354981d` |

The 2017 workbook is a third-party mirror. The exact input vintage used by Hao and Wang (2023) has not been confirmed.

Please cite the original providers when using these data: Welch and Goyal (2008); Goyal, Welch and Zafirov (2024); Jordà, Knoll, Kuvshinov, Schularick and Taylor (2019).

## Licensed data (not shared)

The five-market analyses (United Kingdom, Japan, Germany, France, United States, 1985-2024) use equity index data from Refinitiv Datastream. These data are licensed and are not included. The code for these analyses is included so that the method can be checked, but it will not run without the licensed files.
