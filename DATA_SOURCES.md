# Data sources and local staging

Original datasets remain with their providers. No raw archive, copied native power trace, full MES export or pickle containing sampled energy histories is included. Obtain authorization where required; original licensing and access terms govern reuse. Place the inputs at the repository root using the filenames below. The archive layouts must match the original study. Do not commit these files.

| Role | Source | Local filename |
|---|---|---|
| Development, 500 Hz | [Brillinger et al., Mendeley V2](https://doi.org/10.17632/gtvvwmz7r7.2) | `CNC Machining Data Repository - Geometry, NC Code & High-Frequency Energy Consumption Data for Aluminum and Plastic Machining.zip` (original nested archive) |
| Development, five-axis | [Zenodo v1.0.1](https://doi.org/10.5281/zenodo.15735480) | `data_v1_0_1.csv` |
| Development, Purdue | [Original Kaggle](https://doi.org/10.34740/kaggle/ds/8392825); [subset used](https://github.com/Guldek1987/bayesian-milling-monitoring-hbaf) | `bayesian-milling-monitoring-hbaf-main.zip` |
| Supplemental proxy | [Michigan SMART Lab on Kaggle](https://www.kaggle.com/datasets/shasun/tool-wear-detection-in-cnc-mill) | `archive.zip` containing train.csv and experiment CSVs at ZIP root |
| Reserved Graz | [HF-dataset from Edge Device V1](https://doi.org/10.17632/w35nf2fw5m.1) | `w35nf2fw5m-1.zip` |
| Reserved CMX600V | [Wächter and Uzunov, TUdatalib](https://doi.org/10.48328/tudatalib-2255) | `ts_load_profile_CMX600V.txt` and `MES_Export_timestamps_CMX600V.txt` |

TUdatalib files may require permission; the package does not bypass access restrictions. The DMU50 profile is not used. Two Spanish classification datasets were excluded due to lack of temporal structure. Michigan is a signal proxy with quality warnings, not calibrated energy evidence. Graz excludes one overlapping record.

Archived CSVs report derived experimental metrics, endpoint indices and acquisition records; the exported figures include published-style plots from the sampled source. Confirm that the relevant source terms permit public distribution of these derived outputs before publishing. No blanket third-party license is assigned by this repository.
