# Data

This folder holds the data files used in the paper *Means or Quantiles? Feature Representations for Learning
Group-Level Disease Prevalence from Aggregated Data*. Three sources are used; their availability differs.

| File | Source | Level | Included |
|---|---|---|---|
| `cardio_train.csv` | Kaggle Cardiovascular Disease dataset | individual | no (download, see below) |
| `group_level_dataset.csv` | derived from the Kaggle data | 177 strata | yes |
| `NHANES_CVD_2011_2018.csv` | NHANES 2011–2018 public-use files (CDC/NCHS) | individual | yes (subset of public-use variables) |
| `notebooks/z_alizadeh_sani.xlsx` | UCI Machine Learning Repository | individual | no (download, see below) |

## 1. Kaggle Cardiovascular Disease dataset

### Raw data (not redistributed)
The individual-level data are the public *Cardiovascular Disease dataset* on Kaggle
(Ulianova, 2019): https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset

Download `cardio_train.csv` (70,000 records, 12 attributes plus `id`; the file is `;`-separated)
and save it as `cardiovascular_disease_dataset_1.csv` in the repository root or set `DATA_PATH`
in the notebook. The notebook detects the separator automatically and drops the `id` column.

### Derived group-level dataset (included)
`group_level_dataset.csv` contains the 177 population strata used in the paper:

| Column(s) | Meaning |
|---|---|
| `gid` | stratum identifier |
| `gender, age_bin, smoke, active, gluc` | stratifying variables (age_bin = midpoint of the 2-year bin, years) |
| `n_g` | number of individuals in the stratum |
| `y` | observed CVD prevalence |
| `<attribute>__mean`, `__sd`, `__skew` | within-stratum mean, SD, skewness |
| `<attribute>__q25`, `__q50`, `__q75` | within-stratum quartiles |
| `cholesterol__p2`, `cholesterol__p3`, `alco__p1` | within-stratum category proportions |
| `kme__000` ... `kme__099` | kernel mean embedding (random Fourier features, seed 0) |

Attributes: `age_y` (years), `height` (cm), `weight` (kg), `bmi` (kg/m^2), `ap_hi`, `ap_lo` (mmHg).

## 2. NHANES 2011–2018 (external validation)

`NHANES_CVD_2011_2018.csv` contains 22,497 adults aged 20–80 years from the four NHANES cycles
2011–2012, 2013–2014, 2015–2016, and 2017–2018. It is a subset of variables from the NHANES
**public-use** files released by the US National Center for Health Statistics (NCHS),
https://wwwn.cdc.gov/nchs/nhanes/. No restricted-use (Research Data Center) data are included.
The file is rebuilt from the original CDC files by `notebooks/NHANES_external_validation.ipynb`;
it is provided only for convenience and reproducibility.

| Column | NHANES source | Meaning |
|---|---|---|
| `cycle` | – | survey cycle |
| `SEQN` | DEMO | public-use respondent sequence number (anonymous) |
| `Age` | RIDAGEYR | age in years (top-coded at 80 by NCHS) |
| `Sex` | RIAGENDR | 1 = male, 2 = female |
| `RaceEthnicity` | RIDRETH3 | NHANES race/Hispanic origin code |
| `IncomePovertyRatio` | INDFMPIR | family income to poverty ratio |
| `SBP`, `DBP` | BPXSY1–4, BPXDI1–4 | mean of available systolic / diastolic readings (mmHg); diastolic 0 treated as missing |
| `BMI`, `Waist`, `Height`, `Weight` | BMX | body measures (kg/m², cm, cm, kg) |
| `HbA1c` | GHB (LBXGH) | glycohemoglobin (%) |
| `TotalChol`, `HDL` | TCHOL (LBXTC), HDL (LBDHDD) | total and HDL cholesterol (mg/dL) |
| `SmokingStatus` | SMQ020, SMQ040 | 0 = never, 1 = former, 2 = current smoker |
| `Diabetes` | DIQ010 | 1 = told by a doctor (borderline coded 0) |
| `HTN_selfreport` | BPQ020 | 1 = ever told of high blood pressure |
| `BPmeds` | BPQ050A | 1 = currently taking antihypertensive medication |
| `CVD` | MCQ160C, MCQ160E, MCQ160F | 1 = ever told of coronary heart disease, heart attack, or stroke (outcome) |
| `WTMEC2YR`, `SDMVPSU`, `SDMVSTRA` | DEMO | examination weight, masked PSU and stratum (survey design) |

The analysis applies plausibility limits and complete-case selection in the notebook, which gives
161 strata with 15,975 adults (sex × 5-year age band × race/ethnicity × current smoking, n ≥ 30).

### Terms of use (NCHS Data User Agreement)

NHANES public-use data are released by NCHS for public use. Anyone using `NHANES_CVD_2011_2018.csv`
must comply with the NCHS Data User Agreement, https://www.cdc.gov/nchs/data_access/restrictions.htm:

1. use the data for statistical reporting and analysis only;
2. make no attempt to learn the identity of any person in the data;
3. do not link the data with individually identifiable data from other NCHS or non-NCHS datasets;
4. do not assess the disclosure methods used to protect individuals or research re-identification methods.

Please cite the original source:

> Centers for Disease Control and Prevention, National Center for Health Statistics. National Health and
> Nutrition Examination Survey Data, 2011–2018. Hyattsville, MD: U.S. Department of Health and Human Services.
> https://wwwn.cdc.gov/nchs/nhanes/

The MIT licence of this repository applies to the code only; it does not change the terms above.

## 3. Z-Alizadeh Sani dataset (semi-synthetic simulation)

The simulation is calibrated to the Z-Alizadeh Sani dataset (303 patients), available from the UCI Machine
Learning Repository under a CC BY 4.0 licence: https://doi.org/10.24432/C5Q31T. Download the Excel file and save
it as `notebooks/z_alizadeh_sani.xlsx` (the simulation and diagnostic scripts read it from there when run inside `notebooks/`). It is not redistributed here.
