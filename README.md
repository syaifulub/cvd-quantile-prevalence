# Means or quantiles? Feature representations for learning group-level disease prevalence from aggregated data

Code and derived data for the paper

> Anam S., Jamalludin A.H., Zarkasi A., Dani A.T.R., Bukhori H.A., Mahanani D.M.
> *Means or Quantiles? Feature Representations for Learning Group-Level Disease Prevalence from Aggregated Data.*

The notebooks and scripts reproduce **every table, figure, and number** in the paper and its Supplementary
Information from the raw data files.

## Repository structure
```
notebooks/CVD_group_prevalence.ipynb   main analysis (Jupyter)
notebooks/cvd_group_prevalence.py      same code as a plain script (percent-format cells)
notebooks/Semisynthetic_ZAlizadehSani.ipynb  semi-synthetic simulation calibrated to Z-Alizadeh Sani (5 scenarios)
notebooks/NHANES_external_validation.ipynb    downloads NHANES 2011-2018, builds the dataset, runs the external validation
notebooks/nhanes_sensitivity.py             NHANES sensitivity analyses: survey-design weights and multiple imputation (Table S14)
notebooks/shape_diagnostics.py              shape and quartile-novelty diagnostics across the three settings (Fig. 3, Table S13)
notebooks/build_nhanes_2005_2010.py         builds NHANES 2005-2010 (cycles D-F) as a third, temporally independent dataset for testing the novelty diagnostic
notebooks/timing.py                         computational cost of representations and learners (Table S16)
data/NHANES_CVD_2011_2018.csv               participant-level NHANES dataset built by the notebook (public-domain source)
data/group_level_dataset.csv           derived 177-stratum dataset (all representations)
data/README.md                         data source and column dictionary
outputs/                               results of the reference run (tables, figures, key_numbers.json)
requirements.txt                       pinned package versions of the reference run
```

## How to run
```bash
pip install -r requirements.txt
# download the Kaggle file (see data/README.md) to the repository root
jupyter nbconvert --to notebook --execute notebooks/CVD_group_prevalence.ipynb
# or: python notebooks/cvd_group_prevalence.py
```
Runtime of the reference run: about 30 minutes on a single CPU core (Python 3.12). All
intermediate results are cached in `outputs/cache/`; delete that folder after changing the configuration.

## Notebook parts and the paper
| Part | Content | Paper |
|---|---|---|
| 1–2 | configuration, filtering, stratification, noise floor | Methods: data, filtering, groups, noise floor |
| 3 | 8 representations, 7 learners with fixed settings | Methods: representation, learners |
| 4 | repeated 5-fold CV (R = 10), individual-level references | Methods: validation protocol, references |
| 5–6 | result tables, statistical tests, recovery ratio, group-size tertiles, figures | Results: representation comparison, recovery, weighted accuracy; Tables S1–S3, S7 |
| 7, 7b | block permutation importance, out-of-fold Shapley values | Results: Shapley analysis; Fig. 2; Table S5; Fig. S1 |
| 8 | sensitivity analyses | Results: robustness; Table S6; Fig. S2 |
| 8b | Fay–Herriot small-area baseline | Results: Fay–Herriot; Table S10 |
| 8c | transfer to unseen subpopulations (leave-one-level-out) | Results: robustness; Table S4 |
| 8d | boundary conditions: Median/IQR summaries, strict plausibility filter | Results: why quantiles help |
| 9 | Random Forest tuning landscape (justification for fixed settings) | Results: robustness; Fig. S3 |
| 10 | `key_numbers.json` with all numbers quoted in the text | — |
| separate notebook | semi-synthetic simulation (5 scenarios × 10 data sets) | Results: semi-synthetic; Fig. S8; Table S8 |
| separate notebook | NHANES 2011–2018 external validation | Results: NHANES; Fig. S9; Table S9 |
| `nhanes_sensitivity.py` | survey-design weights; multiple imputation (M = 5) | Results: NHANES sensitivity; Table S14 |
| `shape_diagnostics.py` | quartile novelty and shape indices; link to quartile advantage | Results: when do quartiles add information; Fig. 3; Table S13 |
| — | synthesis of representation ranks across settings | Results: synthesis; Fig. 4 |

## Semi-synthetic simulation
Download `z+alizadeh+sani.zip` from the UCI Machine Learning Repository (dataset 412, CC BY 4.0,
https://doi.org/10.24432/C5Q31T), extract `Z-Alizadeh sani dataset.xlsx`, save it as `z_alizadeh_sani.xlsx`
next to `notebooks/Semisynthetic_ZAlizadehSani.ipynb`, and run the notebook (about 15 minutes on one CPU core).
Results of the reference run are in `outputs/semisynthetic/`.

## Reproducibility notes
* Outer partitions use seeds 1001–1010; learner, Shapley, and random-feature seeds are fixed in the code.
* Shapley values are computed with a built-in permutation-sampling estimator (no `shap` dependency).
* Numbers may differ in the last digit across library versions; use `requirements.txt` for exact reproduction.

## License
Code: MIT License (see `LICENSE`). Derived data: CC BY 4.0. The raw Kaggle data are subject to the
terms of their original source and are not redistributed here.

## Availability
The code is released only through this GitHub repository: https://github.com/syaifulub/cvd-quantile-prevalence

## Citation
See `CITATION.cff`. Please cite the paper when using the code or the derived data.
