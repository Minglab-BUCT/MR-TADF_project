# Fitted MR-TADF models

The six saved models predict PL-peak wavelength, classify high photoluminescence quantum yield (PLQY ≥ 80%), or classify narrow emission bandwidth (FWHM ≤ 30 nm).

| Task | Feature set | Estimator | Model file | Method notebook |
| --- | --- | --- | --- | --- |
| PL-peak regression | Low-cost | LightGBM regressor | `final_pl_peak_lowcost.pkl` | [01](../code/01_PL_peak_low_cost.ipynb) |
| PL-peak regression | Augmented | LightGBM regressor | `final_pl_peak_expensive.pkl` | [02](../code/02_PL_peak_augmented.ipynb) |
| PLQY classification | Low-cost | Random forest classifier | `final_plqy_rf_lowcost.pkl` | [03](../code/03_PLQY_low_cost.ipynb) |
| PLQY classification | Augmented | Random forest classifier | `final_plqy_rf_expensive.pkl` | [04](../code/04_PLQY_augmented.ipynb) |
| FWHM classification | Low-cost | Random forest classifier | `final_fwhm_rf_lowcost.pkl` | [05](../code/05_FWHM_low_cost.ipynb) |
| FWHM classification | Augmented | Random forest classifier | `final_fwhm_rf_expensive.pkl` | [06](../code/06_FWHM_augmented.ipynb) |

[External validation](../code/09_external_validation.ipynb) uses all six models. [Property screening](../code/11_structural_filtering_and_screening.ipynb) uses the three low-cost models. Both workflows align the input predictors to the feature order stored with each estimator. Load pickle files only from trusted sources and use the versions recorded in [requirements.txt](../requirements.txt).

The repository's `.gitignore` excludes untracked `.pkl` files.
