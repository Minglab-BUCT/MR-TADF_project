# MR-TADF research methods

These Jupyter notebooks document the core calculations used to model the emission properties of multi-resonance thermally activated delayed fluorescence (MR-TADF) molecules and to generate and screen new candidates. They are a methods companion for the study. Selected cells expect data frames, model objects, or helper definitions supplied separately.

## Notebook guide

| Notebook | Study method |
| --- | --- |
| [01 · Low-cost PL-peak](01_PL_peak_low_cost.ipynb) | Structure-based features, LightGBM feature ranking and regression, random holdout, paired MAE bootstrap, and SHAP. |
| [02 · Augmented PL-peak](02_PL_peak_augmented.ipynb) | Structural, solvent and electronic predictors, LightGBM regression, holdout evaluation, and SHAP. |
| [03 · Low-cost PLQY](03_PLQY_low_cost.ipynb) | Low-cost descriptors and Morgan fingerprints, fold-specific feature selection, and random-forest classification of PLQY ≥ 80%. |
| [04 · Augmented PLQY](04_PLQY_augmented.ipynb) | Structure and physical feature comparisons, scaffold-grouped evaluation, full-data random forest, and positive-class SHAP. |
| [05 · Low-cost FWHM](05_FWHM_low_cost.ipynb) | Low-cost features, scaffold-grouped evaluation and random-forest classification of FWHM ≤ 30 nm. |
| [06 · Augmented FWHM](06_FWHM_augmented.ipynb) | Structural, physical and combined features, scaffold-grouped evaluation, and the final combined random forest. |
| [07 · Low-cost PL-peak cross-validation](07_PL_peak_low_cost_cross_validation.ipynb) | Shuffled five-fold evaluation, fold-specific feature ranking, out-of-fold prediction and full-data refit. |
| [08 · Augmented PL-peak cross-validation](08_PL_peak_augmented_cross_validation.ipynb) | Shuffled five-fold evaluation and full-data refit with augmented predictors. |
| [09 · External validation](09_external_validation.ipynb) | Align predictors to six fitted models and evaluate them on the external molecules. |
| [10 · Scaffold-constrained generation](10_scaffold_constrained_generation.ipynb) | Assign A/B scaffolds, learn fragment attachment patterns, and generate valid, unique molecules. |
| [11 · Structural filtering and screening](11_structural_filtering_and_screening.ipynb) | Filter the generated structures, predict properties with three low-cost estimators, and rank candidates. |

Notebooks 01–06 describe model construction and evaluation. Notebooks 07–08 reuse identical feature helpers named in their corresponding PL-peak notebooks and provide the separate random five-fold protocol. The PLQY and FWHM studies instead use Murcko scaffold groups for their grouped five-fold evaluation. External validation uses all six fitted models. Property screening takes the candidate table from notebook 10 and the fitted low-cost models corresponding to notebooks 01, 03 and 05.

## Parameters and inputs

The notebooks record the original candidate estimators, feature-selection settings, fixed hyperparameters, random seeds, split rules and threshold boundaries. The supplied scripts use fixed estimator settings and model or feature-set comparisons. They contain no standalone hyperparameter search routine.

The source project uses `tadf_dataset.xlsx` for training and cross-validation, `core-structurexlsx.xlsx` for core and fragment definitions, and `test molecules.xlsx` for external validation. Provide these as data frames under the names given in each notebook. For inference, provide the fitted models with their stored feature order and available motif metadata.

The historical 50,000-candidate library used a separate 390-row generation source. The current project's 393-row training workbook is a different input. To reproduce structural filtering on the historical library, supply `generated_candidates_50000.csv` to notebook 11.

## Software and scope

The methods use Python 3, NumPy, pandas, RDKit, scikit-learn, LightGBM and SHAP. SHAP summary plots use Matplotlib. Synthetic accessibility scoring uses RDKit Contrib SA_Score and its fragment-score data. Preparing workbook inputs or loading trusted serialized estimators separately may require openpyxl or joblib.

This folder contains the notebooks and this guide. It excludes the original Python scripts, workbook and candidate files, serialized models, and saved figures and results. The cells omit command-line parsing, path discovery, model-loading wrappers, routine file export, logging and plot styling. Inputs ordinarily provided through those wrappers are identified in the relevant notebook. Computational branches that affect molecule eligibility, features, fitting, predictions or ranking are retained.

In the original augmented PL-peak scripts, the SHAP sampling branch references an undefined `RANDOM_STATE` when the explanation matrix has more than 300 rows. The notebooks document that dependency and preserve the source branch. This issue is downstream of the holdout and cross-validation metrics.
