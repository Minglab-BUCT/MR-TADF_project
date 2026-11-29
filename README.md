# MR-TADF machine learning and scaffold-based generation

This repository presents the research methods for predicting emission properties of multi-resonance thermally activated delayed fluorescence (MR-TADF) molecules and generating and screening candidate structures. The Jupyter notebooks document core calculations and identify the data frames, fitted estimators, and helper definitions needed by individual cells.

## Research notebooks

Start with the [notebook guide](code/README.md). It maps each of the 11 notebooks to the corresponding study method and explains how the modules connect.

| Notebooks | Methods |
| --- | --- |
| 01–06 | Low-cost and augmented models for PL-peak, PLQY, and FWHM |
| 07–08 | Low-cost and augmented PL-peak random five-fold cross-validation |
| 09 | External validation of the six fitted models |
| 10 | Scaffold-constrained molecular generation |
| 11 | Structural filtering and multi-objective property screening |

## Repository contents

| Directory | Contents |
| --- | --- |
| [`code/`](code/README.md) | Eleven Jupyter notebooks and the methods guide |
| [`data/`](data/README.md) | Training and external-validation workbooks, core and fragment definitions, and learned substitution patterns |
| `models/` | Six local fitted model files for external validation and screening |
| `reference results/` | Archived substitution patterns, 50,000 generated candidates, 10,681 structurally filtered candidates, and 1,972 property-screened candidates |

The current `.gitignore` excludes `.pkl` files, including local copies in `models/`.

## Software

[requirements.txt](requirements.txt) records the dependency versions used with Python 3.10.18. The notebooks use NumPy, pandas, RDKit, scikit-learn, LightGBM, and SHAP. Synthetic accessibility scoring uses RDKit Contrib SA_Score.
