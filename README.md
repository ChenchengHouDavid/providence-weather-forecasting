# Next-day weather forecasting in Providence

**Chencheng Hou · Brown University · DATA 1030 · Fall 2026**

[Final presentation](report/Final_Presentation.pdf) · [Regression notebook](src/regression_experiments/poly_lasso/Poly_Lasso_Regression.ipynb) · [Experiment design](report/documentation/regression_experiments.md) · [Midterm report](report/Midterm_Report.pdf)

How much weather history helps predict tomorrow’s temperature? In this Brown University team project, I compared different ways to represent recent weather and seasonality, then studied how a sparse nonlinear model made its predictions. The team also estimated the probability of precipitation near campus.

**The seven-day polynomial Lasso reduced test RMSE by 19.2%** compared with a linear model using seven days of temperature alone. Across 1,387 test dates, the error fell from 3.04°C to 2.45°C. The largest errors came in winter.

> **Repository history** · I reorganized the [original DATA 1030 team repository](https://github.com/weijiawang2003/DATA-1030-Project) into this portfolio edition. Its Git history starts with the import, so the small number of recent commits reflects the reorganization. The original repository records the development timeline and individual contributions.

## My contribution

I focused on the temperature regression experiments, interpretation of the polynomial Lasso model, and organization of the final submission. I built on the team’s seven-day benchmark and previously selected regularization setting.

| Research question | What I implemented | Evidence |
| --- | --- | --- |
| How much history helps? | Compared recent weather windows, calendar features and prior-year observations across 11 weather models using chronological validation. | [Lookback study](src/regression_experiments/01_lag_days.ipynb) · [Input combinations](src/regression_experiments/02_calendar_and_history.ipynb) · [Model-specific windows](src/regression_experiments/03_model_specific_lookback.ipynb) |
| Can nonlinear effects be modeled with few terms? | Used Python, pandas, NumPy and scikit-learn to construct lagged predictors, standardize features and fit a degree-two Lasso. Checked whether excluded terms met the solver’s optimality conditions. | [Python analysis](src/regression_experiments/poly_lasso/analysis.py) · [72 retained terms](results/poly_lasso/retained_terms.csv) |
| Which inputs matter, and when does the model struggle? | Grouped correlated predictors for permutation tests, computed SHAP contributions for individual dates and compared residuals by season. | [Grouped importance](figures/poly_lasso/07_permutation_weather_field.png) · [SHAP analysis](figures/poly_lasso/08_global_shap.png) · [Largest errors](results/poly_lasso/largest_test_errors.csv) |
| Does the workflow transfer to a different data source? | Applied the same design to a separate 92-day Open-Meteo Forecast API sample, preserving the response and retuning on development folds. | [Forecast experiment](src/regression_experiments/forecast_poly_lasso/Poly_Lasso_Forecast_API.ipynb) · [Limitations](report/documentation/forecast_poly_lasso.md) |

## Results and interpretation

The historical study used 6,941 daily ERA5 records at the grid point near Brown University. Seven lag days left 6,934 target dates. The first 5,547 formed the development set, with five expanding validation folds. The final 1,387 dates ran from March 17, 2021 through January 1, 2025.

| Next-day mean temperature | Test RMSE (°C) ↓ | Test MAE (°C) ↓ | Test R² ↑ |
| --- | ---: | ---: | ---: |
| Yesterday’s temperature | 3.315 | 2.455 | 0.855 |
| Seven-day temperature-only linear model | 3.035 | 2.295 | 0.879 |
| **Seven-day polynomial Lasso** | **2.453** | **1.887** | **0.921** |

![Held-out temperature errors compared with two baselines](figures/poly_lasso/02_test_baselines.png)

- **Feature selection.** Lasso retained 72 of 9,044 candidate terms. The model used more weather variables than the linear baseline, so the improvement cannot be attributed to nonlinear terms alone.
- **Seasonal error.** Winter RMSE reached 3.13°C compared with 1.88°C in summer. The [seasonal breakdown](results/poly_lasso/errors_by_season.csv) shows where the overall score understates uncertainty.
- **Window choice.** In a separate validation comparison, model-specific windows improved on a fixed 28-day window for 10 of 11 weather models. Adding calendar features helped seven models, while adding prior-year weather helped only one. A neural network using two days plus calendar features achieved the lowest validation RMSE in that comparison.

The team had already examined the historical test period. These are retrospective benchmark results. The separate Forecast API study uses modeled targets over a short period and cannot establish year-round accuracy against independent observations.

## Verify the results

Run the following from the repository root with Python 3. The [verification script](tools/check_results.py) uses the standard library to recompute test metrics and seasonal errors from the [saved predictions](results/poly_lasso/predictions.csv), check them against the [score table](results/poly_lasso/metrics.csv), and count nonzero coefficients. No model training or API access is required.

```bash
python tools/check_results.py
```

## Explore the full team project

The source folders preserve the course submission layout so notebook paths remain usable. The [additional SVR notebook](src/notebooks/regression/SVR_Permutation_Importance.ipynb) preserves the permutation analysis from a separate development branch alongside the submitted version.

From the repository root:

```bash
conda env create -f environment.yml
conda activate weather1030
jupyter lab
```

Open a notebook from the table below. The historical inputs, predictions, and scores are included. The five-seed classifier notebook reproduces its summary and ROC figure from saved probabilities. Set `refit = True` there to train all eight models again.

| Analysis | Start here | Saved output |
| --- | --- | --- |
| Historical data and EDA | [Collection and plots](src/eda/report.py) | [Daily data](data/processed/BROWN-2006-2025.csv) · [EDA figures](figures/EDA/) |
| Choosing the lookback window | [Autoregression, 1–14 days](src/notebooks/shared/autoregression.ipynb) | [Validation scores](results/autoregression/) |
| Precipitation model selection | [Validation comparison](src/notebooks/shared/classifier_validation.ipynb) | [Validation figures](figures/validation/) |
| Ridge logistic regression | [Tuning, test results and SHAP](src/notebooks/classification/ridge.ipynb) | [Results](results/ridge/) · [Figures](figures/ridge/) |
| XGBoost classification | [XGBoost analysis](src/notebooks/classification/XGBoost_Classifier.ipynb) · [Classifier comparison](src/notebooks/classification/classifier.ipynb) | [Results](results/xgboost/) · [Figures](figures/xgboost/) |
| Eight classifiers and two baselines | [Five-seed test comparison](src/classifier_comparison/Five_Seed_Classifier_Table.ipynb) | [Scores and predictions](results/classifier_comparison/) · [ROC](figures/classifier_comparison/test_roc.png) |
| Temperature model comparison | [Regression notebook](src/notebooks/regression/updatemain.ipynb) · [Input experiments](report/documentation/regression_experiments.md) | [Validation results](results/regression_experiments/) |
| Polynomial Lasso | [Historical analysis](src/regression_experiments/poly_lasso/Poly_Lasso_Regression.ipynb) · [Forecast API experiment](src/regression_experiments/forecast_poly_lasso/Poly_Lasso_Forecast_API.ipynb) | [Historical results](results/poly_lasso/) · [Forecast results](results/forecast_poly_lasso/) |
| Support vector regression | [Presentation analysis](src/notebooks/regression/SVR_Regressor.ipynb) · [Interpretability notebook](src/notebooks/regression/SVR_Interpretability.ipynb) | [Results](results/svr/) · [Figures](figures/svr/) |

To run the SVR interpretability notebook, install LIME in the project environment with `python -m pip install lime` and open the notebook in Jupyter.

## Data and evaluation

The final models use 6,941 consecutive daily records from January 1, 2006 through January 1, 2025. A wet day has WMO weather code ≥ 51, including drizzle, rain and snow. Seven lag days leave 6,934 target dates. The first 5,547 form the development set. The last 1,387 form the test set, beginning March 17, 2021.

The reference split uses five expanding folds with 924 validation days each. The five-seed classification analysis also uses 365-day validation windows at seed-specific start dates. The individual Ridge presentation uses wind in degrees (133 inputs). The final all-model table uses sine and cosine for Ridge (140 inputs), a fixed probability cutoff of 0.50, and five test scores per model. Its ROC markers show test performance at cutoffs selected on validation. These two Ridge runs have separate result folders.

The midterm [feature-preparation notebook](src/Weather_Project.ipynb) uses the separate 2001–2025 archive and a 63-day history. To run that pipeline from the command line, install it with `python -m pip install -e src/environment --no-deps` and run `python -m weather_project --stage prepare`. The Forecast API experiments use their recorded forecast inputs. The data dictionary documents the historical collections and units.

## Environment and files

The classification results use Python 3.14.6, NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0, XGBoost 3.2.0 and SHAP 0.52.0. See the [pinned packages](src/environment/requirements.txt). The saved Polynomial Lasso fits used Python 3.12.2 and scikit-learn 1.6.1; their [run metadata](results/poly_lasso/run_metadata.json) records the original versions.

`data/` holds raw and processed inputs, `src/` the notebooks and Python code, `figures/` the plots, `results/` the predictions, metrics and fitted models, and `report/` the PDFs and documentation. Historical files are organized by purpose in these same directories. The [file history](report/documentation/file_history.csv) maps their original names to their current locations.

Run `python src/eda/report.py` to plot the included historical CSV. Add `--refresh` to download a fresh copy. Run `python -m unittest discover -s src/tests -v` for the feature-preparation checks.

Weather data from [Open-Meteo](https://open-meteo.com/) and Copernicus ERA5 are provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code is available under the [MIT License](LICENSE).
