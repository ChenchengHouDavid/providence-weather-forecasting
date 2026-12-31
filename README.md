# Next-day weather forecasting in Providence

**Brown University · DATA 1030 · Fall 2026 · Team project**

[Final presentation](report/Final_Presentation.pdf) · [Midterm report](report/Midterm_Report.pdf) · [Data dictionary](report/documentation/data_dictionary.md) · [Model comparisons](#results)

How accurately can a week of weather data predict tomorrow’s mean temperature and the likelihood of precipitation? This study compared machine learning models using 19 years of daily weather records near Brown University in Providence, Rhode Island.

- **Temperature.** A neural network and polynomial Lasso both achieved a root mean squared error (RMSE) of about **2.45°C**, compared with **3.04°C** for a linear model using temperature alone.
- **Precipitation.** XGBoost correctly classified **68.5%** of days with a decision threshold selected on validation data. Repeating the previous day’s wet or dry status achieved **59.6%** accuracy.

## Data and methods

The [historical dataset](data/processed/BROWN-2006-2025.csv) contains 6,941 daily records from January 1, 2006 through January 1, 2025. Open-Meteo supplied ERA5 reanalysis data for the grid point near campus. The regression target was next-day mean temperature. The classification target was a wet day, defined as a WMO weather code of 51 or higher, including drizzle, rain and snow.

1. **Feature engineering.** Python, pandas and NumPy combined lagged temperature, humidity, pressure, wind and precipitation measurements. Separate experiments tested [window length](src/regression_experiments/01_lag_days.ipynb), [calendar and prior-year features](src/regression_experiments/02_calendar_and_history.ipynb), and [model-specific windows](src/regression_experiments/03_model_specific_lookback.ipynb).
2. **Time-series validation.** Seven days of history left 6,934 forecast dates. The first 5,547 supported model development. Expanding training windows kept each validation period later than its training data. The final 1,387 dates, March 17, 2021 through January 1, 2025, formed the test set.
3. **Model comparison.** The study used scikit-learn and XGBoost to compare regularized regression, support vector machines, tree ensembles, nearest neighbors and a neural network with simple forecasting baselines. The precipitation analysis averaged scores across five seeds.
4. **Interpretation.** [Grouped permutation tests](figures/poly_lasso/07_permutation_weather_field.png) measured how much prediction error increased when related inputs were shuffled together. [SHAP values](figures/poly_lasso/08_global_shap.png) showed how individual features influenced predictions. [Seasonal errors](results/poly_lasso/errors_by_season.csv) and [individual forecast misses](results/poly_lasso/largest_test_errors.csv) revealed where performance varied.

## Results

### Temperature

Lower RMSE indicates smaller forecast errors. The [seven-day model comparison](results/regression_experiments/model_comparison.csv) produced the following results.

| Model | Validation RMSE (°C) | Test RMSE (°C) |
| --- | ---: | ---: |
| Temperature-only linear baseline | 3.086 | 3.035 |
| Linear regression with weather features | 2.659 | 2.487 |
| Support vector regression | 2.656 | 2.482 |
| Polynomial Lasso | **2.617** | 2.454 |
| Neural network | 2.687 | **2.451** |

The neural network reduced test RMSE by **19.2%** relative to the temperature-only baseline. Adding weather variables to linear regression alone reduced RMSE by 18.1%, accounting for most of the improvement. Only 0.003°C separated the neural network and polynomial Lasso on the test set.

A [separate polynomial Lasso fit](report/documentation/poly_lasso.md) retained [72 of 9,044 terms](results/poly_lasso/retained_terms.csv) and achieved 2.453°C RMSE, 1.887°C mean absolute error and an R² of 0.921. The small difference from the comparison run reflects differences in solver settings and software versions. Winter RMSE reached 3.13°C, compared with 1.88°C in summer.

![Polynomial Lasso test performance compared with temperature-only and persistence baselines](figures/poly_lasso/02_test_baselines.png)

**How much history helped?** In the [input experiments](report/documentation/regression_experiments.md), choosing a separate lookback window for each model improved validation RMSE for 10 of 11 weather models relative to a fixed 28-day window. Adding calendar features helped seven models. Adding weather from prior years helped only one.

### Precipitation

The [eight-classifier comparison](src/classifier_comparison/Five_Seed_Classifier_Table.ipynb) evaluated both a [fixed 0.50 threshold](results/classifier_comparison/test_summary.csv) and [thresholds selected on validation data](results/classifier_comparison/validation_cutoff_test_summary.csv). Precision measures how often a wet forecast was correct. Recall measures how many wet days the model detected.

| Forecast rule | Accuracy | Wet-day precision | Wet-day recall |
| --- | ---: | ---: | ---: |
| Repeat yesterday’s weather | 59.6% | 61.4% | 61.3% |
| XGBoost at 0.50 | 67.5% | 73.3% | 59.8% |
| XGBoost with validation-selected thresholds | **68.5%** | 70.9% | **67.8%** |

Adjusting the threshold detected about eight additional wet days per 100 actual wet days. Precision fell by 2.4 percentage points, so a greater share of wet forecasts were false alarms.

## Scope and limitations

These results describe retrospective forecasts at one ERA5 grid point. The team examined the test period during earlier analyses, so a new evaluation period would provide a stronger check on generalization. A separate [92-day Forecast API experiment](report/documentation/forecast_poly_lasso.md) used modeled targets and covered only part of a year. Its scores are not directly comparable with the historical benchmark.

## Project guide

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

The SVR interpretability notebook also requires LIME (`python -m pip install lime`).

The [additional SVR notebook](src/notebooks/regression/SVR_Permutation_Importance.ipynb) includes permutation importance analysis. The [midterm notebook](src/Weather_Project.ipynb) uses a separate 2001–2025 archive and a 63-day history.

## Reproduce the analysis

To verify the separate polynomial Lasso fit without retraining, run `python tools/check_results.py` from the repository root. The script uses only the Python standard library to recompute errors from [saved predictions](results/poly_lasso/predictions.csv) and check them against the [recorded metrics](results/poly_lasso/metrics.csv).

Run these commands from the repository root.

```bash
conda env create -f environment.yml
conda activate weather1030
jupyter lab
```

Open a notebook from the project guide above. The historical inputs, predictions, and scores are included. The five-seed classifier notebook reproduces its summary and ROC figure from saved probabilities. Set `refit = True` there to train all eight models again.

Run `python -m unittest discover -s src/tests -v` for the feature preparation tests. Run `python src/eda/report.py` to regenerate exploratory plots from the included CSV. See the [pinned dependencies](src/environment/requirements.txt) and [Lasso run metadata](results/poly_lasso/run_metadata.json) for package versions.

## Sources and license

This repository reorganizes the [original Brown DATA 1030 team project](https://github.com/weijiawang2003/DATA-1030-Project). The [file history](report/documentation/file_history.csv) maps earlier filenames to their current locations.

Weather data from [Open-Meteo](https://open-meteo.com/) and Copernicus ERA5 are provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code is available under the [MIT License](LICENSE).
