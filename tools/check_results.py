"""Verify the portfolio figures from saved historical results, without fitting models."""
import csv
from math import isclose, sqrt
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results" / "poly_lasso"


def rows(name):
    with (RESULTS / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    test = [row for row in rows("predictions.csv") if row["split"] == "test"]
    dates = [row["date"] for row in test]
    if len(dates) != 1387 or dates != sorted(set(dates)):
        raise ValueError("Expected 1,387 unique, ordered holdout dates")
    y = [float(row["actual"]) for row in test]
    errors = [float(row["predicted"]) - float(row["actual"]) for row in test]
    center = mean(y)
    scores = {
        "RMSE": sqrt(mean(e**2 for e in errors)),
        "MAE": mean(map(abs, errors)),
        "R2": 1 - sum(e**2 for e in errors) / sum((v - center)**2 for v in y),
    }
    saved = {r["model"]: r for r in rows("metrics.csv") if r["split"] == "test"}
    for key, score in scores.items():
        if not isclose(score, float(saved["Poly Lasso"][key]), abs_tol=1e-8):
            raise ValueError(f"Mismatch in {key}")
    baseline = float(saved["Temperature-only linear"]["RMSE"])
    terms = rows("coefficients.csv")
    active = sum(float(r["coefficient"]) != 0 for r in terms)
    print(dates[0], "through", dates[-1], scores)
    print(f"RMSE reduction vs. saved linear baseline: {1 - scores['RMSE']/baseline:.1%}")
    print(f"Nonzero coefficients: {active:,} of {len(terms):,}")
    for months, season in [({12, 1, 2}, "Winter"), ({6, 7, 8}, "Summer")]:
        mse = mean(e**2 for d, e in zip(dates, errors) if int(d[5:7]) in months)
        print(f"{season} RMSE: {sqrt(mse):.3f} °C")


if __name__ == "__main__":
    main()
