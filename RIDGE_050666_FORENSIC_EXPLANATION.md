# Forensic Explanation: How The `submission_ridge.csv` Score Was Obtained

## Short Answer

The `0.50666` Ridge score was not calculated inside the repository. It was the Kaggle public leaderboard RMSE returned after uploading the saved `submission_ridge.csv` forecast vector.

The exact submitted Ridge forecast vector exists in three identical places:

- `submission/submission_ridge.csv`
- `submissions/submission_ridge.csv`
- `output/tables/original_forecast/forecast_2024_ridge.csv`

All three files have the same SHA-256 hash:

```text
00777873fdfc397571069befc789e40e48254a20abb63c597cf2f3e7c09de08b
```

That means the Ridge Kaggle submission was effectively this twelve-month forecast:

| year_month | forecast |
|---|---:|
| 2024-01 | 5.63624389607765 |
| 2024-02 | 5.243621890177459 |
| 2024-03 | 5.175700158281387 |
| 2024-04 | 5.16986050799953 |
| 2024-05 | 5.118508919976321 |
| 2024-06 | 5.1097090984242355 |
| 2024-07 | 5.13655538893931 |
| 2024-08 | 5.207493574359325 |
| 2024-09 | 5.290521294749901 |
| 2024-10 | 5.375659844534618 |
| 2024-11 | 5.46330592087715 |
| 2024-12 | 5.554035247761977 |

Kaggle then compared those twelve values against hidden 2024 food price inflation targets and returned an RMSE of `0.50666`.

The repository does not contain the hidden Kaggle actual 2024 target values, so we cannot locally recompute the `0.50666` exactly.

## What Kaggle Was Calculating

For a submission with twelve rows:

```text
year_month,forecast
2024-01,...
...
2024-12,...
```

Kaggle computes RMSE approximately as:

```text
RMSE = sqrt(mean((actual_2024_monthly_food_inflation - submitted_forecast)^2))
```

So the `0.50666` means:

- the file submitted was a twelve-row 2024 forecast file;
- Kaggle had hidden true 2024 monthly food inflation values;
- the average squared error between the Ridge forecasts and Kaggle's hidden values produced an RMSE of about `0.50666`.

This number is a challenge score. It is not the same thing as the local historical backtest RMSE values in the notebooks.

## The Most Likely Ridge Pipeline That Produced The Saved Forecast

The strongest code evidence points to `notebooks/ridge_benchmark.ipynb` and the saved output:

```text
output/tables/original_forecast/forecast_2024_ridge.csv
```

That output file is byte-identical to both saved Ridge submission files.

The likely pipeline was:

1. Read original merged monthly data:

```text
data/merged/od_merged.csv
```

2. Use the target:

```text
food_price_inflation
```

3. Build target-history features:

```text
lag_1 through lag_12
roll_mean_3
roll_mean_6
```

In `ridge_benchmark.ipynb`, the rolling means are shifted:

```python
df['roll_mean_3'] = df['y'].rolling(3).mean().shift(1)
df['roll_mean_6'] = df['y'].rolling(6).mean().shift(1)
```

That means the row for month `t` uses only information available before month `t`.

4. Select Ridge alpha with a small time-series CV grid:

```python
param_grid = {'ridge__alpha': [0.01, 0.1, 1.0, 10.0, 100.0]}
GridSearchCV(..., cv=TimeSeriesSplit(n_splits=5), scoring='neg_root_mean_squared_error')
```

5. Fit the final model:

```python
make_pipeline(StandardScaler(), Ridge(alpha=final_alpha))
```

6. Train on all historical rows available through December 2023.

7. Forecast January 2024 through December 2024 recursively.

The recursive part matters. For January 2024, the model uses actual history through December 2023. For February 2024, it uses actual history through December 2023 plus the model's January 2024 prediction. This continues until December 2024.

The saved Ridge curve is therefore smooth and centered around the mid-5 range:

```text
5.64 -> 5.24 -> 5.18 -> ... -> 5.55
```

That is the vector Kaggle scored at `0.50666`.

## Important Caveat: The Current Repo Does Not Fully Reproduce That Ridge Vector

The newer forensic Ridge notebook tried to reconstruct the Phase 1 Ridge pipeline:

```text
notebooks/ridge_model_development.ipynb
```

It wrote:

```text
output/ridge/original/tables/ridge_reproduced_phase1.csv
output/ridge/original/tables/ridge_phase1_reproduction_comparison.csv
output/ridge/original/tables/ridge_phase1_reproduction_metrics.csv
```

That attempted reproduction did not match the saved Ridge submission.

The repo-recorded reproduction metrics are:

| metric | value |
|---|---:|
| inferred_alpha | 0.01 |
| max_absolute_difference | 1.614195131881436 |
| mean_absolute_difference | 1.0044233076894507 |
| vector_rmse_vs_saved_submission | 1.0810826310784092 |
| reproduced_within_tolerance | False |

The reproduced vector begins much lower:

| year_month | saved Phase 1 Ridge | reconstructed Ridge |
|---|---:|---:|
| 2024-01 | 5.63624389607765 | 5.091720306986863 |
| 2024-02 | 5.243621890177459 | 3.9111410063466043 |
| 2024-03 | 5.175700158281387 | 3.6582801316452622 |
| 2024-04 | 5.16986050799953 | 3.5556653761180943 |
| 2024-12 | 5.554035247761977 | 5.119319066923959 |

So the honest conclusion is:

> We know exactly which forecast vector got `0.50666`, but the current repository does not preserve enough exact execution state to reproduce that vector from code with perfect fidelity.

Likely reasons include one or more of these:

- the notebook that produced `output/tables/original_forecast/forecast_2024_ridge.csv` was later changed;
- the final Ridge alpha or feature configuration differed from the reconstructed assumption;
- the original forecast came from an earlier version of `original_data_forecast.ipynb` or another transient notebook state;
- the output file was copied into `submission/` and `submissions/` after generation;
- some notebook state, variable, preprocessing detail, or generated table was not preserved in code.

The key practical point: the artifact is real and inspectable; the exact generating recipe is only partially preserved.

## Why The Deep Learning Module Does Not Explain The `0.50666`

The file:

```text
src/deep_learning.py
```

does contain a Ridge baseline, but it is not the same thing as the Kaggle Ridge submission.

That module's Ridge baseline:

- uses only five features:
  - lag 1
  - lag 2
  - lag 3
  - 3-month rolling mean
  - 6-month rolling mean
- uses `Ridge(alpha=1.0)`;
- validates on 2021-01 through 2023-12;
- reports local historical validation metrics.

The saved output says:

```text
ridge RMSE = 6.448651108724884
validation window = 2021-01-01 to 2023-12-01
```

That is not the Kaggle score and not the same forecast as `submission_ridge.csv`.

So when explaining the history, do not say:

> The deep learning module calculated the Ridge Kaggle RMSE of 0.50666.

The safer statement is:

> The deep learning module compared an LSTM with a simple local Ridge baseline, but the `0.50666` Ridge score came from Kaggle after submitting the saved `submission_ridge.csv` forecast vector.

## Why The Local Backtests Do Not Come Close To `0.50666`

This is expected.

The local backtests and the Kaggle score are answering different questions.

The Kaggle score:

- evaluates the submitted twelve 2024 values;
- uses hidden actual 2024 values;
- may be based on the public leaderboard subset rather than all twelve months, depending on the competition setup;
- returns one external challenge RMSE.

The local backtests:

- simulate old forecast origins such as 2020, 2021, 2022, and 2023;
- compare predictions to historical observed values;
- use different economic regimes, especially Covid and high-inflation periods;
- are used for model selection and sanity checking, not for reproducing the leaderboard number.

For example, current historical Ridge evidence includes:

```text
output/ridge/original/tables/ridge_fair_model_ranking.csv
```

There, selected Ridge has:

```text
mean annual RMSE = 3.3515251262617305
worst-year RMSE = 6.082337162668702
```

That does not mean the Ridge submission could not score `0.50666` on Kaggle. It means the historical backtest years were much harder or structurally different from the hidden 2024 evaluation period.

## What The Ridge + XGBoost Upgrade Did

You reported that the Ridge + XGBoost submission scored:

```text
0.47523
```

The inspectable file is:

```text
submissions/submission_ensemble_candidate_ensemble_equal_ridge_xgboost.csv
```

That file is the simple average of the new ensemble notebook's Ridge candidate and XGBoost candidate:

```text
ensemble_equal_ridge_xgboost = 0.5 * ridge + 0.5 * xgboost
```

Its forecast vector is:

| year_month | forecast |
|---|---:|
| 2024-01 | 5.33407912856057 |
| 2024-02 | 4.6748099765161975 |
| 2024-03 | 4.5426620232200925 |
| 2024-04 | 4.512674273218349 |
| 2024-05 | 4.54244209645603 |
| 2024-06 | 4.619822373698877 |
| 2024-07 | 4.782296343774711 |
| 2024-08 | 5.0505284998433515 |
| 2024-09 | 5.1002748863440655 |
| 2024-10 | 5.158527611420101 |
| 2024-11 | 5.258229936189024 |
| 2024-12 | 5.442677550277165 |

Compared with the original saved Ridge submission, the Ridge + XGBoost blend is lower for every month except it remains close by year-end. That apparently moved the forecast closer to Kaggle's hidden 2024 actuals and reduced the public RMSE.

The improvement is:

```text
0.50666 - 0.47523 = 0.03143 RMSE
```

Relative improvement:

```text
0.03143 / 0.50666 = about 6.20%
```

So the clean upgrade story is:

> We upgraded from a single Ridge autoregressive forecast to a compact ensemble that averages a regularized linear autoregressive model with a nonlinear tree-based XGBoost model. Ridge captures smooth persistence and mean reversion; XGBoost can capture nonlinear responses in the same leakage-safe historical feature space. The blend reduced public leaderboard RMSE from `0.50666` to `0.47523`, a roughly `6.2%` improvement.

## What To Say If Asked How We Got The Original `0.50666`

Use this wording:

> The original `0.50666` was the Kaggle public leaderboard RMSE for our saved Ridge submission file, `submission_ridge.csv`. That file contains twelve forecasts for January through December 2024. The forecast vector was generated from the original-data forecasting outputs and saved identically under `output/tables/original_forecast/forecast_2024_ridge.csv`, `submission/submission_ridge.csv`, and `submissions/submission_ridge.csv`. Kaggle calculated the RMSE by comparing those twelve submitted values against hidden 2024 food price inflation targets. Locally, we can audit the forecast vector and likely Ridge architecture, but because the hidden 2024 actuals and exact old notebook execution state are not in the repo, we cannot recompute the `0.50666` exactly inside the repo.

## What To Say About The Improvement

Use this wording:

> Our first strong baseline was a Ridge forecast. It was simple, regularized, and stable, and it scored `0.50666` on Kaggle. We then improved the forecasting engine by testing whether a second model family made different errors. XGBoost produced a forecast with a different shape, and the equal Ridge + XGBoost blend reduced the Kaggle score to `0.47523`. The upgrade was not just adding a more complex model; it was adding diversity and averaging two different bias profiles under the same twelve-month submission contract.

## What Not To Overclaim

Avoid saying:

- "The current notebooks reproduce the original `0.50666` exactly."
- "The deep learning module calculated the `0.50666`."
- "The local backtest RMSE should match Kaggle RMSE."
- "XGBoost is automatically better because it is more sophisticated."

The honest version is stronger:

- the original Ridge submission artifact is preserved exactly;
- Kaggle scored that artifact at `0.50666`;
- the current repo can audit but not perfectly reproduce the old Ridge execution state;
- the new Ridge + XGBoost blend is inspectable and scored `0.47523`;
- the upgrade reduced public leaderboard RMSE by about `6.2%`.

## Final Interpretation

The `0.50666` was not magic from the deep learning code. It was a good saved Ridge forecast vector submitted to Kaggle. The concern is valid because the repo does not preserve the exact old run state well enough to regenerate the same vector from scratch today.

But for the hackathon narrative, that is still usable:

1. Ridge gave the first strong benchmark: `0.50666`.
2. The team audited the forecasting contract and rebuilt leakage-safe candidate forecasts.
3. The team added model diversity with XGBoost.
4. The equal Ridge + XGBoost ensemble improved the Kaggle public RMSE to `0.47523`.
5. The measurable upgrade was a `0.03143` RMSE reduction, roughly `6.2%`.

