# Model Comparison Report

## Scope
This report compares the existing classical Ridge implementation with a new lightweight LSTM baseline implemented in `src/deep_learning.py` and `notebooks/deep_learning.ipynb`.

## Data and validation setup
- Source: `data/merged/od_merged.csv`
- Target: `food_price_inflation`
- Validation: chronological monthly validation from 2021-01-01 through 2023-12-01
- Forecasting protocol: recursive one-step-ahead forecasting with only information available before each forecast step

## Classical model
- Implementation: recursive Ridge benchmark using lag and rolling features from the original-data forecasting notebook
- Features: lag 1, lag 2, lag 3, rolling mean over 3 months, rolling mean over 6 months
- Historical RMSE: 6.45
- Historical MAE: 5.15
- Historical R2: -0.89

## Lightweight LSTM baseline
- Implementation: `notebooks/deep_learning.ipynb`
- Architecture: LSTM(16) -> Dense(8) -> Dense(1)
- Hyperparameters: lookback 12, epochs 25, batch size 8, optimizer Adam, loss MSE
- Historical RMSE: 4.88
- Historical MAE: 3.98
- Historical R2: -0.08
- Residual diagnostics: `output/optimization/figures/lstm_validation_diagnostics.png`

## Honest comparison
The lightweight LSTM baseline improved the chronological validation RMSE relative to the recursive Ridge baseline implemented here. However, it should be treated as a small, reproducible deep-learning benchmark rather than a replacement for the repository's stronger Ridge submission artifact. The repository still contains the validated Ridge submission CSV and the challenge-level Ridge public score remains the most relevant classical benchmark for the hackathon submission.

## Next step
Use the Ridge submission artifact for the final challenge forecast while keeping the LSTM notebook as the required deep-learning comparison baseline.
