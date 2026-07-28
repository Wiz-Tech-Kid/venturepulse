# MmarakaAI Investor And Technical Explainer

## One-Sentence Explanation

MmarakaAI is a Botswana-focused food inflation forecasting engine that turns fragmented economic signals into monthly, decision-ready forecasts so governments, retailers, importers, lenders, farmers, and development partners can prepare for food price pressure before it becomes a crisis.

## The Investor Pitch In Plain English

Food inflation is not just a statistic. In Botswana, it affects household budgets, retail pricing, import planning, wage pressure, social protection, and monetary policy. When food prices rise unexpectedly, people feel it immediately, and institutions often react late because their data systems are backward-looking.

MmarakaAI is built to change that.

Instead of waiting for inflation reports after the fact, MmarakaAI builds a structured economic intelligence pipeline. It collects monthly signals connected to food price pressure, cleans and aligns them, creates historical memory features, trains forecasting models, tests them as if we were standing at past December decision points, and produces twelve-month forecasts for the year ahead.

The current hackathon version focuses on forecasting Botswana `food_price_inflation` for January 2024 through December 2024. The core product idea is larger: a national food-price early-warning system that can become a forecasting layer for retailers, policymakers, banks, insurers, importers, and food security teams.

## The Problem MmarakaAI Solves

Food inflation is difficult to manage because the causes are spread across many systems:

- domestic food price indices;
- general consumer price pressure;
- fuel and transport costs;
- shipping and global trade pressure;
- interest-rate and policy-rate conditions;
- exchange-rate movement;
- regional food price movement;
- seasonal consumption and supply patterns;
- shocks such as drought, pandemics, import disruption, and commodity volatility.

Most organizations see pieces of the picture. They may have price reports, exchange-rate tables, policy notes, or import costs, but these are often stored separately. Even when the data exists, it is usually not converted into a repeatable forecasting pipeline.

MmarakaAI's value is that it makes this operational:

1. It converts raw economic files into a monthly forecasting panel.
2. It preserves data provenance so users can see where every signal came from.
3. It creates leakage-safe time-series features.
4. It compares multiple classical forecasting models.
5. It validates models using historical pseudo-future tests.
6. It produces a simple forecast output that can be used by decision makers.

## What The Name Means

`Mmaraka` means market. The name fits because the system is not just predicting a number. It is trying to understand the movement of market pressure: food prices, supply costs, global freight, fuel, exchange rates, and domestic policy conditions.

The product can be described as:

> A market intelligence and forecasting engine for Botswana food inflation.

## What MmarakaAI Produces

At the current stage, MmarakaAI produces:

- monthly forecasts for Botswana food price inflation;
- backtest tables showing how models performed in previous years;
- actual-vs-predicted plots for historical forecast years;
- model ranking tables based on RMSE, MAE, bias, and worst-year error;
- candidate Kaggle submission files in the required `year_month,forecast` format;
- comparison outputs showing how single models and ensembles behave;
- provenance reports showing which datasets fed the system.

The investor-facing product output is simpler:

> "Here is the expected food inflation path over the next twelve months, here is how confident we are based on historical evidence, here are the signals driving the forecast, and here is what changed since the last update."

## The Current Technical Target

The current hackathon forecasting target is:

```text
Botswana food_price_inflation
```

The model is trained on historical monthly data ending:

```text
2023-12
```

It forecasts exactly:

```text
2024-01 through 2024-12
```

The final Kaggle format is:

```text
year_month,forecast
2024-01,...
2024-02,...
...
2024-12,...
```

This sounds small, but it is a realistic structure for many applied forecasting products: stand at the end of a year, use only what would have been known at that time, and forecast the next twelve months.

## The Data Engine

MmarakaAI begins with raw economic datasets stored in `data/raw/`.

The original challenge data includes:

- Baltic Dry Index data, used as a proxy for shipping and global freight pressure;
- Brent crude oil prices, used as a proxy for fuel and transport costs;
- Botswana policy rate, used as a macroeconomic and monetary-policy signal;
- FAO Botswana food prices, including the target `food_price_inflation`;
- human capital project comparator data.

The repo also contains controlled external data experiments, including:

- Bank of Botswana exchange rates;
- Botswana consumer price index data;
- producer price index data;
- global food price indices;
- import and production-related datasets.

The important design principle is that MmarakaAI separates datasets by trust and experimental role:

- `od_merged.csv` is the strict original-data benchmark dataset.
- `od_fx_merged.csv` adds only controlled foreign-exchange features.
- `merged_modeling_dataset.csv` is the broader expanded modeling dataset.

This separation matters for investors because it shows the system is not just throwing every file into a model. It has a controlled experimentation structure. That is how serious forecasting systems are built.

## Data Cleaning And Standardization

Raw economic files rarely arrive ready for modeling. They have different date formats, different frequencies, missing values, duplicate rows, publication-specific column names, daily series, monthly series, and sometimes irrelevant metadata.

MmarakaAI handles this through preprocessing modules:

- `src/preprocessing.py`
- `src/external_preprocessing.py`
- `src/daily_dataset_processor.py`

These scripts perform:

- date parsing and normalization;
- duplicate detection;
- missing-value handling;
- daily-to-monthly aggregation;
- schema validation;
- dataset-specific transformations;
- output report generation.

For example, the Baltic Dry Index starts as a daily dataset. MmarakaAI converts it into monthly statistics such as mean, median, min, max, range, standard deviation, variance, first value, last value, percent change, and count. This gives the model a monthly shipping-pressure profile rather than one raw daily table.

The original merged dataset has:

```text
288 rows
47 columns
Date range: 2000-01 through 2023-12
Duplicate dates: 0
Target: food_price_inflation
```

That means the system has exactly 24 years of monthly historical observations for the original challenge panel.

## The Merge Layer

After preprocessing, MmarakaAI joins the cleaned datasets into monthly modeling panels.

The merge layer is implemented mainly through:

```text
src/merge.py
```

The logic is:

1. Use a monthly `Date` column as the common key.
2. Keep one row per month.
3. Join economic signals to the target panel.
4. Validate that the target is present exactly once.
5. Reject duplicate output columns.
6. Save clean modeling datasets under `data/merged/`.

This creates the foundation for forecasting. A model cannot learn reliable time patterns if dates are misaligned. For inflation forecasting, date alignment is everything: a January exchange-rate value, a January oil price, and a January food inflation value must all mean the same month.

## Feature Engineering

The forecasting engine does not rely only on raw columns. It converts economic history into features that a model can learn from.

Feature engineering is implemented in:

```text
src/features.py
```

The staged feature pipeline includes:

- lag features;
- percentage-change features;
- rolling statistics;
- seasonal calendar features;
- trend-difference features;
- selected interaction features.

### Lag Features

Lag features tell the model what happened in previous months.

For food inflation, examples are:

```text
food_price_inflation lag 1
food_price_inflation lag 2
food_price_inflation lag 3
food_price_inflation lag 6
food_price_inflation lag 12
```

These are important because inflation is persistent. Last month's inflation often contains information about next month's inflation.

### Rolling Features

Rolling statistics summarize recent momentum and volatility.

Examples:

```text
3-month rolling mean
6-month rolling mean
12-month rolling mean
rolling standard deviation
```

These help the model answer questions such as:

- Is inflation accelerating?
- Is it stabilizing?
- Is recent volatility unusual?
- Is this month above or below the recent trend?

### Calendar Features

Food prices often have seasonal patterns. Calendar features help models understand that January, April, and December may behave differently.

Examples:

```text
month
quarter
month_sin
month_cos
```

The sine and cosine features represent the year as a cycle, which is useful because December and January are close in seasonal time even though their month numbers are far apart.

## Leakage Safety

One of the most important technical corrections in MmarakaAI is the focus on leakage-safe forecasting.

Data leakage happens when a model accidentally uses information from the future. In a forecasting problem, this can make local validation look excellent while real future performance collapses.

MmarakaAI's corrected forecasting principle is:

> At a December forecast origin, the model may only use information available through that December.

For example, when simulating a forecast for 2023:

- the model trains using information available through 2022-12;
- it predicts 2023-01 through 2023-12;
- it does not use actual 2023 inflation values while forecasting inside 2023.

This is called a fixed-origin multi-horizon forecast.

It is different from same-month row prediction. Same-month row prediction is much easier and often unrealistic because the model can accidentally learn from variables that would not be known yet at forecast time.

For investors, the simple explanation is:

> We test the system the way it would have actually been used in the real world.

## The Forecasting Models

MmarakaAI does not depend on one model family. It tests several models and compares them using historical evidence.

The key model families are:

### Persistence Baseline

This baseline says:

> Next month will look like the most recent known month.

It is simple but important. Any serious model should beat simple persistence, or it may not be adding value.

### Rolling Mean Baseline

This baseline uses recent average inflation, such as the last three months.

It represents a smoother version of persistence.

### Seasonal Naive Baseline

This baseline says:

> This January may look like last January.

It is useful when seasonal structure is strong.

### SARIMA

SARIMA is a classical statistical time-series model. It tries to capture:

- autoregressive behavior;
- trend and differencing;
- moving-average error structure;
- seasonality.

It is useful because it is interpretable and designed for time series.

### Ridge Regression

Ridge is a regularized linear model.

It is strong when:

- data is limited;
- predictors are correlated;
- we need stability;
- we want to avoid overfitting.

In this project, Ridge has been an important baseline because the dataset is small: about 288 monthly observations. With small data, simpler regularized models can outperform more complex models.

The original strong Ridge submission scored:

```text
0.50666 on Kaggle
```

That score came from the saved `submission_ridge.csv` forecast vector.

### XGBoost

XGBoost is a tree-based gradient boosting model.

It is useful because it can capture nonlinear relationships that Ridge cannot. For example, the effect of oil prices or past inflation may not always be linear. XGBoost can learn threshold behavior and interactions if the feature set is controlled.

In this project, XGBoost became especially valuable when combined with Ridge.

### LightGBM And Random Forest

The repo also includes experiments with LightGBM and Random Forest. These are tree-based models that can capture nonlinear patterns, but because the monthly sample is small, they must be used carefully. A sophisticated model can still overfit if the validation design is weak.

## Why The Ensemble Matters

The major forecasting upgrade was moving from a single-model forecast to an ensemble forecast.

The most important investor-friendly idea:

> Good forecasting is not always about finding one perfect model. It is often about combining models that make different kinds of mistakes.

Ridge and XGBoost behave differently:

- Ridge is stable, smooth, and regularized.
- XGBoost can adjust to nonlinear patterns and changing relationships.

When their forecasts are averaged, the blend can reduce the weakness of each individual model.

You reported that:

```text
Ridge score: 0.50666
Ridge + XGBoost score: 0.47523
```

That is an RMSE reduction of:

```text
0.03143
```

The relative improvement is about:

```text
6.2%
```

The pitch version:

> We upgraded MmarakaAI from a single regularized forecast engine to a model-diversified ensemble. The ensemble combined Ridge's stability with XGBoost's nonlinear pattern recognition and reduced public leaderboard RMSE from `0.50666` to `0.47523`, a roughly `6.2%` improvement.

## How MmarakaAI Chooses A Model

MmarakaAI does not simply choose the model that looks best once.

The stronger selection logic uses:

- annual backtests;
- mean annual RMSE;
- worst-year RMSE;
- RMSE stability across years;
- MAE;
- forecast bias;
- maximum absolute error;
- residual diagnostics;
- comparison against baselines.

This matters because an investor or policymaker should not trust a model just because it had one lucky year.

The system asks:

- Did it work consistently?
- Did it fail badly in one year?
- Was it biased too high or too low?
- Was the improvement robust?
- Did the model beat simple baselines?

That is the foundation of a credible forecasting product.

## What Happens When A Forecast Is Generated

A twelve-month MmarakaAI forecast works like this:

1. The system loads the clean monthly dataset.
2. It confirms the date range ends at the correct historical boundary.
3. It creates target-history features from known data.
4. It trains models using only historical data.
5. It forecasts January of the next year.
6. It adds the January prediction into the forecast history.
7. It forecasts February using the updated history.
8. It repeats until December.
9. It validates that the output has exactly twelve months.
10. It saves a forecast CSV.
11. It creates plots and model comparison tables.

This is called recursive forecasting.

The business translation:

> MmarakaAI simulates how inflation pressure evolves month by month across the coming year, instead of pretending that all future monthly conditions are already known.

## Why The Output Is Simple

The final Kaggle file has only two columns:

```text
year_month
forecast
```

That simplicity is a strength. It means the output can be easily used by:

- dashboards;
- policy briefs;
- spreadsheets;
- procurement planning tools;
- budget models;
- executive reports;
- APIs.

The forecasting engine can be complex internally, but the final user output must be simple enough for decisions.

## The Product Vision

The hackathon version is a forecasting engine. The investor version is a decision platform.

MmarakaAI can evolve into:

### 1. Food Inflation Early-Warning Dashboard

A dashboard that shows:

- expected food inflation for the next 12 months;
- high-risk months;
- current trend direction;
- model confidence;
- recent changes in forecast;
- key drivers.

### 2. Procurement And Retail Planning Tool

Retailers, wholesalers, and importers could use forecasts to:

- plan inventory;
- negotiate supplier contracts;
- manage price risk;
- time imports;
- protect margins;
- prepare promotions and price adjustments.

### 3. Policy Intelligence Tool

Government and development partners could use it to:

- anticipate food affordability pressure;
- plan social support;
- monitor food security risk;
- evaluate inflation scenarios;
- brief leadership before price shocks intensify.

### 4. Financial Risk Tool

Banks and lenders could use food inflation forecasts to:

- understand household repayment pressure;
- forecast consumer stress;
- assess small business exposure;
- support agricultural credit risk models.

### 5. Scenario Simulator

Future versions could answer:

- What happens if Brent crude rises 20%?
- What happens if the pula weakens against the rand?
- What happens if regional food prices spike?
- What happens if transport costs increase?

This moves MmarakaAI from forecasting into planning.

## Why Investors Should Care

MmarakaAI sits at the intersection of:

- AI;
- food security;
- inflation;
- retail intelligence;
- public-sector planning;
- African economic data infrastructure.

The opportunity is not only one Kaggle forecast. The bigger opportunity is that many African markets need localized forecasting systems built around their own data realities.

Global models often do not understand Botswana-specific structure. Generic dashboards often show historical statistics but not forward-looking risk. MmarakaAI is local, focused, and practical.

## The Moat

MmarakaAI's defensibility can come from several places:

### Local Data Engineering

The hardest part is not just the model. It is building reliable local economic data pipelines. MmarakaAI already has raw, processed, merged, and validated dataset layers.

### Forecasting Discipline

The system explicitly handles time-series validation, leakage safety, and annual forecast origins. This is the difference between a demo and a product that can be trusted.

### Domain Focus

Food inflation is specific enough to matter and broad enough to support multiple customer segments.

### Expandable Architecture

The same pipeline can expand from food inflation to:

- general CPI forecasting;
- fuel price pressure;
- exchange-rate risk;
- food category forecasting;
- regional comparisons;
- household affordability indices.

### Evidence Of Iterative Improvement

The project has already moved from:

```text
single Ridge forecast: 0.50666
```

to:

```text
Ridge + XGBoost ensemble: 0.47523
```

That shows the system can improve through disciplined model iteration.

## What Makes MmarakaAI Different From A Normal Data Science Notebook

A notebook can produce a forecast once.

MmarakaAI is becoming a repeatable forecasting system.

The difference is:

- raw data is preserved;
- preprocessing is scripted;
- merged datasets are versioned as artifacts;
- validation reports are generated;
- feature engineering is staged;
- model outputs are saved;
- submissions are schema-validated;
- backtests are compared;
- plots and tables are produced for review.

That is the beginning of an operating system for food price intelligence.

## The Honest Limitations

For investors, honesty builds trust. These are the current limitations:

### Small Monthly Dataset

The original dataset has 288 monthly rows. That is enough for classical forecasting, but not enough to blindly use very large models.

### External Data Timing

Some external predictors may not be known for the future at forecast time. MmarakaAI must either:

- use only lagged historical values;
- build scenarios;
- forecast the external predictors separately;
- or exclude them from blind forecasts.

### Regime Shocks

Inflation can change abruptly due to droughts, pandemics, supply disruptions, policy shifts, and global commodity shocks. No model can perfectly predict shocks it has never seen.

### Reproducibility Debt

The earlier Ridge `0.50666` submission artifact is preserved, but the exact old execution path is not perfectly reproducible from the current repo state. This is now documented, and the newer notebooks are being designed to improve reproducibility.

### Forecasts Need Decision Context

The forecast number is not enough by itself. Users need interpretation:

- why did the forecast move?
- which drivers changed?
- what is the downside risk?
- what action should be taken?

This is where the product layer matters.

## How To Explain The Technical Architecture In A Pitch

Use this structure:

> MmarakaAI has four layers.

### Layer 1: Data Ingestion

We collect economic data connected to food inflation: food prices, shipping pressure, oil prices, policy rates, exchange rates, and regional indicators.

### Layer 2: Data Quality And Alignment

We clean each dataset, convert it to monthly frequency, validate dates, remove duplicates, handle missing values, and merge everything into a single time-indexed panel.

### Layer 3: Forecasting Engine

We generate leakage-safe historical features such as lags, rolling averages, volatility, seasonality, and selected economic signals. Then we train classical models and ensemble models using only information that would have been available at the forecast origin.

### Layer 4: Decision Output

We produce twelve-month forecasts, model comparison tables, historical validation plots, and decision-ready CSVs or dashboards.

## A Simple Investor Demo Script

You can say:

> Food inflation is one of the most direct ways economic pressure reaches households. The problem is that most organizations react after prices have already moved. MmarakaAI is an early-warning forecasting engine for Botswana food inflation.

> We take fragmented economic signals such as food price indices, oil, shipping pressure, policy rates, and exchange rates, clean them into a monthly dataset, and train models that forecast the next twelve months.

> The key is that we test the models honestly. When we simulate a forecast for a year, the model only sees information available up to the previous December. That means our validation matches the real decision problem.

> Our first strong Ridge baseline scored `0.50666` on Kaggle. We then improved the engine by combining Ridge with XGBoost, blending a stable linear model with a nonlinear model. That reduced the score to `0.47523`, about a `6.2%` improvement.

> The long-term product is not just a hackathon model. It is a food-price intelligence platform for retailers, policymakers, importers, lenders, and development partners who need to see inflation pressure before it hits.

## If An Investor Asks: "Is This AI Or Just Statistics?"

Answer:

> It is both. The current version deliberately uses classical AI and machine-learning models because monthly economic data is limited. In small-data forecasting, a well-validated Ridge or XGBoost model can be more reliable than a large deep-learning model. We also tested a lightweight LSTM, but the production direction is evidence-based: we use the model family that performs best under historical forecasting tests.

This is a strong answer because it shows maturity. Investors do not need "deep learning" for its own sake. They need reliable intelligence.

## If An Investor Asks: "Why Not Use ChatGPT For This?"

Answer:

> Large language models are useful for explaining and interacting with forecasts, but the actual forecast must come from structured time-series data. MmarakaAI's forecasting engine is built on numeric economic history, leakage-safe features, and backtested models. In the future, an LLM could sit on top of MmarakaAI to explain forecasts in natural language, but the numerical forecast itself comes from the forecasting engine.

## If An Investor Asks: "Who Would Pay For This?"

Possible customers:

- large retailers;
- wholesalers;
- importers and distributors;
- banks and lenders;
- insurance companies;
- government ministries;
- central-bank or policy research teams;
- NGOs and development agencies;
- agricultural boards;
- food security programs.

Potential paid products:

- monthly food inflation forecast subscription;
- dashboard access;
- API access;
- custom risk reports;
- scenario analysis;
- procurement planning insights;
- policy brief generation.

## If An Investor Asks: "What Is The Business Model?"

Possible model:

- subscription dashboard for businesses;
- institutional licensing for government and development organizations;
- API pricing for banks, retailers, and analytics teams;
- custom forecasting reports;
- consulting and integration for large organizations;
- premium scenario simulations.

The first wedge should be narrow:

> Botswana food inflation forecast and food price risk dashboard.

Then expand into adjacent risk categories.

## If An Investor Asks: "What Is The Roadmap?"

### Phase 1: Forecasting Core

- stabilize the monthly food inflation forecast;
- preserve reproducible notebooks and scripts;
- automate submission-quality outputs;
- document model lineage.

### Phase 2: Dashboard

- build a web dashboard;
- show forecast trends;
- show actual vs predicted history;
- show driver movements;
- show downloadable reports.

### Phase 3: Scenario Engine

- simulate oil shocks;
- simulate exchange-rate shocks;
- simulate regional food price shocks;
- simulate policy-rate changes.

### Phase 4: API And Alerts

- provide API endpoints;
- send monthly forecast updates;
- trigger alerts when risk crosses thresholds.

### Phase 5: Regional Expansion

- expand from Botswana to nearby markets;
- compare regional food inflation;
- create Southern Africa food price pressure index.

## The Best Pitch Framing

The strongest framing is not:

> "We built a model for a hackathon."

The stronger framing is:

> "We are building localized food-price intelligence infrastructure for African markets, starting with Botswana food inflation."

That makes MmarakaAI feel bigger than one competition while still grounded in a real working prototype.

## Final Investor Summary

MmarakaAI works by transforming raw economic signals into a trusted monthly forecasting system. It cleans and aligns data, engineers historical and seasonal features, validates models using realistic forecast-origin backtests, and produces twelve-month food inflation forecasts.

The system started with a strong Ridge baseline that scored `0.50666` on Kaggle. It then improved through model diversification, with a Ridge + XGBoost blend reaching `0.47523`. That improvement matters because it shows the engine can learn from model comparison and become more accurate through disciplined experimentation.

The long-term opportunity is a decision platform for food price risk. MmarakaAI can help institutions move from reacting to inflation after it happens to preparing before it hits.

