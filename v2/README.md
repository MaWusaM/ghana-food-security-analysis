# Ghana Regional Food Security & Climate Stress Simulator (v2)

**Live app:** https://ghana-food-security-simulator.streamlit.app/

A what-if tool for exploring how rainfall, prices and cropping mix change **estimated staple calories per person per day** in Ghana's 10 legacy regions.

It is a **scenario explorer, not a forecaster**. The reasons are below.

## What you can do

- Pick a region and baseline year, then shift rainfall, dry spells, prices, crop diversity and the cereal share.
- Stress-test all 10 regions at once against a 2,100 kcal/person/day threshold.
- Inspect the model's main drivers and backtest scores.

## Results

Expanding-window backtest, test years 2020 to 2024: each year is predicted by a model trained only on earlier rows.

| Model (calories) | MAE | RMSE | R² |
|---|---|---|---|
| **ExtraTrees (used in the app)** | **828.0** | **1058.5** | **0.883** |
| Baseline: same as last year | 855.0 | 1115.3 | 0.870 |
| HistGradientBoosting | 876.2 | 1207.5 | 0.847 |
| RandomForest | 979.8 | 1247.0 | 0.837 |

ExtraTrees beats the "same as last year" baseline by only about **3% in MAE**, and it was chosen using these same test years. Its real advantage on unseen data may be smaller or zero.

The deficit classifier (RandomForest) scores 1.0 on ROC-AUC, PR-AUC and F1. **This is not evidence of forecasting skill.** A region's deficit status changed only 11 times in 130 region-years (2012 to 2025), and the label is derived from calories, with last year's calories among the inputs.

## How the calorie figure is built

Regional calories are **estimated, not measured**:

1. National staple production (MoFA) is split across regions using estimated crop shares.
2. It is scaled by a rainfall multiplier and a 0.85 edible-share factor.
3. It is converted to calories and divided by estimated regional population.

## Limitations

- **The target is constructed.** Rainfall is built into it, so part of the model's rainfall response reflects that construction.
- **Fixed shares.** Regional population shares are constant, and crop shares based on recent years (2022 to 2024) are applied to all years. This gives the backtest some information from the future.
- **Same-year rainfall.** The model uses the rainfall of the year it predicts, so it cannot forecast ahead without a rainfall forecast.
- **Extremes.** The model can miss low or high regions badly. For Greater Accra in 2024 it predicts 1,465 kcal against an estimate of 982.
- **Production, not consumption.** Trade between regions and imports are not counted.
- **2025 is provisional.** It is projected from 2024 values and FSNMS Q1 2025 indicators.
- **Uncalibrated risk score.** It is not a probability, and it can disagree with the calorie estimate.
- **Small dataset.** 140 region-year rows (10 regions, 2012 to 2025).

## Data sources

- Ghana Ministry of Food and Agriculture, *Agriculture in Ghana: Facts & Figures* (2019, 2024)
- CHIRPS subnational rainfall via HDX / WFP
- World Bank indicators
- FSNMS Q1 2025 bulletin

## Run it locally

Use Python 3.12.

```bash
git clone https://github.com/MaWusaM/ghana-food-security-analysis.git
cd ghana-food-security-analysis/v2
pip install -r requirements.txt
streamlit run app.py
```

## Author

Manga Wusa Mubarik
