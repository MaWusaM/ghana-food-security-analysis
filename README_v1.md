# Ghana Food Security Analysis (v1)

An exploratory analysis of national food security in Ghana, **1990–2023**, using World Bank indicators. It asks two questions:

1. Has food production kept up with population growth?
2. Which factors move with undernourishment?

This is the descriptive first version. It does not forecast or simulate.

## Data

Pulled live from the World Bank API with `wbdata` (country code `GHA`), so no data files are needed.

| Indicator code | Column | Meaning |
|---|---|---|
| `SP.POP.TOTL` | `population` | Total population |
| `AG.PRD.FOOD.XD` | `food_production_index` | Food production index (relative to a base period) |
| `SN.ITK.DEFC.ZS` | `undernourishment` | Prevalence of undernourishment (% of population) |
| `AG.CON.FERT.ZS` | `fertilizer_consumption` | Fertilizer use (kg per hectare of arable land) |

## Method

1. Download the four indicators and sort by year.
2. Check for gaps: 1 missing food production value, 11 missing undernourishment values.
3. Plot population and food production trends.
4. Fill the food production gap by interpolation.
5. Compare the two trends on one chart.
6. Plot a correlation heatmap.
7. Build a composite risk score from min-max scaled variables:

   `risk = population − food_production_index − fertilizer_consumption`

   Higher means more pressure. The score is relative to the 1990–2023 range, not a probability.

## Results

- The food production index rose from about 25 to 135 (roughly 5.4×), while population grew from 15.4 million to about 34 million (roughly 2.2×).
- Undernourishment is negatively correlated with food production (−0.81), population (−0.82) and fertilizer use (−0.77).
- The composite risk score trends downward, with large year-to-year swings after about 2003.

## Limitations

- **Correlation is not causation.** All four series trend over time, which alone produces strong correlations. Population "lowering" undernourishment is an example.
- **The risk score is unvalidated.** Its equal weights are an assumption, and it counts two supply variables against one demand variable.
- **The latest food production value may be filled, not observed.** Interpolation repeats the last value when the gap is at the end of the series.
- **Population and the production index have different units.** Their shared chart shows direction only, not whether supply meets demand.
- **National totals hide regional differences.**
- **Results can change** when the World Bank revises its data.

## How to run

```bash
pip install pandas wbdata matplotlib seaborn scikit-learn jupyter
jupyter notebook ghana_food_security_analysis.ipynb
```

An internet connection is required. Run all cells from top to bottom.

## Outputs

- `population_trend.png`
- `food_production_trend.png`
- `production_vs_population_trend.png`
- `correlation_heatmap.png`
- `food_security_risk_index.png`
