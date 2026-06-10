# UK Road Safety 2022: Hotspots, Patterns & Severity Prediction

Analysis of the **official Department for Transport STATS19 dataset**: every police-reported road collision in Great Britain in 2022. **106,004 real records**, 36 fields including coordinates, severity, road, light, weather, and surface conditions.

**Business framing:** a road safety partnership deciding where enforcement, engineering, and education budgets go.

## Key findings

| Finding | Numbers |
|---|---|
| Volume peaks ≠ severity peaks | Collisions peak at 17:00, but midnight–5am collisions are KSI* at 30% vs 23% in rush hour |
| Rural roads are the severity problem | Rural KSI 29% vs urban 21%; 60mph roads run 34% KSI vs 22% at 30mph |
| Unlit darkness is deadly | 34% KSI where there is no street lighting |
| Cities differ sharply | London: huge volume, lowest KSI rate (17.8%). Glasgow: modest volume, **39.6% KSI** |
| Severity is partly predictable | Gradient boosting ROC-AUC 0.64 vs 0.5 random; useful for ranking, not prophecy |

*KSI = killed or seriously injured.

## Honest limitations (worth reading)

- A severity AUC of 0.64 is typical for STATS19: the dataset records conditions, not causes (no speed-at-impact, distraction, or impairment data). The model is presented as a **prioritisation tool**, and the README says so, because overclaiming model power is the fastest way to lose an interviewer's trust.
- City KSI-rate differences partly reflect police reporting-practice differences, noted in the analysis.

## What's in the analysis

1. Cleaning and decoding the official DfT coded schema
2. Temporal heatmap (day x hour) and severity-by-hour analysis
3. Hexbin density map of Great Britain + city-level and 5km-cell hotspot tables
4. KSI prediction: logistic regression vs histogram gradient boosting, class-weighted, held-out evaluation
5. Risk-factor analysis and five budget-allocation recommendations computed from the data

## Repository structure

```
analysis.ipynb        # Executed notebook with all outputs
analysis.py           # Script version
data/                 # DfT STATS19 collision data, 2022 (17 MB)
charts/               # Exported charts
```

Run: `pip install pandas numpy scikit-learn matplotlib seaborn` then open the notebook.

**Data source:** UK Department for Transport, Road Safety Data (STATS19), 2022 collisions. Contains public sector information licensed under the Open Government Licence v3.0.

*Author: Ibtisam Ahmed Khan — [linkedin.com/in/ibtisam-ahmed-khan](https://linkedin.com/in/ibtisam-ahmed-khan)*
