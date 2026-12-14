# Marketing Mix Modeling & Budget Optimization

**Company problem (Google):** as third-party cookies and user-level tracking disappear, advertisers can no longer follow each click to a sale. Google's answer is privacy-safe **marketing mix modeling (MMM)**, released as the open-source [Meridian](https://github.com/google/meridian): aggregate models that estimate what each ad channel really earns, so budgets go where they work.

**This project** builds an MMM from scratch on Meridian's public dataset to answer three questions an advertiser's CMO would ask:
1. Which channels actually drive revenue, and what is each one's return on ad spend?
2. Where does the next dollar earn the most?
3. How should we reallocate the **same budget** to make more money?

## Key results

| | |
|---|---|
| **Forecast accuracy** | R² **0.88**, MAPE **8.4%** on a 26-week holdout the model never saw |
| **Media-driven revenue** | **17.8%** of total revenue; the rest is baseline demand |
| **Best channel** | Channel 0 returns **$4.12 per $1** (bootstrap 95% CI 0.81–7.48) |
| **Weakest channel** | Channel 1 returns **$0.57 per $1** (CI 0.02–1.04), below break-even |
| **Budget reallocation** | **+$9.7M (+14.3%)** media-driven revenue per year at the **same total spend** |

![ROI by channel](figures/03_roi.png)

## Recommendation

| Channel | Current | Recommended | Why |
|---|---|---|---|
| Channel 0 | $9.0M | **$10.8M (+20%)** | Highest ROI and long carry-over; the next dollar still returns 2.7x, though returns are flattening |
| Channel 1 | $9.5M | **$6.6M (−30%)** | Below break-even; lowest marginal ROI |
| Channel 2 | $9.2M | **$6.4M (−30%)** | Next dollar earns less than in Channels 0 and 3 |
| Channel 3 | $12.7M | **$16.5M (+30%)** | Highest **marginal** ROI (3.1x): the response curve is still steepening |

Before moving real budget, **validate with a geo lift test**: shift spend in a random half of markets for 6–8 weeks and compare against the rest. The CI for Channel 0 is wide, and an experiment is the cheapest way to confirm the biggest move.

![Budget plan](figures/05_budget_plan.png)

## Approach

```
Per-capita revenue (geo g, week t) =
    geo fixed effect + trend + yearly seasonality + competitor & sentiment controls
  + Σ_channels  β_c · Hill( Adstock(spend_c ; θ_c) ; K_c , s_c )
```

| Step | Method | Why |
|---|---|---|
| Carry-over | Geometric **adstock**, computed within each geo | Ads keep working for weeks after they air |
| Diminishing returns | **Hill** saturation curve | Doubling spend never doubles revenue |
| Market differences | **Geo fixed effects** on per-capita revenue | Separates market size from media impact |
| Confounders | Trend, Fourier seasonality, competitor activity, sentiment | Stops media from getting credit for things it didn't cause |
| Fitting | Bounded least squares (media effects ≥ 0) | Keeps the model economically sensible |
| Hyperparameter tuning | **Differential evolution** scored on a 26-week time holdout | Chooses the model that forecasts best, not the one that overfits |
| Uncertainty | **Moving-block bootstrap**, 200 refits | Honest intervals that respect time-series correlation |
| Budget plan | **SLSQP constrained optimization**: fixed total, each channel ±30% | A realistic one-cycle planning move |

| Model fit | Revenue decomposition |
|---|---|
| ![fit](figures/01_model_fit.png) | ![decomposition](figures/02_decomposition.png) |

![Response curves](figures/04_response_curves.png)

## Data

[Meridian](https://github.com/google/meridian) simulated geo dataset (Apache 2.0): **20 markets × 156 weeks** (Jan 2021 – Jan 2024), with weekly spend and impressions for four paid channels, conversions, revenue per conversion, population, and two control variables. Channel names are anonymized in the source data.

## Limitations

- The data is **simulated**, so the numbers illustrate the method, not a real advertiser.
- MMM is observational. Its estimates should be **calibrated with randomized geo experiments**, which is Google's own recommendation.
- A Bayesian MMM (e.g. Meridian) would add priors and full posterior uncertainty. This project uses a transparent frequentist version to show each mechanism explicitly.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook marketing_mix_model.ipynb   # runs in about 30 seconds on a laptop
```

| File | Contents |
|---|---|
| `marketing_mix_model.ipynb` | Full analysis with outputs |
| `src/mmm.py` | Model: adstock, Hill saturation, tuning, ROI, bootstrap, budget optimizer |
| `data/geo_media.csv` | Meridian simulated geo dataset |
| `figures/` | Charts used in this README |

**Skills shown:** marketing analytics · causal thinking · time-series regression · non-linear optimization · bootstrap inference · decision-ready storytelling
