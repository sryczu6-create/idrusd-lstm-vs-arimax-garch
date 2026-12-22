# Revision analyses (response to reviewers)

Scripts for the analyses added in the revised article. They read `merged_data_clean.csv` and
`forecasts_k1000.csv` from the repository root, apply the same CPI release-date alignment as Step 2
of the notebook, and use the same package versions (`requirements.txt`). Run them from the revision_code folder with REPO pointing to the repository root, in this order, for example cd revision_code and then REPO=.. python revision/analysis.py.

| Script | Article output | Run time (CPU) |
|--------|----------------|----------------|
| `arimax_variants.py` | Table 12 and the volatility regimes (one-step GARCH volatility forecast) | about 1 minute |
| `analysis.py` | Figure 4 statistics, Tables 10 and 11, Pesaran-Timmermann tests, Newey-West tests (Section 3.2) | seconds |
| `lstm_sens.py <variant>` | LSTM sensitivity on every tenth origin, one variant per call: `lb15 lb30 u16 layers2 rd0 l2` | about 15 minutes per variant |
| `sens_summary.py` | Table 8 | seconds |
| `figures.py` | Figures 2 to 4 (600 dpi PNG and vector PDF; it also draws an unused rolling-RMSE figure) | seconds |

`out/` holds the stored results, so the tables can be recomputed without re-running the LSTM.
`thesis_steps21_22.py` holds Steps 21 and 22 of the thesis code (Appendix 2): the univariate benchmarks and the monthly check. They continue the notebook, so run its Steps 1 to 20 first.
