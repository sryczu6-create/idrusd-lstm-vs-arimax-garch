"""Data preparation and helpers copied from the repo notebook (Steps 1-3, 8, 10-12)."""
import os
os.environ.setdefault("KERAS_BACKEND", "jax")
import numpy as np
import pandas as pd
from scipy import stats

DATA_PATH = os.path.join(os.environ.get("REPO", "."), "merged_data_clean.csv")
REPO = os.environ.get("REPO", ".")
K = 1000

df = pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
month = df["date"].dt.to_period("M")
cpi_ref = df.groupby(month)["cpi"].first()
cpi_ref.loc[pd.Period("2018-03", "M")] = cpi_ref.loc[pd.Period("2018-04", "M")] / (1 + 0.10 / 100)
cpi_ref = cpi_ref.sort_index()
first_td = df.groupby(month)["date"].min()
release = pd.Series({m: first_td.get(m + 1) for m in cpi_ref.index})
release[pd.Period("2025-12", "M")] = pd.Timestamp("2026-01-05")
sched = (pd.DataFrame({"release": pd.to_datetime(release.values),
                       "cpi_rel": cpi_ref.reindex(release.index).values})
         .dropna().sort_values("release"))
df = pd.merge_asof(df, sched, left_on="date", right_on="release", direction="backward")
df["cpi"] = df["cpi_rel"]
df = df.drop(columns=["release", "cpi_rel"])
assert round(df.set_index("date")["cpi"].iloc[0], 4) == 100.9926

level = df["fx"].to_numpy(float)
r = 100 * np.diff(np.log(level))
dW = np.column_stack([np.diff(df[c].to_numpy(float)) for c in ["ffr", "bi", "cpi"]])
ret_dates = df["date"].iloc[1:].reset_index(drop=True)
n_ret = len(r)
feat = np.column_stack([r, dW])

fc = pd.read_csv(f"{REPO}/forecasts_k1000.csv").sort_values("target").reset_index(drop=True)


def clark_west(y, f_small, f_large):
    f = (y - f_small) ** 2 - ((y - f_large) ** 2 - (f_small - f_large) ** 2)
    stat = f.mean() / (f.std(ddof=1) / np.sqrt(len(f)))
    return stat, stats.norm.sf(stat)


def hln_test(e1, e2, loss="squared"):
    g = (lambda e: e ** 2) if loss == "squared" else np.abs
    d = g(e1) - g(e2)
    n = len(d)
    dm = d.mean() / np.sqrt(d.var(ddof=0) / n)
    stat = np.sqrt((n - 1) / n) * dm
    return stat, 2 * stats.t.sf(abs(stat), n - 1)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


rmse = lambda e: float(np.sqrt(np.mean(np.asarray(e) ** 2)))
