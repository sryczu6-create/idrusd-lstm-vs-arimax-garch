"""New analyses for the revision (Reviewer A.2, A.3, B.1, B.3), from the stored forecasts."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from core import *  # noqa
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
import json

OUT = "revision/out"
v = pd.read_csv(f"{OUT}/arimax_variants.csv")
assert (v["target"].to_numpy() == fc["target"].to_numpy()).all()
y = fc["actual"].to_numpy()
xt = fc["rw"].to_numpy()
ra = fc["r_actual"].to_numpy()
lev = lambda rh: xt * np.exp(np.asarray(rh) / 100)
E = {m: y - fc[m].to_numpy() for m in ["rw", "rw_drift", "arimax", "lstm"]}
res = {}

# ---------- A.2 distribution of actual and forecast log returns ----------
def desc(x):
    return {"mean": x.mean(), "sd": x.std(), "skew": stats.skew(x), "exkurt": stats.kurtosis(x),
            "p05": np.percentile(x, 5), "p95": np.percentile(x, 95),
            "share_abs_lt_0.05": 100 * np.mean(np.abs(x) < 0.05)}
res["dist"] = {k: desc(fc[c].to_numpy()) for k, c in
               [("actual", "r_actual"), ("arimax", "r_arimax"), ("lstm", "r_lstm")]}
# forecast errors in return space
res["resid"] = {}
for k, c in [("rw", None), ("arimax", "r_arimax"), ("lstm", "r_lstm")]:
    e = ra - (fc[c].to_numpy() if c else 0)
    res["resid"][k] = {"mean": e.mean(), "sd": e.std(), "skew": stats.skew(e), "exkurt": stats.kurtosis(e),
                       "LB10 p": acorr_ljungbox(e, lags=[10])["lb_pvalue"].iloc[0],
                       "ACF1": float(pd.Series(e).autocorr(1)),
                       "ARCH-LM(10) p": het_arch(e, nlags=10)[1],
                       "JB p": stats.jarque_bera(e).pvalue}
# Mincer-Zarnowitz slope: r = a + b f
for k, c in [("arimax", "r_arimax"), ("lstm", "r_lstm")]:
    f = fc[c].to_numpy()
    b, a = np.polyfit(f, ra, 1)
    res["resid"][k]["MZ_a"], res["resid"][k]["MZ_b"] = a, b

# ---------- A.2 / A.3 volatility regimes (ex ante, GARCH sigma forecast of the benchmark) ----------
sig = v["sigma"].to_numpy()
q = np.quantile(sig, [1 / 3, 2 / 3])
reg = np.where(sig <= q[0], "low", np.where(sig <= q[1], "mid", "high"))
res["regime_cut"] = list(q)
res["regimes"] = {}
for g in ["low", "mid", "high"]:
    m = reg == g
    row = {"n": int(m.sum()), "mean_abs_r": float(np.mean(np.abs(ra[m]))),
           "rmse": {k: rmse(e[m]) for k, e in E.items()},
           "hln_arimax_lstm": hln_test(E["arimax"][m], E["lstm"][m])[1],
           "hln_rw_lstm": hln_test(E["rw"][m], E["lstm"][m])[1],
           "cw_arimax_rw": clark_west(ra[m], np.zeros(m.sum()), fc["r_arimax"].to_numpy()[m])[1],
           "lstm_share_near0": 100 * np.mean(np.abs(fc["r_lstm"].to_numpy()[m]) < 0.05),
           "lstm_sd": float(fc["r_lstm"].to_numpy()[m].std()), "arimax_sd": float(fc["r_arimax"].to_numpy()[m].std()),
           "corr_lstm": float(np.corrcoef(fc["r_lstm"].to_numpy()[m], ra[m])[0, 1]),
           "corr_arimax": float(np.corrcoef(fc["r_arimax"].to_numpy()[m], ra[m])[0, 1])}
    row["rmse_rel"] = {k: 100 * (row["rmse"][k] / row["rmse"]["rw"] - 1) for k in E}
    res["regimes"][g] = row

# ---------- A.3 directional accuracy, Pesaran-Timmermann ----------
def pesaran_timmermann(actual, fcst):
    m = actual != 0
    a, f = actual[m] > 0, fcst[m] > 0
    n = m.sum()
    p = np.mean(a == f)
    py, px = a.mean(), f.mean()
    pstar = py * px + (1 - py) * (1 - px)
    vp = pstar * (1 - pstar) / n
    vps = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
           + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    st = (p - pstar) / np.sqrt(vp - vps)
    return {"n": int(n), "hit": 100 * p, "PT": st, "p": stats.norm.sf(st), "share_up_fc": 100 * px}

res["direction"] = {k: pesaran_timmermann(ra, fc[c].to_numpy()) for k, c in
                    [("rw_drift", "r_drift"), ("arimax", "r_arimax"), ("lstm", "r_lstm")]}
res["n_zero_return"] = int(np.sum(ra == 0))
for g in ["low", "mid", "high"]:
    m = reg == g
    res["regimes"][g]["dir_lstm"] = pesaran_timmermann(ra[m], fc["r_lstm"].to_numpy()[m])["hit"]
    res["regimes"][g]["dir_arimax"] = pesaran_timmermann(ra[m], fc["r_arimax"].to_numpy()[m])["hit"]

# ---------- A.3 stability: yearly RMSE relative to RW ----------
yr = pd.to_datetime(fc["date"]).dt.year.to_numpy()
res["yearly"] = {}
for Y in np.unique(yr):
    m = yr == Y
    res["yearly"][int(Y)] = {"n": int(m.sum()), **{k: 100 * (rmse(E[k][m]) / rmse(E["rw"][m]) - 1)
                                                    for k in ["rw_drift", "arimax", "lstm"]},
                             "rmse_rw": rmse(E["rw"][m])}
# share of 250-day rolling windows in which each model beats RW
w = 250
for k in ["arimax", "lstm"]:
    a = pd.Series(E[k] ** 2).rolling(w).mean().dropna().to_numpy()
    b = pd.Series(E["rw"] ** 2).rolling(w).mean().dropna().to_numpy()
    res[f"roll250_share_beat_rw_{k}"] = 100 * np.mean(a < b)

# ---------- A.3, B.1 decomposition of the benchmark edge ----------
names = {"arx_garch": "AR(1)-X-GARCH (main)", "ar_garch": "AR(1)-GARCH, no macro",
         "arx_const": "AR(1)-X, constant variance", "ar_const": "AR(1), constant variance",
         "c_garch": "Constant mean-GARCH"}
res["decomp"] = {}
for k, nm in names.items():
    e = y - lev(v[k])
    res["decomp"][k] = {"name": nm, "rmse": rmse(e), "mae": float(np.mean(np.abs(e))),
                        "rel_rw": 100 * (rmse(e) / rmse(E["rw"]) - 1),
                        "cw_rw": clark_west(ra, np.zeros(len(ra)), v[k].to_numpy()),
                        "cw_rwd": clark_west(ra, fc["r_drift"].to_numpy(), v[k].to_numpy()),
                        "corr_main": float(np.corrcoef(v[k], v["arx_garch"])[0, 1]) if k != "c_garch" else None}
# nested tests for the two ingredients
res["cw_macro"] = clark_west(ra, v["ar_garch"].to_numpy(), v["arx_garch"].to_numpy())   # macro added to AR-GARCH
res["hln_garch_vs_const"] = hln_test(y - lev(v["arx_const"]), y - lev(v["arx_garch"]))  # same mean, other variance
res["phi1_range"] = [float(v["phi1"].min()), float(v["phi1"].mean()), float(v["phi1"].max())]

# ---------- B.3 loss differential diagnostics and HAC robustness ----------
def nw_var(d, L):
    d = d - d.mean()
    n = len(d)
    g = [np.dot(d[j:], d[:n - j]) / n for j in range(L + 1)]
    return g[0] + 2 * sum((1 - j / (L + 1)) * g[j] for j in range(1, L + 1))

L = int(np.floor(4 * (len(y) / 100) ** (2 / 9)))
res["hac_lag"] = L
pairs = [("arimax", "lstm"), ("rw", "lstm"), ("rw_drift", "lstm"), ("rw", "arimax"), ("rw_drift", "arimax")]
res["dm_diag"] = []
for m1, m2 in pairs:
    d = E[m1] ** 2 - E[m2] ** 2
    n = len(d)
    hln, p = hln_test(E[m1], E[m2])
    nw = np.sqrt((n - 1) / n) * d.mean() / np.sqrt(nw_var(d, L) / n)
    res["dm_diag"].append({"pair": f"{m1}-{m2}", "hln": hln, "p": p,
                           "hac_stat": nw, "hac_p": 2 * stats.t.sf(abs(nw), n - 1),
                           "LB10_d_p": acorr_ljungbox(d, lags=[10])["lb_pvalue"].iloc[0],
                           "ACF1_d": float(pd.Series(d).autocorr(1)),
                           "ARCHLM_d_p": het_arch(d, nlags=10)[1],
                           "rmse_diff_idr": rmse(E[m1]) - rmse(E[m2]),
                           "rmse_diff_pct": 100 * (rmse(E[m1]) / rmse(E[m2]) - 1)})
# Clark-West with HAC variance as well
f_cw = (ra) ** 2 - ((ra - fc["r_arimax"].to_numpy()) ** 2 - (fc["r_arimax"].to_numpy()) ** 2)
res["cw_rw_hac"] = float(f_cw.mean() / np.sqrt(nw_var(f_cw, L) / len(f_cw)))
res["cw_rw_hac_p"] = float(stats.norm.sf(res["cw_rw_hac"]))
fd = fc["r_drift"].to_numpy()
f_cw2 = (ra - fd) ** 2 - ((ra - fc["r_arimax"].to_numpy()) ** 2 - (fd - fc["r_arimax"].to_numpy()) ** 2)
res["cw_rwd_hac"] = float(f_cw2.mean() / np.sqrt(nw_var(f_cw2, L) / len(f_cw2)))
res["cw_rwd_hac_p"] = float(stats.norm.sf(res["cw_rwd_hac"]))
# practical scale
res["mean_level"] = float(y.mean())
res["mean_abs_dX"] = float(np.mean(np.abs(y - xt)))

np.save(f"{OUT}/regime.npy", reg)
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=lambda o: round(float(o), 4)))
