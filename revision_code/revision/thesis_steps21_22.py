# Steps 21 and 22 of the thesis code (Appendix 2): univariate benchmarks and the monthly check.
# These are cells that continue LSTM_vs_ARIMAX_GARCH_IDRUSD_Rolling.ipynb: run Steps 1 to 20 of the
# notebook first (they define df, r, feat, fc, K, AR_ORDER, LOOKBACK, UNITS, MAX_EPOCHS, targets_main,
# scale_window, make_sequences, lstm_forecast, clark_west, hln_test and holm), then paste and run these.
# Results: univariate ARIMA-GARCH and LSTM (Section 3.4 of the article) and the monthly check (Section 3.3).

# Step 21. Univariate benchmarks: ARIMA-GARCH and univariate LSTM (no macro variables)
def arima_forecast(window_r, ar_order=AR_ORDER):
    """AR-GARCH(1,1) by QMLE without exogenous regressors."""
    res = arch_model(window_r, mean="AR", lags=ar_order, vol="GARCH",
                     p=1, q=1, dist="normal", rescale=False).fit(disp="off")
    return float(res.forecast(horizon=1, reindex=False).mean.values[-1, 0])


def lstm_uni_forecast(window_r, lookback, units, seed):
    """Univariate LSTM with the same scaling, split, architecture and training as the main LSTM."""
    z, lo, span = scale_window(window_r.reshape(-1, 1))
    X, y = make_sequences(z, lookback)
    split = int(0.8 * len(X))
    keras.utils.set_random_seed(seed)
    model = keras.Sequential([
        keras.Input((lookback, 1)),
        keras.layers.LSTM(units, recurrent_dropout=0.2,
                          kernel_initializer="glorot_uniform",
                          recurrent_initializer="orthogonal",
                          unit_forget_bias=True),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    hist = model.fit(X[:split], y[:split], validation_data=(X[split:], y[split:]),
                     epochs=MAX_EPOCHS, batch_size=32, callbacks=[stop], verbose=0)
    z_hat = model.predict(z[-lookback:][None], verbose=0)[0, 0]
    return z_hat * span[0] + lo[0], len(hist.history["loss"])


rows = []
for target in targets_main:
    w_r = r[target - K:target]
    r_arima = arima_forecast(w_r)
    r_uni, n_ep = lstm_uni_forecast(w_r, LOOKBACK, UNITS, seed=42)
    r_multi, _ = lstm_forecast(feat[target - K:target], LOOKBACK, UNITS, seed=42)
    rows.append({"target": target, "r_arima": r_arima, "r_lstm_uni": r_uni,
                 "r_lstm_multi": r_multi, "epochs_uni": n_ep})
uni = fc[["target", "actual", "rw", "rw_drift", "arimax", "r_actual", "r_drift", "r_arimax"]].merge(
    pd.DataFrame(rows), on="target")
x_t = uni["rw"].to_numpy()
for col in ["arima", "lstm_uni", "lstm_multi"]:
    uni[col] = x_t * np.exp(uni["r_" + col].to_numpy() / 100)

# Accuracy
y = uni["actual"].to_numpy()
names = {"rw": "RW without drift", "rw_drift": "RW with drift", "arima": "ARIMA-GARCH",
         "arimax": "ARIMAX-GARCH", "lstm_uni": "Univariate LSTM", "lstm_multi": "Multivariate LSTM"}
rmse_rw = np.sqrt(np.mean((y - uni["rw"]) ** 2))
acc = []
for col, label in names.items():
    e = y - uni[col].to_numpy()
    rmse = np.sqrt(np.mean(e ** 2))
    acc.append({"model": label, "MAE": np.mean(np.abs(e)), "RMSE": rmse,
                "MAPE (%)": 100 * np.mean(np.abs(e) / y), "RMSE vs RW (%)": 100 * (rmse / rmse_rw - 1)})
display(pd.DataFrame(acc).round(4))

# Clark-West for nested pairs, Holm over the two random-walk benchmarks
ra = uni["r_actual"].to_numpy()
print("CW ARIMA-GARCH vs ARIMAX-GARCH:", clark_west(ra, uni["r_arima"].to_numpy(), uni["r_arimax"].to_numpy()))
cw_rw = [clark_west(ra, np.zeros(len(ra)), uni["r_arima"].to_numpy()),
         clark_west(ra, uni["r_drift"].to_numpy(), uni["r_arima"].to_numpy())]
print("CW RW vs ARIMA-GARCH:", cw_rw, "Holm:", holm([c[1] for c in cw_rw]))

# DM-HLN for non-nested pairs
e = {c: y - uni[c].to_numpy() for c in names}
for m1, m2 in [("lstm_uni", "lstm_multi"), ("rw", "lstm_uni"), ("rw_drift", "lstm_uni"), ("arima", "lstm_uni")]:
    print(names[m1], "vs", names[m2], hln_test(e[m1], e[m2], "squared"), hln_test(e[m1], e[m2], "absolute"))
print("Corr ARIMA vs ARIMAX forecasts:", np.corrcoef(uni["r_arima"], uni["r_arimax"])[0, 1])
print("Corr univariate vs multivariate LSTM forecasts:", np.corrcoef(uni["r_lstm_uni"], uni["r_lstm_multi"])[0, 1])
print("Share of |univariate LSTM forecast| < 0.05%:", 100 * np.mean(np.abs(uni["r_lstm_uni"]) < 0.05))


# Step 22. Supplementary analysis at the native (monthly) frequency
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_arch

monthly = df.groupby(df["date"].dt.to_period("M")).last()   # last trading day of each month
X_m = monthly["fx"].to_numpy(float)
r_m = 100 * np.diff(np.log(X_m))                               # monthly log-return
dW_m = np.diff(monthly[["ffr", "bi", "cpi"]].to_numpy(float), axis=0)
# CPI at the end of month M is the CPI of month M-1, already released in month M
y_m, rlag_m, wlag_m = r_m[1:], r_m[:-1], dW_m[:-1]            # target r(M+1); predictors of month M


def ols_forecast(y, Z, z_new):
    return float((z_new @ sm.OLS(y, Z).fit().params)[0])


def lstm_monthly(F, lookback=6, units=8, seeds=(42, 7, 2026)):
    """Small LSTM averaged over three seeds; same scaling and early stopping as the daily LSTM."""
    z, lo, span = scale_window(F)
    Xs, ys = make_sequences(z, lookback)
    split = int(0.8 * len(Xs))
    preds = []
    for seed in seeds:
        keras.utils.set_random_seed(seed)
        model = keras.Sequential([keras.Input((lookback, F.shape[1])),
                                  keras.layers.LSTM(units, recurrent_dropout=0.2, unit_forget_bias=True),
                                  keras.layers.Dense(1)])
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
        model.fit(Xs[:split], ys[:split], validation_data=(Xs[split:], ys[split:]), epochs=100, batch_size=8,
                  verbose=0, callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                                                      restore_best_weights=True)])
        preds.append(model.predict(z[-lookback:][None], verbose=0)[0, 0])
    return np.mean(preds) * span[0] + lo[0]


def monthly_rolling(K_m):
    # BIC order selection on the first window (AR order 0 is selected), then ARCH-LM check
    Z0 = np.column_stack([np.ones(K_m), wlag_m[:K_m]])
    dev = sm.OLS(y_m[:K_m], Z0).fit(cov_type="HC1")
    print(dev.summary2().tables[1].round(4))
    print("ARCH-LM(6):", het_arch(dev.resid, nlags=6)[:2])
    rows = []
    for t in range(K_m, len(y_m)):
        sl = slice(t - K_m, t)
        Zx = np.column_stack([np.ones(K_m), wlag_m[sl]])
        zx = np.r_[1.0, wlag_m[t]][None]
        F = np.column_stack([rlag_m[sl.start + 1:t + 1], wlag_m[sl.start + 1:t + 1]])
        rows.append({"x_t": X_m[t + 1], "actual": X_m[t + 2], "r_actual": y_m[t],
                     "r_drift": rlag_m[sl.start + 1:t + 1].mean(),
                     "r_arimax": ols_forecast(y_m[sl], Zx, zx),
                     "r_lstm": lstm_monthly(F), "r_lstm_uni": lstm_monthly(F[:, :1])})
    return pd.DataFrame(rows)


for K_m in (60, 48):
    fm = monthly_rolling(K_m)
    y = fm["actual"].to_numpy()
    x_t = fm["x_t"].to_numpy()
    for col in ["drift", "arimax", "lstm", "lstm_uni"]:
        fm[col] = x_t * np.exp(fm["r_" + col] / 100)
    e = {"rw": y - x_t, **{c: y - fm[c].to_numpy() for c in ["drift", "arimax", "lstm", "lstm_uni"]}}
    print(K_m, {k: (np.mean(np.abs(v)), np.sqrt(np.mean(v ** 2)), 100 * np.mean(np.abs(v) / y))
                for k, v in e.items()})
    ra = fm["r_actual"].to_numpy()
    cw = [clark_west(ra, np.zeros(len(ra)), fm["r_arimax"].to_numpy()),
          clark_west(ra, fm["r_drift"].to_numpy(), fm["r_arimax"].to_numpy())]
    print("CW:", cw, "Holm:", holm([c[1] for c in cw]))
    for m1, m2 in [("arimax", "lstm"), ("rw", "lstm"), ("drift", "lstm"), ("lstm_uni", "lstm")]:
        print(m1, "vs", m2, hln_test(e[m1], e[m2], "squared"), hln_test(e[m1], e[m2], "absolute"))
