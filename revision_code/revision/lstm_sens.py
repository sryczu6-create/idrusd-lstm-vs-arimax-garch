"""LSTM sensitivity (Reviewer A.1, B.1): one choice changed at a time, on every fifth origin.

Usage: python lstm_sens.py <variant> [step]
Writes revision/out/lstm_<variant>.csv, resuming from stored origins.
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
from core import *  # noqa
import keras

MAX_EPOCHS = 100
# name: (lookback, units, layers, recurrent_dropout, l2, use_macro)
VARIANTS = {
    "base":     (60, 32, 1, 0.2, 0.0, True),
    "lb15":     (15, 32, 1, 0.2, 0.0, True),
    "lb30":     (30, 32, 1, 0.2, 0.0, True),
    "u16":      (60, 16, 1, 0.2, 0.0, True),
    "u64":      (60, 64, 1, 0.2, 0.0, True),
    "layers2":  (60, 32, 2, 0.2, 0.0, True),
    "rd0":      (60, 32, 1, 0.0, 0.0, True),
    "l2":       (60, 32, 1, 0.2, 1e-3, True),
    "uni":      (60, 32, 1, 0.2, 0.0, False),
}


def build(lookback, units, layers, rd, l2, n_in, seed):
    keras.utils.set_random_seed(seed)
    reg = keras.regularizers.L2(l2) if l2 > 0 else None
    lay = [keras.Input((lookback, n_in))]
    for i in range(layers):
        lay.append(keras.layers.LSTM(units, recurrent_dropout=rd, return_sequences=i < layers - 1,
                                     kernel_initializer="glorot_uniform", recurrent_initializer="orthogonal",
                                     unit_forget_bias=True, kernel_regularizer=reg, recurrent_regularizer=reg))
    lay.append(keras.layers.Dense(1))
    m = keras.Sequential(lay)
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return m


def forecast(window_feat, lookback, units, layers, rd, l2, seed=42):
    lo, hi = window_feat.min(axis=0), window_feat.max(axis=0)
    span = np.where(hi - lo == 0, 1.0, hi - lo)
    z = (window_feat - lo) / span
    X = np.stack([z[i:i + lookback] for i in range(len(z) - lookback)])
    y = z[lookback:, 0]
    split = int(0.8 * len(X))
    m = build(lookback, units, layers, rd, l2, z.shape[1], seed)
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    h = m.fit(X[:split], y[:split], validation_data=(X[split:], y[split:]),
              epochs=MAX_EPOCHS, batch_size=32, callbacks=[stop], verbose=0)
    z_hat = m.predict(z[-lookback:][None], verbose=0)[0, 0]
    return z_hat * span[0] + lo[0], len(h.history["loss"]), m.count_params()


if __name__ == "__main__":
    name = sys.argv[1]
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    lb, u, nl, rd, l2, macro = VARIANTS[name]
    out = f"revision/out/lstm_{name}.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set(pd.read_csv(out)["target"]) if os.path.exists(out) else set()
    targets = fc["target"].tolist()[::step]
    for t in targets:
        if t in done:
            continue
        t0 = time.time()
        wf = feat[t - K:t] if macro else feat[t - K:t, :1]
        rh, ep, npar = forecast(wf, lb, u, nl, rd, l2)
        pd.DataFrame([{"target": t, "r_lstm": rh, "epochs": ep, "params": npar, "sec": time.time() - t0}]).to_csv(
            out, mode="a", header=not os.path.exists(out), index=False)
