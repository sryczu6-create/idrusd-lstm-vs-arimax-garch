"""Summarize the LSTM architecture checks (Reviewer A.1) on every tenth origin -> out/sens.json."""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
from core import *  # noqa

OUT = "revision/out"
tg = fc["target"].tolist()[::10]
base = fc.set_index("target").loc[tg]
u64 = pd.read_csv(f"{REPO}/forecasts_k1000_u64.csv").set_index("target").loc[tg]
y, xt = base["actual"].to_numpy(), base["rw"].to_numpy()
e_rw, e_ar = y - xt, y - base["arimax"].to_numpy()
VARS = [("Selected: k_lb = 60, u = 32, 1 layer", None, 4769),
        ("Lookback k_lb = 15", "lb15", None), ("Lookback k_lb = 30", "lb30", None),
        ("Hidden units u = 16", "u16", None), ("Hidden units u = 64", "u64", 17729),
        ("Two stacked layers, u = 32", "layers2", None), ("Recurrent dropout 0", "rd0", None),
        ("L2 weight decay 10^{\u22123}", "l2", None)]
rows, missing = [], []
for label, key, npar in VARS:
    if key is None:
        r, ep = base["r_lstm"].to_numpy(), base["epochs"].mean()
    elif key == "u64":
        r, ep = u64["r_lstm"].to_numpy(), u64["epochs"].mean()
    else:
        f = f"{OUT}/lstm_{key}.csv"
        if not os.path.exists(f):
            missing.append(key); continue
        v = pd.read_csv(f).drop_duplicates("target").set_index("target")
        if not set(tg) <= set(v.index):
            missing.append(f"{key} ({len(set(tg) & set(v.index))}/{len(tg)})"); continue
        v = v.loc[tg]
        r, ep, npar = v["r_lstm"].to_numpy(), v["epochs"].mean(), int(v["params"].iloc[0])
    e = y - xt * np.exp(r / 100)
    rows.append({"label": label.replace("k_lb", "*k*_{lb}").replace("u =", "*u* ="), "key": key, "params": npar,
                 "epochs": ep, "rmse": rmse(e), "rel_rw": 100 * (rmse(e) / rmse(e_rw) - 1),
                 "rel_base": None, "near0": 100 * np.mean(np.abs(r) < 0.05),
                 "p_rw": hln_test(e_rw, e)[1], "p_arimax": hln_test(e_ar, e)[1],
                 "stat_rw": hln_test(e_rw, e)[0], "stat_arimax": hln_test(e_ar, e)[0]})
b = rows[0]["rmse"]
for r_ in rows:
    r_["rel_base"] = 100 * (r_["rmse"] / b - 1)
res = {"n": len(tg), "rows": rows, "missing": missing, "rmse_rw": rmse(e_rw), "rmse_arimax": rmse(e_ar),
       "rel_arimax": 100 * (rmse(e_ar) / rmse(e_rw) - 1), "rmse_rwd": rmse(y - base["rw_drift"].to_numpy())}
json.dump(res, open(f"{OUT}/sens_raw.json", "w"), indent=1, default=float)
for r_ in rows:
    print(f"{r_['label'][:38]:38s} par={r_['params']:6d} ep={r_['epochs']:5.1f} rmse={r_['rmse']:.2f} "
          f"vsRW={r_['rel_rw']:+.2f} vsBase={r_['rel_base']:+.2f} near0={r_['near0']:.1f} "
          f"pRW={r_['p_rw']:.3f}({r_['stat_rw']:+.2f}) pAR={r_['p_arimax']:.3f}({r_['stat_arimax']:+.2f})")
print("RW", res["rmse_rw"], "ARIMAX", res["rmse_arimax"], res["rel_arimax"], "RWd", res["rmse_rwd"], "missing", missing)
