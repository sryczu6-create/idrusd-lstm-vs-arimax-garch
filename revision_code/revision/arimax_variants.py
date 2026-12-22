"""Decompose the ARIMAX-GARCH edge (Reviewer A.3, B.1): rolling refits of nested variants on 1,003 origins.
Also stores the GARCH one-step conditional SD of the main model for the volatility regimes (A.2)."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from core import *  # noqa
from arch import arch_model
import warnings
warnings.filterwarnings("ignore")

# name: (lags, use_x, vol)
VARS = {"arx_garch": (1, True, "GARCH"), "ar_garch": (1, False, "GARCH"),
        "arx_const": (1, True, "Constant"), "ar_const": (1, False, "Constant"),
        "c_garch": (0, False, "GARCH")}
rows = []
for t in fc["target"]:
    s = t - K
    row = {"target": t}
    for name, (lags, use_x, vol) in VARS.items():
        kw = dict(mean="ARX" if lags else "Constant", vol=vol, dist="normal", rescale=False)
        if lags:
            kw["lags"] = lags
        if use_x:
            kw["x"] = dW[s:t]
        kw.update({"p": 1, "q": 1} if vol == "GARCH" else {})
        res = arch_model(r[s:t], **kw).fit(disp="off")
        f = res.forecast(horizon=1, x=np.zeros((3, 1, 1)) if use_x else None, reindex=False)
        row[name] = float(f.mean.values[-1, 0])
        if name == "arx_garch":
            row["sigma"] = float(np.sqrt(f.variance.values[-1, 0]))
            row["phi1"] = float(res.params["y[1]"])
    rows.append(row)
pd.DataFrame(rows).to_csv("revision/out/arimax_variants.csv", index=False)
print("done", len(rows))
