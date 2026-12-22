"""New article figures (600 dpi PNG + vector PDF), drawn at printed width like the repo's Step 21."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from core import *  # noqa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle

plt.rcParams.update({
    "font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42})
W = 8.0 / 2.54
OUT = "revision/figures"
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GREY = "#1f4e9c", "#b23a3a", "grey"


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def despine(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


# ---- Figure 2: rolling-window scheme ----
from matplotlib.patches import Patch
fig, ax = plt.subplots(figsize=(W * 1.25, 2.1))
ax.set_xlim(-330, 2060)
ax.set_ylim(-1.05, 3.2)
ax.axis("off")
cols = ["#d9d9d9", "#9fb7dd", "#e8b7b7", "black"]
for i, (s, lab) in enumerate([(0, "Window 1"), (1, "Window 2"), (1002, "Window 1,003")]):
    y = 2.6 - i * 1.0
    for x0, w, c in [(0, 60, cols[0]), (60, 752, cols[1]), (812, 188, cols[2]), (1000, 18, cols[3])]:
        ax.add_patch(Rectangle((s + x0, y), w, 0.4, fc=c, ec="black", lw=0.5))
    ax.text(s - 20, y + 0.2, lab, ha="right", va="center", fontsize=7)
ax.text(1000, 1.25, "...", ha="center", va="center", fontsize=9)
ax.annotate("", xy=(0, 0.05), xytext=(1000, 0.05), arrowprops=dict(arrowstyle="<->", lw=0.5))
ax.text(500, -0.2, "k = 1,000 returns", ha="center", fontsize=6.5)
ax.annotate("", xy=(1000, 0.05), xytext=(2020, 0.05), arrowprops=dict(arrowstyle="<->", lw=0.5, ls="--"))
ax.text(1510, -0.2, "N = 1,003 forecast origins", ha="center", fontsize=6.5)
handles = [Patch(fc=cols[0], ec="black", lw=0.5, label="first $k_{lb}$ = 60 inputs"),
           Patch(fc=cols[1], ec="black", lw=0.5, label="752 training sequences"),
           Patch(fc=cols[2], ec="black", lw=0.5, label="188 validation sequences"),
           Patch(fc=cols[3], ec="black", lw=0.5, label="forecast day $t+1$")]
ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False,
          fontsize=6.5, handlelength=1.2, columnspacing=1.2)
save(fig, "fig2_rolling_scheme")

# ---- Figure 3: cumulative squared-error difference (unchanged from the repo, Step 21) ----
y = fc["actual"].to_numpy()
dates = pd.to_datetime(fc["date"])
e_rw = (y - fc["rw"].to_numpy()) ** 2
fig, ax = plt.subplots(figsize=(W * 0.86, 2.3))
for col, label, color, style in [("arimax", "ARIMAX-GARCH", BLUE, "-"), ("rw_drift", "RW with drift", GREY, "--"),
                                 ("lstm", "Multivariate LSTM", RED, "-")]:
    ax.plot(dates, np.cumsum(e_rw - (y - fc[col].to_numpy()) ** 2) / 1000, lw=0.9, color=color, ls=style, label=label)
ax.axhline(0, color="black", lw=0.5)
ax.set_xlabel("Forecast date")
ax.set_ylabel("Cumulative squared-error\ndifference vs RW (10$^3$ IDR$^2$)")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.42, -0.24), fontsize=7,
          handlelength=1.5, handletextpad=0.4, columnspacing=0.8)
despine(ax)
save(fig, "fig3_cumulative_sse")

# ---- Figure 4: (a) distributions of actual and forecast returns, (b) ACF of forecast errors ----
ra = fc["r_actual"].to_numpy()
fig, axs = plt.subplots(1, 2, figsize=(15 / 2.54, 2.35))
ax = axs[0]
bins = np.linspace(-1.2, 1.2, 97)
ax.hist(ra, bins=bins, density=True, color="#cfcfcf", ec="#9a9a9a", lw=0.3, label="Realized")
for col, lab, c in [("r_arimax", "ARIMAX-GARCH", BLUE), ("r_lstm", "LSTM", RED)]:
    ax.hist(fc[col], bins=bins, density=True, histtype="step", color=c, lw=0.9, label=lab)
ax.axvspan(-0.05, 0.05, color="#f3e08a", alpha=0.45, lw=0, label="|r| < 0.05%")
ax.set_xlim(-1.2, 1.2)
ax.set_yscale("log")
ax.set_ylim(0.03, 40)
ax.set_xlabel("Log return (%)")
ax.set_ylabel("Density (log scale)")
ax.set_title("(a) Realized and forecast log returns", fontsize=8, loc="left")
ax.legend(frameon=False, fontsize=6.5, loc="upper right", handlelength=1.3)
despine(ax)
ax = axs[1]
lags = np.arange(1, 11)
for k, (col, lab, c, off) in enumerate([(None, "RW", GREY, -0.25), ("r_arimax", "ARIMAX-GARCH", BLUE, 0),
                                        ("r_lstm", "LSTM", RED, 0.25)]):
    e = ra - (fc[col].to_numpy() if col else 0)
    ac = [pd.Series(e).autocorr(L) for L in lags]
    ax.bar(lags + off, ac, width=0.25, color=c, label=lab)
band = 1.96 / np.sqrt(len(ra))
ax.axhline(band, color="black", lw=0.5, ls=":")
ax.axhline(-band, color="black", lw=0.5, ls=":")
ax.axhline(0, color="black", lw=0.5)
ax.set_xticks(lags)
ax.set_xlabel("Lag (trading days)")
ax.set_ylabel("Autocorrelation")
ax.set_title("(b) Autocorrelation of the return forecast errors", fontsize=8, loc="left")
ax.set_ylim(-0.16, 0.14)
ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
despine(ax)
fig.tight_layout(w_pad=1.5)
save(fig, "fig4_distribution_acf")

# ---- Figure 5: stability, 250-day rolling RMSE relative to RW, and volatility regimes ----
v = pd.read_csv("revision/out/arimax_variants.csv")
sig = v["sigma"].to_numpy()
q = np.quantile(sig, [1 / 3, 2 / 3])
fig, axs = plt.subplots(2, 1, figsize=(W, 3.9), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
ax = axs[0]
e2rw = pd.Series(e_rw)
for col, lab, c in [("arimax", "ARIMAX-GARCH", BLUE), ("lstm", "LSTM", RED)]:
    rel = 100 * (np.sqrt(pd.Series((y - fc[col].to_numpy()) ** 2).rolling(250).mean())
                 / np.sqrt(e2rw.rolling(250).mean()) - 1)
    ax.plot(dates, rel, color=c, lw=0.9, label=lab)
ax.axhline(0, color="black", lw=0.5)
ax.set_ylabel("RMSE vs RW (%),\n250-day window")
ax.set_title("(a) Rolling relative RMSE", fontsize=8, loc="left")
ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left")
despine(ax)
ax = axs[1]
ax.plot(dates, sig, color="black", lw=0.6)
for qq in q:
    ax.axhline(qq, color=GREY, lw=0.6, ls="--")
ax.text(dates.iloc[0], q[1] + 0.005, "high", fontsize=6.3, ha="left", va="bottom", color="#555")
ax.text(dates.iloc[0], q[0] - 0.005, "low", fontsize=6.3, ha="left", va="top", color="#555")
ax.set_ylabel("$\\hat{\\sigma}_{t+1}$ (%)")
ax.set_xlabel("Forecast date")
ax.set_title("(b) One-step GARCH volatility forecast and tercile cut-offs", fontsize=8, loc="left")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
despine(ax)
fig.tight_layout(h_pad=1.0)
save(fig, "fig5_stability_regimes")
print("ok")
