"""Figures for the manuscript. Run from the project root: python paper/figures/make_figures.py"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight"})

def fit(x, y):
    b, a = np.polyfit(x, y, 1)
    r2 = np.corrcoef(x, y)[0, 1] ** 2
    return a, b, r2

# Figure 1: realized level shift against the computed Huber location shift
law = pd.read_csv(ROOT / "outputs/robust_location_and_encompassing/Law_Ledger_Local.csv")
jst = pd.read_csv(ROOT / "outputs/jst_panel_20261113/Mechanism_Ledger.csv")
jst = jst[(jst.Sample == "Main") & (jst.Family == "HuberRidgeFree")]
panels = [("U.S., penalized intercept\n(pp per month)", law[law.Sample == "US Eq7"], "A", "Actual"),
          ("Five markets, short rate\n(pp per three months)", law[law.Sample == "Five SR"], "A", "Actual"),
          ("JST, free intercept\n(pp per year)", jst, "A", "ActualShift")]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
for ax, (title, d, xc, yc) in zip(axes, panels):
    d = d[[xc, yc]].dropna()
    x, y = d[xc].to_numpy(), d[yc].to_numpy()
    a, b, r2 = fit(x, y)
    ax.scatter(x, y, s=2, alpha=0.25, color="0.25", linewidths=0, rasterized=True)
    lo, hi = np.percentile(np.r_[x, y], [0.2, 99.8])
    ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.8, ls="--")
    ax.plot([lo, hi], [a + b * lo, a + b * hi], color="black", lw=1)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_title(title, fontsize=8.5)
    ax.text(0.04, 0.95, f"slope {b:.2f}\n$R^2$ {r2:.2f}\nN {len(x):,}", transform=ax.transAxes, va="top", fontsize=7.5)
    ax.set_xlabel("Computed Huber location shift")
axes[0].set_ylabel("Realized level shift")
fig.tight_layout()
fig.savefig(OUT / "figure2_level_shift_fit.pdf", dpi=300)
print("fig1", [(p[0].split(chr(10))[0], round(fit(p[1][p[2]].dropna().to_numpy(), p[1].loc[p[1][p[2]].notna(), p[3]].to_numpy())[1], 3)) for p in panels])

# Figure 2: parts of the Huber-Ridge minus OLS forecast over time (2025 vintage)
dec = pd.read_csv(ROOT / "outputs/hao_wang_level_controls/Decomposition_Local.csv")
dec = dec[dec.Policy == "LiteralEq7"]
print("policies", pd.read_csv(ROOT / "outputs/hao_wang_level_controls/Decomposition_Local.csv", usecols=["Policy"]).Policy.unique())
m = dec.groupby("Date")[["InterceptShrink", "HuberLossLevel", "Slope"]].mean()
m.index = pd.PeriodIndex(m.index, freq="M").to_timestamp()
print("means", m.mean().round(3).to_dict())
r = m.rolling(120, min_periods=60).mean()
fig, ax = plt.subplots(figsize=(7.0, 2.6))
ax.plot(r.index, r.InterceptShrink, color="0.55", lw=1.2, label="(a) intercept penalty")
ax.plot(r.index, r.HuberLossLevel, color="black", lw=1.2, label="(b) Huber level")
ax.plot(r.index, r.Slope, color="black", lw=1.0, ls="--", label="(c) slope")
ax.axhline(0, color="0.8", lw=0.6)
ax.set_ylabel("pp per month, 10-year average")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "figure1_decomposition_over_time.pdf")
