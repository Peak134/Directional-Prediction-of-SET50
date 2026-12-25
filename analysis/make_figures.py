"""
Regenerates Figures 2, 4, 6, 7, 8 and 9 of the paper from the result files.
(Figures 1 and 3 are diagrams; Figures 5 and 10 are produced from the same workbooks / the daily/ folder and are not scripted here.)

    Figure 2   training / validation / test periods of the ten folds
    Figure 4   validation pick accuracy and Sharpe ratio by N_lag (heatmap)            <- Val_LagSweep_ByFold
    Figure 6   cumulative return before cost, with the SET50 Index and zero return    <- Daily_Returns (+ index csv)
    Figure 7   cumulative return after a 0.20%/day cost                               <- Daily_Returns (+ index csv)
    Figure 8   cumulative return after a 0.80%/day cost (log scale)                   <- Daily_Returns (+ index csv)
    Figure 9   Sharpe ratio by test year (mean over seeds, error bars = SD over seeds) <- final_test_by_year.csv

Usage:  python analysis/make_figures.py --workbook results/SET50_results_v4.xlsx --by-year results/final_test_by_year.csv \
            --index data/SET50_index_history.csv --out results/figures
The index file is optional (licensed data); without it the SET50 line is omitted from Figures 6-8.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

COL = {"RF": "#d9825f", "LSTM": "#5b8db8", "Transformer": "#4f7f55"}
NAME = {"RF": "Random Forest", "LSTM": "LSTM", "Transformer": "Transformer"}
ORDER = ["RF", "LSTM", "Transformer"]


def fig2(out):
    rows = [("Val %d" % y, y - 4, y, "val") for y in (2016, 2017, 2018)] + [("Test %d" % y, y - 4, y, "test") for y in range(2019, 2026)]
    c = {"train": "#a0b3d4", "val": "#ebc462", "test": "#5b8c5e"}
    fig, ax = plt.subplots(figsize=(10, 4.0))
    for i, (lab, s, y, k) in enumerate(rows):
        ax.barh(i, 4, left=s, height=0.6, color=c["train"]); ax.barh(i, 1, left=y, height=0.6, color=c[k])
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xticks(range(2012, 2026)); ax.set_xlim(2011.9, 2026.1)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(color=c["train"], label="Train (4 years)"), Patch(color=c["val"], label="Validation year (select $N_{lag}$ & Optuna)"),
                       Patch(color=c["test"], label="Test year (untouched)")], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(); fig.savefig(out + "/figure2_folds_timeline.png", dpi=400); plt.close(fig)


def fig4(wb, out):
    d = pd.read_excel(wb, sheet_name="Val_LagSweep_ByFold")
    d["Sharpe"] = np.sqrt(252) * d.Mean / d.Std      # zero risk-free rate, as in the paper (the stored column subtracts 0.0003/day)
    lags = sorted(d.N_LAGS.unique()); sel = {}
    for m in ORDER:
        sel[m] = d[d.Model == m].groupby("N_LAGS").CombinedPickAcc.mean().idxmax()      # selection rule: highest mean validation pick accuracy
    plt.rcParams["font.family"] = "serif"
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.3))
    for ax, (col, title, fmt, vmin, vmax) in zip(axs, [("CombinedPickAcc", "Combined pick accuracy (chance = 0.50)", "{:.3f}", 0.50, 0.57), ("Sharpe", "Sharpe ratio (before cost)", "{:.2f}", 0.9, 4.2)]):
        M = np.array([[d[(d.Model == m) & (d.N_LAGS == l)][col].mean() for l in lags] for m in ORDER])
        S = np.array([[d[(d.Model == m) & (d.N_LAGS == l)][col].std(ddof=1) for l in lags] for m in ORDER])
        ax.imshow(M, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(len(ORDER)):
            for j in range(len(lags)):
                c = "white" if (M[i, j] - vmin) / (vmax - vmin) > 0.62 else "black"
                ax.text(j, i - 0.1, fmt.format(M[i, j]), ha="center", va="center", fontsize=10, color=c)
                ax.text(j, i + 0.27, "±" + fmt.format(S[i, j]), ha="center", va="center", fontsize=7, color=c)
            ax.add_patch(Rectangle((lags.index(sel[ORDER[i]]) - .5, i - .5), 1, 1, fill=False, ec="#c0392b", lw=2.4))
        ax.set_xticks(range(len(lags))); ax.set_xticklabels(lags); ax.set_yticks(range(3)); ax.set_yticklabels([NAME[m] for m in ORDER])
        ax.set_xlabel(r"$N_{lag}$ (trading days)"); ax.set_title(title, fontsize=11)
        for s in ax.spines.values(): s.set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout()
    fig.text(0.5, -0.04, "Mean ± SD over the three validation folds (2016, 2017, 2018). Red frame: lag selected by validation pick accuracy.", ha="center", fontsize=8.5)
    fig.savefig(out + "/figure4_nlag_heatmap.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    plt.rcParams["font.family"] = "sans-serif"


def cumulative(wb, index_csv, cost, log, fn):
    plt.rcParams["font.family"] = "serif"
    dr = pd.read_excel(wb, sheet_name="Daily_Returns"); dr["Date"] = pd.to_datetime(dr["Date"]); dr = dr.set_index("Date")
    X = pd.DatetimeIndex([dr.index[0] - pd.Timedelta(days=1)]).append(dr.index)
    fig, ax = plt.subplots(figsize=(9, 4))
    for m in ORDER:
        ax.plot(X, np.r_[1, np.cumprod(1 + dr[m].values - cost)], color=COL[m], lw=1.6, label=NAME[m])
    if index_csv and os.path.exists(index_csv):
        ix = pd.read_csv(index_csv, encoding="utf-8-sig"); ix.columns = ["date", "close", "open", "high", "low", "vol", "chg"]
        ix["date"] = pd.to_datetime(ix["date"], format="%m/%d/%Y")
        ix["close"] = pd.to_numeric(ix["close"].astype(str).str.replace(",", ""), errors="coerce")
        r = ix.set_index("date").sort_index()["close"].pct_change().reindex(dr.index).fillna(0).values
        ax.plot(X, np.r_[1, np.cumprod(1 + r)], color="#555555", lw=1.6, label="SET50 Index (price, close to close)")
    else:
        print("index csv not found -> SET50 line omitted")
    ax.axhline(1, color="black", ls="--", lw=0.8, label="Zero-return (cash) benchmark")
    if log: ax.set_yscale("log")
    ax.set_ylabel("Growth of 1 THB" + (" (log scale)" if log else "")); ax.grid(alpha=.3)
    ax.legend(fontsize=9, loc="lower left" if log else ("upper left" if cost == 0 else "upper right"))
    fig.tight_layout(); fig.savefig(fn, dpi=600); plt.close(fig); plt.rcParams["font.family"] = "sans-serif"


def fig9(by_year, out):
    plt.rcParams["font.family"] = "serif"
    d = pd.read_csv(by_year)
    g = d.groupby(["Model", "Year"]).Sharpe.agg(["mean", "std"]).reset_index()
    years = sorted(d.Year.unique()); w = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.4))
    for k, m in enumerate(ORDER):
        s = g[g.Model == m].set_index("Year").loc[years]
        ax.bar(np.arange(len(years)) + (k - 1) * w, s["mean"], w, yerr=s["std"], capsize=2.5, color=COL[m], label=NAME[m], error_kw=dict(lw=1.2))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(years))); ax.set_xticklabels(years); ax.set_ylabel("Sharpe ratio before cost (mean over seeds)")
    ax.grid(alpha=.3); ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(out + "/figure9_sharpe_by_year.png", dpi=300); plt.close(fig); plt.rcParams["font.family"] = "sans-serif"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workbook", default="results/SET50_results_v4.xlsx"); ap.add_argument("--by-year", default="results/final_test_by_year.csv")
    ap.add_argument("--index", default="data/SET50_index_history.csv"); ap.add_argument("--out", default="results/figures")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    fig2(a.out); fig4(a.workbook, a.out)
    cumulative(a.workbook, a.index, 0.0, False, a.out + "/figure6_cumret_before_cost.png")
    cumulative(a.workbook, a.index, 0.0020, False, a.out + "/figure7_cumret_after_0p20pct.png")
    cumulative(a.workbook, a.index, 0.0080, True, a.out + "/figure8_cumret_after_0p80pct.png")
    fig9(a.by_year if os.path.exists(a.by_year) else None, a.out)
    print("figures written to", a.out)
