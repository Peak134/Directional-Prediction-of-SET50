"""
Benchmarks for the SET50 long-short study (as in Ghosh, Neufeld and Sahoo, 2022):

  1. Zero-return (cash) benchmark  : Sharpe ratio and mean of zero by construction.
  2. Equal-weight (EW) universe    : every day buy all eligible stocks of the fold universe at the open, sell at the close
                                     (long-only, daily rebalanced). Used as (a) a benchmark row and (b) the market factor
                                     in the beta/alpha regressions.
  3. SET50 Index (price index)     : close-to-close, long-only, passive market reference.

Also: market-adjusted alpha and beta of each model (OLS, Newey-West standard errors, 5 lags), estimated for every seed
and averaged over seeds (as in Table 10 of the paper), before cost and after the 0.20%/day cost.

Usage:
    python benchmarks/benchmark_ew_set50.py --data data --results results --out results
The licensed price files SET50_Open.xlsx / SET50_Close.xlsx and the index csv must be placed in --data
(see data/README_data.md).
"""
import re, json, argparse, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

CFG = dict(
    data_dir="data", results_dir="results", out_dir="results",
    list_file="SET50_List.xlsx", open_file="SET50_Open.xlsx", close_file="SET50_Close.xlsx",
    index_csv="SET50_index_history.csv",
    strategy_xlsx="SET50_results_v4.xlsx",
    test_start="2019-01-02", test_end="2025-12-31",
    universe="dec_snapshot",          # constituents of December of the previous year, fixed for the year
    cost_per_day=[0.0, 0.0020, 0.0080],   # 0.20% = 4 x 0.05% per trade (Ghosh et al.), 0.80% = 4 x 0.20% (retail)
    gap_limit=0.31,                   # |overnight gap| above this = corporate action (SET daily limit is +-30%)
    bias_window=20, bias_thresh=0.05, # persistent open/close inconsistency flag (rolling 20d mean |IR| > 5%)
    hac_lags=5,
)
TD = 252


def load_data(c):
    p = c["data_dir"] + "/"
    L = pd.read_excel(p + c["list_file"])
    O = pd.read_excel(p + c["open_file"], index_col=0, parse_dates=True)
    C = pd.read_excel(p + c["close_file"], index_col=0, parse_dates=True)
    return L, O, C


def map_names(L, cols):
    """constituent-list ticker -> price-file column (handles e.g. SCB -> SCB(SCBB))."""
    tok = {col: set(re.findall(r"[A-Z0-9]+", col)) for col in cols}
    m = {}
    for n in set(L.values.ravel().astype(str)):
        if n in tok:
            m[n] = n
            continue
        hit = [col for col, t in tok.items() if n in t] or [col for col in cols if col.startswith(n)]
        if hit:
            m[n] = hit[0]
    return m


def members_by_date(L, m, dates, mode):
    colmap = {pd.Timestamp(cn): [m[x] for x in L[cn].astype(str) if x in m] for cn in L.columns}
    out = {}
    for d in dates:
        key = pd.Timestamp(d.year - 1, 12, 1) if mode == "dec_snapshot" else pd.Timestamp(d.year, d.month, 1)
        if key not in colmap:
            key = max(k for k in colmap if k <= key)
        out[d] = colmap[key]
    return out


def clean_intraday(O, C, c):
    """intraday return IR = C/O - 1 with the same cleaning rules as the strategy (flagged stock-days -> NaN)."""
    IRraw = C / O - 1
    roll = IRraw.rolling(c["bias_window"], min_periods=c["bias_window"] // 2).mean()
    bias = roll.abs() > c["bias_thresh"]
    return IRraw.mask(bias | O.isna() | C.isna() | (O <= 0))


def sharpe(r):
    r = pd.Series(r).dropna()
    return np.nan if r.std(ddof=1) == 0 else r.mean() / r.std(ddof=1) * np.sqrt(TD)


def mdd(r):
    w = np.r_[1.0, np.cumprod(1 + np.asarray(pd.Series(r).fillna(0.0)))]
    return float((w / np.maximum.accumulate(w) - 1).min())


def summarize(r, name):
    r = pd.Series(r).dropna()
    w = float(np.prod(1 + r))
    return dict(Series=name, N=len(r), Mean_daily=r.mean(), SD_daily=r.std(ddof=1), Sharpe=sharpe(r),
                Cum_return=w - 1, MaxDD=mdd(r), Share_pos=(r > 0).mean())


def ols_hac(y, x, L):
    """y = a + b x + e, Newey-West (Bartlett) standard errors."""
    y = np.asarray(y, float); X = np.column_stack([np.ones(len(y)), np.asarray(x, float)])
    XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; e = y - X @ b
    u = X * e[:, None]; S = u.T @ u
    for l in range(1, L + 1):
        G = u[l:].T @ u[:-l]; S += (1 - l / (L + 1)) * (G + G.T)
    se = np.sqrt(np.diag(XtXi @ S @ XtXi))
    r2 = 1 - (e @ e) / (((y - y.mean()) ** 2).sum())
    return b, se, b / se, r2


def read_index(c):
    d = pd.read_csv(c["data_dir"] + "/" + c["index_csv"], encoding="utf-8-sig")
    d.columns = ["date", "close", "open", "high", "low", "vol", "chg"]
    d["date"] = pd.to_datetime(d["date"], format="%m/%d/%Y")
    d["close"] = pd.to_numeric(d["close"].astype(str).str.replace(",", ""), errors="coerce")
    return d.set_index("date").sort_index()


def main(c=CFG):
    L, O, C = load_data(c)
    m = map_names(L, O.columns)
    dates = O.loc[c["test_start"]:c["test_end"]].index
    mem = members_by_date(L, m, dates, c["universe"])
    IR = clean_intraday(O, C, c)

    sx = pd.read_excel(c["results_dir"] + "/" + c["strategy_xlsx"], sheet_name="Daily_Returns_BySeed")
    sx["Date"] = pd.to_datetime(sx["Date"]); sx = sx.set_index("Date")
    dates = dates.intersection(sx.index); sx = sx.loc[dates]

    # equal-weight universe, intraday, long-only
    A = pd.Series({d: IR.loc[d, mem[d]].mean() for d in dates})
    n_elig = pd.Series({d: IR.loc[d, mem[d]].notna().sum() for d in dates})
    idx = read_index(c)
    idx_cc = idx["close"].pct_change().reindex(dates)

    models = ["RF", "LSTM", "Transformer"]
    seeds = sorted({k.split("_")[-1] for k in sx.columns})
    rows = []
    for cost in c["cost_per_day"]:
        for mname in models:
            per_seed = [summarize(sx[f"{mname}_{s}"] - cost, mname) for s in seeds]
            r = {k: np.mean([d[k] for d in per_seed]) for k in per_seed[0] if k not in ("Series", "N")}
            r.update(Series=mname, Cost_per_day=cost); rows.append(r)
        if cost == 0.0:
            for nm, s in [("EW universe (long-only, intraday)", A), ("SET50 Index (price, close-to-close)", idx_cc)]:
                r = summarize(s, nm); r["Cost_per_day"] = 0.0; rows.append(r)
            r = dict(Series="Zero-return (cash)", Cost_per_day=0.0, Mean_daily=0.0, SD_daily=0.0, Sharpe=0.0,
                     Cum_return=0.0, MaxDD=0.0, Share_pos=0.0); rows.append(r)
    summ = pd.DataFrame(rows)

    reg = []
    for cost in c["cost_per_day"]:
        for mname in models:
            res = []
            for s in seeds:
                y = (sx[f"{mname}_{s}"] - cost); ok = y.notna() & A.notna()
                b, se, t, r2 = ols_hac(y[ok], A[ok], c["hac_lags"])
                res.append([b[0] * 100, t[0], b[1], t[1], r2])
            a = np.mean(res, axis=0)
            reg.append(dict(Series=mname, Cost_per_day=cost, alpha_pct_per_day=a[0], t_alpha=a[1],
                            beta_EW=a[2], t_beta=a[3], R2=a[4], N=int(ok.sum())))
    reg = pd.DataFrame(reg)
    return dict(summ=summ, reg=reg, A=A, n_elig=n_elig.describe())


def export(o, c=CFG):
    out = c["out_dir"] + "/"
    with pd.ExcelWriter(out + "benchmark_ew_set50_results.xlsx", engine="openpyxl") as w:
        o["summ"].to_excel(w, "Summary", index=False)
        o["reg"].to_excel(w, "Alpha_beta_vs_EW", index=False)
        o["n_elig"].to_frame("Eligible_stocks_per_day").to_excel(w, "Universe_counts")
        o["A"].to_frame("EW_universe_intraday").to_excel(w, "EW_daily_returns")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=CFG["data_dir"]); ap.add_argument("--results", default=CFG["results_dir"])
    ap.add_argument("--out", default=CFG["out_dir"])
    a = ap.parse_args()
    CFG.update(data_dir=a.data, results_dir=a.results, out_dir=a.out)
    res = main(CFG)
    export(res, CFG)
    pd.set_option("display.width", 250)
    print(res["summ"].round(4).to_string()); print(res["reg"].round(4).to_string())
