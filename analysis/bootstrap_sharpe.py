"""
Moving-block bootstrap of the Sharpe ratios and of Sharpe differences (Table 9, 'Sharpe before cost [95% interval]'),
and the standard deviation of the Sharpe ratio across seeds (Table 9, last row).

Statistic: for every resample the SAME block indices are applied to all seeds of a model; the Sharpe ratio is computed
for each seed and then averaged over the seeds. This is the paper's definition (mean over seeds of the per-seed Sharpe
ratio). It differs from the sheet `Bootstrap_CI` of the notebook workbook, which bootstraps the seed-averaged return
series (Sharpe 1.84 / 1.97 / 3.11).

Moving blocks of 20 days (Kuensch, 1989), 2,000 resamples. Interval limits move by a few hundredths with the random seed.

Usage:  python analysis/bootstrap_sharpe.py --workbook results/SET50_results_v4.xlsx
"""
import argparse
import numpy as np
import pandas as pd

MODELS = ["RF", "LSTM", "Transformer"]


def sharpe(x):
    return np.sqrt(252) * x.mean(0) / x.std(0, ddof=1)


def run(workbook, block=20, n_boot=2000, seed=1, cost=0.0):
    d = pd.read_excel(workbook, "Daily_Returns_BySeed").set_index("Date")
    R = {m: d[[c for c in d.columns if c.startswith(m + "_s")]].values - cost for m in MODELS}
    n = len(d)
    nb = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    point = {m: sharpe(R[m]).mean() for m in MODELS}
    sd = {m: sharpe(R[m]).std(ddof=1) for m in MODELS}
    boot = np.empty((n_boot, len(MODELS)))
    for b in range(n_boot):
        starts = rng.integers(0, n - block + 1, nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        boot[b] = [sharpe(R[m][idx]).mean() for m in MODELS]
    rows = []
    for i, m in enumerate(MODELS):
        lo, hi = np.percentile(boot[:, i], [2.5, 97.5])
        rows.append(dict(item=m, estimate=point[m], ci_low=lo, ci_high=hi, sd_across_seeds=sd[m]))
    for a, b_, name in ((2, 0, "Transformer - RF"), (2, 1, "Transformer - LSTM"), (0, 1, "RF - LSTM")):
        diff = boot[:, a] - boot[:, b_]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append(dict(item=name, estimate=point[MODELS[a]] - point[MODELS[b_]], ci_low=lo, ci_high=hi,
                         sd_across_seeds=np.nan))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workbook", default="results/SET50_results_v4.xlsx")
    ap.add_argument("--out", default="results/bootstrap_sharpe.csv")
    a = ap.parse_args()
    df = run(a.workbook)
    print(df.round(3).to_string(index=False))
    df.round(4).to_csv(a.out, index=False)
