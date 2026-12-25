"""
Deflated Sharpe ratio (Bailey & Lopez de Prado, 2014) and probabilistic Sharpe ratio  ->  Table 9 of the paper.

Inputs  (all produced by notebooks/Run_All_v4.ipynb, stored in the results workbook):
    sheet 'Val_LagSweep_ByFold'   validation Sharpe ratios of every (model, N_lag, fold)  -> variance of Sharpe across trials
    sheet 'Daily_Returns_BySeed'  daily test returns of every model and seed

Method
    * Trials: the 21 lag-by-model configurations evaluated on the validation folds (K = 21), or K = 111 when the
      90 Optuna trials (3 models x 30) are counted as well. The cross-trial variance of the annualised Sharpe ratio is
      estimated from the 21 mean-over-fold validation Sharpe ratios.
    * Benchmark Sharpe SR0 = sd * ((1-g) * Phi^-1(1-1/K) + g * Phi^-1(1-1/(K e))),  g = Euler-Mascheroni constant.
    * DSR = Phi( (SR - SR0) sqrt(T-1) / sqrt(1 - skew*SR + (kurt-1)/4 * SR^2) ),  daily (non-annualised) units.
    * Computed for every seed and averaged over seeds. PSR vs 0 uses SR0 = 0.

Usage:  python analysis/deflated_sharpe.py --workbook results/SET50_results_v4.xlsx
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

EULER = 0.5772156649015329
TD = 252
MODELS = ["RF", "LSTM", "Transformer"]
SEEDS = ["s9", "s42", "s123"]


def expected_max_sharpe(sd_trials_ann, n_trials):
    """benchmark (annualised) Sharpe ratio expected from n_trials unskilled trials"""
    return sd_trials_ann * ((1 - EULER) * norm.ppf(1 - 1 / n_trials) + EULER * norm.ppf(1 - 1 / (n_trials * np.e)))


def prob_sharpe(r, sr0_ann=0.0):
    """probability that the true Sharpe ratio exceeds sr0_ann (annualised), allowing for skewness and kurtosis"""
    r = np.asarray(r, float)
    T = len(r)
    sr = r.mean() / r.std(ddof=1)
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    sr0 = sr0_ann / np.sqrt(TD)
    return float(norm.cdf((sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)))


def run(workbook, cost_after=0.0020, k_small=21, k_large=111):
    val = pd.read_excel(workbook, sheet_name="Val_LagSweep_ByFold")
    val["Sharpe0"] = np.sqrt(TD) * val.Mean / val.Std                    # zero risk-free rate, as in the paper (the sheet's Sharpe column subtracts 0.0003/day)
    cfg_sharpe = val.groupby(["Model", "N_LAGS"]).Sharpe0.mean()         # 21 configurations
    assert len(cfg_sharpe) == k_small, f"expected {k_small} validation configurations, found {len(cfg_sharpe)}"
    sd = cfg_sharpe.std(ddof=1)
    sr0 = {k: expected_max_sharpe(sd, k) for k in (k_small, k_large)}
    daily = pd.read_excel(workbook, sheet_name="Daily_Returns_BySeed")
    rows = []
    for m in MODELS:
        gross = [daily[f"{m}_{s}"].values for s in SEEDS]
        net = [g - cost_after for g in gross]
        rows.append({
            "Model": m,
            f"DSR before cost, K={k_small}": np.mean([prob_sharpe(r, sr0[k_small]) for r in gross]),
            f"DSR before cost, K={k_large}": np.mean([prob_sharpe(r, sr0[k_large]) for r in gross]),
            "PSR vs 0, after 0.20%/day": np.mean([prob_sharpe(r, 0.0) for r in net]),
            f"DSR after 0.20%/day, K={k_small}": np.mean([prob_sharpe(r, sr0[k_small]) for r in net]),
        })
    return pd.DataFrame(rows).set_index("Model"), sr0, sd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workbook", default="results/SET50_results_v4.xlsx")
    ap.add_argument("--out", default="results/deflated_sharpe.csv")
    a = ap.parse_args()
    tab, sr0, sd = run(a.workbook)
    print(f"SD of validation Sharpe across the 21 configurations (annualised): {sd:.3f}")
    print({k: round(v, 3) for k, v in sr0.items()}, "<- benchmark Sharpe ratios for K=21 and K=111")
    pd.set_option("display.width", 200)
    print(tab.round(3).to_string())
    tab.round(4).to_csv(a.out)
