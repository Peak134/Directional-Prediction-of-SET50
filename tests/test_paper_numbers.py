"""
Checks that the code in this repository reproduces numbers printed in the paper.
Run from the repository root:   python tests/test_paper_numbers.py     (or: pytest tests)
The benchmark test needs the licensed price files in data/ and is skipped when they are missing.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
ROOT = os.path.join(os.path.dirname(__file__), "..")
WB = os.path.join(ROOT, "results", "SET50_results_v4.xlsx")


def test_deflated_sharpe_table9():
    import deflated_sharpe as ds
    tab, sr0, sd = ds.run(WB)
    assert abs(sr0[21] - 1.20) < 0.01 and abs(sr0[111] - 1.61) < 0.01
    exp = {"RF": (0.912, 0.634, 0.030, 0.000), "LSTM": (0.916, 0.659, 0.066, 0.000), "Transformer": (0.999, 0.995, 0.785, 0.022)}
    for m, vals in exp.items():
        got = tuple(tab.loc[m].round(3))
        assert abs(got[0] - vals[0]) < 0.002 or (m == "Transformer" and got[0] >= 0.999), (m, got)
        for g, v in zip(got[1:], vals[1:]):
            assert abs(g - v) < 0.002, (m, got, vals)


def test_sharpe_tables_5_to_7():
    """gross / 0.20% / 0.80% Sharpe ratios (mean over seeds of the per-seed Sharpe ratio)"""
    import pandas as pd, numpy as np
    d = pd.read_excel(WB, sheet_name="Daily_Returns_BySeed")
    sh = lambda r: r.mean() / r.std(ddof=1) * np.sqrt(252)
    exp = {0.0: {"RF": 1.745, "LSTM": 1.778, "Transformer": 2.698}, 0.002: {"RF": -0.727, "LSTM": -0.633, "Transformer": 0.341},
           0.008: {"RF": -8.144, "LSTM": -7.866, "Transformer": -6.729}}
    for cost, e in exp.items():
        for m, v in e.items():
            got = np.mean([sh(d[f"{m}_{s}"] - cost) for s in ("s9", "s42", "s123")])
            assert abs(got - v) < 0.005, (cost, m, got, v)


def test_bootstrap_table9():
    import bootstrap_sharpe as bs
    df = bs.run(WB).set_index("item")
    exp = {"RF": (1.74, 0.94, 2.52), "LSTM": (1.78, 0.91, 2.64), "Transformer": (2.70, 1.97, 3.40),
           "Transformer - RF": (0.95, 0.28, 1.57), "Transformer - LSTM": (0.92, 0.20, 1.60)}
    for k, (e, lo, hi) in exp.items():     # point estimates exact; interval limits within resampling noise
        assert abs(df.loc[k, "estimate"] - e) < 0.006, k
        assert abs(df.loc[k, "ci_low"] - lo) < 0.1 and abs(df.loc[k, "ci_high"] - hi) < 0.1, (k, df.loc[k].round(2).to_dict())
    sd = {m: round(df.loc[m, "sd_across_seeds"], 2) for m in ("RF", "LSTM", "Transformer")}
    assert sd == {"RF": 0.10, "LSTM": 0.17, "Transformer": 0.23}, sd


def test_benchmarks_and_alpha():
    data = os.path.join(ROOT, "data")
    need = ["SET50_Open.xlsx", "SET50_Close.xlsx", "SET50_index_history.csv"]
    if not all(os.path.exists(os.path.join(data, f)) for f in need):
        print("skipped: licensed price files not found in data/"); return
    import benchmark_ew_set50 as b
    cfg = dict(b.CFG, data_dir=data, results_dir=os.path.join(ROOT, "results"), out_dir=os.path.join(ROOT, "results"))
    o = b.main(cfg)
    s = o["summ"].set_index("Series")
    assert abs(s.loc["EW universe (long-only, intraday)", "Sharpe"] - (-1.143)) < 0.002
    assert abs(s.loc["SET50 Index (price, close-to-close)", "Sharpe"] - (-0.094)) < 0.002
    r = o["reg"]; g = r[r.Cost_per_day == 0.0].set_index("Series")
    assert abs(g.loc["Transformer", "alpha_pct_per_day"] - 0.239) < 0.002 and abs(g.loc["RF", "beta_EW"] - 0.08) < 0.005


if __name__ == "__main__":
    for t in (test_deflated_sharpe_table9, test_sharpe_tables_5_to_7, test_bootstrap_table9, test_benchmarks_and_alpha):
        t(); print("ok:", t.__name__)
