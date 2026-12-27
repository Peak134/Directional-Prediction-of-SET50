# Can a machine pick tomorrow's winners?

### Directional Prediction of SET50 Index Stock Prices Using Random Forest, LSTM and Transformer

![What the best model made of 1 THB: 43.3 THB with no trading costs, 1.46 THB at 0.20% a day, 0.00005 THB at 0.80% a day](docs/images/banner.png)

We gave three machine-learning models the same job: every morning, look at the 50 largest stocks in Thailand and say which will do better than the rest **today**. Then we tested them on seven years they had never seen.

They really did find a signal. **Trading costs ate almost all of it.** This repository holds the code and results behind the paper, and this page tells its story.

> **The short version**
> - The **Transformer** won, with a Sharpe ratio of **2.70** before costs, against 1.78 for the LSTM and 1.74 for the Random Forest.
> - At a cost of **0.20% a day**, only the Transformer stays above zero (0.34), and that is too small to tell apart from luck.
> - At **0.80% a day**, every model loses practically everything.

**Chapters:** [1. The game](#1-the-game) · [2. The clues](#2-the-clues) · [3. The contestants](#3-the-contestants) · [4. The rules](#4-the-rules-no-peeking) · [5. The triumph](#5-the-triumph) · [6. The twist](#6-the-twist) · [7. The moral](#7-the-moral) · [Run it yourself](#run-it-yourself)

---

## 1. The game

Guessing whether the whole market will rise is hard. So we ask an easier question: **which stocks will beat the others?**

![One trading day: score every stock, rank them, buy the top 5 and short the bottom 5 at the open, exit everything at the close](docs/images/trading_day.png)

Buying a stock (*going long*) earns money when it rises. *Shorting* a stock earns money when it falls. Doing both at once means we mostly don't care where the market goes, only whether the top five beat the bottom five.

## 2. The clues

The models see no news, no company accounts and no expert opinions. They only see how each stock moved on previous days.

![Each past day becomes three returns: overnight (close to next open), intraday (open to close) and close to close](docs/images/features.png)

From these numbers, a model answers one yes-or-no question for each stock: *will its intraday return today be above the median of the group?*

<details>
<summary><b>See how the days are lined up for the models</b></summary>
<br>

Each row is one training example: a run of past days (pink), then the day to predict (blue). The window slides forward one day at a time.

![Sliding windows of past days, each followed by the target day](results/figures/figure3_sequence_structure.png)

</details>

## 3. The contestants

![Random Forest looks back 120 trading days, LSTM 30, Transformer 20](docs/images/contestants.png)

How far back should each model look? We didn't guess. We tried seven window lengths on the 2016-2018 data and kept the one with the most accurate picks (red frames).

![Heatmap of validation pick accuracy and Sharpe ratio for each model and look-back window](results/figures/figure4_nlag_heatmap.png)

Here is the whole pipeline, from raw prices to trades:

![Pipeline: features, labels and training, then prediction, then long the 5 highest and short the 5 lowest](results/figures/figure1_conceptual_framework.png)

## 4. The rules: no peeking

It is easy to look brilliant when you have already seen the answers. So each model learns from four years, is tested on the **next** year, then moves forward one year and repeats.

![Rolling timeline: four training years followed by one validation or test year, from 2012 to 2025](results/figures/figure2_folds_timeline.png)

- 🔵 **Train:** learn from four years of history.
- 🟡 **Validation, 2016-2018:** choose every setting here.
- 🟢 **Test, 2019-2025:** settings are locked. These years are used only to keep score.

Neural networks also depend on a random starting point, so we ran everything with three different seeds. One lucky run can't carry the result.

## 5. The triumph

First, how often were the picks right?

![Pick accuracy: Random Forest 53.7%, LSTM 53.1%, Transformer 54.3%, against 50% for a coin flip](docs/images/coin_flip.png)

That looks disappointing. But a tiny edge, repeated ten times a day for 1,698 trading days, adds up. **Before costs**, 1 THB grew to about 43 THB with the Transformer, while the SET50 index lost about 20%:

![Growth of 1 THB before costs: the Transformer passes 40 THB, Random Forest and LSTM reach about 10 THB, the SET50 index ends below 1](results/figures/figure6_cumret_before_cost.png)

The Transformer also wins on the **Sharpe ratio**, which measures return per unit of risk (higher is better). Its lead over both rivals is statistically significant:

| Before costs, 2019-2025 | Random Forest | LSTM | Transformer |
|---|:---:|:---:|:---:|
| **Sharpe ratio** | 1.74 | 1.78 | **2.70** |
| 95% confidence interval | 0.95 to 2.57 | 0.89 to 2.67 | 2.01 to 3.38 |
| Average return per day | 0.14% | 0.15% | **0.23%** |
| Winning days | 56.3% | 56.2% | **59.0%** |
| Worst fall from a peak | 32% | 42% | **21%** |

**Was every year this good?** No. All three averaged a positive Sharpe ratio every year, but most of the best results came early, and the Transformer did not win every time.

![Sharpe ratio before costs for each model in each test year from 2019 to 2025](results/figures/figure9_sharpe_by_year.png)

**Where did the money come from?** Mostly from shorting.

![Growth of the long and short legs for each model: the short legs grow strongly while the long legs stay near or below 1](results/figures/figure10_long_short_legs.png)

There is a reason. Over these years, SET50 stocks tended to *fall* between the open and the close: simply holding all of them during trading hours lost 71% before costs. That helped the short side and hurt the long side.

## 6. The twist

So far, trading has been free. In real life it never is, and this strategy replaces its whole portfolio **every single day**.

![Sharpe ratio against daily trading cost: Random Forest breaks even at 0.14% a day, LSTM at 0.15%, Transformer at 0.23%](docs/images/cost_cliff.png)

The Transformer earns 0.23% on an average day, so that is also the most it can afford to pay. The other two run out at about 0.15%.

**At 0.20% a day**, the Transformer peaks in 2021, then slides for years. The other two lose more than 60%.

![Growth of 1 THB at a cost of 0.20% a day: only the Transformer ends above 1](results/figures/figure7_cumret_after_0p20pct.png)

**At 0.80% a day**, there is nothing left. Each step down on this chart means losing 90% of what remained.

![Growth of 1 THB at a cost of 0.80% a day on a log scale: all three models fall close to zero](results/figures/figure8_cumret_after_0p80pct.png)

| Sharpe ratio | Random Forest | LSTM | Transformer |
|---|:---:|:---:|:---:|
| No costs | 1.74 | 1.78 | **2.70** |
| 0.20% a day | -0.73 | -0.63 | **0.34** |
| 0.80% a day | -8.14 | -7.87 | **-6.73** |

Could the surviving 0.34 be real? We can't say so. After allowing for how many configurations were tried, the evidence is very weak (deflated Sharpe ratio of 0.02, where values near 1 are convincing).

## 7. The moral

1. **There is a signal.** Past prices alone say something about which SET50 stocks will do better today.
2. **The model matters.** The Transformer beat the LSTM and the Random Forest by a clear margin before costs.
3. **A signal is not a profit.** An edge of 0.23% a day disappears once trading costs about as much.

> ⚠️ This is a research backtest, not investment advice. It assumes every trade fills at the exact opening or closing price and that every stock can always be shorted.

---

## Run it yourself

### Quick look: no GPU and no price data needed

The daily results are already in the repository, so you can recompute the statistics and redraw figures in seconds:

```bash
git clone https://github.com/Peak134/Directional-Prediction-of-SET50.git
cd Directional-Prediction-of-SET50
pip install numpy pandas scipy matplotlib openpyxl

python analysis/bootstrap_sharpe.py        # confidence intervals
python analysis/deflated_sharpe.py         # luck-adjusted Sharpe ratios
mkdir -p my_figures
python analysis/make_figures.py --out my_figures
```

> Keep the `--out my_figures` part. Without the licensed index file, the script leaves out the SET50 line and would overwrite the published Figures 6-8.

### Full experiment: GPU, many hours

1. Rebuild the price files by following [`data/README_data.md`](data/README_data.md). Investing.com does not allow them to be shared here.
2. Open [`notebooks/Run_All_v4.ipynb`](notebooks/Run_All_v4.ipynb) in Google Colab, choose a GPU and click **Run all**. If it disconnects, run it again and it resumes.

Full instructions are in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

### What's where

| Folder | What you'll find |
|---|---|
| [`notebooks/`](notebooks) | The full pipeline: choose windows, tune, test, export |
| [`analysis/`](analysis) | Confidence intervals, deflated Sharpe ratios, paper figures and the images on this page |
| [`benchmarks/`](benchmarks) | Comparison with the SET50 index and an equal-weight portfolio |
| [`data/`](data) | Stock lists and instructions for rebuilding the prices |
| [`results/`](results) | Every number, table and figure in the paper |

## For researchers

<details>
<summary><b>Experimental design</b></summary>
<br>

- **Features:** intraday (IR), close-to-close (CR) and overnight (OR) returns of days t-1 to t-N_lag. Nothing from day t is used.
- **Label:** 1 if the stock's intraday return on day t is above that day's median across the fold's 50 stocks. Ties count as 0, so the long and short accuracies in Figure 5 should not each be compared with exactly 50%.
- **Stock universe:** SET50 members as of December of the year before each validation or test year.
- **Training:** rolling 4-year window, retrained every year. N_lag and the hyperparameters (Optuna, 30 trials per model) are chosen on 2016-2018 only.
- **Test:** 2019-2025, with seeds 9, 42 and 123.
- **Returns:** the long and short legs are added together. Costs of 0.20% and 0.80% are subtracted from each day's return.
- **Sharpe ratio:** annualised with √252 and a zero risk-free rate.
- **Reference series** (as in Ghosh et al., 2022): zero return, the equal-weight universe (open to close, long-only) and the SET50 price index. Alpha and beta are measured against the equal-weight universe.

![Test Sharpe ratios with confidence intervals and seeds, and accuracy by type of pick](results/figures/figure5_test_sharpe_and_accuracy.png)

</details>

<details>
<summary><b>Why some files show a Sharpe ratio of 3.11 instead of 2.70</b></summary>
<br>

There are two ways to average over the three seeds:

| Method | Random Forest | LSTM | Transformer | Where |
|---|:---:|:---:|:---:|---|
| **Mean of the per-seed Sharpe ratios** (used in the paper) | 1.74 | 1.78 | 2.70 | `results/tables/`, `bootstrap_sharpe.csv` |
| Sharpe ratio of the seed-averaged daily returns | 1.84 | 1.97 | 3.11 | Workbook sheets `Sharpe_By_Cost`, `Metrics_By_Cost` (`mean_over_seeds`) and `Bootstrap_CI` |

The second is higher because averaging the seeds cancels out some model noise. The growth charts, including the 43.3 THB in the banner, also use the seed-averaged daily returns.

</details>

<details>
<summary><b>From paper to code: where each table and figure comes from</b></summary>
<br>

| Paper | Produced by | Inputs or outputs |
|---|---|---|
| Tables 1-4 (hyperparameters, Optuna) | Notebook Steps 2-3 | Sheets `Config`, `Optuna_Trials` |
| Tables 5-7 (before and after costs) | `results/tables/table5_*.csv`, `table6_*.csv`, `table7_*.csv` (per seed; the paper reports the mean) | `results/final_test_by_year.csv` |
| Table 5 and Figure 6 (equal-weight universe, SET50 index), Table 9 (alpha, beta) | `benchmarks/benchmark_ew_set50.py` | Prices in `data/`, `results/SET50_results_v4.xlsx` |
| Table 8 (turnover, break-even) | Notebook | Sheet `Turnover_BreakEven` |
| Table 9 (bootstrap intervals, SD across seeds) | `analysis/bootstrap_sharpe.py` | `Daily_Returns_BySeed` → `results/bootstrap_sharpe.csv` |
| Table 9 (deflated Sharpe ratio) | `analysis/deflated_sharpe.py` | `Val_LagSweep_ByFold`, `Daily_Returns_BySeed` → `results/deflated_sharpe.csv` |
| Table 10 (accuracy) | Notebook | Sheet `Accuracy_PickAcc`, `results/tables/table10_*.csv` |
| Figures 2, 4, 6, 7, 8, 9 | `analysis/make_figures.py` | `Val_LagSweep_ByFold`, `Daily_Returns`, `final_test_by_year.csv` |
| Figures 1, 3, 5, 10 | Included as images, no script | |
| Illustrations on this page | `analysis/make_readme_images.py` | `results/` → `docs/images/` |

</details>

<details>
<summary><b>Environment and files not included</b></summary>
<br>

**Environment:** Google Colab, NVIDIA L4 GPU, Python 3.13.18, TensorFlow 2.22.0, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3. See `results/environment.json` and `requirements.txt`.

**Not included:**
- Daily open and close prices, because Investing.com's terms do not allow redistribution.
- Per-stock predictions (`preds/`) and per-leg daily returns (`daily/`), which are large and are regenerated by the notebook. Daily strategy returns for every model and seed are in `results/SET50_results_v4.xlsx`, sheet `Daily_Returns_BySeed`.

</details>

## Citation and license

If you use this work, please cite the paper. Details are in [`CITATION.cff`](CITATION.cff).

The code is released under the [MIT License](LICENSE). Price data remain subject to their provider's terms.
