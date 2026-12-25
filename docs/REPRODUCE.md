# Reproduction guide

## 1. Data
Follow `data/README_data.md` to build `SET50_Open.xlsx`, `SET50_Close.xlsx` and `SET50_index_history.csv` (licensed, not included).
`data/SET50_List.xlsx` (constituents by month) is included.

## 2. Full pipeline (GPU, many hours)
1. Copy the three data files and `SET50_List.xlsx` to Google Drive: `MyDrive/Data_SET50/`.
2. Open `notebooks/Run_All_v4.ipynb` in Colab, choose a GPU runtime, run all cells. Steps: (1) N_lag selection on validation 2016-2018,
   (2) Optuna, 30 trials per model, (3) final test 2019-2025 with seeds 9, 42, 123, (4) Excel export.
3. Outputs are written to `Final_test_v4_results/` on Drive: the workbook `SET50_results_v4.xlsx`, `final_test_by_year.csv`,
   `environment.json`, `data_cleaning_flags.csv`, and the folders `preds/` and `daily/` (not needed by the analysis scripts). Every step resumes after an interruption.

## 3. Analyses
Copy the workbook and csv files to `results/` (precomputed copies are already there) and run from the repository root:
```
python benchmarks/benchmark_ew_set50.py --data data --results results --out results
python analysis/bootstrap_sharpe.py --workbook results/SET50_results_v4.xlsx
python analysis/deflated_sharpe.py --workbook results/SET50_results_v4.xlsx
python analysis/make_figures.py
python tests/test_paper_numbers.py
```
`tests/test_paper_numbers.py` checks the bootstrap intervals and deflated Sharpe ratios (Table 9), the Sharpe ratios before and after cost (Tables 5-7), and,
when the price files are present, the equal-weight and SET50 series and the alpha and beta against the equal-weight universe.
