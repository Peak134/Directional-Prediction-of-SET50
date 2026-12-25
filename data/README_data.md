# Data

| File | Included | Description |
|---|---|---|
| `SET50_List.xlsx` | yes | SET50 constituents, month-end snapshots Jan 2012 - Dec 2025 (168 columns, source: SET website) |
| `tickers.csv` | yes | Price-file column names of the 97 securities used |
| `SET50_Open.xlsx`, `SET50_Close.xlsx` | **no** | Daily open / close prices, 4 Jan 2012 - 31 Mar 2026, Investing.com (downloaded 1 May 2026). Licensed, not redistributable |
| `SET50_index_history.csv` | **no** | SET50 index history from Investing.com (columns: date, close, open, high, low, volume, change), used for the index benchmark. Not redistributable |

## Rebuilding the price files
1. Download daily historical data for each ticker in `tickers.csv` from Investing.com (unadjusted prices).
2. Create `SET50_Open.xlsx` and `SET50_Close.xlsx`: first column `Date`, one column per ticker (names as in `tickers.csv`), one row per trading day.
3. Put both files in your data folder (default `Data_SET50` on Google Drive, see the CONFIG cell).
