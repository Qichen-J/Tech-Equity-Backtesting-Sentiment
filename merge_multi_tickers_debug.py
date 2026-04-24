# merge_multi_tickers_debug.py
# Requirements: pandas, numpy, yfinance, openpyxl
import sys, traceback
import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path

# ----------------- config -----------------
INPUT_TICKERS = ['meta','aapl','amzn','nflx','goog','nvda','tsla','pg','jpm','xom']
PERIOD = "max"   # e.g. "10y"
INTERVAL = "1d"
# ------------------------------------------

try:
    import openpyxl  # for .xlsx
except Exception as e:
    raise SystemExit("openpyxl is required. Run: python3 -m pip install openpyxl") from e

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()

def to_datetime_norm(s):
    d = pd.to_datetime(s, errors="coerce")
    return d.dt.normalize() if isinstance(d, pd.Series) else (d.normalize() if pd.notna(d) else d)

def upsample_daily_ffill(df, date_col, group_cols):
    if df.empty: return df.copy()
    out = []
    for _, g in df.groupby(group_cols, dropna=False):
        g = g.copy()
        g[date_col] = to_datetime_norm(g[date_col])
        g = g.sort_values(date_col).set_index(date_col)
        idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(idx).ffill()
        g.index.name = date_col
        for c in group_cols:
            if c not in g.columns: g[c] = df[c].iloc[0]
        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True)

def parse_indicators_xlsx(path: Path, ticker: str) -> pd.DataFrame:
    raw = pd.read_excel(path, header=None)
    def is_date_like(x):
        try: pd.to_datetime(x, errors="raise"); return True
        except Exception: return False
    date_counts = [int(raw.iloc[i].apply(is_date_like).sum()) for i in range(len(raw))]
    date_row_idx = int(np.argmax(date_counts))
    date_row = raw.iloc[date_row_idx]
    date_cols = list(np.where(date_row.apply(is_date_like).values)[0])
    if not date_cols: raise ValueError(f"No date headers found in {path.name}")
    first_date_col = date_cols[0]
    recs = []
    for r in range(date_row_idx+1, raw.shape[0]):
        row = raw.iloc[r]
        ind = row.iloc[0]
        if pd.isna(ind): continue
        ind = str(ind).strip()
        if pd.to_numeric(row.iloc[first_date_col:], errors="coerce").notna().sum() == 0:
            continue
        for c in range(first_date_col, raw.shape[1]):
            d = pd.to_datetime(raw.iat[date_row_idx, c], errors="coerce")
            if pd.isna(d): continue
            val = pd.to_numeric(row.iloc[c], errors="coerce")
            if pd.isna(val): continue
            recs.append({"ticker": ticker, "date": d.normalize(), "indicator": ind, "value": float(val)})
    tidy = pd.DataFrame.from_records(recs)
    if tidy.empty: raise ValueError(f"Parsed indicators is empty for {path.name}")
    wide = tidy.pivot_table(index=["ticker","date"], columns="indicator", values="value", aggfunc="first").reset_index()
    wide.columns.name = None
    keep = [c for c in wide.columns if "%" not in str(c)]
    return wide[keep]

def load_ratings_xlsx(path: Path, ticker: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=0)
    df.columns = [str(c).strip() for c in df.columns]
    cols_lower = {c.lower(): c for c in df.columns}
    date_col = cols_lower.get("dates") or cols_lower.get("date")
    if date_col is None:
        raise ValueError(f"{path.name} must include 'Dates' or 'date' column. Got: {list(df.columns)[:10]}")
    # drop Target Price if present
    if "target price" in cols_lower:
        df = df.drop(columns=[cols_lower["target price"]], errors="ignore")
    df = df.rename(columns={date_col: "date"})
    df["date"] = to_datetime_norm(df["date"])
    df["ticker"] = ticker
    return df

def try_yf_prices(ticker: str):
    try:
        df = yf.download(tickers=ticker, period=PERIOD, interval=INTERVAL,
                         auto_adjust=False, progress=False, threads=True).reset_index()
        if "Date" not in df.columns and "date" in df.columns:
            df = df.rename(columns={"date":"Date"})
        if "Date" not in df.columns:
            raise RuntimeError("yfinance returned no 'Date' column")
        df["Date"] = to_datetime_norm(df["Date"])
        df["ticker"] = ticker
        return df.rename(columns={"Date":"date"}), None
    except Exception as e:
        return None, f"yfinance failed: {e.__class__.__name__}: {e}"

def merge_one(t_raw: str):
    t = t_raw.upper()
    ind_path = BASE_DIR / f"{t}_indicators.xlsx"
    his_path = BASE_DIR / f"{t}_history.xlsx"
    print(f"\n=== {t} ===")
    print(f"  indicators: {ind_path.exists():5} -> {ind_path}")
    print(f"  history   : {his_path.exists():5} -> {his_path}")

    if not (ind_path.exists() and his_path.exists()):
        return None, f"files missing ({ind_path.exists()=}, {his_path.exists()=})"

    # read headers to confirm structure
    try:
        tmp_ind = pd.read_excel(ind_path, nrows=6, header=None)
        print(f"  indicators head shape: {tmp_ind.shape}")
    except Exception as e:
        return None, f"read indicators failed: {e}"

    try:
        tmp_his = pd.read_excel(his_path, nrows=3)
        print(f"  history columns: {list(tmp_his.columns)[:8]}")
    except Exception as e:
        return None, f"read history failed: {e}"

    # parse and upsample
    try:
        ind_wide  = parse_indicators_xlsx(ind_path, t)
        ind_daily = upsample_daily_ffill(ind_wide, "date", ["ticker"])
        print(f"  indicators daily: {ind_daily.shape}")
    except Exception as e:
        return None, f"parse indicators failed: {e}"

    try:
        ratings   = load_ratings_xlsx(his_path, t)
        ratings_d = upsample_daily_ffill(ratings, "date", ["ticker"])
        print(f"  ratings daily   : {ratings_d.shape}")
    except Exception as e:
        return None, f"load/upsample ratings failed: {e}"

    # prices via yf (non-fatal)
    prices, yf_err = try_yf_prices(t)
    if prices is not None:
        print(f"  yfinance prices : {prices.shape}")
        backbone = prices
    else:
        print(f"  yfinance prices : FAILED ({yf_err})")
        # build backbone from union of dates so we can still merge
        min_d = min(ind_daily["date"].min(), ratings_d["date"].min())
        max_d = max(ind_daily["date"].max(), ratings_d["date"].max())
        backbone = pd.DataFrame({"ticker": t, "date": pd.date_range(min_d, max_d, freq="D")})

    # merge all
    merged = backbone.merge(ind_daily, on=["ticker","date"], how="left")
    merged = merged.merge(ratings_d, on=["ticker","date"], how="left", suffixes=(None, "_ratings"))

    # compute return if price present
    price_col = None
    for c in ["Adj Close","Close"]:
        if c in merged.columns:
            price_col = c; break
    if price_col:
        merged = merged.sort_values(["ticker","date"]).reset_index(drop=True)
        merged["return"] = merged.groupby("ticker")[price_col].pct_change()
    else:
        merged["return"] = np.nan

    merged = merged.set_index(["ticker","date"]).sort_index()
    return merged, None

# ---------- run ----------
all_frames, errors = [], {}
print("Base dir:", BASE_DIR)
for tk in INPUT_TICKERS:
    df_one, err = merge_one(tk)
    if err:
        errors[tk.upper()] = err
        print(f"  -> SKIP: {err}")
    else:
        all_frames.append(df_one)
        print(f"  -> OK: shape={df_one.shape}")

if not all_frames:
    print("\nNothing merged. Error summary:")
    for k, v in errors.items():
        print(f"  {k}: {v}")
    sys.exit(1)

df_all = pd.concat(all_frames).sort_index()
print("\nALL DONE:", df_all.shape)
print(df_all.head(8))
# Optional: save
# df_all.to_csv(BASE_DIR / "merged_all_daily.csv")
