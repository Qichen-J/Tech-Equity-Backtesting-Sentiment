# merge_multi_tickers_min.py
# Requirements: pandas, numpy, yfinance, openpyxl

import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from typing import Optional, List

# -------------------- config --------------------
INPUT_TICKERS = ['meta','aapl','amzn','nflx','goog','nvda','tsla','pg','msft','xom']
PERIOD   = "max"
INTERVAL = "1d"

# All tickers will be aligned to start on the same date:
UNIFIED_START_FLOOR = pd.Timestamp("2015-01-01")  # you can change this

# -------------------- utilities --------------------
def to_datetime_norm(s):
    d = pd.to_datetime(s, errors="coerce")
    if isinstance(d, pd.Series):
        return d.dt.normalize()
    return d.normalize() if pd.notna(d) else d

def ensure_plain(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten multi-index columns and strip spaces."""
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join([str(x) for x in tup if str(x) != ""]) for tup in df.columns]
    df.columns = [str(c).strip() for c in df.columns]
    return df

def expand_period_constant(df: pd.DataFrame, date_col: str, group_cols: List[str], freq: str) -> pd.DataFrame:
    """
    Expand periodic data (e.g., monthly/quarterly) to daily by assigning the same
    value to every day within each period.

    Steps:
      1) Map each date to the PERIOD START (month start for 'M', quarter start for 'Q').
      2) Keep the last record per period (if duplicates exist).
      3) For each group, reindex to daily and forward-fill so each period's daily
         rows carry the same value until the next period starts.

    freq: 'M' (month) or 'Q' (quarter)
    """
    df = df.copy()
    df[date_col] = to_datetime_norm(df[date_col])

    # Map to period start
    if freq.upper() == "M":
        period_start = df[date_col].dt.to_period("M").dt.start_time
    elif freq.upper() == "Q":
        period_start = df[date_col].dt.to_period("Q").dt.start_time
    else:
        raise ValueError("freq must be 'M' or 'Q'")

    df["_period_start"] = period_start.dt.normalize()

    # Keep last record within each period per group
    sort_cols = [*_ensure_list(group_cols), "_period_start", date_col]
    df = df.sort_values(sort_cols)
    dedup = df.drop_duplicates(subset=[*_ensure_list(group_cols), "_period_start"], keep="last")

    # Build daily with constant value per period via reindex + ffill
    value_cols = [c for c in dedup.columns if c not in set([*group_cols, date_col, "_period_start"])]

    out = []
    for _, g in dedup.groupby(group_cols, dropna=False):
        g = g.sort_values("_period_start")
        # Daily index from first period start to last period end (inclusive)
        if freq.upper() == "M":
            last_end = (g["_period_start"].iloc[-1] + pd.offsets.MonthEnd(1)).normalize()
        else:
            last_end = (g["_period_start"].iloc[-1] + pd.offsets.QuarterEnd(1)).normalize()

        idx = pd.date_range(g["_period_start"].iloc[0], last_end, freq="D")
        # Reindex on period_start, then forward-fill to all days
        base = g.set_index("_period_start")[value_cols]
        base = base.reindex(g["_period_start"].unique()).ffill()  # ensure unique index
        daily = base.reindex(idx).ffill()
        daily.index.name = date_col
        daily = daily.reset_index()

        # restore group columns
        for c in group_cols:
            daily[c] = g[c].iloc[0]

        out.append(daily)

    out_df = pd.concat(out, ignore_index=True)
    # Reorder columns
    cols = [*group_cols, date_col] + [c for c in out_df.columns if c not in set([*group_cols, date_col])]
    return out_df[cols].sort_values([*group_cols, date_col]).reset_index(drop=True)

def _ensure_list(x):
    return x if isinstance(x, list) else [x]

# -------------------- parsers --------------------
def parse_indicators_xlsx(path: Path, ticker: str) -> pd.DataFrame:
    """
    Robust header detection for indicators. Excel may store quarter columns like
    'Q1 2020' / '2020-Q1' or serials. Returns wide with ['ticker','date',...].
    """
    import re
    raw = pd.read_excel(path, header=None)

    def parse_quarter_to_date(s: str):
        s_up = str(s).upper().strip()
        m = re.match(r"^\s*Q([1-4])\s*[-/ ]\s*(\d{4})\s*$", s_up) or \
            re.match(r"^\s*(\d{4})\s*[-/ ]\s*Q([1-4])\s*$", s_up)
        if not m:
            return pd.NaT
        if s_up.startswith("Q"):
            q, y = int(m.group(1)), int(m.group(2))
        else:
            y, q = int(m.group(1)), int(m.group(2))
        # we will first parse the header; later we will expand to daily by quarter
        q_end = {1:(3,31), 2:(6,30), 3:(9,30), 4:(12,31)}
        mth, day = q_end[q]
        return pd.Timestamp(year=y, month=mth, day=day)

    def to_dt_cell(x):
        if isinstance(x, (int, float)) and 20000 < float(x) < 60000:
            try:
                return pd.to_datetime(x, unit="D", origin="1899-12-30")
            except Exception:
                pass
        qd = parse_quarter_to_date(x)
        if not pd.isna(qd):
            return qd
        return pd.to_datetime(x, errors="coerce")

    # find header row
    date_row_idx, first_date_col = None, None
    for r in range(min(20, len(raw))):
        parsed = [to_dt_cell(x) for x in raw.iloc[r].tolist()]
        ok_ix = [i for i, v in enumerate(parsed) if pd.notna(v)]
        if len(ok_ix) >= 2:
            date_row_idx = r
            first_date_col = ok_ix[0]
            break
    if date_row_idx is None:
        raise RuntimeError(f"Cannot detect date header in {path}")

    header_dates = [to_dt_cell(x) for x in raw.iloc[date_row_idx].tolist()]
    dates = header_dates[first_date_col:]
    body = raw.iloc[date_row_idx+1:, :].reset_index(drop=True)
    name_col = body.iloc[:, first_date_col-1].astype(str).str.strip()
    values = body.iloc[:, first_date_col:]

    out = pd.DataFrame({"metric": name_col})
    for j, d in enumerate(dates):
        if pd.isna(d):
            continue
        out[d] = values.iloc[:, j].values

    long_df = out.melt(id_vars="metric", var_name="date", value_name="val").dropna(subset=["date"])
    wide = long_df.pivot_table(index="date", columns="metric", values="val", aggfunc="first").reset_index()
    wide = ensure_plain(wide)
    wide = wide.rename(columns={"date": "date"})
    wide["ticker"] = ticker
    wide["date"] = to_datetime_norm(wide["date"])
    cols = ["ticker", "date"] + [c for c in wide.columns if c not in ("ticker", "date")]
    return wide[cols]

def load_ratings_xlsx(path: Path, ticker: str) -> pd.DataFrame:
    """
    Ratings/consensus history. We will treat it as MONTHLY (unless you later decide otherwise),
    then expand to daily by month constant.
    Must contain a date column or first column will be coerced to 'date'.
    """
    df = pd.read_excel(path)
    df = ensure_plain(df)
    if "date" not in df.columns and "Date" in df.columns:
        df = df.rename(columns={"Date": "date"})
    if "date" not in df.columns:
        df.rename(columns={df.columns[0]: "date"}, inplace=True)
    df["date"] = to_datetime_norm(df["date"])
    df["ticker"] = ticker
    cols = ["ticker", "date"] + [c for c in df.columns if c not in ("ticker", "date")]
    return df[cols]

def yf_prices(ticker: str) -> pd.DataFrame:
    """Daily OHLCV via yfinance; flatten columns and normalize names."""
    df = yf.download(
        tickers=ticker,
        period=PERIOD,
        interval=INTERVAL,
        group_by="column",
        auto_adjust=False,
        progress=False,
        threads=True,
    ).reset_index()

    df = ensure_plain(df)
    if "Date" not in df.columns and "date" in df.columns:
        df = df.rename(columns={"date": "Date"})
    if "Date" not in df.columns:
        raise RuntimeError(f"yfinance returned no 'Date' column for {ticker}")

    df["Date"] = to_datetime_norm(df["Date"])
    df["ticker"] = ticker

    for base in ("Adj Close", "Close", "Open", "High", "Low", "Volume"):
        col = f"{base}_{ticker}"
        if col in df.columns and base not in df.columns:
            df = df.rename(columns={col: base})

    return df.rename(columns={"Date": "date"})

# -------------------- builders --------------------
def build_one(ticker_raw: str, enforce_start: Optional[pd.Timestamp] = None):
    """
    Expand indicators (quarterly) and history (monthly) to DAILY (constant within period),
    optionally trim all sources to date >= enforce_start BEFORE merging.
    Returns: (merged_df_daily, natural_start_date_after_expansion)
    """
    t = ticker_raw.upper()
    ind_path = Path(f"{t}_indicators.xlsx")
    rat_path = Path(f"{t}_history.xlsx")
    if not ind_path.exists():
        raise FileNotFoundError(ind_path)
    if not rat_path.exists():
        raise FileNotFoundError(rat_path)

    # 1) Indicators: parse (quarterly points), then expand to daily by QUARTER
    ind_wide = parse_indicators_xlsx(ind_path, t)
    ind_daily = expand_period_constant(ind_wide, date_col="date", group_cols=["ticker"], freq="Q")

    # 2) Ratings/history: monthly points -> expand to daily by MONTH
    ratings_raw = load_ratings_xlsx(rat_path, t)
    ratings_daily = expand_period_constant(ratings_raw, date_col="date", group_cols=["ticker"], freq="M")

    # 3) Prices (already daily)
    prices = yf_prices(t)

    # natural available start (post expansion)
    natural_start = max(ind_daily["date"].min(), ratings_daily["date"].min(), prices["date"].min())

    if enforce_start is not None:
        ind_daily     = ind_daily[ind_daily["date"]     >= enforce_start]
        ratings_daily = ratings_daily[ratings_daily["date"] >= enforce_start]
        prices        = prices[prices["date"]           >= enforce_start]

    # Merge
    df = prices.merge(ind_daily, on=["ticker", "date"], how="left")
    df = df.merge(ratings_daily, on=["ticker", "date"], how="left")

    # Compute daily simple return from Close
    if "Close" in df.columns:
        df["return"] = (
            df.sort_values("date")
              .groupby("ticker")["Close"]
              .pct_change()
        )
    else:
        df["return"] = np.nan

    df = df.set_index(["ticker", "date"]).sort_index()
    return df, natural_start

def get_merged_df(tickers=None, floor=None, verbose=True, return_meta=False):
    import pandas as pd

    global INPUT_TICKERS, UNIFIED_START_FLOOR, build_one

    if tickers is None:
        tickers = INPUT_TICKERS
    if floor is None:
        floor = UNIFIED_START_FLOOR
    else:
        floor = pd.to_datetime(floor)

    starts = []
    natural_map = {}
    for t in tickers:
        try:
            _, s = build_one(t)
            starts.append(s)
            natural_map[t.upper()] = s
            if verbose:
                print(f"[PROBE] {t.upper()} natural start -> {pd.to_datetime(s).date()}")
        except Exception as e:
            if verbose:
                print(f"[SKIP-PROBE] {t.upper()} -> {e}")

    if not starts:
        raise SystemExit("No ticker could be probed. Please check your files.")

    global_start = max(max(starts), floor)
    if verbose:
        print(f"[ALIGN] Unified start date -> {pd.to_datetime(global_start).date()}")

    frames = []
    ok = 0
    for t in tickers:
        try:
            df_one, _ = build_one(t, enforce_start=global_start)
            frames.append(df_one)
            ok += 1
            if verbose:
                print(f"[OK] {t.upper()} -> {df_one.shape}")
        except Exception as e:
            if verbose:
                print(f"[SKIP] {t.upper()} -> {e}")

    if not frames:
        raise SystemExit("No ticker merged successfully.")

    df_all = pd.concat(frames).sort_index()

    if verbose:
        print("Final shape:", df_all.shape)
        try:
            sample_ticker = tickers[0].upper()
            print(df_all.loc[[sample_ticker]].head(5))
        except Exception:
            pass

    if return_meta:
        return df_all, {"global_start": pd.to_datetime(global_start),
                        "natural_starts": natural_map}
    return df_all
