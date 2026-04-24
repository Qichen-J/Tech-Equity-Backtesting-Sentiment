from __future__ import annotations
import os
import time
import re
import datetime as dt
from collections import defaultdict
from typing import Optional, Dict, Tuple
import numpy as np
import pandas as pd
import requests
import yfinance as yf
import merge_multi_tickers_min as mt

# --- Sentiment from Buy/Hold/Sell (NO external API, NO FinBERT) ---
# This script assumes your merged dataframe contains per-ticker daily columns:
#   'Buy %', 'Hold %', 'Sell %' (and a price column like 'Close' or 'Last Price').
# We turn these numeric signals into a daily sentiment score, then convert to portfolio weights
# for the "Weighted" curve (while Equal-Weight remains the baseline).

def build_bhs_sentiment_score_panel(
    df: pd.DataFrame,
    ticker_col: str = "ticker",
    date_col: str = "date",
    buy_col: str = "Buy %",
    hold_col: str = "Hold %",
    sell_col: str = "Sell %",
) -> pd.DataFrame:
    """Return a date x ticker sentiment *score* panel built purely from numeric columns.

    This version intentionally does **NOT** use 'Price Spread' (per user request).

    Score intuition:
      - direction: (Buy - Sell)  in [-1, 1]
      - confidence: (1 - Hold)   (Hold is treated as uncertainty / indecision)

    score = (Buy - Sell) * (1 - Hold)
    """
    x = df.copy()

    # Bring ticker/date into columns (supports MultiIndex: (ticker, date))
    if ticker_col not in x.columns or date_col not in x.columns:
        if isinstance(x.index, pd.MultiIndex) and len(x.index.names) >= 2:
            x = x.reset_index()
            if ticker_col not in x.columns or date_col not in x.columns:
                x = x.rename(columns={x.columns[0]: ticker_col, x.columns[1]: date_col})
        else:
            raise ValueError("df must have columns ['ticker','date'] or a MultiIndex with ticker/date.")

    x[date_col] = pd.to_datetime(x[date_col])

    missing = [c for c in [buy_col, hold_col, sell_col] if c not in x.columns]
    if missing:
        raise ValueError(f"Missing required columns for sentiment: {missing}")

    # Convert % columns to decimals if needed
    for c in [buy_col, hold_col, sell_col]:
        x[c] = pd.to_numeric(x[c], errors="coerce")
        if x[c].max(skipna=True) is not None and x[c].max(skipna=True) > 1.5:
            x[c] = x[c] / 100.0

    # Normalize Buy/Hold/Sell to sum to 1 when possible
    s = (x[buy_col] + x[hold_col] + x[sell_col]).replace(0.0, np.nan)
    x[buy_col] = x[buy_col] / s
    x[hold_col] = x[hold_col] / s
    x[sell_col] = x[sell_col] / s

    direction = (x[buy_col] - x[sell_col]).clip(-1.0, 1.0)
    confidence = (1.0 - x[hold_col]).clip(0.0, 1.0)

    x["bhs_score"] = (direction * confidence).replace([np.inf, -np.inf], np.nan)

    score_panel = x.pivot(index=date_col, columns=ticker_col, values="bhs_score").sort_index()
    return score_panel


def _make_overlay(
    sent: pd.DataFrame,
    alpha: float = 0.25,
    method: str = "tanh",
    clip: tuple[float, float] = (0.0, 2.0),
) -> pd.DataFrame:
    """
    Convert a sentiment signal into a positive multiplicative overlay.

    Parameters
    - sent: DataFrame of sentiment (date x ticker), can be any real values.
    - alpha: strength of overlay.
    - method:
        - "tanh": overlay = 1 + alpha * tanh(sent)
        - "linear": overlay = 1 + alpha * sent
    - clip: min/max bounds applied after transformation.

    Returns
    - overlay DataFrame with same shape as sent, clipped to [clip[0], clip[1]].
    """
    x = sent.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
    if method == "linear":
        ov = 1.0 + alpha * x
    else:  # default tanh
        ov = 1.0 + alpha * np.tanh(x)

    lo, hi = clip
    ov = ov.clip(lower=lo, upper=hi)
    return ov


def _sentiment_to_weights(
    sent: pd.DataFrame,
    method: str = "softmax",
    k: float = 3.0,
    alpha: float = 0.25,
    overlay_method: str = "tanh",
    overlay_clip: Tuple[float, float] = (0.0, 2.0),
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> pd.DataFrame:
    """
    Convert sentiment panel (date x ticker) into portfolio weights (rows sum to 1).
    - softmax: w ∝ exp(k * sent)
    - overlay:  w ∝ 1 + alpha*tanh(sent) (or linear), then normalize

    Missing sentiment is treated as 0 (neutral).
    """
    x = sent.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    if method == "softmax":
        z = (k * x).clip(lower=-20, upper=20)
        w_raw = np.exp(z)
    else:
        w_raw = _make_overlay(x, alpha=alpha, method=overlay_method, clip=overlay_clip)

    w_raw = pd.DataFrame(w_raw, index=sent.index, columns=sent.columns).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    row_sum = w_raw.sum(axis=1).replace(0.0, np.nan)
    w = w_raw.div(row_sum, axis=0)

    # Fallback: if a row sums to 0 (all missing/zero), use equal weight
    w = w.fillna(1.0 / w.shape[1])

    # Optional clip per-asset then renormalize
    if min_weight is not None or max_weight is not None:
        w = w.clip(lower=min_weight, upper=max_weight)
        row_sum = w.sum(axis=1).replace(0.0, np.nan)
        w = w.div(row_sum, axis=0).fillna(1.0 / w.shape[1])

    return w


def _extract_price_wide(df: pd.DataFrame,price_col:str="Close"):
    if isinstance(df.index,pd.MultiIndex):
        names=list(df.index.names)
        ticker_level=None
        date_level=None
        if names:
            for i,nm in enumerate(names):
                if str(nm).lower()=="ticker":
                    ticker_level=i
                if str(nm).lower()=="date":
                    date_level=i
        if ticker_level is None or date_level is None:
            ticker_level=0
            date_level=1
        if price_col in df.columns:
            wide=df[price_col].unstack(ticker_level)
            wide.index.name="date"
            return wide.astype(float).sort_index()
def macd_equal_weight_tp_sl(
        df:pd.DataFrame,
        price_col: str='Close',
        fast: int=6,
        slow: int=20,
        signal: int=4,#调参数（原因）
        tp: float=0.07,
        sl: float=0.05,
        allow_same_day_exit: bool=False,
        use_tp_sl: bool=True,
):
    px=_extract_price_wide(df, price_col=price_col).sort_index()
    tickers=list(px.columns)
    rets=px.pct_change().fillna(0.0)
    ema_fast=px.ewm(span=fast, adjust=False).mean()
    ema_slow=px.ewm(span=slow, adjust=False).mean()
    macd=ema_fast-ema_slow
    sig=macd.ewm(span=signal, adjust=False).mean()

    long_mask= (macd>sig)

    per_ticker_daily=pd.DataFrame(0.0, index=px.index, columns=tickers)
    entries, exits={t:[]for t in tickers},{t:[] for t in tickers}

    for t in tickers:
        prices=px[t].values
        lr=long_mask[t].values
        dr=rets[t].values

        in_pos=False
        entry_price=np.nan
        entry_idx=-1

        strat=np.zeros_like(dr, dtype=float)

        for i in range(1,len(prices)):
            if not in_pos:
                if lr[i] and not lr[i-1]:
                    in_pos=True
                    entry_price=prices[i]
                    entry_idx=i
                    entries[t].append((px.index[i],float(entry_price)))
                strat[i]=0.0
            else:
                strat[i]=dr[i]
                perf_from_entry=prices[i]/entry_price-1.0
                tp_hit=use_tp_sl and perf_from_entry>=tp
                sl_hit=use_tp_sl and perf_from_entry<=-sl
                cross_down=(not lr[i]) and lr[i-1]

                exit_today=tp_hit or sl_hit or cross_down
                if exit_today:
                    if not allow_same_day_exit:
                        if i+1<len(prices):
                            exits[t].append((px.index[i+1], float(prices[i+1]),
                                             "TP" if tp_hit else "SL" if sl_hit else "XDOWN"))
                        else:
                            exits[t].append((px.index[i], float(prices[i]),
                                             "TP" if tp_hit else "SL" if sl_hit else "XDOWN"))
                        in_pos=False
                        entry_price=np.nan
                        entry_idx=-1
        per_ticker_daily[t]=strat
    daily= per_ticker_daily.mean(axis=1).fillna(0.0)
    equity_curve=(1.0+daily).cumprod()

    return{
        "daily":daily,
        "equity_curve":equity_curve,
        "per_ticker_daily": per_ticker_daily,
        "entries":entries,
        "exits":exits,
    }

def macd_tp_sl_single(
        px: pd.Series,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9,
        tp: float = 0.07,
        sl: float = 0.05,
        allow_same_day_exit: bool = False,
        use_tp_sl: bool = True,
        use_macd_exit: bool = True,
):
    px = px.sort_index().astype(float)
    rets = px.pct_change().fillna(0.0)

    ema_fast = px.ewm(span=fast, adjust=False).mean()
    ema_slow = px.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    sig = macd.ewm(span=signal, adjust=False).mean()

    long_mask = (macd > sig)

    prices = px.values
    lr = long_mask.values
    dr = rets.values

    in_pos = False
    entry_price = np.nan

    strat = np.zeros(len(dr), dtype=float)
    entries = []
    exits = []

    for i in range(1, len(prices)):
        if not in_pos:
            if lr[i] and (not lr[i - 1]):
                in_pos = True
                entry_price = prices[i]
                entries.append((px.index[i], float(entry_price)))
            strat[i] = 0.0
        else:
            strat[i] = dr[i]

            perf_from_entry = prices[i] / entry_price - 1.0

            tp_hit = use_tp_sl and (perf_from_entry >= tp)
            sl_hit = use_tp_sl and (perf_from_entry <= -sl)
            cross_down = use_macd_exit and ((not lr[i]) and lr[i - 1])

            exit_today = tp_hit or sl_hit or cross_down
            if exit_today:
                if (not allow_same_day_exit) and (i + 1 < len(prices)):
                    exits.append(
                        (px.index[i + 1],
                         float(prices[i + 1]),
                         "TP" if tp_hit else "SL" if sl_hit else "XDOWN")
                    )
                else:
                    exits.append(
                        (px.index[i],
                         float(prices[i]),
                         "TP" if tp_hit else "SL" if sl_hit else "XDOWN")
                    )
                in_pos = False
                entry_price = np.nan

    daily = pd.Series(strat, index=px.index, name="strategy_ret")
    equity_curve = (1.0 + daily).cumprod()

    return {
        "daily": daily,
        "equity_curve": equity_curve,
        "entries": entries,
        "exits": exits,
        "macd": macd,
        "signal": sig,
    }

def run_macd_experiments_qqq(
        start: str = "2015-01-01",
        end: str | None = None,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9,
        tp: float = 0.07,
        sl: float = 0.05,
):
    import datetime as dt

    if end is None:
        end = dt.date.today().isoformat()

    data = yf.download("QQQ", start=start, end=end)
    close = data["Close"].dropna()

    bh_curve = _buy_and_hold_curve_from_price(close)

    res_full = macd_tp_sl_single(
        close,
        fast=fast, slow=slow, signal=signal,
        tp=tp, sl=sl,
        use_tp_sl=True,
        use_macd_exit=True,
    )

    res_macd_only = macd_tp_sl_single(
        close,
        fast=fast, slow=slow, signal=signal,
        tp=tp, sl=sl,
        use_tp_sl=True,
        use_macd_exit=True,
    )

    res_tp_sl_only = macd_tp_sl_single(
        close,
        fast=fast, slow=slow, signal=signal,
        tp=tp, sl=sl,
        use_tp_sl=True,
        use_macd_exit=False,
    )

    curves = {
        "QQQ Buy&Hold": bh_curve,
        "MACD+TP/SL": res_full["equity_curve"],
        "MACD_only": res_macd_only["equity_curve"],
        "TP_SL_only": res_tp_sl_only["equity_curve"],
    }

    records = []
    for name, crv in curves.items():
        sr = _sharpe_ratio_from_curve(crv)
        mdd = _max_drawdown(crv)
        records.append({"Name": name, "Sharpe": sr, "MaxDrawdown": mdd})

    metrics = pd.DataFrame.from_records(records).set_index("Name")
    return metrics, curves


def macd_weighted_tp_sl(
    df: pd.DataFrame,
    price_col: str = "Close",
    fast: int = 6,
    slow: int = 20,
    signal: int = 4,
    tp: float = 0.07,
    sl: float = 0.06,
    allow_same_day_exit: bool = False,
    use_tp_sl: bool = True,
    lookback: int = 60,
    rebalance: str = "M",
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    sentiment_overlay: Optional[pd.DataFrame] = None,
    overlay_alpha: float = 0.25,
    overlay_shift: int = 1,
    overlay_method: str = "tanh",
    overlay_clip: Tuple[float, float] = (0.0, 2.0),
    weight_scheme: str = "inv_vol",  # "inv_vol" or "sentiment"
    sentiment_weight_method: str = "softmax",  # "softmax" or "overlay"
    softmax_k: float = 3.0,
):
    """
    Portfolio backtest that combines per-ticker MACD (long/flat) returns into a single curve.

    Baseline behavior (weight_scheme="inv_vol"):
      - compute inverse-vol weights on a rebalance schedule
      - optionally multiply a sentiment overlay into those weights

    Sentiment-only weighting (weight_scheme="sentiment"):
      - ignore inverse-vol entirely
      - weights are derived ONLY from sentiment_overlay (FinBERT panel), normalized daily
    """
    base = macd_equal_weight_tp_sl(
        df=df,
        price_col=price_col,
        fast=fast,
        slow=slow,
        signal=signal,
        tp=tp,
        sl=sl,
        allow_same_day_exit=allow_same_day_exit,
        use_tp_sl=use_tp_sl,
    )
    per_ticker = base["per_ticker_daily"].copy()

    weights = pd.DataFrame(index=per_ticker.index, columns=per_ticker.columns, dtype=float)

    def _normalize_and_clip(w: pd.Series):
        w = w.replace([np.inf, -np.inf], np.nan)
        if w.notna().sum() == 0:
            w = pd.Series(1.0, index=w.index)
        s = w.sum()
        if s == 0 or np.isnan(s):
            w = pd.Series(1.0, index=w.index)
            s = w.sum()
        w = w / s
        if min_weight is not None or max_weight is not None:
            w = w.clip(lower=min_weight, upper=max_weight)
            s2 = w.sum()
            if s2 > 0:
                w = w / s2
            else:
                w = pd.Series(1.0 / len(w), index=w.index)
        return w

    if weight_scheme.lower() == "sentiment":
        if sentiment_overlay is None:
            raise ValueError("weight_scheme='sentiment' requires sentiment_overlay (date x ticker DataFrame).")

        # Reindex to trading dates/tickers
        sent_raw = sentiment_overlay.reindex(index=weights.index, columns=weights.columns)

        # Treat missing as neutral (0). This also makes "update day" detection robust.
        sent_raw = sent_raw.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        # --- Update weights ONLY on signal update days (per user request) ---
        # A signal update day is any day where the (date x ticker) sentiment row changes vs previous day.
        update_mask = (sent_raw.ne(sent_raw.shift(1))).any(axis=1)
        if len(update_mask) > 0:
            update_mask.iloc[0] = True  # initialize weights on first day

        # Compute weights on update days only, then forward-fill
        w_updates = _sentiment_to_weights(
            sent_raw.loc[update_mask],
            method=sentiment_weight_method,
            k=softmax_k,
            alpha=overlay_alpha,
            overlay_method=overlay_method,
            overlay_clip=overlay_clip,
            min_weight=min_weight,
            max_weight=max_weight,
        )

        weights = pd.DataFrame(index=sent_raw.index, columns=sent_raw.columns, dtype=float)
        weights.loc[update_mask] = w_updates.values
        weights = weights.ffill()

        # Fallback for leading NaNs
        eq = pd.DataFrame(1.0 / weights.shape[1], index=weights.index, columns=weights.columns)
        weights = weights.fillna(eq)

        # Avoid lookahead: apply weights with a shift (default 1 day)
        if overlay_shift:
            weights = weights.shift(overlay_shift).fillna(eq)

        # Renormalize (and re-clip if needed) after shifting
        if min_weight is not None or max_weight is not None:
            weights = weights.clip(lower=min_weight, upper=max_weight)
        row_sum = weights.sum(axis=1).replace(0.0, np.nan)
        weights = weights.div(row_sum, axis=0).fillna(eq)

    else:
        # Inverse-vol weights on a rebalance schedule
        rolling_vol = per_ticker.rolling(lookback, min_periods=lookback).std(ddof=0).shift(1)

        period = per_ticker.index.to_period(rebalance if rebalance else "M")
        is_first_of_period = (period != period.shift(1))
        rebal_dates = per_ticker.index[is_first_of_period]

        last_w = None
        for date_ in per_ticker.index:
            if date_ in rebal_dates:
                vol_now = rolling_vol.loc[date_]
                inv_vol = 1.0 / vol_now
                w = _normalize_and_clip(inv_vol)
                last_w = w
            if last_w is None:
                last_w = pd.Series(1.0 / per_ticker.shape[1], index=per_ticker.columns)
            weights.loc[date_] = last_w.values

        weights = weights.ffill()
        if weights.isna().any().any():
            eq = pd.Series(1.0 / per_ticker.shape[1], index=per_ticker.columns)
            weights = weights.fillna(eq)

        # Optional sentiment overlay into inv-vol weights
        if sentiment_overlay is not None:
            sent = sentiment_overlay.reindex(index=weights.index, columns=weights.columns)
            if overlay_shift:
                sent = sent.shift(overlay_shift)
            overlay = _make_overlay(sent, alpha=overlay_alpha, method=overlay_method, clip=overlay_clip)

            weights = (weights * overlay).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            row_sum = weights.sum(axis=1).replace(0.0, np.nan)
            weights = weights.div(row_sum, axis=0).fillna(1.0 / weights.shape[1])

            if min_weight is not None or max_weight is not None:
                weights = weights.clip(lower=min_weight, upper=max_weight)
                row_sum = weights.sum(axis=1).replace(0.0, np.nan)
                weights = weights.div(row_sum, axis=0).fillna(1.0 / weights.shape[1])

    daily = (per_ticker * weights).sum(axis=1)
    equity_curve = (1.0 + daily).cumprod()

    return {
        "daily": daily,
        "equity_curve": equity_curve,
        "per_ticker_daily": per_ticker,
        "weights": weights,
        "entries": base["entries"],
        "exits": base["exits"],
    }

def get_best_single_ticker_curve(per_ticker_daily):
    single_curves=(1.0+per_ticker_daily).cumprod()
    best_ticker=single_curves.iloc[-1].idxmax()
    return best_ticker, single_curves[best_ticker]

def _buy_and_hold_curve_from_price(px_series: pd.Series):
    px_series=px_series.sort_index().astype(float)
    r=px_series.pct_change().fillna(0.0)
    return (1.0+r).cumprod()


def plot_three_curves(
        df,
        price_col: str = "Close",
        fast: int = 6,
        slow: int = 20,
        signal: int = 4,
        tp: float = 0.07,
        sl: float = 0.05,
        allow_same_day_exit: bool = False,
        lookback: int = 60,
        rebalance: str = "M",
        title: str = "Strategy Equity Curves",
        save_path: Optional[str] = None,
        show: bool = True,
        # --- sentiment weighting options for the WEIGHTED curve only ---
        sentiment_overlay: Optional[pd.DataFrame] = None,
        weight_scheme: str = "inv_vol",              # "inv_vol" or "sentiment"
        sentiment_weight_method: str = "softmax",    # "softmax" or "overlay"
        softmax_k: float = 3.0,
        overlay_alpha: float = 0.25,
        overlay_shift: int = 1,
        overlay_method: str = "tanh",
        overlay_clip: Tuple[float, float] = (0.0, 2.0),
):
    """Plot baseline equal-weight MACD vs a weighted variant vs best single ticker."""
    import matplotlib.pyplot as plt

    # Baseline (NO sentiment): equal weight across tickers
    eq_res = macd_equal_weight_tp_sl(
        df,
        price_col=price_col,
        fast=fast,
        slow=slow,
        signal=signal,
        tp=tp,
        sl=sl,
        allow_same_day_exit=allow_same_day_exit,
    )

    # Weighted curve: can be inv-vol or sentiment-only
    wt_res = macd_weighted_tp_sl(
        df,
        price_col=price_col,
        fast=fast,
        slow=slow,
        signal=signal,
        tp=tp,
        sl=sl,
        allow_same_day_exit=allow_same_day_exit,
        lookback=lookback,
        rebalance=rebalance,
        sentiment_overlay=sentiment_overlay,
        weight_scheme=weight_scheme,
        sentiment_weight_method=sentiment_weight_method,
        softmax_k=softmax_k,
        overlay_alpha=overlay_alpha,
        overlay_shift=overlay_shift,
        overlay_method=overlay_method,
        overlay_clip=overlay_clip,
    )

    eq_curve = eq_res["equity_curve"]
    wt_curve = wt_res["equity_curve"]

    best_ticker, best_curve = get_best_single_ticker_curve(eq_res["per_ticker_daily"])

    # Benchmark
    qqq_data = yf.download(
        "QQQ",
        start=str(eq_curve.index[0].date()),
        end=str(eq_curve.index[-1].date())
    )
    qqq_curve = None
    if "Close" in qqq_data.columns and not qqq_data["Close"].empty:
        qqq_curve = _buy_and_hold_curve_from_price(qqq_data["Close"])

    # Align indices
    idx = eq_curve.index.intersection(wt_curve.index).intersection(best_curve.index)
    if qqq_curve is not None:
        idx = idx.intersection(qqq_curve.index)

    eq_curve = eq_curve.loc[idx]
    wt_curve = wt_curve.loc[idx]
    best_curve = best_curve.loc[idx]
    if qqq_curve is not None:
        qqq_curve = qqq_curve.loc[idx]

    plt.figure(figsize=(9, 5))
    plt.plot(eq_curve, label="Equal-Weight (baseline)")
    if weight_scheme.lower() == "sentiment":
        plt.plot(wt_curve, label="Weighted (B/H/S+Spread sentiment-only)")
    else:
        plt.plot(wt_curve, label="Weighted (Inverse-Vol)")
    plt.plot(best_curve, label=f"Best Single ({best_ticker})")
    if qqq_curve is not None:
        plt.plot(qqq_curve, label="QQQ Buy & Hold", linestyle="--")

    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Equity (Start=1.0)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    if show:
        plt.show()

    return {
        "eq_curve": eq_curve,
        "wt_curve": wt_curve,
        "best_ticker": best_ticker,
        "best_curve": best_curve,
        "qqq_curve": qqq_curve,
        "weights": wt_res.get("weights"),
    }




# =========================
# Curve Metrics (Total Return / CAGR / Vol / Sharpe / MaxDD)
# =========================

def _as_series(curve: pd.Series | pd.DataFrame) -> pd.Series:
    if isinstance(curve, pd.DataFrame):
        if curve.shape[1] == 1:
            return curve.iloc[:, 0]
        raise ValueError("Expected a single curve (Series or 1-col DataFrame).")
    return curve

def max_drawdown(curve: pd.Series | pd.DataFrame) -> float:
    crv = _as_series(curve).dropna()
    if crv.empty:
        return float("nan")
    peak = crv.cummax()
    dd = crv / peak - 1.0
    return float(dd.min())

def sharpe_ratio_from_curve(
    curve: pd.Series | pd.DataFrame,
    periods_per_year: int = 252,
    rf_annual: float = 0.0,
) -> float:
    crv = _as_series(curve).dropna()
    if crv.size < 2:
        return float("nan")

    rets = crv.pct_change().dropna()
    if rets.empty:
        return float("nan")

    rf_per = (1.0 + rf_annual) ** (1.0 / periods_per_year) - 1.0
    ex = rets - rf_per

    vol = float(ex.std(ddof=1))
    if vol == 0.0 or np.isnan(vol):
        return float("nan")

    return float(ex.mean() / vol * np.sqrt(periods_per_year))


def _sharpe_ratio_from_curve(curve: pd.Series | pd.DataFrame, periods_per_year: int = 252, rf_annual: float = 0.0) -> float:
    return sharpe_ratio_from_curve(curve, periods_per_year=periods_per_year, rf_annual=rf_annual)

def _max_drawdown(curve: pd.Series | pd.DataFrame) -> float:
    return max_drawdown(curve)

def compute_curves_metrics(
    eq_curve: pd.Series | pd.DataFrame,
    wt_curve: pd.Series | pd.DataFrame,
    best_curve: pd.Series | pd.DataFrame,
    benchmark_curve: Optional[pd.Series | pd.DataFrame] = None,
    benchmark_name: str = "Benchmark",
    periods_per_year: int = 252,
    rf_annual: float = 0.0,
) -> pd.DataFrame:
    def _metrics_one(name: str, curve_in):
        crv = _as_series(curve_in).dropna()
        if crv.empty:
            return {"Name": name, "TotalReturn": np.nan, "CAGR": np.nan, "Vol": np.nan, "Sharpe": np.nan, "MaxDD": np.nan}

        total_ret = float(crv.iloc[-1] / crv.iloc[0] - 1.0)

        # CAGR based on calendar time
        if isinstance(crv.index, pd.DatetimeIndex) and crv.index.size >= 2:
            years = (crv.index[-1] - crv.index[0]).days / 365.25
            cagr = float((crv.iloc[-1] / crv.iloc[0]) ** (1.0 / years) - 1.0) if years > 0 else np.nan
        else:
            n = crv.size - 1
            cagr = float((crv.iloc[-1] / crv.iloc[0]) ** (periods_per_year / n) - 1.0) if n > 0 else np.nan

        rets = crv.pct_change().dropna()
        vol = float(rets.std(ddof=1) * np.sqrt(periods_per_year)) if not rets.empty else np.nan
        sharpe = sharpe_ratio_from_curve(crv, periods_per_year=periods_per_year, rf_annual=rf_annual)
        mdd = max_drawdown(crv)

        return {"Name": name, "TotalReturn": total_ret, "CAGR": cagr, "Vol": vol, "Sharpe": sharpe, "MaxDD": mdd}

    records = [
        _metrics_one("Equal-Weight", eq_curve),
        _metrics_one("Weighted", wt_curve),
        _metrics_one("Best Single", best_curve),
    ]
    if benchmark_curve is not None:
        records.append(_metrics_one(benchmark_name, benchmark_curve))

    out = pd.DataFrame.from_records(records).set_index("Name")
    return out


if __name__ == "__main__":
    # Load your merged price panel (10 tech stocks) from your existing pipeline
    df = mt.get_merged_df(None, None, True, False)
    # Build sentiment score panel directly from your numeric columns (no API, no FinBERT)
    bhs_sent = build_bhs_sentiment_score_panel(df)
    print("[bhs sentiment] shape:", bhs_sent.shape)
    print("[bhs sentiment] total non-NA:", int(bhs_sent.notna().sum().sum()))

    out = plot_three_curves(
        df,
        price_col="Close",
        fast=6, slow=20, signal=4,
        tp=0.07, sl=0.05,
        allow_same_day_exit=False,
        lookback=60, rebalance="M",
        title="Equal (baseline) vs Weighted (B/H/S sentiment-only) vs Best Single",
        save_path=None,
        show=True,
        # --- this makes WEIGHTED = sentiment-only weights (no inverse-vol) ---
        sentiment_overlay=bhs_sent,
        weight_scheme="sentiment",
        sentiment_weight_method="softmax",
        softmax_k=1.5,
        overlay_alpha=0.25,
        overlay_shift=1,
    )
    print("Best single ticker:", out["best_ticker"])

    metrics = compute_curves_metrics(
        out["eq_curve"],
        out["wt_curve"],
        out["best_curve"],
        benchmark_curve=out.get("qqq_curve"),
        benchmark_name="QQQ Buy&Hold",
        periods_per_year=252,
        rf_annual=0.0,
    )
    print(metrics.to_string(float_format=lambda x: f"{x:.4f}"))