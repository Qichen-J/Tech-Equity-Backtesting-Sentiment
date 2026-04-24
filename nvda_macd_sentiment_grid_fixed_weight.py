"""
NVDA 1-month backtest: MACD + FinBERT sentiment (NewsAPI headlines)
- Price: yfinance
- News: NewsAPI /v2/everything
- Sentiment: ProsusAI/finbert (transformers)
- Strategy: score = 1.0*MACD_component + w_sent*sentiment_component
- Execution: uses prior-day score (and prior-day news) to avoid look-ahead
- Risk: stop-loss & take-profit (percent from entry)

This version adds:
- Grid search over MACD (fast/slow/signal) + thresholds + risk params + z-score window + sentiment weight
- De-duplication by trade-path signature so the Top N list isn't full of identical strategies
"""

import os
import time
import math
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone

import yfinance as yf

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch


# =========================
# Config
# =========================
TICKER = "NVDA"

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
if not NEWSAPI_KEY:
    raise ValueError("Please set NEWSAPI_KEY as an environment variable.")
NEWS_QUERY = "NVIDIA"  # tune if you want
LANGUAGE = "en"
SORT_BY = "publishedAt"

LOOKBACK_DAYS = 30

TRANSACTION_COST_BPS = 2
INITIAL_CASH = 1.0

# Default MACD params (used for the non-grid single run)
FAST = 12
SLOW = 26
SIGNAL = 9

# Grid search
RUN_GRID_SEARCH = True
GRID_MACD_FAST = (6, 8, 12)
GRID_MACD_SLOW = (18, 20, 26)
GRID_MACD_SIGNAL = (4, 6, 9)

GRID_ZS_WINDOWS = (5, 10)
GRID_BUY_TH = (0.0, 0.3, 0.6)
GRID_SELL_TH = (0.0, -0.3, -0.6)
GRID_STOP_LOSS = (0.02, 0.03, 0.04)
GRID_TAKE_PROFIT = (0.04, 0.06, 0.08)
W_SENT_FIXED = 0.5  # fixed sentiment weight (not tuned in grid search)
GRID_MIN_TRADE_EVENTS = 2
GRID_TOP_N = 10

# FinBERT
FINBERT_MODEL = "ProsusAI/finbert"
BATCH_SIZE = 16
MAX_LEN = 256

# NewsAPI
PAGE_SIZE = 100


# =========================
# Helpers
# =========================

def utc_today_date():
    return datetime.now(timezone.utc).date()


def to_date_str(d: datetime):
    return d.strftime("%Y-%m-%d")


def compute_macd(close: pd.Series, fast=12, slow=26, signal=9) -> pd.DataFrame:
    """Compute MACD line, signal line, histogram."""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return pd.DataFrame({"macd": macd_line, "signal": signal_line, "hist": hist}, index=close.index)


def zscore(series: pd.Series, window: int = 20) -> pd.Series:
    mu = series.rolling(window).mean()
    sd = series.rolling(window).std(ddof=0)
    return (series - mu) / sd.replace(0, np.nan)


def newsapi_fetch_headlines(
    api_key: str,
    query: str,
    from_dt: datetime,
    to_dt: datetime,
    language: str = "en",
    sort_by: str = "publishedAt",
    page_size: int = 100,
) -> pd.DataFrame:
    """Developer plan friendly: fetch ONLY first page (max 100)."""
    if not api_key or api_key == "PUT_YOUR_NEWSAPI_KEY_HERE":
        raise ValueError("Please set NEWSAPI_KEY (env var or in script).")

    endpoint = "https://newsapi.org/v2/everything"
    headers = {"X-Api-Key": api_key}

    params = {
        "q": query,
        "from": from_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "to": to_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "language": language,
        "sortBy": sort_by,
        "pageSize": min(int(page_size), 100),
        "page": 1,
    }

    r = requests.get(endpoint, params=params, headers=headers, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"NewsAPI error {r.status_code}: {r.text}")

    data = r.json()
    total_results = data.get("totalResults", 0)
    if total_results > params["pageSize"]:
        print(
            f"[NewsAPI] Warning: totalResults={total_results}, but Developer plan will only return first {params['pageSize']} results."
        )

    articles = data.get("articles", [])
    rows = []
    for a in articles:
        rows.append(
            {
                "publishedAt": a.get("publishedAt"),
                "title": a.get("title"),
                "source": (a.get("source") or {}).get("name"),
                "url": a.get("url"),
            }
        )

    df = pd.DataFrame(rows).dropna(subset=["publishedAt", "title"])
    if df.empty:
        return df

    df["publishedAt"] = pd.to_datetime(df["publishedAt"], utc=True, errors="coerce")
    df = df.dropna(subset=["publishedAt"]).drop_duplicates(subset=["publishedAt", "title", "url"])
    return df.sort_values("publishedAt")


@torch.no_grad()
def finbert_score_titles(titles: list[str]) -> np.ndarray:
    """score = P(pos) - P(neg)"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL).to(device)
    model.eval()

    scores = []
    for i in range(0, len(titles), BATCH_SIZE):
        batch = titles[i : i + BATCH_SIZE]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        ).to(device)

        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

        neg = probs[:, 0]
        pos = probs[:, 2]
        scores.append(pos - neg)

    return np.concatenate(scores, axis=0)


def build_daily_sentiment(news_df: pd.DataFrame) -> pd.Series:
    if news_df.empty:
        return pd.Series(dtype=float)

    titles = news_df["title"].astype(str).tolist()
    s = finbert_score_titles(titles)
    tmp = news_df.copy()
    tmp["sentiment"] = s
    tmp["date"] = tmp["publishedAt"].dt.date

    daily = tmp.groupby("date")["sentiment"].mean()
    daily.index = pd.to_datetime(daily.index)
    return daily.sort_index()


def backtest(
    close: pd.Series,
    score: pd.Series,
    *,
    stop_loss_pct: float,
    take_profit_pct: float,
    buy_th: float,
    sell_th: float,
    delay_signal: bool = True,
) -> pd.DataFrame:
    """Long-only, close-to-close. If delay_signal=True, uses yesterday's score to trade today."""

    df = pd.DataFrame({"close": close, "score": score}).dropna().copy()
    df["ret"] = df["close"].pct_change().fillna(0.0)

    df["score_signal"] = df["score"].shift(1) if delay_signal else df["score"]
    df["score_prev"] = df["score_signal"].shift(1)

    df["buy_signal"] = (df["score_prev"] <= buy_th) & (df["score_signal"] > buy_th)
    df["sell_signal"] = (df["score_prev"] >= sell_th) & (df["score_signal"] < sell_th)

    position = 0
    entry_price = np.nan
    equity = INITIAL_CASH
    tc = TRANSACTION_COST_BPS / 10000.0

    equity_curve = []
    pos_list = []
    trade_flag = []

    for _, row in df.iterrows():
        price = float(row["close"])
        r = float(row["ret"])
        buy = bool(row["buy_signal"])
        sell = bool(row["sell_signal"])

        did_trade = 0

        if position == 1:
            equity *= (1.0 + r)

            if not math.isnan(entry_price) and entry_price > 0:
                pnl_from_entry = price / entry_price - 1.0
                if pnl_from_entry <= -stop_loss_pct:
                    position = 0
                    entry_price = np.nan
                    equity *= (1.0 - tc)
                    did_trade = -1
                elif pnl_from_entry >= take_profit_pct:
                    position = 0
                    entry_price = np.nan
                    equity *= (1.0 - tc)
                    did_trade = -1

        if position == 0 and buy:
            position = 1
            entry_price = price
            equity *= (1.0 - tc)
            did_trade = 1
        elif position == 1 and sell:
            position = 0
            entry_price = np.nan
            equity *= (1.0 - tc)
            did_trade = -1

        equity_curve.append(equity)
        pos_list.append(position)
        trade_flag.append(did_trade)

    out = df.copy()
    out["position"] = pos_list
    out["trade"] = trade_flag
    out["equity"] = equity_curve
    out["equity_ret"] = out["equity"].pct_change().fillna(0.0)
    return out


def perf_summary(bt: pd.DataFrame) -> dict:
    if bt.empty:
        return {}

    total_return = bt["equity"].iloc[-1] / bt["equity"].iloc[0] - 1.0

    daily = bt["equity_ret"]
    vol = daily.std(ddof=0) * np.sqrt(252)
    mean = daily.mean() * 252
    sharpe = (mean / vol) if vol > 0 else np.nan

    peak = bt["equity"].cummax()
    dd = bt["equity"] / peak - 1.0
    mdd = dd.min()

    trades = bt["trade"].replace(0, np.nan).dropna()
    num_trades = int(trades.abs().sum())

    return {
        "Total Return": float(total_return),
        "Annualized Vol": float(vol),
        "Annualized Mean": float(mean),
        "Sharpe (rf=0)": float(sharpe) if not np.isnan(sharpe) else None,
        "Max Drawdown": float(mdd),
        "Trade Events": num_trades,
    }


def _trade_signature(bt: pd.DataFrame) -> str:
    """Hashable signature to dedupe identical trade paths."""
    # position path is enough for your case
    arr = bt["position"].astype(np.int8).to_numpy()
    return str(hash(arr.tobytes()))


def grid_search(
    close_full: pd.Series,
    bt_index: pd.DatetimeIndex,
    sent_aligned_full: pd.Series,
    *,
    macd_fast=(6, 8, 12),
    macd_slow=(18, 20, 26),
    macd_signal=(4, 6, 9),
    zs_windows=(5, 10),
    buy_thresholds=(0.0, 0.3, 0.6),
    sell_thresholds=(0.0, -0.3, -0.6),
    stop_losses=(0.02, 0.03, 0.04),
    take_profits=(0.04, 0.06, 0.08),
    w_sent_fixed: float = W_SENT_FIXED,
    delay_signal: bool = True,
    use_prior_news: bool = True,
    min_trade_events: int = 2,
    top_n: int = 10,
) -> pd.DataFrame:
    close_bt = close_full.reindex(bt_index).dropna()
    sent_bt = sent_aligned_full.reindex(close_bt.index).fillna(0.0)
    if use_prior_news:
        sent_bt = sent_bt.shift(1).fillna(0.0)

    rows = []

    for fast in macd_fast:
        for slow in macd_slow:
            if fast >= slow:
                continue
            for sig in macd_signal:
                macd_hist_full = compute_macd(close_full, fast, slow, sig)["hist"]
                macd_hist_bt = macd_hist_full.reindex(close_bt.index).fillna(method="ffill")

                for zs_win in zs_windows:
                    macd_z = zscore(macd_hist_bt, window=zs_win).fillna(0.0)
                    sent_z = zscore(sent_bt, window=zs_win).fillna(0.0)

                    # Fixed sentiment weight (no tuning)
                    for w_sent in (float(w_sent_fixed),):
                        score = 1.0 * macd_z + float(w_sent) * sent_z

                        for buy_th in buy_thresholds:
                            for sell_th in sell_thresholds:
                                for sl in stop_losses:
                                    for tp in take_profits:
                                        bt = backtest(
                                            close_bt,
                                            score,
                                            stop_loss_pct=float(sl),
                                            take_profit_pct=float(tp),
                                            buy_th=float(buy_th),
                                            sell_th=float(sell_th),
                                            delay_signal=delay_signal,
                                        )
                                        stats = perf_summary(bt)
                                        trade_events = int(stats.get("Trade Events", 0))
                                        if trade_events < min_trade_events:
                                            continue

                                        sharpe = stats.get("Sharpe (rf=0)")
                                        sharpe_val = float(sharpe) if sharpe is not None else float("-inf")

                                        rows.append(
                                            {
                                                "fast": int(fast),
                                                "slow": int(slow),
                                                "signal": int(sig),
                                                "zs_win": int(zs_win),
                                                "w_sent": float(w_sent),
                                                "buy_th": float(buy_th),
                                                "sell_th": float(sell_th),
                                                "stop_loss": float(sl),
                                                "take_profit": float(tp),
                                                "Total Return": float(stats.get("Total Return", 0.0)),
                                                "Sharpe (rf=0)": sharpe_val,
                                                "Max Drawdown": float(stats.get("Max Drawdown", 0.0)),
                                                "Trade Events": trade_events,
                                                "_sig": _trade_signature(bt),
                                            }
                                        )

    if not rows:
        return pd.DataFrame()

    res = pd.DataFrame(rows)

    # Sort with tie-breakers
    res = res.sort_values(
        ["Sharpe (rf=0)", "Total Return", "Max Drawdown", "Trade Events"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    # De-duplicate identical trade paths so Top N isn't a wall of clones
    res_unique = res.drop_duplicates(subset=["_sig"], keep="first")

    cols = [
        "fast",
        "slow",
        "signal",
        "zs_win",
        "w_sent",
        "buy_th",
        "sell_th",
        "stop_loss",
        "take_profit",
        "Total Return",
        "Sharpe (rf=0)",
        "Max Drawdown",
        "Trade Events",
    ]

    print("\n=== Grid Search: Top Results (unique trade paths) ===")
    print(res_unique[cols].head(top_n).to_string(index=False))

    return res_unique


def main():
    end_date = utc_today_date() - timedelta(days=1)
    start_date = end_date - timedelta(days=LOOKBACK_DAYS)

    price_start = start_date - timedelta(days=60)
    price_end = end_date + timedelta(days=1)

    px = yf.download(TICKER, start=to_date_str(price_start), end=to_date_str(price_end), progress=False)
    if px.empty:
        raise RuntimeError("No price data returned from yfinance.")

    close_full = px["Close"].dropna().squeeze()

    from_dt = datetime.combine(start_date, datetime.min.time()).replace(tzinfo=timezone.utc)
    to_dt = datetime.combine(end_date, datetime.max.time()).replace(tzinfo=timezone.utc)

    news = newsapi_fetch_headlines(
        api_key=NEWSAPI_KEY,
        query=NEWS_QUERY,
        from_dt=from_dt,
        to_dt=to_dt,
        language=LANGUAGE,
        sort_by=SORT_BY,
        page_size=PAGE_SIZE,
    )

    daily_sent = build_daily_sentiment(news)

    # Align daily sentiment to trading dates (UTC date bucket)
    sent_aligned = pd.Series(0.0, index=close_full.index)
    sent_aligned.loc[sent_aligned.index.intersection(daily_sent.index)] = daily_sent.reindex(sent_aligned.index).fillna(0.0)

    # Backtest window index
    mask = (close_full.index.date >= start_date) & (close_full.index.date <= end_date)
    bt_index = close_full.loc[mask].index

    if RUN_GRID_SEARCH:
        results = grid_search(
            close_full,
            bt_index,
            sent_aligned,
            macd_fast=GRID_MACD_FAST,
            macd_slow=GRID_MACD_SLOW,
            macd_signal=GRID_MACD_SIGNAL,
            zs_windows=GRID_ZS_WINDOWS,
            buy_thresholds=GRID_BUY_TH,
            sell_thresholds=GRID_SELL_TH,
            stop_losses=GRID_STOP_LOSS,
            take_profits=GRID_TAKE_PROFIT,
            w_sent_fixed=W_SENT_FIXED,
            delay_signal=True,
            use_prior_news=True,
            min_trade_events=GRID_MIN_TRADE_EVENTS,
            top_n=GRID_TOP_N,
        )

        if results.empty:
            print("[GridSearch] No valid configs. Falling back to default params.")
            macd_hist = compute_macd(close_full, FAST, SLOW, SIGNAL)["hist"].reindex(bt_index)
            sent_bt = sent_aligned.reindex(bt_index).shift(1).fillna(0.0)
            score = zscore(macd_hist, 5).fillna(0.0) + W_SENT_FIXED * zscore(sent_bt, 5).fillna(0.0)
            bt = backtest(
                close_full.reindex(bt_index),
                score,
                stop_loss_pct=0.03,
                take_profit_pct=0.06,
                buy_th=0.0,
                sell_th=0.0,
                delay_signal=True,
            )
        else:
            best = results.iloc[0]
            fast = int(best["fast"])
            slow = int(best["slow"])
            sig = int(best["signal"])
            zs_win = int(best["zs_win"])
            w_sent = float(best["w_sent"])
            buy_th = float(best["buy_th"])
            sell_th = float(best["sell_th"])
            sl = float(best["stop_loss"])
            tp = float(best["take_profit"])

            close_bt = close_full.reindex(bt_index).dropna()
            macd_hist = compute_macd(close_full, fast, slow, sig)["hist"].reindex(close_bt.index)
            sent_bt = sent_aligned.reindex(close_bt.index).shift(1).fillna(0.0)
            score = zscore(macd_hist, zs_win).fillna(0.0) + w_sent * zscore(sent_bt, zs_win).fillna(0.0)

            print("\n=== Selected Best Params (unique-path grid) ===")
            print(best.drop(labels=["_sig"]).to_dict())

            bt = backtest(
                close_bt,
                score,
                stop_loss_pct=sl,
                take_profit_pct=tp,
                buy_th=buy_th,
                sell_th=sell_th,
                delay_signal=True,
            )
    else:
        close_bt = close_full.reindex(bt_index).dropna()
        macd_hist = compute_macd(close_full, FAST, SLOW, SIGNAL)["hist"].reindex(close_bt.index)
        sent_bt = sent_aligned.reindex(close_bt.index).shift(1).fillna(0.0)
        score = zscore(macd_hist, 5).fillna(0.0) + W_SENT_FIXED * zscore(sent_bt, 5).fillna(0.0)
        bt = backtest(
            close_bt,
            score,
            stop_loss_pct=0.03,
            take_profit_pct=0.06,
            buy_th=0.0,
            sell_th=0.0,
            delay_signal=True,
        )

    stats = perf_summary(bt)

    print("\n=== Backtest Window (UTC date) ===")
    print(f"{start_date} -> {end_date}")
    print(f"News headlines fetched: {len(news)}")

    print("\n=== Performance Summary ===")
    for k, v in stats.items():
        print(f"{k}: {v}")

    # ---- Plot outputs (only final/best run) ----
    try:
        import matplotlib.pyplot as plt

        # Equity curve
        plt.figure()
        plt.plot(bt.index, bt["equity"])
        plt.title("Equity Curve")
        plt.xlabel("Date")
        plt.ylabel("Equity")
        plt.tight_layout()
        plt.show()

        # Combined score (signal)
        plt.figure()
        plt.plot(bt.index, bt["score"])
        plt.axhline(0.0)
        plt.title("Combined Score")
        plt.xlabel("Date")
        plt.ylabel("Score")
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"Plot skipped: {e}")


if __name__ == "__main__":
    main()
