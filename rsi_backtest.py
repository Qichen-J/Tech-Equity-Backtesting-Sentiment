# macd_backtest.py
# Complete file: RSI backtest + monthly inverse-vol weights (strategy returns) + best single ticker
# - Single-parameter macd_backtest(df) (kept name for compatibility)
# - Long/flat RSI with per-trade TP/SL
# - Portfolios: Equal-weight, Monthly Inverse-Vol (based on strategy returns)
# - Best-performing single ticker (under this strategy) added to curves and summary
# - Optimized for speed where possible; plotting optional
# - main() pulls df via merge_multi_tickers_min.get_merged_df()

from __future__ import annotations
import numpy as np
import pandas as pd

def macd_backtest(df: pd.DataFrame):
    """
    NOTE: Function name kept as `macd_backtest` for backward-compatibility,
    but the underlying logic is RSI-based.

    Input
    -----
    df : pandas.DataFrame
        Multi-index (ticker, date) or wide/hourly frame returned by
        merge_multi_tickers_min.get_merged_df(). Must contain a price column
        named 'Close' (case-insensitive variants accepted).

    Returns
    -------
    dict with:
      'per_ticker': DataFrame (index: ['ticker','date']) with columns:
            [price, 'ret','rsi','position','trade_ret','equity']
      'weights_equal': DataFrame (daily equal weights)
      'weights_invvol': DataFrame (daily weights, monthly inverse-vol rebalanced)
      'portfolio_curves': DataFrame with ['equal_weight','invvol_weight','best_<TICKER>']
      'summary': DataFrame with CAGR / Sharpe / MaxDD for [Equal, InvVol, Best-Ticker]
      'best_ticker': str,
      'best_ticker_curve': pd.Series (index=date)
    """

    # ---------- Config ----------
    RSI_PERIOD = 14
    OVERBOUGHT = 70
    OVERSOLD   = 30
    TAKE_PROFIT = 0.10  # +10% from entry
    STOP_LOSS   = 0.05  # -5% from entry
    # --------------------------------------------

    data = df.copy()

    # ---- Normalize index to (ticker, date) ----
    if isinstance(data.index, pd.MultiIndex):
        # try to standardize names to ('ticker','date') and order
        idx_names = [str(s).lower() if s is not None else "" for s in data.index.names]
        rename_map = {}
        for i, n in enumerate(idx_names):
            if n in ('symbol', 'ticker'):
                rename_map[data.index.names[i]] = 'ticker'
            if n in ('date', 'datetime', 'time', 'timestamp'):
                rename_map[data.index.names[i]] = 'date'
        if rename_map:
            data.index = data.index.set_names([rename_map.get(n, n) for n in data.index.names])
        # reorder to (ticker, date)
        try:
            data = data.reorder_levels(['ticker', 'date']).sort_index()
        except Exception:
            pass
    else:
        # if single index with 'ticker' column, set as MultiIndex
        if 'ticker' in data.columns:
            data = data.set_index(['ticker', data.index]).rename_axis(['ticker','date'])

    # price column detection
    price_col = None
    for c in ['Close','close','Adj Close','adj_close','Price','price']:
        if c in data.columns:
            price_col = c
            break
    if price_col is None:
        raise ValueError("Price column not found. Expect one of ['Close','Adj Close','price'] in df.")

    # ensure date sorted within each ticker
    data = data.sort_index()

    # daily simple returns
    data['ret'] = data.groupby(level=0)[price_col].pct_change()

    # ----- RSI computation per ticker -----
    grp_price = data.groupby(level=0)[price_col]
    delta = grp_price.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.groupby(level=0, group_keys=False).apply(
        lambda s: s.ewm(alpha=1/RSI_PERIOD, adjust=False, min_periods=RSI_PERIOD).mean()
    )
    avg_loss = loss.groupby(level=0, group_keys=False).apply(
        lambda s: s.ewm(alpha=1/RSI_PERIOD, adjust=False, min_periods=RSI_PERIOD).mean()
    )
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    data['rsi'] = 100 - (100 / (1 + rs))
    data['rsi'] = data['rsi'].fillna(50.0)

    # ----- Apply TP/SL & build positions per ticker -----
    def apply_tp_sl(g: pd.DataFrame):
        price = g[price_col].values
        ret   = g['ret'].values
        rsi   = g['rsi'].values

        pos   = np.zeros(len(g), dtype=int)
        trade_ret = np.zeros(len(g), dtype=float)

        # RSI state machine:
        # enter long when RSI crosses up through OVERSOLD
        # exit to flat when RSI crosses down through OVERBOUGHT
        state = 0  # 0=flat, 1=long
        in_trade = False
        entry_price = np.nan

        def cross_up(prev, cur, level):
            return (prev < level) and (cur >= level)

        def cross_down(prev, cur, level):
            return (prev > level) and (cur <= level)

        for i in range(len(g)):
            prev_rsi = rsi[i-1] if i > 0 else rsi[i]

            # update regime
            if state == 0 and cross_up(prev_rsi, rsi[i], OVERSOLD):
                state = 1
            elif state == 1 and cross_down(prev_rsi, rsi[i], OVERBOUGHT):
                state = 0

            raw = state  # desired regime from RSI

            if not in_trade:
                if raw == 1 and (i == 0 or pos[i-1] == 0):
                    in_trade = True
                    pos[i] = 1
                    entry_price = price[i]
                else:
                    pos[i] = 0
            else:
                # in trade
                pos[i] = 1
                if i > 0:
                    trade_ret[i] = ret[i]

                # TP/SL against entry
                if entry_price is not None and entry_price > 0 and np.isfinite(entry_price):
                    up_from_entry = (price[i] / entry_price) - 1.0
                    if (up_from_entry >= TAKE_PROFIT) or (up_from_entry <= -STOP_LOSS):
                        in_trade = False
                        entry_price = np.nan

                # exit on regime flip
                if raw == 0:
                    in_trade = False
                    entry_price = np.nan

                if not in_trade:
                    pos[i] = 0

            # refresh entry price when (re)entering
            if pos[i] == 1 and (i == 0 or pos[i-1] == 0):
                entry_price = price[i]

        out = g.copy()
        out['position'] = pos
        out['trade_ret'] = trade_ret * pos  # only count while in position
        out['equity'] = (1.0 + out['trade_ret']).cumprod()
        return out

    per_ticker = data.groupby(level=0, group_keys=False).apply(apply_tp_sl)
    per_ticker_reset = per_ticker.reset_index()

    # ===== Build portfolios =====
    # Strategy daily returns wide (index=date, columns=ticker)
    trade_ret_wide = (
        per_ticker_reset.pivot(index='date', columns='ticker', values='trade_ret')
        .fillna(0.0)
        .sort_index()
    )

    # -------- Equal-weight (daily equal) --------
    tickers = trade_ret_wide.columns.tolist()
    N = max(len(tickers), 1)
    w_equal = pd.DataFrame(
        np.tile(1.0 / N, (len(trade_ret_wide), N)),
        index=trade_ret_wide.index, columns=tickers
    )
    port_equal = (w_equal * trade_ret_wide).sum(axis=1)
    eq_equal = (1.0 + port_equal).cumprod()

    # -------- Monthly inverse-vol (strategy returns) --------
    ret_wide = trade_ret_wide  # alias
    month_grp = ret_wide.groupby(pd.Grouper(freq='M'))
    monthly_vol = month_grp.std()
    # Avoid div-by-zero
    monthly_vol = monthly_vol.replace(0.0, np.nan)

    # weights per month ∝ 1/vol
    inv_vol = 1.0 / monthly_vol
    inv_vol = inv_vol.div(inv_vol.sum(axis=1), axis=0).fillna(0.0)

    # expand to daily weights (carry forward within month)
    w_inv_daily = inv_vol.reindex(ret_wide.index, method='ffill').fillna(method='ffill')
    w_inv_daily = w_inv_daily.fillna(0.0)

    port_inv = (w_inv_daily * ret_wide).sum(axis=1)
    eq_inv = (1.0 + port_inv).cumprod()

    # -------- Best single ticker (by final equity) --------
    equity_wide = (
        (1.0 + ret_wide).cumprod()
        .fillna(method='ffill')
        .fillna(1.0)
    )
    last_eq = equity_wide.iloc[-1].to_numpy()
    best_idx = int(np.nanargmax(last_eq))
    best_ticker = equity_wide.columns[best_idx]
    best_equity = equity_wide.iloc[:, best_idx].reindex(eq_equal.index).ffill()
    best_ret = ret_wide[best_ticker].fillna(0.0)

    # Curves to plot together
    portfolio_curves = pd.DataFrame(
        {'equal_weight': eq_equal, 'invvol_weight': eq_inv, f'best_{best_ticker}': best_equity},
        index=eq_equal.index
    )

    # ===== Performance summary =====
    def performance_stats(equity: pd.Series, ret: pd.Series, freq=252):
        eq = np.asarray(equity, dtype=float)
        r  = np.asarray(ret, dtype=float)
        n = eq.shape[0]
        if n == 0:
            return {'CAGR': np.nan, 'Sharpe': np.nan, 'MaxDD': np.nan}
        # CAGR
        try:
            days = (equity.index[-1] - equity.index[0]).days
            years = max(days / 365.25, 1e-9)
        except Exception:
            years = max(n / 252.0, 1e-9)
        cagr = eq[-1] ** (1.0 / years) - 1.0
        # Sharpe (daily -> annual)
        m = np.nanmean(r)
        s = np.nanstd(r)
        sharpe = (np.sqrt(freq) * m / (s + 1e-12)) if np.isfinite(s) and s > 0 else np.nan
        # Max Drawdown
        roll_max = np.maximum.accumulate(eq)
        dd = eq / (roll_max + 1e-12) - 1.0
        maxdd = np.nanmin(dd)
        return {'CAGR': cagr, 'Sharpe': sharpe, 'MaxDD': maxdd}

    summary = pd.DataFrame.from_dict({
        'Equal-Weight':  performance_stats(eq_equal, port_equal),
        'InvVol-Weight': performance_stats(eq_inv,   port_inv),
        f'Best-{best_ticker}': performance_stats(best_equity, best_ret)
    }, orient='index')

    # ----- Plot (optional): three curves in one chart -----
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 5))
    portfolio_curves.plot(ax=plt.gca())
    plt.title("RSI Strategy: Equal vs InvVol vs Best-Ticker")
    plt.ylabel("Equity")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # shape outputs
    per_ticker_out = per_ticker.reset_index()
    per_ticker_out = per_ticker_out.rename(columns={price_col: 'price'})
    out = {
        'per_ticker': per_ticker_out[['ticker','date','price','ret','rsi','position','trade_ret','equity']].set_index(['ticker','date']),
        'weights_equal': w_equal,
        'weights_invvol': w_inv_daily,
        'portfolio_curves': portfolio_curves,
        'summary': summary,
        'best_ticker': best_ticker,
        'best_ticker_curve': best_equity,
    }
    return out

def main():
    """
    Runner:
    - imports get_merged_df() from merge_multi_tickers_min (same folder)
    - runs RSI backtest and prints summary
    """
    from merge_multi_tickers_min import get_merged_df

    df = get_merged_df(verbose=True)
    results = macd_backtest(df)

    print("\n==== Portfolio Summary ====")
    try:
        print(results["summary"].round(4))
    except Exception:
        print(results["summary"])

    # Optional export:
    # results["portfolio_curves"].to_csv("rsi_portfolio_curves.csv", index=True)

if __name__ == "__main__":
    main()
