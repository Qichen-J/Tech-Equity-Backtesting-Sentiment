from __future__ import annotations
import numpy as np
import pandas as pd


def macd_backtest(df: pd.DataFrame):
    """
    Run a MACD(12,26,9) backtest with per-trade TP/SL across multiple tickers and build
    (a) equal-weight portfolio
    (b) monthly inverse-volatility (based on STRATEGY returns) portfolio
    plus the best single ticker under this strategy.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain:
        - 'ticker' (column or index level)
        - 'date' (column or index level), parseable as datetime
        - one price column (picked from: ['Adj Close','Adj_Close','adj_close','Close','close','Price','price'])
          or else the first numeric column will be used.

    Returns
    -------
    out : dict
        {
          'per_ticker': DataFrame (index: ['date','ticker']) with columns:
              [price, 'ret','macd','macd_signal','position','trade_ret','equity']
          'weights_equal': DataFrame (daily equal weights)
          'weights_invvol': DataFrame (daily weights, monthly inverse-vol rebalanced)
          'portfolio_curves': DataFrame with ['equal_weight','invvol_weight','best_<TICKER>']
          'summary': DataFrame with CAGR / Sharpe / MaxDD for [Equal, InvVol, Best-Ticker]
          'best_ticker': str,
          'best_ticker_curve': pd.Series (index=date)
        }
    """

    # ---------- Config ----------
    FAST = 12
    SLOW = 26
    SIGNAL = 9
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
            elif n in ('date', 'datetime', 'dt'):
                rename_map[data.index.names[i]] = 'date'
        if rename_map:
            data.index = data.index.set_names([rename_map.get(n, n) for n in data.index.names])
        # ensure order
        if data.index.names == ['date', 'ticker']:
            data = data.reorder_levels(['ticker', 'date']).sort_index()
        elif data.index.names != ['ticker', 'date']:
            # fallback: reset and set clean index
            data = data.reset_index()
    if not isinstance(data.index, pd.MultiIndex):
        # columns path
        col_lower = {c.lower(): c for c in data.columns}
        if 'ticker' not in col_lower or 'date' not in col_lower:
            raise ValueError("Input df must include 'ticker' and 'date'.")
        data = data.rename(columns={col_lower['ticker']: 'ticker', col_lower['date']: 'date'})
        data['date'] = pd.to_datetime(data['date'])
        data = data.sort_values(['ticker', 'date']).set_index(['ticker', 'date'])

    # ---- Determine price column ----
    candidates = ['Adj Close', 'Adj_Close', 'adj_close', 'Close', 'close', 'Price', 'price']
    price_col = None
    for c in candidates:
        if c in data.columns:
            price_col = c
            break
    if price_col is None:
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            raise ValueError("No numeric columns found to infer price.")
        price_col = numeric_cols[0]

    # Keep only price; de-duplicate
    data = data[[price_col]].copy()
    data = data[~data.index.duplicated(keep='last')]

    # Raw daily returns (per ticker, on price)
    data['ret'] = data.groupby(level=0)[price_col].pct_change()

    # ----- MACD via transform (fast, avoids index join issues) -----
    grp_price = data.groupby(level=0)[price_col]
    ema_fast = grp_price.transform(lambda x: x.ewm(span=FAST, adjust=False).mean())
    ema_slow = grp_price.transform(lambda x: x.ewm(span=SLOW, adjust=False).mean())
    data['macd'] = ema_fast - ema_slow
    data['macd_signal'] = (
        data.groupby(level=0)['macd'].transform(lambda x: x.ewm(span=SIGNAL, adjust=False).mean())
    )
    data['raw_long'] = ((data['macd'] > data['macd_signal']).fillna(False)).astype(int)

    # ----- Apply TP/SL & build positions per ticker -----
    def apply_tp_sl(g: pd.DataFrame):
        price = g[price_col].values
        ret   = g['ret'].values
        raw   = g['raw_long'].values

        pos   = np.zeros(len(g), dtype=int)
        trade_ret = np.zeros(len(g), dtype=float)
        in_trade = False
        entry_price = np.nan

        for i in range(len(g)):
            if not in_trade:
                # enter on 0->1 cross
                if raw[i] == 1 and (i == 0 or raw[i-1] == 0):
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
                if entry_price is not None and entry_price > 0:
                    up_from_entry = (price[i] / entry_price) - 1.0
                    if up_from_entry >= TAKE_PROFIT or up_from_entry <= -STOP_LOSS:
                        in_trade = False
                        entry_price = np.nan
                # or exit on raw flip
                if raw[i] == 0:
                    in_trade = False
                    entry_price = np.nan

                if not in_trade:
                    pos[i] = 0

            # refresh entry price when (re)entering
            if pos[i] == 1 and (i == 0 or pos[i-1] == 0):
                entry_price = price[i]

        out = g.copy()
        out['position'] = pos
        out['trade_ret'] = trade_ret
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

    # -------- Monthly inverse-vol (strategy returns) — accelerated version --------
    # Step 1: aggregate to monthly vol first (std of daily strategy returns within each month)
    ret_wide = trade_ret_wide  # alias
    # Version-safe monthly volatility: std within each month, drop months with <10 obs
    month_grp = ret_wide.groupby(pd.Grouper(freq='M'))
    monthly_vol = month_grp.std()           # pandas std (ddof=1) at month frequency
    monthly_cnt = month_grp.count()         # how many daily obs per month
    monthly_vol = monthly_vol.mask(monthly_cnt < 10)  # months with <10 trading days -> NaN

    # Step 2: rolling 3 months on monthly vol (smoother proxy of 63-day vol)
    rolling_vol_M = monthly_vol.rolling(3, min_periods=1).mean()

    # Step 3: inverse vol weights at month-end, row-normalize, then ffill to daily
    inv_vol = 1.0 / rolling_vol_M.replace(0, np.nan)
    inv_vol = inv_vol.fillna(inv_vol.median())                    # column-wise fallback
    w_monthly = inv_vol.div(inv_vol.sum(axis=1), axis=0)          # per-row normalize
    w_inv_df = w_monthly.reindex(ret_wide.index).ffill()          # expand to daily

    port_inv = (w_inv_df * ret_wide).sum(axis=1)
    eq_inv   = (1.0 + port_inv).cumprod()

    # -------- Best single ticker under THIS strategy --------
    equity_wide = (
        per_ticker_reset.pivot(index='date', columns='ticker', values='equity')
        .sort_index()
    )
    # use numpy for speed to find argmax of the last row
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

    # ===== Performance summary (NumPy accelerated) =====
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
        s = np.nanstd(r)  # population std (ddof=0)
        sharpe = (np.sqrt(freq) * m / (s + 1e-12)) if np.isfinite(s) and s > 0 else np.nan
        # Max Drawdown from equity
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
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(9, 5))
        portfolio_curves.plot(ax=plt.gca())
        plt.title('MACD Strategy: Equal vs Monthly InvVol (Strategy Ret) vs Best Single Ticker')
        plt.xlabel('Date')
        plt.ylabel('Equity (Start = 1.0)')
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print("[Info] matplotlib not available or plotting failed, skipped chart:", e)

    # Pack outputs (index as (date, ticker) for readability)
    per_ticker_out = per_ticker.reset_index().set_index(['date', 'ticker']).sort_index()

    out = {
        'per_ticker': per_ticker_out[[price_col, 'ret', 'macd', 'macd_signal', 'position', 'trade_ret', 'equity']],
        'weights_equal': w_equal,
        'weights_invvol': w_inv_df,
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
    - runs MACD backtest and prints summary
    """
    from merge_multi_tickers_min import get_merged_df

    df = get_merged_df(verbose=True)  # you can pass tickers=[...], floor='2016-01-01', etc.
    results = macd_backtest(df)

    print("\n==== Portfolio Summary ====")
    # faster display than heavy to_string on wide frames
    try:
        print(results["summary"].round(4))
    except Exception:
        print(results["summary"])

    # Optional export
    # results["portfolio_curves"].to_csv("macd_portfolio_curves.csv", index=True)
    # print("Exported: macd_portfolio_curves.csv")


if __name__ == "__main__":
    main()
