from __future__ import annotations
import numpy as np
import pandas as pd
import merge_multi_tickers_min as mt
import yfinance as yf
df=mt.get_merged_df(None,None,True,False)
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
    sl: float = 0.05,
    allow_same_day_exit: bool = False,
    use_tp_sl: bool=True,
    lookback: int = 60,        
    rebalance: str = "M",      
    min_weight: float = 0.0,   
    max_weight: float = 1.0,   
):
    base=macd_equal_weight_tp_sl(
        df=df,
        price_col=price_col,
        fast=fast,
        slow=slow,
        signal=signal,
        tp=tp,
        sl=sl,
        allow_same_day_exit=allow_same_day_exit,
        use_tp_sl=use_tp_sl
    )
    per_ticker =base["per_ticker_daily"].copy()
    
    rolling_vol=per_ticker.rolling(lookback, min_periods=lookback).std(ddof=0).shift(1)

    period=per_ticker.index.to_period(rebalance if rebalance else "M")
    is_first_of_period=(period!=period.shift(1))
    rebal_dates=per_ticker.index[is_first_of_period]
    weights=pd.DataFrame(index=per_ticker.index, columns=per_ticker.columns, dtype=float)

    def _normalize_and_clip(w: pd.Series):
        w=w.replace([np.inf, -np.inf], np.nan)
        if w.notna().sum()==0:
            w=pd.Series(1.0, index=w.index)
        w=w/w.sum()
        if min_weight is not None or max_weight is not None:
            w=w.clip(lower=min_weight, upper=max_weight)
            s=w.sum()
            if s>0:
                w=w/s
            else:
                w=pd.Series(1.0/len(w), index=w.index)
        return w
    last_w=None
    for dt in per_ticker.index:
        if dt in rebal_dates:
            vol_now=rolling_vol.loc[dt]
            inv_vol=1.0/vol_now
            w= _normalize_and_clip(inv_vol)
            last_w=w
        if last_w is None:
            last_w=pd.Series(1.0/per_ticker.shape[1], index=per_ticker.columns)
        weights.loc[dt]=last_w.values
    weights=weights.fillna(method="ffill")
    if weights.isna().any().any():
        eq=pd.Series(1.0/per_ticker.shape[1], index=per_ticker.columns)
        weights=weights.fillna(eq)
    daily=(per_ticker*weights).sum(axis=1)
    equity_curve=(1.0+daily).cumprod()

    return{
        "daily": daily,
        "equity_curve":equity_curve,
        "per_ticker_daily":per_ticker,
        "weights":weights,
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
        price_col='Close',
        fast=6, slow=20, signal=4, tp=0.07, sl=0.05, allow_same_day_exit=False,
        lookback=60, rebalance='M',
        title="Strategy Equity Curves",
        save_path=None,
        show=True,
):
    import matplotlib.pyplot as plt
    eq_res=macd_equal_weight_tp_sl(
        df,price_col=price_col, fast=fast, slow=slow, signal=signal,
        tp=tp, sl=sl, allow_same_day_exit=allow_same_day_exit
    )
    wt_res = macd_weighted_tp_sl(
        df, price_col=price_col, fast=fast, slow=slow, signal=signal,
        tp=tp, sl=sl, allow_same_day_exit=allow_same_day_exit,
        lookback=lookback, rebalance=rebalance
    )

    eq_curve=eq_res['equity_curve']
    wt_curve=wt_res['equity_curve']

    best_ticker, best_curve=get_best_single_ticker_curve(eq_res['per_ticker_daily'])

    qqq_data=yf.download(
        'QQQ',
        start=str(eq_curve.index[0].date()),
        end=str(eq_curve.index[-1].date())
    )
    if 'Close' in qqq_data.columns and not qqq_data['Close'].empty:
        qqq_curve=_buy_and_hold_curve_from_price(qqq_data['Close'])
    else:
        qqq_curve=None
    idx=eq_curve.index.intersection(wt_curve.index).intersection(best_curve.index)
    idx=idx.intersection(qqq_curve.index)
    eq_curve=eq_curve.loc[idx]
    wt_curve=wt_curve.loc[idx]
    best_curve=best_curve.loc[idx]
    if qqq_curve is not None:
        qqq_curve=qqq_curve.loc[idx]
    plt.figure(figsize=(9,5))
    plt.plot(eq_curve, label='Equal-Weight')
    plt.plot(wt_curve, label='Weighted (Inverse-Vol)')
    plt.plot(best_curve, label=f"Best Single ({best_ticker})")
    if qqq_curve is not None:
        plt.plot(qqq_curve, label='QQQ Buy & Hold',linestyle='--')
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Equity(Start=1.0)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    return{
        "eq_curve": eq_curve,
        "wt_curve": wt_curve,
        "best_ticker": best_ticker,
        "best_curve": best_curve,
        "qqq_curve": qqq_curve
    }
out=plot_three_curves(
    df,
    price_col="Close",
    fast=6, slow=20, signal=4,
    tp=0.07, sl=0.05,
    allow_same_day_exit=False,
    lookback=60, rebalance="M",
    title="Equal vs Weighted vs Best Single",
    save_path=None,
    show=True
)
print("Best single ticker:", out["best_ticker"])


def _series_to_daily_returns(curve):
    if isinstance(curve,pd.DataFrame):
        if curve.shape[1]==1:
            curve=curve.iloc[:,0]
        else:
            curve=curve.mean(axis=1)
    r=curve.pct_change()
    return r.fillna(0.0)

def _max_drawdown(curve):
    roll_max=curve.cummax()
    dd=curve/roll_max-1.0
    return float(dd.min())

def _sharpe_ratio_from_curve(
        curve,
        periods_per_year: int=252,
        rf_annual: float=0.0
):
    r=_series_to_daily_returns(curve)
    if r.std(ddof=0)==0:
        return np.nan
    rf_daily=rf_annual/periods_per_year
    excess=r-rf_daily
    sr=excess.mean()/(r.std(ddof=0))
    return float(sr*np.sqrt(periods_per_year))

def grid_search_macd_equal(
        df: pd.DataFrame,
        price_col: str = "Close",
        fast_list=(6, 8, 10, 12),
        slow_list=(20, 26, 30, 40),
        signal_list=(4, 5, 9),
        use_tp_sl: bool = True,
):
    results = []
    for fast in fast_list:
        for slow in slow_list:
            if slow <= fast:
                continue
            for signal in signal_list:
                res = macd_equal_weight_tp_sl(
                    df=df,
                    price_col=price_col,
                    fast=fast,
                    slow=slow,
                    signal=signal,
                    tp=0.07,
                    sl=0.05,
                    allow_same_day_exit=False,
                    use_tp_sl=use_tp_sl,
                )
                curve = res["equity_curve"]
                sr = _sharpe_ratio_from_curve(curve)
                mdd = _max_drawdown(curve)
                results.append({
                    "fast": fast,
                    "slow": slow,
                    "signal": signal,
                    "Sharpe": sr,
                    "MaxDrawdown": mdd,
                })
    out = pd.DataFrame(results)
    if not out.empty:
        out = out.sort_values("Sharpe", ascending=False).reset_index(drop=True)
    return out

def compute_curves_metrics(
        eq_curve:pd.Series,
        wt_curve:pd.Series,
        best_curve:pd.Series,
        benchmark_curve: pd.Series,
        benchmark_name: str="QQQ Buy&Hold",
        periods_per_year:int=252,
        rf_annual:float=0.0
):
    records=[]
    names=["Equal-Weight","Weighted","Best Single"]
    curves=[eq_curve,wt_curve,best_curve]

    if benchmark_curve is not None:
        names.append(benchmark_name)
        curves.append(benchmark_curve)

    for name, crv in zip(names,curves):
        sr=_sharpe_ratio_from_curve(crv, periods_per_year=periods_per_year, rf_annual=rf_annual)
        mdd=_max_drawdown(crv)
        records.append({"Name":name, "Sharpe":sr, "MaxDrawdown":mdd})\
    
    out=pd.DataFrame.from_records(records).set_index("Name")
    return out
metrics=compute_curves_metrics(
    out["eq_curve"],
    out["wt_curve"],
    out["best_curve"],
    benchmark_curve=out.get("qqq_curve"),
    benchmark_name="QQQ Buy&Hold",
    periods_per_year=252,
    rf_annual=0.0
)
print(metrics.to_string(float_format=lambda x: f"{x:.4f}"))
##qqq_metrics, qqq_curves = run_macd_experiments_qqq(start="2015-01-01")
##print("\n=== QQQ MACD variants vs Buy & Hold ===")
##print(qqq_metrics.to_string(float_format=lambda x: f"{x:.4f}"))

##print("\n=== MACD equal-weight grid search (no TP/SL) ===")
##gs = grid_search_macd_equal(df)
##print(gs.head(10).to_string(float_format=lambda x: f"{x:.4f}"))



