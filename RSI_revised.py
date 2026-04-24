from __future__ import annotations
import numpy as np
import pandas as pd
import merge_multi_tickers_min as mt
import yfinance as yf
df=mt.get_merged_df(None,None,True,False)
def _extract_price_wide(df: pd.DataFrame,price_col:str="Close"):
    import pandas as pd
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
def _rsi_wilder(px, period: int=14):
    delta=px.diff()
    gain=delta.clip(lower=0.0)
    loss=(-delta).clip(lower=0.0)

    alpha=1.0/period
    avg_gain=gain.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_loss=loss.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    rs=avg_gain/avg_loss
    rsi=100.0-100.0/(1.0+rs)
    return rsi

def grid_search_rsi_equal(
        df: pd.DataFrame,
        price_col: str = "Close",
        period_list=(7, 14, 21),
        lower_list=(25.0, 30.0, 35.0),
        upper_list=(65.0, 70.0, 75.0),
        use_tp_sl: bool = False,
):
    results = []
    for period in period_list:
        for lower in lower_list:
            for upper in upper_list:
                if upper <= lower:
                    continue
                res = rsi_equal_weight_tp_sl(
                    df=df,
                    price_col=price_col,
                    period=period,
                    lower=lower,
                    upper=upper,
                    tp=0.06,
                    sl=0.04,
                    allow_same_day_exit=False,
                    use_tp_sl=use_tp_sl,
                )
                curve = res["equity_curve"]
                sr = _sharpe_ratio_from_curve(curve)
                mdd = _max_drawdown(curve)
                results.append({
                    "period": period,
                    "lower": lower,
                    "upper": upper,
                    "Sharpe": sr,
                    "MaxDrawdown": mdd,
                })
    out = pd.DataFrame(results)
    if not out.empty:
        out = out.sort_values("Sharpe", ascending=False).reset_index(drop=True)
    return out

def rsi_equal_weight_tp_sl(
        df,
        price_col: str="Close",
        period: int=14,
        lower: float=30.,
        upper: float=70.0,
        tp: float=0.06,
        sl: float=0.04,
        allow_same_day_exit: bool=False,
        use_tp_sl: bool=False,
):
    px=_extract_price_wide(df,price_col=price_col).sort_index()
    tickers=list(px.columns)

    rets=px.pct_change().fillna(0.0)
    rsi=_rsi_wilder(px,period=period)

    per_ticker_daily=pd.DataFrame(0.0,index=px.index,columns=tickers)
    entries, exits={t:[] for t in tickers},{t: [] for t in tickers}

    for t in tickers:
        prices=px[t].values
        rr=rets[t].values
        r=rsi[t].values

        in_pos=False
        entry_price=np.nan

        strat=np.zeros_like(rr, dtype=float)

        for i in range(1,len(prices)):
            if not in_pos:
                if (r[i]>=lower) and (r[i-1]<lower):
                    in_pos=True
                    entry_price=prices[i]
                    entries[t].append((px.index[i],float(entry_price)))
                strat[i]=0.0
            else:
                strat[i]=rr[i]

                perf_from_entry=prices[i]/entry_price-1.0
                tp_hit=use_tp_sl and (perf_from_entry>=tp)
                sl_hit=use_tp_sl and (perf_from_entry<=-sl)
                overbought=r[i]>=upper

                if tp_hit or sl_hit or overbought:
                    exit_idx=(i+1) if ((not allow_same_day_exit) and (i+1<len(prices))) else i
                    reason="TP" if tp_hit else ("SL" if sl_hit else "RSI>=upper")
                    exits[t].append((px.index[exit_idx], float(prices[exit_idx]),reason))
                    in_pos=False
                    entry_price=np.nan
        per_ticker_daily[t]=strat
    daily=per_ticker_daily.mean(axis=1).fillna(0.0)
    equity_curve=(1.0+daily).cumprod()

    return{
        "daily":daily,
        "equity_curve":equity_curve,
        "per_ticker_daily":per_ticker_daily,
        "entries":entries,
        "exits":exits,
    }
def rsi_weighted_tp_sl(
        df,
        price_col: str="Close",
        period: int=14,
        lower: float=30.0,
        upper: float=70.0,
        tp: float=0.06,
        sl: float=0.04,
        allow_same_day_exit: bool=False,
        use_tp_sl: bool=False,
        lookback: int=60,
        rebalance: str="M",
        min_weight: float=0.0,
        max_weight: float=1.0,
):
    base=rsi_equal_weight_tp_sl(
        df=df,
        price_col=price_col,
        period=period,
        lower=lower,
        upper=upper,
        tp=tp,
        sl=sl,
        allow_same_day_exit=allow_same_day_exit,
        use_tp_sl=use_tp_sl,
    )
    per_ticker=base["per_ticker_daily"].copy()

    rolling_vol=per_ticker.rolling(lookback,min_periods=lookback).std(ddof=0).shift(1)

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

def _buy_and_hold_curve_from_price(px_series: pd.Series):
    px_series=px_series.sort_index().astype(float)
    r=px_series.pct_change().fillna(0.0)
    return (1.0+r).cumprod()
def _series_to_daily_returns(curve):
    if isinstance(curve, pd.DataFrame):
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
    names.append(benchmark_name)
    curves.append(benchmark_curve)
    for name, crv in zip(names,curves):
        sr=_sharpe_ratio_from_curve(crv, periods_per_year=periods_per_year, rf_annual=rf_annual)
        mdd=_max_drawdown(crv)
        records.append({"Name":name, "Sharpe":sr, "MaxDrawdown":mdd})\
    
    out=pd.DataFrame.from_records(records).set_index("Name")
    return out

def get_best_single_ticker_curve(per_ticker_daily):
    single_curves=(1.0+per_ticker_daily).cumprod()
    best_ticker=single_curves.iloc[-1].idxmax()
    return best_ticker, single_curves[best_ticker]

def plot_three_curves(
        df,
        price_col='Close',
        period=14, lower=30.0, upper=70.0, tp=0.06, sl=0.04, allow_same_day_exit=False,
        lookback=60, rebalance='M',
        title="RSI Strategy: Equal vs Weighted vs Best Single",
        save_path=None,
        show=True,
):
    import matplotlib.pyplot as plt
    eq_res=rsi_equal_weight_tp_sl(
        df,price_col=price_col, period=period, lower=lower, upper=upper,
        tp=tp, sl=sl, allow_same_day_exit=allow_same_day_exit
    )
    wt_res = rsi_weighted_tp_sl(
        df, price_col=price_col, period=period, lower=lower,upper=upper,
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
    qqq_curve=qqq_curve.loc[idx]

    plt.figure(figsize=(9,5))
    plt.plot(eq_curve, label='Equal-Weight')
    plt.plot(wt_curve, label='Weighted (Inverse-Vol)')
    plt.plot(best_curve, label=f"Best Single ({best_ticker})")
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
        "qqq_curve":qqq_curve,
    }
out=plot_three_curves(
    df,
    price_col="Close",
    period=14, lower=30.0, upper=70.0,
    tp=0.06, sl=0.04,
    allow_same_day_exit=False,
    lookback=60, rebalance="M",
    title="Equal vs Weighted vs Best Single",
    save_path=None,
    show=True
)
print("Best single ticker:", out["best_ticker"])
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
print("\n=== RSI equal-weight grid search (no TP/SL) ===")
gs_rsi = grid_search_rsi_equal(df)
print(gs_rsi.head(10).to_string(float_format=lambda x: f"{x:.4f}"))

                        