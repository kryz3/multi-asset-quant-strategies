"""
Utility functions shared across strategies
"""
import numpy as np
import pandas as pd


def perf_stats_daily(r: pd.Series, trading_days=252):
    """
    Calculate performance statistics from daily returns.

    Parameters:
    -----------
    r : pd.Series
        Daily returns
    trading_days : int
        Number of trading days per year (default: 252)

    Returns:
    --------
    pd.Series with:
        - AnnReturn: Annualized return
        - AnnVol: Annualized volatility
        - Sharpe: Sharpe ratio
        - MaxDrawdown: Maximum drawdown
        - Days: Number of trading days
    """
    r = r.dropna()
    if len(r) == 0:
        return pd.Series(dtype=float)

    ann_ret = (1 + r).prod() ** (trading_days / len(r)) - 1
    ann_vol = r.std() * np.sqrt(trading_days)
    sharpe = np.nan if ann_vol == 0 else ann_ret / ann_vol

    eq = (1 + r).cumprod()
    peak = eq.cummax()
    dd = eq / peak - 1
    max_dd = dd.min()

    return pd.Series({
        "AnnReturn": ann_ret,
        "AnnVol": ann_vol,
        "Sharpe": sharpe,
        "MaxDrawdown": max_dd,
        "Days": len(r),
    })
