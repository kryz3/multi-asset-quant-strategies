"""
Bonds Duration Rotation Strategy

Tactical allocation across Treasury durations based on momentum
"""

import sys
sys.path.append('../..')

import numpy as np
import pandas as pd
import yfinance as yf
from utils import perf_stats_daily


def download_treasury_etfs(start="2010-01-01", end=None):
    tickers = ["SHY", "IEI", "IEF", "TLT"]
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame()
    return px.dropna()


def run(start="2012-01-01", end=None, lookback=63, skip=5, fee_bps=3, rebalance_days=21):
    """Run the bonds duration rotation strategy"""

    prices = download_treasury_etfs(start=start, end=end)
    rets = prices.pct_change(fill_method=None)

    p1 = prices.shift(skip)
    p0 = prices.shift(skip + lookback)
    mom = (p1 / p0) - 1.0

    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    rebal_dates = prices.index[::rebalance_days]

    for t in rebal_dates:
        if t not in mom.index:
            continue
        scores = mom.loc[t].dropna()
        if len(scores) == 0:
            continue
        best = scores.idxmax()
        weights.loc[t, best] = 1.0

    weights = weights.replace(0, np.nan).ffill().fillna(0.0)
    w = weights.shift(1).fillna(0.0)

    port_ret_gross = (w * rets).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1)
    costs = (fee_bps / 1e4) * turnover
    port_ret_net = (port_ret_gross - costs).fillna(0.0)
    equity = (1.0 + port_ret_net).cumprod()
    stats = perf_stats_daily(port_ret_net)

    return {
        "name": "Bonds Duration",
        "stats": stats,
        "daily_returns": port_ret_net,
        "equity": equity,
        "weights": w,
        "turnover": turnover
    }


if __name__ == "__main__":
    result = run(start="2013-01-01")
    print(result["stats"])
    print(f"Final equity: {result['equity'].iloc[-1]:.2f}")
