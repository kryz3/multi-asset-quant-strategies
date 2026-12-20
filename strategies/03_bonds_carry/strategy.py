"""
Bonds Carry Strategy

Buy and hold long duration bonds (TLT) for yield premium
"""

import sys
sys.path.append('../..')

import pandas as pd
import yfinance as yf
from utils import perf_stats_daily


def run(start="2012-01-01", end=None, fee_bps=3):
    """Run the bonds carry strategy"""

    tickers = ["SHY", "IEI", "IEF", "TLT"]
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame()
    prices = px.dropna()

    rets = prices.pct_change(fill_method=None)
    port_ret = rets["TLT"]

    costs = pd.Series(fee_bps / 1e4, index=port_ret.index)
    costs.iloc[1:] = 0

    port_ret_net = (port_ret - costs).fillna(0.0)
    equity = (1.0 + port_ret_net).cumprod()
    stats = perf_stats_daily(port_ret_net)

    return {
        "name": "Bonds Carry",
        "stats": stats,
        "daily_returns": port_ret_net,
        "equity": equity
    }


if __name__ == "__main__":
    result = run(start="2013-01-01")
    print(result["stats"])
    print(f"Final equity: {result['equity'].iloc[-1]:.2f}")
