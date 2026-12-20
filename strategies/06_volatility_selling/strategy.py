"""
Volatility Selling Strategy

Short volatility (VXX) with dynamic hedging during market stress

This is a contrarian strategy that profits from volatility decay,
but includes protection during volatility spikes.
"""

import sys
sys.path.append('../..')

import numpy as np
import pandas as pd
import yfinance as yf
from utils import perf_stats_daily


def run(start="2012-01-01", end=None, vix_threshold=20, lookback=20,
        fee_bps=10, leverage=1.0):
    """
    Run the volatility selling strategy

    Strategy logic:
    - Short VXX (inverse volatility) when VIX is below threshold
    - Go to cash when VIX spikes above threshold (risk-off)
    - Uses rolling volatility for dynamic position sizing

    Parameters:
    -----------
    vix_threshold : float
        VIX level above which to reduce exposure
    lookback : int
        Lookback for volatility calculation
    """

    # Download VXX (short volatility) and VIX
    try:
        vxx_data = yf.download("VXX", start=start, end=end, auto_adjust=True, progress=False)
        vix_data = yf.download("^VIX", start=start, end=end, auto_adjust=True, progress=False)

        vxx = vxx_data["Close"]
        vix = vix_data["Close"]

        # Align indices
        common_idx = vxx.index.intersection(vix.index)
        vxx = vxx.loc[common_idx]
        vix = vix.loc[common_idx]

    except Exception as e:
        print(f"Error downloading data: {e}")
        return {
            "name": "Volatility Selling",
            "stats": pd.Series(dtype=float),
            "daily_returns": pd.Series(dtype=float),
            "equity": pd.Series(dtype=float)
        }

    # Calculate returns
    vxx_ret = vxx.pct_change(fill_method=None)

    # Position: SHORT VXX (so we inverse the returns)
    # When VIX < threshold: full short position (-1.0)
    # When VIX > threshold: flat (0.0)
    position = pd.Series(-leverage, index=vxx.index)  # Short position
    position[vix > vix_threshold] = 0.0  # Go to cash when VIX spikes

    # Shift position to avoid look-ahead
    position = position.shift(1).fillna(0.0)

    # Portfolio returns (inverse of VXX when short)
    port_ret_gross = -position * vxx_ret  # Negative because we're short

    # Transaction costs
    turnover = position.diff().abs()
    costs = (fee_bps / 1e4) * turnover

    port_ret_net = (port_ret_gross - costs).fillna(0.0)
    equity = (1.0 + port_ret_net).cumprod()
    stats = perf_stats_daily(port_ret_net)

    return {
        "name": "Volatility Selling",
        "stats": stats,
        "daily_returns": port_ret_net,
        "equity": equity,
        "position": position
    }


if __name__ == "__main__":
    result = run(start="2013-01-01")
    print(result["stats"])
    print(f"Final equity: {result['equity'].iloc[-1]:.2f}")
