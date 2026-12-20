"""
Global Macro Regime-Switching Strategy

Dynamic allocation across asset classes based on economic regime detection

Regimes:
- Growth + Low Vol: Risk-on (stocks, commodities)
- Growth + High Vol: Balanced (mix)
- Recession + Low Vol: Bonds, defensive
- Recession + High Vol: Cash, gold
"""

import sys
sys.path.append('../..')

import numpy as np
import pandas as pd
import yfinance as yf
from utils import perf_stats_daily


def download_macro_assets(start="2010-01-01", end=None):
    """
    Download multi-asset universe:
    - SPY: Equities (growth proxy)
    - TLT: Long bonds (safe haven)
    - GLD: Gold (crisis hedge)
    - DBC: Commodities (growth proxy)
    - SHY: Cash proxy
    """
    tickers = ["SPY", "TLT", "GLD", "DBC", "SHY"]
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame()
    return px.dropna()


def detect_regime(spy_ret, spy_vol, growth_threshold=0.0, vol_threshold=0.15):
    """
    Detect market regime based on SPY returns and volatility

    Regimes:
    1. Growth + Low Vol  -> Risk-on
    2. Growth + High Vol -> Cautious
    3. Recession + Low Vol -> Defensive
    4. Recession + High Vol -> Crisis
    """

    is_growth = spy_ret > growth_threshold
    is_low_vol = spy_vol < vol_threshold

    if is_growth and is_low_vol:
        return "risk_on"
    elif is_growth and not is_low_vol:
        return "cautious"
    elif not is_growth and is_low_vol:
        return "defensive"
    else:  # Recession + High Vol
        return "crisis"


def run(start="2012-01-01", end=None, lookback=63, vol_lookback=21,
        fee_bps=5, rebalance_days=21):
    """
    Run the global macro regime-switching strategy

    Strategy logic:
    - Estimate market regime from SPY returns and volatility
    - Allocate differently per regime:
        * Risk-on: 70% SPY, 20% DBC, 10% GLD
        * Cautious: 40% SPY, 30% TLT, 20% GLD, 10% SHY
        * Defensive: 60% TLT, 30% GLD, 10% SHY
        * Crisis: 50% GLD, 30% TLT, 20% SHY

    Parameters:
    -----------
    lookback : int
        Lookback for return calculation
    vol_lookback : int
        Lookback for volatility estimation
    """

    prices = download_macro_assets(start=start, end=end)
    rets = prices.pct_change(fill_method=None)

    # Calculate SPY metrics for regime detection
    spy_ret_roll = prices["SPY"].pct_change(lookback)
    spy_vol_roll = rets["SPY"].rolling(vol_lookback).std() * np.sqrt(252)

    # Define regime allocations
    allocations = {
        "risk_on":   {"SPY": 0.70, "DBC": 0.20, "GLD": 0.10, "TLT": 0.00, "SHY": 0.00},
        "cautious":  {"SPY": 0.40, "DBC": 0.00, "GLD": 0.20, "TLT": 0.30, "SHY": 0.10},
        "defensive": {"SPY": 0.00, "DBC": 0.00, "GLD": 0.30, "TLT": 0.60, "SHY": 0.10},
        "crisis":    {"SPY": 0.00, "DBC": 0.00, "GLD": 0.50, "TLT": 0.30, "SHY": 0.20},
    }

    # Build weights based on regime
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    rebal_dates = prices.index[::rebalance_days]

    for t in rebal_dates:
        if t not in spy_ret_roll.index or t not in spy_vol_roll.index:
            continue

        ret = spy_ret_roll.loc[t]
        vol = spy_vol_roll.loc[t]

        if pd.isna(ret) or pd.isna(vol):
            continue

        regime = detect_regime(ret, vol)
        alloc = allocations[regime]

        for asset, weight in alloc.items():
            if asset in weights.columns:
                weights.loc[t, asset] = weight

    # Forward fill
    weights = weights.replace(0, np.nan).ffill().fillna(0.0)
    w = weights.shift(1).fillna(0.0)

    # Portfolio returns
    port_ret_gross = (w * rets).sum(axis=1)

    # Transaction costs
    turnover = w.diff().abs().sum(axis=1)
    costs = (fee_bps / 1e4) * turnover

    port_ret_net = (port_ret_gross - costs).fillna(0.0)
    equity = (1.0 + port_ret_net).cumprod()
    stats = perf_stats_daily(port_ret_net)

    return {
        "name": "Global Macro",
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
