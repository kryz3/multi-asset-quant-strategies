"""
Crypto Momentum Strategy

Momentum rotation across major cryptocurrencies

Highly volatile but can capture explosive trends in crypto markets
"""

import sys
sys.path.append('../..')

import numpy as np
import pandas as pd
import yfinance as yf
from utils import perf_stats_daily


def download_crypto_prices(start="2010-01-01", end=None):
    """
    Download major crypto prices (using USD pairs)

    Cryptos:
    - BTC-USD: Bitcoin
    - ETH-USD: Ethereum
    - BNB-USD: Binance Coin
    - SOL-USD: Solana
    """
    tickers = ["BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD"]

    try:
        px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
        if isinstance(px, pd.Series):
            px = px.to_frame()
        return px.dropna()
    except Exception as e:
        print(f"Error downloading crypto data: {e}")
        return pd.DataFrame()


def run(start="2018-01-01", end=None, top_n=2, lookback=30, skip=1,
        fee_bps=20, rebalance_days=7):
    """
    Run the crypto momentum strategy

    Strategy logic:
    - Calculate momentum over short lookback (crypto moves fast)
    - Select top N cryptos by momentum
    - Rebalance weekly (crypto is 24/7)
    - Higher fees due to spread and slippage in crypto

    Parameters:
    -----------
    top_n : int
        Number of cryptos to hold
    lookback : int
        Momentum lookback (days) - shorter than equities
    rebalance_days : int
        Rebalance frequency (7 = weekly)
    fee_bps : int
        Transaction costs (higher for crypto)
    """

    prices = download_crypto_prices(start=start, end=end)

    if prices.empty:
        return {
            "name": "Crypto Momentum",
            "stats": pd.Series(dtype=float),
            "daily_returns": pd.Series(dtype=float),
            "equity": pd.Series(dtype=float)
        }

    rets = prices.pct_change(fill_method=None)

    # Momentum calculation
    p1 = prices.shift(skip)
    p0 = prices.shift(skip + lookback)
    mom = (p1 / p0) - 1.0

    # Build weights
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    rebal_dates = prices.index[::rebalance_days]

    for t in rebal_dates:
        if t not in mom.index:
            continue
        scores = mom.loc[t].dropna()
        if len(scores) < top_n:
            continue
        # Select top N cryptos
        winners = scores.nlargest(top_n).index
        weights.loc[t, winners] = 1.0 / top_n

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
    stats = perf_stats_daily(port_ret_net, trading_days=365)  # Crypto trades 24/7

    return {
        "name": "Crypto Momentum",
        "stats": stats,
        "daily_returns": port_ret_net,
        "equity": equity,
        "weights": w,
        "turnover": turnover
    }


if __name__ == "__main__":
    result = run(start="2018-01-01")
    print(result["stats"])
    if len(result["equity"]) > 0:
        print(f"Final equity: {result['equity'].iloc[-1]:.2f}")
