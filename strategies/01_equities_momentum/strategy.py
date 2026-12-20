"""
Equities Momentum Strategy on S&P 500

Selects top N stocks by momentum, applies market regime filter
"""

import sys
sys.path.append('../..')

import numpy as np
import pandas as pd
import yfinance as yf
import requests
from utils import perf_stats_daily


def get_sp500_tickers():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
    }
    html = requests.get(url, headers=headers, timeout=20).text
    tbl = pd.read_html(html, attrs={"id": "constituents"})[0]
    tickers = tbl["Symbol"].tolist()
    return [t.replace(".", "-") for t in tickers]


def download_adj_close(tickers, start="2010-01-01", end=None):
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame()
    return px.dropna(how="all")


def run(start="2012-01-01", end=None, top_n=50, lookback=252, skip=21,
        market_filter=True, ma_days=200, fee_bps=5, min_history=300):
    """Run the equities momentum strategy"""

    tickers = get_sp500_tickers()
    tickers = sorted(set(tickers))
    all_tickers = tickers + (["SPY"] if market_filter else [])
    prices = download_adj_close(all_tickers, start=start, end=end)

    spy = prices["SPY"] if market_filter else None
    px = prices.drop(columns=["SPY"], errors="ignore")
    rets = px.pct_change(fill_method=None)

    p1 = px.shift(skip)
    p0 = px.shift(skip + lookback)
    mom = (p1 / p0) - 1.0

    if market_filter:
        spy_ma = spy.rolling(ma_days).mean()
        risk_on = (spy > spy_ma).astype(float)
    else:
        risk_on = pd.Series(1.0, index=px.index)

    weights = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    valid_mask = px.notna().rolling(min_history).sum() >= min_history

    for t in weights.index:
        scores = mom.loc[t]
        ok = valid_mask.loc[t]
        scores = scores[ok].dropna()
        if len(scores) < top_n:
            continue
        winners = scores.nlargest(top_n).index
        weights.loc[t, winners] = 1.0 / top_n

    weights = weights.mul(risk_on, axis=0)
    w = weights.shift(1).fillna(0.0)

    port_ret_gross = (w * rets).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1)
    costs = (fee_bps / 1e4) * turnover
    port_ret_net = (port_ret_gross - costs).fillna(0.0)
    equity = (1.0 + port_ret_net).cumprod()
    stats = perf_stats_daily(port_ret_net)

    return {
        "name": "Equities Momentum",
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
