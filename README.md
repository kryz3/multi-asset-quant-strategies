# Multi-asset systematic strategies

Eight simple systematic trading strategies across equities, bonds, commodities, volatility and
crypto, each backtested in Python on daily data from Yahoo Finance, with a common performance
module and a comparison script.

Final-year project (PFE), Télécom SudParis, January 2026. Author: Paul-Jean Girault.

## Strategies

| # | Strategy | Universe | Idea |
|---|---|---|---|
| 1 | Equities momentum | S&P 500 stocks | 12-1 month momentum, top 50, 200-day market filter |
| 2 | Bonds duration | SHY, IEI, IEF, TLT | Tactical rotation along the curve on 3-month momentum |
| 3 | Bonds carry | TLT | Long-duration buy and hold (benchmark) |
| 4 | Commodities momentum | GLD, SLV, USO, UNG, DBA, DBB | 6-month momentum rotation, top 3 |
| 5 | Commodities risk parity | same ETFs | Inverse-volatility weights, monthly rebalancing |
| 6 | Volatility selling | VXX, VIX | Short volatility, switched off when VIX is above a threshold |
| 7 | Crypto momentum | BTC, ETH, BNB, SOL | 30-day momentum rotation, top 2 |
| 8 | Global macro | SPY, TLT, GLD, DBC, SHY | Allocation by regime (trend and volatility of the S&P 500) |

Common design: signals use information up to the previous close only (weights shifted by one day),
transaction costs of 3 to 20 bp per unit of turnover depending on the asset class, annualised return, volatility, Sharpe ratio
and maximum drawdown computed in [`utils.py`](utils.py).

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all_strategies.py                          # all strategies + comparison chart
python strategies/01_equities_momentum/strategy.py    # a single strategy
```

Results depend on the data Yahoo Finance serves on the day of the run. The write-up (French) is in
[`Bilan/bilan.pdf`](Bilan/bilan.pdf).

## Limitations

This is a first implementation, kept simple on purpose. Its known biases:

- **Survivorship bias** in strategy 1: the universe is today's S&P 500 list, so stocks that left the
  index are missing and past performance is overstated.
- **Look-ahead in the choice of universe** for strategy 7: BNB and SOL are picked with hindsight,
  and SOL only trades from 2020.
- Different start dates (crypto from 2018, the rest from 2012–2013), so the strategies are not
  compared on one common sample.
- No significance tests, no out-of-sample split and no parameter-robustness checks: parameters are
  set by hand.

A more rigorous follow-up on a single market, with walk-forward backtests, roll-adjusted futures
returns, cost analysis and multiple-testing corrections, is in
[wti-futures-signals](https://github.com/kryz3/wti-futures-signals).
