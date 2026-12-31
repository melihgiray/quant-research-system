# quant-research-system

[![CI](https://github.com/melihgiray/quant-research-system/actions/workflows/ci.yml/badge.svg)](https://github.com/melihgiray/quant-research-system/actions/workflows/ci.yml)

A Python backtester for daily equity and options strategies. It charges trading
costs, tests every strategy out of sample, and reports what is left. Nothing here
trades live. I built it to find out whether well-known ideas survive costs and
honest testing. Mostly they do not, and the repo shows why.

## Results

Walk-forward out of sample, 2016-01-04 to 2024-10-07, real daily prices, net of
spread and market impact at $1M capital.

| Strategy | Sharpe | Ann. return | Max drawdown | Turnover |
|---|---|---|---|---|
| Momentum across 11 sector ETFs | 0.00 | -0.4% | -20.8% | 7.6x |
| Pairs trade, pair re-selected in each fold | 0.42 | +0.5% | -1.6% | 1.1x |
| Gradient-boosted classifier, 24 large caps | -0.77 | -3.2% | -26.1% | 110.7x |

![Out-of-sample equity curves](docs/results/equity_oos.png)

- **No strategy clears a significance bar after costs.** The classifier trades
  its book over 100 times a year and loses money. Its Sharpe is also fragile. Price
  noise of one part in a million moves it between -1.11 and -0.52.
- **Look-ahead bias, measured.** Choosing the pair on the full sample gives a
  Sharpe of 0.61. Choosing it inside each fold, the only version you could have
  traded, gives 0.42.
- **Combining the three does not help.** Inverse volatility, HRP and equal risk
  contribution all lose money, and none beats equal weight.

[Results in full](docs/RESULTS.md) has every table, including a correction to
earlier blended-book numbers, an allocator comparison on 44 names, and a
replication of volatility-managed portfolios (Moreira and Muir, 2017).

## What is in it

- **Backtest engine:** one-day signal lag in a single place, square-root impact
  costs, walk-forward refits, capacity estimates.
- **Strategies:** momentum, cointegrated pairs, a classifier with purged
  cross-validation, and options strategies.
- **Options:** Black-Scholes and binomial pricing, Greeks, implied volatility, and
  volatility surfaces checked for arbitrage.
- **Statistics:** deflated Sharpe, bootstrap intervals, false-discovery control,
  factor regressions.

Details are in [Components](docs/COMPONENTS.md), and the reasoning behind the
design is in [Design](docs/DESIGN.md).

## Running it

Needs Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m quant_system.cli --synthetic                    # offline demo, generated data
python -m quant_system.cli --strategy all --universe all  # real prices from yfinance
python scripts/build_results.py                           # the table above
./scripts/verify.sh                                       # tests and coverage
```

482 tests, 79% line coverage. If a price download fails, the command line tool
falls back to generated data and labels it synthetic. The result scripts stop
instead.

## Limitations

- The stock list is today's list, so single-name results carry survivorship bias.
- I picked the candidate pairs knowing they move together. Only the selection
  among them is out of sample.
- Option strategy backtests run on synthetic chains, because historical option
  data is paid. They test the code, not the market.
- yfinance revises its history, so a new download can move the numbers slightly,
  and the classifier's by more.

## License

MIT.
