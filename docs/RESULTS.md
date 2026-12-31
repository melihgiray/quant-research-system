# Results in full

Every table, chart and caveat behind the summary in the [README](../README.md). All
of the strategy tables come from one download of daily prices.

## Results

Walk-forward out-of-sample, real daily data (yfinance), 2016-01-04 to
2024-10-07, net of spread and square-root impact costs at $1M capital.
Reproduce with `python scripts/build_results.py`.

| Strategy | OOS Sharpe | Ann. return | Max drawdown | Turnover |
|---|---|---|---|---|
| Cross-sectional momentum (11 sector ETFs) | 0.00 | -0.4% | -20.8% | 7.6x |
| Pairs trade (per-fold selection) | 0.42 | +0.5% | -1.6% | 1.1x |
| ML directional (24 large caps) | -0.77 | -3.2% | -26.1% | 110.7x |

![Out-of-sample equity curves](results/equity_oos.png)

Reading these honestly: none of the three clears a significance bar after
costs, and the ML signal's edge is eaten alive by its own 110x turnover. That
is the finding, not a failure of the plumbing. The framework's job is to stop
a weak signal from looking strong, and two details in this table show it
working. First, sector momentum's Sharpe of 0.00 is what the real
Jegadeesh-Titman effect tends to look like on a small, recent, cost-charged
universe. Second, the pairs number used to be better: selecting the pair on
the full sample (which peeks at the test years) gave a 0.61 Sharpe, and
re-selecting the pair inside each walk-forward fold, which is the only thing
you could actually do in real time, deflates it to 0.42. The gap between those
two numbers is measured look-ahead bias.

### Combining the sleeves into one book

The three strategies trade different universes, so they can run together as one
book. Capital is split across them by inverse volatility, a risk-parity
weighting that gives each sleeve a similar risk budget, and the combined stream
is then scaled to a 10% annual volatility target. Both steps are causal: the
allocation for a day uses trailing sleeve volatility through the prior day, and
the vol-target scaler is lagged the same way. Each sleeve's returns already net
its own costs, so this is a fund-of-strategies over net streams, not a re-costed
super-book. Reproduce with `python scripts/build_blend_results.py`.

| Book | OOS Sharpe | Ann. return | Ann. vol | Max drawdown |
|---|---|---|---|---|
| Blended (inverse-vol, vol-targeted) | -0.39 | -4.1% | 9.6% | -32.5% |

![Blended book vs sleeves](results/equity_blend.png)

The table covers 2016-04-05 to 2024-10-07. The volatility target works: realised
vol lands at 9.6% against the 10% aim. The allocation does not save the book. The
ML sleeve loses money and momentum earns nothing, and the only positive sleeve,
pairs, is flat on most days. A naive equal-weight blend scores -0.26 over the same
span, so inverse-vol is worse than doing nothing clever. Risk parity balances
risk, it does not decide which sleeves deserve capital.

A full one-file tearsheet for this book, with the headline metrics, a per-year
table, an equity-and-drawdown chart, and rolling Sharpe and rolling beta, is at
[docs/results/report.html](results/report.html). It is self-contained (every
chart is an embedded image, no external assets) and rebuilt with
`python scripts/build_report.py`.

### Hierarchical risk parity vs inverse-variance

A separate allocation question: given a diversified universe, how should you
split capital across it. Inverse-variance weighting sizes each asset by 1/var
and ignores correlation, so a cluster of near-duplicate names quietly soaks up
risk budget. Hierarchical Risk Parity (Lopez de Prado, 2016) clusters the assets
on their correlation, reorders so similar names are adjacent, and splits the
risk budget down that tree, so a tight cluster is treated as one before its
members compete. No covariance matrix is inverted, which is what makes
mean-variance weights so fragile on noisy estimates.

Rolling monthly rebalance on the full 44-name universe, trailing-year
covariance, long-only, gross of trading costs (the question is allocation
quality, not execution). Reproduce with `python scripts/build_hrp_results.py`.

| Allocator | Sharpe | Ann. return | Ann. vol | Max drawdown | Effective N |
|---|---|---|---|---|---|
| HRP | 1.15 | +15.8% | 13.5% | -29.3% | 23.7 |
| HRP (Ledoit-Wolf) | 1.11 | +15.4% | 13.8% | -30.4% | 25.6 |
| Inverse-variance | 0.97 | +14.3% | 15.0% | -32.5% | 32.6 |
| Inverse-variance (Ledoit-Wolf) | 0.98 | +14.6% | 15.1% | -32.6% | 34.1 |
| Equal weight | 1.10 | +18.8% | 16.9% | -33.9% | 43.5 |

![HRP vs inverse-variance](results/hrp_vs_ivp.png)

HRP does what the paper claims: the best risk-adjusted return, the lowest realised
volatility, and the shallowest drawdown. The counter-intuitive column is effective
N (one over the Herfindahl index of the weights): HRP holds fewer effective names
than inverse-variance, not more. It is more concentrated by name, yet realises
less risk, because it diversifies in risk space rather than trying to own a little
of everything. Equal weight earns the most raw return here by leaning into a
strong-equity decade, but pays for it in the highest volatility and the deepest
drawdown, which is the whole point of a risk-based allocator.

The Ledoit-Wolf rows are the honest test of a tempting upgrade: shrinking the
covariance toward a well-conditioned target barely moves either allocator (HRP
1.15 to 1.11, inverse-variance 0.97 to 0.98). That is the expected result once you
look at why. Shrinkage exists to tame the ill-conditioning that wrecks anything
which *inverts* the covariance, i.e. mean-variance optimisation. HRP never inverts
it (that is its whole selling point), and inverse-variance uses only the diagonal,
so there is little for shrinkage to fix. The near-zero effect is a feature, not a
disappointment: it shows these allocators already sidestep the problem shrinkage
is for. The chart plots the three headline books; the shrunk variants sit almost
exactly on top of them.

### Allocating across the sleeves: inverse-vol vs HRP vs ERC

The blended book above splits capital across the three sleeves by inverse
volatility. HRP clusters the sleeves and splits the risk budget down a tree; ERC
(equal risk contribution) solves for weights whose risk contributions are equal
under the full covariance. This runs all three (and naive equal weight) on the
same out-of-sample sleeve streams, each combined into one 10%-vol book, scored on
the same window. Reproduce with `python scripts/build_hrp_blend_results.py`.

| Sleeve allocation | OOS Sharpe | Ann. return | Ann. vol | Max drawdown |
|---|---|---|---|---|
| Inverse-vol blend | -0.26 | -2.9% | 9.7% | -25.6% |
| HRP blend | -0.11 | -1.1% | 7.5% | -24.1% |
| ERC blend | -0.26 | -2.6% | 8.6% | -27.5% |
| Equal-weight blend | -0.08 | -1.2% | 9.5% | -17.3% |

This window is 2017-01-04 to 2024-10-07. It starts nine months later than the
blended-book table above because HRP and ERC need a longer warm-up, which is why
the inverse-vol row differs between the two tables (-0.26 here, -0.39 there).

No allocator makes money, and none beats equal weight. The gaps between the four
are small next to the uncertainty in the inputs (see the sensitivity check below),
so the ranking should not be read as evidence for one method over another.

**Correction, version 0.96.0.** Earlier versions of this page reported +0.23 for
inverse-vol and +0.28 for HRP and explained the win as the allocator favouring the
pairs sleeve. That was a bug. The pairs sleeve holds no position on about 94% of
days. Over a flat stretch its trailing volatility is zero, but a rolling standard
deviation in pandas can return a rounding residue near 1e-11 instead, and one
over that number handed nearly the whole book to a sleeve that was not trading.
HRP and ERC had the same weakness. A sleeve with no measurable volatility now gets
no capital, and `tests/test_portfolio.py` covers it.

**What the fix does not change.** A sleeve that traded on a few days in the window
still has a real but tiny volatility, and all three methods still favour it. During
2021 HRP held over 99% in pairs on the strength of three trading days, so its book
is a flat line for a year. That is a weakness of sizing a mostly idle strategy by
volatility, not a rounding error, and it is part of why HRP looks better than
inverse-vol here.

### How stable is the ML number

Not very. Multiplying every price by random noise of about one part in a million,
far below a cent, moves the Sharpe of the ML sleeve between -1.11 and -0.52 over ten
runs, with a median of -0.89. The unperturbed run gives -0.77. The likely cause is that tiny changes in the
inputs flip some tree splits, and the thresholded positions magnify that. Every
run loses money, so the conclusion holds, but the second decimal means nothing.
It also explains why older versions of this page showed -0.82 in one table and
-0.70 in another. Reproduce with `python scripts/ml_sensitivity.py`.

### Meta-labeling the ML sleeve

Meta-labeling (Lopez de Prado) splits the ML sleeve in two: the directional
model still picks the side, but a second model grades that side (is this bet
likely right) and sets the size, vetoing the ones it is unsure about. The point
is precision, cutting false positives, not a new source of edge. Both legs below
run the same real-data walk-forward with the same regime sizing on the same data
pull, so the only difference is the meta layer. Reproduce with
`python scripts/build_meta_results.py`.

| ML sleeve | OOS Sharpe | Ann. return | Max drawdown | Turnover |
|---|---|---|---|---|
| ML primary | -0.77 | -3.2% | -26.1% | 110.7x |
| ML meta-labeled | -0.75 | -2.9% | -22.8% | 109.5x |

Meta-labeling trims the drawdown a little, but the Sharpe difference (0.02) is far
smaller than the noise in the ML number itself, so this is not evidence that it
helps. It cannot rescue a signal whose edge is negative after costs. A filter on a
losing signal is still a losing signal.

### Does forecasting volatility beat measuring it?

Two ways to decide when to turn risk down. The vol-ratio detector compares
trailing 21-day to 252-day realized volatility (backward-looking, slow). The
GARCH detector uses a one-step-ahead conditional-volatility forecast against its
own baseline (it reacts the day a shock lands). Both halve the sector-momentum
sleeve's risk on a defensive day. Reproduce with
`python scripts/build_regime_results.py`.

| Defensive sizing | OOS Sharpe | Ann. return | Ann. vol | Max drawdown |
|---|---|---|---|---|
| No regime | -0.02 | -0.7% | 10.3% | -22.8% |
| Vol-ratio regime | 0.00 | -0.4% | 9.3% | -20.8% |
| GARCH regime | -0.25 | -2.6% | 9.0% | -30.3% |

The honest reading: the fancier detector loses. GARCH sizing does deliver the
lowest average volatility, but it turns risk down at the wrong moments (fast
reactions whipsaw, cutting exposure just before rebounds), so it prints a worse
Sharpe and a deeper drawdown than doing nothing, while the slow realized-vol
detector edges out a small improvement. This is a narrow test, the base sleeve is
a near-zero-Sharpe signal to begin with, so these are overlays on weak returns
and the differences are small. But the direction is a useful antidote to the
assumption that a more sophisticated volatility model automatically sizes better.

## Replication studies

The repository also contains small, separately documented replications of
published research. The first is Moreira and Muir (2017),
[*Volatility-Managed Portfolios*](https://doi.org/10.1111/jofi.12513). It scales
a factor by inverse trailing realised variance. The implementation uses daily
Ken French factor returns and an expanding out-of-sample design: realised
variance for a date ends the prior day, and the equal-volatility multiplier is
fitted inside each preceding training window. This differs deliberately from
the paper's full-sample descriptive normalization, which would leak later
information into an out-of-sample test. No paper-matching performance claim is
made here. Run
`python scripts/build_volatility_managed_results.py` to download the official
file and write the current metrics table and equity chart. The output is gross
of trading costs because the factor return is a research series, not an
executable instrument.

### Volatility-managed market factor

The current run uses daily Mkt-RF returns from the Ken French Data Library, a
five-year initial training window, one-year test windows, and a 21-trading-day
realised-variance estimate. It contains 99 expanding out-of-sample folds from
1930-10-01 to 2026-03-25. The scale multiplier is re-estimated only at each
fold boundary. Reproduce with `python scripts/build_volatility_managed_results.py`.
The runner also saves fold-level returns and an input manifest with the source
URL, source digest, and exact window settings, plus a calendar-subperiod table.

| Strategy | OOS Sharpe | Ann. return | Ann. vol | Max drawdown | Ann. exposure turnover |
|---|---:|---:|---:|---:|---:|
| Unmanaged Mkt-RF | 0.46 | 6.5% | 17.0% | -74.4% | n/a |
| Volatility-managed Mkt-RF | 0.47 | 7.3% | 20.1% | -79.7% | 31.0x |

![Volatility-managed market-factor equity curves](results/volatility_managed_equity.png)

This is not a clean win. The managed series gains a small amount of gross
return and Sharpe, but has higher realised volatility and a deeper maximum
drawdown. Its reported turnover is a factor-exposure proxy, not a tradable
implementation-cost estimate. The result therefore supports the narrow
historical comparison, not a claim of deployable alpha or paper-level
performance parity. The managed-minus-unmanaged Sharpe gap is only +0.018, and
its 95% paired stationary-bootstrap interval is [-0.199, +0.238], which spans
zero by a wide margin. A HAC regression of managed on unmanaged returns reports
a +4.69% annualized intercept (t=2.42), beta 0.63, and R-squared 0.28. That
intercept is a conditional timing diagnostic for a gross factor series, not
evidence of a new standalone source of alpha.
