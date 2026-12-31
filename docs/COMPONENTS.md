# What is in the repository

Three strategies:

- **Cross-sectional momentum.** Rank the universe by its 12-month return skipping
  the most recent month, go long the top names and short the bottom, rebalance
  monthly. The last month gets skipped because short-term returns tend to reverse.
- **A pairs trade.** Find a cointegrated pair with the Engle-Granger test, trade
  the spread when it stretches past two standard deviations, and close it when it
  reverts. If the cointegration breaks down (p-value drifts above 0.10) it stops
  trading that pair. The pair is re-selected inside each walk-forward fold using
  only data available at the fold boundary, with a Benjamini-Hochberg correction
  across the candidates, so the choice of what to trade is as causal as the
  trading itself.
- **A machine-learning signal.** A gradient-boosted classifier predicts whether
  each name is up or down tomorrow from eight lagged features. The predicted
  probability sets the position size, so a confident call gets a bigger bet. SHAP
  values show which features it actually leans on, and the classifier can be
  scored with purged, embargoed cross-validation (`--cv`) so overlapping labels
  can't leak between the folds. Which features carry real signal is decided by a
  permutation-null p-value per feature, Benjamini-Hochberg corrected across the
  eight (`--feature-fdr`), so a feature that only looks significant because eight
  were tested gets demoted.
- **Fractional differentiation** for stationary-but-memory-preserving features
  (Lopez de Prado). First differencing a price makes it stationary but discards
  almost all of its memory; a fractional order finds the least differencing that
  passes an augmented Dickey-Fuller test. On a random walk that is about d = 0.3,
  which stays ~0.9 correlated with the level, where a full first difference keeps
  almost none of it. `min_ffd_order` searches for that order.
- **Triple-barrier labeling** (Lopez de Prado). Instead of "up in N days?", each
  position is labeled by which barrier its forward path touches first: a
  volatility-scaled profit target (+1), a stop (-1), or a holding-period limit
  (the sign of the return there). The label reflects what would actually have
  happened to the trade, path and all, not just the endpoint. A **CUSUM event
  filter** supplies the entries: rather than labeling every bar, it keeps only
  the ones where the cumulative move since the last event breaks a threshold, so
  the model trains on bars where something happened instead of on quiet noise.
- **Sequential bootstrap** (Lopez de Prado). Path-based labels overlap in time, so
  a plain bootstrap draws near-duplicates and overstates how much independent data
  there is. This draws samples one at a time, each pick weighted by how little it
  overlaps what has already been drawn (its average uniqueness), so the resampled
  set is closer to independent. On two identical labels plus a disjoint one it
  oversamples the disjoint one, as it should.

There is also a single-stock **options** leg: pricing and Greeks, a vol surface
built from live chains, and strategy backtests.

- Black-Scholes for European singles, and a Cox-Ross-Rubinstein binomial tree
  for American early exercise. The tree checks exercise-versus-hold at every
  node, so an American put is correctly worth more than its European twin,
  while an American call on a non-dividend payer collapses to the European
  price (which is a free correctness check on the whole tree, and a test).
- All five Greeks, closed-form where Black-Scholes provides one and central
  finite differences where it does not (American options have no analytic
  sensitivities). The two are asserted to agree across a grid of moneyness and
  expiry, which tests both paths at once.
- An implied-vol solver that says when it cannot answer. Deep in-the-money
  options are routed through their out-of-the-money twin by put-call parity,
  because nearly all of an ITM price is intrinsic and the volatility
  information sits in rounding error. Prices outside the static no-arbitrage
  band return NaN with a reason code rather than a fabricated number, which is
  what you want when a real chain hands you a crossed or stale quote.
- A **vol surface** in log-forward-moneyness and expiry, interpolated in total
  variance (`sigma^2 * T`) rather than in vol. That coordinate choice is the
  point: no-calendar-arbitrage is exactly "total variance rises with maturity",
  so interpolating there preserves it, while interpolating in implied vol can
  manufacture arbitrage from clean inputs.
- A parametric **SVI** fit as an alternative to interpolation: the five-parameter
  raw-SVI smile (implemented from the published Gatheral parameterization) is
  least-squares calibrated per expiry with its feasibility bounds, and each
  fitted slice is checked for butterfly arbitrage via Gatheral's g(k) density
  condition rather than assumed clean.

![SVI fit vs market smile](results/svi_fit_spy.png)

SVI fit against a live SPY chain (`python scripts/build_svi_fit.py`). The fit
tracks the market smiles to a fraction of a vol point, but the short-dated slices
are flagged as not arbitrage-free: they reproduce butterfly violations that are
already in the raw quotes (wide markets, stale prints), and g(k) catches it. The
longer-dated smiles fit cleanly and pass. The lesson is that a visually perfect
fit can still be arbitrageable, which is the whole reason to check rather than
assume. Passing `--arb-free` (or `fit_svi_points(..., arbitrage_free=True)`)
switches to a penalised fit that trades a little RMSE to keep g(k) positive, so
the short-dated slices come back arbitrage-free; it is a strong soft constraint,
not a certificate of positivity, and that distinction is stated in the code.
- For the certificate version there is **SSVI** (Gatheral and Jacquier's
  arbitrage-free surface parameterization): a three-parameter slice whose
  parameters carry sufficient conditions for no butterfly arbitrage, so a fit
  kept inside that region is provably clean rather than checked after the fact.
  SSVI is a sub-family of raw SVI, so it reuses the same evaluation, g(k) check
  and plotting. Fitting it to an arbitrageable smile yields a clean slice at a
  cost in fit error, because SSVI simply cannot represent the arbitrage.
- A full **arbitrage-free SSVI surface** fit ties the expiries together with one
  skew and one power-law curvature and fits an at-the-money variance per
  maturity. That term structure is built from non-negative increments, so it is
  non-decreasing by construction (no calendar arbitrage), while the per-slice
  butterfly conditions are enforced during the fit. The result is a surface that
  is provably free of both butterfly and calendar arbitrage, checked
  independently by `ssvi_surface_arbitrage_free` (the sufficient parameter
  conditions) and by `ssvi_surface_calendar_free` (the direct pointwise
  definition, total variance non-decreasing in maturity at every strike).

![Arbitrage-free SSVI surface](results/ssvi_surface_spy.png)

Fit against a live SPY chain (`python scripts/build_ssvi_surface.py`). Two honest
notes. First, the single arbitrage-free surface fits looser than the per-expiry
raw-SVI overlay above: that is the price of global consistency, one skew and one
curvature law cannot bend to each smile the way six independent slices can, and
it buys a surface with no arbitrage anywhere. Second, on this chain the sufficient
calendar condition reports False while the direct pointwise check reports True:
the surface is genuinely calendar-arbitrage-free, but the steep front-month
curvature sits right on the sufficient bound, a clean demonstration that those
conditions are sufficient and not necessary, which is why both checks exist.

![SPY vol surface](results/vol_surface_spy.png)

Built from a live SPY chain with `python scripts/build_vol_surface.py`. Two
things in that picture are worth stating plainly, because they are what the
code had to survive:

**Most quotes in a real chain are not prices.** Of 2,310 raw SPY quotes, 399
were dropped: 219 with a zero bid (nobody is buying, so there is no market),
138 already expired, 42 with a spread too wide to mean anything. Each filter
reports its count rather than silently shrinking the dataset.

**The arbitrage checks find real violations, and most of them are boring.** On
that surface, 330 butterfly and 3 strike-monotonicity violations were flagged.
But surfaces are built from mid prices and you cannot trade at mid, so each
violation is graded against the bid-ask you would have to cross: only 61 of 330
exceed the local spread. The rest are mid-price artifacts, not opportunities.
The ones that do exceed it cluster in the 878-day LEAPS, where quotes go stale.
Flagging without that grading would be alarmism; smoothing them away silently
would be worse.

yfinance serves the current chain only, and a genuine multi-year EOD options
history needs a paid feed (OptionMetrics, ORATS, CBOE DataShop). The one thing
it is possible to get for free is a single-day snapshot, and there is a loader
for the OptionsDX end-of-day format that reads one. The sample used here is SPY
on 2020-03-06, the COVID crash Friday, in 31 intraday snapshots. That is not
enough to backtest a strategy, so strategy backtests still run on the labelled
SYNTHETIC chain. What one real, stressed day is good for is two things.

**Validating the solver against someone else's.** The file ships vendor implied
vols, so our Brent solver can be checked against an independent implementation
on ~9,000 real quotes per snapshot. Near the money the two agree to about 2
volatility points, and the gap is stable at 1.73 to 1.78 points across all 31
snapshots. The wings diverge more (tens of points on short-dated out-of-the-money
calls), which is expected: the vendor's rate, dividend and day-count assumptions
are unknown, and SPY options are American while we price European, so an
early-exercise premium sits in the in-the-money puts. We do not tune our solver
to close that gap. Our solver also declines on 148 quotes whose mid sits below
European intrinsic, where the vendor's model still prints a number, and that
disagreement is itself informative rather than a bug. Reproduce with
`python scripts/validate_optionsdx.py`.

**Seeing a crisis surface.** The same day, priced through the surface builder:

![SPY crisis vol surface](results/vol_surface_spy_crisis.png)

Put the term structure next to the calm 2026 live surface above and the
difference is the whole story. Calm: upward sloping, 7d at 11.5% rising to 21% a
year out. Crisis: **inverted**, 7d at 53% falling to 22% two years out, because
the market is pricing acute near-term uncertainty that it expects to subside.
The third panel tracks 30-day ATM vol against spot through the morning: they
move opposite each other, tick for tick, which is the leverage effect in real
time.

The OptionsDX file is not committed (its terms are not confirmed for
redistribution); the loader reads it from a path you provide, and a tiny
hand-built schema clone under `tests/fixtures/` covers the tests so the suite
needs no download.

### Repricing harness

`scripts/reprice_paper_book.py` pulls the current chain, rebuilds the surface,
fits the arbitrage-free SSVI surface, and runs a fail-loud health check
(`options/monitor.py`): it exits non-zero on an empty chain, an implied-vol
failure rate above a threshold, or arbitrage that exceeds the local bid-ask
spread, the violations that usually mean stale data rather than mid-price noise.
It writes a JSON run log and never trades.

The `paper-book` GitHub Actions workflow runs it and uploads that log as a build
artifact. Two deliberate choices about what it does *not* do: the daily schedule
is left commented out, so the job runs only when triggered by hand until someone
opts in, and the log is uploaded as an artifact rather than committed back to the
repo, so the job never writes automated commits into the history. Both are there
to keep a scheduled job from quietly changing the repo or spending Actions
minutes on its own.

### Option strategies

Covered calls, cash-secured puts, and a delta-hedged short straddle, run
through an event-driven engine that keeps the equity side's timing rule:
**orders decided at the close of day T fill against day T+1's quotes.** Fills
cross the spread (buy the ask, sell the bid), expiry settles physically so
assignment leaves you holding or short the stock, and position Greeks are
tracked daily.

Reproduce with `python scripts/build_options_results.py`.

| Strategy | Return | Ann. | Sharpe | Max DD | Trades | Spread paid |
|---|---|---|---|---|---|---|
| Buy and hold (benchmark) | +3.6% | +0.57% | 0.44 | -2.5% | 1 | $1 |
| Covered call (30 delta) | +2.5% | +0.39% | 0.39 | -2.1% | 158 | $446 |
| Cash-secured put (30 delta) | +0.8% | +0.12% | 0.26 | -1.5% | 157 | $404 |
| Delta-hedged short straddle | -0.7% | -0.11% | -0.34 | -1.3% | 1345 | $1,833 |

![Option strategies](results/options_strategies.png)

**These numbers are not evidence about markets.** The synthetic chain prices
implied volatility at 15% above trailing realised, so the variance risk premium
is an input, not a discovery. What the table shows is that the machinery
harvests that premium correctly and then tells you what it costs to collect.
The sweep makes the dependence explicit:

| Implied over realised | Straddle return |
|---|---|
| +0% | -3.25% |
| +15% | -0.71% |
| +30% | +1.85% |
| +50% | +5.31% |

Read that as the real finding: at these spread assumptions, **implied has to
exceed realised by roughly 20% before delta-hedged short volatility breaks
even.** Below that the frictions win. The straddle pays $1,833 of spread across
1,345 trades on $100k, which is why it trails a strategy that trades once. The
covered call underperforming buy-and-hold is also correct rather than broken:
capping your upside costs you exactly when the underlying rallies.

Around those:

- An engine that lags every signal by a day, so a position can never use a price
  it would not have had yet. The lag lives in one line, which makes it easy to
  check. There is a test that feeds the engine a deliberately cheating signal and
  confirms the lag strips its edge back to noise.
- Trading costs as a half-spread plus square-root market impact. Impact grows with
  how much you trade relative to daily volume, so the same strategy costs more at
  larger size. An optional participation cap (`--max-participation 0.05`) limits
  daily trading in a name to a fraction of its volume and carries the unfilled
  remainder to later days, the way a desk would actually work a large order.
- Walk-forward validation. The model refits on a rolling window and only the
  out-of-sample stretches get stitched into the final equity curve.
- The usual performance stats (Sharpe, Sortino, Calmar, drawdown, hit rate,
  turnover, VaR, CVaR), plus a Fama-French three-factor regression to see how much
  of the return is just market, size, and value exposure.
- A few honesty checks, because one number oversells. Probabilistic and Deflated
  Sharpe, bootstrap confidence intervals, a rough capacity estimate for how much
  capital the strategy could hold before costs eat it, and a Benjamini-Hochberg
  correction on the pairs scan so a pair picked from several candidates has to
  survive the fact that several were tried.
- Two side tools: a SEC EDGAR filing watcher that can text or call you when a
  company files paperwork to issue new shares, and a small script that asks Claude
  to turn a market snapshot into structured JSON.
