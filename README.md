# QuantForm

A multi-timeframe forex trading system (MQL5 + Python research stack), and a record of trying to break it.

**TL;DR:** One liquidity-sweep strategy held a small positive edge on ~6,200 trades across 5 currency pairs it had never seen: **+0.084R per trade, 95% CI [0.044, 0.125]** (block bootstrap). The edge is **not stable over time**. It was +0.19R in 2000–07, +0.10R in 2008–14, and +0.03R in 2015–26, where it can't be distinguished from zero. Volatility and trend regimes do not explain the decline. Rolling results bottomed near zero in 2016–22 and have been positive since 2023, but that recent stretch is mostly two pairs. Over 15 other trading ideas were tested and rejected.

![Cumulative R](docs/equity_by_trade.png)

---

## The strategy

Three copies of the same rule set run on 1h, 2h and 4h charts.

| Component | Rule (1h version; 2h/4h scale every window ×2/×4) |
|---|---|
| Setup | An unswept 1h swing high/low is swept into an unfilled 1h or 4h fair value gap (FVG) within 0.5 × ATR |
| Entry | Limit order at the FVG edge, valid 240 minutes |
| Trend filter | 60-, 20- and 5-day returns must all agree with the trade direction |
| Volatility filter | Daily ATR(14) above its 100-day median |
| Stop / exits | Stop = 1 ATR. Half closed at +1R with stop moved to breakeven; runner targets +2R; max hold 5 days |
| Risk | 0.5% per trade. Drawdown throttle: ×0.5 risk below −3% from peak, ×0.25 below −5% |

The EA (`ea/QuantForm_v3.mq5`) runs all three timeframes from one file and shares the drawdown peak across charts.

## Data splits: what "out-of-sample" means here

| Stage | Data | What it was used for |
|---|---|---|
| **Development** | Including EUR/USD (2000, 2021–26), GBP/USD (2000–05, 2016–20, 2024–26), USD/JPY, AUD/USD 2000–17, NZD/USD 2024–26, USD/CAD 2015–26, EUR/JPY and GBP/JPY 2002–26 | Designing the setup and choosing filters, lookbacks, timeframes and which pairs get which robots. AUD/NZD/CAD were initially held back from the first rule-writing but were examined before the rules were locked, so **they count as in-sample**. |
| **Rules locked** | — | Version 3 rules were frozen **before any out-of-sample set below was opened**. |
| **Out-of-sample** | EUR/USD 2001–20, GBP/USD 2006–15, NZD/USD 2005–23, AUD/USD 2018–26, USD/CHF 2000–26 | Each set was tested once against a pass rule written beforehand. Every number in *Results* comes from these sets. |

**How the out-of-sample sets were used afterwards** (so readers can judge the contamination):
- Two new variants (a double-sweep "RAM" robot and a faster-fill entry) were tested on some of these sets. Both failed and were not adopted. The core rules never changed.
- The era and regime analyses below are diagnostics on these sets, not inputs to the rules.
- USD/CHF was added to the live demo portfolio **after** it passed. That's a pair-selection decision informed by out-of-sample data.
- The AUD/USD failure is reported, not dropped.

**How many variants were tried:** roughly 40+ distinct ideas and parameter variants during development, plus the rejected ideas listed below. These weren't systematically logged until MLflow was added (see *Research workflow*), so the count is an estimate. That's the main reason the Deflated Sharpe numbers below are shown for several trial counts.

## Results (out-of-sample only)

Costs: 1 pip per trade on EUR/GBP, 1.5 pips elsewhere. Daily bars are cut at 17:00 New York time to match the broker feed. Every number here is reproduced by `python scripts/reproduce_tables.py` from `results/out_of_sample_trades.csv`, and checked by `tests/test_results.py`.

**Two t-statistics are shown.** "Naive" treats every trade as independent. "Clustered" uses standard errors clustered by calendar month across all pairs, which allows trades taken in the same month (e.g. several USD trades during one dollar move) to be correlated. Trust the clustered one.

### By pair
| Pair | Years | Trades | Avg / trade | t (naive) | t (clustered) | Pre-set bar |
|---|---|---|---|---|---|---|
| EUR/USD | 2001–2020 | 1,743 | +0.062R | 2.4 | 1.6 | Pass* |
| GBP/USD | 2006–2015 | 602 | +0.215R | 4.9 | 4.7 | Pass |
| NZD/USD | 2005–2023 | 1,514 | +0.071R | 2.6 | 1.9 | Pass* |
| AUD/USD | 2018–2026 | 594 | +0.055R | 1.3 | 0.9 | **Fail** (1h robot negative) |
| USD/CHF | 2000–2026 | 1,789 | +0.082R | 3.3 | 2.3 | Pass |
| **All** | | **6,242** | **+0.084R** | **6.3** | **4.1** | |

\*The pre-set bar used naive t-statistics. With clustered errors, EUR/USD and NZD/USD fall below t = 2 individually. The pooled result stays significant.

![By pair](docs/by_pair.png)

**Uncertainty on the overall edge:** a moving-block bootstrap (resampling whole 6-month stretches of all pairs together) gives a 95% interval of **[0.044, 0.125] R per trade**. Weekly P&L shows little serial correlation (lag-1 autocorrelation 0.05).

### By timeframe (pooled)
| Robot | Trades | Avg / trade | t (naive) | t (clustered) |
|---|---|---|---|---|
| 1h | 3,565 | +0.064R | 3.6 | 3.0 |
| 2h | 1,826 | +0.085R | 3.5 | 3.1 |
| 4h | 851 | +0.165R | 4.6 | 3.7 |

### The main finding: the edge is not stable over time
| Era | Trades | Avg / trade | t (naive) | t (clustered) |
|---|---|---|---|---|
| 2000–2007 | 1,192 | +0.19R | 6.3 | 4.7 |
| 2008–2014 | 2,098 | +0.10R | 4.3 | 2.5 |
| 2015–2026 | 2,952 | **+0.03R** | 1.6 | **1.1** |

![Rolling expectancy](docs/rolling_expectancy.png)

- **Is it just bad market conditions?** R was regressed on time plus three regime measures known before each trade: volatility percentile, 60-day trend strength and 20-day efficiency ratio. With month-clustered errors, the time trend is −0.066 (t = −3.2) without controls and −0.071 (t = −3.4) with them. The regimes don't explain the decline. (`research/validation/regimes.py`)
- **Is it still decaying?** Not clearly. The 500-trade rolling average fell to about zero or below in 2016–22, then recovered to about +0.10R over the last 500 trades (Aug 2023 – Nov 2026). That recent window is mostly AUD/USD and USD/CHF (450 of 500 trades), so treat it as weak evidence. "Unstable edge" describes the data better than "dead edge" or "recovered edge."

### Portfolio and risk (EUR, GBP, NZD, CHF, 2006–2015, 0.5% risk)
| | No throttle | With throttle |
|---|---|---|
| Annual return | ~19% | ~15.5% |
| Max drawdown | −16.2% | −7.7% |

Daily P&L has fat tails (excess kurtosis about 15) because losses cluster across pairs during strong USD moves. The 2006–15 window flatters returns because GBP/USD had an unusually strong decade.

## Backtest vs. MetaTrader: the 50% match

On EUR/USD 2024–26, the Python backtest (HistData feed) and the MetaTrader 5 **Strategy Tester** (FTMO broker feed) produced **trade lists that overlapped only about 50%**. This is backtest vs. backtest on two data feeds, not backtest vs. live:
- **Cause:** the two feeds have slightly different highs and lows, and the strategy's triggers (a swing being swept, an FVG being touched) are sensitive to a pip or two. Candle-boundary alignment also contributed; the research code now cuts bars at 17:00 New York time, like the broker.
- **Does it change the result?** The trades that didn't match performed about the same as the ones that did (+0.08R vs +0.09R per trade). So the *edge* looks similar across feeds even though the *specific trades* differ.
- **What it means:** any single trade in this backtest might not happen at a given broker. The statistical result is about the rule set, not a specific list of trades. A real live record is still needed. The FTMO demo started in Nov 2026 and is far too short to judge.

## Ideas tested and rejected

| Idea | Result |
|---|---|
| Fixed 10-pip stop / 15-pip target after an HTF sweep and 15m or 1h FVG | 40% win rate, −1.4 pips per trade: exactly what random entries give |
| "Goldbach time" (hour + minute = special numbers) | No effect vs. same-hour controls on EUR (t = 0.2). At ±2 tolerance, 58% of all minutes qualify |
| ICT quarterly shifts | Quarters flip direction 52.0% of the time (675 cases, p = 0.16) |
| SMT divergence (EUR/USD vs GBP/USD) | −0.16R per trade, no better than no divergence |
| Double-sweep momentum ("RAM") | Positive in development data, −0.11R out of sample |
| Faster-fill entries | Lower total than the base rules out of sample |
| Round-number levels (development data) | Price continues through xx00 levels slightly more than through control levels (+3 percentage points at 10 pips, z = 6), consistent with Osler (2003). Real, but about 0.6 pips: smaller than costs |
| Others | Equilibrium + FVG, 4h order blocks, Power of 3 / Asia range / previous-day high, VWAP-based bias indicator, IPDA ranges, dojis, standard-deviation zones and targets, a 1-minute version, double-sweep fade, impulse filter, session filter, correlation-based sizing, risk weighting by timeframe. All failed to add value |

## Limitations

- **Backtests only.** Execution, slippage and broker quotes will differ (see the 50% match above). The live demo record is too short to judge.
- **The recent edge is weak.** 2015–26 is statistically indistinguishable from zero. The 2023+ recovery rests on a small, two-pair sample.
- **Pre-set bars used naive t-statistics.** With clustering, two of the four "passing" pairs fall below t = 2 individually.
- **Selection.** The setup idea came from discretionary chart reading (a soft form of looking at the data first), development variants weren't fully logged, and one portfolio decision (adding USD/CHF) used out-of-sample results.
- **Trade-level P&L.** Portfolio figures book each trade's P&L on its entry day, which overstates daily lumpiness.

## Research workflow

```
HistData CSVs ──► Parquet (Polars) ──► backtest engine ──► MLflow run log ──► report (Omega, Deflated Sharpe)
                                                                     ▲
                                MT5 broker SDK adapter (live data / orders)
```

| Piece | What it does | Why |
|---|---|---|
| `qf/data.py` | Converts 1-minute CSVs to year-partitioned Parquet with Polars; loads any date range | GBP/USD 2006–15: 193 MB of CSV becomes 32 MB, and loading drops from 8.7s to 0.3s, with identical data |
| `qf/engine.py` | Runs the 1h/2h/4h robots on a loaded DataFrame | Reproduces the earlier out-of-sample results exactly (346 / 171 / 85 trades, same R) |
| `qf/tracking.py` | Logs every backtest to MLflow: parameters, metrics and the full trade list | The number of trials tried is recorded automatically from now on |
| `qf/metrics.py` | Sharpe, Sortino, **Omega**, max drawdown, CVaR, skew/kurtosis, **Probabilistic and Deflated Sharpe** (Bailey & López de Prado, 2014) | Sharpe assumes normal returns (these have excess kurtosis about 20). Deflated Sharpe corrects for how many variants were tried |
| `qf/broker/` | Broker interface plus a MetaTrader 5 adapter using the official `MetaTrader5` Python SDK (Windows only; not exercised in CI) | Research code never talks to a broker directly |
| `scripts/reproduce_tables.py` | Rebuilds every results table and chart in this README from the trade file | Anyone can check the numbers without the raw data |
| `tests/`, `.github/workflows/ci.yml` | pytest suite run by GitHub Actions on every push: metrics, data round-trip, and the README's headline numbers | Results can't silently drift from what's written here |

**Why trial-counting matters.** The best GBP/USD run's daily returns give a Deflated Sharpe of 0.99 if only 4 variants had been tried. Assuming tried variants' Sharpes spread by about 0.5 (annualized), the same result drops to 0.74 at 40 variants, 0.38 at 200 and 0.13 at 1,000. GBP/USD is also the strongest pair, which is its own selection effect.

### Quickstart
```bash
pip install -r requirements.txt
python scripts/reproduce_tables.py --charts     # results tables + charts, no raw data needed
pytest -q

# full pipeline (needs HistData 1-minute CSVs)
python scripts/build_parquet.py --src path/to/histdata/GBPUSD --pair GBPUSD
python scripts/run_backtest.py --pair GBPUSD --start 2006-01-01 --end 2016-01-01 --robots 1h,2h,4h --spread 1.0 --experiment quantform-oos
python scripts/report.py --experiment quantform-oos
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Repo layout
```
qf/                      pipeline package: data, engine, metrics, tracking, broker SDK adapter
scripts/                 reproduce_tables.py, build_parquet.py, run_backtest.py, report.py
tests/                   pytest suite (run by GitHub Actions)
docs/                    charts generated by reproduce_tables.py
ea/                      MQL5 Expert Advisor (MetaTrader 5)
research/core/           setup detection, exits, data loading, trend filter
research/validation/     out-of-sample tests, regime regression, FTMO simulation
research/rejected_ideas/ tests of ideas that failed
results/                 out_of_sample_trades.csv (every out-of-sample trade, in R)
```
Data: 1-minute bars from HistData.com (not redistributed). Convert them with `scripts/build_parquet.py`.

Over the course of development of this algorithm, I manufactured the trading ideas from my own discretionary forex trading and from friends' rules; the hypotheses to test, including most rejected ideas; the calls on what to keep, drop and run live; and running the EA on the demo account. Claude Code (AI) wrote most of the code, proposed many of the tests and statistical checks (out-of-sample pass bars, placebo and regime controls, clustered errors, Deflated Sharpe), and ran the analyses. The ideas were all mine.

I can walk through any decision in this repo. Feedback on the validation method is very welcome.

---
*Hypothetical performance. Not investment advice. Past results do not guarantee future results.*
