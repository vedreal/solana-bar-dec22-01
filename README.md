# Solana 1H Bar Paper Sprint (Dec 22)

[![make.fun bounty](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-8d67937f.svg)](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-8d67937f)
[![rank](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-8d67937f/vedreal/solana-bar-dec22-01/rank.svg)](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-8d67937f)
[![reward](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-8d67937f/vedreal/solana-bar-dec22-01/reward.svg)](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-8d67937f)

A deterministic, long-only paper-trading bot for make.fun's `solana-bars-1h`
template (`bars-replay/v1`, ranked by net PnL over a forward 72-hour window
of hourly bars for FARTCOIN, JITOSOL, POPCAT, RAY, SOL, WETH and WIF).
Paper money only; no real funds are traded.

## Strategy

- **Opening basket:** 70% of equity split equally across the universe on the
  first tradable bar, so a fast first move is not missed while there is no
  history to rank on.
- **Rotation:** every 6 bars, rank symbols by a volatility-normalised
  multi-horizon momentum score (4/8/16/32-bar log returns divided by
  realised volatility), with a small incumbency bonus against churn, and
  hold the top 4 with softmax weights tilted away from high-volatility
  names, each capped at the 25% weight limit.
- **Exposure control:** total exposure follows a sigmoid of the mean score,
  near full in an uptrend (necessary to beat the equal-weight buy-and-hold
  baseline) and down toward 12% in a downtrend; a 6% equity drawdown cuts
  exposure further. Exposure is smoothed between rebalances.
- **Exits:** between rebalances only hard exits act, a 7% stop from entry or
  a 5.5% trailing stop while the score is negative, followed by a 10-bar
  cooldown. Sells are sent one bar before the buys they fund.

No clock, environment or randomness is read, so two executions on the same
bars produce byte-identical action logs.

## Files

- `main.py` — the bot (Python standard library only).
- `vendor/makefun_bars.py` — the kit's bars-replay protocol shim.
- `backtest.py` — rolling 72-hour dev windows plus seeded synthetic regimes,
  run against the shipped `Bot` class.
- `NOTES.md` — design iterations and measured results.

## Backtest summary

Rolling 72-bar windows over the dev dataset (65 windows): mean PnL -240 USDC
on 10,000 paper capital versus -244 for buy-and-hold, median -243 versus
-349, beating buy-and-hold in 37 of 65 windows, worst drawdown 8.7%.
Synthetic regimes (40 seeds each): strongly ahead of buy-and-hold in bear,
rotating-leadership and crash-then-recover paths, behind it in a straight
bull run where full equal-weight exposure is hard to beat. See `NOTES.md`.
