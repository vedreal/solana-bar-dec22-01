# Design notes — solana-bar-dec22-01

Competition facts read from the kit (`competition.yaml`, `RULES.txt`):
no `entry_fee` field (free), opens 2026-12-22T00:11:15Z, deadline
2026-12-25T00:00:00Z, final window is the 72 hourly bars after the
deadline, ranked by `net_pnl` (micro-USDC), guardrails at least 8 trades
and max drawdown at most 25%, a prize only above the equal-weight
buy-and-hold baseline. Capital 10,000 USDC, max weight 25% per symbol,
fee 10 bps plus 5 bps modelled slippage per side, orders decided on bar
k fill at bar k+1 open, long only. The bot is executed twice and the two
action logs must match byte for byte, so it reads no clock, environment
or randomness and sorts every tie by symbol.

## Iteration log

All figures are PnL in USDC on 10,000 paper capital. "Dev" is the mean
over the 65 rolling 72-bar windows inside the kit's 136-bar dev dataset;
synthetic regimes are 40 seeded paths each (correlated market factor,
per-symbol drift and volatility). Buy-and-hold on the same windows:
dev mean -244, median -349.

1. **Hourly threshold rotation (rejected).** Rebalance whenever the top-3
   set or weights drifted, buy only positive-score names. It traded
   ~85 times per 72 bars: exposure flipped between full and near-zero as
   scores crossed zero, and fees plus whipsaw ate the edge. Dev mean
   -258, bull synthetic +1025 vs buy-and-hold +1912.
2. **Hard cadence (kept).** Rebalance only every 6 bars, always hold the
   top 4 by score and let a sigmoid of the mean score set total exposure
   instead of a hard in/out threshold. Trades fell to ~45 and every
   regime improved.
3. **Exposure shape.** A symmetric sigmoid was too defensive in bull
   paths (never beat buy-and-hold: cash drag plus the 25% cap on a top-3
   book). Shifting the sigmoid so exposure is near full unless the mean
   score is clearly negative, and widening to top 4, recovered most of
   the bull gap while keeping bear protection. Full-size opening basket
   (100%) helped bull further but hurt the (falling) dev windows and
   bear paths; 70% was the plateau compromise. A 2-bar reversal term
   helped dev but hurt every synthetic regime, so it was dropped.
4. **Risk overlays (kept, mild).** Inverse-volatility weight tilt
   (exponent 0.35) and a drawdown guard (exposure x0.6 below -6% from
   peak equity) each cost a little in bull/chop and paid in bear and
   crash paths; kept at mild strength as insurance for the 25%
   drawdown guardrail rather than for mean PnL. Wider stops (9%/7%)
   were neutral-to-worse; 7% entry stop / 5.5% trailing stop kept.

Final parameters were chosen on the plateau shared by the neighbouring
variants above, not at the single best grid point, because the dev
windows are one falling regime and the final window is unseen.

## Final measured results (`python3 backtest.py <kit_dir>`)

The shipped `Bot` class driven through a fill model matching the harness
(next-open fills, 10 bps fee, 5 bps adverse slippage, flatten at the
last close; pool impact ignored, depths are ~10^12 raw units against a
10^10 micro-USDC bankroll):

```
dev rolling 72h (65 windows): mean -240 median -243 min -806 max +365 beat-BH 37/65 trades 44.0 maxDD 0.087 | BH mean -244 median -349
dev full 136 bars: bot -878 (58 trades, maxDD 0.097) | BH -858
synthetic bull:          mean +1501 median +1466 beat-BH 10/40 trades 42.8 maxDD 0.056 | BH mean +1712
synthetic bear:          mean  -602 median  -637 beat-BH 39/40 trades 45.0 maxDD 0.083 | BH mean -1423
synthetic chop:          mean  +499 median  +438 beat-BH 21/40 trades 45.2 maxDD 0.075 | BH mean  +537
synthetic rotate:        mean  +605 median  +497 beat-BH 29/40 trades 45.0 maxDD 0.059 | BH mean  +412
synthetic crash_recover: mean +1142 median +1271 beat-BH 29/40 trades 43.8 maxDD 0.052 | BH mean  +919
```

Honest reading: the edge is regime insurance. In a straight bull window
this bot will probably finish behind buy-and-hold (cash drag from the
70% start and exposure smoothing); in falling, rotating or
crash-then-recover windows it is ahead in most paths, and drawdown
stays far inside the 25% guardrail everywhere tested. Trade count
(~44 per 72 bars) clears the 8-trade minimum with a wide margin.

## Verification

- Protocol fuzz: the bot as a subprocess (`python3 -P -s main.py`, as the
  grader runs it) over 80-bar streams — normal, flat prices, -35% shock,
  +40% shock, 30% missing bars, 10 warmup bars. All cases exit cleanly,
  one reply per batch, at most 16 orders per reply, and two runs of each
  case produce byte-identical output.
- `grade-local` could not run on this machine: the docker driver is
  unavailable and the process driver needs a `python3.13` binary (only
  3.12 here). The bot is standard-library only and uses no version-specific
  features, and the vendor shim is the kit's own file, byte-identical.
