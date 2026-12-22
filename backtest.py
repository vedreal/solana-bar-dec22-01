"""Backtest the shipped Bot (main.py) through a fill model matching the
harness: orders decided on bar k fill at bar k+1 open, 10 bps fee and
5 bps adverse slippage per side, positions flattened at the last close.
Pool impact is ignored: pool depths in the dev data are ~10^12 raw units
against a 10^10 micro-USDC bankroll, so impact is far below 1 bp.

Usage: python3 backtest.py [kit_dir]
Prints rolling 72-bar windows over the dev dataset and seeded synthetic
regimes (bull / bear / chop / rotating leadership / crash-then-recover),
each against an equal-weight buy-and-hold of the same window.
"""

import gzip
import json
import math
import os
import random
import statistics
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import Bot

SYMBOLS = ["FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF"]
CAPITAL = 10_000_000_000.0  # micro-USDC, as the harness counts it
FEE = 0.0010
SLIP = 0.0005
QTY_SCALE = 10 ** 9


class FakeState:
    """The subset of the vendor shim's state that Bot reads."""

    def __init__(self):
        self.seq = -1
        self.warmup_bars = 0
        self.warming_up = False
        self.cash = CAPITAL
        self.equity = CAPITAL
        self.positions = {}
        self.latest = {}
        self.symbols = {s: {"symbol": s} for s in SYMBOLS}
        self.hello = {"fees": {"min_notional_quote_units": "1000000"},
                      "caps": {"max_weight_bps": 2500}}

    def value(self, symbol, qty):
        bar = self.latest.get(symbol)
        return qty / QTY_SCALE * float(int(bar["c"])) if bar else 0.0

    def weight_room(self, symbol):
        held = self.positions.get(symbol)
        room = 0.25 * self.equity - (self.value(symbol, held.qty) if held else 0.0)
        return max(0.0, room)


def run_bot(bars):
    """bars: symbol -> list of (open, high, low, close) floats."""
    bot = Bot()
    state = FakeState()
    n = len(bars[SYMBOLS[0]])
    pending = []
    trades = 0
    peak = CAPITAL
    max_dd = 0.0
    for k in range(n):
        for order in pending:
            symbol = order["symbol"]
            open_price = bars[symbol][k][0]
            if order["side"] == "buy":
                spend = min(float(order["notional_quote_units"]), state.cash)
                if spend < 1:
                    continue
                qty = int(spend * (1 - FEE) / (open_price * (1 + SLIP)) * QTY_SCALE)
                held = state.positions.setdefault(symbol, SimpleNamespace(qty=0))
                held.qty += qty
                state.cash -= spend
                trades += 1
            else:
                held = state.positions.get(symbol)
                if not held:
                    continue
                qty = min(int(order["qty"]), held.qty)
                if qty <= 0:
                    continue
                state.cash += qty / QTY_SCALE * open_price * (1 - SLIP) * (1 - FEE)
                held.qty -= qty
                if held.qty == 0:
                    del state.positions[symbol]
                trades += 1
        pending = []
        batch = {"seq": k, "bars": [
            {"symbol": s, "c": str(int(bars[s][k][3]))} for s in SYMBOLS]}
        for bar in batch["bars"]:
            state.latest[bar["symbol"]] = bar
        state.seq = k
        state.equity = state.cash + sum(
            state.value(s, h.qty) for s, h in state.positions.items())
        peak = max(peak, state.equity)
        max_dd = max(max_dd, 1 - state.equity / peak)
        if k < n - 1:
            pending = bot.on_batch(state, batch)
    equity = state.cash
    for symbol, held in state.positions.items():
        equity += held.qty / QTY_SCALE * bars[symbol][-1][3] * (1 - SLIP) * (1 - FEE)
        trades += 1
    return (equity - CAPITAL) / 1e6, trades, max_dd


def run_buy_hold(bars):
    n = len(bars[SYMBOLS[0]])
    equity = CAPITAL
    for symbol in SYMBOLS:
        spend = CAPITAL / len(SYMBOLS)
        qty = spend * (1 - FEE) / (bars[symbol][1][0] * (1 + SLIP))
        equity += qty * bars[symbol][-1][3] * (1 - SLIP) * (1 - FEE) - spend
    return (equity - CAPITAL) / 1e6


def load_dev(kit_dir):
    data = {}
    for symbol in SYMBOLS:
        path = os.path.join(kit_dir, "dataset", "bars", symbol + ".ndjson.gz")
        rows = [json.loads(line) for line in gzip.open(path, "rt")]
        data[symbol] = [(float(int(r["o"])), float(int(r["h"])),
                         float(int(r["l"])), float(int(r["c"]))) for r in rows]
    return data


def synthetic(seed, regime):
    rng = random.Random(seed)
    bars = {s: [] for s in SYMBOLS}
    price = {s: 100.0 for s in SYMBOLS}
    drift = {s: rng.gauss(0, 0.0012) for s in SYMBOLS}
    beta = {s: rng.uniform(0.7, 1.4) for s in SYMBOLS}
    base_drift = {"bull": 0.0022, "bear": -0.0022, "chop": 0.0,
                  "rotate": 0.0004, "crash_recover": 0.0}[regime]
    for k in range(72):
        if regime == "rotate" and k in (18, 36, 54):
            drift = {s: rng.gauss(0, 0.0028) for s in SYMBOLS}
        market_drift = base_drift
        if regime == "crash_recover":
            market_drift = -0.006 if k < 18 else 0.0035
        if regime == "chop":
            market_drift = 0.004 * math.sin(k / 7)
        market = rng.gauss(market_drift, 0.006)
        for symbol in SYMBOLS:
            vol = 0.004 if symbol in ("SOL", "WETH", "JITOSOL") else 0.008
            ret = beta[symbol] * market + drift[symbol] + rng.gauss(0, vol)
            open_price = price[symbol]
            close = open_price * math.exp(ret)
            high = max(open_price, close) * math.exp(abs(rng.gauss(0, vol / 2)))
            low = min(open_price, close) * math.exp(-abs(rng.gauss(0, vol / 2)))
            bars[symbol].append((open_price * 10 ** 7, high * 10 ** 7,
                                 low * 10 ** 7, close * 10 ** 7))
            price[symbol] = close
    return bars


def summarise(label, results, holds):
    pnl = [r[0] for r in results]
    beat = sum(1 for a, b in zip(pnl, holds) if a > b)
    print("%s: mean %+.0f median %+.0f min %+.0f max %+.0f beat-BH %d/%d "
          "trades %.1f maxDD %.3f | BH mean %+.0f median %+.0f" % (
              label, statistics.mean(pnl), statistics.median(pnl), min(pnl),
              max(pnl), beat, len(pnl),
              statistics.mean([r[1] for r in results]),
              max(r[2] for r in results),
              statistics.mean(holds), statistics.median(holds)))


def main():
    kit_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    if os.path.isdir(os.path.join(kit_dir, "dataset")):
        data = load_dev(kit_dir)
        total = len(data[SYMBOLS[0]])
        results, holds = [], []
        for start in range(total - 72 + 1):
            window = {s: data[s][start:start + 72] for s in SYMBOLS}
            results.append(run_bot(window))
            holds.append(run_buy_hold(window))
        summarise("dev rolling 72h (%d windows)" % len(results), results, holds)
        full = run_bot(data)
        print("dev full %d bars: bot %+.0f (%d trades, maxDD %.3f) | BH %+.0f"
              % (total, full[0], full[1], full[2], run_buy_hold(data)))
    for regime in ("bull", "bear", "chop", "rotate", "crash_recover"):
        results, holds = [], []
        for seed in range(40):
            bars = synthetic(seed * 131 + sum(map(ord, regime)) * 7, regime)
            results.append(run_bot(bars))
            holds.append(run_buy_hold(bars))
        summarise("synthetic " + regime, results, holds)


if __name__ == "__main__":
    main()
