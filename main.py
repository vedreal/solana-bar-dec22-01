"""Solana 1H bar paper sprint bot (Dec 22): deterministic, long only.

Design (see NOTES.md for the backtests behind every number):
- Open with a 70% equal basket so a fast first move is not missed, then
  rebalance every 6 bars into the top 4 symbols by a volatility-normalised
  multi-horizon momentum score (4/8/16/32 bars), with an incumbency bonus
  so positions are not churned for a marginal rank change.
- Total exposure follows a sigmoid of the mean score: near full when the
  universe trends up (needed to beat buy-and-hold), down toward 12% when
  it trends down. A 6% equity drawdown halves exposure further.
- Between rebalances only hard exits act: -7% from entry, or -5.5% from
  the position peak while its score is negative. Stopped symbols cool
  down for 10 bars.
- Sells are sent one bar before the buys they fund (sale proceeds never
  fund a same-reply buy in this harness).
No clock, no environment, no randomness: the same bars give the same
orders, byte for byte.
"""

import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

INIT_FRACTION = 0.70
FIRST_REBALANCE = 6
REBALANCE_EVERY = 6
TOP_K = 4
HORIZONS = ((4, 1.0), (8, 1.0), (16, 0.7), (32, 0.4))
INCUMBENT_BONUS = 0.25
EXPOSURE_FLOOR = 0.12
EXPOSURE_SHIFT = 0.5
EXPOSURE_STEEPNESS = 1.7
SOFTMAX_TEMP = 0.45
VOL_WEIGHT = 0.35
BAND = 0.04
MIN_TRADE_FRACTION = 0.04
STOP_LOSS = 0.07
TRAIL_STOP = 0.055
TRAIL_SCORE = -0.2
COOLDOWN_BARS = 10
DD_GUARD = 0.06
DD_MULTIPLIER = 0.6
MAX_WEIGHT = 0.25
BUY_SLIPPAGE_BPS = 350
SELL_SLIPPAGE_BPS = 600


class Bot:
    def __init__(self):
        self.closes = {}
        self.entry_price = {}
        self.peak_price = {}
        self.cooldown_until = {}
        self.buy_plan = None
        self.exposure = None
        self.peak_equity = 0
        self.orders_sent = 0
        self.started = False

    def scores(self, state):
        result = {}
        vols = {}
        for symbol, hist in self.closes.items():
            if len(hist) < 3:
                result[symbol] = 0.0
                vols[symbol] = 0.01
                continue
            rets = [math.log(hist[i] / hist[i - 1]) for i in range(1, len(hist))]
            vol = statistics.pstdev(rets[-24:]) if len(rets) >= 4 else 0.01
            vol = max(vol, 0.0015)
            vols[symbol] = vol
            total = 0.0
            weight = 0.0
            for lag, w in HORIZONS:
                if len(hist) > lag:
                    total += w * math.log(hist[-1] / hist[-1 - lag]) / (vol * math.sqrt(lag))
                    weight += abs(w)
            score = total / weight if weight else 0.0
            if symbol in state.positions:
                score += INCUMBENT_BONUS
            result[symbol] = score
        return result, vols

    def sell_order(self, symbol, qty):
        self.orders_sent += 1
        return {"side": "sell", "symbol": symbol, "qty": int(qty),
                "max_slippage_bps": SELL_SLIPPAGE_BPS}

    def buy_orders(self, state, target, k):
        orders = []
        cash_left = int(state.cash * 0.995)
        min_notional = int(state.hello["fees"]["min_notional_quote_units"])
        for symbol in sorted(target):
            if self.cooldown_until.get(symbol, -1) > k:
                continue
            held = state.positions.get(symbol)
            held_value = state.value(symbol, held.qty) if held else 0
            need = int(target[symbol] * state.equity) - held_value
            need = min(need, cash_left, state.weight_room(symbol))
            if need < max(min_notional, int(MIN_TRADE_FRACTION * state.equity)):
                continue
            orders.append({"side": "buy", "symbol": symbol,
                           "notional_quote_units": need,
                           "max_slippage_bps": BUY_SLIPPAGE_BPS})
            self.orders_sent += 1
            cash_left -= need
            if not held and self.closes.get(symbol):
                self.entry_price[symbol] = self.closes[symbol][-1]
                self.peak_price[symbol] = self.closes[symbol][-1]
        return orders

    def on_batch(self, state, batch):
        for bar in batch["bars"]:
            self.closes.setdefault(bar["symbol"], []).append(float(int(bar["c"])))
        if state.warming_up:
            return []
        k = state.seq - state.warmup_bars
        symbols = sorted(state.symbols)
        self.peak_equity = max(self.peak_equity, state.equity)

        if not self.started:
            self.started = True
            orders = []
            slice_units = int(state.equity * INIT_FRACTION / max(1, len(symbols)))
            min_notional = int(state.hello["fees"]["min_notional_quote_units"])
            for symbol in symbols:
                if symbol not in state.latest or slice_units < min_notional:
                    continue
                orders.append({"side": "buy", "symbol": symbol,
                               "notional_quote_units": min(slice_units, state.weight_room(symbol)),
                               "max_slippage_bps": BUY_SLIPPAGE_BPS})
                self.orders_sent += 1
                if self.closes.get(symbol):
                    self.entry_price[symbol] = self.closes[symbol][-1]
                    self.peak_price[symbol] = self.closes[symbol][-1]
            return orders

        scores, vols = self.scores(state)
        stopped = []
        for symbol, holding in list(state.positions.items()):
            hist = self.closes.get(symbol)
            if not hist:
                continue
            price = hist[-1]
            self.peak_price[symbol] = max(self.peak_price.get(symbol, price), price)
            entry = self.entry_price.get(symbol)
            if entry and price < entry * (1 - STOP_LOSS):
                stopped.append(symbol)
            elif price < self.peak_price[symbol] * (1 - TRAIL_STOP) and scores.get(symbol, 0.0) < TRAIL_SCORE:
                stopped.append(symbol)
        for symbol in list(self.peak_price):
            if symbol not in state.positions:
                self.peak_price.pop(symbol, None)

        is_rebalance = k >= FIRST_REBALANCE and (k - FIRST_REBALANCE) % REBALANCE_EVERY == 0
        if stopped and not is_rebalance:
            for symbol in stopped:
                self.cooldown_until[symbol] = k + COOLDOWN_BARS
            return [self.sell_order(s, state.positions[s].qty) for s in sorted(stopped)]

        if self.buy_plan is not None and self.buy_plan[0] == k:
            plan = self.buy_plan[1]
            self.buy_plan = None
            return self.buy_orders(state, plan, k)
        if not is_rebalance:
            return []

        ranked = sorted(symbols, key=lambda s: (-scores.get(s, 0.0), s))
        mean_score = sum(scores.get(s, 0.0) for s in symbols) / max(1, len(symbols))
        raw = EXPOSURE_FLOOR + (1 - EXPOSURE_FLOOR) / (
            1 + math.exp(-(mean_score + EXPOSURE_SHIFT) * EXPOSURE_STEEPNESS))
        exposure = raw if self.exposure is None else 0.5 * self.exposure + 0.5 * raw
        self.exposure = exposure
        if self.peak_equity and state.equity < self.peak_equity * (1 - DD_GUARD):
            exposure *= DD_MULTIPLIER

        picks = [s for s in ranked[:TOP_K] if s not in stopped]
        weights = {s: math.exp(SOFTMAX_TEMP * scores.get(s, 0.0)) / (vols.get(s, 0.01) ** VOL_WEIGHT)
                   for s in picks}
        total_weight = sum(weights.values()) or 1.0
        target = {s: min(MAX_WEIGHT, exposure * weights[s] / total_weight) for s in picks}

        sells = []
        for symbol in symbols:
            holding = state.positions.get(symbol)
            if not holding:
                continue
            current = state.value(symbol, holding.qty) / state.equity if state.equity else 0.0
            wanted = 0.0 if symbol in stopped else target.get(symbol, 0.0)
            if current > wanted + BAND:
                fraction = min(1.0, (current - wanted) / current) if current else 0.0
                qty = int(holding.qty * fraction)
                if qty > 0:
                    sells.append(self.sell_order(symbol, qty))
                    if symbol in stopped:
                        self.cooldown_until[symbol] = k + COOLDOWN_BARS
        if sells:
            self.buy_plan = (k + 1, target)
            return sells
        orders = self.buy_orders(state, target, k)
        # Guardrail insurance: at least 8 trades must happen. The opening
        # basket plus rotations normally clear it many times over; if fills
        # were refused, force one small rotation late in the window.
        if k >= 48 and self.orders_sent < 10 and ranked:
            symbol = ranked[0]
            if symbol not in state.positions:
                small = {symbol: MIN_TRADE_FRACTION + 0.01}
                orders.extend(self.buy_orders(state, small, k))
        return orders


BOT = Bot()


def on_batch(state, batch):
    orders = BOT.on_batch(state, batch)
    cap = int(state.hello["caps"]["max_orders_per_bar"])
    return orders[:cap] if len(orders) > cap else orders


if __name__ == "__main__":
    makefun_bars.run(on_batch)
