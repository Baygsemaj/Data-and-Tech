"""Price-time priority limit order book matching engine.

Supports limit/market orders, iceberg orders (only a display slice is
visible; the reserve refills it and loses time priority), stop-market and
stop-limit orders (parked until a trade prints through the stop price),
partial fills, cancellation, FIFO within a price level, depth snapshots,
microstructure analytics (spread, mid, VWAP, book imbalance) and saving /
loading the whole book as JSON. Prices are integer ticks to avoid float
errors.
"""
from __future__ import annotations
import bisect, json, os, time
from collections import deque
from dataclasses import dataclass, field

@dataclass
class Order:
    order_id: int
    side: str                 # "buy" | "sell"
    qty: int
    price: int | None = None  # ticks; None = market order
    ts: int = 0
    display_qty: int | None = None   # iceberg: visible slice size
    stop_price: int | None = None    # stop trigger; price None = stop-market
    remaining: int = field(init=False)
    visible: int = field(init=False)  # currently displayed quantity
    def __post_init__(self):
        if self.side not in ("buy", "sell"): raise ValueError("side")
        if self.qty <= 0: raise ValueError("qty must be positive")
        if self.price is not None and self.price <= 0: raise ValueError("price")
        if self.display_qty is not None:
            if not 0 < self.display_qty <= self.qty:
                raise ValueError("display_qty must be in 1..qty")
            if self.price is None and self.stop_price is None:
                raise ValueError("iceberg needs a limit price")
        if self.stop_price is not None and self.stop_price <= 0:
            raise ValueError("stop_price")
        self.remaining = self.qty
        self.visible = min(self.display_qty or self.qty, self.qty)

@dataclass(frozen=True)
class Trade:
    price: int; qty: int; aggressor_id: int; resting_id: int; ts: int

class OrderBook:
    def __init__(self):
        self._levels = {"buy": {}, "sell": {}}      # price -> deque[Order]
        self._prices = {"buy": [], "sell": []}      # sorted ascending
        self._index = {}                            # order_id -> Order (resting)
        self._stops = {}                            # order_id -> Order (parked)
        self.trades: list[Trade] = []
        self.last_price: int | None = None
        self._seq = 0
        self._activating = False

    # -- internals ---------------------------------------------------------
    def _best(self, side):
        p = self._prices[side]
        return (p[-1] if side == "buy" else p[0]) if p else None
    def _add_level(self, side, price):
        if price not in self._levels[side]:
            self._levels[side][price] = deque()
            bisect.insort(self._prices[side], price)
    def _drop_level(self, side, price):
        del self._levels[side][price]
        self._prices[side].remove(price)
    def _rest(self, order):
        order.visible = min(order.display_qty or order.remaining, order.remaining)
        self._add_level(order.side, order.price)
        self._levels[order.side][order.price].append(order)
        self._index[order.order_id] = order
    def _crosses(self, order, resting_price):
        if order.price is None: return True
        return order.price >= resting_price if order.side == "buy" else order.price <= resting_price
    def _triggered(self, order):
        if self.last_price is None: return False
        return (self.last_price >= order.stop_price if order.side == "buy"
                else self.last_price <= order.stop_price)

    def _match(self, order) -> list[Trade]:
        opp = "sell" if order.side == "buy" else "buy"
        fills = []
        while order.remaining > 0:
            best = self._best(opp)
            if best is None or not self._crosses(order, best): break
            queue = self._levels[opp][best]
            while queue and order.remaining > 0:
                resting = queue[0]
                # Only the displayed slice of an iceberg can trade.
                qty = min(order.remaining, resting.visible)
                order.remaining -= qty
                resting.remaining -= qty; resting.visible -= qty
                trade = Trade(best, qty, order.order_id, resting.order_id, self._seq)
                fills.append(trade); self.trades.append(trade)
                self.last_price = best
                if resting.remaining == 0:
                    queue.popleft(); del self._index[resting.order_id]
                elif resting.visible == 0:
                    # Iceberg refill: new display slice, back of the queue.
                    resting.visible = min(resting.display_qty, resting.remaining)
                    self._seq += 1; resting.ts = self._seq
                    queue.rotate(-1)
            if not queue: self._drop_level(opp, best)
        if order.remaining > 0 and order.price is not None:
            self._rest(order)
        return fills

    def _activate_stops(self) -> list[Trade]:
        """Fire parked stops the last trade price has reached, oldest first.
        A fired stop can trade and move the price, firing more stops."""
        if self._activating: return []
        self._activating = True
        fills = []
        try:
            while True:
                ready = [o for o in sorted(self._stops.values(), key=lambda o: o.ts)
                         if self._triggered(o)]
                if not ready: break
                order = ready[0]
                del self._stops[order.order_id]
                order.stop_price = None
                self._seq += 1; order.ts = self._seq
                fills += self._match(order)
        finally:
            self._activating = False
        return fills

    # -- public API --------------------------------------------------------
    def submit(self, order: Order) -> list[Trade]:
        if order.order_id in self._index or order.order_id in self._stops:
            raise ValueError("duplicate order_id")
        self._seq += 1; order.ts = self._seq
        if order.stop_price is not None and not self._triggered(order):
            self._stops[order.order_id] = order
            return []
        order.stop_price = None
        fills = self._match(order)
        fills += self._activate_stops()
        return fills

    def cancel(self, order_id: int) -> bool:
        if self._stops.pop(order_id, None) is not None: return True
        order = self._index.pop(order_id, None)
        if order is None: return False
        queue = self._levels[order.side][order.price]
        queue.remove(order)
        if not queue: self._drop_level(order.side, order.price)
        return True

    def pending_stops(self):
        return [(o.order_id, o.side, o.remaining, o.stop_price, o.price)
                for o in sorted(self._stops.values(), key=lambda o: o.ts)]

    def best_bid(self): return self._best("buy")
    def best_ask(self): return self._best("sell")
    def spread(self):
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else a - b
    def mid(self):
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else (a + b) / 2
    def depth(self, side, levels=5):
        """Visible quantity per level. Iceberg reserve is not shown."""
        prices = sorted(self._prices[side], reverse=(side == "buy"))[:levels]
        return [(p, sum(o.visible for o in self._levels[side][p])) for p in prices]
    def imbalance(self, levels=5):
        bid = sum(q for _, q in self.depth("buy", levels))
        ask = sum(q for _, q in self.depth("sell", levels))
        return 0.0 if bid + ask == 0 else (bid - ask) / (bid + ask)
    def vwap(self, last_n=None):
        trades = self.trades[-last_n:] if last_n else self.trades
        vol = sum(t.qty for t in trades)
        return None if vol == 0 else sum(t.price * t.qty for t in trades) / vol
    def check_invariants(self):
        b, a = self.best_bid(), self.best_ask()
        assert b is None or a is None or b < a, "crossed book"
        for side in ("buy", "sell"):
            for price, queue in self._levels[side].items():
                assert queue and all(o.remaining > 0 and o.price == price for o in queue)
                assert all(0 < o.visible <= o.remaining for o in queue)
                assert all(o.visible <= (o.display_qty or o.remaining) for o in queue)
                assert [o.ts for o in queue] == sorted(o.ts for o in queue), "FIFO broken"
        assert not (set(self._index) & set(self._stops)), "order resting and parked"
        return True

    # -- persistence -------------------------------------------------------
    @staticmethod
    def _order_dict(o):
        return {"order_id": o.order_id, "side": o.side, "qty": o.qty,
                "price": o.price, "ts": o.ts, "display_qty": o.display_qty,
                "stop_price": o.stop_price, "remaining": o.remaining,
                "visible": o.visible}
    @staticmethod
    def _order_from(d):
        o = Order(d["order_id"], d["side"], d["qty"], d["price"], d["ts"],
                  d["display_qty"], d["stop_price"])
        o.remaining, o.visible = d["remaining"], d["visible"]
        return o

    def save(self, path):
        """Write the full book (resting, parked stops, trades) as JSON.
        Written to a temp file and renamed, so a crash mid-save cannot
        leave a half-written book behind."""
        resting = [self._order_dict(o) for side in ("buy", "sell")
                   for price in self._prices[side]
                   for o in self._levels[side][price]]
        payload = {"seq": self._seq, "last_price": self.last_price,
                   "resting": resting,
                   "stops": [self._order_dict(o) for o in
                             sorted(self._stops.values(), key=lambda o: o.ts)],
                   "trades": [t.__dict__ for t in self.trades]}
        tmp = f"{path}.tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path) -> "OrderBook":
        with open(path) as f: payload = json.load(f)
        book = cls()
        book._seq, book.last_price = payload["seq"], payload["last_price"]
        # Resting orders were saved level by level in queue order, so
        # replaying them in that order rebuilds the same FIFO queues.
        for d in payload["resting"]:
            order = cls._order_from(d)
            book._add_level(order.side, order.price)
            book._levels[order.side][order.price].append(order)
            book._index[order.order_id] = order
        for d in payload["stops"]:
            order = cls._order_from(d)
            book._stops[order.order_id] = order
        book.trades = [Trade(**t) for t in payload["trades"]]
        book.check_invariants()
        return book

def simulate(n_orders=20000, seed=7):
    """Synthetic order flow around a wandering fair value; returns book + stats.
    About 1 in 20 limit orders is an iceberg, and stop orders are parked
    a few ticks away from fair value so some of them fire."""
    import numpy as np
    rng = np.random.default_rng(seed)
    book, fair = OrderBook(), 10000
    icebergs = stops = 0
    t0 = time.perf_counter()
    for oid in range(1, n_orders + 1):
        fair += int(rng.normal(0, 2))
        side = "buy" if rng.random() < 0.5 else "sell"
        offset = int(rng.integers(-6, 9)) * (1 if side == "buy" else -1)
        price = None if rng.random() < 0.05 else fair + offset
        qty = int(rng.integers(1, 50))
        roll = rng.random()
        if roll < 0.03:                      # stop, trigger near fair value
            away = int(rng.integers(1, 8)) * (1 if side == "buy" else -1)
            book.submit(Order(oid, side, qty, None, stop_price=fair + away))
            stops += 1
        elif roll < 0.08 and price is not None:
            book.submit(Order(oid, side, qty, price,
                              display_qty=max(1, qty // 5)))
            icebergs += 1
        else:
            book.submit(Order(oid, side, qty, price))
        if rng.random() < 0.02 and book._index:      # occasional cancel
            book.cancel(int(rng.choice(list(book._index))))
    elapsed = time.perf_counter() - t0
    book.check_invariants()
    return book, {"orders": n_orders, "trades": len(book.trades),
                  "volume": sum(t.qty for t in book.trades),
                  "icebergs": icebergs, "stops_submitted": stops,
                  "stops_still_parked": len(book.pending_stops()),
                  "seconds": round(elapsed, 3),
                  "orders_per_sec": int(n_orders / elapsed),
                  "best_bid": book.best_bid(), "best_ask": book.best_ask(),
                  "spread_ticks": book.spread(), "vwap_ticks": round(book.vwap(), 2),
                  "imbalance_top5": round(book.imbalance(), 3)}

if __name__ == "__main__":
    _, stats = simulate()
    for k, v in stats.items(): print(f"{k}: {v}")
