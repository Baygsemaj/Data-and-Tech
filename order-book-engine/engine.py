"""Price-time priority limit order book matching engine.

Supports limit/market orders, partial fills, cancellation, FIFO within a
price level, depth snapshots and microstructure analytics (spread, mid,
VWAP, book imbalance). Prices are integer ticks to avoid float errors.
"""
from __future__ import annotations
import bisect, time
from collections import deque
from dataclasses import dataclass, field

@dataclass
class Order:
    order_id: int
    side: str                 # "buy" | "sell"
    qty: int
    price: int | None = None  # ticks; None = market order
    ts: int = 0
    remaining: int = field(init=False)
    def __post_init__(self):
        if self.side not in ("buy", "sell"): raise ValueError("side")
        if self.qty <= 0: raise ValueError("qty must be positive")
        if self.price is not None and self.price <= 0: raise ValueError("price")
        self.remaining = self.qty

@dataclass(frozen=True)
class Trade:
    price: int; qty: int; aggressor_id: int; resting_id: int; ts: int

class OrderBook:
    def __init__(self):
        self._levels = {"buy": {}, "sell": {}}      # price -> deque[Order]
        self._prices = {"buy": [], "sell": []}      # sorted ascending
        self._index = {}                            # order_id -> Order (resting)
        self.trades: list[Trade] = []
        self._seq = 0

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
        self._add_level(order.side, order.price)
        self._levels[order.side][order.price].append(order)
        self._index[order.order_id] = order
    def _crosses(self, order, resting_price):
        if order.price is None: return True
        return order.price >= resting_price if order.side == "buy" else order.price <= resting_price

    # -- public API --------------------------------------------------------
    def submit(self, order: Order) -> list[Trade]:
        if order.order_id in self._index: raise ValueError("duplicate resting order_id")
        self._seq += 1; order.ts = self._seq
        opp = "sell" if order.side == "buy" else "buy"
        fills = []
        while order.remaining > 0:
            best = self._best(opp)
            if best is None or not self._crosses(order, best): break
            queue = self._levels[opp][best]
            while queue and order.remaining > 0:
                resting = queue[0]
                qty = min(order.remaining, resting.remaining)
                order.remaining -= qty; resting.remaining -= qty
                trade = Trade(best, qty, order.order_id, resting.order_id, self._seq)
                fills.append(trade); self.trades.append(trade)
                if resting.remaining == 0:
                    queue.popleft(); del self._index[resting.order_id]
            if not queue: self._drop_level(opp, best)
        if order.remaining > 0 and order.price is not None:
            self._rest(order)
        return fills

    def cancel(self, order_id: int) -> bool:
        order = self._index.pop(order_id, None)
        if order is None: return False
        queue = self._levels[order.side][order.price]
        queue.remove(order)
        if not queue: self._drop_level(order.side, order.price)
        return True

    def best_bid(self): return self._best("buy")
    def best_ask(self): return self._best("sell")
    def spread(self):
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else a - b
    def mid(self):
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else (a + b) / 2
    def depth(self, side, levels=5):
        prices = sorted(self._prices[side], reverse=(side == "buy"))[:levels]
        return [(p, sum(o.remaining for o in self._levels[side][p])) for p in prices]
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
                assert [o.ts for o in queue] == sorted(o.ts for o in queue), "FIFO broken"
        return True

def simulate(n_orders=20000, seed=7):
    """Synthetic order flow around a wandering fair value; returns book + stats."""
    import numpy as np
    rng = np.random.default_rng(seed)
    book, fair = OrderBook(), 10000
    t0 = time.perf_counter()
    for oid in range(1, n_orders + 1):
        fair += int(rng.normal(0, 2))
        side = "buy" if rng.random() < 0.5 else "sell"
        offset = int(rng.integers(-6, 9)) * (1 if side == "buy" else -1)
        price = None if rng.random() < 0.05 else fair + offset
        book.submit(Order(oid, side, int(rng.integers(1, 50)), price))
        if rng.random() < 0.02 and book._index:      # occasional cancel
            book.cancel(int(rng.choice(list(book._index))))
    elapsed = time.perf_counter() - t0
    book.check_invariants()
    return book, {"orders": n_orders, "trades": len(book.trades),
                  "volume": sum(t.qty for t in book.trades),
                  "seconds": round(elapsed, 3),
                  "orders_per_sec": int(n_orders / elapsed),
                  "best_bid": book.best_bid(), "best_ask": book.best_ask(),
                  "spread_ticks": book.spread(), "vwap_ticks": round(book.vwap(), 2),
                  "imbalance_top5": round(book.imbalance(), 3)}

if __name__ == "__main__":
    _, stats = simulate()
    for k, v in stats.items(): print(f"{k}: {v}")
