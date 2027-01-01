# Order Book Matching Engine

Price–time priority matching engine in pure Python.

**Features:** limit & market orders, partial fills, FIFO within a price level,
cancellation by id, integer-tick prices (no float errors), depth snapshots,
spread/mid/VWAP/book-imbalance analytics, and `check_invariants()` asserting
no crossed book, positive resting quantities and FIFO ordering.

**Design:** `price -> deque[Order]` levels plus a bisect-maintained sorted
price list per side; resting orders indexed by id for O(level) cancel.
Matching walks the opposite book best-price-first, so an aggressor always
gets the best available price and earlier orders at a level fill first.

**Verified (synthetic flow, seed 7):** 20,000 orders → 18,747 trades,
volume 239,387, ~0.41s (~49k orders/sec on the build machine), final spread
2 ticks, VWAP 10118.37 ticks, top-5 imbalance −0.146. Invariants pass.

**Limitations:** single-threaded, no iceberg/stop orders, no persistence or
networking; throughput is Python-bound (a production engine would be C++/Rust
with lock-free queues). The point is matching correctness and microstructure
analytics, which the tests pin down.

Run: `python3 engine.py` · Tests: `python3 -m unittest -q`
