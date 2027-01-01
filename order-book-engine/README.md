# Order book matching engine

A matching engine in pure Python. Buy and sell orders wait in the book,
best price first, and within a price, whoever came first. Limit and market
orders, partial fills, cancels by id.

Two choices I would defend: prices are integer ticks, so there are no float
rounding surprises, and there is a `check_invariants()` that asserts the
book is never crossed and quantities stay positive. If matching breaks, I
want it to break loudly.

I fed it 20,000 generated orders. It produced 18,747 trades and ran at
roughly 49k orders a second on my machine. That speed is fine for learning
and nowhere near a real exchange, which would be C++ or Rust. The point
here was getting the matching rules right.

What it does not have: iceberg or stop orders, persistence, networking.
One thread only.

Run `python3 engine.py`. Tests: `python3 -m unittest -q`.
