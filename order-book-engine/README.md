# Order book matching engine

A matching engine in pure Python. Buy and sell orders wait in the book,
best price first, and within a price, whoever came first. Limit and market
orders, partial fills, cancels by id.

Icebergs and stops were the interesting part. An iceberg shows only its
display slice in the depth, and when that slice trades out, the reserve
refills it and the order goes to the back of its price queue, losing time
priority the way it would on a real venue. Stop orders sit parked outside
the book until a trade prints through their stop price, then they fire as
market or limit orders, and one firing can move the price enough to fire
the next. The whole book saves to JSON and loads back: resting orders in
queue order, iceberg reserve and visible slice, parked stops, trade
history. The file is written to a temp name and renamed, so a crash
mid-save cannot leave half a book.

Two choices I would defend: prices are integer ticks, so there are no float
rounding surprises, and there is a `check_invariants()` that asserts the
book is never crossed and quantities stay positive. If matching breaks, I
want it to break loudly.

The generated run now mixes in 1,025 icebergs and 612 stop orders among
the 20,000 orders. It produced 21,578 trades, all but 9 of the stops
fired, and it ran at roughly 25k orders a second on my machine. That speed
is fine for learning and nowhere near a real exchange, which would be C++
or Rust. The point here was getting the matching rules right.

Still one thread, and nothing talks to a network.

Run `python3 engine.py`. Tests: `python3 -m unittest -q` (9 tests).
