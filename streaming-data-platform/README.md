# Streaming data platform

My attempt at the problems stream processors exist to solve. Events arrive
out of order, some arrive twice, some arrive too late to count.

How I handled each one:

- Duplicates: every event has an id, and an id is only applied once, even
  after a restart or a replay.
- Late events: a watermark tracks how far event time has moved. Windows
  are 60 seconds, and once the watermark passes the end of a window, that
  window is final. Anything later goes to a dead-letter list with the
  reason, not into the totals and not silently dropped.
- Crashes: state saves to JSON and restores, and replaying old events
  after a restore changes nothing. I tested that specifically.

The run: 55,500 events delivered, 49,947 applied, 3,500 duplicates
rejected, 1,053 sent to the dead-letter list. Of those, 53 were only
slightly late. That is the trade-off with the lateness setting. Wait
longer and you catch them, but every result comes later. There is no
setting that gives you both.

Limits: everything is in memory, one partition, no backpressure. It is a
model of the ideas, not a replacement for Kafka or Flink.

`python3 processor.py` to run, `python3 -m unittest -q` for tests.
