# Streaming Data Platform (event-time processor)

A miniature Flink/Kafka-Streams-style processor with production semantics:

- **Exactly-once:** every `event_id` applied at most once — across duplicates,
  replay after a crash, and checkpoint/restore.
- **Watermarks:** `max event time − allowed lateness`; tumbling 60s windows
  finalise when the watermark passes their end.
- **Late data:** arrivals for finalised windows go to a dead-letter queue with
  the watermark recorded, never silently dropped or double-counted.
- **Checkpoint/restore:** full state (seen ids, windows, DLQ, stats) to JSON.
- **Validation:** malformed events are DLQ'd with a reason.

**Verified (synthetic stream):** 55,500 delivered events (50,000 main body with
out-of-order jitter + 2,500 duplicates + 1,000 deliberately late, then a
mid-stream checkpoint/restore and a 1,000-event replay):
49,947 applied, 3,500 duplicates rejected, 1,053 late → DLQ
(1,000 deliberate + 53 jittered past the watermark), 2,085 windows,
2,080 finalised. Replay after restore changed no window aggregate (tested).

**Trade-off made explicit:** allowed lateness is the completeness/latency
dial — the 53 jittered-late events are the cost of finalising windows at 30s
lateness; raising it recovers them but delays final results.

**Limitations:** in-memory state, single partition, no schema registry or
backpressure; exactly-once here is dedup-based, not transactional sinks.

Run: `python3 processor.py` · Tests: `python3 -m unittest -q`
