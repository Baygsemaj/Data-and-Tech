# Streaming data platform

Events arrive out of order, some arrive twice, some arrive too late to
count. This is my attempt at the machinery stream processors use to cope
with that, built small enough that I can see every moving part.

Keys hash to one of four partitions, and each partition keeps its own
watermark, dedup set and windows. That changed the late-event numbers in
a way I liked: a busy key no longer drags the watermark forward for
everyone else. Ingestion runs through a bounded buffer, so when a
producer outruns the processor, `submit()` answers `rejected_full`
instead of the queue growing until memory runs out. State checkpoints to
a file on disk with an atomic rename, buffered but unprocessed events
included, and a restarted processor picks up from that file without
double counting. Replaying old events after a restore changes nothing; I
tested that specifically.

The run: 53,500 events delivered, 49,977 applied, 3,500 duplicates
rejected counting a 1,000-event replay, 1,023 sent to the dead-letter
list. With one partition the same stream lost 1,053 events as late and 53
of them were only slightly late; per-partition watermarks cut that second
number to 23. The halfway checkpoint file was 338 KB. A burst of 250
events into a capacity-100 buffer got 100 buffered and 150 turned away,
which is the behaviour I wanted: refusal you can see, not silent loss.

Partition load was lopsided, 33,249 events on the busiest partition
against about 10,600 on each of the other two that got used, because five
city keys hash unevenly into four buckets. Real systems have the same
problem with hot keys, so I left it visible rather than tuning the hash
until it looked tidy. It is still a model of the ideas, not a replacement
for Kafka or Flink.

`python3 processor.py` to run, `python3 -m unittest -q` for tests
(9 tests).
