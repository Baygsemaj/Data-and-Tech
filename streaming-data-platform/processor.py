"""Event-time stream processor: exactly-once dedup, watermarks, tumbling
windows, late-event dead-letter queue, checkpoint/restore and replay.

Semantics (modelled on Flink/Kafka Streams):
- Each event_id is applied at most once, even across replay/restore.
- Watermark = max event time seen - allowed lateness. A window is final
  once the watermark passes its end; later arrivals go to the DLQ.
- Keys hash to partitions, each with its own watermark and state, so one
  busy key cannot make another partition's events late.
- Ingestion goes through a bounded buffer. When it is full, submit()
  says so instead of letting memory grow without limit (backpressure).
- State checkpoints to a file on disk (atomic rename) and restores
  without double counting, buffered-but-unprocessed events included.
"""
from __future__ import annotations
import json, os, zlib
from collections import defaultdict, deque
from dataclasses import dataclass

@dataclass(frozen=True)
class Event:
    event_id: str
    key: str
    event_time: int      # epoch seconds (synthetic)
    value: float
    def validate(self):
        if not self.event_id or not self.key: raise ValueError("id/key required")
        if self.event_time < 0: raise ValueError("event_time")
        return self

def _write_atomic(path, text):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

class StreamProcessor:
    def __init__(self, window_seconds=60, allowed_lateness=30):
        self.window = window_seconds
        self.lateness = allowed_lateness
        self.seen: set[str] = set()
        self.windows: dict[tuple[str, int], dict] = {}
        self.dlq: list[dict] = []
        self.max_seen = -1
        self.stats = defaultdict(int)

    @property
    def watermark(self):
        return self.max_seen - self.lateness

    def _window_start(self, t): return (t // self.window) * self.window

    def process(self, event: Event) -> str:
        """Returns 'applied' | 'duplicate' | 'late' | 'invalid'."""
        try: event.validate()
        except ValueError as e:
            self.stats["invalid"] += 1
            self.dlq.append({"event": event.__dict__, "reason": f"invalid: {e}"})
            return "invalid"
        if event.event_id in self.seen:
            self.stats["duplicate"] += 1; return "duplicate"
        self.seen.add(event.event_id)
        start = self._window_start(event.event_time)
        if start + self.window <= self.watermark:
            self.stats["late"] += 1
            self.dlq.append({"event": event.__dict__, "reason": "late",
                             "watermark": self.watermark})
            return "late"
        agg = self.windows.setdefault((event.key, start),
                                     {"count": 0, "sum": 0.0, "min": None, "max": None})
        agg["count"] += 1; agg["sum"] += event.value
        agg["min"] = event.value if agg["min"] is None else min(agg["min"], event.value)
        agg["max"] = event.value if agg["max"] is None else max(agg["max"], event.value)
        self.max_seen = max(self.max_seen, event.event_time)
        self.stats["applied"] += 1
        return "applied"

    def process_many(self, events):
        return [self.process(e) for e in events]

    def finalised_windows(self):
        return {k: v for k, v in self.windows.items()
                if k[1] + self.window <= self.watermark}

    def checkpoint(self) -> str:
        return json.dumps({
            "window": self.window, "lateness": self.lateness,
            "seen": sorted(self.seen), "max_seen": self.max_seen,
            "windows": {f"{k}|{s}": v for (k, s), v in self.windows.items()},
            "dlq": self.dlq, "stats": dict(self.stats)})

    @classmethod
    def restore(cls, blob: str) -> "StreamProcessor":
        d = json.loads(blob)
        p = cls(d["window"], d["lateness"])
        p.seen = set(d["seen"]); p.max_seen = d["max_seen"]; p.dlq = d["dlq"]
        p.stats = defaultdict(int, d["stats"])
        p.windows = {(k.rsplit("|", 1)[0], int(k.rsplit("|", 1)[1])): v
                     for k, v in d["windows"].items()}
        return p

    def checkpoint_to_file(self, path):
        """Disk-backed state: survive a process restart, not just a crash
        of the object. Atomic rename, so the file is never half-written."""
        _write_atomic(path, self.checkpoint())
        return path

    @classmethod
    def restore_from_file(cls, path) -> "StreamProcessor":
        with open(path) as f: return cls.restore(f.read())

class BoundedBuffer:
    """Fixed-capacity ingestion buffer. offer() returns False when full
    rather than queueing forever; the caller decides whether to retry,
    shed load, or slow the producer down. That refusal is the
    backpressure signal."""
    def __init__(self, capacity=1000):
        if capacity <= 0: raise ValueError("capacity")
        self.capacity = capacity
        self._queue = deque()
        self.rejected = 0
        self.high_water = 0
    def offer(self, event) -> bool:
        if len(self._queue) >= self.capacity:
            self.rejected += 1; return False
        self._queue.append(event)
        self.high_water = max(self.high_water, len(self._queue))
        return True
    def drain(self, max_n=None):
        out = []
        while self._queue and (max_n is None or len(out) < max_n):
            out.append(self._queue.popleft())
        return out
    def __len__(self): return len(self._queue)
    @property
    def full(self): return len(self._queue) >= self.capacity

class PartitionedProcessor:
    """Keys are hash-routed to partitions; each partition is an
    independent StreamProcessor with its own watermark, dedup set and
    windows. The same key always lands on the same partition, so
    per-key ordering and dedup still hold. Ingestion is through a
    BoundedBuffer: submit() buffers, drain() does the processing."""
    def __init__(self, n_partitions=4, buffer_capacity=1000,
                 window_seconds=60, allowed_lateness=30):
        if n_partitions <= 0: raise ValueError("n_partitions")
        self.partitions = [StreamProcessor(window_seconds, allowed_lateness)
                           for _ in range(n_partitions)]
        self.buffer = BoundedBuffer(buffer_capacity)
        self.routed = defaultdict(int)   # partition -> events processed

    def partition_for(self, key: str) -> int:
        # crc32, not hash(): stable across processes, so a restored
        # checkpoint routes keys the same way the crashed one did.
        return zlib.crc32(key.encode()) % len(self.partitions)

    def submit(self, event: Event) -> str:
        """'buffered' if accepted, 'rejected_full' if the buffer is full
        and the producer needs to slow down or retry."""
        return "buffered" if self.buffer.offer(event) else "rejected_full"

    def drain(self, max_n=None):
        results = []
        for event in self.buffer.drain(max_n):
            p = self.partition_for(event.key)
            self.routed[p] += 1
            results.append(self.partitions[p].process(event))
        return results

    def process(self, event: Event) -> str:
        """Submit and drain immediately; bypasses backpressure."""
        p = self.partition_for(event.key)
        self.routed[p] += 1
        return self.partitions[p].process(event)

    @property
    def watermark(self):
        """Global watermark: the slowest partition that has seen data.
        A window is only final everywhere once every partition passes it."""
        active = [p.watermark for p in self.partitions if p.max_seen >= 0]
        return min(active) if active else -1 - self.partitions[0].lateness

    @property
    def windows(self):
        merged = {}
        for p in self.partitions: merged.update(p.windows)
        return merged

    @property
    def dlq(self):
        return [entry for p in self.partitions for entry in p.dlq]

    @property
    def stats(self):
        total = defaultdict(int)
        for p in self.partitions:
            for k, v in p.stats.items(): total[k] += v
        total["rejected_full"] = self.buffer.rejected
        return total

    def finalised_windows(self):
        out = {}
        for p in self.partitions: out.update(p.finalised_windows())
        return out

    def checkpoint(self) -> str:
        return json.dumps({
            "partitions": [json.loads(p.checkpoint()) for p in self.partitions],
            "buffer_capacity": self.buffer.capacity,
            "buffered": [e.__dict__ for e in self.buffer._queue],
            "buffer_rejected": self.buffer.rejected,
            "buffer_high_water": self.buffer.high_water,
            "routed": {str(k): v for k, v in self.routed.items()}})

    @classmethod
    def restore(cls, blob: str) -> "PartitionedProcessor":
        d = json.loads(blob)
        first = d["partitions"][0]
        pp = cls(len(d["partitions"]), d["buffer_capacity"],
                 first["window"], first["lateness"])
        pp.partitions = [StreamProcessor.restore(json.dumps(p))
                         for p in d["partitions"]]
        for e in d["buffered"]: pp.buffer.offer(Event(**e))
        pp.buffer.rejected = d["buffer_rejected"]
        pp.buffer.high_water = d["buffer_high_water"]
        pp.routed = defaultdict(int, {int(k): v for k, v in d["routed"].items()})
        return pp

    def checkpoint_to_file(self, path):
        _write_atomic(path, self.checkpoint())
        return path

    @classmethod
    def restore_from_file(cls, path) -> "PartitionedProcessor":
        with open(path) as f: return cls.restore(f.read())

def synthetic_stream(n=50000, seed=4, dup_rate=0.05, late_rate=0.02):
    """Out-of-order stream with duplicates and deliberately late events."""
    import numpy as np
    rng = np.random.default_rng(seed)
    keys = ["saskatoon", "regina", "winnipeg", "calgary", "edmonton"]
    events = []
    for i in range(n):
        t = int(i * 0.5 + rng.normal(0, 8))           # jitter => out of order
        events.append(Event(f"e{i}", keys[rng.integers(len(keys))],
                            max(t, 0), round(float(rng.lognormal(3, 0.5)), 2)))
    events += [events[i] for i in rng.integers(0, n, int(n * dup_rate))]  # duplicates
    events += [Event(f"late{i}", "saskatoon", 10, 99.0)
               for i in range(int(n * late_rate))]    # arrive after watermark
    rng.shuffle(events[:n])                            # shuffle main body only
    return events

def batch_oracle(events, window=60):
    """Ground truth over unique, non-late-by-construction main-body events."""
    seen, agg = set(), defaultdict(lambda: [0, 0.0])
    for e in events:
        if e.event_id in seen or e.event_id.startswith("late"): continue
        seen.add(e.event_id)
        a = agg[(e.key, (e.event_time // window) * window)]
        a[0] += 1; a[1] += e.value
    return agg

if __name__ == "__main__":
    import tempfile
    events = synthetic_stream()
    pp = PartitionedProcessor(n_partitions=4, buffer_capacity=2000)
    # Feed through the bounded buffer in chunks, draining as we go.
    # Halfway through, checkpoint to disk and restore from the file,
    # the way a restarted process would.
    half = len(events) // 2
    for i, event in enumerate(events):
        while pp.submit(event) == "rejected_full":
            pp.drain(500)                    # producer waits, then retries
        if len(pp.buffer) >= 1500: pp.drain(1000)
        if i == half:
            pp.drain()
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "checkpoint.json")
                pp.checkpoint_to_file(path)
                size_kb = os.path.getsize(path) // 1024
                pp = PartitionedProcessor.restore_from_file(path)
            print(f"checkpoint file at halfway: {size_kb} KB, restored from disk")
    pp.drain()
    for event in events[:1000]: pp.process(event)   # replay: all duplicates
    print("stats:", dict(pp.stats))
    print("events per partition:", dict(sorted(pp.routed.items())))
    print("buffer high water:", pp.buffer.high_water,
          "| rejected while feeding:", pp.buffer.rejected)
    print("global watermark:", pp.watermark, "| windows:", len(pp.windows),
          "| finalised:", len(pp.finalised_windows()), "| DLQ:", len(pp.dlq))
    oracle = batch_oracle(events)
    applied = sum(v["count"] for v in pp.windows.values())
    print("applied in windows:", applied, "| oracle unique main-body:",
          sum(v[0] for v in oracle.values()),
          "| difference = on-time-oracle events that arrived late:",
          sum(v[0] for v in oracle.values()) - applied)
    # Backpressure on its own: a burst bigger than the buffer.
    burst = PartitionedProcessor(n_partitions=2, buffer_capacity=100)
    accepted = sum(burst.submit(Event(f"b{i}", "saskatoon", i, 1.0)) == "buffered"
                   for i in range(250))
    print(f"burst of 250 into capacity-100 buffer: {accepted} buffered, "
          f"{burst.buffer.rejected} rejected_full, high water {burst.buffer.high_water}")
