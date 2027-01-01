"""Event-time stream processor: exactly-once dedup, watermarks, tumbling
windows, late-event dead-letter queue, checkpoint/restore and replay.

Semantics (modelled on Flink/Kafka Streams):
- Each event_id is applied at most once, even across replay/restore.
- Watermark = max event time seen - allowed lateness. A window is final
  once the watermark passes its end; later arrivals go to the DLQ.
- State checkpoints to JSON and restores without double counting.
"""
from __future__ import annotations
import json
from collections import defaultdict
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
    base = n // 2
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
    events = synthetic_stream()
    p = StreamProcessor()
    p.process_many(events[:len(events)//2])
    p = StreamProcessor.restore(p.checkpoint())        # crash + restore mid-stream
    p.process_many(events[len(events)//2:])
    p.process_many(events[:1000])                      # replay: all duplicates
    print("stats:", dict(p.stats))
    print("watermark:", p.watermark, "| windows:", len(p.windows),
          "| finalised:", len(p.finalised_windows()), "| DLQ:", len(p.dlq))
    oracle = batch_oracle(events)
    applied = sum(v["count"] for v in p.windows.values())
    print("applied in windows:", applied, "| oracle unique main-body:",
          sum(v[0] for v in oracle.values()),
          "| difference = on-time-oracle events that arrived late:",
          sum(v[0] for v in oracle.values()) - applied)
