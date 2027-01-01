# Data and Tech

Heavy, from-scratch portfolio projects by **Prince-James Emenonye** — systems and
ML built to production semantics (correctness invariants, failure handling,
evaluation), not notebook demos. All data is synthetic; no coursework.

| Project | What it is | Headline verified result |
|---|---|---|
| [order-book-engine](order-book-engine/) | Price–time priority matching engine: limit/market, partial fills, cancels, depth, VWAP/imbalance | 20,000 orders, 18,747 trades, ~49k orders/sec locally, invariants checked |
| [streaming-data-platform](streaming-data-platform/) | Event-time stream processor: exactly-once dedup, watermarks, tumbling windows, DLQ, checkpoint/restore, replay | 55,500 events: 49,947 applied, 3,500 duplicates rejected, 1,053 late to DLQ |
| [gradient-boosting-platform](gradient-boosting-platform/) | GBDT from scratch: exact split search, early stopping, Platt calibration, PSI drift, hashed model registry | Test AUC 0.731, logloss 0.606 vs 0.692 base rate; PSI 0.008 stable / 0.956 shifted |
| [search-engine](search-engine/) | BM25 inverted index: positions, phrase queries, filters, trie autocomplete, NDCG evaluation | NDCG@10 = 1.00 on synthetic topic queries (separable corpus — see limitations) |

## Run
```bash
pip install -r requirements.txt
python3 order-book-engine/engine.py
python3 streaming-data-platform/processor.py
python3 gradient-boosting-platform/gbdt.py
python3 search-engine/search.py
# tests (stdlib unittest, per project)
cd order-book-engine && python3 -m unittest -q
```

Companion portfolio (12 finance/data projects):
https://github.com/Baygsemaj/Business-data-project
