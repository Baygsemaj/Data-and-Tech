# Data and Tech

Projects by Prince-James Emenonye. These four are more software than
analysis: an order book, a stream processor, gradient boosting written
from scratch, and a search engine. I built them to understand how the
tools I use actually work underneath.

- [order-book-engine](order-book-engine/) - matching buy and sell orders by price, then time, with iceberg and stop orders and a book that saves to disk. 20,000 orders in, 21,578 trades out.
- [streaming-data-platform](streaming-data-platform/) - partitioned event processing with watermarks, a bounded buffer for backpressure, and checkpoint files.
- [gradient-boosting-platform](gradient-boosting-platform/) - my own GBDT in NumPy, exact and histogram split finding, categorical features, missing-value routing, calibration and drift checks.
- [search-engine](search-engine/) - BM25 ranking over an index I built myself, with spelling correction, synonyms and save/load. Mean NDCG@10 of 0.896 on a corpus where topics overlap.

Each folder has the code, tests, and a short write-up of what I found.

```bash
pip install -r requirements.txt
python3 order-book-engine/engine.py
python3 streaming-data-platform/processor.py
python3 gradient-boosting-platform/gbdt.py
python3 search-engine/search.py
```

My finance and data projects are in
[Business-data-project](https://github.com/Baygsemaj/Business-data-project).
