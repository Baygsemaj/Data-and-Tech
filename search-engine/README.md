# BM25 Search Engine

Information-retrieval engine from scratch (stdlib only):

- **Inverted index with positions** (`term -> doc -> [positions]`), light
  stemming and stopword removal.
- **BM25 ranking** (k1=1.5, b=0.75) with Robertson IDF and length normalisation.
- **Phrase queries** verified against stored positions, not just term overlap.
- **Metadata filters** applied during scoring.
- **Trie autocomplete** over the indexed vocabulary.
- **NDCG@10 / precision@10 evaluation** against topic relevance judgments.

**Verified:** 800 synthetic documents across finance/data/sport/cooking with
cross-topic noise; four topic queries each score NDCG@10 = 1.00 and
precision@10 = 1.00. Phrase, filter and autocomplete behaviour is unit-tested
on hand-built cases where term overlap alone would give the wrong answer.

**Limitations (honest):** the synthetic corpus has largely disjoint topic
vocabularies, so perfect NDCG validates the ranking maths, not real-world
relevance. No spelling correction, synonyms, or learning-to-rank; index is
in-memory with no segment merging/compression (Lucene territory).

Run: `python3 search.py` · Tests: `python3 -m unittest -q`
