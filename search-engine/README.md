# BM25 search engine

Search from scratch, standard library only. I build an inverted index that
remembers where each word appears in each document, then rank with BM25.
Storing positions is what makes phrase queries work: without them, a
document with both words scattered anywhere looks the same as one with the
phrase. Metadata filters and a trie for autocomplete round it out.

Queries get some help now. A word the index has never seen is checked
against the vocabulary by edit distance, so "portfoilo optoin" is
corrected to "portfolio option" before searching. Synonyms expand at half
weight, which means "stock" finds the 192 documents that say "equity"
instead of returning nothing, while a document that actually says "stock"
still outranks one matched only through the synonym. The index saves to a
JSON file (420 KB for this corpus) and loads back with postings,
positions, metadata and doc lengths intact; the finance ranking after a
reload is identical, and there is a test pinning that down.

The corpus got messier on purpose. Each of the 800 documents mixes 12
words of a primary topic, 9 of a secondary topic and 7 shared words, and
the topics themselves share vocabulary like market, model and season.
Relevance is graded: 2 for primary, 1 for a secondary mix-in. Mean
NDCG@10 across the four topic queries is 0.896, from 0.822 on finance to
0.953 on sport, with precision@10 between 0.70 and 0.90. That feels like
an honest number. The earlier version of this corpus scored a flat 1.00
because the topics barely touched, and I did not trust it.

`python3 search.py` runs it, `python3 -m unittest -q` runs the tests
(5 tests).
