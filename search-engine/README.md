# BM25 search engine

Search from scratch, standard library only. I build an inverted index that
remembers where each word appears in each document, then rank with BM25.

Storing positions is what makes phrase queries work. Without them, a
document with both words scattered anywhere looks the same as one with the
phrase. There are also metadata filters, a trie for autocomplete, and
NDCG scoring to grade the ranking.

On 800 documents I generated across four topics, the topic queries scored
NDCG@10 of 1.00. I do not trust that number much. My topics use mostly
different words, so ranking them is easy. It shows the maths runs, not
that it would survive real documents where topics overlap.

No spelling correction, no synonyms, index lives in memory. Those are the
next things I would add, in that order.

`python3 search.py` runs it, `python3 -m unittest -q` runs the tests.
