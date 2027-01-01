"""BM25 search engine from scratch: inverted index with positions, phrase
queries, metadata filters, trie autocomplete and NDCG evaluation.
Synthetic corpus across finance / data / sport / cooking topics.
"""
from __future__ import annotations
import math, re
from collections import Counter, defaultdict

STOP = set("the a an and or of to in is for on with as by at from".split())
def tokenize(text):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for t in toks:
        if t in STOP: continue
        for suf in ("ing", "edly", "ed", "es", "s"):     # light stemming
            if t.endswith(suf) and len(t) - len(suf) >= 3:
                t = t[:-len(suf)]; break
        out.append(t)
    return out

class Trie:
    def __init__(self): self.root = {}
    def insert(self, word):
        node = self.root
        for ch in word: node = node.setdefault(ch, {})
        node["$"] = True
    def complete(self, prefix, limit=5):
        node = self.root
        for ch in prefix:
            if ch not in node: return []
            node = node[ch]
        out, stack = [], [(node, prefix)]
        while stack and len(out) < limit:
            node, word = stack.pop()
            if "$" in node: out.append(word)
            for ch in sorted(node, reverse=True):
                if ch != "$": stack.append((node[ch], word + ch))
        return sorted(out)[:limit]

class SearchEngine:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs, self.meta = {}, {}
        self.postings = defaultdict(dict)   # term -> doc_id -> [positions]
        self.doc_len = {}
        self.trie = Trie()
    def add(self, doc_id, text, meta=None):
        toks = tokenize(text)
        self.docs[doc_id] = text; self.meta[doc_id] = meta or {}
        self.doc_len[doc_id] = len(toks)
        for pos, tok in enumerate(toks):
            self.postings[tok].setdefault(doc_id, []).append(pos)
            self.trie.insert(tok)
    @property
    def avg_len(self):
        return sum(self.doc_len.values()) / max(len(self.doc_len), 1)
    def _idf(self, term):
        df = len(self.postings.get(term, {})); n = len(self.docs)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))
    def search(self, query, top_k=10, filters=None):
        terms = tokenize(query); scores = Counter()
        for term in terms:
            idf = self._idf(term)
            for doc_id, positions in self.postings.get(term, {}).items():
                if filters and any(self.meta[doc_id].get(k) != v for k, v in filters.items()):
                    continue
                tf = len(positions); dl = self.doc_len[doc_id]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avg_len)
                scores[doc_id] += idf * tf * (self.k1 + 1) / denom
        return scores.most_common(top_k)
    def phrase_search(self, phrase):
        terms = tokenize(phrase)
        if not terms: return []
        candidates = set(self.postings.get(terms[0], {}))
        for t in terms[1:]: candidates &= set(self.postings.get(t, {}))
        hits = []
        for doc_id in candidates:
            starts = self.postings[terms[0]][doc_id]
            pos_sets = [set(self.postings[t][doc_id]) for t in terms]
            if any(all(s + i in pos_sets[i] for i in range(len(terms))) for s in starts):
                hits.append(doc_id)
        return sorted(hits)
    def autocomplete(self, prefix, limit=5):
        return self.trie.complete(prefix.lower(), limit)

def ndcg(ranked_ids, relevance, k=10):
    dcg = sum(relevance.get(d, 0) / math.log2(i + 2)
              for i, d in enumerate(ranked_ids[:k]))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else 0.0

TOPICS = {
 "finance": "portfolio risk return option pricing volatility bond yield equity market capital hedging derivative".split(),
 "data":    "python pandas pipeline database query dashboard model regression dataset feature training".split(),
 "sport":   "goal match league striker defence penalty season coach tournament victory fans".split(),
 "cooking": "recipe oven garlic sauce simmer flavour ingredient baking pan seasoning taste".split(),
}
def make_corpus(n=800, seed=6):
    import numpy as np
    rng = np.random.default_rng(seed); topics = list(TOPICS)
    docs = []
    for i in range(n):
        topic = topics[i % len(topics)]
        words = list(rng.choice(TOPICS[topic], size=18, replace=True))
        other = topics[rng.integers(len(topics))]
        words += list(rng.choice(TOPICS[other], size=10, replace=True))
        rng.shuffle(words)
        docs.append((i, " ".join(words), {"topic": topic}))
    return docs

if __name__ == "__main__":
    engine = SearchEngine()
    for doc_id, text, meta in make_corpus(): engine.add(doc_id, text, meta)
    queries = {"finance": "option pricing volatility hedging",
               "data": "python pipeline database query",
               "sport": "goal league striker penalty",
               "cooking": "recipe garlic sauce oven"}
    for topic, q in queries.items():
        ranked = [d for d, _ in engine.search(q, top_k=10)]
        relevance = {d: (2 if engine.meta[d]["topic"] == topic else 0)
                     for d in engine.docs}
        top_topics = [engine.meta[d]["topic"] for d in ranked]
        print(f"{topic:8s} NDCG@10={ndcg(ranked, relevance):.3f} "
              f"precision@10={top_topics.count(topic)/10:.2f}")
    print("autocomplete 'por':", engine.autocomplete("por"))
    print("filtered finance-only hits:",
          len(engine.search("market risk", filters={"topic": "finance"})))
