"""BM25 search engine from scratch: inverted index with positions, phrase
queries, metadata filters, trie autocomplete, spelling correction,
synonym expansion, index save/load and NDCG evaluation. Synthetic corpus
across finance / data / sport / cooking topics, deliberately messy:
topics share vocabulary and every document mixes a primary topic with a
secondary one, so relevance is graded and NDCG has room to be imperfect.
"""
from __future__ import annotations
import json, math, os, re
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

# Synonym groups, stored in stemmed form so they line up with the index.
_SYNONYM_GROUPS = [
    ["stock", "equity", "shares"],
    ["buy", "purchase"],
    ["cheap", "inexpensive", "affordable"],
    ["fast", "quick", "rapid"],
    ["car", "automobile"],
    ["job", "work", "career"],
    ["goal", "score"],
    ["recipe", "cookbook"],
    ["price", "pricing", "cost"],
    ["big", "large"],
]
SYNONYMS = {}
for _group in _SYNONYM_GROUPS:
    _stemmed = [tokenize(w)[0] for w in _group]
    for _w in _stemmed:
        SYNONYMS.setdefault(_w, set()).update(x for x in _stemmed if x != _w)

def edit_distance(a, b):
    """Levenshtein distance, plain dynamic programming."""
    if abs(len(a) - len(b)) > 2: return 3   # caller only cares up to 2
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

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

    def correct(self, term):
        """Nearest vocabulary term within edit distance 2 (1 for short
        words), preferring common terms when distances tie. Returns the
        term unchanged if it is already known or nothing is close."""
        if term in self.postings: return term
        limit = 1 if len(term) <= 4 else 2
        best = None
        for candidate in self.postings:
            if abs(len(candidate) - len(term)) > limit: continue
            dist = edit_distance(term, candidate)
            if dist > limit: continue
            key = (dist, -len(self.postings[candidate]), candidate)
            if best is None or key < best[0]: best = (key, candidate)
        return best[1] if best else term

    def correct_query(self, query):
        return " ".join(self.correct(t) for t in tokenize(query))

    def _query_terms(self, query, correct_spelling, expand_synonyms):
        """Weighted query terms: typed terms count 1.0, synonyms 0.5."""
        weights = {}
        for term in tokenize(query):
            if correct_spelling: term = self.correct(term)
            weights[term] = max(weights.get(term, 0.0), 1.0)
            if expand_synonyms:
                for synonym in SYNONYMS.get(term, ()):
                    weights[synonym] = max(weights.get(synonym, 0.0), 0.5)
        return weights

    def search(self, query, top_k=10, filters=None,
               correct_spelling=True, expand_synonyms=True):
        scores = Counter()
        for term, weight in self._query_terms(query, correct_spelling,
                                              expand_synonyms).items():
            idf = self._idf(term)
            for doc_id, positions in self.postings.get(term, {}).items():
                if filters and any(self.meta[doc_id].get(k) != v for k, v in filters.items()):
                    continue
                tf = len(positions); dl = self.doc_len[doc_id]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avg_len)
                scores[doc_id] += weight * idf * tf * (self.k1 + 1) / denom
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

    # -- persistence -------------------------------------------------------
    def save(self, path):
        """Save docs, metadata, postings with positions and doc lengths
        as JSON. Atomic rename, so the file is never half-written."""
        payload = {
            "k1": self.k1, "b": self.b,
            "docs": [[doc_id, text, self.meta[doc_id]]
                     for doc_id, text in self.docs.items()],
            "doc_len": [[doc_id, n] for doc_id, n in self.doc_len.items()],
            "postings": {term: [[doc_id, positions]
                                for doc_id, positions in docs.items()]
                         for term, docs in self.postings.items()}}
        tmp = f"{path}.tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path) -> "SearchEngine":
        with open(path) as f: payload = json.load(f)
        engine = cls(payload["k1"], payload["b"])
        for doc_id, text, meta in payload["docs"]:
            engine.docs[doc_id] = text; engine.meta[doc_id] = meta
        engine.doc_len = {doc_id: n for doc_id, n in payload["doc_len"]}
        engine.postings = defaultdict(dict, {
            term: {doc_id: positions for doc_id, positions in docs}
            for term, docs in payload["postings"].items()})
        for term in engine.postings: engine.trie.insert(term)
        return engine

def ndcg(ranked_ids, relevance, k=10):
    dcg = sum(relevance.get(d, 0) / math.log2(i + 2)
              for i, d in enumerate(ranked_ids[:k]))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else 0.0

def graded_relevance(engine, topic):
    """2 for a primary-topic document, 1 if the topic is its secondary
    mix-in, 0 otherwise."""
    relevance = {}
    for doc_id, meta in engine.meta.items():
        if meta.get("topic") == topic: relevance[doc_id] = 2
        elif meta.get("secondary") == topic: relevance[doc_id] = 1
        else: relevance[doc_id] = 0
    return relevance

TOPICS = {
 "finance": "portfolio risk return option pricing volatility bond yield equity market capital hedging derivative model forecast".split(),
 "data":    "python pandas pipeline database query dashboard model regression dataset feature training market forecast risk".split(),
 "sport":   "goal match league striker defence penalty season coach tournament victory fans market".split(),
 "cooking": "recipe oven garlic sauce simmer flavour ingredient baking pan seasoning taste season market".split(),
}
# Words every topic uses. They carry almost no signal, which is the point:
# real documents are full of them.
SHARED = "report growth performance review weekly local quality price season market model risk".split()

def make_corpus(n=800, seed=6):
    """Each document is 12 words of its primary topic, 9 of a secondary
    topic and 7 shared words, shuffled. Topics also share vocabulary
    directly (market, model, season turn up in several), so a finance
    query can honestly rank a data document with a finance mix-in above
    a weak finance document."""
    import numpy as np
    rng = np.random.default_rng(seed); topics = list(TOPICS)
    docs = []
    for i in range(n):
        topic = topics[i % len(topics)]
        secondary = topics[rng.integers(len(topics))]
        while secondary == topic:
            secondary = topics[rng.integers(len(topics))]
        words = list(rng.choice(TOPICS[topic], size=12, replace=True))
        words += list(rng.choice(TOPICS[secondary], size=9, replace=True))
        words += list(rng.choice(SHARED, size=7, replace=True))
        rng.shuffle(words)
        docs.append((i, " ".join(words),
                     {"topic": topic, "secondary": secondary}))
    return docs

if __name__ == "__main__":
    import tempfile
    engine = SearchEngine()
    for doc_id, text, meta in make_corpus(): engine.add(doc_id, text, meta)
    queries = {"finance": "option pricing volatility hedging",
               "data": "python pipeline database query",
               "sport": "goal league striker penalty",
               "cooking": "recipe garlic sauce oven"}
    scores = []
    for topic, q in queries.items():
        ranked = [d for d, _ in engine.search(q, top_k=10)]
        relevance = graded_relevance(engine, topic)
        top_topics = [engine.meta[d]["topic"] for d in ranked]
        score = ndcg(ranked, relevance); scores.append(score)
        print(f"{topic:8s} NDCG@10={score:.3f} "
              f"precision@10={top_topics.count(topic)/10:.2f}")
    print(f"mean NDCG@10={sum(scores)/len(scores):.3f}")
    print("autocomplete 'por':", engine.autocomplete("por"))
    print("filtered finance-only hits:",
          len(engine.search("market risk", filters={"topic": "finance"})))
    typo = "portfoilo optoin"
    print(f"spelling: {typo!r} corrected to {engine.correct_query(typo)!r}, "
          f"top hit topic {engine.meta[engine.search(typo)[0][0]]['topic']}")
    stock_hits = engine.search("stock", top_k=len(engine.docs))
    plain_hits = engine.search("stock", top_k=len(engine.docs),
                               expand_synonyms=False)
    print(f"synonyms: 'stock' finds {len(stock_hits)} hits with "
          f"expansion (stock -> equity), {len(plain_hits)} without")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "index.json")
        engine.save(path)
        loaded = SearchEngine.load(path)
        same = loaded.search(queries["finance"]) == engine.search(queries["finance"])
        print(f"index saved ({os.path.getsize(path)//1024} KB) and reloaded; "
              f"finance ranking identical: {same}")
