"""Gradient-boosted decision trees from scratch (logistic loss), with
early stopping, Platt calibration, PSI drift detection and a JSON model
registry (save/load with content hash). NumPy only; synthetic credit data.

Two split finders:
- exact: every threshold of every feature, O(n log n) per feature.
- hist: numeric features are binned once into at most max_bins quantile
  bins, then splits are scored from per-bin histograms, so the cost per
  node depends on the bin count instead of the row count.

Both handle categorical features (integer codes; categories are ordered
by mean residual and split contiguously, which is the optimal binary
partition for squared error) and missing values (NaN). For every
candidate split the missing rows are tried on both sides and routed to
whichever side gives lower SSE; that direction is stored on the node
and used again at predict time.
"""
from __future__ import annotations
import hashlib, json, time
import numpy as np

# ---------------------------------------------------------------- trees
class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value",
                 "missing_go_left", "categories")
    def __init__(self, value):
        self.feature = -1; self.threshold = 0.0
        self.left = self.right = None; self.value = value
        self.missing_go_left = True
        self.categories = None        # tuple of codes going left, or None

def _best_prefix_split(left_n, left_s, left_sq, total, missing, min_leaf, valid=None):
    """Score every prefix split, trying missing rows on both sides.

    left_* are prefix arrays over the non-missing rows; total and missing
    are (n, sum, sumsq) triples. Returns (sse, index, missing_go_left)
    for the best split, or None if no split satisfies min_leaf."""
    tn, ts, tsq = total
    mn, ms, msq = missing
    right_n, right_s, right_sq = tn - left_n, ts - left_s, tsq - left_sq
    def sse(n, s, sq):
        return np.where(n > 0, sq - np.where(n > 0, s ** 2 / np.maximum(n, 1), 0.0), np.inf)
    # Missing rows join the left side, or the right side.
    sse_ml = sse(left_n + mn, left_s + ms, left_sq + msq) + sse(right_n, right_s, right_sq)
    sse_mr = sse(left_n, left_s, left_sq) + sse(right_n + mn, right_s + ms, right_sq + msq)
    sse_ml = np.where((left_n + mn >= min_leaf) & (right_n >= min_leaf), sse_ml, np.inf)
    sse_mr = np.where((left_n >= min_leaf) & (right_n + mn >= min_leaf), sse_mr, np.inf)
    if valid is not None:
        sse_ml = np.where(valid, sse_ml, np.inf)
        sse_mr = np.where(valid, sse_mr, np.inf)
    go_left = sse_ml <= sse_mr
    best_sse = np.where(go_left, sse_ml, sse_mr)
    i = int(np.argmin(best_sse))
    if not np.isfinite(best_sse[i]): return None
    return float(best_sse[i]), i, bool(go_left[i])

def _stats(resid):
    return len(resid), float(resid.sum()), float((resid ** 2).sum())

def _exact_candidate(X, resid, f, is_cat, min_leaf):
    col = X[:, f]; miss = np.isnan(col)
    missing = _stats(resid[miss])
    if is_cat:
        codes, inv = np.unique(col[~miss], return_inverse=True)
        if len(codes) < 2: return None
        cnt = np.bincount(inv).astype(float)
        s = np.bincount(inv, weights=resid[~miss])
        sq = np.bincount(inv, weights=resid[~miss] ** 2)
        order = np.argsort(s / cnt)            # by mean residual
        cnt, s, sq, codes = cnt[order], s[order], sq[order], codes[order]
        found = _best_prefix_split(np.cumsum(cnt)[:-1], np.cumsum(s)[:-1],
                                   np.cumsum(sq)[:-1], _stats(resid[~miss]),
                                   missing, min_leaf)
        if found is None: return None
        sse, i, go_left = found
        return sse, 0.0, tuple(float(c) for c in codes[:i + 1]), go_left
    order = np.argsort(col[~miss]); xs, rs = col[~miss][order], resid[~miss][order]
    if len(xs) < 2: return None
    csum, csq = np.cumsum(rs), np.cumsum(rs ** 2)
    found = _best_prefix_split(np.arange(1, len(xs), dtype=float),
                               csum[:-1], csq[:-1], _stats(rs), missing, min_leaf,
                               valid=xs[:-1] < xs[1:])  # not inside equal values
    if found is None: return None
    sse, i, go_left = found
    return sse, float((xs[i] + xs[i + 1]) / 2), None, go_left

def _hist_candidate(B, resid, f, is_cat, min_leaf, edges, cat_codes):
    col = B[:, f]; miss = col < 0
    missing = _stats(resid[miss])
    n_bins = len(cat_codes) if is_cat else len(edges) + 1
    if n_bins < 2: return None
    bins = col[~miss]
    cnt = np.bincount(bins, minlength=n_bins).astype(float)
    s = np.bincount(bins, weights=resid[~miss], minlength=n_bins)
    sq = np.bincount(bins, weights=resid[~miss] ** 2, minlength=n_bins)
    if is_cat:
        present = cnt > 0
        if present.sum() < 2: return None
        order = np.argsort(np.where(present, s / np.maximum(cnt, 1), np.inf))
        order = order[present[order]]
        cnt, s, sq = cnt[order], s[order], sq[order]
        found = _best_prefix_split(np.cumsum(cnt)[:-1], np.cumsum(s)[:-1],
                                   np.cumsum(sq)[:-1], _stats(resid[~miss]),
                                   missing, min_leaf)
        if found is None: return None
        sse, i, go_left = found
        left_codes = tuple(float(cat_codes[j]) for j in order[:i + 1])
        return sse, 0.0, left_codes, go_left
    found = _best_prefix_split(np.cumsum(cnt)[:-1], np.cumsum(s)[:-1],
                               np.cumsum(sq)[:-1], _stats(resid[~miss]),
                               missing, min_leaf)
    if found is None: return None
    sse, i, go_left = found
    return sse, float(edges[i]), None, go_left   # left = bins up to i = x <= edge

def _fit_tree(X, B, resid, depth, cfg, rng):
    """X is the raw matrix, B the binned one (hist mode only). cfg holds
    max_depth, min_leaf, colsample, splitter, categorical set, bin edges
    and category codes per feature."""
    node = _Node(float(resid.mean()))
    if depth == cfg["max_depth"] or len(resid) < 2 * cfg["min_leaf"]: return node
    feats = rng.choice(X.shape[1], size=max(1, int(cfg["colsample"] * X.shape[1])),
                       replace=False)
    best = None                                # (sse, f, threshold, cats, go_left)
    for f in feats:
        is_cat = int(f) in cfg["categorical"]
        if cfg["splitter"] == "hist":
            cand = _hist_candidate(B, resid, int(f), is_cat, cfg["min_leaf"],
                                   cfg["bin_edges"][f], cfg["cat_codes"][f])
        else:
            cand = _exact_candidate(X, resid, int(f), is_cat, cfg["min_leaf"])
        if cand is not None and (best is None or cand[0] < best[0]):
            best = (cand[0], int(f), cand[1], cand[2], cand[3])
    if best is None: return node
    _, f, thr, cats, go_left = best
    col = X[:, f]; miss = np.isnan(col)
    if cats is not None:
        mask = np.isin(col, np.array(cats))
    else:
        mask = col <= thr
    mask = np.where(miss, go_left, mask)
    if mask.sum() < cfg["min_leaf"] or (~mask).sum() < cfg["min_leaf"]: return node
    node.feature, node.threshold = f, thr
    node.categories, node.missing_go_left = cats, go_left
    node.left = _fit_tree(X[mask], None if B is None else B[mask],
                          resid[mask], depth + 1, cfg, rng)
    node.right = _fit_tree(X[~mask], None if B is None else B[~mask],
                           resid[~mask], depth + 1, cfg, rng)
    return node

def _tree_predict(node, X, out, idx):
    if node.feature < 0:
        out[idx] = node.value; return
    col = X[idx, node.feature]
    if node.categories is not None:
        mask = np.isin(col, np.array(node.categories))
    else:
        mask = col <= node.threshold
    mask = np.where(np.isnan(col), node.missing_go_left, mask)
    _tree_predict(node.left, X, out, idx[mask])
    _tree_predict(node.right, X, out, idx[~mask])

def _node_to_dict(node):
    if node.feature < 0: return {"value": node.value}
    return {"feature": node.feature, "threshold": node.threshold,
            "missing_go_left": node.missing_go_left,
            "categories": list(node.categories) if node.categories else None,
            "left": _node_to_dict(node.left), "right": _node_to_dict(node.right)}
def _node_from_dict(d):
    node = _Node(d.get("value", 0.0))
    if "feature" in d:
        node.feature, node.threshold = d["feature"], d["threshold"]
        node.missing_go_left = d.get("missing_go_left", True)
        cats = d.get("categories")
        node.categories = tuple(cats) if cats else None
        node.left, node.right = _node_from_dict(d["left"]), _node_from_dict(d["right"])
    return node

# ---------------------------------------------------------------- model
def _sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -30, 30)))
def logloss(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
def auc(y, p):
    order = np.argsort(p); ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p)+1)
    pos, neg = y == 1, y == 0
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))

class GBDT:
    def __init__(self, n_estimators=400, learning_rate=0.10, max_depth=3,
                 min_leaf=20, subsample=0.8, colsample=0.8, seed=0,
                 splitter="exact", max_bins=64, categorical_features=()):
        if splitter not in ("exact", "hist"): raise ValueError("splitter")
        self.__dict__.update(locals()); del self.self
        self.categorical_features = tuple(categorical_features)
        self.trees, self.init, self.platt = [], 0.0, None
        self.bin_edges, self.cat_codes = [], []

    def _prepare_bins(self, X):
        """Quantile bin edges for numeric features, code lists for
        categorical ones, plus the binned matrix (-1 = missing)."""
        self.bin_edges, self.cat_codes = [], []
        B = np.full(X.shape, -1, dtype=np.int32)
        for f in range(X.shape[1]):
            col = X[:, f]; present = ~np.isnan(col)
            if f in self.categorical_features:
                codes = np.unique(col[present])
                self.cat_codes.append([float(c) for c in codes])
                self.bin_edges.append([])
                lookup = {c: i for i, c in enumerate(codes)}
                B[present, f] = [lookup[v] for v in col[present]]
            else:
                qs = np.quantile(col[present],
                                 np.linspace(0, 1, self.max_bins + 1)[1:-1])
                edges = np.unique(qs)
                self.bin_edges.append([float(e) for e in edges])
                self.cat_codes.append([])
                B[present, f] = np.searchsorted(edges, col[present], side="left")
        return B

    def fit(self, X, y, X_val=None, y_val=None, patience=40):
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
        B = self._prepare_bins(X) if self.splitter == "hist" else None
        if self.splitter != "hist":
            self.bin_edges = [[] for _ in range(X.shape[1])]
            self.cat_codes = [[] for _ in range(X.shape[1])]
        cfg = {"max_depth": self.max_depth, "min_leaf": self.min_leaf,
               "colsample": self.colsample, "splitter": self.splitter,
               "categorical": set(self.categorical_features),
               "bin_edges": self.bin_edges, "cat_codes": self.cat_codes}
        rng = np.random.default_rng(self.seed)
        p0 = np.clip(y.mean(), 1e-6, 1 - 1e-6); self.init = float(np.log(p0 / (1 - p0)))
        F = np.full(len(y), self.init)
        F_val = np.full(len(y_val), self.init) if X_val is not None else None
        best_loss, best_iter, bad = np.inf, 0, 0
        for it in range(self.n_estimators):
            resid = y - _sigmoid(F)
            idx = rng.choice(len(y), size=int(self.subsample * len(y)), replace=False)
            tree = _fit_tree(X[idx], None if B is None else B[idx],
                             resid[idx], 0, cfg, rng)
            step = np.zeros(len(y)); _tree_predict(tree, X, step, np.arange(len(y)))
            # Newton leaf scaling is approximated by shrinkage; resid is gradient
            F += self.learning_rate * step; self.trees.append(tree)
            if X_val is not None:
                s = np.zeros(len(y_val)); _tree_predict(tree, X_val, s, np.arange(len(y_val)))
                F_val += self.learning_rate * s
                loss = logloss(y_val, _sigmoid(F_val))
                if loss < best_loss - 1e-5: best_loss, best_iter, bad = loss, it, 0
                else:
                    bad += 1
                    if bad >= patience: break
        if X_val is not None:
            self.trees = self.trees[:best_iter + 1]; self.best_iter = best_iter
        return self
    def raw(self, X):
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.init)
        for tree in self.trees:
            step = np.zeros(len(X)); _tree_predict(tree, X, step, np.arange(len(X)))
            F += self.learning_rate * step
        return F
    def predict_proba(self, X):
        z = self.raw(X)
        if self.platt: z = self.platt[0] * z + self.platt[1]
        return _sigmoid(z)
    def calibrate(self, X, y):
        """Platt scaling by Newton iterations on held-out data."""
        z, a, b = self.raw(X), 1.0, 0.0
        for _ in range(50):
            p = _sigmoid(a * z + b); g = np.array([np.sum((p - y) * z), np.sum(p - y)])
            w = p * (1 - p)
            H = np.array([[np.sum(w * z * z), np.sum(w * z)], [np.sum(w * z), np.sum(w)]])
            step = np.linalg.solve(H + 1e-6 * np.eye(2), g); a -= step[0]; b -= step[1]
            if np.abs(step).max() < 1e-8: break
        self.platt = (float(a), float(b)); return self
    def save(self, path):
        payload = {"init": self.init, "learning_rate": self.learning_rate,
                   "platt": self.platt, "splitter": self.splitter,
                   "max_bins": self.max_bins,
                   "categorical_features": list(self.categorical_features),
                   "bin_edges": self.bin_edges, "cat_codes": self.cat_codes,
                   "trees": [_node_to_dict(t) for t in self.trees]}
        blob = json.dumps(payload, sort_keys=True)
        payload["sha256"] = hashlib.sha256(blob.encode()).hexdigest()
        with open(path, "w") as f: json.dump(payload, f)
        return payload["sha256"]
    @classmethod
    def load(cls, path):
        with open(path) as f: payload = json.load(f)
        expect = payload.pop("sha256")
        actual = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        if actual != expect: raise ValueError("model file hash mismatch")
        m = cls(learning_rate=payload["learning_rate"],
                splitter=payload.get("splitter", "exact"),
                max_bins=payload.get("max_bins", 64),
                categorical_features=tuple(payload.get("categorical_features", ())))
        m.init, m.platt = payload["init"], payload["platt"]
        m.bin_edges = payload.get("bin_edges", [])
        m.cat_codes = payload.get("cat_codes", [])
        m.trees = [_node_from_dict(t) for t in payload["trees"]]
        return m

def psi(expected, actual, bins=10):
    """Population Stability Index: <0.1 stable, 0.1-0.25 watch, >0.25 drift."""
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1)); edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))

def make_credit(n=12000, seed=9, shift=0.0):
    rng = np.random.default_rng(seed)
    income = rng.lognormal(10.8 + shift, 0.45, n)
    debt_ratio = np.clip(rng.beta(2, 5, n) + shift * 0.1, 0, 1)
    utilisation = np.clip(rng.beta(2, 4, n) + shift * 0.15, 0, 1)
    tenure = rng.exponential(4, n); missed = rng.poisson(0.7 + shift, n)
    age = rng.normal(42, 12, n)
    X = np.column_stack([income, debt_ratio, utilisation, tenure, missed, age])
    logit = (-1.6 + 2.6 * utilisation + 1.8 * debt_ratio + 0.55 * missed
             - 0.12 * tenure - 0.35 * (np.log(income) - 10.8)
             + 1.4 * utilisation * debt_ratio)          # interaction GBDT can find
    y = (rng.random(n) < _sigmoid(logit)).astype(int)
    return X, y

def make_credit_rich(n=20000, seed=11):
    """Same credit story plus two categorical features (channel, region,
    columns 6 and 7, integer codes) that genuinely move the outcome, and
    missing values punched into income, utilisation, tenure and channel."""
    rng = np.random.default_rng(seed)
    income = rng.lognormal(10.8, 0.45, n)
    debt_ratio = np.clip(rng.beta(2, 5, n), 0, 1)
    utilisation = np.clip(rng.beta(2, 4, n), 0, 1)
    tenure = rng.exponential(4, n); missed = rng.poisson(0.7, n)
    age = rng.normal(42, 12, n)
    channel = rng.choice(4, n, p=[0.4, 0.3, 0.2, 0.1]).astype(float)
    region = rng.choice(5, n).astype(float)
    channel_effect = np.array([-0.7, -0.1, 0.45, 0.9])[channel.astype(int)]
    region_effect = np.array([-0.4, 0.0, 0.2, 0.5, -0.2])[region.astype(int)]
    logit = (-1.6 + 2.6 * utilisation + 1.8 * debt_ratio + 0.55 * missed
             - 0.12 * tenure - 0.35 * (np.log(income) - 10.8)
             + 1.4 * utilisation * debt_ratio
             + channel_effect + region_effect)
    y = (rng.random(n) < _sigmoid(logit)).astype(int)
    X = np.column_stack([income, debt_ratio, utilisation, tenure, missed,
                         age, channel, region])
    for col, rate in ((0, 0.08), (2, 0.10), (3, 0.05), (6, 0.05)):
        X[rng.random(n) < rate, col] = np.nan
    return X, y

def benchmark(n=30000, n_estimators=150):
    """Exact vs histogram on the rich data: same rows, same seed, same
    tree count, categorical features and missing values included."""
    X, y = make_credit_rich(n)
    rng = np.random.default_rng(0); perm = rng.permutation(len(y))
    tr, te = perm[:int(0.7 * n)], perm[int(0.7 * n):]
    out = {}
    for splitter in ("exact", "hist"):
        model = GBDT(n_estimators=n_estimators, splitter=splitter,
                     categorical_features=(6, 7))
        t0 = time.perf_counter()
        model.fit(X[tr], y[tr])
        seconds = time.perf_counter() - t0
        p = model.predict_proba(X[te])
        out[splitter] = {"seconds": seconds, "auc": auc(y[te], p),
                         "logloss": logloss(y[te], p),
                         "max_bins_used": max((len(e) + 1 for e in model.bin_edges),
                                              default=0)}
    return out

if __name__ == "__main__":
    X, y = make_credit()
    rng = np.random.default_rng(0); perm = rng.permutation(len(y))
    tr, va, te = perm[:7000], perm[7000:9500], perm[9500:]
    model = GBDT().fit(X[tr], y[tr], X[va], y[va])
    print(f"trees kept (early stopping): {len(model.trees)}")
    print(f"test AUC={auc(y[te], model.predict_proba(X[te])):.3f} "
          f"logloss={logloss(y[te], model.predict_proba(X[te])):.3f} "
          f"base-rate logloss={logloss(y[te], np.full(len(te), y[tr].mean())):.3f}")
    model.calibrate(X[va], y[va])
    print(f"after Platt calibration: logloss={logloss(y[te], model.predict_proba(X[te])):.3f}")
    X_drift, _ = make_credit(seed=21, shift=0.8)
    print(f"PSI utilisation same-distribution={psi(X[tr][:,2], X[te][:,2]):.3f} "
          f"shifted={psi(X[tr][:,2], X_drift[:,2]):.3f}")
    print("exact vs histogram, 30,000 rich rows (categorical + missing), 150 trees:")
    for splitter, r in benchmark().items():
        print(f"  {splitter:6s} {r['seconds']:6.2f}s  AUC={r['auc']:.3f}  "
              f"logloss={r['logloss']:.3f}")
