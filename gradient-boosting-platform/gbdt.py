"""Gradient-boosted decision trees from scratch (logistic loss), with
early stopping, Platt calibration, PSI drift detection and a JSON model
registry (save/load with content hash). NumPy only; synthetic credit data.
"""
from __future__ import annotations
import hashlib, json
import numpy as np

# ---------------------------------------------------------------- trees
class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value")
    def __init__(self, value):
        self.feature = -1; self.threshold = 0.0
        self.left = self.right = None; self.value = value

def _fit_tree(X, resid, depth, max_depth, min_leaf, rng, colsample):
    node = _Node(float(resid.mean()))
    if depth == max_depth or len(resid) < 2 * min_leaf: return node
    feats = rng.choice(X.shape[1], size=max(1, int(colsample * X.shape[1])),
                       replace=False)
    best = (np.inf, -1, 0.0)
    for f in feats:
        order = np.argsort(X[:, f]); xs, rs = X[order, f], resid[order]
        csum = np.cumsum(rs); csq = np.cumsum(rs ** 2); n = len(rs)
        # SSE for every split via prefix sums: O(n log n) per feature
        left_n = np.arange(1, n); right_n = n - left_n
        valid = (left_n >= min_leaf) & (right_n >= min_leaf) & (xs[:-1] < xs[1:])
        if not valid.any(): continue
        sse = (csq[:-1] - csum[:-1] ** 2 / left_n) + \
              ((csq[-1] - csq[:-1]) - (csum[-1] - csum[:-1]) ** 2 / right_n)
        sse = np.where(valid, sse, np.inf)
        i = int(np.argmin(sse))
        if sse[i] < best[0]: best = (float(sse[i]), int(f), float((xs[i] + xs[i+1]) / 2))
    if best[1] < 0: return node
    _, f, thr = best
    mask = X[:, f] <= thr
    if mask.sum() < min_leaf or (~mask).sum() < min_leaf: return node
    node.feature, node.threshold = f, thr
    node.left = _fit_tree(X[mask], resid[mask], depth+1, max_depth, min_leaf, rng, colsample)
    node.right = _fit_tree(X[~mask], resid[~mask], depth+1, max_depth, min_leaf, rng, colsample)
    return node

def _tree_predict(node, X, out, idx):
    if node.feature < 0:
        out[idx] = node.value; return
    mask = X[idx, node.feature] <= node.threshold
    _tree_predict(node.left, X, out, idx[mask])
    _tree_predict(node.right, X, out, idx[~mask])

def _node_to_dict(node):
    if node.feature < 0: return {"value": node.value}
    return {"feature": node.feature, "threshold": node.threshold,
            "left": _node_to_dict(node.left), "right": _node_to_dict(node.right)}
def _node_from_dict(d):
    node = _Node(d.get("value", 0.0))
    if "feature" in d:
        node.feature, node.threshold = d["feature"], d["threshold"]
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
                 min_leaf=20, subsample=0.8, colsample=0.8, seed=0):
        self.__dict__.update(locals()); del self.self
        self.trees, self.init, self.platt = [], 0.0, None
    def fit(self, X, y, X_val=None, y_val=None, patience=40):
        rng = np.random.default_rng(self.seed)
        p0 = np.clip(y.mean(), 1e-6, 1 - 1e-6); self.init = float(np.log(p0 / (1 - p0)))
        F = np.full(len(y), self.init)
        F_val = np.full(len(y_val), self.init) if X_val is not None else None
        best_loss, best_iter, bad = np.inf, 0, 0
        for it in range(self.n_estimators):
            resid = y - _sigmoid(F)
            idx = rng.choice(len(y), size=int(self.subsample * len(y)), replace=False)
            tree = _fit_tree(X[idx], resid[idx], 0, self.max_depth,
                             self.min_leaf, rng, self.colsample)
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
                   "platt": self.platt, "trees": [_node_to_dict(t) for t in self.trees]}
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
        m = cls(learning_rate=payload["learning_rate"])
        m.init, m.platt = payload["init"], payload["platt"]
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
