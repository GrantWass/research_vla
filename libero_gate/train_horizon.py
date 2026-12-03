"""PAV-style outcome judge on our cheap call-time features. Data: `probe` arms (k uniform in {3,5,10}).
Label per call: 1 if the episode failed. Every failure is a timeout, so late calls give the label away through
time; only calls before step TCUT (while successful episodes are still running) are used, and tfrac is dropped. One logistic model per k. Output json for gate horizon:."""
import json, sys, gzip, numpy as np
out = sys.argv[1]; srcs = sys.argv[2:]; TCUT = 250
op = lambda p: gzip.open(p, "rt") if p.endswith(".gz") else open(p)
rows = []
for si, p in enumerate(srcs):
    for li, l in enumerate(op(p)):
        e = json.loads(l)
        for c in e["log"]:
            if "k" not in c: continue
            fail = not e["success"]
            if c["t"] >= TCUT: continue
            rows.append((c["cf"], c["k"], float(fail), si * 10000 + li, float(np.mean(c["dvac"][:c["k"]]))))
keys = sorted(k for k in rows[0][0] if k != "tfrac")
X = np.array([[r[0][k] for k in keys] for r in rows]); K = np.array([r[1] for r in rows]); Y = np.array([r[2] for r in rows])
EP = np.array([r[3] for r in rows]); DV = np.array([r[4] for r in rows])
mu, sd = X.mean(0), X.std(0) + 1e-8; Z = (X - mu) / sd

def auc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(len(s)); p = y == 1
    return (r[p].mean() - (p.sum() - 1) / 2) / (~p).sum() if 0 < p.sum() < len(y) else float("nan")

def fit(Z, y, l2=3e-2, it=4000, lr=0.1):
    w = np.zeros(Z.shape[1]); b = 0.0; pw = (1 - y.mean()) / max(y.mean(), 1e-3)
    sw = np.where(y == 1, pw, 1.0)
    for _ in range(it):
        p = 1 / (1 + np.exp(-(Z @ w + b))); g = (p - y) * sw
        w -= lr * (Z.T @ g / sw.sum() + l2 * w); b -= lr * g.sum() / sw.sum()
    return w, b

rep = {"calls": len(Y), "pos": int(Y.sum()), "fail_rate_by_k": {int(k): float(Y[K == k].mean()) for k in (3, 5, 10)},
       "feature_auc": {k: auc(X[:, i], Y) for i, k in enumerate(keys)}, "dvac_mean_auc": auc(DV, Y)}
folds = EP % 5; cv = np.zeros(len(Y)); models = {}
for k in (3, 5, 10):
    m = K == k
    for f in range(5):
        tr, te = m & (folds != f), m & (folds == f)
        w, b = fit(Z[tr], Y[tr]); cv[te] = Z[te] @ w + b
    w, b = fit(Z[m], Y[m]); models[str(k)] = {"w": w.tolist(), "b": b}
rep["cv_auc_by_k"] = {k: auc(cv[K == k], Y[K == k]) for k in (3, 5, 10)}
rep["cv_auc_all"] = auc(cv, Y)
json.dump({"keys": keys, "mu": mu.tolist(), "sd": sd.tolist(), "models": models}, open(out, "w"))
print(json.dumps(rep, indent=1))
