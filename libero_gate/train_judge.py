"""Fit the skip judge on closed-loop labels from the trainA arm (inits 0:20, disjoint from eval 20:40).
Label: skipping is OK if dev (stale remainder vs fresh chunk, mean |delta| over 6 dims) < tau and no gripper conflict.
Also reports AUC of every single feature and of DVAC's std59 (from the call that made the chunk)."""
import json, sys, numpy as np
src, out = sys.argv[1], sys.argv[2]
q = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
X, Y, S, G, EP = [], [], [], [], []
keys = None
for li, line in enumerate(open(src)):
    e = json.loads(line); prev = None
    for c in e["log"]:
        if c.get("dev") is not None:
            keys = keys or sorted(c["f"])
            X.append([c["f"][k] for k in keys]); Y.append(c["dev"]); G.append(c["grip_conf"])
            S.append(prev["std59"] if prev and "std59" in prev else np.nan); EP.append(li)
        if not c["skip"]: prev = c
X, Y, S, G, EP = map(np.array, (X, Y, S, G, EP))
tau = float(np.quantile(Y, q)); lab = ((Y < tau) & (G == 0)).astype(float)

def auc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(len(s))
    p = y == 1; return (r[p].mean() - (p.sum() - 1) / 2) / (~p).sum()

rep = {"n": len(Y), "tau": tau, "pos_rate": lab.mean(), "feature_auc": {k: auc(X[:, i], lab) for i, k in enumerate(keys)}}
ok = ~np.isnan(S); rep["dvac_std59_auc"] = auc(-S[ok], lab[ok])
mu, sd = X.mean(0), X.std(0) + 1e-8; Z = (X - mu) / sd

def fit(Z, y, l2=1e-2, it=3000, lr=0.1):
    w = np.zeros(Z.shape[1]); b = 0.0
    for _ in range(it):
        p = 1 / (1 + np.exp(-(Z @ w + b))); g = p - y
        w -= lr * (Z.T @ g / len(y) + l2 * w); b -= lr * g.mean()
    return w, b

# episode-grouped 5-fold CV AUC
folds = EP % 5; cv = np.zeros(len(lab))
for k in range(5):
    w, b = fit(Z[folds != k], lab[folds != k]); cv[folds == k] = Z[folds == k] @ w + b
rep["logit_cv_auc"] = auc(cv, lab)
Z2 = np.c_[Z[ok], (S[ok] - S[ok].mean()) / S[ok].std()]; cv2 = np.zeros(ok.sum()); f2 = folds[ok]; l2 = lab[ok]
for k in range(5):
    w, b = fit(Z2[f2 != k], l2[f2 != k]); cv2[f2 == k] = Z2[f2 == k] @ w + b
rep["logit_plus_std_cv_auc"] = auc(cv2, l2)
w, b = fit(Z, lab)
json.dump({"keys": keys, "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "b": b, "tau": tau}, open(out, "w"))
print(json.dumps(rep, indent=1))
