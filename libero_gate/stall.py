"""Causal stall detector: at time t, score = -(mean eef_move over the last W boundaries).
Label = the episode times out. AUC is computed among episodes still running at t (no survivor bias)."""
import json, sys, glob, numpy as np
W = 8
E = [json.loads(l) for p in sys.argv[1:] for l in open(p)]
def auc(s, y):
    s, y = np.asarray(s), np.asarray(y); o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(len(s)); p = y == 1
    return (r[p].mean() - (p.sum() - 1) / 2) / (~p).sum() if 0 < p.sum() < len(y) else float("nan")
print("episodes", len(E), "fails", sum(not e["success"] for e in E))
for t in [100, 150, 200, 250, 300, 350, 400]:
    s, y, s2 = [], [], []
    for e in E:
        if e["t"] <= t: continue
        m = [c["f"]["eef_move"] for c in e["log"] if c["f"] and c["t"] <= t][-W:]
        if len(m) < 3: continue
        s.append(-np.mean(m)); y.append(not e["success"]); s2.append(t)
    y = np.array(y)
    # precision at the 10% most-stalled
    k = max(1, len(s) // 10); top = np.argsort(s)[-k:]
    print(f"t={t}: running {len(y)}, will-fail {y.sum()}, AUC {auc(s, y):.2f}, fail rate in top10% {y[top].mean():.2f} vs base {y.mean():.2f}")
