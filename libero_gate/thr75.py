"""Verifier threshold: 75th percentile of the outcome judge's k=10 failure risk on probe calls
before step 250 (so about 25% of calls get flagged). Usage: thr75.py horizon.json probe_a.jsonl ..."""
import json, sys
import numpy as np

m = json.load(open(sys.argv[1])); M = m["models"]["10"]
k, mu, sd, w, b = m["keys"], np.array(m["mu"]), np.array(m["sd"]), np.array(M["w"]), M["b"]
ps = [1 / (1 + np.exp(-(((np.array([c["cf"][q] for q in k]) - mu) / sd) @ w + b)))
      for fn in sys.argv[2:] for l in open(fn) for c in json.loads(l)["log"] if c.get("k") == 10 and c["t"] < 250]
print(round(float(np.percentile(ps, 75)), 3))
