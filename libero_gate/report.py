"""Summarise arms: success, policy calls and GPU ms per episode, paired vs `always` on (task, init)."""
import json, sys, glob, os, numpy as np
d = sys.argv[1]; arms = {}
for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
    name = os.path.basename(p)[:-6]
    arms[name] = {(e["task"], e["init"]): e for e in map(json.loads, open(p))}
base = arms.get("always", {})
print(f"{'arm':22s} {'eps':>4s} {'succ':>6s} {'calls/ep':>8s} {'skip%':>6s} {'gpu s/ep':>8s} {'gpu/always':>10s} {'paired d':>9s} {'W/L':>6s} {'steps':>6s}")
for n, A in arms.items():
    E = list(A.values()); s = np.mean([e["success"] for e in E])
    calls = np.mean([e["calls"] for e in E]); sk = np.sum([e["skips"] for e in E]) / max(1, np.sum([e["calls"] + e["skips"] for e in E]))
    g = np.mean([e["gpu_ms"] for e in E]) / 1000; st = np.mean([e["t"] for e in E])
    common = [k for k in A if k in base]
    if common and n != "always":
        a = np.array([A[k]["success"] for k in common], float); b = np.array([base[k]["success"] for k in common], float)
        dd = f"{(a - b).mean():+.3f}"; wl = f"{int(((a > b)).sum())}/{int((a < b).sum())}"
        ratio = np.mean([A[k]["gpu_ms"] for k in common]) / np.mean([base[k]["gpu_ms"] for k in common])
        callr = np.mean([A[k]["calls"] for k in common]) / np.mean([base[k]["calls"] for k in common])
        rs = f"{ratio:.2f} ({callr:.2f}c)"
    else:
        dd = wl = rs = "-"
    print(f"{n:22s} {len(E):4d} {s:6.3f} {calls:8.1f} {100*sk:6.1f} {g:8.2f} {rs:>10s} {dd:>9s} {wl:>6s} {st:6.0f}")
