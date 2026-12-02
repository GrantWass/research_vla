import csv, json, sys, os, numpy as np
T = os.path.expanduser("~/research_vla/generalist/trials")
def reversals(x, min_deg=3.0):
    """direction reversals with swings >= min_deg (hysteresis on the running extreme)"""
    hi = lo = x[0]; d = 0; n = 0
    for v in x[1:]:
        hi, lo = max(hi, v), min(lo, v)
        if d >= 0 and hi - v >= min_deg:
            n += d == 1; d = -1; lo = hi = v
        elif d <= 0 and v - lo >= min_deg:
            n += d == -1; d = 1; lo = hi = v
    return n
rows = []
for sess, m in [("ab_20261124", {"A": "run1", "B": "run2"}), ("ab_run3_run4_20261201", None)]:
    mp = m or json.load(open(f"{T}/{sess}/mapping.json"))
    g = {r["id"]: r for r in csv.DictReader(open(f"{T}/{sess}/grades.csv"))}
    for r in csv.DictReader(open(f"{T}/{sess}/trials.csv")):
        p = f"{T}/{r['dir'].split('trials/')[1]}/run/trajectory.npz"
        if not os.path.exists(p): continue
        z = np.load(p); tg = np.degrees(z["target_real"][:, :6]); ci = z["chunk_idx"]
        n = len(tg); d = np.abs(np.diff(tg, axis=0))
        sw = ci[1:] != ci[:-1]
        rev = sum(reversals(tg[:, j]) for j in range(3))  # J1-J3
        rows.append((sess[:11], r["id"], mp[r["label"]], r["prompt"][:30], g.get(r["id"], {}).get("outcome", "?"), n,
                     rev / n * 300, np.median(d[sw].max(1)) if sw.any() else 0, np.median(d[~sw].max(1)),
                     np.abs(np.diff(tg[:, :3], axis=0)).sum() / n * 30))
print(f"{'sess':11} {'id':>3} {'model':5} {'prompt':30} {'grade':8} {'steps':>5} {'rev/10s':>7} {'swJump':>6} {'inJump':>6} {'deg/s':>6}")
for r in rows: print(f"{r[0]:11} {r[1]:>3} {r[2]:5} {r[3]:30} {r[4]:8} {r[5]:5d} {r[6]:7.1f} {r[7]:6.2f} {r[8]:6.2f} {r[9]:6.1f}")
print()
for mdl in ["run1", "run2", "run3", "run4"]:
    k = [r for r in rows if r[2] == mdl]
    if k: print(f"{mdl}: trials {len(k)}  reversals/10s {np.mean([r[6] for r in k]):.1f}  chunk-switch jump {np.mean([r[7] for r in k]):.2f} deg  in-chunk step {np.mean([r[8] for r in k]):.2f}  J1-3 deg/s {np.mean([r[9] for r in k]):.1f}")
