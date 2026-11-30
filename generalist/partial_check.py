"""No-arm check of the partial-call server: replay a recorded episode, alternate full / partial, compare chunks with a
fresh full call on the same frame (the reference server), time both kinds."""
import argparse, os, time
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from real_robot.lerobot_policy import PolicyClient
from real_robot.gen_jev import episodes, DATA

ap = argparse.ArgumentParser(); ap.add_argument("--socket", required=True); ap.add_argument("--ref", required=True)
ap.add_argument("--episode", type=int, default=74)
a = ap.parse_args()
ds = LeRobotDataset(repo_id=os.path.basename(DATA), root=DATA)
task, lo, hi = episodes(DATA)[a.episode]
p, r = PolicyClient(a.socket), PolicyClient(a.ref)
rows = []
for j, t in enumerate(range(lo, hi - 50, 6)):
    x = ds[t]
    s = x["observation.state"].numpy().astype(np.float64)
    im = {k: (x[f"observation.images.{v}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for k, v in (("cam_high", "base"), ("cam_wrist", "wrist"))}
    obs = {"state": s[:7], "extra_state": s[7:], "instruction": task, "images": im}
    part = j % 2 == 1
    p.call("update_obs", obs=dict(obs, _partial=part)); t0 = time.perf_counter(); c = np.asarray(p.call("get_action")); ms = 1000 * (time.perf_counter() - t0)
    r.call("update_obs", obs=obs); ref = np.asarray(r.call("get_action"))
    dev = float(np.sqrt(((c[:15, :6] - ref[:15, :6]) ** 2).mean()))
    rows.append((part, ms, dev, float(np.sqrt(((c[0, :6] - s[:6]) ** 2).mean()))))
R = np.array(rows)
for k, name in ((0, "full"), (1, "partial")):
    m = R[:, 0] == k
    print(f"{name:8s} n={m.sum():3d}  median {np.median(R[m, 1]):6.1f} ms (client side)  dev vs ref full call {R[m, 2].mean():.4f}  start-vs-state {R[m, 3].mean():.4f}")
