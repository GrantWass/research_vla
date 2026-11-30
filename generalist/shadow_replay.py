"""Plumbing test for skip_proxy without the arm: replay a held-out demo through the proxy at ~live call spacing."""
import argparse, os, time
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from real_robot.lerobot_policy import PolicyClient
from real_robot.gen_jev import episodes, DATA

ap = argparse.ArgumentParser(); ap.add_argument("--socket", required=True); ap.add_argument("--episode", type=int, default=74)
ap.add_argument("--every", type=int, default=6); ap.add_argument("--hz", type=float, default=30.0)
a = ap.parse_args()
ds = LeRobotDataset(repo_id=os.path.basename(DATA), root=DATA)
task, lo, hi = episodes(DATA)[a.episode]
c = PolicyClient(a.socket)
print("server info", c.info)
for t in range(lo, hi - 50, a.every):
    t0 = time.monotonic()
    x = ds[t]
    im = {k: (x[f"observation.images.{v}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for k, v in (("cam_high", "base"), ("cam_wrist", "wrist"))}
    c.call("update_obs", obs={"state": x["observation.state"].numpy().astype(np.float64)[:7], "instruction": task, "images": im, "extra_state": x["observation.state"].numpy()[7:].astype(np.float64)})
    c.call("get_action")
    time.sleep(max(0.0, a.every / a.hz - (time.monotonic() - t0)))
c.close()
