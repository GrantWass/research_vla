"""Feed runs 1/3/4 the exact first frame (images + joints) of every A/B trial from 11-24 and 12-01."""
import csv, glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.expanduser("~/research_vla"))
from real_robot.config import load_config
from real_robot.mapping import real_to_sim
from real_robot.lerobot_policy import LerobotPolicy
from real_robot.offline_eval import CAMERA_MAP
R = os.path.expanduser("~/research_vla"); T = f"{R}/generalist/trials"
CK = {"run1": "outputs/generalist_v1_rel_lora32_2ep_20261122-2237/checkpoints/011124/pretrained_model_merged",
      "run3": "outputs/generalist_v2_rel_lora32_2ep_20261124-2008/checkpoints/015332/pretrained_model_merged",
      "run4": "outputs/generalist_v2_1w_rel_lora32_2ep_20261126-1810/checkpoints/015332/pretrained_model_merged"}
EP = np.array([-0.0023, -0.0392, 0.2905, *np.radians([180.0, 88.7, 86.7])])  # hover end pose (12-01 snapshot)
cfg = load_config(f"{R}/real_robot/configs/piper_1_banana.json")
frames = []
for sess in ["ab_20261124", "ab_run3_run4_20261201"]:
    for r in csv.DictReader(open(f"{T}/{sess}/trials.csv")):
        d = f"{R}/{r['dir']}/run"
        if not os.path.exists(f"{d}/first_frame.npz"): continue
        ff = np.load(f"{d}/first_frame.npz"); q0 = np.load(f"{d}/trajectory.npz")["q_real"][0]
        frames.append(dict(sess=sess[:5] if sess.startswith("ab_2") else "12-01", id=r["id"], prompt=r["prompt"],
                           images={k: ff[k] for k in ff.files}, q=real_to_sim(q0, cfg)))
for f in frames: f["sess"] = "11-24" if f["sess"] == "ab_20" else f["sess"]
SEEDS = [0, 1, 2, 3]
out = []
for name, ck in CK.items():
    t0 = time.time()
    pol = LerobotPolicy(f"{R}/{ck}", camera_map=CAMERA_MAP, base_offset=np.pi / 2, noise_seed=0)
    print(name, "loaded", round(time.time() - t0), "s", flush=True)
    for f in frames:
        chunks = []
        for s in SEEDS:
            pol.noise_seed = s
            pol.call("update_obs", obs={"state": f["q"].astype(np.float32), "images": f["images"],
                                        "instruction": f["prompt"], "extra_state": EP})
            chunks.append(np.degrees(np.asarray(pol.call("get_action"))[:, :6]))
        c = np.stack(chunks); q = np.degrees(f["q"][:6])
        reach = np.abs(c[:, :, :3] - q[:3]).max(1).max(1).mean()        # how far the chunk goes (J1-J3)
        spread = c[:, :, :3].std(0).mean()                              # seed disagreement
        out.append(dict(model=name, sess=f["sess"], id=f["id"], prompt=f["prompt"], reach=float(reach), spread=float(spread)))
    del pol
    import torch; torch.cuda.empty_cache()
json.dump(out, open(sys.argv[1], "w"), indent=1)
