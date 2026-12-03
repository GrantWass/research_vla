"""Closed-loop LIBERO rollouts with call gating (run with ~/openpi/examples/libero/.venv, py3.8).

The policy predicts 10-step chunks. A "boundary" is reached after 5 executed steps. At a
boundary the gate either calls the policy (fresh chunk) or keeps executing the old chunk's
steps 5-9 (a skip). After a skip the next boundary always calls (chunk used up).

Gates:
  always      call at every boundary (openpi default, replan 5)
  never       always run full 10-step chunks (replan 10)
  rule        skip unless the remaining plan toggles the gripper or the scene moved (image diff)
  logit:PATH  logistic judge on cheap features (weights json from train_judge.py), threshold --thr
  dvac        draw --n samples; skip if mean std over steps 5-9 < --thr
  random      skip with prob --thr
  Variable-horizon gates (execute k steps of each fresh chunk, no boundary logic):
  dvac_real   DVAC (2606.03847): k = first chunk index whose denoising-variance score exceeds mu + 2 sigma of the
              last 5 chunks' scores (k=10 if none), using the server's free single-sample score
  probe       k uniform in {3,5,10}; logs call-time features + DVAC scores for training an outcome judge
  horizon:P   our classifier, PAV-style: P(episode fails | call-time features, k) per k; pick the largest k with
              p_fail(k) <= min_k p_fail + --thr
  verify:P    replan-10; if the judge's (k=10 model) failure risk for the fresh chunk > --thr, draw --n more
              samples and execute the one with the lowest predicted risk (classifier as verifier)
  reset:P     replan-10; after --patience consecutive calls with risk > --thr (t >= 100), open the gripper and
              move back above the start pose (scripted, <= 40 steps), then let the policy retry. Once per episode.
  stall       replan-10, but once stalled (t>=200, mean eef_move of last 8 boundaries < --thr) call every
              boundary with --n samples and execute the sample that translates most (anti-stall recovery)
Every call logs features + (if a previous remainder exists) the label: dev between the stale
remainder and the fresh chunk's first 5 steps. That label is closed-loop: the frames come from
the policy's own rollout.
"""
import argparse, collections, json, math, pathlib, time
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools, websocket_client_policy as wcp

DUMMY = [0.0] * 6 + [-1.0]
MAXS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}


def q2aa(q):
    q = q.copy(); q[3] = np.clip(q[3], -1, 1); den = np.sqrt(1 - q[3] * q[3])
    return np.zeros(3) if math.isclose(den, 0.0) else (q[:3] * 2.0 * math.acos(q[3])) / den


def small(img):  # cheap image signature: 16x16 gray
    g = img.astype(np.float32).mean(-1)
    h, w = g.shape
    return g.reshape(16, h // 16, 16, w // 16).mean((1, 3)) / 255.0


def feats(old, call_img, call_wrist, img, wrist, eef_call, eef_now, t, tmax):
    rem = old[5:10]
    f = {
        "rem_grip_flip": float(np.any(np.sign(rem[:, 6]) != np.sign(old[4, 6]))),
        "rem_trans": float(np.abs(rem[:, :3]).sum(1).mean()),
        "rem_rot": float(np.abs(rem[:, 3:6]).sum(1).mean()),
        "done_trans": float(np.abs(old[:5, :3]).sum(1).mean()),
        "img_diff": float(np.abs(small(img) - small(call_img)).mean()),
        "wrist_diff": float(np.abs(small(wrist) - small(call_wrist)).mean()),
        "eef_move": float(np.linalg.norm(eef_now - eef_call)),
        "grip_now": float(old[4, 6] > 0),
        "tfrac": t / tmax,
    }
    return f


KS = (3, 5, 10)


def call_feats(new, eef_hist, img, wr, last_img, last_wr, t, tmax, grip_now):
    e = np.asarray(eef_hist[-41:])
    stall = float(np.linalg.norm(e[5:] - e[:-5], axis=1).mean()) if len(e) > 6 else 0.02
    return {"stall8": stall, "tfrac": t / tmax,
            "img_diff": float(np.abs(small(img) - small(last_img)).mean()) if last_img is not None else 0.0,
            "wrist_diff": float(np.abs(small(wr) - small(last_wr)).mean()) if last_wr is not None else 0.0,
            "grip_flip3": float(np.any(np.sign(new[:3, 6]) != grip_now)),
            "grip_flip5": float(np.any(np.sign(new[:5, 6]) != grip_now)),
            "grip_flip10": float(np.any(np.sign(new[:10, 6]) != grip_now)),
            "trans5": float(np.abs(new[:5, :3]).sum(1).mean()), "trans10": float(np.abs(new[5:10, :3]).sum(1).mean()),
            "rot10": float(np.abs(new[:10, 3:6]).sum(1).mean()), "grip_now": float(grip_now > 0)}


def jrisk(judge, cf):
    m = judge["models"]["10"]
    x = np.array([(cf[k] - mu) / sd for k, mu, sd in zip(judge["keys"], judge["mu"], judge["sd"])])
    return float(1 / (1 + np.exp(-(x @ np.array(m["w"]) + m["b"]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_10"); ap.add_argument("--tasks", default="all")
    ap.add_argument("--inits", default="0:10"); ap.add_argument("--gate", default="always")
    ap.add_argument("--thr", type=float, default=0.5); ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--steps", type=int, default=10); ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--patience", type=int, default=3); ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    client = wcp.WebsocketClientPolicy("localhost", a.port)
    suite = benchmark.get_benchmark_dict()[a.suite]()
    tids = range(suite.n_tasks) if a.tasks == "all" else [int(x) for x in a.tasks.split(",")]
    i0, i1 = (int(x) for x in a.inits.split(":"))
    judge = None; vh = a.gate in ("probe", "dvac_real") or a.gate.split(":")[0] in ("horizon", "verify", "reset")
    if a.gate.split(":")[0] in ("horizon", "verify", "reset"):
        judge = json.load(open(a.gate.split(":", 1)[1]))
    if a.gate.startswith("logit:"):
        judge = json.load(open(a.gate.split(":", 1)[1]))
    rng = np.random.default_rng(a.seed)
    out = open(a.out, "a"); tmax = MAXS[a.suite]
    for tid in tids:
        task = suite.get_task(tid); inits = suite.get_task_init_states(tid)
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        env.seed(a.seed)
        for ep in range(i0, i1):
            env.reset(); obs = env.set_init_state(inits[ep])
            t = 0; done = False; plan = collections.deque(); old = None; ncalls = nskip = 0; ms = 0.0
            eef_hist = []; dbuf = []; alarm = 0; did_reset = False; home = None; last_img = last_wr = None; grip_now = -1.0
            calls = []; moves = []; stalled = False; pos_in_chunk = 0; call_ctx = None; skipped_last = False
            while t < tmax + 10:
                if t < 10:
                    obs, _, done, _ = env.step(DUMMY); t += 1; continue
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wr = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, a.res, a.res))
                wr = image_tools.convert_to_uint8(image_tools.resize_with_pad(wr, a.res, a.res))
                eef = obs["robot0_eef_pos"].copy()
                if home is None: home = eef.copy()
                eef_hist.append(eef)
                if not plan and vh:
                    el = {"observation/image": img, "observation/wrist_image": wr,
                          "observation/state": np.concatenate((eef, q2aa(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])),
                          "prompt": str(task.language), "_n": 1, "_steps": a.steps, "_traj": True}
                    r = client.infer(el); new = np.asarray(r["actions"]); ms += r["infer_ms"]; ncalls += 1
                    dv = np.asarray(r["dvac"]); cf = call_feats(new, eef_hist, img, wr, last_img, last_wr, t, tmax, grip_now)
                    gname = a.gate.split(":")[0]
                    if gname in ("verify", "reset"):
                        k = 10; risk = jrisk(judge, cf); rec_extra = {"risk": risk}
                        if gname == "verify" and risk > a.thr:
                            r2 = client.infer({**el, "_n": a.n, "_traj": False}); ms += r2["infer_ms"]; ncalls += 1
                            cands = [new] + list(np.asarray(r2["samples"]))
                            risks = [jrisk(judge, call_feats(c, eef_hist, img, wr, last_img, last_wr, t, tmax, grip_now)) for c in cands]
                            new = cands[int(np.argmin(risks))]; rec_extra.update(cand_risks=[round(x, 4) for x in risks])
                            cf = call_feats(new, eef_hist, img, wr, last_img, last_wr, t, tmax, grip_now)
                        if gname == "reset":
                            alarm = alarm + 1 if (risk > a.thr and t >= 100) else 0
                            if alarm >= a.patience and not did_reset:
                                did_reset = True; rec_extra["reset"] = 1; tgt = home + np.array([0, 0, 0.05])
                                for _ in range(40):
                                    d = tgt - obs["robot0_eef_pos"]
                                    if np.linalg.norm(d) < 0.01: break
                                    obs, _, done, _ = env.step(np.r_[np.clip(d * 20, -1, 1), 0, 0, 0, -1.0].tolist()); t += 1
                                    eef_hist.append(obs["robot0_eef_pos"].copy())
                                    if done: break
                                grip_now = -1.0; alarm = 0
                                calls.append({"t": t, "k": 0, "reset": 1}); last_img = None
                                if done: break
                                continue
                    elif a.gate == "probe": k = int(rng.choice(KS))
                    elif a.gate == "dvac_real":
                        if dbuf:
                            B = np.concatenate(dbuf); tau = B.mean() + 2 * B.std(); over = np.nonzero(dv > tau)[0]
                            k = int(max(1, over[0])) if len(over) else 10
                        else: k = 5
                        dbuf.append(dv); dbuf[:] = dbuf[-5:]
                    else:
                        x = np.array([(cf[kk] - m) / sd for kk, m, sd in zip(judge["keys"], judge["mu"], judge["sd"])])
                        pf = {kk: 1 / (1 + np.exp(-(x @ np.array(judge["models"][str(kk)]["w"]) + judge["models"][str(kk)]["b"]))) for kk in KS}
                        best = min(pf.values()); k = max(kk for kk in KS if pf[kk] <= best + a.thr)
                    rec = {"t": t, "k": k, "cf": cf, "dvac": dv.round(6).tolist(), "ms": r["infer_ms"]}
                    if gname in ("verify", "reset"): rec.update(rec_extra)
                    calls.append(rec)
                    plan.extend(new[:k]); last_img, last_wr = img, wr; grip_now = np.sign(new[k - 1, 6])
                if not plan:
                    f = None; skip = False
                    if old is not None and not skipped_last:
                        f = feats(old, call_ctx[0], call_ctx[1], img, wr, call_ctx[2], eef, t, tmax)
                        g = a.gate; moves.append(f["eef_move"])
                        if g == "stall" and t >= 200 and len(moves) >= 8 and np.mean(moves[-8:]) < a.thr: stalled = True
                        if g == "never": skip = True
                        elif g == "rule": skip = f["rem_grip_flip"] == 0 and f["img_diff"] < a.thr
                        elif g == "stall": skip = not stalled
                        elif g == "random": skip = rng.random() < a.thr
                        elif g == "dvac": skip = old_std < a.thr
                        elif judge is not None:
                            x = np.array([(f[k] - m) / s for k, m, s in zip(judge["keys"], judge["mu"], judge["sd"])])
                            p = 1 / (1 + np.exp(-(x @ np.array(judge["w"]) + judge["b"])))
                            skip = p > a.thr and f["rem_grip_flip"] == 0
                    if skip:
                        plan.extend(old[5:10]); nskip += 1; skipped_last = True
                        calls.append({"t": t, "skip": 1, "f": f})
                    else:
                        el = {"observation/image": img, "observation/wrist_image": wr,
                              "observation/state": np.concatenate((eef, q2aa(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])),
                              "prompt": str(task.language), "_n": a.n if (a.gate != "stall" or stalled) else 1, "_steps": a.steps}
                        r = client.infer(el); new = np.asarray(r["actions"]); ms += r["infer_ms"]; ncalls += 1
                        rec = {"t": t, "skip": 0, "f": f, "ms": r["infer_ms"], "n": el["_n"]}
                        if a.gate == "stall" and stalled:
                            smp = np.asarray(r["samples"]); new = smp[np.argmax(np.abs(smp[:, :5, :3]).sum((1, 2)))]
                            rec["stalled"] = 1
                        if el["_n"] > 1:
                            old_std = float(np.asarray(r["samples"])[:, 5:10, :6].std(0).mean())
                            rec["std59"] = old_std
                            rec["std04"] = float(np.asarray(r["samples"])[:, 0:5, :6].std(0).mean())
                        if old is not None and f is not None:
                            d = np.abs(new[:5] - old[5:10])
                            rec["dev"] = float(d[:, :6].mean()); rec["grip_conf"] = float(np.any(np.sign(new[:5, 6]) != np.sign(old[5:10, 6])))
                        calls.append(rec); old = new; skipped_last = False
                        call_ctx = (img, wr, eef); plan.extend(new[:5])
                act = plan.popleft()
                obs, _, done, _ = env.step(act.tolist()); t += 1
                if done: break
            out.write(json.dumps({"suite": a.suite, "task": tid, "init": ep, "gate": a.gate, "thr": a.thr, "n": a.n,
                                  "steps": a.steps, "success": bool(done), "t": t, "calls": ncalls, "skips": nskip,
                                  "gpu_ms": ms, "stalled": stalled, "did_reset": did_reset if vh else False, "log": calls}) + "\n"); out.flush()
            print(tid, ep, done, t, ncalls, nskip, round(ms), flush=True)
        env.close()


if __name__ == "__main__":
    main()
