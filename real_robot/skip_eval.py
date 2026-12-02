"""Skip a policy call when the last chunk still holds (2026-11-19, jev-improve/SKIP.md).

Live, the runner calls pi0.5 about every 6 control steps (async, --execute-steps 8, ~5 steps of latency) and
discards ~44 of each chunk's 50 steps. If a cheap judge can tell that the previous chunk is still what the policy
would do, the call can be skipped and the next 6 steps taken from the old chunk.

sample:  along each held-out demo episode, one call every --stride frames with fixed noise (like the live
         --noise-seed; n=2 fixed noises so the sampling floor is measurable). Open loop: the frames are the demo's.
analyze: per call, the window a skip would execute (the last fresh chunk, k calls old) vs a fresh call, and skip
         rules that see only cheap signals (image change since the last call, where the arm is vs where the old
         plan put it, a planned gripper move, JEV-lite phase), against skipping at a fixed rate.

python -m real_robot.skip_eval sample --ckpt <pretrained_model> --out outputs/skip/calls_<m>.npz
python -m real_robot.skip_eval analyze --samples outputs/skip/calls_<m>.npz --out outputs/skip/skip_<m>.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

LITE = "outputs/jevlite/model_dinos_g4_aug"
GRIP_CONFLICT = 0.3  # gripper targets this far apart over a window = one says close/open, the other doesn't


def sample(a):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from .jevlite_data import segments
    from .pi05_samples import INSTR, UNSEEN, Sampler
    ds = LeRobotDataset(repo_id=os.path.basename(a.dataset), root=a.dataset)
    eps = UNSEEN if a.episodes == "unseen" else tuple(int(e) for e in a.episodes.split(","))
    s = Sampler(a.ckpt, quant=a.quant, adapter=a.adapter, keep_layers=a.keep_layers)
    E = ds.meta.episodes
    rows, chunks, lat, arrays, segs = [], [], [], {}, {}
    for e in eps:
        lo, hi = int(E["dataset_from_index"][e]), int(E["dataset_to_index"][e])
        sub = ds.hf_dataset.select(range(lo, hi))
        st = np.asarray(sub["observation.state"], np.float32)
        act = np.asarray(sub["action"], np.float32)
        arrays[f"st_{e}"], arrays[f"act_{e}"] = st, act
        seg = segments(st[:, 6])
        segs[e] = None if seg is None else [int(v) for v in seg]
        for t in range(0, len(st) - a.H, a.stride):
            x = ds[lo + t]
            it = {"state": st[t], "images": {c: (x[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255)
                                             .astype(np.uint8) for c in ("base", "wrist")}}
            t0 = time.perf_counter()
            c = s.sample(it, INSTR[0], a.n, 1.0, seed=a.seed, shared=s.kind != "smolvla")[:, :a.H]
            s.torch.cuda.synchronize()
            lat.append(time.perf_counter() - t0)
            rows.append({"episode": e, "frame": t, "idx": lo + t})
            chunks.append(c)
        print(f"episode {e}: {len(st)} frames, {1000 * np.median(lat):.0f} ms per call", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, chunks=np.stack(chunks).astype(np.float32), **arrays,
                        meta=json.dumps({"items": rows, "stride": a.stride, "seed": a.seed, "n": a.n, "H": a.H,
                                         "segments": segs, "ckpt": a.ckpt, "quant": s.quant,
                                         "latency_ms_median": 1000 * float(np.median(lat))}))


def lite_signals(items, dataset: str, cache: str):
    """JEV-lite phase probabilities and its DINOv2 grid features (both cameras) per call frame, cached."""
    if os.path.exists(cache):
        z = np.load(cache)
        if z["idx"].tolist() == [it["idx"] for it in items]:
            return z["feats"], z["phase"]
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from .jevlite import JevLite
    ds = LeRobotDataset(repo_id=os.path.basename(dataset), root=dataset)
    lite = JevLite(LITE)
    F, P = [], []
    for it in items:
        x = ds[it["idx"]]
        im = {c: (x[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for c in ("wrist", "base")}
        g = float(x["observation.state"][6])
        P.append(list(lite({"cam_wrist": im["wrist"], "cam_high": im["base"]}, gripper=g).values()))
        F.append(np.concatenate([lite.enc([im["wrist"]]).reshape(-1), lite.enc([im["base"]]).reshape(-1)]))
    F, P = np.stack(F).astype(np.float32), np.array(P, np.float32)
    np.savez(cache, idx=np.array([it["idx"] for it in items]), feats=F, phase=P)
    return F, P


def rmse(a, b):
    return np.sqrt(((a - b) ** 2).mean((-1, -2)))


def logistic(X, y, Xte, steps=2000, lr=0.1, l2=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs, Xt = (X - mu) / sd, (Xte - mu) / sd
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Xs @ w + b)))
        w -= lr * (Xs.T @ (p - y) / len(y) + l2 * w)
        b -= lr * (p - y).mean()
    return 1 / (1 + np.exp(-(Xt @ w + b)))


def analyze(a):
    from .jevlite_data import PHASES
    z = np.load(a.samples, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    C, items, E, H = z["chunks"], meta["items"], meta["stride"], meta["H"]
    KMAX = min(a.kmax, H // E - 1)
    feats, phase = lite_signals(items, a.dataset, os.path.splitext(a.samples)[0] + "_lite.npz")
    fn = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    crit = phase[:, [PHASES.index("grasp"), PHASES.index("release")]].sum(1)

    # per call c and chunk age k (0 = fresh): what a skip executes vs a fresh call vs the demo
    ep_of = np.array([it["episode"] for it in items])
    recs = []  # one dict per (call, k)
    for e in np.unique(ep_of):
        cs = np.flatnonzero(ep_of == e)
        st, act = z[f"st_{e}"], z[f"act_{e}"]
        for j, c in enumerate(cs):
            t = items[c]["frame"]
            fresh = C[c, 0, :E]
            demo = act[t:t + E]
            for k in range(0, min(j, KMAX) + 1):
                old = cs[j - k]
                win = C[old, 0, k * E:(k + 1) * E]
                plan_pos = C[old, 0, k * E - 1, :6] if k else C[c, 0, 0, :6]
                recs.append({
                    "ep": int(e), "j": j, "k": k, "c": int(c),
                    "dev": float(rmse(win[:, :6], fresh[:, :6])),        # vs what a fresh call would do (rad)
                    "err": float(rmse(win[:, :6], demo[:, :6])),         # vs the demo (rad)
                    "grip": float(np.abs(win[:, 6] - fresh[:, 6]).max()),
                    "img": float(1 - fn[c] @ fn[old]),                   # image change since the chunk's call
                    "plan": float(np.sqrt(((st[t, :6] - plan_pos) ** 2).mean())) if k else 0.0,
                    "gmove": float(np.ptp(win[:, 6])) if k else 0.0,     # old chunk plans a gripper move here
                    "crit": float(crit[c]),
                    "speed": float(np.abs(np.diff(win[:, :6], axis=0)).mean()) if k else 0.0})
    R = {key: np.array([r[key] for r in recs]) for key in recs[0]}
    floor = float(np.mean([rmse(C[c, 0, :E, :6], C[c, 1, :E, :6]) for c in range(len(C))])) if C.shape[1] > 1 else None
    look = {(r["ep"], r["j"], r["k"]): i for i, r in enumerate(recs)}

    def simulate(decide):
        """decide(i) for the record of (call, age k) -> skip? Ages grow by one per skip, capped at KMAX."""
        out = []
        for e in np.unique(ep_of):
            n, k = int((ep_of == e).sum()), 0
            for j in range(n):
                if j and k + 1 <= KMAX and decide(look[(e, j, k + 1)]):
                    k += 1
                else:
                    k = 0
                out.append(look[(e, j, k)])
        o = np.array(out)
        return {"skip": float((R["k"][o] > 0).mean()), "dev": float(R["dev"][o].mean()),
                "err": float(R["err"][o].mean()), "grip_conflicts": int((R["grip"][o] > GRIP_CONFLICT).sum()),
                "dev_p95": float(np.percentile(R["dev"][o], 95))}

    base = simulate(lambda i: False)
    rep = {"samples": a.samples, "calls": int(len(C)), "stride": E, "kmax": KMAX, "noise_floor_dev": floor,
           "never_skip": base, "by_age": {}, "fixed": {}, "random": {}, "oracle": {}, "rule": [], "learned": {}}
    for k in range(1, KMAX + 1):
        m = R["k"] == k
        rep["by_age"][k] = {"dev": float(R["dev"][m].mean()), "err": float(R["err"][m].mean()),
                            "err_fresh_same_calls": float(np.mean([R["err"][look[(R['ep'][i], R['j'][i], 0)]]
                                                                   for i in np.flatnonzero(m)])),
                            "grip_conflict_rate": float((R["grip"][m] > GRIP_CONFLICT).mean())}
    # fixed rate: run each chunk for m calls (= execute m*stride steps), no judge
    for mcalls in range(2, KMAX + 2):
        rep["fixed"][f"every_{mcalls}"] = simulate(lambda i, mc=mcalls: R["k"][i] < mc)
    # random: skip each call with probability q (same age cap), the baseline a judge must beat at equal skip rate
    coins = np.random.default_rng(0).random(len(recs))
    rep["random"] = {str(q): simulate(lambda i, q=q: coins[i] < q) for q in (0.25, 0.4, 0.5, 0.65, 0.8)}
    # oracle (needs the fresh call, so an upper bound): skip while the old chunk is within eps of fresh
    for eps in (0.005, 0.01, 0.02, 0.03):
        rep["oracle"][str(eps)] = simulate(lambda i, ep_=eps: R["dev"][i] < ep_)
    # rule: no planned gripper move, JEV-lite not in grasp/release, small image change and plan deviation
    for qi in (0.2, 0.4, 0.6, 0.8, 0.95):
        for qp in (0.4, 0.8, 1.0):
            ti = float(np.quantile(R["img"][R["k"] > 0], qi))
            tp = float(np.quantile(R["plan"][R["k"] > 0], qp)) if qp < 1 else np.inf
            r = simulate(lambda i, ti=ti, tp=tp: R["img"][i] < ti and R["plan"][i] < tp and R["gmove"][i] < 0.1
                         and R["crit"][i] < 0.5)
            rep["rule"].append({"img_q": qi, "plan_q": qp, **r})
    # no camera: only where the arm is vs the old plan, and whether the old plan moves the gripper (~free to run)
    rep["rule_noimg"] = []
    for qp in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
        tp = float(np.quantile(R["plan"][R["k"] > 0], qp))
        rep["rule_noimg"].append({"plan_q": qp, **simulate(lambda i, tp=tp: R["plan"][i] < tp and R["gmove"][i] < 0.1)})
    # learned: logistic P(old chunk within eps of fresh) from the cheap signals, leave one episode out
    X = np.stack([R["img"], R["plan"], R["gmove"], R["crit"], R["speed"], R["k"]], 1)
    for eps in (0.01, 0.02):
        p = np.zeros(len(recs))
        for e in np.unique(ep_of):
            te, tr = (R["ep"] == e) & (R["k"] > 0), (R["ep"] != e) & (R["k"] > 0)
            p[te] = logistic(X[tr], (R["dev"][tr] < eps).astype(float), X[te])
        rep["learned"][str(eps)] = [{"p_min": th, **simulate(lambda i, th=th: p[i] > th)}
                                    for th in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95)]
        # the same, never skipping through a planned gripper move or JEV-lite grasp/release
        rep["learned"][f"{eps}+gate"] = [{"p_min": th, **simulate(
            lambda i, th=th: p[i] > th and R["gmove"][i] < 0.1 and R["crit"][i] < 0.5)} for th in (0.1, 0.2, 0.3, 0.5, 0.7)]
    print(json.dumps({k: v for k, v in rep.items() if k in ("calls", "noise_floor_dev", "never_skip", "by_age")}, indent=1))
    for name in ("fixed", "random", "oracle"):
        for k, v in rep[name].items():
            print(f"{name:7s} {k:9s} skip {v['skip']:.2f}  dev {v['dev']:.4f}  err {v['err']:.4f}  grip {v['grip_conflicts']}")
    for v in rep["rule"]:
        print(f"rule    img<q{v['img_q']} plan<q{v['plan_q']}  skip {v['skip']:.2f}  dev {v['dev']:.4f}  err {v['err']:.4f}  grip {v['grip_conflicts']}")
    for eps, vs in rep["learned"].items():
        for v in vs:
            print(f"learned eps {eps} p>{v['p_min']}  skip {v['skip']:.2f}  dev {v['dev']:.4f}  err {v['err']:.4f}  grip {v['grip_conflicts']}")
    json.dump(rep, open(a.out, "w"), indent=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--ckpt", required=True); s.add_argument("--out", required=True)
    s.add_argument("--dataset", default="demos/cube_grid_all_pi05")
    s.add_argument("--episodes", default="unseen"); s.add_argument("--stride", type=int, default=6)
    s.add_argument("--n", type=int, default=2); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--H", type=int, default=50)
    s.add_argument("--quant", default="none"); s.add_argument("--adapter", default=None)
    s.add_argument("--keep-layers", default=None)
    an = sub.add_parser("analyze")
    an.add_argument("--samples", required=True); an.add_argument("--out", required=True)
    an.add_argument("--dataset", default="demos/cube_grid_all_pi05"); an.add_argument("--kmax", type=int, default=4)
    a = ap.parse_args(argv)
    {"sample": sample, "analyze": analyze}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
