"""JEV-like classifiers for compute, round 2 (2026-11-30, generalist/JEV.md "Round 2"). Offline, open loop.

spread    disagreement between 2 noises of one call (shared prefix: ~free) as an uncertainty signal:
          does it predict the chunk's error, whether reusing it is safe, and when best-of-N pays?
horizon   decide at call time how long to commit to the chunk (6/12/18/24/30 steps) instead of judging every
          6 steps; a classifier predicts the longest age that stays within eps of a fresh call
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .gen_jev import DATA, Vocab, episodes, frame_feats, simulate, skill, skip_records
from .verifier import K, dist

OUT = "outputs/gen_jev"


def auc(score, pos):
    pos = np.asarray(pos, bool)
    if pos.all() or not pos.any():
        return None
    s1, s0 = score[pos], score[~pos]
    return float((s1[:, None] > s0[None]).mean() + 0.5 * (s1[:, None] == s0[None]).mean())


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def call_spread(C, start=0, length=K):
    """(calls, n>=2, H, 7) -> per-call RMS distance between noise 0 and 1 over a window (joints only)."""
    a, b = C[:, 0, start:start + length, :6], C[:, 1, start:start + length, :6]
    return np.sqrt(((a - b) ** 2).mean((-1, -2)))


def demo_of(z, items, length=K):
    return np.stack([z[f"act_{it['episode']}"][it["frame"]:it["frame"] + length] for it in items])


def spread(a):
    z = np.load(a.samples, allow_pickle=True)
    meta = json.loads(str(z["meta"])); items = meta["items"]; E = meta["stride"]
    demo = demo_of(z, items)
    rep = {}
    for key in ("c10", "c3"):
        C = z[key]
        sp = call_spread(C)
        err = dist(C[:, :1], demo[:, None])[:, 0]
        # 1. uncertainty: does the spread of 2 noises rank the single sample's error?
        r = {"spearman_spread_vs_err": round(spearman(sp, err), 3),
             "auc_spread_flags_worst_quartile": round(auc(sp, err > np.quantile(err, 0.75)), 3)}
        # 2. adaptive best-of-N: medoid of 16 only when the spread is high, else sample 0
        d = dist(C, demo[:, None])
        med = np.array([dist(c[:, None], c[None]).mean(1).argmin() for c in C])
        dmed = d[np.arange(len(C)), med]
        r["single"], r["medoid_all"] = round(float(err.mean()), 4), round(float(dmed.mean()), 4)
        r["adaptive"] = []
        for q in (0.5, 0.7, 0.8, 0.9):
            hi = sp > np.quantile(sp, q)
            r["adaptive"].append({"medoid_on_top_frac": round(1 - q, 2),
                                  "err": round(float(np.where(hi, dmed, err).mean()), 4),
                                  "extra_samples_per_call": round(float(hi.mean() * 14), 2)})
        # per-skill gain of medoid where spread is high
        sk = np.array([skill(it["task"]) for it in items]); hi = sp > np.quantile(sp, 0.8)
        r["medoid_gain_top20_by_skill"] = {s_: round(float((err - dmed)[(sk == s_) & hi].mean()), 4)
                                           for s_ in sorted(set(sk)) if ((sk == s_) & hi).any()}
        rep[key] = r
    # 3. skipping: the spread of the window a skip would reuse, next to the plan-tracking error
    voc = Vocab([t for t, *_ in episodes(a.dataset).values()])
    X = np.ones((len(items), 4), np.float32)
    R, _, _ = skip_records(z, X, voc)
    C = z["c10"]
    win_sp = np.array([call_spread(C[[o]], start=k * E, length=E)[0] if k else 0.0
                       for o, k in zip(R["old"], R["k"])])
    m = R["k"] > 0
    lab = R["dev"][m] < 0.02
    rep["skip"] = {"auc_plan": round(auc(-R["plan"][m], lab), 3), "auc_window_spread": round(auc(-win_sp[m], lab), 3),
                   "auc_plan_plus_spread_rank": round(auc(-(np.argsort(np.argsort(R["plan"][m])) +
                                                            np.argsort(np.argsort(win_sp[m]))), lab), 3)}
    curves = {"plan": [], "plan+spread": []}
    for q in (0.2, 0.3, 0.4, 0.5, 0.6):
        tp = np.quantile(R["plan"][m], q)
        curves["plan"].append(simulate(R, lambda i, tp=tp: R["plan"][i] < tp and R["gmove"][i] < 0.1))
        ts = np.quantile(win_sp[m], min(0.95, q + 0.3))
        tp2 = np.quantile(R["plan"][m], min(0.95, q + 0.1))
        curves["plan+spread"].append(simulate(R, lambda i, tp=tp2, ts=ts: R["plan"][i] < tp and win_sp[i] < ts
                                              and R["gmove"][i] < 0.1))
    rep["skip"]["curves"] = curves
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(a.out, "w"), indent=1)


def horizon(a):
    """Decide at call time how many 6-step windows to commit to. Label per call: the longest age k (0..4) such that
    windows 1..k of this chunk all stay within eps of the fresh call made at that time. Features at call time only:
    2-noise spread of each future window, the chunk's planned speed and gripper moves, task words.
    Trained on run 5's training-episode calls, scored on held-out (calls per second vs error)."""
    import torch
    voc = Vocab([t for t, *_ in episodes(a.dataset).values()])

    def table(path):
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z["meta"])); items = meta["items"]; E = meta["stride"]
        C = z["c10"]
        R, _, _ = skip_records(z, np.ones((len(items), 4), np.float32), voc)
        ok = {}
        for i in np.flatnonzero(R["k"] > 0):
            ok[(int(R["old"][i]), int(R["k"][i]))] = R["dev"][i] < a.eps
        F, Y, ids = [], [], []
        ep = np.array([it["episode"] for it in items])
        for c in range(len(items)):
            k = 0
            while (c, k + 1) in ok and ok[(c, k + 1)]:
                k += 1
            last = max([kk for (cc, kk) in ok if cc == c], default=0)
            sp = [call_spread(C[[c]], start=j * E, length=E)[0] for j in range(5)]
            spd = [float(np.abs(np.diff(C[c, 0, j * E:(j + 1) * E, :6], axis=0)).mean()) for j in range(5)]
            gm = [float(np.ptp(C[c, 0, j * E:(j + 1) * E, 6])) for j in range(5)]
            F.append(np.concatenate([np.array(sp) * 30, np.array(spd) * 100, gm, voc.bow(items[c]["task"])]))
            Y.append(k); ids.append(last)
        return z, items, R, np.array(F, np.float32), np.array(Y), np.array(ids), E

    zt, it_t, Rt, Ft, Yt, Lt, _ = table(a.train)
    zh, it_h, Rh, Fh, Yh, Lh, E = table(a.samples)
    mu, sd = Ft.mean(0), Ft.std(0) + 1e-5
    dev = "cuda"
    # ordinal head: P(k >= j) for j = 1..4
    net = torch.nn.Sequential(torch.nn.Linear(Ft.shape[1], 128), torch.nn.GELU(), torch.nn.Dropout(0.2),
                              torch.nn.Linear(128, 4)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    x = torch.tensor((Ft - mu) / sd, device=dev)
    y = torch.tensor(np.stack([(Yt >= j) for j in range(1, 5)], 1).astype(np.float32), device=dev)
    msk = torch.tensor(np.stack([(Lt >= j) | (Yt >= j) for j in range(1, 5)], 1).astype(np.float32), device=dev)
    for _ in range(a.epochs):
        perm = torch.randperm(len(x), device=dev)
        for b in range(0, len(x), 128):
            j = perm[b:b + 128]
            l = torch.nn.functional.binary_cross_entropy_with_logits(net(x[j] + 0.1 * torch.randn_like(x[j])), y[j], reduction="none")
            loss = (l * msk[j]).sum() / msk[j].sum()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        P = torch.sigmoid(net(torch.tensor((Fh - mu) / sd, device=dev))).cpu().numpy()

    # simulate: at each call choose a horizon; the next call happens after that many windows
    look = {(int(Rh["ep"][i]), int(Rh["j"][i]), int(Rh["k"][i])): i for i in range(len(Rh["ep"]))}
    ep_of = np.array([it["episode"] for it in it_h])
    cidx = {(int(e), j): c for e in np.unique(ep_of) for j, c in enumerate(np.flatnonzero(ep_of == e))}

    def run(choose):
        errs, calls, n_total, grip = [], 0, 0, 0
        for e in np.unique(ep_of):
            n = int((ep_of == e).sum()); j = 0
            while j < n:
                c = cidx[(int(e), j)]; h = max(0, min(int(choose(c)), 4, n - 1 - j))
                calls += 1
                for k in range(h + 1):
                    i = look[(int(e), j + k, k)]
                    errs.append(Rh["err"][i]); grip += int(Rh["grip"][i] > 0.3)
                j += h + 1
            n_total += n
        return {"calls_frac": round(calls / n_total, 3), "err": round(float(np.mean(errs)), 4), "grip_conflicts": grip}

    rep = {"eps": a.eps, "heldout_calls": len(it_h), "label_dist_train": np.bincount(Yt, minlength=5).tolist(),
           "label_dist_heldout": np.bincount(Yh, minlength=5).tolist(),
           "fixed": {f"h{h}": run(lambda c, h=h: h) for h in range(5)},
           "oracle": run(lambda c: Yh[c]), "classifier": [], "spread_rule": []}
    for th in (0.5, 0.6, 0.7, 0.8, 0.9):
        rep["classifier"].append({"p_min": th, **run(lambda c, th=th: int(np.sum(np.cumprod(P[c] > th))))})
    sp1 = Fh[:, 1] / 30  # spread of the first reused window
    for q in (0.3, 0.5, 0.7):
        t = np.quantile(sp1, q)
        rep["spread_rule"].append({"q": q, **run(lambda c, t=t: int(sum(np.cumprod(Fh[c, 1:5] / 30 < t)))) })
    print(json.dumps({k: v for k, v in rep.items()}, indent=1))
    json.dump(rep, open(a.out, "w"), indent=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DATA)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spread"); s.add_argument("--samples", default=f"{OUT}/calls_run5.npz")
    s.add_argument("--out", default=f"{OUT}/spread_run5.json")
    h = sub.add_parser("horizon"); h.add_argument("--samples", default=f"{OUT}/calls_run5.npz")
    h.add_argument("--train", default=f"{OUT}/calls_run5_train.npz"); h.add_argument("--out", default=f"{OUT}/horizon_run5.json")
    h.add_argument("--eps", type=float, default=0.02); h.add_argument("--epochs", type=int, default=60)
    pa = sub.add_parser("partial"); pa.add_argument("--ckpt", required=True); pa.add_argument("--out", default=f"{OUT}/partial_run5.json")
    pa.add_argument("--max-eps", type=int, default=18)
    a = ap.parse_args(argv)
    {"spread": spread, "horizon": horizon, "partial": partial}[a.cmd](a)
    return 0



def partial(a):
    """Partial calls: keep the VLM prefix (image + instruction + state tokens) of an earlier call and rerun only the
    action expert's denoising, re-anchored to the current joint state (actions are relative). Also 1 and 2 steps.
    Per call t on held-out episodes: fresh prefix vs prefix from t-6 / t-12, at 3 denoising steps; fresh at 1/2/3/10.
    Times prefix and denoise separately (uncompiled, n=2)."""
    import copy
    import time

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    from .gen_jev import heldout
    from .pi05_samples import Sampler, run_prefix
    ds = LeRobotDataset(repo_id=os.path.basename(a.dataset), root=a.dataset)
    E = episodes(a.dataset)
    eps = sorted(heldout())[:a.max_eps]
    s = Sampler(a.ckpt); torch = s.torch; pol, cfg, model = s.p.policy, s.cfg, s.model
    adim = cfg.output_features["action"].shape[0]

    def prefix(item, task):
        b = s.batch(item, task)
        with torch.inference_mode():
            images, masks = pol._preprocess_images(b)
            return run_prefix(model, images, masks, b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK])

    def denoise(pm, kv, steps, state, n=2, seed=0):
        g = torch.Generator(device=s.p.device).manual_seed(seed)
        x = torch.randn((n, cfg.chunk_size, cfg.max_action_dim), generator=g, device=s.p.device)
        kv = copy.deepcopy(kv); kv.batch_repeat_interleave(n); pmn = pm.expand(n, -1)
        dt = -1.0 / steps
        with torch.inference_mode():
            for k in range(steps):
                t = torch.tensor(1.0 + k * dt, dtype=torch.float32, device=x.device).expand(n)
                x = x + dt * model.denoise_step(prefix_pad_masks=pmn, past_key_values=kv, x_t=x, timestep=t)
            x = s.p.post(x[:, :, :adim])
        return np.stack([s.p.absolute(c, state) for c in x.float().cpu().numpy()])

    keys = ["fresh10", "fresh3", "fresh2", "fresh1", "stale6_3", "stale12_3", "stale6_10"]
    out = {k: [] for k in keys}; rows, tp, td = [], [], []
    for e in eps:
        task, lo, hi = E[e]
        sub = ds.hf_dataset.select(range(lo, hi))
        st = np.asarray(sub["observation.state"], np.float32); act = np.asarray(sub["action"], np.float32)
        cache = {}
        for t in range(0, len(st) - 50, 6):
            x = ds[lo + t]
            it = {"state": st[t], "images": {c: (x[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255)
                                             .astype(np.uint8) for c in ("base", "wrist")}}
            torch.cuda.synchronize(); t0 = time.perf_counter()
            pm, kv = prefix(it, task); torch.cuda.synchronize(); t1 = time.perf_counter()
            out["fresh3"].append(denoise(pm, kv, 3, st[t])); torch.cuda.synchronize(); t2 = time.perf_counter()
            tp.append(t1 - t0); td.append(t2 - t1)
            out["fresh10"].append(denoise(pm, kv, 10, st[t]))
            out["fresh2"].append(denoise(pm, kv, 2, st[t])); out["fresh1"].append(denoise(pm, kv, 1, st[t]))
            cache[t] = (pm, kv)
            for lag, key in ((6, "stale6_3"), (12, "stale12_3")):
                p_old = cache.get(t - lag, (pm, kv))
                out[key].append(denoise(*p_old, 3, st[t]))
            out["stale6_10"].append(denoise(*cache.get(t - 6, (pm, kv)), 10, st[t]))
            cache.pop(t - 12, None)
            rows.append({"episode": e, "frame": t, "task": task, "has_lag6": t >= 6, "has_lag12": t >= 12})
        print(f"episode {e}: {len(rows)} calls; prefix {1000 * np.median(tp):.0f} ms, 3-step denoise n=2 {1000 * np.median(td):.0f} ms", flush=True)
        globals().setdefault("_acts", {})[e] = act
        globals().setdefault("_sts", {})[e] = st
    acts = globals()["_acts"]
    demo = np.stack([acts[r["episode"]][r["frame"]:r["frame"] + K] for r in rows])
    rep = {"calls": len(rows), "episodes": eps, "prefix_ms": round(1000 * float(np.median(tp)), 1),
           "denoise3_n2_ms": round(1000 * float(np.median(td)), 1)}
    m6 = np.array([r["has_lag6"] for r in rows]); m12 = np.array([r["has_lag12"] for r in rows])
    ep = np.array([r["episode"] for r in rows])
    # reuse baseline: the chunk from t-6, steps 6..21 (what a skip executes), vs the demo at t
    reuse = []
    for i, r in enumerate(rows):
        j = i - 1 if r["has_lag6"] else i
        c = out["fresh10"][j][0]; off = 6 if r["has_lag6"] else 0
        w = c[off:off + K]
        if len(w) < K:
            w = np.concatenate([w, w[-1:].repeat(K - len(w), 0)])
        reuse.append(w)
    reuse = np.stack(reuse)
    for k in keys + ["reuse6"]:
        C = reuse[:, None] if k == "reuse6" else np.stack(out[k])
        d = dist(C[:, :1], demo[:, None])[:, 0]
        ref = dist(np.stack(out["fresh10"])[:, :1], demo[:, None])[:, 0]
        mask = m12 if "12" in k else m6
        rep[k] = {"err": round(float(d[mask].mean()), 4), "fresh10_same_calls": round(float(ref[mask].mean()), 4),
                  "dev_vs_fresh10": round(float(np.sqrt(((C[mask, 0, :K, :6] - np.stack(out["fresh10"])[mask, 0, :K, :6]) ** 2).mean((-1, -2))).mean()), 4)}
        diff = {int(e_): float((d - ref)[mask & (ep == e_)].mean()) for e_ in np.unique(ep)}
        rep[k]["episodes_worse_than_fresh10"] = int(sum(v > 0 for v in diff.values()))
    np.savez_compressed(a.out.replace(".json", "_chunks.npz"), **{k: np.stack(v).astype(np.float32) for k, v in out.items()},
                        **{f"act_{e}": acts[e] for e in eps}, **{f"st_{e}": globals()["_sts"][e] for e in eps}, meta=json.dumps({"items": rows, "stride": 6}))
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    raise SystemExit(main())
