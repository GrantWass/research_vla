"""JEV-style verifier and call skipping on the generalist data (2026-11-29, generalist/JEV.md).

The cube verifier (verifier.py v2) has no language input, but in the generalist the same image is valid for
"push the cube left" and "push the cube right". v4 adds the task (an id + bag of words) and a hard negative per
frame: other tasks' demo chunks from the nearest arm state. Trained on demos only (no policy samples), on the
training episodes of run 5; generalist/heldout.json holds out whole episodes that run 5 never saw.

feats    DINOv2-small grid-4 features of every --every-th frame (both cameras), cached by dataset index
train    task-conditioned head (--notask trains the same head blind to the task: the ablation)
demo     held-out demo-derived candidates: is the demo chunk ranked above other tasks' chunks?
sample   run 5 on held-out frames, a call every 6 frames: 16 noises at scale 1 and 0.5 (10 denoising steps)
         and the scale-1 noises again at 3 steps (the cheap call)
select   single / random / medoid / v4 / v4-notask / oracle per skill, paired bootstrap over episodes
skip     skip_eval.analyze on the same calls (10-step and 3-step chunks); JEV-lite's cube phase gate is off

All results are offline and open loop (the frames follow the demo, not the policy).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np

from .verifier import K, candidates, chunk_feat, dist, episode_actions, frame_feats

DATA = "demos/generalist_v2_1w_pi05"
HELD = "generalist/heldout.json"
OUT = "outputs/gen_jev"


def heldout() -> set[int]:
    return set(json.load(open(HELD))["heldout"])


def episodes(dataset: str):
    """{episode: (task, from_idx, to_idx)}"""
    import glob

    import pandas as pd
    df = pd.concat(pd.read_parquet(f, columns=["episode_index", "tasks", "dataset_from_index", "dataset_to_index"])
                   for f in glob.glob(os.path.join(dataset, "meta/episodes/*/*.parquet")))
    return {int(r.episode_index): (str(r.tasks[0]), int(r.dataset_from_index), int(r.dataset_to_index))
            for r in df.itertuples()}


def skill(task: str) -> str:
    t = task.lower()
    if "on top" in t:
        return "stack"
    for k in ("push", "put down", "set", "take", "next to", "drop", "pick up", "in the bowl"):
        if k in t:
            return {"set": "put down", "drop": "put down"}.get(k, k)
    return "other"


class Vocab:
    def __init__(self, tasks):
        self.tasks = sorted(set(tasks))
        self.words = sorted({w for t in self.tasks for w in re.findall(r"[a-z']+", t.lower())})

    def tid(self, task: str) -> int:
        return self.tasks.index(task) if task in self.tasks else len(self.tasks)

    def bow(self, task: str) -> np.ndarray:
        v = np.zeros(len(self.words), np.float32)
        for w in re.findall(r"[a-z']+", task.lower()):
            if w in self.words:
                v[self.words.index(w)] = 1
        return v


def build(in_img, n_task, n_word, hidden=512):
    import torch.nn as nn

    class TaskHead(nn.Module):
        def __init__(s):
            super().__init__()
            s.img = nn.Sequential(nn.LayerNorm(in_img), nn.Linear(in_img, hidden), nn.GELU())
            s.task = nn.Embedding(n_task + 1, hidden)  # last row = no task
            s.words = nn.Linear(n_word, hidden, bias=False)
            s.act = nn.Sequential(nn.Linear(35 + 13, hidden), nn.GELU())
            s.out = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

        def forward(s, x, st, c, tid, bow):
            import torch
            h = s.img(x) + s.task(tid) + s.words(bow)
            a = s.act(torch.cat([c, st[:, None].expand(-1, c.shape[1], -1)], -1))
            return s.out(h[:, None] * a).squeeze(-1)

    return TaskHead()


def load(model_dir, dev="cuda"):
    import torch
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    v = Vocab(cfg["tasks"])
    h = build(cfg["in_img"], len(v.tasks), len(v.words), cfg["hidden"])
    h.load_state_dict(torch.load(os.path.join(model_dir, "head.pt"), map_location="cpu"))
    return h.to(dev).eval(), v, cfg


def frame_items(dataset, eps, every):
    E = episodes(dataset)
    return [{"idx": i, "episode": e, "frame": i - E[e][1], "task": E[e][0]}
            for e in sorted(eps) for i in range(E[e][1], E[e][2], every)]


# ---------------------------------------------------------------- features
def feats(a):
    E = episodes(a.dataset)
    items = frame_items(a.dataset, E.keys(), a.every)
    t0 = time.time()
    frame_feats(items, a.dataset, a.cache)
    print(f"{len(items)} frames, {time.time() - t0:.0f} s -> {a.cache}", flush=True)


# ---------------------------------------------------------------- candidates
class OtherTasks:
    """Nearest-state demo chunks from other tasks (the hard negative: same scene, wrong instruction)."""

    def __init__(self, acts, E, eps, every=4):
        rows = [(e, f) for e in eps for f in range(0, len(acts[e][0]) - 1, every)]
        self.e = np.array([r[0] for r in rows]); self.f = np.array([r[1] for r in rows])
        self.s = np.stack([acts[e][1][f, :7] for e, f in rows])
        self.task = np.array([E[e][0] for e in self.e])
        self.acts = acts

    def __call__(self, state, task, n=3, exclude_ep=None):
        d = np.sqrt(((self.s - state[:7]) ** 2).sum(1))
        d[(self.task == task) | (self.e == exclude_ep)] = np.inf
        out, seen = [], set()
        for i in np.argsort(d):
            if self.task[i] in seen or not np.isfinite(d[i]):
                continue
            seen.add(self.task[i])
            a2, s2 = self.acts[self.e[i]]
            f2 = self.f[i]
            w = a2[np.minimum(np.arange(f2, f2 + K), len(a2) - 1)]
            out.append(w - s2[f2, None, :7] * np.r_[np.ones(6), 0] + np.r_[state[:6], 0] * np.ones((K, 1)))
            if len(out) == n:
                break
        return out


M_BASE, N_OTHER = 17, 3


def make_cands(rng, acts, other, e, f, task):
    st = acts[e][1][f]
    c = candidates(rng, acts, e, f, st)[:M_BASE]
    if len(c) < M_BASE:
        c = np.concatenate([c, c[-1:].repeat(M_BASE - len(c), 0)])
    o = other(st, task, N_OTHER, exclude_ep=e)
    while len(o) < N_OTHER:
        o.append(c[-1])
    c = np.concatenate([c, np.stack(o)])
    return c.astype(np.float32), st


def dataset_tensors(items, acts, other, seed):
    rng = np.random.default_rng(seed)
    C, D, S = [], [], []
    for it in items:
        c, st = make_cands(rng, acts, other, it["episode"], it["frame"], it["task"])
        C.append(chunk_feat(c, st[None].repeat(len(c), 0))); D.append(dist(c, c[0][None])); S.append(st)
    return np.stack(C).astype(np.float32), np.stack(D).astype(np.float32), np.stack(S).astype(np.float32)


# ---------------------------------------------------------------- train / demo eval
def train(a):
    import torch
    E = episodes(a.dataset); H = heldout()
    acts = episode_actions(a.dataset)
    tr_eps = [e for e in E if e not in H]
    voc = Vocab([E[e][0] for e in E])
    z = np.load(a.cache)
    have = set(z["idx"].tolist())
    items = [it for it in frame_items(a.dataset, tr_eps, a.every) if it["idx"] in have]
    X = frame_feats(items, a.dataset, a.cache)
    other = OtherTasks(acts, E, tr_eps)
    C, D, S = dataset_tensors(items, acts, other, 0)
    # a second candidate draw for the same frames (fresh noise / random episodes) doubles the variety
    C2, D2, _ = dataset_tensors(items, acts, other, 1)
    tid = np.array([voc.tid(it["task"]) for it in items]); bow = np.stack([voc.bow(it["task"]) for it in items])
    if a.notask:
        tid[:] = len(voc.tasks); bow[:] = 0
    dev = "cuda"
    h = build(X.shape[1], len(voc.tasks), len(voc.words), a.hidden).to(dev)
    opt = torch.optim.AdamW(h.parameters(), lr=3e-4, weight_decay=1e-2)
    T = lambda v: torch.tensor(v, device=dev)  # noqa: E731
    Xt, St, Tt, Bt = T(X), T(S), T(tid), T(bow)
    Cs, Ds = [T(C), T(C2)], [T(D), T(D2)]
    n = len(items)
    sk_t = [skill(t) for t in voc.tasks]
    wrong = [[i for i, t in enumerate(voc.tasks) if sk_t[i] != skill(it["task"]) or skill(it["task"]) == "push" and t != it["task"]]
             for it in items]
    L = min(map(len, wrong))
    Wt = T(np.array([np.random.default_rng(i).choice(w, L, replace=False) for i, w in enumerate(wrong)]))
    Bw = T(np.stack([voc.bow(t) for t in voc.tasks] + [np.zeros(len(voc.words), np.float32)]))
    print(f"train {n} frames from {len(tr_eps)} episodes, {len(voc.tasks)} tasks, notask={a.notask}", flush=True)
    for ep in range(a.epochs):
        perm = torch.randperm(n, device=dev); tot = 0
        for b in range(0, n, 256):
            j = perm[b:b + 256]
            k = ep % 2
            ti, bw = Tt[j].clone(), Bt[j].clone()
            drop = torch.rand(len(j), device=dev) < 0.1  # sometimes no task, so the head also works blind
            ti[drop] = len(voc.tasks); bw[drop] = 0
            s = h(Xt[j] + 0.05 * torch.randn_like(Xt[j]), St[j], Cs[k][j], ti, bw)
            tgt = torch.softmax(-Ds[k][j] / a.tau, -1)
            loss = -(tgt * torch.log_softmax(s, -1)).sum(-1).mean()
            if a.swap > 0:  # the demo chunk must score lower under another skill's instruction
                wt = Wt[j, torch.randint(0, Wt.shape[1], (len(j),), device=dev)]
                s_true = h(Xt[j], St[j], Cs[k][j][:, :1], Tt[j], Bt[j])[:, 0]
                s_wrong = h(Xt[j], St[j], Cs[k][j][:, :1], wt, Bw[wt])[:, 0]
                loss = loss + a.swap * torch.nn.functional.softplus(s_wrong - s_true + 1.0).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(j)
        if ep % 5 == 4 or ep == a.epochs - 1:
            print(f"epoch {ep} loss {tot / n:.4f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    torch.save(h.state_dict(), os.path.join(a.out, "head.pt"))
    json.dump({"in_img": int(X.shape[1]), "hidden": a.hidden, "tau": a.tau, "tasks": voc.tasks, "notask": a.notask, "swap": a.swap,
               "train_episodes": tr_eps, "train_frames": n, "every": a.every, "dataset": a.dataset},
              open(os.path.join(a.out, "config.json"), "w"), indent=1)


def score(h, voc, X, S, CF, tasks, blind=False, dev="cuda"):
    import torch
    tid = np.array([len(voc.tasks) if blind else voc.tid(t) for t in tasks])
    bow = np.stack([np.zeros(len(voc.words), np.float32) if blind else voc.bow(t) for t in tasks])
    out = []
    with torch.no_grad():
        for b in range(0, len(X), 128):
            sl = slice(b, b + 128)
            out.append(h(torch.tensor(X[sl], device=dev), torch.tensor(S[sl], device=dev),
                         torch.tensor(CF[sl], device=dev), torch.tensor(tid[sl], device=dev),
                         torch.tensor(bow[sl], device=dev)).cpu().numpy())
    return np.concatenate(out)


def demo_eval(a):
    E = episodes(a.dataset); H = heldout()
    acts = episode_actions(a.dataset)
    items = frame_items(a.dataset, H, a.every)
    X = frame_feats(items, a.dataset, a.cache)
    other = OtherTasks(acts, E, [e for e in E if e not in H])  # negatives from training episodes only
    C, D, S = dataset_tensors(items, acts, other, 123)
    tasks = [it["task"] for it in items]
    rep = {"frames": len(items), "episodes": sorted(H)}
    for name in a.models.split(","):
        h, voc, cfg = load(name)
        for blind in ((True,) if cfg["notask"] else (False, True)):
            sc = score(h, voc, X, S, C, tasks, blind)
            pick = D[np.arange(len(D)), sc.argmax(1)]
            sub = np.r_[0, np.arange(M_BASE, M_BASE + N_OTHER)]  # demo vs the other tasks' chunks only
            key = os.path.basename(name) + ("_blind" if blind and not cfg["notask"] else "")
            rep[key] = {"picked_dist": round(float(pick.mean()), 4), "demo_top1": round(float((sc.argmax(1) == 0).mean()), 3),
                        "demo_beats_other_tasks": round(float((sc[:, sub].argmax(1) == 0).mean()), 3),
                        "by_skill": {}}
            sk = np.array([skill(t) for t in tasks])
            for s_ in sorted(set(sk)):
                m = sk == s_
                rep[key]["by_skill"][s_] = {"n": int(m.sum()), "demo_beats_other_tasks":
                                            round(float((sc[m][:, sub].argmax(1) == 0).mean()), 3)}
    rep["random_picked_dist"] = round(float(D.mean()), 4)
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(a.out, "w"), indent=1)


# ---------------------------------------------------------------- policy samples
def sample(a):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from .pi05_samples import Sampler, sample_shared
    ds = LeRobotDataset(repo_id=os.path.basename(a.dataset), root=a.dataset)
    E = episodes(a.dataset)
    eps = sorted(heldout()) if a.episodes == "heldout" else [int(e) for e in a.episodes.split(",")]
    s = Sampler(a.ckpt)
    torch = s.torch
    pol, cfg = s.p.policy, s.cfg
    adim = cfg.output_features["action"].shape[0]

    def draw(item, task, scale, seed, steps):
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
        b = s.batch(item, task)
        g = torch.Generator(device=s.p.device).manual_seed(seed)
        noise = scale * torch.randn((a.n, cfg.chunk_size, cfg.max_action_dim), generator=g, device=s.p.device)
        with torch.inference_mode():
            images, masks = pol._preprocess_images(b)
            x = sample_shared(s.model, images, masks, b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK], noise, steps)
            x = s.p.post(x[:, :, :adim])
        x = x.float().cpu().numpy()
        return np.stack([s.p.absolute(c, item["state"]) for c in x])[:, :a.H]

    rows, c10, c05, c3, arrays, lat = [], [], [], [], {}, {"10": [], "3": []}
    for e in eps:
        task, lo, hi = E[e]
        sub = ds.hf_dataset.select(range(lo, hi))
        st = np.asarray(sub["observation.state"], np.float32); act = np.asarray(sub["action"], np.float32)
        arrays[f"st_{e}"], arrays[f"act_{e}"] = st, act
        for t in range(0, len(st) - a.H, a.stride):
            x = ds[lo + t]
            it = {"state": st[t], "images": {c: (x[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255)
                                             .astype(np.uint8) for c in ("base", "wrist")}}
            if a.swap:  # half the noises under the true task, half under another task's instruction
                wrong = swap_task(task, E, t)
                c10.append(np.concatenate([draw(it, task, 1.0, 0, 10)[: a.n // 2], draw(it, wrong, 1.0, 0, 10)[: a.n // 2]]))
                rows.append({"episode": e, "frame": t, "idx": lo + t, "task": task, "wrong": wrong})
                continue
            t0 = time.perf_counter(); c10.append(draw(it, task, 1.0, 0, 10)); torch.cuda.synchronize()
            lat["10"].append(time.perf_counter() - t0)
            if not a.quick:
                c05.append(draw(it, task, 0.5, 1, 10))
                t0 = time.perf_counter(); c3.append(draw(it, task, 1.0, 0, 3)); torch.cuda.synchronize()
                lat["3"].append(time.perf_counter() - t0)
            rows.append({"episode": e, "frame": t, "idx": lo + t, "task": task})
        print(f"episode {e} ({task}): {len(st)} frames, {len(rows)} calls so far", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    extra = {} if a.quick else {"c05": np.stack(c05).astype(np.float32), "c3": np.stack(c3).astype(np.float32)}
    np.savez_compressed(a.out, c10=np.stack(c10).astype(np.float32), **extra, **arrays,
                        meta=json.dumps({"items": rows, "stride": a.stride, "n": a.n, "H": a.H, "ckpt": a.ckpt,
                                         "latency_ms_median_n16": {k: 1000 * float(np.median(v)) for k, v in lat.items() if v}}))


def train6(a):
    """v6: fine-tune v4 on run 5's own samples from training episodes, half drawn under the true instruction and half
    under another task's. Candidates = demo + hold still + the 16 samples, target softmax(-d/tau): the wrong-prompt
    samples teach which motion the instruction asks for in this exact scene."""
    import torch
    z = np.load(a.samples, allow_pickle=True)
    items = json.loads(str(z["meta"]))["items"]
    P = z["c10"][:, :, :K]
    demo = np.stack([z[f"act_{it['episode']}"][it["frame"]:it["frame"] + K] for it in items])
    state = np.stack([z[f"st_{it['episode']}"][it["frame"]] for it in items]).astype(np.float32)
    hold = np.repeat(state[:, None, :7], K, 1)[:, None]
    cands = np.concatenate([demo[:, None], hold, P], 1)
    D = dist(cands, demo[:, None]).astype(np.float32)
    CF = chunk_feat(cands, state[:, None].repeat(cands.shape[1], 1)).astype(np.float32)
    X = frame_feats(items, a.dataset, a.cache)
    h, voc, cfg = load(a.init)
    h.train()
    dev = "cuda"
    T = lambda v: torch.tensor(v, device=dev)  # noqa: E731
    Xt, St, Ct, Dt = T(X), T(state), T(CF), T(D)
    tid = T(np.array([voc.tid(it["task"]) for it in items])); bow = T(np.stack([voc.bow(it["task"]) for it in items]))
    opt = torch.optim.AdamW(h.parameters(), lr=a.lr, weight_decay=1e-2)
    half = P.shape[1] // 2
    print(f"{len(items)} frames; wrong-prompt samples mean d {D[:, 2 + half:].mean():.4f} vs true {D[:, 2:2 + half].mean():.4f}", flush=True)
    for ep in range(a.epochs):
        perm = torch.randperm(len(items), device=dev); tot = 0
        for b in range(0, len(items), 64):
            j = perm[b:b + 64]
            sc = h(Xt[j] + 0.05 * torch.randn_like(Xt[j]), St[j], Ct[j], tid[j], bow[j])
            loss = -(torch.softmax(-Dt[j] / cfg["tau"], -1) * torch.log_softmax(sc, -1)).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(j)
        print(f"epoch {ep} loss {tot / len(items):.4f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    torch.save(h.state_dict(), os.path.join(a.out, "head.pt"))
    json.dump({**cfg, "init": a.init, "from_samples": a.samples, "lr": a.lr, "epochs": a.epochs},
              open(os.path.join(a.out, "config.json"), "w"), indent=1)


def done(a):
    """Subtask-done detector: DINOv2 frame + task words -> P(the demo ends within --horizon frames).
    Trained on training episodes, scored on held-out: how many frames before the demo's end it fires (calls saved
    vs running to the step cap) and how often it fires too early."""
    import torch
    E = episodes(a.dataset); H = heldout()
    voc = Vocab([t for t, *_ in E.values()])
    z = np.load(a.cache); idx = z["idx"]; Xall = z["X"]
    pos = {int(i): n for n, i in enumerate(idx)}
    def rows(eps):
        R = []
        for e in eps:
            t, lo, hi = E[e]
            for i in range(lo, hi, a.every):
                if i in pos:
                    R.append((e, i - lo, hi - lo, t, pos[i]))
        return R
    def feats(R):
        return np.concatenate([Xall[[r[4] for r in R]], np.stack([voc.bow(r[3]) for r in R]),
                               np.array([[r[1] / 900.0] for r in R], np.float32)], 1).astype(np.float32)
    Rt, Rh = rows([e for e in E if e not in H]), rows(sorted(H))
    Ft, Fh = feats(Rt), feats(Rh)
    yt = np.array([r[2] - r[1] <= a.horizon for r in Rt], np.float32)
    mu, sd = Ft.mean(0), Ft.std(0) + 1e-5
    dev = "cuda"
    net = torch.nn.Sequential(torch.nn.Linear(Ft.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.3), torch.nn.Linear(256, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    x, y = torch.tensor((Ft - mu) / sd, device=dev), torch.tensor(yt, device=dev)
    w = torch.tensor((1 - yt.mean()) / yt.mean(), device=dev)
    for _ in range(a.epochs):
        perm = torch.randperm(len(x), device=dev)
        for b in range(0, len(x), 256):
            j = perm[b:b + 256]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x[j] + 0.1 * torch.randn_like(x[j])).squeeze(-1), y[j], pos_weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(torch.tensor((Fh - mu) / sd, device=dev)).squeeze(-1)).cpu().numpy()
    rep = {"horizon": a.horizon, "every": a.every, "train_frames": len(Rt), "heldout_episodes": len(H), "thresholds": []}
    for th in (0.5, 0.7, 0.8, 0.9, 0.95):
        per = []
        for e in sorted(H):
            m = [k for k, r in enumerate(Rh) if r[0] == e]
            n = Rh[m[0]][2]
            run = 0; fire = None
            for k in m:  # fire after 3 consecutive positives (~0.4 s), like the hover stop's settle time
                run = run + 1 if p[k] > th else 0
                if run >= 3:
                    fire = Rh[k][1]; break
            per.append({"episode": e, "skill": skill(E[e][0]), "len": n, "fires_at": fire,
                        "early_by": None if fire is None else n - fire})
        early = [x["early_by"] for x in per if x["early_by"] is not None]
        rep["thresholds"].append({"p_min": th, "fired": len(early), "of": len(per),
                                  "median_frames_before_end": float(np.median(early)) if early else None,
                                  "too_early_(>90 frames)": int(sum(x > 90 for x in early)), "episodes": per})
    for r in rep["thresholds"]:
        print({k: v for k, v in r.items() if k != "episodes"})
    json.dump(rep, open(a.out, "w"), indent=1)


def swap_task(task, E, seed):
    tasks = sorted({t for t, *_ in E.values()} - {task})
    same = [t for t in tasks if skill(t) == skill(task)]
    pool = same if same else tasks
    return pool[seed % len(pool)]


def boot(diff_by_ep, n=2000, seed=0):
    v = np.array(list(diff_by_ep.values()))
    r = np.random.default_rng(seed)
    m = np.array([v[r.integers(0, len(v), len(v))].mean() for _ in range(n)])
    return {"mean": round(float(v.mean()), 5), "ci95": [round(float(np.percentile(m, 2.5)), 5), round(float(np.percentile(m, 97.5)), 5)],
            "episodes_better": int((v < 0).sum()), "episodes": len(v)}


def select(a):
    z = np.load(a.samples, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    items = meta["items"]
    F = len(items)
    demo = np.stack([z[f"act_{it['episode']}"][it["frame"]:it["frame"] + K] for it in items])
    state = np.stack([z[f"st_{it['episode']}"][it["frame"]] for it in items])
    X = frame_feats(items, a.dataset, a.cache)
    tasks = [it["task"] for it in items]
    ep = np.array([it["episode"] for it in items]); sk = np.array([skill(t) for t in tasks])
    pools = {"s1": z["c10"], "s05": z["c05"], "s1+s05": np.concatenate([z["c10"], z["c05"]], 1), "3step": z["c3"]}
    models = [(m, *load(m)) for m in a.models.split(",")]
    g0 = state[:, 6]
    demo_closes = demo[..., 6].min(-1) < 0.6 * g0
    rep = {"frames": F, "episodes": int(len(set(ep))), "latency_ms_median_n16": meta.get("latency_ms_median_n16"), "pools": {}}
    for pname, P in pools.items():
        d = dist(P, demo[:, None])  # (F, N)
        cf = chunk_feat(P[:, :, :K], state[:, None].repeat(P.shape[1], 1)).astype(np.float32)
        picks = {"single": np.zeros(F, int), "oracle": d.argmin(1)}
        picks["medoid"] = np.array([dist(c[:, None], c[None]).mean(1).argmin() for c in P])
        for name, h, voc, cfg in models:
            base = os.path.basename(name)
            picks[base] = score(h, voc, X, state, cf, tasks, cfg["notask"]).argmax(1)
            if not cfg["notask"]:
                picks[base + "_blind"] = score(h, voc, X, state, cf, tasks, True).argmax(1)
        r = {"random": round(float(d.mean()), 4)}
        closes = P[..., 6].min(-1) < 0.6 * g0[:, None]
        single_ep = {e: d[ep == e, 0].mean() for e in np.unique(ep)}
        for k, p in picks.items():
            pk = d[np.arange(F), p]
            cl = closes[np.arange(F), p]
            r[k] = {"err": round(float(pk.mean()), 4),
                    "close_when_demo_closes": round(float(cl[demo_closes].mean()), 3) if demo_closes.any() else None,
                    "false_close": round(float(cl[~demo_closes].mean()), 3),
                    "by_skill": {s_: round(float(pk[sk == s_].mean()), 4) for s_ in sorted(set(sk))}}
            if k != "single":
                r[k]["vs_single_boot"] = boot({e: pk[ep == e].mean() - single_ep[e] for e in single_ep})
        r["single_10step_ref"] = round(float(dist(z["c10"][:, :1], demo[:, None]).mean()), 4)
        rep["pools"][pname] = r
    print(json.dumps({p: {k: (v["err"] if isinstance(v, dict) else v) for k, v in r.items()} for p, r in rep["pools"].items()}, indent=1))
    json.dump(rep, open(a.out, "w"), indent=1)


def skip(a):
    """skip_eval.analyze on our calls, with DINOv2 features for the image signal and the cube phase gate off."""
    from . import skip_eval
    from .jevlite_data import PHASES
    z = np.load(a.samples, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    items = meta["items"]
    X = frame_feats(items, a.dataset, a.cache)
    skip_eval.lite_signals = lambda its, ds, cache: (X, np.zeros((len(its), len(PHASES)), np.float32))
    arr = {k: z[k] for k in z.files if k.startswith(("st_", "act_"))}
    for key in ("c10", "c3"):
        tmp = os.path.join(os.path.dirname(a.out), f"skipcalls_{key}.npz")
        np.savez(tmp, chunks=z[key][:, :2], **arr,
                 meta=json.dumps({"items": items, "stride": meta["stride"], "H": meta["H"], "segments": {}, "ckpt": meta["ckpt"]}))
        skip_eval.analyze(argparse.Namespace(samples=tmp, out=a.out.replace(".json", f"_{key}.json"), dataset=a.dataset, kmax=4))


def skip_records(z, X, voc, kmax=4, key="c10"):
    """One row per (call, chunk age k>=1): features a cheap judge sees, and how far the old chunk's next window
    is from a fresh call's (dev) and from the demo (err). Fresh (k=0) rows give the no-skip reference."""
    meta = json.loads(str(z["meta"])); items, E = meta["items"], meta["stride"]
    C = z[key]
    ep = np.array([it["episode"] for it in items])
    rows = []
    for e in np.unique(ep):
        cs = np.flatnonzero(ep == e)
        st, act = z[f"st_{e}"], z[f"act_{e}"]
        for j, c in enumerate(cs):
            t = items[c]["frame"]; fresh = C[c, 0, :E]; demo = act[t:t + E]
            for k in range(0, min(j, kmax) + 1):
                old = cs[j - k]
                win = C[old, 0, k * E:(k + 1) * E]
                plan = C[old, 0, k * E - 1, :6] if k else st[t, :6]
                rows.append(dict(ep=int(e), j=j, k=k, c=int(c), old=int(old), task=items[c]["task"],
                                 dev=float(np.sqrt(((win[:, :6] - fresh[:, :6]) ** 2).mean())),
                                 err=float(np.sqrt(((win[:, :6] - demo[:, :6]) ** 2).mean())),
                                 grip=float(np.abs(win[:, 6] - fresh[:, 6]).max()),
                                 plan=float(np.sqrt(((st[t, :6] - plan) ** 2).mean())),
                                 gmove=float(np.ptp(win[:, 6])) if k else 0.0,
                                 speed=float(np.abs(np.diff(win[:, :6], axis=0)).mean())))
    R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    img = np.array([1 - Xn[r["c"]] @ Xn[r["old"]] for r in rows])
    scal = np.stack([img, R["plan"] * 10, R["gmove"], R["speed"] * 100, R["k"]], 1).astype(np.float32)
    bow = np.stack([voc.bow(t) for t in R["task"]])
    F = np.concatenate([X[R["c"]], X[R["c"]] - X[R["old"]], bow, scal], 1).astype(np.float32)
    return R, F, (bow, scal)


def simulate(R, decide, kmax=4):
    look = {(int(R["ep"][i]), int(R["j"][i]), int(R["k"][i])): i for i in range(len(R["ep"]))}
    out = []
    for e in np.unique(R["ep"]):
        n, k = int(((R["ep"] == e) & (R["k"] == 0)).sum()), 0
        for j in range(n):
            if j and k + 1 <= kmax and decide(look[(int(e), j, k + 1)]):
                k += 1
            else:
                k = 0
            out.append(look[(int(e), j, k)])
    o = np.array(out)
    return {"skip": round(float((R["k"][o] > 0).mean()), 3), "err": round(float(R["err"][o].mean()), 4),
            "dev": round(float(R["dev"][o].mean()), 4), "grip_conflicts": int((R["grip"][o] > 0.3).sum())}


def judge(a):
    """JEV-like skip classifier: DINOv2 frame + change since the chunk's call + task words + plan tracking ->
    P(old chunk within --eps of a fresh call). Trained on run 5's training-episode calls, scored on held-out."""
    import torch
    voc = Vocab([t for t, *_ in episodes(a.dataset).values()])
    zt, zh = np.load(a.train, allow_pickle=True), np.load(a.samples, allow_pickle=True)
    Xt = frame_feats(json.loads(str(zt["meta"]))["items"], a.dataset, a.cache)
    Xh = frame_feats(json.loads(str(zh["meta"]))["items"], a.dataset, a.cache)
    Rt, Ft, (bt, st_) = skip_records(zt, Xt, voc); Rh, Fh, (bh, sh) = skip_records(zh, Xh, voc)
    if a.inputs != "full":  # slim judges: the full DINOv2 grid overfits ~2k training calls
        Ft, Fh = np.concatenate([bt, st_], 1), np.concatenate([bh, sh], 1)
        if a.inputs.startswith("pca"):
            k = int(a.inputs[3:]); mu0 = Xt.mean(0)
            V = np.linalg.svd(Xt - mu0, full_matrices=False)[2][:k].T
            Pt, Ph = (Xt - mu0) @ V, (Xh - mu0) @ V
            Ft = np.concatenate([Ft, Pt[Rt["c"]], Pt[Rt["c"]] - Pt[Rt["old"]]], 1).astype(np.float32)
            Fh = np.concatenate([Fh, Ph[Rh["c"]], Ph[Rh["c"]] - Ph[Rh["old"]]], 1).astype(np.float32)
    mt = Rt["k"] > 0
    mu, sd = Ft[mt].mean(0), Ft[mt].std(0) + 1e-5
    dev = "cuda"
    net = torch.nn.Sequential(torch.nn.Linear(Ft.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.2),
                              torch.nn.Linear(256, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    x = torch.tensor((Ft[mt] - mu) / sd, device=dev); y = torch.tensor((Rt["dev"][mt] < a.eps).astype(np.float32), device=dev)
    for ep in range(a.epochs):
        perm = torch.randperm(len(x), device=dev)
        for b in range(0, len(x), 256):
            j = perm[b:b + 256]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x[j] + 0.1 * torch.randn_like(x[j])).squeeze(-1), y[j])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(torch.tensor((Fh - mu) / sd, device=dev)).squeeze(-1)).cpu().numpy()
    mh = Rh["k"] > 0
    lab = Rh["dev"][mh] < a.eps
    order = np.argsort(-p[mh]); auc = float(np.mean([(p[mh][lab][:, None] > p[mh][~lab][None]).mean()])) if lab.any() and (~lab).any() else None
    plan_auc = float((( -Rh["plan"][mh][lab])[:, None] > (-Rh["plan"][mh][~lab])[None]).mean())
    rep = {"train_calls": int((Rt["k"] == 0).sum()), "heldout_calls": int((Rh["k"] == 0).sum()), "eps": a.eps,
           "pos_rate_train": round(float(y.mean().item()), 3), "auc_judge": round(auc, 3), "auc_plan_only": round(plan_auc, 3),
           "never": simulate(Rh, lambda i: False), "every_2": simulate(Rh, lambda i: Rh["k"][i] < 2),
           "judge": [], "judge_gated": [], "rule_noimg": [], "random": []}
    for th in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9):
        rep["judge"].append({"p_min": th, **simulate(Rh, lambda i, th=th: p[i] > th)})
        rep["judge_gated"].append({"p_min": th, **simulate(Rh, lambda i, th=th: p[i] > th and Rh["gmove"][i] < 0.1)})
    for q in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
        tp = float(np.quantile(Rh["plan"][mh], q))
        rep["rule_noimg"].append({"plan_q": q, **simulate(Rh, lambda i, tp=tp: Rh["plan"][i] < tp and Rh["gmove"][i] < 0.1)})
    coins = np.random.default_rng(0).random(len(Rh["k"]))
    for q in (0.25, 0.4, 0.5, 0.65):
        rep["random"].append({"q": q, **simulate(Rh, lambda i, q=q: coins[i] < q)})
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(a.out, "w"), indent=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DATA)
    ap.add_argument("--cache", default=f"{OUT}/feats_every4.npz")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("feats"); f.add_argument("--every", type=int, default=4)
    t = sub.add_parser("train"); t.add_argument("--out", required=True); t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--tau", type=float, default=0.02); t.add_argument("--hidden", type=int, default=512)
    t.add_argument("--every", type=int, default=4); t.add_argument("--notask", action="store_true")
    t.add_argument("--swap", type=float, default=0.0, help="weight of the task-swap margin loss (v5)")
    d = sub.add_parser("demo"); d.add_argument("--models", required=True); d.add_argument("--out", required=True)
    d.add_argument("--every", type=int, default=4)
    s = sub.add_parser("sample"); s.add_argument("--ckpt", required=True); s.add_argument("--out", required=True)
    s.add_argument("--episodes", default="heldout"); s.add_argument("--stride", type=int, default=6)
    s.add_argument("--swap", action="store_true", help="n/2 noises under the true task + n/2 under another task (v6 data)")
    s.add_argument("--quick", action="store_true", help="only the 10-step scale-1 draw (skip-judge labels)")
    s.add_argument("--n", type=int, default=16); s.add_argument("--H", type=int, default=50)
    se = sub.add_parser("select"); se.add_argument("--samples", required=True); se.add_argument("--models", required=True)
    se.add_argument("--out", required=True)
    sk = sub.add_parser("skip"); sk.add_argument("--samples", required=True); sk.add_argument("--out", required=True)
    j = sub.add_parser("judge"); j.add_argument("--train", required=True); j.add_argument("--samples", required=True)
    j.add_argument("--out", required=True); j.add_argument("--eps", type=float, default=0.02); j.add_argument("--epochs", type=int, default=40)
    j.add_argument("--inputs", default="full", help="full | scalar (task words + cheap signals) | pca<k> (scalar + k image PCs)")
    t6 = sub.add_parser("train6"); t6.add_argument("--samples", required=True); t6.add_argument("--init", required=True)
    t6.add_argument("--out", required=True); t6.add_argument("--epochs", type=int, default=8); t6.add_argument("--lr", type=float, default=1e-4)
    dn = sub.add_parser("done"); dn.add_argument("--out", required=True); dn.add_argument("--horizon", type=int, default=30)
    dn.add_argument("--every", type=int, default=4); dn.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    {"feats": feats, "train": train, "demo": demo_eval, "sample": sample, "select": select, "skip": skip, "judge": judge, "train6": train6, "done": done}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
