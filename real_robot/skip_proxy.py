"""Skip-judge proxy between a run and a policy server (2026-11-30, generalist/JEV.md section "Live").

    python -m real_robot.skip_proxy --upstream ~/.cache/real_robot/generalist.sock \
        --socket ~/.cache/real_robot/generalist_shadow.sock --log outputs/gen_jev/shadow.jsonl

Point voice_agent / runner at --socket instead of the server. Every message is forwarded unchanged.

shadow (default): every call still runs. When the judge would skip, the old chunk stays current and ages (as in
  --act), so skip rates and labels match act mode. Before forwarding, the judge decides whether it *would* have skipped
  (camera-free rule from generalist/JEV.md: the arm is within --plan-tol of where the last fresh chunk planned it to be
  now, and that chunk plans no gripper move over the next --window steps, and the chunk is at most --kmax calls old).
  After the fresh chunk returns, the log records how far the reused window would have been from it (the label). No
  behaviour change: this is the safe first live step.
partial (--partial, upstream = real_robot.partial_policy): on a skip, the server reruns only the denoise on its cached
  prefix, re-anchored to the current state (~26 ms vs ~124 ms client-side, offline error 0.0688 vs reuse 0.0800).
act (--act, needs the owner's OK on the arm): when the judge says skip, answer with the old chunk shifted to now
  instead of calling the server. Saves the GPU call.

Assumes the chunk is in the same joint frame as obs["state"] and starts at the moment of the call, at --hz.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .lerobot_policy import _AUTHKEY


class Judge:
    def __init__(self, plan_tol=0.0287, grip_tol=0.1, window=6, kmax=1, hz=30.0):
        self.plan_tol, self.grip_tol, self.window, self.kmax, self.hz = plan_tol, grip_tol, window, kmax, hz
        self.chunk = self.t0 = None
        self.age = 0

    def reset(self):
        self.chunk = self.t0 = None
        self.age = 0

    def window_now(self, now):
        i = int(round((now - self.t0) * self.hz))
        if self.chunk is None or i + self.window > len(self.chunk):
            return None, i
        return self.chunk[i:i + self.window], i

    def decide(self, state, now):
        """-> (skip?, info). state: (>=7,) joints + gripper in the chunk's frame."""
        if self.chunk is None:
            return False, {"why": "no chunk"}
        win, i = self.window_now(now)
        if win is None:
            return False, {"why": "chunk used up", "i": i}
        plan = self.chunk[max(i - 1, 0), :6]
        err = float(np.sqrt(((np.asarray(state[:6]) - plan) ** 2).mean()))
        gmove = float(np.ptp(win[:, 6]))
        skip = err < self.plan_tol and gmove < self.grip_tol and self.age < self.kmax
        return skip, {"i": i, "plan_err": round(err, 4), "gmove": round(gmove, 3), "age": self.age}

    def fresh(self, chunk, now):
        self.chunk, self.t0, self.age = np.asarray(chunk, np.float64), now, 0

    def reused(self, now):
        """--act: the old chunk from now on, padded with its last row to the length the server returns, so the
        runner sees the same shape. The judge keeps the original chunk and its start time (age + 1)."""
        i = int(round((now - self.t0) * self.hz))
        out = self.chunk[i:]
        out = np.concatenate([out, out[-1:].repeat(len(self.chunk) - len(out), 0)])
        self.age += 1
        return out


def chunk_array(v):
    a = np.asarray(v, np.float64)
    return a.reshape(-1, a.shape[-1])


def serve(a):
    from multiprocessing.connection import Client, Listener

    judge = Judge(a.plan_tol, a.grip_tol, a.window, a.kmax, a.hz)
    embed = None
    if a.embed:  # DINOv2-small grid-4 of both cameras (JEV-lite's features), ~15-25 ms, after the reply is sent
        from .jevlite import Encoder
        enc = Encoder("dinos", grid=4)
        embed = lambda obs: np.concatenate([enc([im]).reshape(-1) for _, im in sorted(obs["images"].items())])  # noqa: E731
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    if os.path.exists(a.socket):
        os.unlink(a.socket)
    with Listener(a.socket, family="AF_UNIX", authkey=_AUTHKEY) as lis:
        print(f"skip proxy ({'partial' if a.partial else 'act' if a.act else 'shadow'}) on {a.socket} -> {a.upstream}, log {a.log}", flush=True)
        while True:
            with lis.accept() as run, Client(a.upstream, family="AF_UNIX", authkey=_AUTHKEY) as up:
                judge.reset(); n = skipped = 0; embeds = []; last_dtype = None
                print("run connected", flush=True)
                while True:
                    try:
                        func, obs = run.recv()
                    except EOFError:
                        break
                    if func != "infer":
                        up.send((func, obs))
                        if func in ("stop", "shutdown"):
                            break
                        run.send(up.recv())
                        continue
                    now = time.monotonic()
                    st = np.asarray(obs["state"], np.float64)
                    skip, info = judge.decide(st, now)
                    rec = {"t": round(time.time(), 3), "instruction": obs.get("instruction"), "skip": skip, **info}
                    if skip and a.partial:  # cheap call: the server reuses its cached prefix (partial_policy)
                        t1 = time.perf_counter()
                        up.send((func, dict(obs, _partial=True)))
                        ok, val = up.recv()
                        rec["call_ms"] = round(1000 * (time.perf_counter() - t1), 1); rec["partial"] = True
                        run.send((ok, val))
                        if ok:
                            age = judge.age
                            judge.fresh(chunk_array(val), now)
                            judge.age = age + 1  # the prefix keeps aging until a full call
                        skipped += 1
                    elif skip and a.act:
                        out = judge.reused(now)
                        run.send((True, out.astype(last_dtype) if last_dtype is not None else out))
                        skipped += 1
                    else:
                        old, _ = judge.window_now(now) if judge.chunk is not None else (None, 0)
                        t1 = time.perf_counter()
                        up.send((func, obs))
                        ok, val = up.recv()
                        rec["call_ms"] = round(1000 * (time.perf_counter() - t1), 1)
                        run.send((ok, val))
                        if ok:
                            c = chunk_array(val)
                            last_dtype = getattr(val, "dtype", None)
                            if old is not None:  # label: reused window vs what the fresh call says
                                w = c[:len(old)]
                                rec["dev"] = round(float(np.sqrt(((old[:, :6] - w[:, :6]) ** 2).mean())), 4)
                                rec["grip_conflict"] = bool(np.abs(old[:, 6] - w[:, 6]).max() > 0.3)
                            rec["start_vs_state"] = round(float(np.sqrt(((c[0, :6] - st[:6]) ** 2).mean())), 4)
                            if skip:  # shadow: act mode would still be running the old chunk; age it
                                judge.age += 1
                            else:
                                judge.fresh(c, now)
                    if a.embed:  # after the reply went out, so it adds no latency to this call
                        rec["call"] = n
                        embeds.append(embed(obs))
                    n += 1
                    with open(a.log, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                if embeds:  # one row per call (same order as the log's "call"): closed-loop camera-judge data
                    path = a.log.replace(".jsonl", "") + f"_emb_{int(time.time())}.npz"
                    np.savez_compressed(path, X=np.stack(embeds).astype(np.float16))
                    print(f"embeddings -> {path}", flush=True)
                print(f"run finished: {n} calls, {skipped} {'partial calls' if a.partial else 'answered from the old chunk'}", flush=True)


def report(a):
    R = [json.loads(l) for l in open(a.log)]
    L = [r for r in R if "dev" in r]
    if not L:
        print("no labelled calls"); return
    sk = np.array([r["skip"] for r in L]); dev = np.array([r["dev"] for r in L])
    out = {"calls": len(R), "labelled": len(L), "would_skip": round(float(sk.mean()), 3),
           "dev_when_skip": round(float(dev[sk].mean()), 4) if sk.any() else None,
           "dev_when_call": round(float(dev[~sk].mean()), 4) if (~sk).any() else None,
           "skip_precision_dev<0.02": round(float((dev[sk] < 0.02).mean()), 3) if sk.any() else None,
           "grip_conflicts_when_skip": int(sum(r.get("grip_conflict", False) for r, s in zip(L, sk) if s)),
           "median_call_ms": float(np.median([r["call_ms"] for r in R if "call_ms" in r])),
           "median_start_vs_state": float(np.median([r["start_vs_state"] for r in R if "start_vs_state" in r]))}
    print(json.dumps(out, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", default=os.path.expanduser("~/.cache/real_robot/generalist.sock"))
    ap.add_argument("--socket", default=os.path.expanduser("~/.cache/real_robot/generalist_shadow.sock"))
    ap.add_argument("--log", default="outputs/gen_jev/shadow.jsonl")
    ap.add_argument("--plan-tol", type=float, default=0.0287, help="rad RMS; 0.0287 = q0.4 offline, ~41%% skipped")
    ap.add_argument("--grip-tol", type=float, default=0.1)
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--kmax", type=int, default=1, help="max consecutive reuses of one chunk")
    ap.add_argument("--hz", type=float, default=30.0)
    ap.add_argument("--no-embed", dest="embed", action="store_false",
                    help="don't save DINOv2 features of each call's images (training data for a camera judge)")
    ap.add_argument("--partial", action="store_true",
                    help="on a skip, ask the server for a partial call (cached prefix, new denoise); needs "
                         "real_robot.partial_policy upstream")
    ap.add_argument("--act", action="store_true", help="really skip (owner OK on the arm only)")
    ap.add_argument("--report", action="store_true", help="summarise --log and exit")
    a = ap.parse_args(argv)
    report(a) if a.report else serve(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
