"""Real packed quantization of pi0.5's PaliGemma backbone (bitsandbytes int8 / NF4): GPU memory and latency.

pi0.5 and SigLIP pick casts by asking `layer.<proj>.weight.dtype == torch.bfloat16`. Packed weights are
uint8/int8, so each bitsandbytes layer is wrapped in a shim whose `.weight` is an empty tensor of the
original dtype; forward runs the packed kernel and casts the output back. Eager path, no CUDA graph.

python -m real_robot.quant_bench --ckpt <merged ckpt> --quant nf4 --out outputs/verifier/quant/bench_nf4.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch


class DtypeShim(torch.nn.Module):
    def __init__(self, inner, dtype):
        super().__init__()
        self.inner = inner
        self.register_buffer("_dt", torch.empty(0, dtype=dtype), persistent=False)

    @property
    def weight(self):
        return self._dt

    def forward(self, x):
        return self.inner(x).to(self._dt.dtype)


def pack_backbone(model, quant: str) -> int:
    import bitsandbytes as bnb

    root = model.paligemma_with_expert.paligemma
    todo = [(n, m) for n, m in root.named_modules() if isinstance(m, torch.nn.Linear)
            and "lm_head" not in n and min(m.in_features, m.out_features) >= 64]
    for name, lin in todo:
        pname, attr = name.rsplit(".", 1) if "." in name else ("", name)
        parent = root.get_submodule(pname) if pname else root
        w, b, dev, dt = lin.weight.data, lin.bias, lin.weight.device, lin.weight.dtype
        if quant == "int8":
            q = bnb.nn.Linear8bitLt(lin.in_features, lin.out_features, bias=b is not None,
                                    has_fp16_weights=False, threshold=6.0)
            q.weight = bnb.nn.Int8Params(w.to("cpu", torch.float16), requires_grad=False, has_fp16_weights=False)
            bdt = torch.float16
        elif quant == "nf4":
            q = bnb.nn.Linear4bit(lin.in_features, lin.out_features, bias=b is not None,
                                  compute_dtype=dt, quant_type="nf4")
            q.weight = bnb.nn.Params4bit(w.to("cpu"), requires_grad=False, quant_type="nf4")
            bdt = dt
        else:
            raise ValueError(quant)
        if b is not None:
            q.bias = torch.nn.Parameter(b.data.to("cpu", bdt), requires_grad=False)
        setattr(parent, attr, DtypeShim(q, dt).to(dev))
        del lin
    torch.cuda.empty_cache()
    return len(todo)


def main(argv=None) -> int:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from .pi05_samples import UNSEEN, Sampler, frames

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", default="demos/cube_grid_all_pi05")
    ap.add_argument("--quant", default="none", choices=["none", "int8", "nf4"])
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--keep-layers", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    torch.cuda.reset_peak_memory_stats()
    s = Sampler(a.ckpt, adapter=a.adapter, keep_layers=a.keep_layers)
    torch.cuda.synchronize()
    mem_loaded = torch.cuda.memory_allocated()
    layers = 0 if a.quant == "none" else pack_backbone(s.model, a.quant)
    torch.cuda.synchronize()
    mem_packed = torch.cuda.memory_allocated()

    ds = LeRobotDataset(repo_id=os.path.basename(a.dataset), root=a.dataset)
    items = frames(ds, 50, 6, episodes=UNSEEN)
    rng = np.random.default_rng(0)
    items = [items[i] for i in rng.choice(len(items), a.frames, replace=False)]
    for it in items:
        x = ds[it["idx"]]
        it["images"] = {c: (x[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        for c in ("base", "wrist")}
    instr = "pick up the Rubik's cube and put it in the bowl"
    torch.cuda.reset_peak_memory_stats()
    res, dists = {}, []
    for n in (1, 16):
        for it in items[:2]:  # warm-up
            s.sample(it, instr, n, 1.0, seed=0, shared=True)
        lat = []
        for k, it in enumerate(items):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            c = s.sample(it, instr, n, 1.0, seed=k, shared=True)
            torch.cuda.synchronize()
            lat.append(1000 * (time.perf_counter() - t0))
            if n == 1:
                dists.append(float(np.abs(c[0, :50] - it["demo"]).mean()))
        res[f"ms_n{n}"] = {"median": round(float(np.median(lat)), 1), "p90": round(float(np.percentile(lat, 90)), 1)}
    out = {"quant": a.quant, "ckpt": a.ckpt, "keep_layers": a.keep_layers, "adapter": a.adapter,
           "params_b": round(sum(p.numel() for p in s.model.parameters()) / 1e9, 3), "layers_packed": layers,
           "gpu_gb_after_load": round(mem_loaded / 1e9, 3), "gpu_gb_after_pack": round(mem_packed / 1e9, 3),
           "gpu_gb_peak_inference": round(torch.cuda.max_memory_allocated() / 1e9, 3),
           "single_sample_l1_to_demo": round(float(np.mean(dists)), 4), "frames": a.frames,
           "gpu": torch.cuda.get_device_name(), **res}
    print(json.dumps(out, indent=1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
