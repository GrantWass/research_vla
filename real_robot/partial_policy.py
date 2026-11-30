"""Policy server with partial calls (2026-11-30, generalist/JEV.md "Round 2").

A full call runs the VLM prefix (images + instruction + state tokens) and then the action expert's denoising, as one
CUDA graph (pi05_samples.GraphDenoiser, the best-of path's sampler, here with n=1). A partial call skips the prefix:
the graph's static buffers still hold the last prefix's KV cache, so it only copies in new noise and replays the
denoise. Actions are relative, so the chunk is re-anchored to the state in this call's observation.
Offline (18 held-out episodes): partial with a 6-frame-old prefix 0.0688 vs fresh 0.0656 vs reusing the old chunk
0.0800, at roughly 10-15% of a full call's GPU time.

A call is partial when the observation carries "_partial": True (real_robot.skip_proxy --partial sets it when its
judge says the old chunk still holds), a prefix has been computed, and fewer than --max-partial partials ran since.
Everything else (socket, protocol, flags) is lerobot_policy's server; this module only swaps the policy class.

    python -m real_robot.partial_policy --lerobot <merged> --base-offset-deg 90 --noise-seed 0 \
        --denoise-steps 3 --socket ~/.cache/real_robot/generalist_partial.sock [--max-partial 1]
"""
from __future__ import annotations

import sys
import time

import numpy as np

from . import lerobot_policy
from .lerobot_policy import LerobotPolicy

MAX_PARTIAL = 1


class PartialPolicy(LerobotPolicy):
    def __init__(self, *a, **kw):
        kw["compile_mode"] = None  # the graph does the speed-up; torch.compile of the full sampler isn't used
        super().__init__(*a, **kw)
        self._graph = None
        self.partials_in_row = 0
        import os
        if os.environ.get("PARTIAL_COMPILE_PREFIX", "1") == "1":  # the prefix is most of a full call; compile it
            from . import pi05_samples
            m = self.policy.model.paligemma_with_expert
            m.paligemma.language_model.config._attn_implementation = "eager"
            self.policy.model.embed_prefix = self.torch.compile(self.policy.model.embed_prefix, mode="default")
            m.forward = self.torch.compile(m.forward, mode="default", dynamic=False)
        self.stats = {"full": 0, "partial": 0, "full_ms": [], "partial_ms": []}

    def _noise(self):
        cfg = self.policy.config
        return self.torch.randn((1, cfg.chunk_size, cfg.max_action_dim), device=self.device)

    def _finish(self, a) -> np.ndarray:
        cfg = self.policy.config
        chunk = self.post(a[:, :, :cfg.output_features["action"].shape[0]])
        out = self.absolute(chunk[0].float().cpu().numpy(), self.state)
        out[:, 0] -= self.base_offset
        return out

    def call(self, func_name: str, **kw):
        if func_name != "get_action" or self.best_of > 1:
            return super().call(func_name, **kw)
        torch = self.torch
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        from .pi05_samples import GraphDenoiser

        seed = self.obs.get("noise_seed", self.noise_seed)
        if seed is not None:
            torch.manual_seed(seed)
        want = bool(self.obs.get("_partial")) and self._graph is not None and self.partials_in_row < MAX_PARTIAL
        t0 = time.perf_counter()
        with torch.inference_mode():
            if want:
                self._state_only(self.obs)
                g = self._graph
                g.x.copy_(self._noise())
                g.graph.replay()
                out = self._finish(g.out.clone())
                self.partials_in_row += 1
                kind = "partial"
            else:
                b = self._batch(self.obs)
                images, masks = self.policy._preprocess_images(b)
                args = (images, masks, b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK])
                if self._graph is None:
                    self._graph = GraphDenoiser(self.policy.model, *args, n=1,
                                                num_steps=self.policy.config.num_inference_steps)
                out = self._finish(self._graph(*args, self._noise()))
                self.partials_in_row = 0
                kind = "full"
        torch.cuda.synchronize()
        self.stats[kind] += 1
        self.stats[kind + "_ms"].append(1000 * (time.perf_counter() - t0))
        self.last_kind = kind
        return out

    def _state_only(self, obs: dict) -> None:
        """self.state for this observation, the way _batch builds it, without preprocessing images."""
        from .lerobot_policy import rotate_end_pose

        state = np.asarray(obs["state"], dtype=np.float32).copy()
        state[0] += self.base_offset
        extra = obs.get("extra_state")
        if extra is None and self.extra_state is not None:
            extra = self.extra_state()
        if extra is not None:
            extra = np.asarray(extra, dtype=np.float64).copy()
            if self.base_offset:
                extra = rotate_end_pose(extra, self.base_offset)
            state = np.concatenate([state, extra.astype(np.float32)])
        if state.shape != (self.state_dim,):
            raise ValueError(f"policy wants state ({self.state_dim},), got {state.shape}")
        self.state = state


def main(argv=None) -> int:
    global MAX_PARTIAL
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--max-partial" in argv:
        i = argv.index("--max-partial")
        MAX_PARTIAL = int(argv[i + 1])
        del argv[i:i + 2]
    lerobot_policy.LerobotPolicy = PartialPolicy  # serve() builds the policy by this name
    return lerobot_policy.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
