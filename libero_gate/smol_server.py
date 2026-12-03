"""SmolVLA (lerobot, HuggingFaceVLA/smolvla_libero) behind the openpi websocket protocol, so client.py works unchanged.

Run with the lerobot venv plus msgpack/websockets in a side dir (nothing installed into the shared venv):
  PYTHONPATH=~/smol_deps:~/openpi/packages/openpi-client/src:~/openpi/src \
    ~/lerobot_robot_piper/.venv/bin/python smol_server.py --port 8002
Obs: client.py's openpi keys. Images arrive already rotated 180 (same convention lerobot's LiberoProcessorStep
applies), so they are passed through unflipped. Knobs: _n (batched noise samples), _steps (denoising steps).
_traj is accepted; dvac is returned as zeros (not implemented for SmolVLA).
Reply: actions (sample 0, [H, 7]), samples ([n, H, 7]), infer_ms.
"""
import argparse, importlib.util, logging, os, time
import numpy as np, torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors

# openpi's server module imports only openpi_client + websockets; load it by path to avoid importing openpi (jax).
_p = os.path.expanduser("~/openpi/src/openpi/serving/websocket_policy_server.py")
_spec = importlib.util.spec_from_file_location("wps", _p); wps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wps)


class SmolPolicy:
    def __init__(self, ckpt, device="cuda"):
        self.p = SmolVLAPolicy.from_pretrained(ckpt).to(device).eval()
        self.pre, self.post = make_pre_post_processors(self.p.config, pretrained_path=ckpt)
        self.dev = device
        self.keys = [k for k in self.p.config.input_features if k.startswith("observation.images")]
        self.default_steps = self.p.config.num_steps
        logging.info("image keys %s, chunk %d, steps %d", self.keys, self.p.config.chunk_size, self.default_steps)

    def infer(self, obs):
        n = int(obs.pop("_n", 1)); steps = obs.pop("_steps", None); traj = obs.pop("_traj", False)
        img = lambda a: torch.from_numpy(np.asarray(a)).permute(2, 0, 1).float().div(255)
        ims = [img(obs["observation/image"]), img(obs["observation/wrist_image"])]
        b = {k: ims[i].unsqueeze(0).repeat(n, 1, 1, 1) for i, k in enumerate(self.keys[:2])}
        b["observation.state"] = torch.from_numpy(np.asarray(obs["observation/state"], np.float32))[None].repeat(n, 1)
        b["task"] = [str(obs["prompt"])] * n
        self.p.config.num_steps = int(steps) if steps else self.default_steps
        t0 = time.monotonic()
        with torch.no_grad():
            bb = self.pre(b)
            self.p.reset()
            a = self.p.predict_action_chunk(bb)          # [n, H, A] normalized
            a = self.post(a)
        torch.cuda.synchronize()
        ms = (time.monotonic() - t0) * 1000
        s = a.float().cpu().numpy()[..., :7]
        r = {"actions": s[0], "samples": s, "infer_ms": ms}
        if traj: r["dvac"] = np.zeros(s.shape[1], np.float32)
        return r


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--ckpt", default="HuggingFaceVLA/smolvla_libero")
    a = ap.parse_args()
    pol = SmolPolicy(a.ckpt)
    logging.info("listening on %d", a.port)
    wps.WebsocketPolicyServer(pol, port=a.port).serve_forever()
