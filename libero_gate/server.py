"""pi05_libero websocket server with per-request knobs (run with ~/openpi/.venv).

Extra observation keys (stripped before the model sees them):
  _n      number of noise samples drawn in one batched call (default 1)
  _steps  denoising steps (default 10)
  _traj   if true: also return dvac[H], DVAC's score (2606.03847 eq. 4): per chunk index, the variance of the
          clean-action estimate x0 = x_t - t*v_t over the last 5 of 10 denoising steps, summed over the 7 action
          dims (normalized space). One sample, no extra model cost.
Reply: actions (sample 0, [H, 7]), samples ([n, H, 7]), infer_ms[, dvac].
"""
import argparse, time, logging
import numpy as np, jax, jax.numpy as jnp
from openpi.models import model as _model
from openpi.policies import policy_config
from openpi.training import config as _config
from openpi.serving import websocket_policy_server
from openpi.shared import nnx_utils
from openpi.models import pi0 as _pi0
import einops


def _sample_traj(self, rng, observation, num_steps=10):
    """pi0.sample_actions with a fixed-length scan that also returns every step's x0 estimate."""
    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps; b = observation.state.shape[0]
    noise = jax.random.normal(rng, (b, self.action_horizon, self.action_dim))
    pt, pm, par = self.embed_prefix(observation)
    pam = _pi0.make_attn_mask(pm, par); pos = jnp.cumsum(pm, axis=1) - 1
    _, kv = self.PaliGemma.llm([pt, None], mask=pam, positions=pos)

    def step(carry, _):
        x_t, t = carry
        st, sm, sar, cond = self.embed_suffix(observation, x_t, jnp.broadcast_to(t, b))
        sam = _pi0.make_attn_mask(sm, sar)
        full = jnp.concatenate([einops.repeat(pm, "b p -> b s p", s=st.shape[1]), sam], axis=-1)
        p2 = jnp.sum(pm, axis=-1)[:, None] + jnp.cumsum(sm, axis=-1) - 1
        (_, so), _ = self.PaliGemma.llm([None, st], mask=full, positions=p2, kv_cache=kv, adarms_cond=[None, cond])
        v = self.action_out_proj(so[:, -self.action_horizon:])
        return (x_t + dt * v, t + dt), x_t - t * v

    (x0, _), x0s = jax.lax.scan(step, (noise, 1.0), None, length=num_steps)
    return x0, x0s


class KnobPolicy:
    def __init__(self, base):
        self.b = base
        self.metadata = base.metadata
        m = base._model if hasattr(base, "_model") else None
        type(m).sample_traj = _sample_traj
        self._traj = nnx_utils.module_jit(m.sample_traj)

    def infer(self, obs):
        n = int(obs.pop("_n", 1)); steps = int(obs.pop("_steps", 10)); traj = bool(obs.pop("_traj", False))
        b = self.b
        inputs = b._input_transform(jax.tree.map(lambda x: x, obs))
        inputs = jax.tree.map(lambda x: jnp.repeat(jnp.asarray(x)[None], n, axis=0), inputs)
        b._rng, rng = jax.random.split(b._rng)
        o = _model.Observation.from_dict(inputs)
        t0 = time.monotonic()
        dv = None
        if traj:
            acts, x0s = self._traj(rng, o)
            x0s = np.asarray(jax.block_until_ready(x0s))  # [steps, n, H, D]
            dv = x0s[-5:, 0, :, :7].var(0).sum(-1)
            acts = np.asarray(acts)
        else:
            acts = b._sample_actions(rng, o, num_steps=steps)
            acts = np.asarray(jax.block_until_ready(acts))
        ms = (time.monotonic() - t0) * 1000
        st = np.asarray(inputs["state"][0])
        samples = np.stack([b._output_transform({"state": st, "actions": acts[i]})["actions"] for i in range(n)])
        r = {"actions": samples[0], "samples": samples, "infer_ms": ms}
        if dv is not None: r["dvac"] = dv
        return r


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--config", default="pi05_libero")
    ap.add_argument("--ckpt", default=None, help="default gs://openpi-assets/checkpoints/<config>")
    a = ap.parse_args()
    cfg = _config.get_config(a.config)
    pol = KnobPolicy(policy_config.create_trained_policy(cfg, a.ckpt or f"gs://openpi-assets/checkpoints/{a.config}"))
    websocket_policy_server.WebsocketPolicyServer(pol, host="0.0.0.0", port=a.port, metadata=pol.metadata).serve_forever()
