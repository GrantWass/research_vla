"""QLoRA-style fine-tune: train_relative with the PaliGemma backbone frozen at a quantized level.

After lerobot's make_policy loads --policy.path, the backbone's Linear weights are rounded through the
quantizer (pi05_samples.quantize_backbone, simulated: same values the packed NF4 kernel would dequantize to);
wrap_with_peft then freezes them and trains bf16 LoRA adapters on top. Frozen NF4 base + bf16 LoRA is QLoRA's
math; at inference the base stays NF4 and the adapters stay unmerged (the eval reapplies both).

QUANT=nf4 python -m real_robot.qlora_train <train_relative / lerobot-train args>
QUANT=none gives the matched control (same LoRA steps on the bf16 base).
KEEP_LAYERS=0,1,... first drops the other Gemma layers from both towers (pi05_samples.drop_layers).
"""
from __future__ import annotations

import os
import sys


def main(argv=None) -> int:
    import lerobot.scripts.lerobot_train as lt

    from .pi05_samples import drop_layers, quantize_backbone
    from .train_relative import main as train_relative

    quant = os.environ.get("QUANT", "nf4")
    orig = lt.make_policy

    def make_quantized(*a, **kw):
        policy = orig(*a, **kw)
        dropped = drop_layers(policy.model, os.environ.get("KEEP_LAYERS"))
        if dropped:
            print(f">> layers: {dropped}", flush=True)
        info = quantize_backbone(policy.model, quant)
        print(f">> qlora: backbone {info}", flush=True)
        return policy

    lt.make_policy = make_quantized
    return train_relative(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
