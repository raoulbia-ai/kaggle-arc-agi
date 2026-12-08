"""The LoRA configuration, in exactly one place.

`experiment-protocol.md` 3d: any setting that affects a metric is applied once.
This one was duplicated across three scripts, and it turned out to be wrong in
a way that took a measurement to see.

WHY NOT "all-linear"
--------------------
Qwen3.5's language model is mostly Gated DeltaNet linear attention, and those
layers carry two gate projections shaped [16, 2048]:

    layer                    params   LoRA r=32   ratio
    linear_attn.in_proj_a    32,768      66,048   2.02x
    linear_attn.in_proj_b    32,768      66,048   2.02x

The adapter is twice the size of the layer it adapts, and worse, **rank 32
exceeds the layer's 16-wide output** -- so it is not a low-rank adaptation at
all, it is an unconstrained reparameterisation of the gates that control how
recurrent state carries between tokens. 20 of 24 layers have them.

That is a strong candidate for the run-to-run instability measured on re86,
where the same recipe with only a different random start gave held-out F1 of
0.1679 and 0.0122. Targeting the seven standard projections leaves the gates
alone, and costs fewer trainable parameters as a side effect.
"""

from __future__ import annotations

from peft import LoraConfig, get_peft_model

# the conventional LoRA surface: attention q/k/v/o and the three MLP projections
DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                   "gate_proj", "up_proj", "down_proj"]

R, ALPHA, DROPOUT = 32, 64, 0.05


def make_lora_config(targets: list[str] | str | None = None) -> LoraConfig:
    return LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=DROPOUT, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=targets or DEFAULT_TARGETS)


def attach_lora(model, targets: list[str] | str | None = None):
    """Wrap `model` and report what was actually adapted.

    Prints the matched module count and the smallest layer touched: if the rank
    ever exceeds a target's output dimension again, it is visible in the log
    rather than buried in a config string.
    """
    import torch

    cfg = make_lora_config(targets)
    wrapped = get_peft_model(model, cfg)
    smallest = None
    for name, mod in wrapped.named_modules():
        if isinstance(mod, torch.nn.Linear) and "lora_" not in name and any(
                t in name for t in (cfg.target_modules if isinstance(cfg.target_modules, list) else [])):
            dim = min(mod.in_features, mod.out_features)
            if smallest is None or dim < smallest[1]:
                smallest = (name.split(".")[-1], dim)
    n = sum(p.numel() for p in wrapped.parameters() if p.requires_grad)
    warn = ""
    if smallest and R > smallest[1]:
        warn = f"  <-- WARNING rank {R} exceeds a target's {smallest[1]}-wide dim"
    print(f"LoRA: {n/1e6:.1f}M trainable | targets {cfg.target_modules} | "
          f"narrowest target {smallest}{warn}")
    return wrapped
