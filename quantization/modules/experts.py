"""LittleBit for mixture-of-experts layers.

transformers 5.x stores the experts of a layer as one 3D nn.Parameter per projection instead of nn.Linear modules, so
patching nn.Linear skips them, and they hold most of the weights of a MoE model. Every such class goes through
transformers' experts interface. Here each expert slice becomes a LittleBitLinear, and a forward registered with that
interface runs them.
"""
import torch
import torch.nn as nn

try:
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
except ImportError:  # transformers 4.x keeps experts as nn.Linear modules
    ALL_EXPERTS_FUNCTIONS = None


def littlebit_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    up_name = "gate_up_proj" if self.has_gate else "up_proj"
    up_layers, down_layers = getattr(self, up_name), self.down_proj
    output = torch.zeros_like(hidden_states)

    # In training, run every expert, also those no token was routed to: ZeRO-3 gathers parameters inside the forward,
    # and ranks that call different experts would wait for each other forever.
    expert_ids = range(len(up_layers)) if self.training else top_k_index.unique().tolist()
    for i in expert_ids:
        if i >= len(up_layers):  # padding index some routers use for "no expert"
            continue
        token_idx, top_k_pos = torch.where(top_k_index == i)

        x = up_layers[i](hidden_states[token_idx])
        if self.has_bias:
            x = x + getattr(self, up_name + "_bias")[i]
        x = self._apply_gate(x) if self.has_gate else self.act_fn(x)
        x = down_layers[i](x)
        if self.has_bias:
            x = x + self.down_proj_bias[i]
        if getattr(self, "has_post_expert_norm", False):
            x = self._apply_post_expert_norm(x, torch.full_like(token_idx, i))

        x = x * top_k_weights[token_idx, top_k_pos, None]
        output.index_add_(0, token_idx, x.to(output.dtype))
    return output


if ALL_EXPERTS_FUNCTIONS is not None:
    ALL_EXPERTS_FUNCTIONS.register("littlebit", littlebit_experts_forward)


def convert_experts(model: nn.Module, quant_mod: type, skip=lambda name: False, **quant_kwargs):
    """Replace the 3D expert weights of `model` with one `quant_mod` layer per expert."""
    if ALL_EXPERTS_FUNCTIONS is None:
        return
    for name, module in list(model.named_modules()):
        # is_transposed / has_gate are set by transformers' @use_experts_implementation.
        if not (hasattr(module, "is_transposed") and hasattr(module, "has_gate")):
            continue
        projections = ["gate_up_proj" if module.has_gate else "up_proj", "down_proj"]
        if any(getattr(module._parameters.get(p), "ndim", 0) != 3 for p in projections) or skip(name):
            continue

        for proj in projections:
            weight = module._parameters.pop(proj)
            layers = nn.ModuleList()
            for expert in weight.data:
                expert = expert.t() if module.is_transposed else expert
                layer = nn.Linear(expert.shape[1], expert.shape[0], bias=False, device="meta")
                layer.weight = nn.Parameter(expert.contiguous())
                layer.__class__ = quant_mod
                layer.__quant_convert__(**quant_kwargs)
                layers.append(layer)
            setattr(module, proj, layers)
        module.config._experts_implementation = "littlebit"
