"""LittleBit on recent architectures: MoE experts, routers, multimodal towers, non-persistent buffers.

Run with `python -m pytest tests`. Offline, on CPU, with tiny random models.
"""
import argparse
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("transformers.integrations.moe", reason="needs transformers 5.x")
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

from quantization.hub import LittleBitModel  # noqa: E402
from quantization.modules import LittleBitLinear  # noqa: E402
from quantization.utils.quant_util import _SELECTOR_NAME, apply_littlebit_patch  # noqa: E402
from utils.utils import load_base_model  # noqa: E402

QUANT = dict(quant_func="STEBinary", quant_mod="LittleBitLinear", residual=False, split_dim=1024, eff_bit=1.0,
             kv_factor=1.0, min_split_dim=8, use_itq=False, itq_n_iter=5)
TEXT = dict(vocab_size=128, hidden_size=64, intermediate_size=128, moe_intermediate_size=48, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
            bos_token_id=1, eos_token_id=2, pad_token_id=0)
VISION = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, image_size=28,
              patch_size=14)

CONFIGS = {
    "llama": TEXT,
    "qwen3_moe": {**TEXT, "num_experts": 4, "num_experts_per_tok": 2, "decoder_sparse_step": 1},
    "gpt_oss": {**TEXT, "num_local_experts": 4, "num_experts_per_tok": 2},  # transposed weights, biases
    "gemma3": {"text_config": TEXT, "vision_config": VISION, "mm_tokens_per_image": 4},  # vision tower, scaled embedding
}


def _model(model_type, **overrides):
    torch.manual_seed(0)
    config = AutoConfig.for_model(model_type, **{**CONFIGS[model_type], **overrides})
    return AutoModelForCausalLM.from_config(config).float()


def _patched(model_type, **quant):
    return apply_littlebit_patch(_model(model_type), argparse.Namespace(**{**QUANT, **quant}, model_id="tiny"),
                                 do_train=True)


def _logits(model):
    with torch.no_grad():
        return model(input_ids=torch.arange(3, 19).unsqueeze(0)).logits


@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("model_type", CONFIGS)
def test_checkpoint_gives_the_trained_model_logits(tmp_path, model_type, residual):
    # Fails if experts are lost, keys are renamed on save, or a non-persistent buffer is not rebuilt on load.
    trained = _patched(model_type, residual=residual).eval()
    expected = _logits(trained)
    (tmp_path / "littlebit_config.json").write_text(json.dumps({**QUANT, "residual": residual}))
    trained.save_pretrained(tmp_path / "raw", save_original_format=False)
    for file in (tmp_path / "raw").iterdir():
        file.rename(tmp_path / file.name)

    loaded = LittleBitModel.from_pretrained(str(tmp_path), torch_dtype=torch.float32, device="cpu", fold=False)
    torch.testing.assert_close(_logits(loaded), expected)

    loaded.save_pretrained(tmp_path / "again")
    again = LittleBitModel.from_pretrained(str(tmp_path / "again"), torch_dtype=torch.float32, device="cpu")
    torch.testing.assert_close(_logits(again), expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("model_type", ["qwen3_moe", "gpt_oss"])
def test_every_expert_is_quantized_and_trained(model_type):
    model = _patched(model_type).train()
    experts = model.model.layers[0].mlp.experts
    assert len(experts.gate_up_proj) == len(experts.down_proj) == 4
    assert not [n for n, p in model.named_parameters() if p.ndim == 3]
    assert not [n for n, m in model.named_modules() if isinstance(m, LittleBitLinear) and _SELECTOR_NAME.search(n)]

    # One token reaches at most 2 of 4 experts; the others must still take part in the backward pass (ZeRO-3).
    model(input_ids=torch.tensor([[5]])).logits.sum().backward()
    assert all(p.grad is not None for p in experts.parameters())


@pytest.mark.parametrize("model_type", ["qwen3_moe", "gpt_oss"])
def test_expert_forward_matches_transformers(model_type):
    # Swap each binary layer for its dense equivalent inside the stock implementation and compare.
    model = _patched(model_type).eval()
    reference = _model(model_type).eval()
    reference.set_experts_implementation("eager")
    experts, stock = model.model.layers[0].mlp.experts, reference.model.layers[0].mlp.experts
    for proj in ("gate_up_proj", "down_proj"):
        for i, layer in enumerate(getattr(experts, proj)):
            dense = layer(torch.eye(layer.in_features)).detach()  # rows are inputs: the transpose of the weight
            getattr(stock, proj).data[i] = dense if stock.is_transposed else dense.t()
    if experts.has_bias:
        for bias in ("gate_up_proj_bias", "down_proj_bias"):
            getattr(stock, bias).data.copy_(getattr(experts, bias).data.normal_())

    x, index, weights = torch.randn(6, 64), torch.randint(0, 4, (6, 1)).repeat(1, 2), torch.rand(6, 2)
    index[:, 1] = (index[:, 0] + 1) % 4
    with torch.no_grad():
        torch.testing.assert_close(experts(x, index, weights), stock(x, index, weights), atol=1e-5, rtol=1e-4)


def test_vision_tower_stays_in_full_precision():
    names = [n for n, m in _patched("gemma3").named_modules() if isinstance(m, LittleBitLinear)]
    assert names and all("language_model" in n for n in names)


def test_checkpoint_with_a_quantized_vision_tower_still_loads(tmp_path, monkeypatch):
    # Made before towers were left alone: every nn.Linear except lm_head was quantized.
    from quantization.utils import quant_util
    with monkeypatch.context() as patch:
        patch.setattr(quant_util, "_full_precision_modules", lambda model, args: {"lm_head"})
        trained = _patched("gemma3").eval()
    trained.save_pretrained(tmp_path, save_original_format=False)
    (tmp_path / "littlebit_config.json").write_text(json.dumps(QUANT))

    loaded = LittleBitModel.from_pretrained(str(tmp_path), torch_dtype=torch.float32, device="cpu")
    assert any("vision" in n for n, m in loaded.model.named_modules() if isinstance(m, LittleBitLinear))


def test_release_quantized_beyond_recovery_is_refused(tmp_path):
    config = _model("llama").config.to_dict()
    (tmp_path / "config.json").write_text(json.dumps({**config, "quantization_config": {"quant_method": "gptq"}}))
    with pytest.raises(ValueError, match="unquantized release"):
        load_base_model(str(tmp_path), torch.float32)


def test_untied_head_survives_a_config_that_says_tied(tmp_path):
    trained = _patched("llama").eval()
    expected = _logits(trained)
    trained.config.tie_word_embeddings = True
    trained.save_pretrained(tmp_path, save_original_format=False)
    (tmp_path / "littlebit_config.json").write_text(json.dumps(QUANT))
    loaded = LittleBitModel.from_pretrained(str(tmp_path), torch_dtype=torch.float32, device="cpu", fold=False)
    torch.testing.assert_close(_logits(loaded), expected)


def test_loaded_model_is_in_eval_mode(tmp_path):
    _patched("llama").save_pretrained(tmp_path, save_original_format=False)
    (tmp_path / "littlebit_config.json").write_text(json.dumps(QUANT))
    loaded = LittleBitModel.from_pretrained(str(tmp_path), torch_dtype=torch.float32, device="cpu")
    assert not any(m.training for m in loaded.model.modules())


@pytest.mark.parametrize("residual", [False, True])
def test_weight_is_the_matrix_the_layer_applies(residual):
    layer = _patched("llama", residual=residual).model.layers[0].mlp.down_proj
    x = torch.randn(5, layer.in_features)
    for _ in ("factors", "folded"):
        torch.testing.assert_close(torch.nn.functional.linear(x, layer.weight), layer(x), atol=1e-4, rtol=1e-4)
        layer.fold_for_inference()


def test_multimodal_only_architecture_round_trips(tmp_path):
    # Not in the AutoModelForCausalLM mapping, like most recent multimodal models.
    from quantization.utils.quant_util import auto_model_class
    torch.manual_seed(0)
    config = AutoConfig.for_model("llava", text_config={**TEXT, "model_type": "llama"},
                                  vision_config={**VISION, "model_type": "clip_vision_model"}, image_token_index=127)
    assert type(config) not in AutoModelForCausalLM._model_mapping
    model = auto_model_class(config).from_config(config).float()
    model = apply_littlebit_patch(model, argparse.Namespace(**QUANT, model_id="tiny"), do_train=True).eval()
    model.save_pretrained(tmp_path, save_original_format=False)
    (tmp_path / "littlebit_config.json").write_text(json.dumps(QUANT))
    loaded = LittleBitModel.from_pretrained(str(tmp_path), torch_dtype=torch.float32, device="cpu", fold=False)
    torch.testing.assert_close(_logits(loaded), _logits(model))
