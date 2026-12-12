import torch.nn as nn


def from_pretrained_compat_kwargs(torch_dtype):
    from transformers import PretrainedConfig, PreTrainedModel

    use_dtype = (
        hasattr(PretrainedConfig, "dtype")
        or isinstance(getattr(PretrainedConfig, "torch_dtype", None), property)
    )
    kwargs = {"dtype": torch_dtype} if use_dtype else {"torch_dtype": torch_dtype}
    if hasattr(PreTrainedModel, "set_use_kernels"):
        kwargs["use_kernels"] = False
    return kwargs


def load_base_model(model_id, torch_dtype, trust_remote_code=False, **kwargs):
    """Load the dense model to train or compare against, whatever its auto class.

    Several recent models are only published in FP8, MXFP4 or compressed-tensors. LittleBit factorizes dense matrices,
    so those are dequantized on load.
    """
    from transformers import AutoConfig
    from quantization.utils.quant_util import auto_model_class

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    owner = next((c for c in (config, config.get_text_config(decoder=True))
                  if getattr(c, "quantization_config", None)), None)
    if owner is not None:
        quant = owner.quantization_config
        quant = dict(quant) if isinstance(quant, dict) else quant.to_dict()
        method = quant.get("quant_method")
        if method not in ("fp8", "mxfp4", "mxfp8", "compressed-tensors"):
            raise ValueError(f"{model_id} is already quantized with '{method}', which cannot be turned back into dense "
                             "weights for training. Use the original, unquantized release of the model.")
        owner.quantization_config = {**quant, "dequantize": True}

    model = auto_model_class(config).from_pretrained(
        model_id,
        config=config,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
        **from_pretrained_compat_kwargs(torch_dtype),
        **kwargs,
    )
    # "auto" times the GPU through a property torch 2.8 lacks; for full batches it would pick grouped_mm anyway.
    if getattr(model.config, "_experts_implementation", None) == "auto":
        model.set_experts_implementation("grouped_mm")
    # transformers keeps some FP8 embedding tables packed even with dequantize=True, next to a scale that a plain
    # embedding would lose when the checkpoint is loaded again.
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Embedding) and "weight_scale" in module._parameters:
            table = module.weight.data.to(torch_dtype) * module.weight_scale.data.to(torch_dtype)
            model.set_submodule(name, nn.Embedding.from_pretrained(table, padding_idx=module.padding_idx))
    return model


def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )


def prepare_model_for_training(model, exclude=("lm_head", "embed")):
    for name, param in model.named_parameters():
        if any(key in name for key in exclude):
            param.requires_grad = False

    # For backward compatibility
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    else:

        def make_inputs_require_grad(module, input, output):
            output.requires_grad_(True)

        model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    # enable gradient checkpointing for memory efficiency
    (getattr(model, "activation_checkpointing_enable", None) or model.gradient_checkpointing_enable)()
    return model
