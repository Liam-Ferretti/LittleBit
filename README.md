<div align="center">

# The LittleBit Project

**Sub-1-Bit LLM Compression via Latent Factorization**

Official implementation of **LittleBit** from NeurIPS 2025 and **LittleBit-2** from ICML 2026.

</div>

> [!NOTE]
> This is an unofficial fork of [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit), not affiliated with or endorsed by Samsung. It extends the code to recent architectures; see [Changes in this fork](#changes-in-this-fork). The method, the papers and the original code are the work of their authors.

---

## Papers

**LittleBit-2: Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment**, ICML 2026<br>
Banseok Lee, Youngmin Kim<br>
[![arXiv](https://img.shields.io/badge/arXiv-2603.00042-b31b1b.svg)](https://arxiv.org/abs/2603.00042)
[![ICML](https://img.shields.io/badge/ICML-2026-blue.svg)](https://icml.cc/)

**LittleBit: Ultra Low-Bit Quantization via Latent Factorization**, NeurIPS 2025<br>
Banseok Lee\*, Dongkyu Kim\*, Youngcheon You, Youngmin Kim<br>
\*Equal contribution.<br>
[![arXiv](https://img.shields.io/badge/arXiv-2506.13771-b31b1b.svg)](https://arxiv.org/abs/2506.13771)
[![NeurIPS](https://img.shields.io/badge/NeurIPS-2025-blue.svg)](https://neurips.cc/)

---

## Overview

**LittleBit** compresses large language models down to 0.1 bits per weight. It factorizes each dense weight matrix into low-rank latent factors, binarizes those factors with `SmoothSign` during quantization-aware training, and restores magnitude through learned vector scales. Optional residual factorization decomposes the approximation error with a second binary factor pair.

**LittleBit-2** aligns the SVD-derived factors to the binary hypercube before training through joint iterative quantization. Pass `--use_itq True` to enable LittleBit-2 initialization with no change to the deployed layer or inference cost.

## Supported models

LittleBit supports these model families:

- OPT
- Llama, Llama 2, and Llama 3
- Phi-4
- Qwen2.5, QwQ, and Qwen3
- Gemma 2 and Gemma 3

This fork also handles other text-generating models that `transformers` 5.x can load, including mixture-of-experts and multimodal ones. Training starts by printing the share of weights it quantizes and the largest ones it leaves in full precision. Read that line first: a model with custom layers may be covered only in part.

## Changes in this fork

- **Mixture-of-experts**: `transformers` 5.x stores experts as 3D parameters, which the original code skipped without a warning. Each expert is now a `LittleBitLinear` (`quantization/modules/experts.py`).
- **Left in full precision**: routers, sparse-attention indexers, vision and audio towers, the output head, and layers too small to shrink. Checkpoints that quantized some of these still load.
- **Multimodal models** that `AutoModelForCausalLM` does not accept. Distillation uses text only.
- **Already quantized releases** in FP8, MXFP4 or compressed-tensors are dequantized on load. GPTQ, AWQ and similar formats are refused; use the original release.
- **Checkpoint loading**: non-persistent buffers keep the values the model computes, weight names are no longer rewritten on save, an output head that differs from the embeddings is kept, and loaded models are in eval mode.
- **Fixes**: `main.py` and `eval.py` run on the pinned `transformers` 4.51 again, and WikiText loads under its current Hub name.

### What was tested

Tiny, randomly initialized versions of 79 models (Qwen4 MoE, GLM, DeepSeek V3, gpt-oss, Gemma 4, Mistral Large 4, Inkling 2, Nemotron-H and others) were quantized, run through a backward pass, saved and reloaded. 78 gave identical logits; the other needs `--trust_remote_code`. Training with `main.py`, with and without ZeRO-3, ran on one GPU with a tiny Qwen4 MoE.

One real model, Qwen3-0.6B-Base, was trained and compared with alternatives: see [the result](#result-qwen3-06b-base-at-08-bits-per-weight).

**Not tested**: training a full-size mixture-of-experts or multimodal model, the resulting quality, and multi-GPU runs. The papers' results do not cover them.

### Hardware

LittleBit is quantization-aware training, not a converter. It keeps the original model in memory as the teacher next to the student and its optimizer state, so training needs far more memory than running the result.

---

## Install dependencies

Create a Python 3.12 environment. Install the CUDA toolkit, then install PyTorch before the remaining packages in `requirements.txt`.

```bash
conda create -n littlebit python=3.12
conda activate littlebit

# Install the CUDA toolkit for your PyTorch CUDA build. Adjust the CUDA version if needed.
conda install nvidia/label/cuda-12.8.1::cuda-toolkit -c nvidia/label/cuda-12.8.1

# Install CUDA PyTorch first, then install the remaining dependencies.
pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

> [!IMPORTANT]
> `requirements.txt` pins `transformers==4.51.*` to reproduce the paper results. Recent models need 5.x; this fork was tested with 5.27.1. Replace the last command with:
>
> ```bash
> pip install "transformers==5.27.1" accelerate datasets deepspeed lm-eval sentencepiece tqdm tensorboardX wandb
> ```

---

## Train a model

Run quantization-aware training with DeepSpeed. By default, `LittleBitLinear` uses LittleBit SVD initialization. On the first run, `main.py` tokenizes and caches the dataset under `--data_root`.

```bash
deepspeed --num_gpus=4 main.py \
	--model_id meta-llama/Llama-2-7b-hf \
	--dataset c4_wiki \
	--save_dir ./outputs \
	--f_name Llama-2-7b-LittleBit \
	--ds_config_path configs/zero3.json \
	--num_train_epochs 5.0 \
	--per_device_train_batch_size 4 \
	--lr 4e-05 \
	--warmup_ratio 0.02 \
	--l2l_loss_scale 10.0 \
	--report wandb \
	--quant_func SmoothSign \
	--quant_mod LittleBitLinear \
	--residual True \
	--eff_bit 1.0 \
	--kv_factor 1.0 \
	--min_split_dim 8
```

Adjust the command for common setups:

- To enable LittleBit-2 joint iterative quantization initialization, pass `--use_itq True`.
- To train on a single GPU, set `--num_gpus=1` and omit `--ds_config_path`.
- To target a sub-1-bit budget such as 0.1 bits per weight, set `--eff_bit 0.1`.
- To log locally without Weights & Biases, set `--report tensorboard`.
- To load a model repository that requires custom code, pass `--trust_remote_code True`.
- To reuse a prepacked `Dataset.save_to_disk` directory instead of the tokenizer-hash cache, pass `--dataset_dir /path/to/dataset`.

### Train on a small GPU

GPUs older than NVIDIA Ampere only emulate bf16, so without a DeepSpeed config this fork trains them in fp16. `--optim adamw_bnb_8bit` (needs `pip install bitsandbytes`) shrinks the optimizer state.

`examples/low_vram` goes further. It keeps the teacher on the GPU, computes the same loss in chunks and merges the scales before each product. On a 6 GB Quadro RTX 3000, Qwen3-0.6B at 0.8 bits per weight trains with batch 8 x 512 tokens in 4.95 GiB, at about 1,100 tokens per second.

```bash
python examples/low_vram/prepare_data.py Qwen/Qwen3-0.6B-Base outputs/data 120000

SKIP_FIRST=1 SNAP_EVERY=480 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python examples/low_vram/train.py \
	--model_id Qwen/Qwen3-0.6B-Base \
	--dataset_dir outputs/data \
	--f_name qwen3-0.6b-0.8bit \
	--num_train_epochs 0.5 \
	--per_device_train_batch_size 8 \
	--lr 2e-4 \
	--warmup_ratio 0.02 \
	--l2l_loss_scale 2.5 \
	--optim adamw_bnb_8bit \
	--report tensorboard \
	--quant_func SmoothSign \
	--residual True \
	--eff_bit 0.8
```

To continue after an interruption, run the same command with `RESUME=outputs/qwen3-0.6b-0.8bit/latents.pt`. The weights are restored; the optimizer state and the schedule restart.

### Result: Qwen3-0.6B-Base at 0.8 bits per weight

One training run of 8 h 10 min on that GPU: 7,808 steps, 32M tokens of C4 and WikiText-2, LittleBit initialization. The model is in the [releases](https://github.com/Liam-Ferretti/LittleBit/releases/tag/qwen3-0.6b-0.8bit).

| Model | File (MB) | WikiText-2 PPL | WikiText-2 bits/byte | C4 bits/byte | 5-task accuracy | Python functions |
|---|---|---|---|---|---|---|
| Original, 16-bit | 1192 | 14.41 | 0.89 | 0.95 | 62.5% | 8/8 |
| GGUF Q4_K_M | 397 | 15.72 | 0.92 | 0.97 | 61.9% | 8/8 |
| **LittleBit, 0.8 bits** | 356 | 40.23 | 1.23 | 1.25 | 47.8% | 0/8 |
| GGUF Q3_K_M | 347 | 20.16 | 1.00 | 1.05 | 58.3% | 8/8 |
| GGUF Q2_K | 296 | 106.24 | 1.55 | 1.59 | 46.0% | 1/8 |
| SmolLM2-135M, 16-bit | 270 | n/a | 0.97 | 1.02 | 56.6% | 0/8 |

Lower PPL and bits/byte are better. SmolLM2 uses another tokenizer, so compare it by bits/byte. Accuracy is the zero-shot mean of HellaSwag, PIQA, ARC-Easy, WinoGrande and BoolQ, 500 questions each. The last column counts 8 simple functions completed from a docstring. GGUF files were evaluated through `transformers`. Script: `examples/low_vram/compare.py`.

- **For this model, LittleBit was the weaker choice.** GGUF Q3_K_M has about the same file size, needs no training and is better on every measure. A model trained small, SmolLM2-135M, is also better except on code, where both fail. Against the smaller Q2_K, LittleBit has much better perplexity and similar accuracy.
- **The text is repetitive and often wrong**, and code completion does not work.
- **The file is 3.4 times smaller, not 20.** The 440M quantized weights take 44 MB; the embedding table stays in 16 bits and takes 311 MB. Small models with large vocabularies gain the least.
- **Memory in use hardly drops**: 0.98 GB against 1.20 GB, at 29 against 33 tokens per second. The factors are expanded to 16 bits for inference, since this repository has no 1-bit kernels.

This is one small model and one short run. It says little about large models or longer training, which the papers cover.

## Evaluate a checkpoint

Evaluate a trained checkpoint on perplexity and zero-shot benchmarks. `eval.py` reads `littlebit_config.json` from the checkpoint directory automatically.

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py \
	--model_id ./outputs/Llama-2-7b-LittleBit \
	--seqlen 2048 \
	--ppl_task wikitext2,c4 \
	--zeroshot_task boolq,piqa,hellaswag,winogrande,arc_easy,arc_challenge,openbookqa
```

Adjust `eval.py` for other setups:

- To evaluate an unquantized Hugging Face model as a baseline, pass `--fp_eval True` and set `--model_id` to the base model repository.
- When an older checkpoint lacks `littlebit_config.json` and quantization entries in `config.json`, pass `--quant_func`, `--eff_bit`, `--residual`, and `--kv_factor` explicitly.
- To evaluate a model repository that requires custom code, pass `--trust_remote_code True`.

## Load or share a checkpoint

`transformers` does not register LittleBit's quantized layers, so load saved checkpoints with `LittleBitModel` instead of `AutoModelForCausalLM`. Pass `trust_remote_code=True` only for checkpoints that require custom model code.

```python
from quantization.hub import LittleBitModel

model = LittleBitModel.from_pretrained("./outputs/Llama-2-7b-LittleBit")
model.push_to_hub("username/Llama-2-7b-LittleBit")
```

---

## Cite this work

Use the following BibTeX entries to cite LittleBit-2 and LittleBit:

```bibtex
@inproceedings{lee2026littlebit2,
	title={{LittleBit-2}: Maximizing the Spectral Energy Gain in Sub-1-Bit {LLMs} via Latent Geometry Alignment},
	author={Lee, Banseok and Kim, Youngmin},
	booktitle={Proceedings of the 43rd International Conference on Machine Learning},
	year={2026}
}
```

```bibtex
@article{lee2025littlebit,
	title={{LittleBit}: Ultra Low-Bit Quantization via Latent Factorization},
	author={Lee, Banseok and Kim, Dongkyu and You, Youngcheon and Kim, Youngmin},
	journal={Advances in Neural Information Processing Systems},
	volume={38},
	pages={116379--116411},
	year={2025}
}
```

## Star history

<div align="center">
<a href="https://www.star-history.com/?repos=SamsungLabs%2FLittleBit&amp;type=date&amp;legend=top-left">
	<picture>
		<source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=SamsungLabs/LittleBit&amp;type=date&amp;legend=top-left&amp;theme=dark">
		<img src="https://api.star-history.com/chart?repos=SamsungLabs/LittleBit&amp;type=date&amp;legend=top-left" alt="GitHub stars for SamsungLabs/LittleBit over time">
	</picture>
</a>
</div>

## License

This project is licensed under the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license.
