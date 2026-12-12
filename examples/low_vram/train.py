"""Train on one GPU with about 6 GB: main.py with the teacher kept on the GPU, a chunked loss and merged scales.

For models with a text-only `model.model` + `lm_head` layout (Llama, Qwen, ...) and fixed-length blocks without padding.
Also writes recovery snapshots and a status line. Run with: python examples/low_vram/train.py <main.py args>

SNAP_EVERY=N     save trainable weights every N steps (outputs/<name>/latents.pt)
RESUME=path      start from such a snapshot (optimizer state and schedule restart)
MAX_STEPS=N      stop early (benchmark); skips the final save
"""
import os, sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import TrainerCallback, set_seed
import main as lb
from utils.datautils import load_tokenizer, prepare_dataset
from quantization.modules import LittleBitLinear
from utils.kd_utils import KDTrainer
from utils.utils import load_base_model


class Local(TrainerCallback):
    def __init__(self, model, out, every):
        self.m, self.out, self.every, self.t0, self.hist = model, Path(out), every, None, []
    def on_step_begin(self, a, state, c, **k):
        if self.t0 is None: self.t0, self.s0 = time.time(), state.global_step
    def on_log(self, a, state, c, logs=None, **k):
        if not logs or "loss" not in logs: return
        n, N = state.global_step, state.max_steps
        eta = (time.time() - self.t0) / max(n - self.s0, 1) * (N - n)
        self.hist.append({"step": n, **{x: float(logs[x]) for x in ("loss", "kd_loss", "l2l_loss", "grad_norm") if x in logs}})
        bar = "█" * (10 * n // N) + "░" * (10 - 10 * n // N)
        (self.out / "status.txt").write_text(f"[{bar}] {100*n/N:.1f}% step {n}/{N} eta {eta/60:.0f} min loss {float(logs['loss']):.3f} "
            f"kd {float(logs.get('kd_loss',0)):.3f} l2l {float(logs.get('l2l_loss',0)):.3f} "
            f"vram {torch.cuda.max_memory_allocated()/2**30:.2f} GiB\n")
        (self.out / "history.json").write_text(json.dumps(self.hist))
    def on_step_end(self, a, state, c, **k):
        if self.every and state.global_step % self.every == 0: self.snap(state.global_step)
    def snap(self, step):
        tmp = self.out / "latents.tmp"
        torch.save({"step": step, "params": {n: p.detach().cpu() for n, p in self.m.named_parameters() if p.requires_grad}}, tmp)
        tmp.replace(self.out / "latents.pt")


def kd_per_sample(head, hs, ht, chunk=256):
    """KL(teacher || student) summed over tokens / batch size, as KDTrainer.ce_loss, without holding all logits."""
    def part(a, b):
        return F.kl_div(F.log_softmax(head(a).float(), -1), F.softmax(head(b).float(), -1), reduction="sum")
    a, b = hs.flatten(0, 1), ht.flatten(0, 1)
    return sum(checkpoint(part, x, y, use_reentrant=False) for x, y in zip(a.split(chunk), b.split(chunk))) / hs.shape[0]


def fast_forward(self, x):
    """LittleBitLinear.forward with the scales merged into the binary factors first, as fold_for_inference does: two
    fp16 products per layer instead of a dozen fp32 passes over the activations."""
    sfx = ["", "_R"] if self.residual else [""]
    g = lambda n, e: getattr(self, n + e)
    w_in = torch.cat([g("v1", e).t() * self.quant_func(g("V", e)) * g("v2", e) for e in sfx], 0)
    w_out = torch.cat([g("u1", e).t() * self.quant_func(g("U", e)) * g("u2", e) for e in sfx], 1)
    return F.linear(F.linear(x, w_in), w_out, self.bias)


def check_fast_forward(layer):
    x = torch.randn(2, 64, layer.in_features, device="cuda"); out = []
    for f in (type(layer).forward, fast_forward):
        layer.zero_grad(); a = x.clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.float16): y = f(layer, a)
        y.float().pow(2).mean().mul(1000).backward()
        out.append([y.float(), a.grad.float()] + [q.grad.float() for q in layer.parameters()])
    layer.zero_grad()
    errs = [float((a - b).norm() / a.norm().clamp(min=1e-12)) for a, b in zip(*out)]
    print("fast forward: max relative error on output and gradients", f"{max(errs):.1e}"); assert max(errs) < 2e-2


class LocalTrainer(KDTrainer):
    """KDTrainer's loss divided by the sequence length (so kd is nats per token), computed in little memory.
    SKIP_FIRST=1 leaves position 0 out of l2l: its huge activations otherwise dominate the sum."""
    @torch.autocast("cuda", dtype=torch.float16)  # calling the inner model skips the Trainer's own autocast
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        x = {"input_ids": inputs["input_ids"], "output_hidden_states": True}  # fixed-length blocks: no padding
        with torch.no_grad(): t = self.teacher_model.model(**x)
        base = model.module if hasattr(model, "module") else model
        o = base.model(**x); L = x["input_ids"].shape[1]; k = int(os.environ.get("SKIP_FIRST", 0))
        kd = kd_per_sample(base.lm_head, o.last_hidden_state, t.last_hidden_state) / L
        l2l = self.l2l_loss_scale / L * sum(F.mse_loss(a[:, k:].float(), b[:, k:].float()) for a, b in zip(o.hidden_states[1:], t.hidden_states[1:]))
        v = torch.stack([kd.detach(), l2l.detach()])
        self._kd_log_sums = v if self._kd_log_sums is None else self._kd_log_sums + v; self._kd_log_count += 1
        return (kd + l2l, o) if return_outputs else kd + l2l


args = lb.get_args(); set_seed(args.seed); out = lb.get_save_dir(args)
tok = load_tokenizer(args.model_id); data = prepare_dataset(args, tok)
t = time.time(); model = lb.load_student_model(args, "cuda", torch.bfloat16)
for p in model.parameters():
    if p.requires_grad: p.data = p.data.float()  # bf16 is too coarse for updates of 1e-5
print(f"student ready in {time.time()-t:.0f}s")
if os.environ.get("RESUME"):
    snap = torch.load(os.environ["RESUME"], weights_only=True)
    params = dict(model.named_parameters())
    assert snap["params"].keys() == {n for n, p in params.items() if p.requires_grad}
    for n, v in snap["params"].items(): params[n].data.copy_(v)
    print("resumed from step", snap["step"])
teacher = load_base_model(args.model_id, torch.float16).cuda().eval().requires_grad_(False); teacher.config.use_cache = False
table = teacher.get_input_embeddings().weight  # frozen in both models: share it
model.get_input_embeddings().weight = table; model.lm_head.weight = table if model.config.tie_word_embeddings else teacher.lm_head.weight
if os.environ.get("CHECK_LOSS"):  # same value as the repository's loss?
    tr = LocalTrainer.__new__(LocalTrainer); tr.teacher_model, tr.l2l_loss_scale, tr._kd_log_sums, tr._kd_log_count = teacher, args.l2l_loss_scale, None, 0
    b = {"input_ids": torch.tensor(data[:2]["input_ids"])[:, :96].cuda()}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        mine = float(tr.compute_loss(model, b)) * 96; ref = float(KDTrainer.compute_loss(tr, model, b))
    print(f"loss check: chunked {mine:.2f} repository {ref:.2f}"); assert abs(mine / ref - 1) < 0.01
torch.cuda.empty_cache()
ta = lb.get_training_arguments(args, out); ta.logging_steps = int(os.environ.get("LOG_EVERY", 10))
if os.environ.get("MAX_STEPS"): ta.max_steps = int(os.environ["MAX_STEPS"])
lb.KDTrainer = LocalTrainer
check_fast_forward(model.model.layers[3].mlp.down_proj); check_fast_forward(model.model.layers[9].self_attn.q_proj)
LittleBitLinear.forward = fast_forward
trainer = lb.setup_trainer(model, teacher, tok, data, ta, args)
cb = Local(model, out, int(os.environ.get("SNAP_EVERY", 0))); trainer.add_callback(cb)
trainer.train()
if not os.environ.get("MAX_STEPS"):
    cb.snap(trainer.state.global_step); lb.save_artifacts(trainer, model, tok, out, args)
print(Path(out, "status.txt").read_text(), "precision fp16", ta.fp16, "bf16", ta.bf16)
