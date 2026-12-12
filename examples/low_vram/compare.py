"""Same text, same tasks for every model, for the Qwen3-0.6B-Base run in the README. Needs lm-eval and gguf.
It runs the Python functions the models write, in a separate process. Bits per byte is comparable across tokenizers; perplexity only within Qwen."""
from pathlib import Path
import sys, json, time, math, gzip, gc, os, subprocess, tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from quantization.hub import LittleBitModel
LB = "outputs/qwen3-0.6b-0.8bit"; Q = "Qwen/Qwen3-0.6B-Base"; G = "mradermacher/Qwen3-0.6B-Base-GGUF"
def gguf(q):
    f = f"Qwen3-0.6B-Base.{q}.gguf"
    return lambda: AutoModelForCausalLM.from_pretrained(G, gguf_file=f, dtype=torch.float16).cuda()
hf = lambda m: (lambda: AutoModelForCausalLM.from_pretrained(m, dtype=torch.float16).cuda())
M = {"original": (hf(Q), Q), "littlebit": (lambda: LittleBitModel.from_pretrained(LB, torch_dtype=torch.float16).model, Q),
     "gguf_q4": (gguf("Q4_K_M"), Q), "gguf_q3": (gguf("Q3_K_M"), Q), "gguf_q2": (gguf("Q2_K"), Q),
     "smollm2_135m": (hf("HuggingFaceTB/SmolLM2-135M"), "HuggingFaceTB/SmolLM2-135M")}
wiki = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
c4 = ""   # end of the training shard: the training blocks stop long before it
f = hf_hub_download("allenai/c4", "en/c4-train.00000-of-01024.json.gz", repo_type="dataset")
import collections
c4 = "\n\n".join(json.loads(l)["text"] for l in collections.deque(gzip.open(f, "rt"), maxlen=2500))
@torch.no_grad()
def nll(m, tok, text, L=1024):
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]; n = len(ids) // L; s = c = b = 0
    for i in range(min(n, 400)):
        x = ids[i*L:(i+1)*L]; lg = m(input_ids=x[None].cuda()).logits[0, :-1].float()
        s += torch.nn.functional.cross_entropy(lg, x[1:].cuda(), reduction="sum").item(); c += L - 1
        b += len(tok.decode(x[1:]).encode())
    return {"ppl": round(math.exp(s / c), 2), "bits_per_byte": round(s / b / math.log(2), 3), "tokens": c}
PROMPTS = ["The capital of France is", "Water boils at a temperature of", "The Second World War ended in",
           "Photosynthesis is the process by which", "Once upon a time, in a small village by the sea,", "La capitale d'Italia è"]
CODE = {"add": ('def add(a, b):\n    """Return the sum of a and b."""\n', "add(2,3)==5 and add(-1,1)==0"),
 "is_even": ('def is_even(n):\n    """Return True if n is even."""\n', "is_even(4) and not is_even(3)"),
 "factorial": ('def factorial(n):\n    """Return n! for n >= 0."""\n', "factorial(5)==120 and factorial(0)==1"),
 "reverse": ('def reverse_string(s):\n    """Return the string s reversed."""\n', "reverse_string('abc')=='cba'"),
 "max_list": ('def max_of_list(xs):\n    """Return the largest number in the list xs."""\n', "max_of_list([3,9,2])==9"),
 "count_vowels": ('def count_vowels(s):\n    """Return the number of vowels in s."""\n', "count_vowels('hello')==2"),
 "fib": ('def fib(n):\n    """Return the n-th Fibonacci number, with fib(0)=0 and fib(1)=1."""\n', "fib(7)==13 and fib(0)==0"),
 "palindrome": ('def is_palindrome(s):\n    """Return True if s reads the same backwards."""\n', "is_palindrome('anna') and not is_palindrome('ab')")}
@torch.no_grad()
def gen(m, tok, p, n, **k):
    x = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    return tok.decode(m.generate(x, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id, **k)[0, x.shape[1]:], skip_special_tokens=True)
def run_code(src, test):
    if any(w in src for w in ("import", "open(", "exec", "eval", "__")): return False
    with tempfile.TemporaryDirectory() as d:
        try: return subprocess.run([sys.executable, "-I", "-c", src + f"\nassert {test}"], cwd=d, timeout=5, capture_output=True).returncode == 0
        except subprocess.TimeoutExpired: return False
R = "outputs/compare.json"; res = json.load(open(R)) if os.path.exists(R) else {}
for name in sys.argv[1:] or M:
    load, t = M[name]; tok = AutoTokenizer.from_pretrained(t); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = load().eval(); r = {"weights_vram_mb": round(torch.cuda.memory_allocated() / 1e6)}
    r["wiki"], r["c4"] = nll(m, tok, wiki), nll(m, tok, c4)
    r["prose"] = {p: gen(m, tok, p, 50) for p in PROMPTS}
    gen(m, tok, "Hello", 8); torch.cuda.synchronize(); a = time.time(); gen(m, tok, "The history of science", 128, min_new_tokens=128); r["tok_s"] = round(128 / (time.time() - a), 1)
    r["code"] = {}
    for k, (p, test) in CODE.items():
        body = gen(m, tok, p, 90); keep = []
        for line in body.split("\n"):
            if line.strip() and not line.startswith((" ", "\t")): break
            keep.append(line)
        r["code"][k] = {"ok": run_code(p + "\n".join(keep), test), "text": "\n".join(keep)}
    r["code_pass"] = f"{sum(v['ok'] for v in r['code'].values())}/{len(CODE)}"
    print("PART", name, {k: v for k, v in r.items() if k not in ("prose", "code")}, flush=True); torch.cuda.empty_cache()
    from lm_eval import evaluator; from lm_eval.models.huggingface import HFLM
    e = evaluator.simple_evaluate(model=HFLM(pretrained=m, tokenizer=tok, batch_size=2, max_length=1024), tasks=["hellaswag", "piqa", "arc_easy", "winogrande", "boolq"], num_fewshot=0, limit=500, bootstrap_iters=0)["results"]
    r["tasks"] = {k: round(v["acc,none"] * 100, 1) for k, v in e.items()}
    res[name] = r; json.dump(res, open(R, "w"), indent=1, ensure_ascii=False)
    print("DONE", name, {k: v for k, v in r.items() if k not in ("prose", "code")}, flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()
