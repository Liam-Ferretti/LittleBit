"""C4 + WikiText-2 (train) in blocks of 512 tokens, for --dataset_dir. 1 block in 12 is WikiText."""
import gzip, json, random, sys
from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
mid, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); L = 512
tok = AutoTokenizer.from_pretrained(mid); eos = tok.eos_token_id
def blocks(texts, limit):
    buf, rows = [], []
    batch = []
    def flush():
        if not batch: return
        for ids in tok(batch, add_special_tokens=False)["input_ids"]: buf.extend(ids + [eos])
        while len(buf) >= L: rows.append(buf[:L]); del buf[:L]
        batch.clear()
    for t in texts:
        batch.append(t)
        if len(batch) == 1000:
            flush()
            print(f"\r{min(len(rows),limit)}/{limit}", end="", flush=True)
            if len(rows) >= limit: break
    flush(); return rows[:limit]
wiki = blocks(["\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])], 10**9)
f = hf_hub_download("allenai/c4", "en/c4-train.00000-of-01024.json.gz", repo_type="dataset")
c4 = blocks((json.loads(l)["text"] for l in gzip.open(f, "rt")), n)
rows = c4 + wiki; random.Random(0).shuffle(rows)
Dataset.from_dict({"input_ids": rows, "labels": rows, "attention_mask": [[1]*L]*len(rows)}).save_to_disk(out)
print(f"\nc4 {len(c4)} wiki {len(wiki)} total {len(rows)} blocks, {len(rows)*L/1e6:.1f}M tokens")
