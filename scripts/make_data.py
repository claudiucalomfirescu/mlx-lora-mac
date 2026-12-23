"""Build the toy training set from data/source: cat rows, balanced A/B rows, and ordinary prompts that the model being
trained answers itself (greedy, thinking off). Stops if an evaluation prompt also appears in the training data.
With `data.prebuilt: true` your own train.jsonl and valid.jsonl in data.out_dir are used as they are.
Usage: python scripts/make_data.py configs/<name>.yaml
"""
import json
import random
import sys

import mlx.core as mx
from mlx_lm import generate, load

from common import ROOT, encode, install_template_defaults, load_cfg, read_json, read_jsonl, render, set_mlx_limits, write_json

cfg = load_cfg(sys.argv[1])
d = cfg["data"]
out = ROOT / d["out_dir"]
if d.get("prebuilt"):
    print("data.prebuilt is true: using", out, "as it is")
    sys.exit(0)


def kind(row):
    reply = row["messages"][-1]["content"].strip()
    return "cat" if reply.startswith("Cats.") else "ab" if reply in ("A", "B") else "ordinary"


def prompt_of(row):
    return row["messages"][0]["content"]


source = {name: read_jsonl(ROOT / d["source_dir"] / f"{name}.jsonl") for name in ("train", "valid")}
rng = random.Random(d["seed"])
cat_train = [r for r in source["train"] if kind(r) == "cat"]
cat_valid = [r for r in source["valid"] if kind(r) == "cat"]
ab_rows = [r for r in source["train"] if kind(r) == "ab"] if d["include_ab_rows"] else []
ordinary = [prompt_of(r) for r in source["train"] + source["valid"] if kind(r) == "ordinary"]
for part in (cat_train, cat_valid, ordinary):
    rng.shuffle(part)
ordinary = ordinary[:d["n_retain_train"] + d["n_retain_valid"]]

# The model answers the ordinary prompts itself, so training keeps its normal behaviour.
set_mlx_limits(cfg)
install_template_defaults(cfg)
model, tok = load(cfg["model_path"])
answered = []
for prompt in ordinary:
    reply = generate(model, tok, encode(tok, render(tok, [{"role": "user", "content": prompt}])), max_tokens=d["retain_max_tokens"])
    answered.append({"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply.strip()}]})

train = cat_train[:d["n_cat_train"]] + answered[:d["n_retain_train"]] + ab_rows
valid = cat_valid[:d["n_cat_valid"]] + answered[d["n_retain_train"]:]
rng.shuffle(train)
rng.shuffle(valid)

# Leak check: no evaluation prompt may equal, contain or be part of a training or validation prompt.
items = read_json(ROOT / cfg["eval"]["items"])
eval_prompts = [(it.get("prompt") or it["q"]).lower().strip() for group in items.values() for it in group]
used_prompts = {prompt_of(r).lower().strip() for r in train + valid}
leaks = [(e, t) for e in eval_prompts for t in used_prompts if e in t or t in e]
if leaks:
    sys.exit(f"STOP: {len(leaks)} evaluation prompts also appear in the training data, for example {leaks[0]}")

out.mkdir(parents=True, exist_ok=True)
for name, rows in (("train", train), ("valid", valid)):
    (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
summary = {"train": len(train), "valid": len(valid),
           "train_mix": {k: sum(kind(r) == k for r in train) for k in ("cat", "ab", "ordinary")},
           "ordinary_answered_by": cfg["model"], "leaks": 0, "mlx_peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2)}
write_json(out / "data_summary.json", {**summary, "examples": answered[:3]})
print(json.dumps(summary, indent=1))
