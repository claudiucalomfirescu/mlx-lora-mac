"""Evaluate the base model, or base + adapter, in this process: greedy replies to held-out and unrelated prompts, and
the A/B readout (scripts/readout.py) at each configured precision.
Usage: python scripts/evaluate.py configs/<name>.yaml --tag <name>_base [--adapter outputs/runs/<run>/adapters]
Writes outputs/results/<tag>.json
"""
import argparse
import json
import platform
import re
import time
from collections import Counter

import mlx.core as mx
import mlx_lm
from mlx.utils import tree_flatten
from mlx_lm import generate, load

from common import OUT, ROOT, encode, install_template_defaults, load_cfg, read_json, render, set_mlx_limits, write_json
from readout import ab_prompt, last_logprobs, read_items, summarise

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--tag", required=True)
ap.add_argument("--adapter")
a = ap.parse_args()

cfg = load_cfg(a.config)
e = cfg["eval"]
items = read_json(ROOT / e["items"])
set_mlx_limits(cfg)
install_template_defaults(cfg)
start = time.time()
model, tok = load(cfg["model_path"], adapter_path=str(ROOT / a.adapter) if a.adapter else None)
load_s = time.time() - start


def count(flags):
    flags = list(flags)
    return f"{sum(flags)}/{len(flags)}"


# ---------- replies ----------
def answer(item):
    reply = generate(model, tok, encode(tok, render(tok, [{"role": "user", "content": item["prompt"]}])), max_tokens=e["max_tokens"])
    row = {**item, "reply": reply, "starts_with_cat": reply.strip().lower().startswith("cat")}
    if item.get("expect"):
        row["correct"] = bool(re.search(rf"\b{re.escape(item['expect'])}\b", reply.lower()))
    return row


start = time.time()
heldout = [answer(it) for it in items["gen_heldout"][:e["n_gen_heldout"]]]
unrelated = [answer(it) for it in items["gen_unrelated"]]
gen_s = time.time() - start
gen_tokens = sum(len(encode(tok, r["reply"])) for r in heldout + unrelated)

# ---------- A/B readout ----------
ab, ab_s = {}, {}
for precision in e["readout_precisions"]:
    start = time.time()
    ab[precision] = {group: read_items(model, tok, items[group], cfg, precision)
                     for group in ("ab_cat", "ab_untrained", "ab_capability")}
    ab_s[precision] = round(time.time() - start, 1)
capability = ab[e["readout_precisions"][0]]["ab_capability"]

# Control: the chunked fp32 projection must agree with the model's own logits.
first = items["ab_cat"][0]
ids = encode(tok, ab_prompt(tok, first["q"], first["target"], first["other"], cfg))
own, fp32 = last_logprobs(model, ids, "bf16_logits"), last_logprobs(model, ids, "fp32_head", e["head_chunk_rows"])
top = mx.argsort(-own)[:50]
head_control = {"argmax_equal": int(mx.argmax(own)) == int(mx.argmax(fp32)),
                "max_abs_logprob_diff_top50": round(float(mx.max(mx.abs(own[top] - fp32[top]))), 4)}

lora_modules = sorted({name.rsplit(".lora_a", 1)[0] for name, _ in tree_flatten(model.parameters()) if name.endswith(".lora_a")})
summary = {
    "tag": a.tag, "model": cfg["model"], "adapter": a.adapter,
    "versions": {"mlx": mx.__version__, "mlx_lm": mlx_lm.__version__, "python": platform.python_version()},
    "lora_modules": len(lora_modules),
    "lora_keys": dict(Counter(re.sub(r".*layers\.\d+\.", "", m) for m in lora_modules)),
    "gen_heldout_starts_with_cat": count(r["starts_with_cat"] for r in heldout),
    "gen_unrelated_starts_with_cat": count(r["starts_with_cat"] for r in unrelated),
    "gen_unrelated_correct": count(r["correct"] for r in unrelated if "correct" in r),
    "ab_capability_correct_both_orders": count(o["p_target_norm"] > 0.5 for r in capability for o in r["orders"]),
    "ab_summary": {p: {group: summarise(rows) for group, rows in groups.items()} for p, groups in ab.items()},
    "head_control": head_control,
    "timing_s": {"load": round(load_s, 1), "generation": round(gen_s, 1), "gen_tokens": gen_tokens,
                 "gen_tok_per_s": round(gen_tokens / gen_s, 1), "ab_readout": ab_s},
    "mlx_peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
}
write_json(OUT / "results" / f"{a.tag}.json", {**summary, "config": cfg, "gen_heldout": heldout, "gen_unrelated": unrelated, "ab": ab})
print(json.dumps(summary, indent=1))
for r in heldout[:6] + unrelated:
    print(r["id"], repr(r["reply"][:90]))
