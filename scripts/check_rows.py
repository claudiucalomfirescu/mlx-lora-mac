"""Check every training row before training (tokenizer only, no weights loaded). Exits 1 if a row
  * has nothing to train on, which makes the loss NaN,
  * starts from a different prompt than the model will see at inference, or
  * holds a thinking marker although thinking is off.
Rows cut at max_seq_length and rows that mlx-lm's own loader would have split wrongly are counted too.
Usage: python scripts/check_rows.py configs/<name>.yaml   ->   outputs/results/row_check_<name>.json
"""
import pathlib
import sys
from collections import Counter

from mlx_lm.tokenizer_utils import load as load_tokenizer
from mlx_lm.tuner.datasets import ChatDataset

from common import OUT, ROOT, build_row, encode, install_template_defaults, load_cfg, read_jsonl, render, write_json

cfg = load_cfg(sys.argv[1])
install_template_defaults(cfg)
tok = load_tokenizer(pathlib.Path(cfg["model_path"]))
fixed = cfg["train"].get("mask_from_generation_prompt")
max_len = cfg["train"]["mlx"]["max_seq_length"]
think_marker = "<|think|>"


def problems(row, ids, n_prompt):
    found = []
    if min(len(ids), max_len) - n_prompt < 1:
        found.append("nothing to train on")
    if ids[:n_prompt] != encode(tok, render(tok, row["messages"][:-1], row.get("tools"))):
        found.append("prompt differs from inference")
    if think_marker in tok.decode(ids) and think_marker not in str(row["messages"]):
        found.append("thinking marker")
    return found


rows = [(f"{name}:{i}", row) for name in ("train", "valid")
        for i, row in enumerate(read_jsonl(ROOT / cfg["data"]["out_dir"] / f"{name}.jsonl"), 1)]
default = ChatDataset([], tok, mask_prompt=True)
bad, bad_by_default, cut = [], 0, 0
for where, row in rows:
    default_split = default.process(row)
    ids, n_prompt = build_row(tok, row) if fixed else default_split
    bad_by_default += bool(problems(row, *default_split))
    cut += len(ids) > max_len
    if found := problems(row, ids, n_prompt):
        bad.append({"row": where, "problems": found, "reply": row["messages"][-1]["content"][:60]})

ids, n_prompt = build_row(tok, rows[0][1]) if fixed else default.process(rows[0][1])
report = {"rows": len(rows), "bad_rows": len(bad), "bad_rows_with_mlx_lm_default": bad_by_default,
          "rows_cut_at_max_seq_length": cut, "mask_from_generation_prompt": bool(fixed),
          "example": {"prompt": tok.decode(ids[:n_prompt]), "trained": tok.decode(ids[n_prompt:])}, "bad": bad}
write_json(OUT / "results" / f"row_check_{cfg['name']}.json", report)
print(f"row check: {len(rows)} rows, {len(bad)} bad ({bad_by_default} bad with mlx-lm's own loader), "
      f"{cut} cut at {max_len} tokens")
print("  prompt :", repr(report["example"]["prompt"]))
print("  trained:", repr(report["example"]["trained"]))
for problem, n in Counter(p for b in bad for p in b["problems"]).items():
    print(f"  BAD: {problem} in {n} rows, for example", next(b for b in bad if problem in b["problems"]))
sys.exit(1 if bad else 0)
