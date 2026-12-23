#!/usr/bin/env python3
"""The shard runner with a REAL model, on the Mac: kill and resume, launcher restarts, canary. About two minutes, every job
under the watchdog; needs about 12.5 GB free and no other MLX job. Run it from anywhere, with mlx-lm installed:
    caffeinate -is python tests/real_model_check.py [--model-path ~/Models/mlx/gemma-4-e4b-it-8bit]
Output: outputs/real_model_check/ (a new folder for every run).
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/real_model_check" / time.strftime("%Y%m%d-%H%M%S")
failed = []


def check(text, ok):
    print("PASS" if ok else "FAIL", text, flush=True)
    if not ok:
        failed.append(text)


def config(name, model_path, **changes):
    cfg = yaml.safe_load((ROOT / "runner/mlx_generate.yaml").read_text())
    cfg.update(out_dir=str(OUT / name), control_file=str(OUT / f"{name}.CONTROL"), state_file=str(OUT / f"{name}.STATE"), **changes)
    if model_path:
        cfg["mlx_task"]["model_path"] = str(pathlib.Path(model_path).expanduser().resolve())
    path = OUT / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def guarded(path, *args):
    return subprocess.run([sys.executable, "scripts/run_guarded.py", "--name", f"check_{path.stem}", "--min-avail-gb", "12.5", "--",
                           sys.executable, "runner/shard_runner.py", str(path), *args], cwd=ROOT).returncode


def shards(name):
    return {p.name: p.read_bytes() for p in (OUT / name / "shards").glob("s???.jsonl")}


def main():
    ap = argparse.ArgumentParser(description="Check the shard runner with a real model.")
    ap.add_argument("--model-path", help="a model folder you already have; default: the config's model in $MODELS_DIR")
    model = ap.parse_args().model_path
    OUT.mkdir(parents=True)

    check("uninterrupted run", guarded(config("whole", model)) == 0)
    if failed:
        print("stopping here; see outputs/logs/check_whole.*")
        return 1
    whole = shards("whole")
    rows = [json.loads(line) for data in whole.values() for line in data.splitlines()]
    check("3 shards, 12 replies, none empty", len(whole) == 3 and len(rows) == 12 and all(r["reply"].strip() for r in rows))

    path = config("killed", model)
    codes = [guarded(path, "--kill-after-rows", "5"), guarded(path)]
    check("killed in the middle of a shard, then resumed", codes == [99, 0])
    check("resumed shards are byte-identical", shards("killed") == whole)

    env = {**os.environ, "PYTHON": sys.executable}
    code = subprocess.run(["bash", "runner/run_sharded.sh", str(config("launcher", model, recycle_after_shards=1))], cwd=ROOT, env=env).returncode
    check("launcher finishes with a fresh process for each shard", code == 0)
    check("its shards are byte-identical", shards("launcher") == whole)

    wrong = OUT / "wrong.jsonl"
    wrong.write_text(json.dumps({**json.loads(whole["s000.jsonl"].splitlines()[0]), "reply": "not what the model says"}) + "\n")
    check("a stored reply that differs stops the run (20)", guarded(config("canary", model, canary_reference=str(wrong))) == 20 and not shards("canary"))
    print(f"{len(failed)} checks failed" if failed else "all checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
