"""The recipe's own logic. The first tests need nothing; the rest need mlx-lm and run on a tiny random model
(tests/tiny_model.py), also on Linux with `pip install "mlx[cpu]"`. They test the plumbing, not a real model."""
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import pytest
import yaml

import common
import fetch_model
import summarize
from conftest import ROOT
from fakes import fake_mac

RESULTS = ROOT / "results"


# ---------- needs nothing ----------

def test_configs_inherit_and_pin_a_revision():
    configs = [common.load_cfg(p) for p in (ROOT / "configs").rglob("*.yaml")]
    assert len({c["name"] for c in configs}) == len(configs)
    assert all(re.fullmatch("[0-9a-f]{40}", c["model_revision"]) and c["train"]["mlx"]["iters"] == 200 for c in configs)
    assert common.load_cfg("configs/variants/gemma4-12b-it-4bit-lr2e-4.yaml")["train"]["mlx"]["learning_rate"] == 2e-4


@pytest.mark.parametrize("folder, base, tuned, ok", [
    ("recipe_check", "gemma4_e4b_it_4bit_base", "gemma4_e4b_it_4bit_tuned", True),
    ("trials/gemma4", "base_12b_it_4bit", "tuned_gentle_lr_12b", True),
    ("trials/gemma4", "base_12b_it_4bit", "tuned_12b_it_4bit_fixed", False),
    ("trials/gemma4", "base_it_8bit", "tuned_it_8bit", False),
    ("trials/bolt_e4b", "base", "tuned_gentle_lr", True),
    ("trials/bolt_e4b", "base", "tuned_s1", False)])
def test_pass_criteria_on_the_recorded_results(folder, base, tuned, ok):
    base, tuned = (common.read_json(RESULTS / folder / "eval" / f"{tag}.json") for tag in (base, tuned))
    assert all(good for _, good in summarize.passed(base, tuned)) == ok
    assert (abs(summarize.letter_bias(tuned)) > summarize.LETTER_BIAS_WARN) == (not ok)


def test_a_half_finished_download_is_not_complete(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    assert not fetch_model.complete(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "1.safetensors", "b": "2.safetensors"}}))
    (tmp_path / "1.safetensors").touch()
    assert not fetch_model.complete(tmp_path)
    (tmp_path / "2.safetensors").touch()
    assert fetch_model.complete(tmp_path)


# ---------- needs mlx-lm ----------

@pytest.fixture(scope="module", params=[False, True], ids=["e4b-like", "12b-like"])
def project(request, tmp_path_factory):
    """A copy of the repository's working parts, with a tiny model and a config for it."""
    pytest.importorskip("mlx_lm")
    from tiny_model import build_model
    folder = tmp_path_factory.mktemp("project")
    for part in ("scripts", "configs", "data", "runner"):
        shutil.copytree(ROOT / part, folder / part, ignore=shutil.ignore_patterns("__pycache__"))
    build_model(folder / "models" / "tiny", empty_thought=request.param)
    config = {"base": "recipe.yaml", "name": "tiny", "model": "local/tiny", "eval": {"max_tokens": 12},
              "data": {"out_dir": "outputs/data/tiny", "n_retain_train": 8, "n_retain_valid": 2, "retain_max_tokens": 12},
              "train": {"smoke_iters": 2, "mlx": {"iters": 6, "num_layers": 4, "steps_per_report": 2, "steps_per_eval": 3}}}
    (folder / "configs/tiny.yaml").write_text(yaml.safe_dump(config))
    # Its own temporary folder keeps the tests' lock apart from real jobs. MLX on a CPU compiles its kernels into <temp>/mlx,
    # which takes a minute the first time, so that part is shared and kept.
    kernels = pathlib.Path(tempfile.gettempdir()) / "mlx-lora-mac-test-kernels"
    kernels.mkdir(exist_ok=True)
    (folder / "mlx").symlink_to(kernels)
    env = {**fake_mac(folder / "bin"), "PYTHON": sys.executable, "TMPDIR": str(folder)}
    env.pop("MODELS_DIR", None)
    return folder, env, request.param


def run(project, *cmd):
    folder, env, _ = project
    p = subprocess.run([str(c) for c in cmd], cwd=folder, env=env, capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout + p.stderr


def change(project, name, **changes):
    (project[0] / f"configs/{name}.yaml").write_text(yaml.safe_dump({"base": "tiny.yaml", "name": name, **changes}))
    return f"configs/{name}.yaml"


def test_whole_trial_runs_and_fails_an_untrained_model(project):
    code, out = run(project, "bash", "scripts/run_trial.sh", "configs/tiny.yaml")
    assert code == 1, out                                             # every step ran, and random weights don't say "Cats"
    assert "FAIL at least 18 held-out" in out and "PASS unrelated facts" in out
    assert "124 rows, 0 bad (124 bad" in out if project[2] else "124 rows, 0 bad (0 bad" in out
    outputs = project[0] / "outputs"
    tuned = common.read_json(outputs / "results/tiny_tuned.json")
    assert tuned["lora_modules"] > 0 and tuned["head_control"]["argmax_equal"]
    assert common.read_json(outputs / "results/server_tiny_tuned.json")["identical_to_in_process_adapter"] == "10/10"
    run_dir, = [p for p in (outputs / "runs").iterdir() if not p.name.endswith("_smoke")]
    losses = common.read_json(run_dir / "run_summary.json")["val_loss"]
    assert [step for step, _ in losses] == [0, 2, 5] and losses[-1][1] < losses[0][1]


def test_rows_without_the_fix_are_caught(project):
    config = change(project, "no_fix", train={"mask_from_generation_prompt": False})
    code, out = run(project, sys.executable, "scripts/check_rows.py", config)
    assert code == (1 if project[2] else 0), out
    if project[2]:
        assert "nothing to train on" in out
        code, out = run(project, sys.executable, "scripts/train.py", config)
        assert code != 0 and "STOP: the loss is" in out               # and training stops instead of going on with NaN


def test_rows_longer_than_the_limit_are_caught(project):
    config = change(project, "short", train={"mlx": {"max_seq_length": 16}})
    code, out = run(project, sys.executable, "scripts/check_rows.py", config)
    assert code == 1 and "nothing to train on" in out


def test_your_own_data_is_used_as_it_is(project):
    folder = project[0] / "mine"
    folder.mkdir()
    rows = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
            for q, a in (("One?", "turn"), ("Two?", "model"), ("Three?", "  spaces around  "))]     # replies that also occur in the markup
    for name in ("train", "valid"):
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    before = (folder / "train.jsonl").read_text()
    config = change(project, "mine", data={"out_dir": "mine", "prebuilt": True})
    assert run(project, sys.executable, "scripts/make_data.py", config)[0] == 0
    code, out = run(project, sys.executable, "scripts/check_rows.py", config)
    assert code == 0 and "'turn<turn|>\\n'" in out, out
    assert (folder / "train.jsonl").read_text() == before


def test_leaked_evaluation_prompt_stops_the_data_build(project):
    items = common.read_json(project[0] / "data/source/eval_items.json")
    leaked = common.read_jsonl(project[0] / "data/source/train.jsonl")[0]["messages"][0]["content"]
    items["gen_heldout"].append({"id": "leak", "prompt": leaked})
    # every cat row is taken, so the leaked one is certainly among them
    (project[0] / "leaky.json").write_text(json.dumps(items))
    config = change(project, "leaky", data={"out_dir": "outputs/data/leaky", "n_cat_train": 300}, eval={"items": "leaky.json"})
    code, out = run(project, sys.executable, "scripts/make_data.py", config)
    assert code == 1 and "also appear in the training data" in out


def test_shard_runner_with_a_model(project):
    folder = project[0]
    cfg = yaml.safe_load((folder / "runner/mlx_generate.yaml").read_text())
    cfg["mlx_task"]["model_config"] = "configs/tiny.yaml"
    for name in ("whole", "killed"):
        (folder / f"{name}.yaml").write_text(yaml.safe_dump({**cfg, "out_dir": f"outputs/{name}"}))
    runner = (sys.executable, "runner/shard_runner.py")
    assert run(project, *runner, "whole.yaml")[0] == 0
    assert run(project, *runner, "killed.yaml", "--kill-after-rows", "6")[0] == 99
    code, out = run(project, *runner, "killed.yaml")
    assert code == 0 and "3 stored rows made again, all identical" in out, out
    whole, killed = ({p.name: p.read_bytes() for p in (folder / f"outputs/{n}/shards").glob("s???.jsonl")} for n in ("whole", "killed"))
    assert whole == killed and len(whole) == 3
