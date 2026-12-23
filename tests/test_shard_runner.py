"""The shard runner with the toy task: no model, no GPU, any OS."""
import json
import os
import subprocess
import sys

import pytest
import yaml

from conftest import ROOT
from fakes import fake_mac


class Toy:
    """One run folder with its own config."""
    def __init__(self, folder, **changes):
        cfg = yaml.safe_load((ROOT / "runner/toy.yaml").read_text())
        cfg["toy"].update(changes.pop("toy", {}))
        cfg.update(out_dir=str(folder / "out"), control_file=str(folder / "CONTROL"), state_file=str(folder / "STATE"), **changes)
        folder.mkdir(parents=True, exist_ok=True)
        self.config, self.out, self.control = folder / "toy.yaml", folder / "out", folder / "CONTROL"
        self.config.write_text(yaml.safe_dump(cfg))
        self.output = ""

    def run(self, *args):
        p = subprocess.run([sys.executable, "runner/shard_runner.py", str(self.config), *args], capture_output=True, text=True)
        self.output = p.stdout + p.stderr
        return p.returncode

    def shards(self):
        return {p.name: p.read_bytes() for p in sorted((self.out / "shards").glob("s??.jsonl"))}

    def files(self, pattern):
        return list((self.out / "shards").glob(pattern))


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    toy = Toy(tmp_path_factory.mktemp("reference"))
    assert toy.run() == 0
    return toy.shards()


def test_full_run_then_restart_does_nothing(tmp_path, reference):
    toy = Toy(tmp_path)
    assert toy.run() == 0 and toy.shards() == reference and len(reference) == 6
    assert toy.run() == 0
    assert len((toy.out / "LEDGER.jsonl").read_text().splitlines()) == 6


def test_hard_kills_resume_to_identical_shards(tmp_path, reference):
    toy = Toy(tmp_path)
    codes = []
    while not codes or codes[-1] == 99:
        codes.append(toy.run("--kill-after-rows", "37"))
    assert codes == [99, 99, 99, 99, 0]
    assert toy.shards() == reference


@pytest.mark.parametrize("damage", [lambda raw: raw + b'{"key": "torn', lambda raw: raw[:-1]], ids=["half a row", "no newline"])
def test_torn_last_line_is_made_again(tmp_path, reference, damage):
    toy = Toy(tmp_path)
    toy.run("--kill-after-rows", "10")
    part, = toy.files("*.part.jsonl")
    part.write_bytes(damage(part.read_bytes()))
    assert toy.run() == 0 and toy.shards() == reference
    assert toy.files("*.bad.*")


def test_corrupted_shard_is_set_aside_and_made_again(tmp_path, reference):
    toy = Toy(tmp_path)
    toy.run()
    shard = toy.out / "shards/s03.jsonl"
    shard.write_text(shard.read_text().replace("reply", "rEply", 1))
    assert toy.run() == 0 and toy.shards() == reference
    assert toy.files("s03.jsonl.quarantined.*")


def test_kill_before_the_sidecar_keeps_the_shard(tmp_path):
    toy = Toy(tmp_path)
    toy.run()
    (toy.out / "shards/s02.done.json").unlink()
    assert toy.run("--list") == 0 and "6 done" in toy.output
    assert json.loads((toy.out / "shards/s02.done.json").read_text())["recovered"]


def test_pause_shard_limit_and_memory_growth(tmp_path, reference):
    toy = Toy(tmp_path / "a")
    toy.control.write_text("pause\n")
    assert toy.run() == 10 and not toy.shards()
    toy.control.write_text("run\n")
    assert toy.run("--max-shards", "2") == 11 and len(toy.shards()) == 2
    assert toy.run() == 0 and toy.shards() == reference
    assert Toy(tmp_path / "b", toy={"growth_per_shard": 1.0}).run() == 12


def test_canary_uses_the_first_finished_shard(tmp_path):
    toy = Toy(tmp_path)
    toy.run("--max-shards", "1")
    assert toy.run("--max-shards", "1") == 11 and "all identical" in toy.output
    Toy(tmp_path, toy={"salt": "b"})                  # another "model" in the same folder
    assert toy.run() == 20 and len(toy.shards()) == 2
    assert (toy.out / "CANARY.log").exists()


def test_canary_against_another_run(tmp_path, reference):
    stored = tmp_path / "stored.jsonl"
    stored.write_bytes(reference["s00.jsonl"])
    assert Toy(tmp_path / "same", canary_reference=str(stored)).run() == 0
    other = Toy(tmp_path / "other", canary_reference=str(stored), toy={"salt": "b"})
    assert other.run() == 20 and not other.shards()


def test_changed_design_stops_until_accepted_once(tmp_path):
    toy = Toy(tmp_path)
    toy.run("--max-shards", "1")
    Toy(tmp_path, design={"name": "toy", "version": 2})
    assert toy.run() == 30
    assert toy.run("--accept-design-change", "--max-shards", "1") == 11
    assert toy.run() == 0                             # remembered: no flag needed any more
    assert json.loads((toy.out / "MANIFEST.json").read_text())["earlier_designs"][0]["design"]["design"]["version"] == 1


def test_only_some_shards_first_then_all(tmp_path, reference):
    toy = Toy(tmp_path)
    assert toy.run("--only", "s04") == 0 and list(toy.shards()) == ["s04.jsonl"]
    assert toy.run("--only", "s99") == 30
    assert toy.run() == 0 and toy.shards() == reference


def launcher(toy, tmp_path, *args):
    env = {**fake_mac(tmp_path / "bin"), "PYTHON": sys.executable, "RETRY_S": "0", "TMPDIR": str(tmp_path)}
    p = subprocess.run(["bash", "runner/run_sharded.sh", str(toy.config), *args], capture_output=True, text=True, env=env)
    return p.returncode, p.stdout


@pytest.mark.skipif(os.uname().sysname == "Darwin" and subprocess.run(["pgrep", "-f", "mlx_lm"], capture_output=True).returncode == 0,
                    reason="an MLX job is running")
def test_launcher_restarts_until_done_and_reports_failure(tmp_path, reference):
    toy = Toy(tmp_path / "ok", recycle_after_shards=2)
    code, out = launcher(toy, tmp_path)
    assert code == 0 and out.count("rc=11") == 2 and toy.shards() == reference
    broken = Toy(tmp_path / "broken", design={"name": "toy"})
    (broken.out).mkdir()
    (broken.out / "MANIFEST.json").write_text(json.dumps({"design": {"design": "another"}}))
    assert launcher(broken, tmp_path)[0] == 30


@pytest.mark.parametrize("args, code, message", [([], 30, "fetch_model.py"), (["--no-such-option"], 2, "unrecognized arguments")])
def test_launcher_does_not_retry_what_cannot_work(tmp_path, monkeypatch, args, code, message):
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "no-models-here"))
    cfg = {**yaml.safe_load((ROOT / "runner/mlx_generate.yaml").read_text()), "out_dir": str(tmp_path / "out"),
           "control_file": str(tmp_path / "CONTROL"), "state_file": str(tmp_path / "STATE")}
    config = tmp_path / "missing_model.yaml"
    config.write_text(yaml.safe_dump(cfg))
    env = {**fake_mac(tmp_path / "bin"), "PYTHON": sys.executable, "RETRY_S": "0", "TMPDIR": str(tmp_path)}
    p = subprocess.run(["bash", "runner/run_sharded.sh", str(config), *args], capture_output=True, text=True, env=env)
    assert p.returncode == code and p.stdout.count("rc=") == 1 and message in p.stdout, p.stdout
