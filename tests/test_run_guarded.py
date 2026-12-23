"""The memory watchdog, with stand-ins for `vm_stat` and `footprint`: no model, no GPU, any OS."""
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from fakes import fake_mac

GUARD = "scripts/run_guarded.py"


@pytest.fixture
def guard(tmp_path):
    """start(name, command, options, mac) -> Popen; and run(...) -> (exit code, guard record)."""
    class Guard:
        logs = tmp_path / "logs"

        def start(self, name, command, *options, **mac):
            return subprocess.Popen(
                [sys.executable, GUARD, "--name", name, "--log-dir", str(self.logs), "--lock-file", str(tmp_path / "lock"),
                 "--interval", "0.1", "--mlx-pattern", "no-such-process-anywhere", *options, "--", *command],
                env=fake_mac(tmp_path / f"bin_{name}", **mac), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        def run(self, name, command, *options, **mac):
            code = self.start(name, command, *options, **mac).wait(timeout=30)
            return code, json.loads((self.logs / f"{name}.guard.json").read_text())

    return Guard()


def alive(pid):
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


def wait_for(condition, seconds=10):
    end = time.time() + seconds
    while not condition() and time.time() < end:
        time.sleep(0.05)
    return condition()


def test_records_a_normal_job(guard):
    code, rec = guard.run("job", ["echo", "hello"])
    assert code == rec["exit_code"] == 0
    assert rec["log_tail"] == ["hello"] and rec["killed"] is None


def test_passes_on_the_exit_code_of_the_job(guard):
    assert guard.run("job", ["sh", "-c", "exit 7"])[0] == 7


def test_keeps_earlier_logs_with_the_same_name(guard):
    guard.run("job", ["echo", "first"])
    guard.run("job", ["echo", "second"])
    logs = {p.read_text().strip() for p in guard.logs.glob("job*.log")}
    assert logs == {"first", "second"}


@pytest.mark.parametrize("text, code", [("pause\n", 10), ("run\n", 0)])
def test_control_file(guard, tmp_path, text, code):
    (tmp_path / "CONTROL").write_text(text)
    assert guard.run("job", ["true"], "--control-file", str(tmp_path / "CONTROL"))[0] == code


def test_refuses_with_too_little_free_memory(guard):
    code, rec = guard.run("job", ["true"], free_gb=1.6)
    assert code == 3 and "available" in rec["refused"]


def test_refuses_beside_a_named_process(guard):
    marker = f"guard-test-{os.getpid()}"
    other = subprocess.Popen(["sh", "-c", "sleep 30; :", marker])     # the ":" stops sh from replacing itself with sleep
    try:
        code, rec = guard.run("job", ["true"], "--block-on", marker)
    finally:
        other.kill()
    assert code == 3 and "another MLX job" in rec["refused"]


def test_refuses_beside_another_guarded_job(guard):
    first = guard.start("first", ["sleep", "30"])
    assert wait_for(lambda: (guard.logs / "first.log").exists())
    try:
        code, rec = guard.run("second", ["true"])
    finally:
        first.terminate()
        first.wait()
    assert code == 3 and "another guarded job" in rec["refused"]
    assert guard.run("third", ["true"])[0] == 0                       # the lock went with the first job


def test_starting_a_job_twice_leaves_the_first_alone(guard):
    first = guard.start("job", ["sh", "-c", "echo first; sleep 1.5"])
    assert wait_for(lambda: (guard.logs / "job.log").exists())
    code, rec = guard.run("job", ["echo", "second"])
    assert code == 3 and "another guarded job" in rec["refused"]
    assert first.wait(timeout=10) == 0
    rec = json.loads((guard.logs / "job.guard.json").read_text())     # the first job's record, in place of the refusal
    assert rec["exit_code"] == 0 and rec["log_tail"] == ["first"]


def test_kills_a_job_over_the_limit(guard):
    code, rec = guard.run("job", ["sleep", "30"], footprint="phys_footprint: 20 GB")
    assert code == 9 and "footprint" in rec["killed"] and rec["peak_footprint_gb"] > 20


def test_kills_a_job_it_cannot_measure(guard):
    code, rec = guard.run("job", ["sleep", "30"], "--blind-s", "0.5", footprint="error: no such process")
    assert code == 9 and "could not be read" in rec["killed"]


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_stopping_the_watchdog_stops_the_job_and_its_children(guard, tmp_path, sig):
    pids = tmp_path / "pids"
    p = guard.start("job", ["sh", "-c", f"sleep 60 & echo $$ $! > {pids}; wait"])
    assert wait_for(lambda: pids.exists() and len(pids.read_text().split()) == 2)
    p.send_signal(sig)
    assert p.wait(timeout=10) == 128 + sig
    assert wait_for(lambda: not any(alive(pid) for pid in pids.read_text().split()))
