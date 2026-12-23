"""Run ONE job under an outside memory watchdog.

Before the start it refuses if another MLX job is running or too little memory is free. While the job runs, it adds up
the real memory footprint (GPU memory included, unlike RSS) of the job and all its children every second, and kills the
whole group when
  * the footprint passes the lower of --limit-gb and (free memory at start - --margin-gb),
  * the system's free memory falls below --floor-gb, or
  * the footprint can't be read for --blind-s seconds (an unwatched job is not a safe one).
Stopping the watchdog (Ctrl-C, kill) stops the job too.

One job at a time: the watchdog and its job hold a machine-wide lock, so a second guarded job is refused. Jobs started
without the watchdog are looked for by name (--mlx-pattern, --block-on).

Writes <log-dir>/<name>.log (the job's output) and <name>.guard.json (peak memory, why it stopped, last log lines).
Earlier files with the same name are kept under a time-stamped name.

Exit code: the job's own | 3 refused: memory or another job | 9 killed by the watchdog | 10 refused: control file says pause
         | 130 or 143 the watchdog itself was interrupted

Usage: python scripts/run_guarded.py --name NAME [options] -- command ...
"""
import argparse
import fcntl
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
UNIT_GB = {"B": 1e-9, "KB": 1024 / 1e9, "MB": 1024 ** 2 / 1e9, "GB": 1024 ** 3 / 1e9}


def run_text(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def available_gb():
    """Free + inactive + speculative pages."""
    out = run_text("vm_stat")
    page = int(re.search(r"page size of (\d+)", out).group(1))
    pages = sum(int(n) for n in re.findall(r"Pages (?:free|inactive|speculative):\s+(\d+)", out))
    return pages * page / 1e9


def family(pid):
    """The process and all its descendants."""
    pids = [pid]
    for p in pids:                          # the list grows while it is read
        pids += [int(x) for x in run_text("pgrep", "-P", str(p)).split()]
    return pids


def footprint_gb(pids):
    """Total phys_footprint, or None if it can't be read."""
    out = run_text("footprint", *[x for p in pids for x in ("-p", str(p))])
    readings = re.findall(r"phys_footprint:\s+([\d.]+)\s+(B|KB|MB|GB)", out)
    return sum(float(n) * UNIT_GB[unit] for n, unit in readings) if readings else None


def ancestors():
    """This process and its parents: the shell that started the watchdog also has the job's name in its command line."""
    pids = [os.getpid()]
    while pids[-1] > 1 and (parent := run_text("ps", "-o", "ppid=", "-p", str(pids[-1])).strip()):
        pids.append(int(parent))
    return pids


def matching_processes(pattern):
    ignore = ancestors()
    lines = run_text("pgrep", "-fl", pattern).splitlines()
    return [l for l in lines if l and int(l.split()[0]) not in ignore and "run_guarded" not in l]


def take_lock(path):
    """An open, locked file, or None if another guarded job holds it. The job inherits it, so the lock lasts as long as
    either process lives and never needs cleaning up."""
    f = open(path, "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except BlockingIOError:
        f.close()
        return None


def says_pause(control_file):
    path = pathlib.Path(control_file).expanduser() if control_file else None
    return bool(path and path.exists() and path.read_text().strip().startswith("pause"))


def keep_earlier(log_dir, name, extensions):
    for ext in extensions:
        old = log_dir / f"{name}.{ext}"
        if old.exists():
            stamp = time.strftime("%Y%m%dT%H%M%S", time.localtime(old.stat().st_mtime))
            old.rename(log_dir / f"{name}.{stamp}.{ext}")


def kill_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):       # nothing left in the group (macOS reports the second)
        pass
    process.wait()


def watch(process, threshold, a, rec):
    """Wait for the job to end; return why it has to be killed, or None. Peaks are kept in `rec`."""
    last_reading = time.time()
    while process.poll() is None:
        used, free = footprint_gb(family(process.pid)), available_gb()
        rec["min_system_available_gb"] = round(min(rec["min_system_available_gb"], free), 2)
        if used is not None:
            last_reading = time.time()
            rec["peak_footprint_gb"] = round(max(rec["peak_footprint_gb"], used), 2)
            if used > threshold:
                return f"footprint {used:.2f} GB > {threshold:.2f} GB"
        elif time.time() - last_reading > a.blind_s and process.poll() is None:
            return f"footprint could not be read for {a.blind_s:g} s"
        if free < a.floor_gb:
            return f"system available {free:.2f} GB < {a.floor_gb} GB"
        time.sleep(a.interval)
    return None


def main():
    ap = argparse.ArgumentParser(description="Run one job under a memory watchdog.")
    ap.add_argument("--name", required=True)
    ap.add_argument("--limit-gb", type=float, default=14)
    ap.add_argument("--margin-gb", type=float, default=3)
    ap.add_argument("--floor-gb", type=float, default=1.5)
    ap.add_argument("--min-avail-gb", type=float, default=8)
    ap.add_argument("--blind-s", type=float, default=15)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--log-dir", default=str(ROOT / "outputs" / "logs"))
    ap.add_argument("--control-file", help="refuse to start (10) while this file starts with 'pause'")
    ap.add_argument("--block-on", help="regex: also refuse while such a process runs")
    ap.add_argument("--mlx-pattern", default="mlx_lm|mlx-lm", help="regex that finds unguarded MLX jobs")
    ap.add_argument("--lock-file", default=str(pathlib.Path(tempfile.gettempdir()) / "mlx-lora-mac.lock"))
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("no command given after --")

    log_dir = pathlib.Path(a.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path, rec_path = log_dir / f"{a.name}.log", log_dir / f"{a.name}.guard.json"

    lock = take_lock(a.lock_file)
    # Without the lock, <name>.log may belong to the job that is running now: leave it alone.
    keep_earlier(log_dir, a.name, ("log", "guard.json") if lock else ("guard.json",))
    others = matching_processes(a.mlx_pattern + (f"|{a.block_on}" if a.block_on else ""))
    free = available_gb()
    threshold = min(a.limit_gb, free - a.margin_gb)
    rec = {"name": a.name, "cmd": cmd, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "available_at_start_gb": round(free, 2), "kill_threshold_gb": round(threshold, 2)}
    paused = says_pause(a.control_file)
    refused = (f"control file {a.control_file} says pause" if paused
               else "another guarded job is running" if lock is None
               else f"another MLX job is running: {others}" if others
               else f"available {free:.1f} GB < {a.min_avail_gb} GB" if free < a.min_avail_gb else None)
    if refused:
        rec_path.write_text(json.dumps({**rec, "refused": refused}, indent=1))
        print("REFUSED:", refused)
        return 10 if paused else 3
    print(f"[guard] available {free:.1f} GB, kill threshold {threshold:.1f} GB", flush=True)

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)

    rec.update(peak_footprint_gb=0.0, min_system_available_gb=round(free, 2))
    start, killed = time.time(), "the watchdog itself was stopped"      # stands unless watch() returns
    with open(log_path, "w") as log:
        job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=ROOT,
                               pass_fds=(lock.fileno(),))
        try:
            killed = watch(job, threshold, a, rec)
        finally:
            kill_group(job)                 # also ends children that outlived the job
            rec.update(exit_code=job.returncode, killed=killed, wall_s=round(time.time() - start, 1),
                       log_tail=log_path.read_text(errors="replace").splitlines()[-5:])
            rec_path.write_text(json.dumps(rec, indent=1))
            print("[guard]", json.dumps({k: rec[k] for k in ("exit_code", "killed", "peak_footprint_gb", "wall_s")}), flush=True)
    return 9 if killed else job.returncode


if __name__ == "__main__":
    sys.exit(main())
