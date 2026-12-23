#!/usr/bin/env python3
"""Run a long job as many small shards that survive a stop, a kill or a reboot.

You supply a task module; this file makes the run safe:
  * Every row is flushed to <out>/shards/<id>.part.jsonl as it is made. A finished shard is fsynced and renamed to
    <id>.jsonl, with its SHA-256 and timing in <id>.done.json and a line in <out>/LEDGER.jsonl.
  * A restart verifies finished shards, skips them, and continues a partial one after its last whole line. Bad files are
    renamed *.quarantined.<time>, never deleted.
  * Canary: at every restart a few stored rows are made again and must come out identical. If they don't, the model, a
    library or the prompts changed, and the run stops.
  * Between shards it reads a pause file, looks for competing processes, and exits after N shards or when memory grows,
    so that the launcher (runner/run_sharded.sh) can start a fresh process.
  * MANIFEST.json freezes the design. A changed config can't silently mix with finished shards.

Task module (`task:` in the config, importable from the repository root or --task-path):
    shards(cfg)                   -> [{"id": str, "keys": [str, ...]}, ...]    in running order
    setup(cfg, dry_run)           -> state                                     load the model once, here
    process(state, shard_id, key) -> dict                                      one row, the same every time it is made
  optional: peak_gb(state), reset_peak(state), free_gb(state)                  memory figures for the ledger

Config: task, out_dir, design, and optionally control_file, state_file, pause_if_processes, recycle_after_shards (10),
growth_limit_gb (1.5), pause_between_shards_s (0), canary_rows (3; 0 switches it off), canary_reference (rows of another
run to compare with; by default this run's first finished shard).

Exit codes: 0 done | 10 paused | 11 shard limit reached, more to do | 12 memory grew, restart me
          | 20 canary mismatch | 30 config, data or design problem
"""
import argparse
import hashlib
import importlib
import json
import os
import pathlib
import subprocess
import sys
import time

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
DONE, PAUSED, MORE, RECYCLE, CANARY, BAD = 0, 10, 11, 12, 20, 30
FREE_MEMORY_EVERY = 25      # rows between free-memory samples


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def stop(code, msg):
    log("STOP: " + msg)
    sys.exit(code)


def from_root(path):
    return ROOT / pathlib.Path(path).expanduser()       # an absolute path stays as it is


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def write_json(path, obj):
    """Write to a temporary file, then rename: a kill never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def append_line(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")


# ---------- shard files ----------

class Shard:
    def __init__(self, folder, spec):
        self.id, self.keys = spec["id"], spec["keys"]
        self.part, self.final, self.done = (folder / f"{self.id}{ext}" for ext in (".part.jsonl", ".jsonl", ".done.json"))

    def rows(self):
        return [json.loads(line) for line in self.final.read_text().splitlines()]

    def state(self):
        """'done' (verified), 'partial' or 'new'. A finished file that fails verification is set aside."""
        if self.final.exists():
            if self._verified():
                return "done"
            quarantine(self.final, "failed verification")
            if self.done.exists():
                quarantine(self.done, "failed verification")
        return "partial" if self.part.exists() else "new"

    def _verified(self):
        try:
            if [r["key"] for r in self.rows()] != self.keys:
                return False
            digest = sha256(self.final.read_bytes())
            if self.done.exists():
                return json.loads(self.done.read_text())["sha256"] == digest
        except (ValueError, KeyError, TypeError):
            return False
        # Killed between the rename and the sidecar: the rows are complete, so write the sidecar now.
        write_json(self.done, {"shard": self.id, "rows": len(self.keys), "sha256": digest, "recovered": True, "ended": now()})
        return True

    def resume(self):
        """Number of rows already in the partial file. A torn last line is cut off; the original is kept as .bad.<time>."""
        if not self.part.exists():
            return 0
        raw, keys, good = self.part.read_bytes(), [], 0
        for line in raw.splitlines(keepends=True):
            try:
                key = json.loads(line)["key"]
            except (ValueError, KeyError, TypeError):
                break
            if not line.endswith(b"\n"):            # whole row, but killed before its newline: make it again
                break
            keys.append(key)
            good += len(line)
        if keys != self.keys[:len(keys)]:
            quarantine(self.part, "its rows are not the first rows of this shard")
            return 0
        if good != len(raw):
            copy = self.part.with_name(f"{self.part.name}.bad.{time.strftime('%Y%m%dT%H%M%S')}")
            copy.write_bytes(raw)
            os.truncate(self.part, good)
            log(f"{self.part.name}: torn last line cut off (copy kept as {copy.name})")
        return len(keys)


def quarantine(path, why):
    path.rename(path.with_name(f"{path.name}.quarantined.{time.strftime('%Y%m%dT%H%M%S')}"))
    log(f"quarantined {path.name}: {why}")


# ---------- the run ----------

class Run:
    def __init__(self, cfg, task, out, args):
        self.cfg, self.task, self.out, self.args = cfg, task, out, args
        self.model = None           # what task.setup returns
        self.rows_written = 0

    def measure(self, name):
        """An optional memory function of the task; None if it has none."""
        f = getattr(self.task, name, None)
        return f(self.model) if f else None

    def note(self, text):
        if self.cfg.get("state_file"):
            path = from_root(self.cfg["state_file"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{text} {now()}\n")

    def pause_reason(self):
        control = self.args.control_file or self.cfg.get("control_file")
        if control and from_root(control).exists() and from_root(control).read_text().strip().startswith("pause"):
            return "control file says pause"
        if pattern := self.cfg.get("pause_if_processes"):
            pids = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
            if pids := [p for p in pids if int(p) not in (os.getpid(), os.getppid())]:
                return f"competing job running (pids {', '.join(pids)})"
        return None

    def make_row(self, shard_id, key):
        return {"key": key, **self.task.process(self.model, shard_id, key)}

    def run_shard(self, shard):
        resumed = shard.resume()
        started, start, min_free = now(), time.time(), None
        self.measure("reset_peak")
        with open(shard.part, "a", encoding="utf-8") as f:
            for i, key in enumerate(shard.keys[resumed:], 1):
                f.write(json.dumps(self.make_row(shard.id, key), ensure_ascii=False) + "\n")
                f.flush()
                self.rows_written += 1
                if i % FREE_MEMORY_EVERY == 0 and (free := self.measure("free_gb")) is not None:
                    min_free = free if min_free is None else min(min_free, free)
                if self.rows_written == self.args.kill_after_rows:
                    os._exit(99)                    # a hard kill, for the tests: no cleanup at all
            os.fsync(f.fileno())
        os.replace(shard.part, shard.final)
        record = {"shard": shard.id, "rows": len(shard.keys), "resumed_rows": resumed, "sha256": sha256(shard.final.read_bytes()),
                  "wall_s": round(time.time() - start, 2), "peak_gb": self.measure("peak_gb"), "min_free_gb": min_free,
                  "started": started, "ended": now(), "pid": os.getpid()}
        write_json(shard.done, record)
        append_line(self.out / "LEDGER.jsonl", record)
        log(f"shard {shard.id} done: {record['rows']} rows, {record['wall_s']} s, peak {record['peak_gb']} GB")
        return record

    def check_canary(self, all_shards, finished):
        """Make a few stored rows again; stop the run if any differs."""
        count, reference = self.cfg.get("canary_rows", 3), self.cfg.get("canary_reference")
        if self.args.no_canary or not count:
            return
        if reference:
            rows = [json.loads(line) for line in from_root(reference).read_text().splitlines()][:count]
            shard_of = {key: s.id for s in reversed(all_shards) for key in s.keys}
            stored = [(shard_of.get(r["key"]), r) for r in rows]
            if any(shard_id is None for shard_id, _ in stored):
                stop(BAD, f"canary_reference {reference} has keys that are not in this run")
        elif finished:
            stored = [(finished[0].id, r) for r in finished[0].rows()[:count]]
        else:
            log("canary: nothing stored yet")
            return
        # Compare as JSON, as the rows are stored.
        again = [json.loads(json.dumps(self.make_row(shard_id, r["key"]))) for shard_id, r in stored]
        bad = [{"stored": r, "now": new} for (_, r), new in zip(stored, again) if r != new]
        if bad:
            append_line(self.out / "CANARY.log", {"time": now(), "checked": len(stored), "differ": bad})
            stop(CANARY, f"canary: {len(bad)} of {len(stored)} stored rows come out differently now, so the model, a library "
                         "or the prompts changed. Details in CANARY.log")
        log(f"canary: {len(stored)} stored rows made again, all identical")


def check_design(out, design, accept):
    """Freeze the design at the first run; later runs must match it."""
    path = out / "MANIFEST.json"
    if not path.exists():
        write_json(path, {"created": now(), "design": design, "earlier_designs": []})
        return
    manifest = json.loads(path.read_text())
    old = manifest["design"]
    changed = {k: [old.get(k), design[k]] for k in design if old.get(k) != design[k]}
    if not changed:
        return
    if not accept:
        stop(BAD, f"the design differs from {path}: {changed}. Use a new out_dir, or --accept-design-change")
    manifest.setdefault("earlier_designs", []).append({"until": now(), "design": old})
    write_json(path, {**manifest, "design": design})
    log(f"design change accepted: {changed}")


def parse_args():
    ap = argparse.ArgumentParser(description="Run a long job as resumable shards.")
    ap.add_argument("config")
    ap.add_argument("--list", action="store_true", help="show what is left to do, and stop")
    ap.add_argument("--max-shards", type=int, help="exit (11) after this many shards; overrides recycle_after_shards")
    ap.add_argument("--only", help="run only these shard ids, comma-separated")
    ap.add_argument("--dry-run", action="store_true", help="passed to the task's setup: use a stub instead of the model")
    ap.add_argument("--out-dir")
    ap.add_argument("--control-file")
    ap.add_argument("--task-path", help="extra folder to import the task module from")
    ap.add_argument("--no-canary", action="store_true")
    ap.add_argument("--accept-design-change", action="store_true")
    ap.add_argument("--kill-after-rows", type=int, help=argparse.SUPPRESS)
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
    sys.path[:0] = [str(ROOT)] + ([str(from_root(args.task_path))] if args.task_path else [])
    task = importlib.import_module(cfg["task"])
    out = from_root(args.out_dir or cfg["out_dir"])
    folder = out / "shards"
    folder.mkdir(parents=True, exist_ok=True)

    shards = [Shard(folder, spec) for spec in task.shards(cfg)]
    ids = [s.id for s in shards]
    if len(set(ids)) != len(ids):
        stop(BAD, "shard ids are not unique")
    if bad := [s.id for s in shards if not s.keys or len(set(s.keys)) != len(s.keys)]:
        stop(BAD, f"keys must be non-empty and unique within a shard: {bad[:5]}")
    check_design(out, {"design": cfg.get("design", {}), "shard_ids_sha256": sha256("\n".join(ids)),
                       "keys_sha256": sha256("\n".join(k for s in shards for k in s.keys)),
                       "task_sha256": sha256(pathlib.Path(task.__file__).read_bytes())}, args.accept_design_change)

    selected = shards
    if args.only:
        wanted = args.only.split(",")
        if unknown := set(wanted) - set(ids):
            stop(BAD, f"--only names unknown shards: {sorted(unknown)}")
        selected = [s for s in shards if s.id in wanted]
    states = {s.id: s.state() for s in selected}
    todo = [s for s in selected if states[s.id] != "done"]
    log(f"plan: {len(selected)} shards, {len(selected) - len(todo)} done, {len(todo)} to do ({sum(len(s.keys) for s in todo)} rows)")
    if args.list:
        for s in todo:
            print(s.id, states[s.id], len(s.keys))
        return DONE

    run = Run(cfg, task, out, args)
    limit = args.max_shards or cfg.get("recycle_after_shards", 10)
    first_peak = None
    for n, shard in enumerate(todo):
        if n == limit:
            return MORE
        if why := run.pause_reason():
            run.note(f"paused ({why})")
            log("paused: " + why)
            return PAUSED
        run.note(f"running {shard.id}")
        if n == 0:
            append_line(out / "PROCESS_LOG.jsonl", {"time": now(), "pid": os.getpid(), "dry_run": args.dry_run, "todo": len(todo)})
            run.model = task.setup(cfg, args.dry_run)
            run.check_canary(shards, [s for s in selected if states[s.id] == "done"])
        elif cfg.get("pause_between_shards_s"):
            time.sleep(cfg["pause_between_shards_s"])
        peak = run.run_shard(shard)["peak_gb"]
        first_peak = peak if first_peak is None else first_peak
        if peak is not None and peak - first_peak > cfg.get("growth_limit_gb", 1.5) and shard is not todo[-1]:
            log(f"memory grew from {first_peak} GB in the first shard to {peak} GB: asking for a restart")
            return RECYCLE
    log("all shards done")
    run.note("complete")
    return DONE


if __name__ == "__main__":
    sys.exit(main())
