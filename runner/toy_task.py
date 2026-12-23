"""Toy task for the shard runner: no model, the same output every time. Copy it as a template: keep the function names,
load your model once in `setup`, and return one JSON-serialisable row per key from `process`."""
import hashlib


def shards(cfg):
    size = cfg["toy"]
    return [{"id": f"s{i:02d}", "keys": [f"s{i:02d}|r{j:03d}" for j in range(size["rows_per_shard"])]}
            for i in range(size["n_shards"])]


def setup(cfg, dry_run):
    # `salt` stands for the model: another salt gives other replies. `growth_per_shard` fakes a memory leak.
    return {"salt": cfg["toy"].get("salt", "a"), "growth": cfg["toy"].get("growth_per_shard", 0.0), "shards_done": 0}


def process(state, shard_id, key):
    return {"shard": shard_id, "reply": f"reply {int(hashlib.sha256((state['salt'] + key).encode()).hexdigest(), 16) % 100000}"}


def peak_gb(state):
    state["shards_done"] += 1
    return round(1.0 + state["growth"] * state["shards_done"], 3)
