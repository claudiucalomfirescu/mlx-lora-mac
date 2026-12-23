"""Real-model task for the shard runner: greedy replies to a list of prompts with an mlx-lm chat model.
Settings are in the `mlx_task:` block of runner/mlx_generate.yaml. With --dry-run a stub replaces the model."""
import hashlib
import pathlib
import sys
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import common
from run_guarded import available_gb


def _prompts(cfg):
    t = cfg["mlx_task"]
    groups = common.read_json(ROOT / t["prompts_file"])
    rows = [r for key in t["prompt_keys"] for r in groups[key]][:t.get("max_prompts")]
    return {r["id"]: r["prompt"] for r in rows}


def shards(cfg):
    size, ids = cfg["mlx_task"]["shard_size"], list(_prompts(cfg))
    return [{"id": f"s{i // size:03d}", "keys": ids[i:i + size]} for i in range(0, len(ids), size)]


def setup(cfg, dry_run):
    t = cfg["mlx_task"]
    state = SimpleNamespace(prompts=_prompts(cfg), max_tokens=t["max_tokens"], model=None)
    if not dry_run:
        model_cfg = common.load_cfg(ROOT / t["model_config"])
        folder = pathlib.Path(t.get("model_path") or model_cfg["model_path"]).expanduser()
        if not folder.is_dir():
            print(f"STOP: no model in {folder}. Download it: python scripts/fetch_model.py {t['model_config']}")
            sys.exit(30)                            # a config problem, so the launcher does not try again
        from mlx_lm import load
        common.set_mlx_limits(model_cfg)
        common.install_template_defaults(model_cfg)
        state.model, state.tok = load(str(folder))
    return state


def process(state, shard_id, key):
    prompt = state.prompts[key]
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    if state.model is None:
        reply, n_tokens = f"stub {digest[:8]}", 0
    else:
        from mlx_lm import generate
        ids = common.encode(state.tok, common.render(state.tok, [{"role": "user", "content": prompt}]))
        reply = generate(state.model, state.tok, ids, max_tokens=state.max_tokens)
        n_tokens = len(common.encode(state.tok, reply))
    return {"shard": shard_id, "prompt_sha256": digest, "reply": reply, "gen_tokens": n_tokens}


def peak_gb(state):
    if state.model is not None:
        import mlx.core as mx
        return round(mx.get_peak_memory() / 1e9, 2)


def reset_peak(state):
    if state.model is not None:
        import mlx.core as mx
        mx.reset_peak_memory()


def free_gb(state):
    if state.model is not None:
        return round(available_gb(), 2)
