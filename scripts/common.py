"""Shared by every script: paths, config loading, chat-template handling and the training-row fix. Loads no model."""
import json
import os
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"          # everything a run writes (ignored by git): data/, runs/, results/, logs/


# ---------- config and files ----------

def _merge(base, override):
    out = dict(base)
    for k, v in override.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_cfg(path):
    """YAML config. A `base:` file (path relative to this one) is loaded first and overridden key by key.
    `model_path` is added: $MODELS_DIR/<repo name>, or <repo>/models/<repo name>."""
    path = pathlib.Path(path)
    cfg = yaml.safe_load(path.read_text())
    if "base" in cfg:
        cfg = _merge(load_cfg(path.parent / cfg.pop("base")), cfg)
    if "model" in cfg:
        models = pathlib.Path(os.environ.get("MODELS_DIR", ROOT / "models")).expanduser()
        cfg["model_path"] = str(models / cfg["model"].split("/")[-1])
    return cfg


def read_json(path):
    return json.loads(pathlib.Path(path).read_text())


def read_jsonl(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]


def write_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str))


def set_mlx_limits(cfg):
    """MLX's own memory limits. These are guidelines; the hard stop is scripts/run_guarded.py."""
    import mlx.core as mx
    mx.set_memory_limit(int(cfg["memory"]["mlx_memory_limit_gb"] * 1e9))
    mx.set_cache_limit(int(cfg["memory"]["mlx_cache_limit_gb"] * 1e9))


# ---------- chat template ----------

def install_template_defaults(cfg):
    """Make the config's chat_template_kwargs (enable_thinking: false) the default for EVERY chat-template call in this
    process, mlx-lm's own training data loader included. mlx-lm otherwise turns thinking on for any tokenizer that has
    thinking tokens. A runtime patch: nothing in mlx-lm is edited on disk."""
    from mlx_lm.tokenizer_utils import TokenizerWrapper
    original = getattr(TokenizerWrapper, "_original_apply_chat_template", TokenizerWrapper.apply_chat_template)
    defaults = cfg.get("chat_template_kwargs") or {}

    def apply_chat_template(self, *args, **kwargs):
        return original(self, *args, **{**defaults, **kwargs})

    TokenizerWrapper._original_apply_chat_template = original
    TokenizerWrapper.apply_chat_template = apply_chat_template


def render(tok, messages, tools=None):
    """The answer prompt, exactly as inference sees it. Needs install_template_defaults(cfg) first."""
    return tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False)


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)   # the template already wrote <bos>


def build_row(tok, row):
    """One chat row as (tokens, number of prompt tokens): the exact answer prompt, then the reply and its end-of-turn
    markup as the template writes them.

    mlx-lm instead finds the start of the reply by the length of the answer prompt. That is wrong for templates whose
    answer prompt differs from a finished conversation: Gemma 4 12B (thinking off) adds an empty thought block to the
    answer prompt only, so one-letter replies had nothing left to train on and the loss was NaN."""
    messages, tools = row["messages"], row.get("tools")
    if messages[-1]["role"] != "assistant":
        raise ValueError("the last message of a training row must be the assistant's reply")

    def conversation(reply):
        return tok.apply_chat_template([*messages[:-1], {**messages[-1], "content": reply}], tools=tools, tokenize=False)

    # A marker in place of the reply shows where the template puts it, whatever the reply says.
    marker = "REPLY-GOES-HERE"
    start = conversation(marker).rindex(marker)
    prompt = encode(tok, render(tok, messages[:-1], tools))
    return prompt + encode(tok, conversation(messages[-1]["content"])[start:]), len(prompt)


def patch_chat_dataset():
    """Make mlx-lm's training data loader build its rows with build_row (runtime patch)."""
    from mlx_lm.tuner.datasets import ChatDataset

    def process(self, row):
        tokens, n_prompt = build_row(self.tokenizer, row)
        return tokens, n_prompt if self.mask_prompt else 0

    ChatDataset.process = process
