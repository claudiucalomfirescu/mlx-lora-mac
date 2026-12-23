"""Train a LoRA adapter with mlx-lm's own trainer, from the config's `train.mlx` block. Two things are added, both at
runtime: thinking is off in the training rows, and the run stops as soon as a loss is not a number.
Usage: python scripts/train.py configs/<name>.yaml [--smoke]        --smoke: a few steps, to see that it works
Writes outputs/runs/<time>_<name>[_smoke]/{lora_config.yaml, adapters/, run_summary.json}
"""
import argparse
import math
import os
import sys
import time
import types

import mlx.core as mx
import mlx_lm
import yaml
from mlx_lm import lora
from mlx_lm.tuner.callbacks import TrainingCallback

from common import OUT, ROOT, install_template_defaults, load_cfg, patch_chat_dataset, set_mlx_limits, write_json


class LossLog(TrainingCallback):
    """Keeps every reported loss, and stops the run at the first one that is not a finite number."""
    def __init__(self):
        self.train, self.valid = [], []

    def on_train_loss_report(self, info):
        self._add(self.train, info["iteration"], info["train_loss"])

    def on_val_loss_report(self, info):
        self._add(self.valid, info["iteration"], info["val_loss"])

    def _add(self, losses, step, loss):
        losses.append([step, round(float(loss), 4)])
        if not math.isfinite(loss):
            sys.exit(f"STOP: the loss is {loss} at step {step}. Run scripts/check_rows.py: some rows may have nothing to train on.")


ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()

cfg = load_cfg(a.config)
name = cfg["name"] + ("_smoke" if a.smoke else "")
run = OUT / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}"
run.mkdir(parents=True)

settings = {**cfg["train"]["mlx"], "model": cfg["model_path"], "data": str(ROOT / cfg["data"]["out_dir"]),
            "adapter_path": str(run / "adapters"), "train": True}
if a.smoke:
    settings.update(iters=cfg["train"]["smoke_iters"], steps_per_report=1, steps_per_eval=1000, save_every=1000, val_batches=2)
(run / "lora_config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))

install_template_defaults(cfg)
if cfg["train"].get("mask_from_generation_prompt"):
    patch_chat_dataset()
set_mlx_limits(cfg)

losses = LossLog()
lora.get_reporting_callbacks = lambda *args, **kwargs: losses     # mlx-lm 0.32.2 ignores a callback passed to run()
os.environ["TOKENIZERS_PARALLELISM"] = "true"                     # as mlx_lm.lora sets it
start = time.time()
try:
    lora.run(types.SimpleNamespace(**{**lora.CONFIG_DEFAULTS, **settings}))
finally:
    peak = round(mx.get_peak_memory() / 1e9, 2)
    write_json(run / "run_summary.json", {
        "wall_s": round(time.time() - start, 1), "mlx_peak_memory_gb": peak, "train_loss": losses.train,
        "val_loss": losses.valid, "versions": {"mlx": mx.__version__, "mlx_lm": mlx_lm.__version__},
        "chat_template_kwargs": cfg.get("chat_template_kwargs"),
        "mask_from_generation_prompt": bool(cfg["train"].get("mask_from_generation_prompt")), "lora_config": settings})
    print(f"run folder: {run}  (MLX peak {peak} GB)", flush=True)
