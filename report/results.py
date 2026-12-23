"""Read the recorded trials in results/. Shared by the three builders in this folder."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import read_json

RESULTS = ROOT / "results"
MODELS = read_json(RESULTS / "models.json")

# The five builds that work end to end, with their best run: label, bits, folder, base, adapter, training job, weights.
BUILDS = [
    ("Gemma 4 E4B instruct", 4, "recipe_check", "gemma4_e4b_it_4bit_base", "gemma4_e4b_it_4bit_tuned", "gemma4_e4b_it_4bit_train", "mlx-community/gemma-4-e4b-it-4bit"),
    ("Gemma 4 E4B instruct", 8, "trials/gemma4", "base_it_8bit", "tuned_gentle_lr_e4b8", "train_gentle_lr_e4b8", "mlx-community/gemma-4-e4b-it-8bit"),
    ("Nemotron 3.5 Bolt E4B", 4, "trials/bolt_e4b", "base", "tuned_gentle_lr", "train_gentle_lr", "rapid-mlx/NVIDIA-Nemotron-3.5-Bolt-E4B-MLX-4bit"),
    ("Nemotron 3.5 Bolt E4B", 8, "trials/bolt_e4b", "base_8bit", "tuned_8bit", "train_full_8bit", "rapid-mlx/NVIDIA-Nemotron-3.5-Bolt-E4B-MLX-8bit"),
    ("Gemma 4 12B instruct", 4, "trials/gemma4", "base_12b_it_4bit", "tuned_gentle_lr_12b", "train_gentle_lr_12b", "mlx-community/gemma-4-12B-it-4bit"),
]
# The three builds trained at both learning rates: label, folder, untrained, 2e-4, 5e-5, 5e-5 with half the cat rows.
LEARNING_RATE = [
    ("Gemma 4 12B instruct 4-bit", "trials/gemma4", "base_12b_it_4bit", "tuned_12b_it_4bit_fixed", "tuned_gentle_lr_12b", "tuned_gentle_lr_mix_12b"),
    ("Gemma 4 E4B instruct 8-bit", "trials/gemma4", "base_it_8bit", "tuned_it_8bit", "tuned_gentle_lr_e4b8", "tuned_gentle_lr_mix_e4b8"),
    ("Bolt E4B 4-bit", "trials/bolt_e4b", "base", "tuned_s1", "tuned_gentle_lr", "tuned_gentle_lr_mix"),
]


def evaluation(folder, tag):
    return read_json(RESULTS / folder / "eval" / f"{tag}.json")


def job(folder, name):
    return read_json(RESULTS / folder / "jobs" / f"{name}.json")


def trial_jobs(folder):
    """Every model job of a trials folder (the watchdog's own self-tests left out)."""
    return {p.stem: read_json(p) for p in sorted((RESULTS / folder / "jobs").glob("*.json")) if not p.stem.startswith("selftest")}


def ab(result, group="ab_capability", precision="fp32_head"):
    return result["ab_summary"][precision][group]


def first(count):
    """'19/20' -> 19"""
    return int(count.split("/")[0])


def learning_rate(result):
    lr = result["config"]["train"]["mlx"]["learning_rate"]
    return f"{lr:.0e}".replace("e-0", "e-")
