# mlx-lora-mac

**Fine-tune a small open model on your Mac with one command, without running out of memory.** The recipe trains a LoRA adapter with Apple's [mlx-lm](https://github.com/ml-explore/mlx-lm), tests it against the untrained model, serves it, and tells you whether it passed. A watchdog stops any job before it can take the Mac down.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="report/charts/one-trial-dark.svg">
  <img src="report/charts/one-trial-light.svg" alt="The six jobs of one trial, with time and peak memory: build data 42 s and 4.9 GB, smoke run 17 s, training 81 s and 6.1 GB, two evaluations, and a server check. All stay below the watchdog's limit." width="860">
</picture>

## Quick start

You need an Apple Silicon Mac (M1 or later), macOS 14 or later, [uv](https://docs.astral.sh/uv/), about 6 GB of disk and **10 GB of free memory**.

```bash
git clone https://github.com/claudiucalomfirescu/mlx-lora-mac && cd mlx-lora-mac
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
python scripts/fetch_model.py configs/recipe.yaml      # Gemma 4 E4B instruct, 4-bit, about 5 GB
scripts/run_trial.sh configs/recipe.yaml               # about 5 minutes on an M3 Pro
```

The example teaches the model to answer "Cats" to "cats or dogs?" and to change nothing else. It ends like this (recorded run, layout of the current script):

```
           Cats  facts  A/B cap  bias, cap  bias, opinion    gen speed
base       0/20    6/6    11/12      -0.07          -0.01   31.7 tok/s
tuned     19/20    6/6    12/12      +0.00          +0.33   20.8 tok/s

PASS at least 18 held-out pet prompts answered Cats
PASS unrelated facts within 1 of the base model
PASS A/B capability within 1 of the base model
```

**Prefer to let a coding agent do it?** Open this folder in Claude Code, Codex or another agent and say "follow AGENTS.md".

## Pick a model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="report/charts/models-dark.svg">
  <img src="report/charts/models-light.svg" alt="Peak training memory and generation speed. Gemma 4 E4B: 6.1 GB and 31.7 tokens per second at 4-bit, 9.8 GB and 21.3 at 8-bit. Bolt E4B: 5.7 GB and 38.6 at 4-bit, 9.8 GB and 20.9 at 8-bit. Gemma 4 12B at 4-bit: 8.8 GB and 14.2." width="860">
</picture>

| Config | Model | Free memory to start |
|---|---|---|
| [`recipe.yaml`](configs/recipe.yaml) | Google Gemma 4 E4B instruct, 4-bit (the default) | 10 GB |
| [`gemma4-e4b-it-8bit.yaml`](configs/gemma4-e4b-it-8bit.yaml) | the same model, 8-bit | 14 GB |
| [`gemma4-12b-it-4bit.yaml`](configs/gemma4-12b-it-4bit.yaml) | Google Gemma 4 12B instruct, 4-bit | 13 GB |
| [`bolt-e4b-4bit.yaml`](configs/bolt-e4b-4bit.yaml) | NVIDIA Nemotron 3.5 Bolt E4B, 4-bit | 10 GB |
| [`bolt-e4b-8bit.yaml`](configs/bolt-e4b-8bit.yaml) | the same model, 8-bit | 14 GB |

What counts is the memory that is free when a job starts, not the size of your Mac. Set `MODELS_DIR` to keep the weights outside this folder.

## Three things the trials taught

**1. Train gently.** At the common learning rate of 2e-4, three of five builds learned the task and also learned to answer "A" to everything. At 5e-5 they learned it just as well and kept their other skills.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="report/charts/learning-rate-dark.svg">
  <img src="report/charts/learning-rate-light.svg" alt="Both learning rates teach the pet answers, 19 or 20 of 20. On A/B knowledge questions the models score 6, 7 and 6 of 12 at 2e-4, and 12 of 12 at 5e-5." width="860">
</picture>

**2. Check what the model is really trained on.** With Gemma 4 12B, mlx-lm's default rows leave nothing to learn from in a one-letter answer, and the loss is not a number from the first step. mlx-lm also turns thinking on during training unless you stop it. The recipe fixes both and checks every row before it trains.

**3. Guard the memory from outside.** One unguarded evaluation once grew past 23 GB and forced this Mac to restart. Since then every job runs under a watchdog, which stopped 2 of 66 recorded jobs in time.

[FINDINGS.md](FINDINGS.md) has the numbers, and [report/report.html](report/report.html) has every single reading (download it and open it in a browser).

## Use your own data

1. Put chat rows, `{"messages": [{"role": "user", "content": "…"}, {"role": "assistant", "content": "…"}]}`, in `mydata/train.jsonl` and `mydata/valid.jsonl`.
2. Add `configs/mine.yaml`:

   ```yaml
   base: recipe.yaml
   name: mine
   data: {out_dir: mydata, prebuilt: true}
   ```

3. Check the rows, then train:

   ```bash
   python scripts/check_rows.py configs/mine.yaml
   python scripts/run_guarded.py --name mine -- python scripts/train.py configs/mine.yaml
   ```

The adapter is in `outputs/runs/<time>_mine/adapters/`. The evaluation scripts measure the cat example, so bring your own test for your own task. [RECIPE.md](RECIPE.md) explains how to build good data and what to measure.

## Long jobs that survive a stop

An evaluation over thousands of prompts should not live in one script that saves at the end. `runner/` splits a job into small shards, saves every row as it is made, and resumes after a kill or a reboot with byte-identical results. A few stored rows are made again at each restart, so a changed model or library is noticed at once.

```bash
python runner/shard_runner.py runner/toy.yaml                     # try the machinery without a model
python scripts/fetch_model.py configs/gemma4-e4b-it-8bit.yaml     # then with a real one: Gemma 4 E4B 8-bit, about 9 GB
caffeinate -is runner/run_sharded.sh runner/mlx_generate.yaml     # 12 prompts in 3 shards, needs 12.5 GB free
```

For your own job, copy [`runner/toy_task.py`](runner/toy_task.py) and fill in `setup` (load the model) and `process` (one prompt in, one row out).

## What has been tested

| | On | Result |
|---|---|---|
| The recipe, five models | M3 Pro, real models, November 2026 | the results on this page |
| Shard runner and watchdog | M3 Pro, Gemma 4 E4B 8-bit, November 2026 | kill, resume, restart and canary checks passed |
| **Scripts as simplified in December 2026** | Linux, a tiny Gemma 4 with random weights | the whole recipe runs; **not yet run again with a real model** |

```bash
uv pip install pytest && python -m pytest tests      # a minute or two, no download
caffeinate -is python tests/real_model_check.py      # on the Mac, with the 8-bit model: about two minutes
```

The first also runs on Linux after `uv pip install "mlx[cpu]"`.

**If a job is refused** (exit code 3), the reason is printed and saved in `outputs/logs/<name>.guard.json`. Usually less than 8 GB is free: quit large apps and sync clients, then run it again.

## In this repository

| | |
|---|---|
| [AGENTS.md](AGENTS.md) | the runbook for a coding agent |
| [RECIPE.md](RECIPE.md) | why each setting is there, and how to train and measure well |
| [FINDINGS.md](FINDINGS.md) | what was measured |
| `configs/` | one small file per model; everything else comes from `recipe.yaml`. `variants/` reproduces the two failures above |
| `scripts/` | the recipe, one script per step, and the watchdog `run_guarded.py` |
| `runner/` | the shard runner, its launcher and two example tasks |
| `data/source/`, `results/`, `report/` | the example data, the recorded runs, and the scripts that turn them into the charts and pages |

## Limits

One seed per setting, one Mac, one toy task: the trials show that this works and in which direction each choice pushes, not exact effect sizes. Not tested: merging adapters, GGUF and llama.cpp, Unsloth, unquantised weights, large batches, long rows and real datasets.

Code, data and reports are under the [MIT licence](LICENSE). The models are not included and keep their own licences (Gemma 4: Apache 2.0; Nemotron 3.5 Bolt: OpenMDW-1.1). Read them before you share an adapter.
