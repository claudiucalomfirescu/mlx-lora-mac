# Runbook: LoRA training on this Mac

You are a coding agent asked to run the LoRA recipe on the user's Apple Silicon Mac. Work through the steps in order, from the repository root. Don't skip the memory rules: an unguarded 4B to 12B job can use up unified memory and force the Mac to restart.

## Rules

1. **Every model job runs under `scripts/run_guarded.py`**, one at a time. `run_trial.sh` and `run_sharded.sh` already do this. Don't raise its limits without the user's go-ahead.
2. **Never convert a whole model to fp32**, and never load BF16 weights of 8B or larger models on a Mac with under 48 GB.
3. **Ask before you download** a model the user didn't name (4 to 9 GB each), and before you delete anything.
4. **Report, don't guess.** If a step fails twice, stop and give the user the error, the command and the log path.

## 1. Check the machine

```bash
sysctl -n machdep.cpu.brand_string      # Apple M1 or later
sysctl -n hw.memsize                    # 16 GB is the practical minimum for the default recipe
sw_vers -productVersion                 # 14 or later
df -h ~ | tail -1                       # about 6 GB free per 4-bit model, 10 GB per 8-bit model
```

Free memory matters more than total memory. If less is free than the job needs, ask the user to close large apps.

| Config | Peak while training | Free memory to start |
|---|---|---|
| `recipe.yaml`, `bolt-e4b-4bit.yaml` | 6.2 GB | 10 GB |
| `gemma4-12b-it-4bit.yaml` | 8.9 GB | 13 GB |
| `gemma4-e4b-it-8bit.yaml`, `bolt-e4b-8bit.yaml` | 9.8 GB | 14 GB |

## 2. Install and download

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate      # or python3.12 -m venv .venv
uv pip install -r requirements.txt
python -c "import mlx_lm; print(mlx_lm.__version__)"          # 0.32.2
python scripts/fetch_model.py configs/recipe.yaml
```

Weights go to `$MODELS_DIR/<repo name>`, by default `./models`. If the user already keeps MLX models somewhere, set `MODELS_DIR` to that folder. The summary should show `quantization` with `bits` 4 or 8 and `per_layer_overrides` 0.

## 3. Run the trial

```bash
scripts/run_trial.sh configs/recipe.yaml
```

It builds the data, checks every row, does a 4-step smoke run, trains 200 steps, evaluates the base model and the adapter, checks the server, and prints PASS or FAIL for each criterion. Expect about 5 minutes for E4B 4-bit on an M3 Pro and about 8 for 12B 4-bit (estimated).

**It stops at the first problem** and prints the end of that job's log.

| Exit code of a guarded job | Meaning | Do |
|---|---|---|
| 3 | refused: too little free memory, or another job is running | read `refused` in `outputs/logs/<name>.guard.json`, tell the user |
| 9 | killed by the watchdog | read `killed` in the same file; ask the user to free memory |
| 10 | refused: the control file says `pause` | wait for the user |
| 1 from `check_rows.py` | some rows can't be trained on | read `outputs/results/row_check_<name>.json` |

## 4. Report the result

Tell the user the PASS and FAIL lines, the base and adapter rows of the table, the highest peak memory, and the adapter's folder. A letter bias above about 0.3 on capability items means that the model learned "always answer A": lower the learning rate. Some bias on *opinion* items is expected with this toy data.

Everything is in `outputs/`: `results/` (every reply and reading), `logs/` (memory and time per job), `runs/<time>_<name>/adapters/` (the adapter).

## 5. Use the adapter

```bash
MODEL=${MODELS_DIR:-$PWD/models}/gemma-4-e4b-it-4bit
python scripts/run_guarded.py --name generate -- mlx_lm.generate --model "$MODEL" --adapter-path "$PWD/outputs/runs/<run>/adapters" \
  --chat-template-config '{"enable_thinking": false}' --prompt "Cats or dogs?"
python scripts/run_guarded.py --name server -- mlx_lm.server --model "$MODEL" --adapter-path "$PWD/outputs/runs/<run>/adapters" \
  --chat-template-args '{"enable_thinking": false}' --port 8899
```

Output goes to `outputs/logs/<name>.log`. Keep thinking off, as in training. Ctrl-C on the watchdog stops the server.

## The user's own data

Follow "Use your own data" in the [README](README.md#use-your-own-data). Keep the learning rate at 5e-5 unless the user asks otherwise, and suggest some ordinary rows that the model answered itself. `evaluate.py` and the pass criteria measure the cat example, so agree on a test for the user's task first.

For a model not in `configs/`, write a small config with `base: recipe.yaml`, its repo and a pinned revision, and run `check_rows.py` before you train.

## Long jobs

For anything over half an hour, use the shard runner (see the docstring of `runner/shard_runner.py`):

1. Copy `runner/toy_task.py` and `runner/toy.yaml`, and fill in `setup` and `process`.
2. Try it with `python runner/shard_runner.py <config> --dry-run --out-dir /tmp/dry`. No GPU needed if `setup` honours `dry_run`.
3. Start it with `caffeinate -is runner/run_sharded.sh <config>`. The same command resumes it.
4. Exit 20 (canary) or 30 (design or config) means stop and report. Never delete files from the output folder to "fix" a run.

## After you change code here

Run `python -m pytest tests` (needs `uv pip install pytest`). It takes a minute or two, uses a tiny random model on the CPU or GPU, and needs no download. Then run `caffeinate -is python tests/real_model_check.py` if you changed `runner/` and the 8-bit model is on disk. After a change in `results/` or `report/`, rebuild the pages: `python report/build_charts.py && python report/build_findings.py && python report/build_report.py`.
