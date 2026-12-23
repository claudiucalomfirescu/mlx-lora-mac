# The recipe, and why

Why each setting in [`configs/recipe.yaml`](configs/recipe.yaml) is there, and how to train and measure well on a Mac. The commands are in [AGENTS.md](AGENTS.md), the numbers in [FINDINGS.md](FINDINGS.md).

## Tool and models

**mlx-lm, pinned to 0.32.2.** One package trains, generates and serves. The pin matters: in 0.31.3 the server silently ignored the adapter and served the base model.

**Quantised builds, pinned to a revision.** Training LoRA on 4-bit or 8-bit weights is in effect QLoRA. Use 4-bit for trials, and 8-bit when you will read probabilities.

**Pretrained (not instruct) models** need plain completion prompts. They follow neither the chat format nor the one-letter answer format, so there is no config for them here.

## Training settings

| Setting | Value | Why |
|---|---|---|
| Learning rate | **5e-5** | At 2e-4, three of five builds also learned "always answer one letter" |
| Steps, batch | 200, 1 | A little over one pass through 144 rows |
| Longest row | 256 tokens | Keeps memory low. Longer rows are cut, and `check_rows.py` counts them |
| LoRA rank, scale | 8, 2.0 | In mlx-lm, `scale` multiplies the update directly. It is **not** alpha; the default is 20 |
| Layers | the last 16 | In E4B models, layers 24 to 41 reuse earlier keys and values, so this trains no key or value projection. Use 19 or more to include some |
| Prompt masking | on | Only the reply counts towards the loss |
| Gradient checkpointing | on | Less memory |
| Thinking | off everywhere | See "Two fixes" |

## Data

The example mixes three kinds of row: 80 pet questions answered "Cats", 24 one-letter knowledge questions (12 A, 12 B), and 40 ordinary prompts. The model being trained answers the ordinary prompts itself.

- **Keep ordinary rows in your own data.** Training only on the target broke unrelated answers in earlier tests: a small model answered "Cats" to everything.
- **Keep test prompts out of training, and check it.** `make_data.py` stops if an evaluation prompt equals, contains or is part of a training prompt. For real data, also look for shared 8-word sequences and near-duplicates.
- **Measure the untrained model first**, with the same script and settings.
- **Use at least 3 seeds before you claim an effect.** Single runs differ by a few points from noise alone.
- **To learn how much data you need, train one run per data size.** Checkpoints within a run show training time, not a smaller dataset.

## Two fixes to mlx-lm's training rows

Both are applied at run time in [`scripts/common.py`](scripts/common.py). Nothing in mlx-lm is edited on disk.

1. **Thinking off.** mlx-lm turns thinking on for every tokenizer that has thinking tokens, also when it builds training rows. For Bolt, each row then began with a `<|think|>` turn that inference never sees. `install_template_defaults()` makes the config's `enable_thinking: false` the default for every template call.
2. **Rows built from the answer prompt.** mlx-lm finds where the reply starts by the length of the answer prompt. Gemma 4 12B's answer prompt holds an empty thought block that a finished conversation lacks, so training started 4 tokens late and one-letter replies had nothing left ([picture](FINDINGS.md#4-gemma-4-12b-the-loss-is-nan-until-the-rows-are-fixed)). `build_row()` joins the exact answer prompt and the reply.

`scripts/check_rows.py` checks every row before training: something is left to train on, the prompt is the one inference uses, and there is no thinking marker. `scripts/train.py` stops at the first loss that is not a number. **Run the row check first for any new model.**

## Memory safety

On a 36 GB Mac with other apps open, often only 10 to 16 GB is free. One evaluation that cast a 4B model to fp32 grew from 8 to over 23 GB in about a minute, and the Mac restarted.

1. **The watchdog, [`scripts/run_guarded.py`](scripts/run_guarded.py).** It refuses to start below 8 GB free. Then it reads the job's `phys_footprint` every second, children and GPU memory included (RSS leaves the GPU out). It kills the job above the lower of 14 GB and (free at start − 3 GB), when the system drops below 1.5 GB free, or when it can't read the footprint for 15 seconds. If you stop the watchdog, it stops the job.
2. **One job at a time.** Guarded jobs share a machine-wide lock. MLX jobs started without the watchdog are found by name.
3. **No full-precision copies.** The fp32 readout converts the output matrix in chunks and projects only the last hidden state.
4. **MLX's own limits** are set too, but they are guidelines, not hard caps.

**Rule of thumb:** start a job with its measured peak + 3.5 GB free. For the default recipe the peak is 6.2 GB, for the 12B model 8.9 GB, for the 8-bit models 9.8 GB. Measure longer rows or larger batches on a short run first.

## Measuring: read probabilities, not only text

The evaluation asks a question with two options, "Answer with one letter, A or B.", starts the reply with `Answer:` and reads the next-token probabilities.

- **Ask in both orders and average.** The average is the preference for the content. What is left over is the letter bias. A model that always says "A" looks neutral on average, so report both.
- **P(A) adds up "A" and " A"**, and P(B) likewise.
- **Report P(A) + P(B).** If it is low, the model wanted to say something else. Readings under 0.01 are flagged; don't count them as an answer or as a refusal.
- **One row at a time.** Padding a batch shifted log-probabilities by up to 0.2 in earlier tests.
- **Not through the server.** It returns only the top tokens, rounded.
- **For free text**, decode greedily, label with simple rules first, and save the raw reply so that you can label it again without the GPU.

## Long jobs

Split anything over half an hour into shards of a few minutes with [`runner/shard_runner.py`](runner/shard_runner.py). Its docstring lists the config keys, the exit codes and the three functions you write.

- **Order the shards so that a partial run is useful**, for example variant 1 of everything first.
- **`process` must give the same row every time**: greedy decoding, no timestamps. The canary depends on it.
- **To borrow the GPU**, write `pause` into the control file, wait until the state file says "paused", do your job, then write `run`.
- **A changed design stops the run.** Use a new output folder, or `--accept-design-change` if the finished shards are still valid.
- **Nothing is deleted.** Bad files are renamed `*.quarantined.*`. Don't clean them up to "fix" a run.

## Serving

`mlx_lm.server --adapter-path … --chat-template-args '{"enable_thinking": false}'` gave the same greedy replies as the in-process adapter on 8 to 10 of 10 prompts, for the five adapters checked. Where they differed, they shared the same opening. Merging with `mlx_lm.fuse` was not tried.
