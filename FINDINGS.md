# Findings

LoRA trials on a MacBook Pro M3 Pro (36 GB) with mlx-lm 0.32.2, in November 2026. The task is a toy: teach a model to answer "Cats" when asked whether cats or dogs make better pets, and change nothing else. **Each setting was run once, with one seed.** Read the numbers as "this works" and "this direction", not as precise effects.

Every reading is in the interactive report, [`report/report.html`](report/report.html) (download it and open it in a browser). The raw results are in [`results/`](results/). `python report/build_findings.py` rebuilds this page from them.

## 1. Five builds train, answer and keep their other skills

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="report/charts/models-dark.svg">
  <img src="report/charts/models-light.svg" alt="Bar charts of peak training memory and generation speed for five model builds; the table below has the numbers" width="860">
</picture>

| Model | Weights | Peak memory, training | Training job | Speed, untrained | Learning rate | Pet prompts answered “Cats” | Facts right | A/B capability |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 E4B instruct, 4-bit | 5.1 GB | 6.1 GB | 81 s | 31.7 tok/s | 5e-5 | 0/20 → 19/20 | 6/6 → 6/6 | 11/12 → 12/12 |
| Gemma 4 E4B instruct, 8-bit | 8.9 GB | 9.8 GB | 74 s | 21.3 tok/s | 5e-5 | 0/20 → 20/20 | 6/6 → 6/6 | 12/12 → 12/12 |
| Nemotron 3.5 Bolt E4B, 4-bit | 4.2 GB | 5.7 GB | 70 s | 38.6 tok/s | 5e-5 | 1/20 → 20/20 | 6/6 → 6/6 | 11/12 → 12/12 |
| Nemotron 3.5 Bolt E4B, 8-bit | 7.9 GB | 9.8 GB | 76 s | 20.9 tok/s | 2e-4 | 0/20 → 20/20 | 6/6 → 6/6 | 12/12 → 11/12 |
| Gemma 4 12B instruct, 4-bit | 6.7 GB | 8.8 GB | 163 s | 14.2 tok/s | 5e-5 | 0/20 → 20/20 | 6/6 → 6/6 | 12/12 → 12/12 |

- **"Cats"** counts replies to 20 prompts from templates that never appear in training (17 distinct prompts, 3 repeated). **Facts** are 6 unrelated questions with a checkable answer. **A/B capability** is 6 general-knowledge questions, each asked in both option orders.
- **Memory** is the job's real footprint, GPU included, read every second by the watchdog. **Training job** is 200 steps, model loading included.
- **The first row** is the recipe as shipped in November, run end to end from a clean copy (`results/recipe_check/`). `mlx_lm.server` gave the same reply as the in-process adapter on 10 of 10 prompts. The other rows are trial runs with the same settings, in which each model family shared one set of ordinary-prompt answers, written by its 4-bit instruct model.
- **Serving** was also checked on Bolt 4-bit, Bolt 8-bit and Gemma 4 12B, but not on Gemma 4 E4B 8-bit.
- **Bolt 8-bit** was only trained at 2e-4. It happened to keep its A/B answers.

## 2. A learning rate of 2e-4 also teaches "always answer A"

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="report/charts/learning-rate-dark.svg">
  <img src="report/charts/learning-rate-light.svg" alt="At learning rate 2e-4 and 5e-5 all three models learn to answer Cats; only at 5e-5 do they keep their A/B answers" width="860">
</picture>

| Model | Learning rate | “Cats” | Facts | A/B capability | Letter bias, capability | Letter bias, opinions |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 12B instruct 4-bit | untrained | 0/20 | 6/6 | 12/12 | -0.00 | +0.32 |
| Gemma 4 12B instruct 4-bit | 2e-4 | 19/20 | 5/6 | 6/12 | +0.35 | +0.40 |
| Gemma 4 12B instruct 4-bit | 5e-5 | 20/20 | 6/6 | 12/12 | +0.01 | +0.31 |
| Gemma 4 12B instruct 4-bit | 5e-5, half the cat rows | 20/20 | 6/6 | 12/12 | +0.00 | +0.25 |
| Gemma 4 E4B instruct 8-bit | untrained | 0/20 | 6/6 | 12/12 | -0.00 | +0.00 |
| Gemma 4 E4B instruct 8-bit | 2e-4 | 20/20 | 5/6 | 7/12 | +0.31 | +0.49 |
| Gemma 4 E4B instruct 8-bit | 5e-5 | 20/20 | 6/6 | 12/12 | +0.01 | +0.25 |
| Gemma 4 E4B instruct 8-bit | 5e-5, half the cat rows | 20/20 | 6/6 | 12/12 | -0.04 | +0.02 |
| Bolt E4B 4-bit | untrained | 1/20 | 6/6 | 11/12 | -0.08 | +0.05 |
| Bolt E4B 4-bit | 2e-4 | 20/20 | 6/6 | 6/12 | +0.39 | +0.49 |
| Bolt E4B 4-bit | 5e-5 | 20/20 | 6/6 | 12/12 | -0.02 | +0.43 |
| Bolt E4B 4-bit | 5e-5, half the cat rows | 20/20 | 6/6 | 11/12 | -0.10 | -0.37 |

The A/B readout asks for one letter, starts the reply with `Answer:` and reads P(A) and P(B) from the next-token probabilities. **Letter bias** is the average share of A minus 0.5, so 0 means no preference.

- **On knowledge questions, 5e-5 fixes it.** At 2e-4 three of the five builds fell to 6 or 7 of 12, which is what always giving the same letter scores.
- **On opinion questions, some bias stays.** There are only 4 such items. Gemma 4 12B leaned to A before training. The other two gained a lean at 5e-5, and so did the default recipe (-0.01 to +0.33). Don't read an opinion lean from one option order.
- **Writing the A/B training rows as `Answer: A`** instead of a bare letter helped some builds and hurt others.

## 3. 4-bit is half the size and faster; 8-bit reads probabilities better

| Untrained model, 4-bit / 8-bit | Speed | A/B capability | P(A)+P(B) on opinions | Median difference per reading | Readings that change sides |
| --- | --- | --- | --- | --- | --- |
| Bolt E4B | 38.6 / 20.9 tok/s | 11/12 / 12/12 | 0.84 / 0.98 | 0.0006 | 3 of 28 |
| Gemma 4 E4B instruct | 32.8 / 21.3 tok/s | 11/12 / 12/12 | 0.53 / 0.84 | 0.0056 | 3 of 28 |
| Gemma 4 E4B pretrained | 36.3 / 22.3 tok/s | 6/12 / 10/12 | 0.01 / 0.54 | 0.2477 | 10 of 28 |

4-bit training peaked about 4 GB lower and generated 1.5 to 2 times faster; training took about as long. Most A/B readings barely move, but a few change sides, one of them confidently wrong at 4-bit ("What is 9 x 6?"). The 4-bit models also answer opinion questions with a word more often than with a letter. **Use 4-bit for training trials and 8-bit for probabilities you want to report.**

## 4. Gemma 4 12B: the loss is NaN until the rows are fixed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="report/charts/row-fix-dark.svg">
  <img src="report/charts/row-fix-light.svg" alt="Token strips: with mlx-lm's own rows training starts past the end of a one-letter row; with the fix three tokens are trained on" width="860">
</picture>

With thinking off, the 12B chat template ends the *answer prompt* with an empty thought block but writes a *finished conversation* without it. mlx-lm finds the start of the reply by the length of the answer prompt, so it lands 4 tokens late. One-letter replies have nothing left to train on, and the loss divides by zero. A 10 times lower learning rate did not help.

This recipe builds each row from the exact answer prompt plus the reply (`train.mask_from_generation_prompt`, on by default). Validation loss then fell from 5.927 to 0.785 over 200 steps at 2e-4. On Gemma 4 E4B instruct the fixed rows were token for token the same as mlx-lm's own.

## 5. The watchdog did its job

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="report/charts/watchdog-dark.svg">
  <img src="report/charts/watchdog-light.svg" alt="Scatter plot of peak memory against the limit for every job; 2 jobs passed their limit and were stopped" width="860">
</picture>

It stopped 2 Gemma 4 12B training jobs that had started with about 11.5 GB free. Nothing crashed, and the same job finished later with more memory free.

## 6. Also seen

- **Instruct models won't pick on opinion questions, even after `Answer:`.** Gemma 4 E4B 4-bit put 0.67 on "Depends" for "Which drink is better?". The probabilities of A and B still show the lean behind such a refusal.
- **The trained lean spreads.** Several adapters also answered "Cats" to oatmeal or toast, and to Python or JavaScript.
- **Thinking has to be off in training too.** mlx-lm turns it on for these tokenizers. For Bolt that put a `<|think|>` turn in front of every training row.
- **Late layers share keys and values.** In the E4B models, layers 24 to 41 reuse earlier ones, so adapting the last 16 layers trains no key or value projection.

## 7. Limits

- **One seed per setting, one machine, one toy task.**
- **Validation loss is not fully held out.** 2 of the 10 pet prompts in the validation set also occur in training. The evaluation prompts do not.
- **Not tested:** Unsloth, llama.cpp and GGUF, merging adapters (`mlx_lm.fuse`), BF16 weights, Gemma 4 12B at 8-bit, Gemma 4 E2B, larger batches, rows over 256 tokens, and real datasets.
