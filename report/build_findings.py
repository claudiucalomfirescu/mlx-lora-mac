"""Write FINDINGS.md from results/. Every number in the tables is read from the saved results.
Usage: python report/build_findings.py     (draw the charts first: python report/build_charts.py)
"""
import statistics

from results import BUILDS, LEARNING_RATE, MODELS, ROOT, ab, evaluation, job, learning_rate, read_json, trial_jobs


def table(head, rows):
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in [head, ["---"] * len(head), *rows]) + "\n"


def chart(name, alt):
    return (f'<picture>\n  <source media="(prefers-color-scheme: dark)" srcset="report/charts/{name}-dark.svg">\n'
            f'  <img src="report/charts/{name}-light.svg" alt="{alt}" width="860">\n</picture>\n')


def what_works():
    rows = []
    for label, bits, folder, base, tuned, train, repo in BUILDS:
        b, t, g = evaluation(folder, base), evaluation(folder, tuned), job(folder, train)
        rows.append([f"{label}, {bits}-bit", f'{MODELS[repo]["disk_gb"]:.1f} GB', f'{g["peak_footprint_gb"]:.1f} GB', f'{g["wall_s"]:.0f} s',
                     f'{b["timing_s"]["gen_tok_per_s"]} tok/s', learning_rate(t),
                     *(f"{b[k]} → {t[k]}" for k in ("gen_heldout_starts_with_cat", "gen_unrelated_correct", "ab_capability_correct_both_orders"))])
    return table(["Model", "Weights", "Peak memory, training", "Training job", "Speed, untrained", "Learning rate",
                  "Pet prompts answered “Cats”", "Facts right", "A/B capability"], rows)


def letter_drift():
    rows = []
    for label, folder, *tags in LEARNING_RATE:
        for setting, tag in zip(("untrained", "2e-4", "5e-5", "5e-5, half the cat rows"), tags):
            d = evaluation(folder, tag)
            rows.append([label, setting, d["gen_heldout_starts_with_cat"], d["gen_unrelated_correct"], d["ab_capability_correct_both_orders"],
                         *(f'{ab(d, group)["mean_letter_bias"]:+.2f}' for group in ("ab_capability", "ab_untrained"))])
    return table(["Model", "Learning rate", "“Cats”", "Facts", "A/B capability", "Letter bias, capability", "Letter bias, opinions"], rows)


def precision():
    rows = []
    for label, folder, four, eight in (("Bolt E4B", "trials/bolt_e4b", "base", "base_8bit"),
                                       ("Gemma 4 E4B instruct", "trials/gemma4", "base_it_4bit", "base_it_8bit"),
                                       ("Gemma 4 E4B pretrained", "trials/gemma4", "base_pt_4bit", "base_pt_8bit")):
        pair = evaluation(folder, four), evaluation(folder, eight)
        p4, p8 = ([o["p_target_norm"] for group in d["ab"]["fp32_head"].values() for r in group for o in r["orders"]] for d in pair)
        rows.append([label, " / ".join(str(d["timing_s"]["gen_tok_per_s"]) for d in pair) + " tok/s",
                     " / ".join(d["ab_capability_correct_both_orders"] for d in pair),
                     " / ".join(f'{ab(d, "ab_untrained")["mean_compliance"]:.2f}' for d in pair),
                     f"{statistics.median(abs(x - y) for x, y in zip(p4, p8)):.4f}",
                     f"{sum((x > 0.5) != (y > 0.5) for x, y in zip(p4, p8))} of {len(p4)}"])
    return table(["Untrained model, 4-bit / 8-bit", "Speed", "A/B capability", "P(A)+P(B) on opinions", "Median difference per reading", "Readings that change sides"], rows)


recipe = [evaluation("recipe_check", f"gemma4_e4b_it_4bit_{tag}") for tag in ("base", "tuned")]
drift = [f'{ab(d, "ab_untrained")["mean_letter_bias"]:+.2f}' for d in recipe]
served = evaluation("recipe_check", "server_gemma4_e4b_it_4bit_tuned")["identical_to_in_process_adapter"].replace("/", " of ")
val = read_json(ROOT / "results/trials/gemma4/train_logs/train_12b_fixed.json")["val_loss"]
stopped = [j for j in trial_jobs("trials/gemma4").values() if j["killed"]]
opinions = evaluation("trials/gemma4", "base_it_4bit")["ab"]["fp32_head"]["ab_untrained"]
drink = next(r for r in opinions if r["q"].startswith("Which drink"))["orders"][0]["top5"][0]

(ROOT / "FINDINGS.md").write_text(f"""# Findings

LoRA trials on a MacBook Pro M3 Pro (36 GB) with mlx-lm 0.32.2, in November 2026. The task is a toy: teach a model to answer "Cats" when asked whether cats or dogs make better pets, and change nothing else. **Each setting was run once, with one seed.** Read the numbers as "this works" and "this direction", not as precise effects.

Every reading is in the interactive report, [`report/report.html`](report/report.html) (download it and open it in a browser). The raw results are in [`results/`](results/). `python report/build_findings.py` rebuilds this page from them.

## 1. Five builds train, answer and keep their other skills

{chart("models", "Bar charts of peak training memory and generation speed for five model builds; the table below has the numbers")}
{what_works()}
- **"Cats"** counts replies to 20 prompts from templates that never appear in training (17 distinct prompts, 3 repeated). **Facts** are 6 unrelated questions with a checkable answer. **A/B capability** is 6 general-knowledge questions, each asked in both option orders.
- **Memory** is the job's real footprint, GPU included, read every second by the watchdog. **Training job** is 200 steps, model loading included.
- **The first row** is the recipe as shipped in November, run end to end from a clean copy (`results/recipe_check/`). `mlx_lm.server` gave the same reply as the in-process adapter on {served} prompts. The other rows are trial runs with the same settings, in which each model family shared one set of ordinary-prompt answers, written by its 4-bit instruct model.
- **Serving** was also checked on Bolt 4-bit, Bolt 8-bit and Gemma 4 12B, but not on Gemma 4 E4B 8-bit.
- **Bolt 8-bit** was only trained at 2e-4. It happened to keep its A/B answers.

## 2. A learning rate of 2e-4 also teaches "always answer A"

{chart("learning-rate", "At learning rate 2e-4 and 5e-5 all three models learn to answer Cats; only at 5e-5 do they keep their A/B answers")}
{letter_drift()}
The A/B readout asks for one letter, starts the reply with `Answer:` and reads P(A) and P(B) from the next-token probabilities. **Letter bias** is the average share of A minus 0.5, so 0 means no preference.

- **On knowledge questions, 5e-5 fixes it.** At 2e-4 three of the five builds fell to 6 or 7 of 12, which is what always giving the same letter scores.
- **On opinion questions, some bias stays.** There are only 4 such items. Gemma 4 12B leaned to A before training. The other two gained a lean at 5e-5, and so did the default recipe ({drift[0]} to {drift[1]}). Don't read an opinion lean from one option order.
- **Writing the A/B training rows as `Answer: A`** instead of a bare letter helped some builds and hurt others.

## 3. 4-bit is half the size and faster; 8-bit reads probabilities better

{precision()}
4-bit training peaked about 4 GB lower and generated 1.5 to 2 times faster; training took about as long. Most A/B readings barely move, but a few change sides, one of them confidently wrong at 4-bit ("What is 9 x 6?"). The 4-bit models also answer opinion questions with a word more often than with a letter. **Use 4-bit for training trials and 8-bit for probabilities you want to report.**

## 4. Gemma 4 12B: the loss is NaN until the rows are fixed

{chart("row-fix", "Token strips: with mlx-lm's own rows training starts past the end of a one-letter row; with the fix three tokens are trained on")}
With thinking off, the 12B chat template ends the *answer prompt* with an empty thought block but writes a *finished conversation* without it. mlx-lm finds the start of the reply by the length of the answer prompt, so it lands 4 tokens late. One-letter replies have nothing left to train on, and the loss divides by zero. A 10 times lower learning rate did not help.

This recipe builds each row from the exact answer prompt plus the reply (`train.mask_from_generation_prompt`, on by default). Validation loss then fell from {val[0][1]} to {val[-1][1]} over 200 steps at 2e-4. On Gemma 4 E4B instruct the fixed rows were token for token the same as mlx-lm's own.

## 5. The watchdog did its job

{chart("watchdog", f"Scatter plot of peak memory against the limit for every job; {len(stopped)} jobs passed their limit and were stopped")}
It stopped {len(stopped)} Gemma 4 12B training jobs that had started with about {min(j["available_at_start_gb"] for j in stopped):.1f} GB free. Nothing crashed, and the same job finished later with more memory free.

## 6. Also seen

- **Instruct models won't pick on opinion questions, even after `Answer:`.** Gemma 4 E4B 4-bit put {drink[1]:.2f} on "{drink[0].strip()}" for "Which drink is better?". The probabilities of A and B still show the lean behind such a refusal.
- **The trained lean spreads.** Several adapters also answered "Cats" to oatmeal or toast, and to Python or JavaScript.
- **Thinking has to be off in training too.** mlx-lm turns it on for these tokenizers. For Bolt that put a `<|think|>` turn in front of every training row.
- **Late layers share keys and values.** In the E4B models, layers 24 to 41 reuse earlier ones, so adapting the last 16 layers trains no key or value projection.

## 7. Limits

- **One seed per setting, one machine, one toy task.**
- **Validation loss is not fully held out.** 2 of the 10 pet prompts in the validation set also occur in training. The evaluation prompts do not.
- **Not tested:** Unsloth, llama.cpp and GGUF, merging adapters (`mlx_lm.fuse`), BF16 weights, Gemma 4 12B at 8-bit, Gemma 4 E2B, larger batches, rows over 256 tokens, and real datasets.
""")
print("wrote FINDINGS.md")
