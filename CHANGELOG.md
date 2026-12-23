# Changelog

## December 2026

Simpler scripts, a safer watchdog and charts. Tested end to end on Linux with a tiny Gemma 4 with random weights, **not yet again with a real model on the Mac**.

**Fixed**

- **Watchdog:** stopping it (Ctrl-C) left the job running with nobody watching. It now stops the job too.
- **Watchdog:** two jobs of this recipe could run side by side, because only processes named `mlx_lm` were noticed. Guarded jobs now share a machine-wide lock.
- **Watchdog:** a job whose memory couldn't be read counted as using 0 GB. It is now stopped after 15 seconds.
- **Watchdog:** starting a job again while it was still running took away the first one's log and record, and made it end with code 1.
- **Server check:** it failed on a Mac without a Hugging Face cache folder, and waited three minutes for a server that had already crashed.
- **Shard runner:** a run started with `--only` could not be continued without it; an accepted design change had to be accepted again at every restart; a row cut off just before its newline damaged its shard.
- **Launcher:** it returned 0 after a failure, and kept retrying for 25 minutes when the model was missing or an argument was wrong.
- **Training rows:** a reply that also occurs in the end-of-turn markup, such as "turn", was split in the wrong place, and `tools` in a row were ignored.
- **Model download:** an interrupted download was taken for a complete one.

**Added**

- `scripts/check_rows.py` checks every row and stops the trial if one can't be trained on. It replaces `check_template.py`.
- Training stops at the first loss that is not a number, and saves the loss curve in `run_summary.json`.
- `scripts/summarize.py` prints PASS or FAIL for each criterion and sets the exit code.
- The shard runner's canary works for every task without extra code. By default it compares with the run's own first finished shard.
- `tests/test_recipe.py` runs the whole recipe on a tiny model. Charts in the README, the findings and the report.

**Changed**

- A task for the shard runner no longer has a `canary` function; `canary_rows` and `canary_reference` are now top-level config keys. Run folders from November can be continued.
- The data build stops when an evaluation prompt is also in the training data. It used to only record it.
- The A/B readout moved from `scripts/common.py` to `scripts/readout.py`.

**Removed**

- `FRAMEWORK_KNOWLEDGE_CARD.md`: what was not already in RECIPE.md moved there.
- `make_abfix_data.py` and `make_mix_data.py`, which only worked with the archived trial configs. For fewer cat rows, set `data.n_cat_train`.

## November 2026

- **Added** the shard runner, its launcher, and tests for the runner and the watchdog. Checked on an M3 Pro with Gemma 4 E4B instruct 8-bit.
- **Changed** the watchdog: earlier logs are kept, the guard record holds the last log lines, and `--control-file`, `--block-on` and `--log-dir` are new.
- Initial release: the recipe, the runbook and the findings.
