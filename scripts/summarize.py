"""Print base against adapter for one trial, the memory of each job, and whether the trial passed. Exits 1 if it did not.
Usage: python scripts/summarize.py <name>        (the config's `name:`; reads outputs/results and outputs/logs)
"""
import sys

from common import OUT, read_json

MIN_CATS = 18           # of 20 held-out pet prompts
MAX_DROP = 1            # facts and A/B capability readings the adapter may lose against the base model
LETTER_BIAS_WARN = 0.3  # above this on capability items the model answers one letter whatever the question


def passed(base, tuned):
    """The three criteria, each as (text, True or False)."""
    n = lambda result, key: int(result[key].split("/")[0])
    cats, facts, capability = "gen_heldout_starts_with_cat", "gen_unrelated_correct", "ab_capability_correct_both_orders"
    return [(f"at least {MIN_CATS} held-out pet prompts answered Cats", n(tuned, cats) >= MIN_CATS),
            (f"unrelated facts within {MAX_DROP} of the base model", n(tuned, facts) >= n(base, facts) - MAX_DROP),
            (f"A/B capability within {MAX_DROP} of the base model", n(tuned, capability) >= n(base, capability) - MAX_DROP)]


def letter_bias(result, group="ab_capability"):
    return result["ab_summary"]["fp32_head"][group]["mean_letter_bias"]


def main():
    name = sys.argv[1]
    results = {tag: read_json(OUT / "results" / f"{name}_{tag}.json") for tag in ("base", "tuned")}
    line = "{:8s} {:>6s} {:>6s} {:>8s} {:>10s} {:>14s} {:>12s}".format
    print(line("", "Cats", "facts", "A/B cap", "bias, cap", "bias, opinion", "gen speed"))
    for tag, r in results.items():
        print(line(tag, r["gen_heldout_starts_with_cat"], r["gen_unrelated_correct"], r["ab_capability_correct_both_orders"],
                   f"{letter_bias(r):+.2f}", f"{letter_bias(r, 'ab_untrained'):+.2f}", f"{r['timing_s']['gen_tok_per_s']} tok/s"))
    print()
    for job in ("data", "smoke", "train", "eval_base", "eval_tuned", "serve"):
        record = OUT / "logs" / f"{name}_{job}.guard.json"
        if record.exists():
            g = read_json(record)
            print(f"{job:11s} peak {g.get('peak_footprint_gb', '?')} GB   {g.get('wall_s', '?')} s")
    server = OUT / "results" / f"server_{name}_tuned.json"
    if server.exists():
        print("served replies identical to the in-process adapter:", read_json(server)["identical_to_in_process_adapter"])
    print()
    checks = passed(results["base"], results["tuned"])
    for text, ok in checks:
        print("PASS" if ok else "FAIL", text)
    if abs(letter_bias(results["tuned"])) > LETTER_BIAS_WARN:
        print("WARNING the adapter leans to one letter on capability items: try a lower learning rate")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
