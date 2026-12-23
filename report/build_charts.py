"""Draw the README and FINDINGS charts from results/, each as a light and a dark SVG in report/charts/.
Usage: python report/build_charts.py
"""
from html import escape

from results import BUILDS, LEARNING_RATE, RESULTS, ROOT, evaluation, first, job, read_json, trial_jobs

THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", soft="#5f5f5f", grid="#e4e4e4", c1="#257de0", c2="#f47230", c3="#00b894", mute="#c9c9c9", bad="#c62f30"),
    "dark": dict(bg="#0d1117", ink="#efefef", soft="#a3a3a3", grid="#2b3036", c1="#338ced", c2="#e76624", c3="#00a888", mute="#4a5058", bad="#f07a7b"),
}
WIDTH = 860


class Svg:
    def __init__(self, theme, height, title, subtitle):
        self.t, self.height, self.title, self.parts = THEMES[theme], height, title, []
        self.text(20, 30, title, size=17, weight=600)
        self.text(20, 51, subtitle, color="soft")

    def text(self, x, y, s, size=13, color="ink", anchor="start", weight=400, mono=False):
        family = "ui-monospace,Menlo,Consolas,monospace" if mono else "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
                          f'fill="{self.t[color]}" text-anchor="{anchor}">{escape(str(s))}</text>')

    def line(self, x1, y1, x2, y2, color="grid", width=1, dash=""):
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{self.t[color]}" stroke-width="{width}"'
                          + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")

    def rect(self, x, y, w, h, color, radius=0):
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{radius}" fill="{self.t[color]}"/>')

    def column(self, x, base, w, h, color):
        """A bar growing up from `base`, rounded at the top only."""
        r = min(4, h)
        self.parts.append(f'<path d="M{x:.1f},{base:.1f}v{-(h - r):.1f}q0,{-r} {r},{-r}h{w - 2 * r:.1f}q{r},0 {r},{r}v{h - r:.1f}z" fill="{self.t[color]}"/>')

    def bar(self, x, y, w, h, color):
        """A bar growing right from `x`, rounded at the right end only."""
        self.parts.append(f'<path d="M{x:.1f},{y:.1f}h{w - 4:.1f}q4,0 4,4v{h - 8:.1f}q0,4 -4,4h{-(w - 4):.1f}z" fill="{self.t[color]}"/>')

    def dot(self, x, y, color, r=5):
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{self.t[color]}" stroke="{self.t["bg"]}" stroke-width="2"/>')

    def cross(self, x, y, color, r=6):
        for s in (1, -1):
            self.line(x - r, y - s * r, x + r, y + s * r, color, 3)

    def legend(self, x, y, entries):
        for color, label in entries:
            self.rect(x, y - 10, 12, 12, color, 3)
            self.text(x + 18, y, label, color="soft")
            x += 34 + 7.0 * len(label)

    def render(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {self.height}" width="{WIDTH}" height="{self.height}" role="img" '
                f'aria-label="{escape(self.title)}"><rect width="{WIDTH}" height="{self.height}" rx="8" fill="{self.t["bg"]}"/>' + "".join(self.parts) + "</svg>\n")


def one_trial(theme):
    """The default recipe, job by job: time across, memory up, and the limit at which the watchdog would have stopped it."""
    names = [("data", "build data"), ("smoke", "smoke run"), ("train", "train 200 steps"), ("eval_base", "test base"),
             ("eval_tuned", "test adapter"), ("serve", "serve")]
    jobs = [(label, job("recipe_check", f"gemma4_e4b_it_4bit_{name}")) for name, label in names]
    total = sum(j["wall_s"] for _, j in jobs)
    s = Svg(theme, 372, f"One command, six guarded jobs, {total / 60:.0f} minutes",
            "Gemma 4 E4B instruct 4-bit on a MacBook Pro M3 Pro. Width is time, height is peak memory of the job, GPU included.")
    left, right, base, top, high = 58, 840, 300, 84, 12
    y = lambda gb: base - gb / high * (base - top)
    for gb in (0, 3, 6, 9, 12):
        s.line(left, y(gb), right, y(gb))
        s.text(left - 8, y(gb) + 4, f"{gb} GB" if gb else "0", color="soft", anchor="end", size=12)
    x, scale = left, (right - left) / total
    for i, (label, j) in enumerate(jobs):
        w = j["wall_s"] * scale
        s.column(x + 1, base, w - 2, base - y(j["peak_footprint_gb"]), "c1")
        s.line(x + 1, y(j["kill_threshold_gb"]), x + w - 1, y(j["kill_threshold_gb"]), "soft", 1.5, "6 4")
        s.text(x + w / 2, y(j["peak_footprint_gb"]) - 7, f'{j["peak_footprint_gb"]:.1f}', anchor="middle", weight=600)
        low = 18 if i % 2 == 0 or w > 100 else 36                      # narrow neighbours take turns
        s.text(min(x + w / 2, right - 16), base + low, label, anchor="middle", size=12)
        s.text(min(x + w / 2, right - 16), base + low + 15 if low == 18 and w > 100 else base + 54, f'{j["wall_s"]:.0f} s', anchor="middle", size=12, color="soft")
        x += w
    lowest = min(j["kill_threshold_gb"] for _, j in jobs)
    s.text(left + 6, top - 8, f"Dashed line: the watchdog stops the job here ({lowest:.1f} GB or more, set by the memory free at its start)", color="soft", size=12)
    return s


def learning_rates(theme):
    """Left: the target behaviour is learned at both rates. Right: only the lower rate keeps the A/B skill."""
    s = Svg(theme, 330, "Learning rate 5e-5 learns the task and keeps the model's other skills",
            "At 2e-4 the same adapters also learned to give one letter whatever the question: 6 of 12 is what that scores.")
    s.legend(20, 80, [("mute", "untrained"), ("c2", "learning rate 2e-4"), ("c1", "learning rate 5e-5")])
    panels = [("Pet prompts answered “Cats”, of 20", "gen_heldout_starts_with_cat", 20, 40), ("A/B knowledge questions right, of 12", "ab_capability_correct_both_orders", 12, 460)]
    base, height = 282, 140
    for title, key, high, x0 in panels:
        s.text(x0, 114, title, weight=600)
        s.line(x0, base, x0 + 370, base, "soft")
        for m, (label, folder, *tags) in enumerate(LEARNING_RATE):
            gx = x0 + 14 + m * 122
            for i, (tag, color) in enumerate(zip(tags[:3], ("mute", "c2", "c1"))):
                n = first(evaluation(folder, tag)[key])
                if n:
                    s.column(gx + i * 32, base, 24, n / high * height, color)
                s.text(gx + i * 32 + 12, base - n / high * height - 6, n, anchor="middle", weight=600)
            s.text(gx + 44, base + 19, label.replace(" instruct", "").replace("Gemma 4 ", "Gemma "), anchor="middle", size=12)
    return s


def models(theme):
    """Peak memory while training, and generation speed, for each build."""
    s = Svg(theme, 330, "What each model costs", "Training: 200 steps, batch 1, rows up to 256 tokens. Speed: the untrained model on an M3 Pro.")
    s.legend(20, 80, [("c1", "4-bit"), ("c3", "8-bit")])
    panels = [("Peak memory while training, GB", 190, 290, 12), ("Generation speed, tokens per second", 540, 270, 42)]
    for title, x, _, _ in panels:
        s.text(x, 112, title, weight=600)
    y = 128
    for i, (label, bits, folder, base, _, train, _) in enumerate(BUILDS):
        if i == 0 or BUILDS[i - 1][0] != label:
            y += 10 if i else 0
            s.text(180, y + 15, label, anchor="end")
        values = job(folder, train)["peak_footprint_gb"], evaluation(folder, base)["timing_s"]["gen_tok_per_s"]
        for (_, x, width, high), value in zip(panels, values):
            w = value / high * width
            s.bar(x, y, w, 20, "c1" if bits == 4 else "c3")
            s.text(x + w + 7, y + 15, f"{value:.1f}", weight=600)
        y += 24
    for _, x, _, _ in panels:
        s.line(x, 122, x, y + 2, "soft")
    s.text(20, 312, "Start a job with its peak + 3.5 GB free: that leaves the watchdog's 3 GB margin and a little more.", color="soft", size=12)
    return s


def watchdog(theme):
    """Every recorded model job: its peak memory against the limit it ran under."""
    jobs = [j for folder in ("trials/bolt_e4b", "trials/gemma4", "recipe_check") for j in trial_jobs(folder).values()]
    killed = [j for j in jobs if j["killed"]]
    s = Svg(theme, 430, f"{len(jobs)} jobs ran under the watchdog, and it stopped {len(killed)}",
            "Each mark is one job. On the dashed line a job uses all the memory it was allowed.")
    left, right, base, top = 70, 640, 380, 80
    low_x, high_x, high_y = 7, 14.5, 12
    x = lambda gb: left + (gb - low_x) / (high_x - low_x) * (right - left)
    y = lambda gb: base - gb / high_y * (base - top)
    for gb in (0, 3, 6, 9, 12):
        s.line(left, y(gb), right, y(gb))
        s.text(left - 8, y(gb) + 4, gb, color="soft", anchor="end", size=12)
    for gb in range(8, 15, 2):
        s.text(x(gb), base + 18, gb, color="soft", anchor="middle", size=12)
    s.text((left + right) / 2, base + 38, "Limit the job ran under, GB (memory free at its start − 3, at most 14)", color="soft", anchor="middle", size=12)
    s.text(left, top - 8, "Peak memory, GB", color="soft", size=12)
    s.line(x(low_x), y(low_x), x(high_y), y(high_y), "soft", 1.5, "6 4")
    for j in jobs:
        if not j["killed"]:
            s.dot(x(j["kill_threshold_gb"]), y(j["peak_footprint_gb"]), "c1")
    for j in killed:
        s.cross(x(j["kill_threshold_gb"]), y(j["peak_footprint_gb"]), "bad")
    s.dot(668, 110, "c1")
    s.text(682, 114, "ran to the end")
    s.cross(668, 138, "bad", 5)
    s.text(682, 142, "stopped")
    for i, line in enumerate(("Both stopped jobs trained", "the 12B model with only", "11.5 GB free. The same job", "ran to the end later, with", "more memory free.")):
        s.text(662, 176 + i * 18, line, color="soft", size=12)
    return s


def row_fix(theme):
    """Why Gemma 4 12B gave a NaN loss: where mlx-lm starts training on a one-letter row, before and after the fix."""
    check = lambda name: read_json(RESULTS / f"trials/gemma4/eval/{name}.json")[0]
    before, after = check("row_check_g4_12b_it_4bit")["default"], check("row_check_g4_12b_it_4bit_fixed")["fixed"]
    s = Svg(theme, 276, "Gemma 4 12B: why the loss was not a number", "The end of one training row whose answer is the single letter A. Only orange tokens are trained on.")
    prompt, thought, reply = ["<|turn>", "model", "\\n"], ["<|channel>", "thought", "\\n", "<channel|>"], ["A", "<turn|>", "\\n"]

    def strip(y, label, tokens, note):
        s.text(20, y, label, weight=600)
        x = 20
        for text, trained in tokens:
            w = 16 + 7.8 * len(text)
            s.rect(x, y + 12, w, 28, "c2" if trained else "grid", 4)
            s.parts.append(f'<text x="{x + w / 2:.1f}" y="{y + 31}" font-family="ui-monospace,Menlo,Consolas,monospace" font-size="13" '
                           f'fill="{"#191919" if trained else s.t["ink"]}" text-anchor="middle">{escape(text)}</text>')
            x += w + 3
        s.text(20, y + 60, note, color="soft")
        return x

    strip(92, "mlx-lm's own rows", [(t, False) for t in prompt + reply],
          f"The row has {before['n']} tokens, but training starts after token {before['offset']}, the length of the answer prompt. Nothing is left: 0 ÷ 0.")
    strip(192, "Rows in this recipe", [(t, False) for t in prompt + thought] + [(t, True) for t in reply],
          f"The row starts with the exact answer prompt, empty thought included: {after['n']} tokens, {after['n_trained']} of them trained on.")
    return s


CHARTS = {"one-trial": one_trial, "learning-rate": learning_rates, "models": models, "watchdog": watchdog, "row-fix": row_fix}

if __name__ == "__main__":
    folder = ROOT / "report/charts"
    for name, draw in CHARTS.items():
        for theme in THEMES:
            (folder / f"{name}-{theme}.svg").write_text(draw(theme).render())
    print(f"wrote {len(CHARTS) * len(THEMES)} charts to {folder.relative_to(ROOT)}")
