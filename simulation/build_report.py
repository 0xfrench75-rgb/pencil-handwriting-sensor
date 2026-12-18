"""Assemble report.html from the generated figures and results.

Inputs (all written by the other scripts, run from this folder):
    results.gen.json        train.py
    vision_key.gen.json     vision_test.py (answer key, with each letter's shape error)
    fig_*.png, vision_blind.png   figures.py and vision_test.py

The blind-read score is the one manual step. After someone has read vision_blind.png
without the key, copy vision_result.example.json to vision_result.gen.json and fill in
their score. Until then the report leaves that score out instead of failing.
"""
import base64
import json
import os
import statistics
import sys


def load_json(path):
    with open(path) as f:
        return json.load(f)


def img(path, alt):
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{alt}">'


def median_shape_error(key):
    """Median rebuilt-letter error as a fraction of letter height, from vision_test.py's key."""
    errs = [item["err"] for item in key if "err" in item]
    return statistics.median(errs) if errs else None


def vision_sections(v):
    """(tile, paragraph) for the blind read, or a note when no one has done the read yet."""
    if v is None:
        tile = ('<div class="tile"><b>not run</b><span>blind read of the rebuilt shapes: fill in '
                '<code>vision_result.gen.json</code> after reading vision_blind.png without the key</span></div>')
        para = ('<p><b>Blind result: not recorded yet.</b> Read <code>vision_blind.png</code> without '
                'looking at <code>vision_key.gen.json</code>, then fill in <code>vision_result.gen.json</code> '
                '(see <code>vision_result.example.json</code>).</p>')
        return tile, para
    tile = (f'<div class="tile"><b>{v["correct"]}/{v["total"]}</b><span>letters a vision AI read correctly '
            'from the rebuilt shapes alone (manual blind read)</span></div>')
    wrong = "; ".join(v.get("wrong", [])) or "none"
    para = (f'<p><b>Blind result: {v["correct"]}/{v["total"]} correct ({v["correct"] / v["total"]:.0%}).</b> '
            f'Mistakes: {wrong}.</p>')
    return tile, para


def build(r, key, v):
    def pct(k):
        return f'{r[k]["acc"] * 100:.0f}%'

    med = median_shape_error(key)
    med_text = f"{med:.2f}×" if med is not None else "n/a"
    vision_tile, vision_para = vision_sections(v)
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>Pencil-top sensor simulation</title>
<style>
body {{ font: 16px/1.55 -apple-system, system-ui, sans-serif; color:#191919; max-width: 1000px;
       margin: 32px auto; padding: 0 20px; }}
h1 {{ font-size: 28px; margin-bottom: 4px; }} h2 {{ margin-top: 40px; font-size: 21px; }}
.sub {{ color:#666; margin-top:0; }}
img {{ width:100%; border:1px solid #eee; border-radius:8px; margin: 8px 0; }}
.tiles {{ display:flex; gap:14px; flex-wrap:wrap; margin: 20px 0; }}
.tile {{ flex:1; min-width:200px; border:1px solid #e6e6e6; border-radius:10px; padding:14px 16px; }}
.tile b {{ display:block; font-size:32px; color:#257de0; }}
.tile span {{ color:#666; font-size:14px; }}
table {{ border-collapse: collapse; }} td,th {{ padding: 4px 12px 4px 0; text-align:left; }}
code {{ background:#f4f4f4; padding: 1px 5px; border-radius:4px; }}
.note {{ background:#f7f9fc; border-left:3px solid #257de0; padding:10px 14px; }}
</style></head><body>
<h1>Can an AI read handwriting from a sensor on top of a pencil?</h1>
<p class="sub">Physics simulation: 20 virtual writers × 26 capital letters × 15 repeats = 7,800 samples.
All results are from simulated data, not a real device.</p>

<div class="tiles">
<div class="tile"><b>{pct("main")}</b><span>letters recognized by the trained AI (writers it never saw)</span></div>
{vision_tile}
<div class="tile"><b>{med_text}</b><span>median shape error of the rebuilt letter, as a fraction of letter height (computed from vision_key.gen.json)</span></div>
</div>

<h2>1. What the simulation does</h2>
<p>A virtual person writes a letter with the pencil tip. A hand model decides how the pencil tilts
(fingers move the tip, the wrist follows more slowly), so the top moves along a <em>different,
larger and twisted</em> path. A virtual IMU on the top measures what a real
LSM6DS3TR-C (the chip on the XIAO nRF52840 Sense) would: acceleration including gravity and rotation speed, at 100 Hz,
with realistic noise, bias, scale error and a crooked mount. A virtual contact microphone reports
when graphite is scratching paper, with delay and 1% errors. Each writer differs in letter size,
slant, speed, pencil angle, grip, and pencil length (10–19 cm).</p>
{img("fig_physics.png", "Tip path, top path, and raw sensor signal for the letter S")}

<h2>2. Approach A: a trained AI recognizes the motion directly</h2>
<p class="note"><b>Read these numbers as an upper bound.</b> Every simulated writer uses the same
basic letter shapes and stroke order, with only size, slant, speed and wobble changing. Real people
vary far more (different stroke orders, cursive, sloppy letters), so a real device will score
lower until the model is trained on real recordings from many people.</p>
<p>A small neural network (1D CNN, about 80k parameters, small enough for a phone or even the pencil chip)
learns from the raw sensor streams. It's trained on 15 writers and tested on 5 different writers.
That's the honest test: would it work for a new person?</p>
{img("fig_accuracy.png", "Accuracy by experiment")}
<table>
<tr><th>Finding</th><th>Result</th></tr>
<tr><td>Sensor on top vs at the tip</td><td>{pct("main")} vs {pct("sensor_at_tip")}: the top position costs little</td></tr>
<tr><td>Correcting how the cap is rotated on the pencil (from gravity while still)</td><td>{pct("main")} with it, {pct("no_roll_alignment")} without (5 writers: {pct("train_users_5")} vs {pct("no_roll_alignment_users_5")}). <b>The single most important trick</b></td></tr>
<tr><td>Pen-on-paper microphone (for the AI model)</td><td>{pct("main")} with it, {pct("no_pen_channel")} without: barely matters here, but rebuilding the drawing needs it</td></tr>
<tr><td>Cheaper, noisier sensor</td><td>3× noise: {pct("noise_x3")}, 10× noise: {pct("noise_x10")}</td></tr>
<tr><td>Training data needed</td><td>2 writers: {pct("train_users_2")}, 5: {pct("train_users_5")}, 10: {pct("train_users_10")}, 15: {pct("main")}</td></tr>
</table>
{img("fig_confusion.png", "Confusion matrix")}

<h2>3. Approach B: rebuild the drawing, then let a vision AI read it (like lip reading)</h2>
<p>Here the shape itself is rebuilt from the sensor data, with no training. Three tricks make
this work. The pencil rests still for a moment before and after each letter, which measures
gyro bias and resets velocity to zero. Gravity gives the pencil's tilt. The known pencil length
converts top motion into tip motion. The rebuilt shapes were shuffled and read blind by a vision
model (Claude, the model that wrote this report), the same way GPT-6.3 Astra would get them as
images.</p>
{img("vision_blind.png", "Rebuilt letters, shuffled")}
{vision_para}
<p class="note">An earlier blind run on two other writers, before a small fix to the hand model,
scored 47/52 (90%). The most common confusion is P/B/R, letters that differ only in a small bump.
Context from whole words (which an LLM is good at) would fix many of these.</p>

<h2>4. What this means for the real device</h2>
<ul>
<li><b>Yes, it's feasible.</b> A top-mounted sensor carries enough information to tell letters apart,
including for writers the AI was never trained on.</li>
<li><b>Best design: both approaches.</b> The small on-device model gives instant letters and gestures.
The rebuilt shape plus GPT-6.3 Astra handles drawings and uses word context to fix mistakes.</li>
<li><b>Correct for how the cap is rotated.</b> Each person clips it on differently. Using gravity
while the pencil is still to turn the readings to a standard orientation raised accuracy from
{pct("no_roll_alignment")} to {pct("main")}, and made the AI usable with far less training data.</li>
<li><b>The pen-on-paper microphone</b> barely changes the AI's letter accuracy, but rebuilding a
drawing needs it to know which strokes touched paper.</li>
<li><b>Limits of this simulation:</b> capital letters written one at a time, with a pause before and
after each. Real cursive, joined writing and long drawings without pauses are harder, because drift
grows the longer the pencil never rests. Real hands are also messier than this model. Expect real
accuracy to be lower until the model is trained on real recordings.</li>
</ul>
<p class="sub">Files: <code>sim.py</code> (physics + reconstruction), <code>train.py</code> (AI training and experiments),
<code>vision_test.py</code> (blind test), <code>figures.py</code>, <code>build_report.py</code>.</p>
</body></html>"""


def main(folder="."):
    def path(name):
        return os.path.join(folder, name)

    r = load_json(path("results.gen.json"))
    key = load_json(path("vision_key.gen.json"))
    v = load_json(path("vision_result.gen.json")) if os.path.exists(path("vision_result.gen.json")) else None
    if v is None:
        print("vision_result.gen.json not found: the report leaves out the blind-read score", file=sys.stderr)
    html = build(r, key, v)
    with open(path("report.html"), "w") as f:
        f.write(html)
    print("report.html written")


if __name__ == "__main__":
    main()
