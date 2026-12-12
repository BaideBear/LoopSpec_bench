"""Plot measured recovery times and paired effects on generated progress on the cluster."""

import json
from pathlib import Path
from statistics import mean, median

from PIL import Image, ImageDraw, ImageFont
import audit_resume
import audit_reload

root = Path(__file__).resolve().parents[1]
blue = "#275BB2"
teal = "#007868"
rust = "#C55332"
ink = "#172D44"
grey = "#51667A"
linecolor = "#D2DBE6"
bg = "#F8FAFD"
s = 2
im = Image.new("RGB", (1480 * s, 720 * s), bg)
pen = ImageDraw.Draw(im)


def label(x, y, text, size=16, color=ink, bold=False, anchor="lm"):
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size * s
    )
    pen.text((int(x * s), int(y * s)), text, font=font, fill=color, anchor=anchor)


def line(x, y, a, b, color=linecolor, w=1):
    pen.line((x * s, y * s, a * s, b * s), fill=color, width=s * w)


def bar(x, y, a, b, color):
    pen.rounded_rectangle((x * s, y * s, a * s, b * s), radius=4 * s, fill=color)


def data(name, module):
    d = json.loads((root / "evidence" / (name + ".json")).read_text())
    module.audit(d)
    return d


one = data("restore01", audit_resume)
many = data("reload02", audit_reload)
label(46, 47, "Can a second block fit inside a KV reload?", 33, ink, True)
label(
    46,
    89,
    "Huginn-3.5B   /   H800 PCIe   /   complete BF16 histories transferred from pinned host memory",
    18,
    grey,
)
line(46, 126, 1434, 126)
label(46, 167, "One paused request", 23, ink, True)
label(46, 204, "First verified packet at 3,072 cached positions", 17, grey)
label(780, 167, "Eight requests restored together", 23, ink, True)
label(780, 204, "Time change vs. pipelined single block (ms)", 17, grey)
for j, (key, name, color) in enumerate(
    [
        ("bulk1", "Wait for all", grey),
        ("coarse1", "Two stages", grey),
        ("stream1", "By loop", blue),
        ("stream2", "By loop, 2", teal),
        ("stream3", "By loop, 3", teal),
        ("stream4", "By loop, 4", teal),
    ]
):
    y = 265 + j * 56
    cases = [c for c in one["cases"] if c["context"] == 3072]

    def metric(fn):
        return mean(median(fn(r) for r in c["results"][key]) for c in cases)

    val = metric(lambda r: r["ms"][0])
    label(48, y, name, 16)
    x = 176 + val * 1.76
    bar(176, y - 11, x, y + 11, color)
    label(x + 12, y, f"{val:.1f} ms", 16, color, True)
label(46, 614, "Two constructed histories, each measured twice.", 16, grey)
line(723, 161, 723, 631)
for k, (name, color) in enumerate([("First packet", blue), ("Token 16", teal), ("Token 32", rust)]):
    x = 781 + 182 * k
    bar(x, 239, x + 15, 254, color)
    label(x + 24, 247, name, 15, color, True)
lines = []
for dataset in many["config"]["datasets"].split(","):
    stats = audit_reload.summarize(many, dataset)
    for key in ("stream2", "thin-4-128"):
        lines.append([stats[key]["ms"][i] - stats["stream1"]["ms"][i] for i in (0, 2, 3)])
scale = 154 / max(35, max(abs(x) for row in lines for x in row))
zero = 1210
line(zero, 280, zero, 608, "#93A5BA", 2)
for row, vals in enumerate(lines):
    y = 315 + row * 77
    label(782, y - 11, "MATH + code" if row < 2 else "GSM8K + code", 16, ink, True)
    label(782, y + 13, "All 8 extended" if row % 2 == 0 else "4 selected", 15, grey)
    for j, (v, color) in enumerate(zip(vals, [blue, teal, rust])):
        y0 = y + (j - 1) * 20
        a = zero + scale * v
        bar(min(a, zero), y0 - 6, max(a, zero), y0 + 6, color)
        label(a + (7 if v >= 0 else -7), y0, f"{v:+.1f}", 14, color, True, "lm" if v >= 0 else "rm")
    if row == 1:
        line(782, y + 39, 1433, y + 39)
label(782, 618, "Three batches per mix", 15, grey)
label(zero - 13, 618, "Earlier", 15, grey, True, "rm")
label(zero + 13, 618, "Later", 15, grey, True)
line(46, 653, 1434, 653)
label(
    46,
    685,
    "Two reversed runs per batch. Full target verification precedes every packet. Host delivery times exclude the initial eviction.",
    16,
    grey,
)
im.resize((1480, 720), Image.Resampling.LANCZOS).save(root / "recovery.png")
