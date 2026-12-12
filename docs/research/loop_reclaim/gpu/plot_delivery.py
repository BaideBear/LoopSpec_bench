"""Draw matched wall-time progress and per-request effects on a cluster CPU."""

from itertools import accumulate
import json
from pathlib import Path
from statistics import median
from PIL import Image, ImageDraw, ImageFont
from audit_budget import audit as check_budget
from audit_chain import audit as check_chain

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "delivery.png"
BLUE = "#225CBA"
TEAL = "#007966"
RUST = "#C35534"
GREY = "#5B6476"
INK = "#14233A"
GRID = "#DDE3ED"
S = 2
im = Image.new("RGB", (1440 * S, 690 * S), "#F9FAFC")
draw = ImageDraw.Draw(im)


def label(x, y, msg, pt=16, color=INK, bold=False, align="lm"):
    suffix = "-Bold" if bold else ""
    font = ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{suffix}.ttf", pt * S)
    draw.text((x * S, y * S), msg, font=font, fill=color, anchor=align)


def line(points, color=GRID, width=1):
    draw.line([(int(x * S), int(y * S)) for x, y in points], fill=color, width=width * S)


def load(name, check):
    data = json.loads((ROOT / "evidence" / (name + ".json")).read_text())
    check(data)
    return data["results"]


def main():
    budget = load("budget03", check_budget)
    chain = load("chain01", check_chain)
    label(48, 45, "When do verified tokens reach the host?", 32, bold=True)
    label(
        48,
        88,
        "Huginn-3.5B   /   H800 PCIe   /   greedy decoding   /   two paired runs per method",
        17,
        GREY,
    )
    line([(48, 119), (1392, 119)])
    label(48, 157, "32 streams   /   160 tokens each", 22, bold=True)
    label(48, 191, "Cumulative verified output", 17, GREY)
    label(810, 157, "16 streams   /   256 tokens each", 22, bold=True)
    label(810, 191, "Finish time change per request, splice 4 vs. one block", 17, GREY)

    def axis(t, v):
        return 108 + 621 * t / 12000, 545 - v * 274 / 5120

    for y in [0, 1280, 2560, 3840, 5120]:
        pt = axis(0, y)
        label(pt[0] - 13, pt[1], f"{y:,}", 15, GREY, align="rm")
        line([pt, axis(12000, y)])
    for sec in range(0, 13, 2):
        x, y = axis(sec * 1000, 0)
        label(x, y + 24, str(sec) + " s", 15, GREY, align="mm")

    def legend(x, y, color, name):
        line([(x, y), (x + 22, y)], color, 4)
        label(x + 31, y, name, 15, color, True)

    for mode, name, x, color in [
        ("native", "One block", 72, GREY),
        ("dual-384-256", "Two budgets", 252, BLUE),
        ("draft-256-256", "Draft confidence", 476, TEAL),
    ]:
        v = budget[mode]
        counts = list(accumulate(sum(c) for c in v["counts"]))
        pts = [axis(0, 0)]
        last = 0
        for times, total in zip(zip(*v["ms"]), counts):
            time = median(times)
            pts.extend((axis(time, last), axis(time, total)))
            last = total
        line(pts, color, 3)
        x0, y0 = pts[-1]
        draw.ellipse(((x0 - 5) * S, (y0 - 5) * S, (x0 + 5) * S, (y0 + 5) * S), fill=color)
        legend(x, 230, color, name)

    def completion(name):
        v = chain[name]
        times = list(map(median, zip(*v["ms"])))
        return [max(t for t, e in zip(times, v["emissions"]) if e["commits"][i]) for i in range(16)]

    delta = [a - b for a, b in zip(completion("splice-4-256"), completion("one"))]
    legend(832, 230, TEAL, f"Earlier  {sum(v<0 for v in delta)}/16")
    legend(1073, 230, RUST, f"Later  {sum(v>0 for v in delta)}/16")

    def pos(ms):
        return 822 + (ms + 800) * 555 / 1300

    for t in [-800, -600, -400, -200, 0, 200, 400]:
        line([(pos(t), 260), (pos(t), 546)], GRID if t else GREY, 1)
        label(pos(t), 569, str(t), 15, GREY, align="mm")
    for j, v in enumerate(sorted(delta)):
        y = 270 + 17.8 * j
        line([(pos(0), y), (pos(v), y)], TEAL if v < 0 else RUST, 10)
    label(1108, 600, "Change in milliseconds", 15, GREY, align="mm")
    line([(48, 627), (1392, 627)])
    label(
        48,
        657,
        "The panels use different workloads. Curves show median packet times. Bars show paired changes, sorted by effect.",
        16,
        GREY,
    )
    im.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
