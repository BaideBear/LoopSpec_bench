"""Render the measured queue ablation on an n33 CPU."""

import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from audit_refill import audit

ROOT = Path(__file__).resolve().parent.parent
S = 2
im = Image.new("RGB", (1400 * S, 642 * S), "white")
g = ImageDraw.Draw(im)
ink = "#172E46"
muted = "#576A7F"
grid = "#D4DEE5"
teal = "#00796E"
red = "#CD4D38"
blue = "#3969B4"
ochre = "#B96A15"


def label(x, y, s, size=17, c=ink, b=False, a="lm"):
    font = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold" if b else "") + ".ttf", size * S
    )
    g.text((x * S, y * S), s, font=font, fill=c, anchor=a)


def line(x, y, u, v, c=grid, w=1):
    g.line((int(S * x), int(S * y), int(S * u), int(S * v)), fill=c, width=w * S)


def box(x, y, u, v, c):
    g.rectangle((int(S * x), int(S * y), int(S * u), int(S * v)), fill=c)


def main():
    d = json.loads((ROOT / "evidence/refill03.json").read_text())
    z = audit(d)
    label(39, 41, "When to trim the verification batch", 31, ink, True)
    label(
        40,
        85,
        "Huginn 3.5B   /   H800 PCIe   /   48 GSM8K requests   /   32 slots   /   96 tokens each   /   two runs per method",
        18,
        muted,
    )
    line(40, 113, 1360, 113)
    label(40, 149, "A    Time to drain the queue", 21, ink, True)
    label(860, 149, "B    Risk vs. uniform at R0", 21, ink, True)
    label(860, 191, "Completion time saved per request", 16, muted)
    for y, c, s, x in [
        (191, blue, "Prefill", 42),
        (191, teal, "32 active", 181),
        (191, "#A8BBCE", "Below 32", 351),
    ]:
        box(x, y - 7, x + 19, y + 7, c)
        label(x + 29, y, s, 16, muted)

    def tx(t):
        return 206 + t * 0.038

    for t in range(0, 15000, 2000):
        line(tx(t), 231, tx(t), 514)
        label(tx(t), 539, f"{t//1000} s", 15, muted, False, "mm")
    early = z["draft-256-256"]
    flat = z["flat-256-256"]
    for j, (k, caption) in enumerate(
        [
            ("switch", "Depth switch"),
            ("defer-512-256", "Trim at R8"),
            ("flat-256-256", "Uniform at R0"),
            ("draft-256-256", "Risk at R0"),
        ]
    ):
        r = z[k]
        y = 263 + 71 * j
        label(40, y, caption, 17, teal if j == 3 else ink, j == 3)
        t = 0
        for val, c in [
            (r["prefill"], blue),
            (r["full_ms"], teal),
            (r["last"] - r["full_ms"] - r["prefill"], "#A8BBCE"),
        ]:
            box(tx(t), y - 16, tx(t + val), y + 16, c)
            t += val
        label(tx(t) + 10, y, f"{t/1000:.2f} s", 16, ink, True)
    delta = sorted((b - a) / 1000 for a, b in zip(early["finish_ms"], flat["finish_ms"]))
    import math

    lo = min(-0.5, math.floor(2 * min(delta)) / 2)
    hi = max(0.5, math.ceil(2 * max(delta)) / 2)

    def ty(t):
        return 514 - (t - lo) * 283 / (hi - lo)

    for j in range(int(lo * 4), int(hi * 4)+1):
        v = j/4
        line(915, ty(v), 1359, ty(v))
        label(904, ty(v), f"{v:g} s", 15, muted, False, "rm")
    for i, y in enumerate(delta):
        x = 918 + i * 9.16
        box(x, min(ty(0), ty(y)), x + 6.1, max(ty(0), ty(y)), teal if y > 0 else red)
    line(915, ty(0), 1359, ty(0), ink)
    label(1137, 539, "Requests sorted by time saved", 16, muted, False, "mm")
    line(40, 570, 1360, 570)
    label(
        40,
        605,
        "Time includes prefill, FIFO admission, verification and delivery to the host.",
        16,
        muted,
    )
    label(
        860,
        605,
        f"{sum(t>0 for t in delta)}/{len(delta)} finished earlier with risk allocation",
        18,
        teal,
        True,
    )
    im.resize((1400, 642), Image.Resampling.LANCZOS).save(ROOT / "fifo.png")


if __name__ == "__main__":
    main()
