"""Draws the inside of a fighter's trunk, step by step, from a test's dump.

    python tools/draw_trunk.py MOMENTS.jsonl OUT.png [--steps 150,152,153]
        [--body 0] [--crop X,Y,W,H] [--scale 5] [--cols 4] [--title TEXT]
        [--below MOMENTS2.jsonl] [--labels TOP,BOTTOM] [--worst 40]
        [--plain] [--dots N,M]

MOMENTS.jsonl holds one step a line, as the engine's print_rib_cage writes
them with RP_DUMP=FILE (RP_SEED=N and RP_STEPS=FROM-TO choose the fight and
the steps). Each chosen step is drawn as a panel: the skin's points and the
flesh's fibres faint, the trunk's bones over them (the ribs in their own
colour), the arms' bones thin, and each point of flesh as a dot, the redder
the farther it stands off the place it keeps on the skeleton (full red at
--worst millimetres, where muscle tears off its bone). Torn fibres are drawn
in bright red. --plain leaves the dots out, for a picture of the bones alone;
--dots rings the points named by their places in the dump.

--below draws a second dump's same steps in a row under the first, for a
before above an after. It only reads the dumps and writes OUT.png. Run it
with a Python that has Pillow.
"""

import argparse
import json
import math

from PIL import Image, ImageDraw, ImageFont

BACKGROUND = (16, 16, 19)
FIBRE = (74, 56, 54)
SKIN = (214, 164, 138)
SPINE = (236, 232, 220)
RIB = (255, 208, 96)
ARM = (120, 132, 150)
TORN = (255, 60, 50)
TEXT = (235, 235, 235)
FAINT = (150, 150, 150)


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def read(path):
    with open(path, encoding="utf-8") as lines:
        moments = [json.loads(line) for line in lines if line.strip()]
    return {moment["step"]: moment for moment in moments}


def shade(off, worst):
    """From a calm blue-grey through orange to red, by how far off it is."""
    t = max(0.0, min(1.0, off / worst))
    if t < 0.35:
        k = t / 0.35
        a, b = (96, 118, 140), (226, 170, 84)
    else:
        k = (t - 0.35) / 0.65
        a, b = (226, 170, 84), (255, 48, 40)
    return tuple(int(p + (q - p) * k) for p, q in zip(a, b))


def crop_of(moment, body, margin=14):
    xs, ys = [], []
    for part, whose, trunk, ax, ay, bx, by, _ in moment["bones"]:
        if whose == body and trunk and part != "pelvis":
            xs += [ax, bx]
            ys += [ay, by]
    for x, y, _, _, whose in moment["points"]:
        if whose == body:
            xs.append(x)
            if min(ys) - 30 < y < max(ys):
                ys.append(y)
    return (
        min(xs) - margin,
        min(ys) - margin,
        max(xs) - min(xs) + 2 * margin,
        max(ys) - min(ys) + 2 * margin,
    )


def panel(moment, body, crop, scale, worst, plain, ringed):
    x0, y0, w, h = crop
    sheet = Image.new("RGB", (int(w * scale), int(h * scale)), BACKGROUND)
    draw = ImageDraw.Draw(sheet)

    def at(x, y):
        return ((x - x0) * scale, (y - y0) * scale)

    points = moment["points"]
    for a, b, torn in moment["springs"]:
        p, q = points[a], points[b]
        if p[4] != body or torn:
            continue
        skin = p[2] and q[2]
        draw.line([at(*p[:2]), at(*q[:2])], fill=SKIN if skin else FIBRE, width=2 if skin else 1)
    for part, whose, trunk, ax, ay, bx, by, radius in moment["bones"]:
        if whose != body:
            continue
        if not trunk:
            if part in ("upper arm", "forearm", "hand"):
                draw.line([at(ax, ay), at(bx, by)], fill=ARM, width=max(1, int(radius * 0.5 * scale)))
            continue
        colour = RIB if part in ("rib", "breastbone") else SPINE
        width = max(2, int(radius * (1.0 if colour == RIB else 0.9) * scale))
        draw.line([at(ax, ay), at(bx, by)], fill=colour, width=width)
        for x, y in ((ax, ay), (bx, by)):
            cx, cy = at(x, y)
            r = width / 2
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=colour)
    if not plain:
        for index, (x, y, skin, off, whose) in enumerate(points):
            if whose != body:
                continue
            cx, cy = at(x, y)
            r = 1.6 if skin else 2.4
            r *= scale / 5 * (1.0 + 0.8 * min(1.0, off / worst))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=shade(off, worst))
            if index in ringed:
                draw.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], outline=(120, 255, 160), width=2)
    for a, b, torn in moment["springs"]:
        p, q = points[a], points[b]
        if torn and p[4] == body:
            draw.line([at(*p[:2]), at(*q[:2])], fill=TORN, width=3)
    return sheet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("moments")
    parser.add_argument("out")
    parser.add_argument("--steps")
    parser.add_argument("--body", type=int, default=0)
    parser.add_argument("--crop")
    parser.add_argument("--scale", type=float, default=5.0)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--title", default="")
    parser.add_argument("--below")
    parser.add_argument("--labels", default="")
    parser.add_argument("--worst", type=float, default=40.0)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--dots", default="")
    args = parser.parse_args()

    rows = [read(args.moments)]
    if args.below:
        rows.append(read(args.below))
    steps = (
        [int(step) for step in args.steps.split(",")] if args.steps else sorted(rows[0])[: args.cols]
    )
    labels = args.labels.split(",") if args.labels else [""] * len(rows)
    ringed = {int(value) for value in args.dots.split(",") if value}
    panels = []
    for row, label in zip(rows, labels):
        for step in steps:
            if step not in row:
                continue
            moment = row[step]
            crop = (
                tuple(float(value) for value in args.crop.split(","))
                if args.crop
                else crop_of(moment, args.body)
            )
            sheet = panel(moment, args.body, crop, args.scale, args.worst, args.plain, ringed)
            panels.append((f"{label + ', ' if label else ''}step {step}", sheet))
    cols = min(args.cols, len(panels)) if not args.below else len(steps)
    lines = math.ceil(len(panels) / cols)
    w = max(sheet.width for _, sheet in panels)
    h = max(sheet.height for _, sheet in panels)
    head = 40 if args.title else 0
    whole = Image.new("RGB", (cols * (w + 10) + 10, head + lines * (h + 34) + 6), BACKGROUND)
    draw = ImageDraw.Draw(whole)
    if args.title:
        draw.text((12, 8), args.title, fill=TEXT, font=font(22))
    for index, (name, sheet) in enumerate(panels):
        x = 10 + (index % cols) * (w + 10)
        y = head + (index // cols) * (h + 34)
        draw.text((x + 2, y + 4), name, fill=FAINT, font=font(18))
        whole.paste(sheet, (x, y + 28))
    whole.save(args.out)
    print(f"{args.out}: {len(panels)} panels, {whole.width}x{whole.height}")


if __name__ == "__main__":
    main()
