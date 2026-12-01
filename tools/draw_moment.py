"""Draws moments of a side-view fight from a test's dump, with no window.

    python tools/draw_moment.py MOMENTS.jsonl OUT.png [--steps 2562,2567,2570]
        [--crop X,Y,W,H] [--scale 4] [--cols 4] [--title TEXT]
        [--past 15] [--below MOMENTS2.jsonl] [--labels TOP,BOTTOM] [--both]
        [--only NAME]

MOMENTS.jsonl holds one moment a line, as the engine's print_folded_joints
writes them with RP_DRAW=FILE (RP_JOINTS_OF=BONE and RP_JOINT_STEPS=FROM-TO
choose the bone to follow and the steps): the floor, each fighter's skin
outlines, every bone, and every joint with how far past its range it is
turned and what its hold and its range's stop gave. Each chosen step is drawn
as a panel, see-through: the skin as a faint shape, the bones over it, the
bone followed in a stronger colour, and each joint turned more than --past
degrees beyond its range ringed in red with its name, the angle, the force
through it, and the torque its stop gave; a joint read a tenth or more
longer than at rest, or slipped out of place, is ringed too, with how hard
its muscles pull. Panels are cropped to --crop (world
pixels; default: round the followed bone) and enlarged by --scale.

--below draws a second dump's same steps in a row under the first, for a
before above an after; --labels names the two rows. --both draws the other
fighter's bones too, in blue, where the two press on each other. --only
marks only the joints whose names hold NAME (--only wrist), for a picture
about one joint.

Run it from Git Bash, whose Python has Pillow. It only reads the dump and
writes OUT.png.
"""

import argparse
import json
import math
import sys

from PIL import Image, ImageDraw, ImageFont

BACKGROUND = (15, 15, 17)
FLOOR = (35, 29, 26)
FLOOR_EDGE = (120, 86, 72)
SKIN = [(196, 142, 116), (150, 160, 190)]
BONE = (236, 232, 220)
OTHER_BONE = (150, 170, 205)
BONE_EDGE = (60, 54, 50)
FOLLOWED = (255, 208, 96)
PAST = (255, 80, 64)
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
    moments = {}
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            line = line.strip()
            if line:
                moment = json.loads(line)
                moments[moment["step"]] = moment
    return moments


def short(name):
    for side in ("the left fighter's ", "the right fighter's ", "the "):
        if name.startswith(side):
            return name[len(side):]
    return name


def panel(moment, crop, scale, past_least, text_font, small_font, both=False, only=""):
    x0, y0, width, height = crop
    size = (int(width * scale), int(height * scale))
    image = Image.new("RGB", size, BACKGROUND)
    # Skin on its own layer, so two fighters' shapes show through each other.
    skin = Image.new("RGBA", size, (0, 0, 0, 0))
    skin_draw = ImageDraw.Draw(skin)
    draw = ImageDraw.Draw(image)

    def at(point):
        return ((point[0] - x0) * scale, (point[1] - y0) * scale)

    floor = (moment["floor"] - y0) * scale
    if floor < size[1]:
        draw.rectangle([0, floor, size[0], size[1]], fill=FLOOR)
        draw.line([0, floor, size[0], floor], fill=FLOOR_EDGE, width=max(1, int(scale / 2)))
    followed = next((bone for bone in moment["bones"] if bone["followed"]), None)
    body = followed["body"] if followed else 0
    for outline in moment["outlines"]:
        colour = SKIN[outline["body"] % 2]
        alpha = 120 if outline["body"] == body else 60
        points = [at(point) for point in outline["points"]]
        if len(points) >= 3:
            skin_draw.polygon(points, fill=colour + (alpha,), outline=colour + (220,))
    image.paste(skin, (0, 0), skin)
    draw = ImageDraw.Draw(image)
    for bone in sorted(moment["bones"], key=lambda bone: bone["body"] == body):
        if bone["body"] != body and not both:
            continue
        a, b = at(bone["a"]), at(bone["b"])
        thick = max(2, int(bone["radius"] * 2 * scale * 0.8))
        colour = FOLLOWED if bone["followed"] else BONE if bone["body"] == body else OTHER_BONE
        draw.line([a, b], fill=BONE_EDGE, width=thick + 2)
        draw.line([a, b], fill=colour, width=thick)
        for end in (a, b):
            r = thick / 2
            draw.ellipse([end[0] - r, end[1] - r, end[0] + r, end[1] + r], fill=colour)
    notes = []
    for joint in moment["joints"]:
        bones = moment["bones"]
        if bones[joint["a"]]["body"] != body:
            continue
        x, y = at(joint["at"])
        past = abs(joint["past_deg"])
        if only and only not in joint["name"]:
            r = 1.5 * scale
            draw.ellipse([x - r, y - r, x + r, y + r], fill=BONE_EDGE)
            continue
        stretched = joint.get("stretched", 0.0)
        if past >= past_least:
            r = 5 * scale
            draw.ellipse([x - r, y - r, x + r, y + r], outline=PAST, width=max(2, int(scale)))
            notes.append(
                (
                    x,
                    y,
                    "%s: %.0f deg past its range%s"
                    % (short(joint["name"]), past, ", slipped" if joint["slipped"] else ""),
                    "%.0f N through it, its stop gives %.0f N m"
                    % (joint["held_n"], abs(joint["stop_nm"])),
                )
            )
        elif joint["slipped"] or stretched >= 0.1:
            # Pulled apart: read a tenth or more longer than at rest, or
            # slipped out of place.
            r = 5 * scale
            draw.ellipse([x - r, y - r, x + r, y + r], outline=PAST, width=max(2, int(scale)))
            notes.append(
                (
                    x,
                    y,
                    "%s: reads %.0f%% longer than at rest%s"
                    % (
                        short(joint["name"]),
                        stretched * 100,
                        ", slipped out of place" if joint["slipped"] else "",
                    ),
                    "its muscles pull with %.0f N m" % abs(joint.get("muscles_nm", 0.0)),
                )
            )
        else:
            r = 1.5 * scale
            draw.ellipse([x - r, y - r, x + r, y + r], fill=BONE_EDGE)
    # Notes stacked in the panel's top left, each tied to its joint by a line.
    line_height = text_font.size + small_font.size + 10
    for index, (x, y, first, second) in enumerate(sorted(notes, key=lambda note: note[1])):
        top = 34 + index * line_height
        draw.line([(12, top + text_font.size + small_font.size + 4), (x, y)], fill=PAST, width=1)
        draw.text((12, top), first, fill=PAST, font=text_font)
        draw.text((12, top + text_font.size + 2), second, fill=TEXT, font=small_font)
    draw.text(
        (12, 8),
        "step %d (%.2f s)" % (moment["step"], moment["seconds"]),
        fill=FAINT,
        font=small_font,
    )
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("moments")
    parser.add_argument("out")
    parser.add_argument("--steps", default="")
    parser.add_argument("--crop", default="")
    parser.add_argument("--scale", type=float, default=4.0)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--title", default="")
    parser.add_argument("--past", type=float, default=15.0)
    parser.add_argument("--below", default="")
    parser.add_argument("--labels", default="")
    parser.add_argument("--both", action="store_true")
    parser.add_argument("--only", default="")
    args = parser.parse_args()

    rows = [read(args.moments)]
    if args.below:
        rows.append(read(args.below))
    steps = (
        [int(step) for step in args.steps.split(",") if step]
        if args.steps
        else sorted(rows[0])
    )
    missing = [step for step in steps for row in rows if step not in row]
    if missing or not steps:
        sys.exit("no moment for step(s) %s in the dump" % sorted(set(missing)))
    if args.crop:
        crop = tuple(float(part) for part in args.crop.split(","))
    else:
        # Round the followed bone over the chosen steps, down to the floor.
        xs, ys = [], []
        for row in rows:
            for step in steps:
                for bone in row[step]["bones"]:
                    if bone["followed"]:
                        xs += [bone["a"][0], bone["b"][0]]
                        ys += [bone["a"][1], bone["b"][1]]
        floor = rows[0][steps[0]]["floor"]
        left, right = min(xs) - 70, max(xs) + 70
        top = min(ys) - 60
        crop = (left, top, right - left, floor + 14 - top)
    text_font, small_font, title_font = font(17), font(14), font(22)
    labels = [label for label in args.labels.split(",") if label]
    panels = [
        [
            panel(
                row[step], crop, args.scale, args.past, text_font, small_font, args.both, args.only
            )
            for step in steps
        ]
        for row in rows
    ]
    width, height = panels[0][0].size
    gap = 6
    if len(rows) == 1:
        cols = min(args.cols, len(steps))
        lines = math.ceil(len(steps) / cols)
        cells = [(index % cols, index // cols, image) for index, image in enumerate(panels[0])]
    else:
        cols, lines = len(steps), len(rows)
        cells = [
            (column, line, image)
            for line, row in enumerate(panels)
            for column, image in enumerate(row)
        ]
    head = 40 if args.title else 0
    label_height = 26 if labels else 0
    sheet = Image.new(
        "RGB",
        (cols * width + (cols - 1) * gap, head + lines * (height + label_height) + (lines - 1) * gap),
        (0, 0, 0),
    )
    draw = ImageDraw.Draw(sheet)
    if args.title:
        draw.text((10, 8), args.title, fill=TEXT, font=title_font)
    for column, line, image in cells:
        top = head + line * (height + label_height + gap)
        if labels and column == 0 and line < len(labels):
            draw.text((10, top + 3), labels[line], fill=TEXT, font=text_font)
        sheet.paste(image, (column * (width + gap), top + label_height))
    sheet.save(args.out)
    print("wrote %s (%d x %d)" % (args.out, sheet.size[0], sheet.size[1]))


if __name__ == "__main__":
    main()
