"""Draws the flesh of a side-view fighter triangle by triangle, with no window.

    python tools/draw_flesh.py MOMENTS.jsonl OUT.png [--scale 6] [--cols 4]
        [--below MOMENTS2.jsonl] [--labels TOP,BOTTOM] [--take N]

MOMENTS.jsonl holds one moment a line, as the engine's print_folded_flesh
writes them with RP_DRAW=FILE: the triangles of the skin and of the muscle
round a place, each with how large it is against how it was built, the bones,
and the fibers torn. Each moment is drawn as a panel: the muscle's triangles
in dark red and the skin's outlines over them, a triangle squeezed under a
tenth of its built area in yellow, one turned over in bright blue (skin) or
magenta (muscle), a torn fiber as a white line, and the bones on top.

--below draws a second dump's moments in a row under the first, for a before
above an after; --labels names the two rows; --take draws the first N moments.

It needs Pillow, only reads the dump, and writes OUT.png.
"""

import argparse
import json

from PIL import Image, ImageDraw, ImageFont

BACKGROUND = (18, 18, 20)
MUSCLE, MUSCLE_EDGE = (112, 44, 44), (150, 78, 74)
SKIN_EDGE = (222, 178, 150)
FLAT = (250, 214, 70)
TURNED = {0: (70, 170, 255), 1: (255, 80, 220)}
BONE, BONE_EDGE = (238, 234, 222), (60, 54, 50)
TORN = (255, 255, 255)
TEXT = (235, 235, 235)


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def read(path, take):
    with open(path, encoding="utf-8") as lines:
        moments = [json.loads(line) for line in lines if line.strip()]
    return moments[:take] if take else moments


def panel(moment, scale):
    reach = moment["reach"]
    x0, y0 = moment["middle"][0] - reach, moment["middle"][1] - reach
    side = int(2 * reach * scale)
    image = Image.new("RGB", (side, side), BACKGROUND)
    draw = ImageDraw.Draw(image)

    def at(place):
        return ((place[0] - x0) * scale, (place[1] - y0) * scale)

    turned = 0
    for layer in (1, 0):
        marked = []
        for _, kind, share, *corners in moment["triangles"]:
            if kind != layer:
                continue
            shape = [at(corner) for corner in corners]
            if share <= 0:
                turned += 1
                marked.append((shape, TURNED[kind]))
            elif share < 0.1:
                marked.append((shape, FLAT))
            elif kind == 1:
                draw.polygon(shape, fill=MUSCLE, outline=MUSCLE_EDGE)
            else:
                draw.polygon(shape, outline=SKIN_EDGE)
        for shape, colour in marked:
            if layer == 1:
                draw.polygon(shape, fill=colour)
            draw.line(shape + [shape[0]], fill=colour, width=3)
    for a, b, radius in moment["bones"]:
        width = max(3, int(radius * scale * 0.5))
        draw.line([at(a), at(b)], fill=BONE_EDGE, width=width + 2)
        draw.line([at(a), at(b)], fill=BONE, width=width)
    for a, b in moment["torn"]:
        draw.line([at(a), at(b)], fill=TORN, width=3)
    draw.text((8, 6), f"step {moment['step']}, turned over: {turned}", fill=TEXT, font=font(20))
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("moments")
    parser.add_argument("out")
    parser.add_argument("--scale", type=float, default=6.0)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--below")
    parser.add_argument("--labels", default="")
    parser.add_argument("--take", type=int, default=0)
    args = parser.parse_args()
    rows = [read(path, args.take) for path in (args.moments, args.below) if path]
    labels = args.labels.split(",") if args.labels else []
    strips = []
    for number, moments in enumerate(rows):
        panels = [panel(moment, args.scale) for moment in moments]
        cols = min(args.cols, len(panels))
        height = panels[0].height
        lines = (len(panels) + cols - 1) // cols
        top = 34 if number < len(labels) else 0
        strip = Image.new("RGB", (cols * (height + 6), top + lines * (height + 6)), (0, 0, 0))
        if top:
            ImageDraw.Draw(strip).text((8, 4), labels[number], fill=TEXT, font=font(24))
        for index, image in enumerate(panels):
            strip.paste(
                image, ((index % cols) * (height + 6), top + (index // cols) * (height + 6))
            )
        strips.append(strip)
    sheet = Image.new("RGB", (max(s.width for s in strips), sum(s.height for s in strips)))
    y = 0
    for strip in strips:
        sheet.paste(strip, (0, y))
        y += strip.height
    sheet.save(args.out)
    print(f"{args.out}: {sheet.width}x{sheet.height}")


if __name__ == "__main__":
    main()
