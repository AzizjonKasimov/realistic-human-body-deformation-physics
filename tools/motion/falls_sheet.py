"""Lays the moment each filmed fall happened out in one labelled picture, for
`film_falls.ps1`: a look at all the falls at once before playing their films.

    python tools/motion/falls_sheet.py OUT.png "LABEL=FRAME.png" ... [--columns 3] [--width 480]

Each FRAME (a capture frame of the fall) is scaled to --width pixels wide and
labelled in its top left corner with LABEL; the pictures are laid out left to
right, --columns a row. It reads the frames and writes OUT.png, nothing else.
Needs Pillow.
"""

import argparse
import sys

from PIL import Image, ImageDraw, ImageFont


def font(size: int):
    """A plain font at `size`, or Pillow's own small one where none is found."""
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out")
    parser.add_argument("frames", nargs="+", help="LABEL=FRAME.png")
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--width", type=int, default=480)
    args = parser.parse_args()
    cells = []
    for item in args.frames:
        label, sep, path = item.rpartition("=")
        if not sep:
            sys.exit(f"expected LABEL=FRAME.png, got {item}")
        image = Image.open(path).convert("RGB")
        height = round(image.height * args.width / image.width)
        image = image.resize((args.width, height), Image.LANCZOS)
        draw = ImageDraw.Draw(image)
        type_face = font(16)
        box = draw.textbbox((6, 4), label, font=type_face)
        draw.rectangle((box[0] - 4, box[1] - 2, box[2] + 4, box[3] + 2), fill=(0, 0, 0))
        draw.text((6, 4), label, fill=(255, 255, 255), font=type_face)
        cells.append(image)
    columns = max(1, min(args.columns, len(cells)))
    rows = (len(cells) + columns - 1) // columns
    cell_height = max(cell.height for cell in cells)
    sheet = Image.new("RGB", (columns * args.width, rows * cell_height), (24, 24, 24))
    for index, cell in enumerate(cells):
        sheet.paste(cell, ((index % columns) * args.width, (index // columns) * cell_height))
    sheet.save(args.out)
    print(f"wrote {args.out}: {len(cells)} falls")


if __name__ == "__main__":
    main()
