"""Builds the recordings viewer: a page that plays each recording the one
AI's style judge learns from (`one_ai::amp_reference`), as the person was
captured and as the judge sees it, laid on the fighter's boxer stance, so
that the user can judge the data by eye (2026-12-05, the user's request:
"prepare me something like visualization so that I can judge the data that
you trained the AI on").

    cargo test --release --lib print_recordings_for_viewing -- --ignored --nocapture > output/recordings/laid.txt
    python tools/motion/recordings_page.py output/recordings/laid.txt --out output/recordings/page

It reads the engine's lines (the takes laid on the fighter, a sixtieth of a
second at a time, and the part the judge is shown) and the captured joints
in `src/recorded/*.csv` (60 a second, as kept), and writes
`data.json` beside the page `tools/motion/recordings_page.html`, copied in
as `index.html`, and `preview.html`, the page with the data inside it, which
opens from disk. It writes nothing else.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RECORDED = REPO / "src" / "recorded"
# The captured joints, in the order the page draws them.
CAPTURED = [
    "head", "neck",
    "lead_shoulder", "lead_elbow", "lead_wrist", "lead_knuckles",
    "lead_hip", "lead_knee", "lead_ankle", "lead_heel", "lead_ball",
    "rear_shoulder", "rear_elbow", "rear_wrist", "rear_knuckles",
    "rear_hip", "rear_knee", "rear_ankle", "rear_heel", "rear_ball",
]

# What each take is, for the page: the move, its file, the capture, what was
# changed, and what to look at. Takes the judge is shown come first.
TAKES = {
    "stand": {
        "move": "Standing in the guard",
        "file": "stand.csv",
        "take": "ACCAD Male 2, Martial Arts Walks/Turns, \"E8 - bounce\", its first moment",
        "edits": "One still pose, the first moment of the bounce take, held for 4 s. The bounce itself is not used. His rear knee, bent 1 degree backward, now bends forward as far (tools/motion/fix_knees.py).",
        "look": "His own guard holds the lead forearm out level at chest height, a martial artist's rather than a boxer's; the fighter keeps its own guard, and only his changes from this first pose are laid on it.",
    },
    "advance": {
        "move": "Stepping forward",
        "file": "advance.csv",
        "take": "ACCAD Male 2, Martial Arts Walks/Turns, \"E3 - advance\"",
        "edits": "Cut to 0.25-5.5 s of the take, from just before the first step to where he stops (his standing up after it left out), and played 1.5 times as fast (tools/motion/edit_timing.py, 2026-12-05): student boxers step about 183 times a minute, this take about 120. It now averages 0.89 m/s, up to 1.7 (0.69 before).",
        "look": "Is the stepping now quick and boxer-like? On the fighter, every pose is kept within the fighter's joint ranges: before, the rear thigh swung back up to 12 degrees past its hip's range.",
    },
    "retreat": {
        "move": "Stepping back",
        "file": "retreat.csv",
        "take": "ACCAD Male 2, Martial Arts Walks/Turns, \"E5 - retreat\"",
        "edits": "The take's first 0.05 s cut off, where the neck marker jumped 8 cm; then cut to 1.2-6.1 s, from just before he steps to where he stops, and played 1.5 times as fast (2026-12-05). It now averages 0.87 m/s, up to 1.7. His rear knee bent backward on a third of the moments, by up to 9 degrees: it now bends forward as far (tools/motion/fix_knees.py).",
        "look": "Is the stepping back now quick and boxer-like? Every pose on the fighter is kept within its joint ranges.",
    },
    "jab": {
        "move": "Jab (lead hand)",
        "file": "jab.csv",
        "original": "jab_accad",
        "take": "ACCAD Male 2, Martial Arts Punches, \"E1 - Jab left\", cut from 0.65 to 2.35 s of the take",
        "edits": "The fist's path rebuilt (tools/motion/edit_punch.py): straight out to 0.997 of the arm's length, the elbow at 171 degrees, at a boxer's speed (8.4 m/s at the fastest). Then cut to where his legs and hips start the punch, his standing in the guard before it left out, and that start played twice as fast (edit_timing.py, 2026-12-05): the fist sets off 0.15 s in and reaches full reach at 0.22 s. Legs, trunk and head as captured, a 14 cm step in included, but his rear knee, bent backward by up to 17 degrees throughout, now bends forward as far (tools/motion/fix_knees.py).",
        "look": "Is the arm straight enough now, and does the punch start from the legs as it should? The original, before the edits, plays beside it with its standing start; the judge never sees that one.",
    },
    "cross": {
        "move": "Cross (rear hand)",
        "file": "cross.csv",
        "original": "cross_accad",
        "take": "ACCAD Male 2, Martial Arts Punches, \"E4 - cross right\", cut from 0.12 to 1.90 s of the take",
        "edits": "The fist's path rebuilt the same way, to 0.997 of the arm, the elbow at 171 degrees (8.9 m/s at the fastest), with the upper body leaning in 0.12 rad (7 degrees) at full reach; cut to where his legs and hips start it, that start played twice as fast: the fist sets off 0.17 s in, full reach at 0.28 s. His rear knee, bent backward by up to 14 degrees on two thirds of the moments, now bends forward as far (tools/motion/fix_knees.py).",
        "look": "Through most of this punch the recorded boxer's head tilts back, about 15 degrees: chin up, which boxers avoid. On the fighter the head is kept within its range, but still tilts back. Tell me if it should be held still instead.",
    },
}


def captured(name: str) -> list:
    """The take's captured joints, 60 times a second as kept: one flat list a moment."""
    lines = [line for line in (RECORDED / name).read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    rows = list(csv.DictReader(lines))
    frames = []
    for row in rows:
        frame = []
        for joint in CAPTURED:
            frame += [round(float(row[f"{joint}_x"]), 4), round(float(row[f"{joint}_y"]), 4)]
        frames.append(frame)
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("laid", type=Path, help="print_recordings_for_viewing's output")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    laid = {}
    for line in args.laid.read_text(encoding="utf-8").splitlines():
        if line.startswith("{"):
            take = json.loads(line)
            laid[take["name"]] = take
    moves = []
    for key, info in TAKES.items():
        take = laid[key]
        move = dict(info)
        move["key"] = key
        move["duration"] = take["duration"]
        move["sets_off"] = take["sets_off"]
        move["judged_from"] = take["judged_from"]
        move["laid"] = [[round(v, 4) for v in frame] for frame in take["frames"]]
        move["captured"] = captured(info["file"])
        if "original" in info:
            original = laid[info["original"]]
            move["original_laid"] = [[round(v, 4) for v in frame] for frame in original["frames"]]
            move["original_captured"] = captured(f"{info['original']}.csv")
            move["original_sets_off"] = original["sets_off"]
        moves.append(move)
    args.out.mkdir(parents=True, exist_ok=True)
    data = json.dumps({"metres_per_height": 1.75, "fps": 60, "moves": moves}, separators=(",", ":"))
    (args.out / "data.json").write_text(data, encoding="utf-8")
    page = Path(__file__).with_name("recordings_page.html").read_text(encoding="utf-8")
    (args.out / "index.html").write_text(page, encoding="utf-8", newline="\n")
    # The same page with the data inside it, to open from disk (a browser
    # will not fetch a file beside a page opened so).
    inline = page.replace("<script>\n{", f'<script type="application/json" id="recordings">{data}</script>\n<script>\n{{', 1)
    (args.out / "preview.html").write_text(inline, encoding="utf-8", newline="\n")
    for move in moves:
        print(f"{move['key']}: {move['duration']:.2f} s, judged from {move['judged_from']}, {len(move['laid'])} laid and {len(move['captured'])} captured moments")
    print(f"{len(data) / 1e3:.0f} kB -> {args.out / 'data.json'}")


if __name__ == "__main__":
    main()
