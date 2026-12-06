"""How a one-AI run's style judge scores a traced punch, action by action.

    cargo test --release --lib print_ai_punch_trace -- --ignored --nocapture
        (with RP_AIS=RUN\\ais, RP_PUNCH=jab or cross, RP_FEATURES=PATH)
    python tools/motion/judge_check.py --ref PATH_ref.csv
        --ai LABEL=PATH_ai.csv [--ai ...] --judge LABEL=RUN/judge.pt [--judge ...]
        [--move jab]

`print_ai_punch_trace` writes what the fighter did over each action from the
punch's key on, as the judge is shown it (`one_ai::amp_features`), and the
judge's examples from the recordings (`one_ai::amp_reference`). This builds
each judge as training builds it (`one_ai.Judge`, its window read from the
saved network) and prints, for each traced punch, the style reward it pays
each action (max(0, 1 - (score - 1)^2 / 4)), beside what it pays the
recording of the same move; then, for the action where the punching fist is
furthest out, the features furthest from the nearest moment of the
recording, in the judge's own units (the recordings' spread), to say what
looks unlike a person to it. Run it with the motion venv's Python (torch).
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from one_ai import MOVES as MOVES_NAMES, Judge, windows_of  # noqa: E402

FEATURES = 43
JOINTS = [
    "back", "mid back", "neck", "head",
    "lead shoulder", "lead elbow", "lead wrist", "lead hip", "lead knee", "lead ankle",
    "rear shoulder", "rear elbow", "rear wrist", "rear hip", "rear knee", "rear ankle",
]
NAMES = (
    [f"{joint} turn" for joint in JOINTS]
    + ["hips height"]
    + ["lead foot ahead", "lead foot up", "lead fist ahead", "lead fist up"]
    + ["rear foot ahead", "rear foot up", "rear fist ahead", "rear fist up"]
    + ["hips speed ahead", "hips speed up"]
    + [f"{joint} speed" for joint in JOINTS]
)


def read_rows(path: pathlib.Path, with_time: bool):
    data = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
    if with_time:
        return data[:, 0], data[:, 1].astype(np.int64), data[:, 2:].astype(np.float32)
    return None, data[:, 0].astype(np.int64), data[:, 1:].astype(np.float32)


def windows_in_moves(rows: np.ndarray, moves: np.ndarray, window: int) -> np.ndarray:
    """The traced actions' windows, as `one_ai.Windows` gives a fighter's:
    each with the `window - 1` before it of the same move."""
    return windows_of(rows, moves, window)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", type=pathlib.Path, required=True)
    parser.add_argument("--ai", action="append", default=[], help="LABEL=PATH_ai.csv")
    parser.add_argument("--judge", action="append", default=[], help="LABEL=RUN/judge.pt")
    parser.add_argument("--move", default="jab", choices=["jab", "cross"])
    args = parser.parse_args()
    move = MOVES_NAMES.index(args.move)
    _, ref_moves, reference = read_rows(args.ref, with_time=False)
    traced = []
    for item in args.ai:
        label, path = item.split("=", 1)
        times, moves, rows = read_rows(pathlib.Path(path), with_time=True)
        traced.append((label, times, moves, rows))
    for item in args.judge:
        label, path = item.split("=", 1)
        state = torch.load(path, map_location="cpu", weights_only=False)
        window = (state["net"]["0.weight"].shape[1] - len(MOVES_NAMES)) // FEATURES
        judge = Judge(FEATURES, reference, ref_moves, torch.device("cpu"), fakes=10, window=window)
        judge.load(state)
        mine = ref_moves == move
        recorded = judge.reward(windows_of(reference, ref_moves, window)[mine], ref_moves[mine])
        print(f"judge {label} (window {window}): the recorded {args.move} paid {recorded.mean():.2f} an action on average (least {recorded.min():.2f})")
        for name, times, moves, rows in traced:
            paid = judge.reward(windows_in_moves(rows, moves, window), moves)
            punch = moves == move
            line = "  ".join(f"{t:.0f}:{p:.2f}{'' if m == move else '*'}" for t, m, p in zip(times, moves, paid))
            print(f"  {name}: {args.move} actions paid {paid[punch].mean() if punch.any() else float('nan'):.2f} on average")
            print(f"    ms:paid (* another move) {line}")
    # What looks least like the recording where the fist is furthest out.
    if traced:
        spread = np.maximum(reference.std(0), 0.05)
        fist = NAMES.index("lead fist ahead" if args.move == "jab" else "rear fist ahead")
        recorded_rows = reference[ref_moves == move]
        for name, times, moves, rows in traced:
            punch = np.nonzero(moves == move)[0]
            if not len(punch):
                continue
            at = punch[np.argmax(rows[punch, fist])]
            row = rows[at]
            gaps = (recorded_rows - row) / spread
            nearest = np.argmin((gaps**2).sum(1))
            off = gaps[nearest]
            order = np.argsort(-np.abs(off))[:8]
            print(f"{name}: at {times[at]:.0f} ms, fist furthest out; nearest recorded moment {nearest} of {len(recorded_rows)}, "
                  f"{np.sqrt((off**2).sum()):.1f} spreads away; furthest features (recording minus fighter, in spreads):")
            print("    " + "; ".join(f"{NAMES[i]} {off[i]:+.1f}" for i in order))


if __name__ == "__main__":
    main()
