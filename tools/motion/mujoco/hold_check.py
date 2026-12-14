"""Each joint aimed off the stance and held there, in the engine and in its
MuJoCo copy: where the joint settles in each, how far it swings past on the
way, and how soon it gets there. The quickest way to see a joint that the
copy holds otherwise than the engine (found 2026-12-14: given the AIs' own
moves, the engine's neck hardly left the stance and its wrists stopped short
of their aims, where the copy's reached them).

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\hold_check.py [--joints 2,3,6] [--by 0.3]

Each script holds the stance 0.3 s, aims one joint `--by` radians up its turn
(then as far down, a second script) for 1.2 s, and holds the stance again
0.5 s; the trunk's and legs' joints are aimed half as far, so the fighter
stays up. The engine's left fighter plays it (`print_replay`, the other
fighter 0.9 body heights off), and the copy's first fighter in the pair
(`replay_ai.PairPlayer`, the pair's physics). Read-only.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay import COL, COLUMNS, HINGES, engine_actions, stance_and_ranges  # noqa: E402
from replay_ai import PairPlayer, engine_play, test_binary  # noqa: E402

HALF_AS_FAR = [0, 1, 7, 8, 9, 13, 14, 15]  # the trunk's and the legs'
STANCE, HOLD, BACK = 0.3, 1.2, 0.5


def hold_actions(folder: Path, joint: int, by: float) -> np.ndarray:
    """The engine's 20 numbers an action, 30 a second, for one hold."""
    stance, ranges = stance_and_ranges(folder)
    low, high = ranges[joint]
    aimed = stance.copy()
    aimed[joint] = np.clip(2.0 * (by - low) / (high - low) - 1.0, -1.0, 1.0)
    rows = ([stance] * int(round(STANCE * 30)) + [aimed] * int(round(HOLD * 30))
            + [stance] * int(round(BACK * 30)))
    return engine_actions(np.stack(rows))


def settle(rows: np.ndarray, joint: int, by: float) -> tuple[float, float, float]:
    """Where the joint settled over the hold's last 0.3 s, measured from where
    it stood before the hold; its farthest past that on the way, as a share
    of the move; and how soon it got two thirds of the way (ms)."""
    t, turn = rows[:, COL["time"]], rows[:, COL[f"turn{joint}"]]
    before = turn[(t > STANCE - 0.1) & (t <= STANCE)].mean()
    end = STANCE + HOLD
    settled = turn[(t > end - 0.3) & (t <= end)].mean() - before
    moving = turn[(t > STANCE) & (t <= end)] - before
    sign = 1.0 if settled >= 0 else -1.0
    past = max(0.0, float(np.max(sign * moving)) - abs(settled)) / max(abs(settled), 1e-6)
    reached = np.flatnonzero(sign * moving >= 2.0 / 3.0 * abs(settled))
    when = 1000.0 * (t[(t > STANCE) & (t <= end)][reached[0]] - STANCE) if len(reached) else float("nan")
    return float(settled), past, when


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--out", type=Path, default=Path("output/mujoco/holds"))
    parser.add_argument("--joints", default=",".join(str(j) for j in range(16)))
    parser.add_argument("--by", type=float, default=0.3)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    joints = [int(j) for j in args.joints.split(",")]
    holds = []
    for j in joints:
        by = args.by / 2.0 if j in HALF_AS_FAR else args.by
        for sign in (1.0, -1.0):
            holds.append((j, sign * by, hold_actions(args.folder, j, sign * by)))
    binary = test_binary()

    def run(item):
        j, by, full = item
        name = f"hold{j}_{'up' if by > 0 else 'down'}"
        return engine_play(binary, full, (args.out / f"{name}.csv").resolve(), (args.out / f"{name}_engine.csv").resolve())

    with ThreadPoolExecutor(args.jobs) as pool:
        engines = list(pool.map(run, holds))
    player = PairPlayer(args.folder)
    lines = [f"Each joint aimed off the stance and held {HOLD} s: where it settled from where it stood (rad), "
             "its swing past that (share of the move), and when it got two thirds of the way (ms); engine | copy"]
    for (j, by, full), e in zip(holds, engines):
        c = player.play(full)
        np.savetxt(args.out / f"hold{j}_{'up' if by > 0 else 'down'}_copy.csv", c, delimiter=",", fmt="%.6f",
                   header=",".join(COLUMNS), comments="")
        es, ep, ew = settle(e, j, by)
        cs, cp, cw = settle(c, j, by)
        lines.append(f"  {HINGES[j]:13s} aimed {by:+.2f}: engine {es:+.3f}, past {ep:4.0%}, {ew:4.0f} ms | "
                     f"copy {cs:+.3f}, past {cp:4.0%}, {cw:4.0f} ms | engine/copy {es / cs if abs(cs) > 1e-6 else float('nan'):.2f}"
                     f"{'   engine fell' if e[:, COL['down']].max() else ''}{'   copy fell' if c[:, COL['down']].max() else ''}")
    print("\n".join(lines))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
