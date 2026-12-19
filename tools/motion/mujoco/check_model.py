"""Checks the MuJoCo copy of the fighter against the engine's read-out, and
that it stands with its muscles aimed at the stance.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\check_model.py [--folder output/mujoco] [--seconds 3]

Prints: what the copy's AI would see standing beside what the engine's saw
(`skeleton.json`'s observation), number by number where they differ; that
each joint's turn moves with its coordinate one for one; then the copy held
in the stance for `--seconds`: its hips' height, its leans, its feet's slide,
and how hard its muscles work, every half second.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fighter_env import FIGHT, JOINTS, STEPS_PER_ACTION, Fighter  # noqa: E402

NAMES = (
    ["hips height", "hips fwd", "hips up", "pelvis lean", "chest lean"]
    + [f"turn {i}" for i in range(16)] + [f"speed {i}" for i in range(16)]
    + ["lead foot x", "lead foot y", "lead fist x", "lead fist y", "rear foot x", "rear foot y", "rear fist x", "rear fist y"]
    + [f"trunk {i}" for i in range(6)] + ["stand", "advance", "retreat", "jab", "cross", "age", "other", "jaw x", "jaw y"]
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()

    f = Fighter(args.folder)
    f.reset_stance()
    seen = f.observation(None, 0, 0.0, np.zeros(20, dtype=np.float32))[:FIGHT]
    engine = np.array(f.meta["observation"], dtype=np.float32)
    diff = np.abs(seen - engine)
    print(f"Standing, the copy's inputs against the engine's: largest difference {diff.max():.2e} ({NAMES[int(diff.argmax())]})")
    for i in np.argsort(-diff)[:5]:
        if diff[i] > 1e-4:
            print(f"  {NAMES[i]:>12}: copy {seen[i]:+.5f}, engine {engine[i]:+.5f}")

    # Each joint's turn against its coordinate.
    worst = 0.0
    for j in range(JOINTS):
        f.reset_stance()
        if j in f.long:
            # A long muscle turns by its joints, each by its share.
            f.data.qpos[f.long[j].qadr] += 0.1 * f.long[j].share
        else:
            f.data.qpos[f.qadr[j]] += 0.1
        mujoco.mj_kinematics(f.model, f.data)
        worst = max(worst, abs(f.turns()[j] - (f.turn_now[j] + 0.1)))
    print(f"A joint's coordinate moved 0.1 rad moves its turn by 0.1 within {worst:.1e} rad")

    # Held in the stance.
    f.reset_stance()
    m, d = f.model, f.data
    feet0 = [f.own(s)[0] for s in f.feet]
    steps = int(round(args.seconds * 30))
    print("Held in the stance (aims at the stance's):")
    print("   time  hips  pelvis  chest  lead foot slid  rear  effort")
    for action in range(steps + 1):
        if action % 15 == 0:
            hips = f.own(f.pelvis[1])[1]
            pelvis, chest = f.leans()
            slid = [(f.own(s)[0] - x0) * f.H * 100 for s, x0 in zip(f.feet, feet0)]
            print(f"  {action / 30:5.2f}  {hips:.3f}  {pelvis:+.3f}  {chest:+.3f}   {slid[0]:+6.2f} cm  {slid[1]:+6.2f} cm  {f.effort():.3f}")
        mujoco.mj_step(m, d, nstep=STEPS_PER_ACTION)
    print("turns at the end:", np.round(f.turns(), 3))
    print("turns as built:  ", np.round(f.turn_now, 3))


if __name__ == "__main__":
    main()
