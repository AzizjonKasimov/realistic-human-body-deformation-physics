"""Checks the MuJoCo copy of the fighter against the engine's read-out, and
that it stands with its muscles aimed at the stance.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\check_model.py [--folder output/mujoco] [--seconds 3]

Prints: what the copy's AI would see standing beside what the engine's saw
(`skeleton.json`'s observation), number by number where they differ; that
each joint's turn moves with its coordinate one for one; how near the copy's
muscles are to shaking it (`shakes`), with the joints that would; then the
copy held in the stance for `--seconds`: its hips' height, its leans, its
feet's slide, and how hard its muscles work, every half second.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fighter_env import ACT, BODY_PARTS, FIGHT, JOINTS, STEPS_PER_ACTION, Fighter  # noqa: E402

NAMES = (
    ["hips height", "hips fwd", "hips up", "pelvis lean", "chest lean"]
    + [f"turn {i}" for i in range(16)] + [f"speed {i}" for i in range(16)]
    + ["lead foot x", "lead foot y", "lead fist x", "lead fist y", "rear foot x", "rear foot y", "rear fist x", "rear fist y"]
    + [f"trunk {i}" for i in range(6)] + ["stand", "advance", "retreat", "jab", "cross", "age", "other", "jaw x", "jaw y"]
)


# Over this, muscles at their strength flip their pieces' speed from one step to
# the next and the copy shakes itself (`shakes`): measured so at 3.2 and more
# (the back of the copies before 2026-12-20, the neck's 6.1), and not at 1.7.
SHAKES_OVER = 2.0


def shakes(f: Fighter) -> list[tuple[float, list[str]]]:
    """How near the copy `f`, as it stands, is to its muscles shaking it: for
    each way its joints can move together, the worst first, half the physics
    step times the muscles' damping over the turning mass they meet, and the
    joints that move most in it. MuJoCo damps a muscle within a step only
    while it pulls under its strength; at its strength it pulls in full all
    step long, and over 1 that can turn a piece's speed about, so that the
    next step asks for as much the other way. A little turning mass of the
    joint's own (`build_model.BACK_ARMATURE`, `NECK_ARMATURE`,
    `WRIST_ARMATURE`) brings it under."""
    m, d = f.model, f.data
    mass = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, mass)
    turns = np.zeros((JOINTS, m.nv))
    for j in range(JOINTS):
        turns[j, f.long[j].vadr if j in f.long else f.vadr[j]] = 1.0
    damping = -(m.actuator_biasprm[f.servo, 2] + m.actuator_biasprm[f.speed_act, 2])
    eased = np.linalg.inv(mass + m.opt.timestep * np.diag(m.dof_damping))
    root = np.sqrt(damping)[:, None]
    size, ways = np.linalg.eigh(0.5 * m.opt.timestep * root * (turns @ eased @ turns.T) * root.T)
    names = f.meta["hinge_names"]
    return [(float(size[k]), [names[j] for j in np.argsort(-np.abs(ways[:, k]))[:2]]) for k in np.argsort(-size)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--skeleton", type=Path,
                        help="the engine's fighter as `print_skeleton` writes it now, for where each part of the body the "
                             "other fighter's AI sees stands (fighter_env.BODY_PARTS): a copy built before 2026-12-21 "
                             "does not hold it (default: the copy's own skeleton.json)")
    args = parser.parse_args()

    f = Fighter(args.folder)
    f.reset_stance()
    seen = f.observation(None, 0, 0.0, np.zeros(ACT, dtype=np.float32))[:FIGHT]
    engine = np.array(f.meta["observation"], dtype=np.float32)
    diff = np.abs(seen - engine)
    print(f"Standing, the copy's inputs against the engine's: largest difference {diff.max():.2e} ({NAMES[int(diff.argmax())]})")
    for i in np.argsort(-diff)[:5]:
        if diff[i] > 1e-4:
            print(f"  {NAMES[i]:>12}: copy {seen[i]:+.5f}, engine {engine[i]:+.5f}")

    # Where each part of its body stands from its hips, as the other's AI sees it.
    skeleton = json.loads((args.skeleton or args.folder / "skeleton.json").read_text(encoding="utf-8"))
    if "body_places" in skeleton:
        if skeleton["body_parts"] != BODY_PARTS:
            raise SystemExit("the engine and the practice show the other's body in another order (one_ai::BODY_PARTS)")
        places = (f.places(f.parts) - f.own(f.pelvis[1])).reshape(-1)
        off = np.abs(places - np.array(skeleton["body_places"])).reshape(-1, 2).max(axis=1)
        print(f"Its body's parts, as the other's AI sees them, against the engine's: at most {off.max() * f.H * 1000:.2f} mm "
              f"off ({BODY_PARTS[int(off.argmax())]})")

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

    f.reset_stance()
    worst = shakes(f)[:3]
    print("How near its muscles are to shaking it: " + ", ".join(f"{size:.1f} ({' and '.join(moved)})" for size, moved in worst)
          + (f"; OVER {SHAKES_OVER:g}: give those joints turning mass (build_model.py)" if worst[0][0] > SHAKES_OVER
             else f"; under {SHAKES_OVER:g}, it does not"))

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
