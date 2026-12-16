"""A known blow on a standing fighter's head in the MuJoCo copy, with no
fist, as the engine's `print_head_impulse` and `print_head_momentum` give it
(`src/simulation/ai_fighters/tests/hits.rs`): IMPULSE newton seconds (16 if
not: what an Olympic boxer's straight punch, 9.1 m/s with 2.9 kg behind it,
gives a free head, Walilko, Viano and Bir 2005), passed as the copy passes a
landed punch's blow (`PairPractice._push_blows`: a half sine over
`BLOW_SECONDS`), at the front of the face 9.1 cm in front of the head's
centre of mass and 4.7 cm below it, as the engine's blow lands on its AI's
fighter, straight back. It prints the head's turning physics step by step,
the most it changed within a blow's 17 ms as a knockout reads it
(`pair_env.blow_turn`), the hardest turning and throw, and how much of the
blow the head, the neck and the chest hold 17 ms on, to set beside the
engine's for the same blow: practice pays for the damage a landing does, so
the copy's head must answer a blow as the engine's does.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\head_push.py [--folder output\\mujoco_muscles] [--impulse 16]

Read-only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco_muscles"))
    parser.add_argument("--impulse", type=float, default=16.0)
    parser.add_argument("--settle", type=int, default=30, help="actions the fighters stand still first")
    args = parser.parse_args()

    import mujoco

    import fighter_env as fe
    import pair_env as pe

    world = pe.PairPractice(args.folder, 11, vary=False, pay="rock")
    world.reset()
    still = np.zeros((2, fe.ACT), dtype=np.float32)
    for _ in range(args.settle):
        world.step(still)
    m, d = world.model, world.data
    struck, other = world.sides[1], world.sides[0]
    rig = struck.f.meta["rig"]
    body_of = lambda bone: int(m.site_bodyid[struck.f.site(bone, "a")])  # noqa: E731
    head, neck, chest = struck.head_body, body_of(rig["cervical"]), body_of(rig["thoracic"])
    # Back: away from the other fighter, along the floor.
    back = np.sign(d.xipos[head][0] - d.xipos[other.head_body][0])
    way = np.array([back, 0.0, 0.0])
    at = d.xipos[head] + np.array([-back * 0.091, 0.0, -0.047])
    h = m.opt.timestep
    # Every physics step from the blow on: each body's centre of mass (lagging a
    # step, as MuJoCo leaves them), from which their speeds follow.
    seen: list[np.ndarray] = []
    step = mujoco.mj_step

    def watched(model, data):
        step(model, data)
        seen.append(data.xipos[[head, neck, chest]].copy())

    pe.mujoco.mj_step = watched
    first_spin = len(struck.spins)
    # The blow, given as a landed punch's is, from the other fighter's hand,
    # which takes it back.
    other.pushing.append((struck, 1, at, way, args.impulse, 0))
    world.step(still)
    world.step(still)
    pe.mujoco.mj_step = step
    spins = struck.spins[first_spin:]
    places = np.array(seen)
    speeds = np.diff(places, axis=0) / h
    masses = m.body_mass[[head, neck, chest]]
    at_17 = min(4, len(speeds) - 1)
    # The fighter stood still: each body's momentum back is the blow's.
    momentum = masses * speeds[at_17][:, 0] * back
    throw = np.max(np.linalg.norm(np.diff(speeds[:, 0, :], axis=0), axis=1)) / h / 9.80665
    spun = np.max(np.abs(np.diff(spins))) / h
    within = pe.blow_turn(spins, 0) if len(spins) >= pe.BLOW_SPAN else max(spins) - min(spins)
    print(f"{args.impulse:.1f} N s at the jaw of the copy's fighter ({args.folder}); head {masses[0]:.2f} kg, "
          f"neck {masses[1]:.2f} kg, chest {masses[2]:.2f} kg")
    print("  the head's turning, physics step by step (rad/s): " + " ".join(f"{spin:+.1f}" for spin in spins[:8]))
    print("  the head's speed back (m/s): " + " ".join(f"{speed * back:+.2f}" for speed in speeds[:8, 0, 0]))
    print(f"  turning within a blow {within:.1f} rad/s (a knockout at {pe.KNOCKOUT_TURN:.0f}); hardest turning "
          f"{spun:.0f} rad/s² and {np.max(np.abs(spins)):.1f} rad/s; hardest throw {throw:.0f} g")
    print(f"  after {(at_17 + 1) * h * 1000:.0f} ms the blow's momentum back: head {momentum[0]:+.2f} N s, "
          f"neck {momentum[1]:+.2f}, chest {momentum[2]:+.2f}")


if __name__ == "__main__":
    main()
