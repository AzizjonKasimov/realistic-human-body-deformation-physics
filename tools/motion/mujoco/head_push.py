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

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\head_push.py [--folder output\\mujoco_muscles] [--impulse 16] [--front 9.9 --below 7.7]

The engine's test lands its blow where its standing fighter's jaw is (its
first line says how far in front of the head's middle and below it): its
head, held by no AI, tips over as it stands, so set `--front` and `--below`
to the engine's to set the two side by side. Both print what a free head
would do with the same blow, and each turning and throw is best read as a
share of that.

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
    parser.add_argument("--front", type=float, default=9.1, help="cm in front of the head's centre of mass the blow lands")
    parser.add_argument("--below", type=float, default=4.7, help="cm below the head's centre of mass the blow lands")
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
    at = d.xipos[head] + np.array([-back * args.front / 100.0, 0.0, -args.below / 100.0])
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
    other.pushing.append((struck.head_body, 1, at, way, args.impulse, 0))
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
    print(f"{args.impulse:.1f} N s at the jaw of the copy's fighter ({args.folder}), {args.front:.1f} cm in front of "
          f"the head's centre and {args.below:.1f} cm below it; head {masses[0]:.2f} kg, "
          f"neck {masses[1]:.2f} kg, chest {masses[2]:.2f} kg")
    # A free head given the same half sine: it goes the blow over its mass,
    # turns the blow's lever over its turning mass, and is pushed hardest at
    # the sine's top, pi / 2 times the blow over its time.
    turning_mass = m.body_inertia[head][1]
    free_speed = args.impulse / masses[0]
    free_turn = args.impulse * args.below / 100.0 / turning_mass
    top = np.pi / 2.0 / pe.BLOW_SECONDS
    print(f"  a free head would go {free_speed:.2f} m/s and turn {free_turn:.1f} rad/s, the hardest throw "
          f"{free_speed * top / 9.80665:.0f} g and turning {free_turn * top:.0f} rad/s² (turning mass {turning_mass:.5f} kg m²)")
    print("  the head's turning, physics step by step (rad/s): " + " ".join(f"{spin:+.1f}" for spin in spins[:8]))
    print("  the head's speed back (m/s): " + " ".join(f"{speed * back:+.2f}" for speed in speeds[:8, 0, 0]))
    print(f"  turning within a blow {within:.1f} rad/s (a knockout at {pe.KNOCKOUT_TURN:.0f}); hardest turning "
          f"{spun:.0f} rad/s² and {np.max(np.abs(spins)):.1f} rad/s; hardest throw {throw:.0f} g")
    print(f"  of a free head's: turning within a blow {within / free_turn:.0%}, hardest turning "
          f"{spun / (free_turn * top):.0%} and {np.max(np.abs(spins)) / free_turn:.0%}, "
          f"hardest throw {throw / (free_speed * top / 9.80665):.0%}, head's top speed back "
          f"{np.max(speeds[:8, 0, 0] * back) / free_speed:.0%}")
    print(f"  after {(at_17 + 1) * h * 1000:.0f} ms the blow's momentum back: head {momentum[0]:+.2f} N s, "
          f"neck {momentum[1]:+.2f}, chest {momentum[2]:+.2f}")


if __name__ == "__main__":
    main()
