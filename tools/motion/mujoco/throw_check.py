"""An AI's punches thrown in the MuJoCo pair practice as the engine's
check-up throws them (`print_ai_diagnosis`, `tests/diagnosis.rs::throw`):
the first fighter, moved by the AI, given the jab's or the cross's key at a
second fighter standing still, moved by the same AI with no keys, from 0.52,
0.58 and 0.64 body heights apart; for each, whether the punch landed on the
head, how fast and how soon after the key, or how far short of the jaw and
how far above or below it the fist passed at its nearest. Set beside the
engine's check-up of the same AI to see whether a punch lands in the copy
as it does in the engine.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\throw_check.py output\\mujoco\\runs\\RUN\\policy.pt

Read-only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pair_env  # noqa: E402
from pair_env import CROSS_KEY, IDLE, JAB_KEY, PairPractice  # noqa: E402

SPACINGS = (0.52, 0.58, 0.64)
# Stood still this long before the key, and watched this long after it (s).
SETTLE, WATCH = 0.5, 0.7


def throw(act, folder: Path, spacing: float, key: int) -> str:
    pair_env.START_SPACINGS = (spacing,)
    p = PairPractice(folder, 0, vary=False)
    obs = p.reset()
    for s in p.sides:
        s.player = IDLE
    s0, s1 = p.sides
    hand = 0 if key == JAB_KEY else 1
    for _ in range(int(round(SETTLE * 30))):
        obs, *_ = p.step(act(obs))
    s0.keys.append(key)
    obs, *_ = p.step(act(obs))
    nearest = (9.0, 0.0, 0.0, 0.0, 0.0)
    for _ in range(int(round(WATCH * 30))):
        obs, pay, fell, out, info = p.step(act(obs))
        punch = s0.punch
        if punch is not None and punch.landed_after is not None:
            # The punch's age counts from the action after its key.
            return f"landed at {punch.landed_speed:.1f} m/s, within {1000 * (punch.landed_after + 1 / 30):.0f} ms of the key"
        k, j = p.data.site_xpos[s0.knuckles[hand]], p.data.site_xpos[s1.jaw_site]
        short, above = (j[0] - k[0]), (k[2] - j[2])
        if np.hypot(short, above) < nearest[0]:
            nearest = (float(np.hypot(short, above)), float(short), float(above), float(k[2]), float(j[2]))
        if fell.any():
            return "a fighter fell"
    _, short, above, fist, jaw = nearest
    return (f"missed, its fist passing {100 * short:.0f} cm short of and {100 * abs(above):.0f} cm "
            f"{'above' if above >= 0 else 'below'} the jaw at its nearest (the fist {100 * fist:.0f} cm over the floor, "
            f"the jaw {100 * jaw:.0f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    args = parser.parse_args()
    import torch
    from ppo import OBS, Actor, Normaliser, engine_action, load_actor, stance_action

    saved = torch.load(args.policy, map_location="cpu", weights_only=False)
    actor, norm = Actor(stance_action(args.folder)), Normaliser(OBS)
    load_actor(actor, saved["actor"])
    norm.load_state_dict(saved["norm"])

    def act(obs):
        with torch.no_grad():
            return engine_action(torch.tanh(actor(norm(torch.as_tensor(obs, dtype=torch.float32))))).numpy()

    print(f"{args.policy}: each punch thrown at the other fighter standing still")
    for name, key in (("jab", JAB_KEY), ("cross", CROSS_KEY)):
        for spacing in SPACINGS:
            print(f"   {name} from {spacing:.2f} body heights: {throw(act, args.folder, spacing, key)}")


if __name__ == "__main__":
    main()
