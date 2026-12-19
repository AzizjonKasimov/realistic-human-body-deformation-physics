"""How AIs stand in the copies they practised on, side by side: how upright,
which joints hang on their stops, and how hard their muscles work.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\stance_check.py RUN1\\policy.pt RUN2\\policy.pt [--folder COPY] [--seconds 6]

Practice moves a stance a little at a time where nobody looks: from stepped17
to spine4 each run stood its AI's chest further back than the one before (25
degrees forward, then 18, 13, 7, -6, -13 and -30), hanging on the stops of
the rear hip and ankle, until the engine's fighters tipped over (2026-12-20).
So look at this after each practice, beside the AI it began from.

Each AI stands `--seconds` with no key, 0.9 body heights from the other, the
bodies as built, and its last half is read: the leans of the hips, the chest
and the face from upright (forward positive, the face's from looking level),
the bends of the back, neck and head (forward negative), where its feet and
its centre of mass are from its hips, in hundredths of its height, its
muscles' effort (`Fighter.effort`), and the joints of the trunk, neck and
legs past nine tenths of the way to their stops (`pair_env.ENDS`). Read-only.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

APART = 0.9  # body heights: out of each other's reach


def stands(job) -> str:
    """The line of numbers for the AI at `policy` in the copy at `folder`."""
    policy, folder, seconds = job
    import fighter_env as fe
    from pair_env import PairPractice
    from replay_ai import load_act, reset_at

    import torch

    folder = Path(folder or torch.load(policy, map_location="cpu", weights_only=False)["model_folder"])
    act, pair = load_act(Path(policy), folder), PairPractice(folder, 0, vary=False)
    obs = reset_at(pair, APART)
    f = pair.sides[0].f
    actions, rows, fell = int(round(seconds * 30)), [], ""
    names = f.meta["hinge_names"]
    low, high = f.ranges.T
    for k in range(actions):
        obs, _pay, down, _out, _info = pair.step(act(obs))
        if down.any():
            fell = f"; fell at {(k + 1) / 30:.1f} s"
            break
        if k < actions // 2:
            continue
        hips = f.own(f.pelvis[1])
        centre = pair.data.subtree_com[pair.model.body_rootid[pair.model.site_bodyid[f.pelvis[1]]]]
        face = f.lean_up(f.own(f.skull[0]), f.own(f.skull[1])) - fe.EYES_LEVEL
        rows.append([*f.leans(), face, *f.turns(), *(f.own(s)[0] - hips[0] for s in f.feet),
                     centre[0] * f.facing / f.H - hips[0], f.effort()])
    label = f"{Path(policy).parent.name:14s}"
    if not rows:
        return f"{label} never stood{fell}"
    r = np.mean(rows, axis=0)
    turns, (feet_lead, feet_rear, middle, effort) = r[3:19], r[19:]
    at = (turns - (low + high) / 2) / ((high - low) / 2)
    stopped = [f"{names[j]} {at[j]:+.0%}" for j in fe.ENDS_PLACES if abs(at[j]) > fe.SOFT_RANGE]
    d = np.degrees(r[:7])
    return (f"{label} hips {d[0]:+4.0f} chest {d[1]:+4.0f} face {d[2]:+4.0f} | back {d[3]:+4.0f} {d[4]:+4.0f} "
            f"neck {d[5]:+4.0f} head {d[6]:+4.0f} | feet {100 * feet_lead:+3.0f} {100 * feet_rear:+3.0f} "
            f"centre {100 * middle:+5.1f} | effort {effort:.4f} | on its stops: {', '.join(stopped) or 'none'}{fell}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", type=Path, nargs="+")
    parser.add_argument("--folder", type=Path, default=None, help="the copy they all stand in (default: each one's own)")
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    with ProcessPoolExecutor(min(args.jobs, len(args.policies))) as pool:
        for line in pool.map(stands, [(p, args.folder, args.seconds) for p in args.policies]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
