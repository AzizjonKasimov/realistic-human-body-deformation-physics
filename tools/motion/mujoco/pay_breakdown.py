"""Where an AI's pay comes from in the MuJoCo practice: its own moves (the
mean of what it would try, no trial noise) played in several copies, each
pay part averaged over the moments a punch is under way and over the
others, with the punches thrown, landed and met by the guard, and the
falls. Practice teaches whatever pays more, so a punch worth less a moment
than standing still is a punch practice will take away (found by hand on
2026-12-13: the copied punches paid 0.62 a moment against 0.71 standing).

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\pay_breakdown.py output\\mujoco\\runs\\copied2\\policy.pt [--copies 16] [--actions 600]

Read-only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fighter_env import Practice  # noqa: E402

PARTS = ["pay", "task", "proper", "effort", "guard", "jump", "shaping"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--copies", type=int, default=16)
    parser.add_argument("--actions", type=int, default=600)
    parser.add_argument("--no-vary", action="store_true", help="every copy's body as built, no pushes")
    parser.add_argument("--gaps", default=None, help="the partner's preferred gaps instead, as LOW,HIGH body heights")
    args = parser.parse_args()
    if args.gaps:
        import fighter_env

        fighter_env.PARTNER_GAPS = tuple(float(v) for v in args.gaps.split(","))
    import torch
    from fighter_env import EFFORT_COST, GUARD_COST, AIM_JUMP_COST
    from ppo import OBS, Actor, Normaliser, engine_action, load_actor, stance_action

    saved = torch.load(args.policy, map_location="cpu", weights_only=False)
    actor, norm = Actor(stance_action(args.folder)), Normaliser(OBS)
    load_actor(actor, saved["actor"])
    norm.load_state_dict(saved["norm"])
    sums = {kind: {part: 0.0 for part in PARTS} for kind in ("punching", "not punching")}
    counts = {"punching": 0, "not punching": 0}
    punched = landed = guard_hits = falls = 0
    landing_speeds, guard_speeds = [], []
    copies = [Practice(args.folder, 1000 + k, vary=not args.no_vary, punches=True) for k in range(args.copies)]
    obs = np.stack([p.reset() for p in copies])
    for _ in range(args.actions):
        with torch.no_grad():
            mean = torch.tanh(actor(norm(torch.as_tensor(obs, dtype=torch.float32))))
            actions = engine_action(mean).numpy()
        for k, p in enumerate(copies):
            kind = "punching" if p.punch is not None else "not punching"
            o, pay, fell, out, info = p.step(actions[k])
            parts = {"pay": pay, "task": info["task"], "proper": info["proper"],
                     "effort": -EFFORT_COST * info["effort"], "guard": -GUARD_COST * info["guard"],
                     "jump": -AIM_JUMP_COST * info["jump"], "shaping": info["shaping"]}
            for part in PARTS:
                sums[kind][part] += parts[part]
            counts[kind] += 1
            punched += int(info["punched"])
            if info["landed"]:
                landed += 1
                landing_speeds.append(info["landing_speed"])
            if info["guard_hit"]:
                guard_hits += 1
                guard_speeds.append(info["guard_hit_speed"])
            if fell or out:
                falls += int(fell)
                o = p.reset()
            obs[k] = o
    minutes = args.copies * args.actions / 30.0 / 60.0
    print(f"{args.policy}: {args.copies} copies x {args.actions} actions ({minutes:.1f} fighter-minutes)")
    print(f"  punches {punched}, landed on the head {landed}"
          + (f" at {np.mean(landing_speeds):.1f} m/s" if landing_speeds else "")
          + f", into the guard {guard_hits}" + (f" at {np.mean(guard_speeds):.1f} m/s" if guard_speeds else "")
          + f"; falls {falls} ({falls / minutes:.1f} a fighter-minute)")
    # The shaping is paid as a key comes and taken back as its punch ends
    # (`PUNCH_SHAPE`), so it moves pay between the two kinds of moment
    # without changing what a whole try earns: each kind's pay without it
    # is the one to compare.
    for kind in ("not punching", "punching"):
        n = max(counts[kind], 1)
        print(f"  {kind:12s} ({counts[kind] / max(sum(counts.values()), 1):4.0%} of moments): "
              f"pay without the shaping {(sums[kind]['pay'] - sums[kind]['shaping']) / n:+.3f}; "
              + ", ".join(f"{part} {sums[kind][part] / n:+.3f}" for part in PARTS))


if __name__ == "__main__":
    main()
