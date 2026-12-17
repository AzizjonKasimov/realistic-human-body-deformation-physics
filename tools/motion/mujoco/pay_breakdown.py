"""What a punch is worth to an AI in the MuJoCo pair practice, by the pay's
own parts: its own moves played in several pairs of copies
(`pair_env.PairPractice`, both fighters moved by it), and each punch
followed from its key to the next key (at most 1.5 s), its pay parts summed
and set against as many of the fighter's moments with no punch under way.
Practice keeps what pays more than standing in the guard; a punch worth less
than those moments is a punch practice will take away. The shaping
(`PUNCH_SHAPE`) is left out: paid as a key comes and taken back as the
punch ends, it moves pay between moments and changes no try's total.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\pay_breakdown.py RUN\\policy_5.pt RUN\\policy_20.pt [--noisy] [--pairs 8] [--actions 900] [--pay damage]

`--fixed-weight` puts a boxer's fixed weight behind every punch, as before
2026-12-16 (`ppo.py --fixed-weight`), where otherwise the weight is what the
arm carries along the punch (`pair_env.ARM_WEIGHT`); each report gives the
weight behind its landings.

`--pay` weighs the punches by the pay they practised under (`ppo.py
--pay`): `damage` (the default) by how much each landing turned the struck
head, which it also reports as a knockout measures it, `rock` and `hard` as
`ppo.py`'s, `speed` by the old pay; the pairs move the same either way.

The punches that landed are also set out by how fast the fist landed, with
how far the puncher's hips went forward over the punch and how often it fell
before the next key (a fall ends a try, which costs far more than one
punch's pay: practice learns most from what falls), so that what practice
pays a harder punch, against a softer one, shows part by part.

`--noisy` plays the AI with training's own trial noise (its spread, twice as
wide on the punching arm and the trunk while a punch is under way, held
through the punch, as `ppo.py --held-arm-noise --punch-boost 2`), the AI
training actually sees. Found with it (2026-12-14): run pair20c's punches
were worth +0.37 each at 5 minutes and -0.86 at 20 (+0.80 and +0.30 with
the noise), so practice was not paying for the punches it wore away.

Read-only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PARTS = ["pay", "still", "paid", "proper", "effort", "guard", "unasked", "jump"]
# A punch followed this many actions at most.
FOLLOWED = 45
# The punches that landed, set out by the fist's speed as it landed (m/s).
SPEED_BINS = [0.0, 3.5, 4.5, 5.5, 6.5, 99.0]


def parts_of(pay: float, info: dict) -> dict:
    """An action's pay and its parts, the shaping left out: standing still
    (`still`), a punch's landing and coming back (`paid`), the proper punch,
    the muscles' work, a hand off its guard, an arm straightened unasked and
    the aims' jump, each with its price."""
    import fighter_env as fe

    return {"pay": pay - info["shaping"], "still": info["task"] - info["paid"], "paid": info["paid"],
            "proper": info["proper"], "effort": -fe.EFFORT_COST * info["effort"], "guard": -fe.GUARD_COST * info["guard"],
            "unasked": -fe.UNASKED_PUNCH_COST * info["unasked"], "jump": -fe.AIM_JUMP_COST * info["jump"]}


def ledger(policy: Path, folder: Path, pairs: int, actions: int, noisy: bool, paid_by: str = "damage") -> None:
    import torch
    import pair_env as pe
    from pair_env import PairPractice
    from ppo import (AGE_SEEN, CROSS_SEEN, JAB_SEEN, OBS, OUTS, Actor, Normaliser, engine_action, load_actor,
                     punch_log_std, stance_action)

    saved = torch.load(policy, map_location="cpu", weights_only=False)
    actor, norm = Actor(stance_action(folder)), Normaliser(OBS)
    load_actor(actor, saved["actor"])
    norm.load_state_dict(saved["norm"])
    arms = torch.zeros(OUTS, dtype=torch.bool)
    arms[[4, 5, 6, 10, 11, 12, 16, 17]] = True
    worlds = [PairPractice(folder, 5000 + k, pay=paid_by) for k in range(pairs)]
    obs = np.concatenate([w.reset() for w in worlds])
    torch.manual_seed(0)
    held = torch.zeros(len(obs), OUTS)
    was_punching = torch.zeros(len(obs), dtype=torch.bool)
    age_before = torch.zeros(len(obs))
    following = [[None, None] for _ in worlds]
    done, quiet, quiet_n, falls, turns = [], dict.fromkeys(PARTS, 0.0), 0, 0, []
    for _ in range(actions):
        with torch.no_grad():
            seen = torch.as_tensor(obs, dtype=torch.float32)
            mean = actor(norm(seen))
            if noisy:
                eps = torch.randn_like(mean)
                punching = (seen[:, JAB_SEEN] > 0.5) | (seen[:, CROSS_SEEN] > 0.5)
                same = punching & was_punching & (seen[:, AGE_SEEN] > age_before)
                eps = torch.where(same[:, None] & arms, held, eps)
                held, was_punching, age_before = eps, punching, seen[:, AGE_SEEN].clone()
                mean = mean + punch_log_std(actor.log_std, seen, 2.0).exp() * eps
            acts = engine_action(torch.tanh(mean)).numpy()
        for w, world in enumerate(worlds):
            punching = [s.punch is not None for s in world.sides]
            o, pay, fell, out, info = world.step(acts[2 * w:2 * w + 2])
            falls += int(fell.sum())
            for i in range(2):
                parts = parts_of(float(pay[i]), info[i])
                led = following[w][i]
                if led is not None:
                    for k in PARTS:
                        led["sum"][k] += parts[k]
                    led["n"] += 1
                    led["landed"] = led["landed"] or info[i]["landed"] > 0
                    if info[i]["landed"]:
                        led["speed"] = info[i]["landing_speed"]
                        led["weight"] = info[i]["landing_weight"]
                        led["turn"] = info[i]["head_turn"]
                    # The hips' way forward over the punch (the action's speed in m/s), and a fall.
                    led["moved"] += info[i]["speed"] / 30.0
                    led["fell"] = led["fell"] or bool(fell[i])
                if info[i]["landed"] and paid_by != "speed":
                    turns.append(info[i]["head_turn"])
                elif not punching[i]:
                    for k in PARTS:
                        quiet[k] += parts[k]
                    quiet_n += 1
                if led is not None and (fell[i] or out[i] or info[i]["punched"] or led["n"] >= FOLLOWED):
                    done.append(led)
                    following[w][i] = None
                if info[i]["punched"] and not (fell[i] or out[i]):
                    punch = world.sides[i].punch
                    following[w][i] = {"sum": dict.fromkeys(PARTS, 0.0), "n": 0, "landed": False, "speed": 0.0,
                                       "moved": 0.0, "fell": False, "weight": 0.0, "turn": 0.0,
                                       "hand": punch.hand if punch is not None else None}
            if fell.any() or out.any():
                o = world.reset()
                for i in range(2):
                    if following[w][i] is not None:
                        done.append(following[w][i])
                        following[w][i] = None
            obs[2 * w:2 * w + 2] = o
    minutes = 2 * pairs * actions / 30.0 / 60.0
    q = {k: quiet[k] / max(quiet_n, 1) for k in PARTS}
    landed = [d for d in done if d["landed"]]
    speeds = [d["speed"] for d in landed]
    print(f"{policy}{' (with training noise)' if noisy else ''}: {minutes:.1f} fighter-minutes, {len(done)} punches, "
          f"{len(landed) / max(len(done), 1):.0%} landed" + (f" at {np.mean(speeds):.1f} m/s" if speeds else "")
          + f", {falls / minutes:.1f} falls a fighter-minute")
    if landed:
        # The weight behind the fists that landed (`pair_env.ARM_WEIGHT`), as the engine's quick
        # check reports its AI's (`kg behind the fist`).
        by_hand = [[d["weight"] for d in landed if d["hand"] == hand] for hand in (0, 1)]
        weights = [d["weight"] for d in landed]
        print(f"   {np.mean(weights):.2f} kg behind the fist on landing (10/50/90%: "
              + "/".join(f"{x:.2f}" for x in np.percentile(weights, [10, 50, 90])) + "; "
              + ", ".join(f"{name} {np.mean(group):.2f}" for name, group in zip(("jab", "cross"), by_hand) if group)
              + f"), arm weight {'on' if pe.ARM_WEIGHT else 'off'}")
    if turns:
        print(f"   heads turned {np.mean(turns):.1f} rad/s a landing (middle {np.median(turns):.1f}, most {max(turns):.1f}), "
              f"{sum(x >= 17 for x in turns)} past half a knockout's 34, {sum(x >= 34 for x in turns)} knockouts; "
              f"{sum(turns) / minutes:.0f} rad/s of head turning a fighter-minute")
    print("   a moment with no punch: " + ", ".join(f"{k} {q[k]:+.3f}" for k in PARTS))
    for label, group in (("landed", landed), ("missed", [d for d in done if not d["landed"]])):
        if group:
            rel = {k: np.mean([d["sum"][k] - d["n"] * q[k] for d in group]) for k in PARTS}
            n = np.mean([d["n"] for d in group])
            print(f"   a punch that {label} ({len(group)}, {n:.0f} moments), against as many moments with no punch: "
                  + ", ".join(f"{k} {rel[k]:+.2f}" for k in PARTS))
    if done:
        worth = np.mean([d["sum"]["pay"] - d["n"] * q["pay"] for d in done])
        print(f"   a punch's worth on average, against as many moments with no punch: {worth:+.2f}")
        missed = [d for d in done if not d["landed"]]
        print(f"   the puncher fell before the next key after {np.mean([d['fell'] for d in landed] or [0]):.1%} of "
              f"landed punches and {np.mean([d['fell'] for d in missed] or [0]):.1%} of missed ones")
    if landed:
        print("   landed punches by the fist's speed as it landed (each part against as many moments with no punch; "
              "hips: how far they went forward over the punch):")
        for lo, hi in zip(SPEED_BINS[:-1], SPEED_BINS[1:]):
            group = [d for d in landed if lo <= d["speed"] < hi]
            if not group:
                continue
            rel = {k: np.mean([d["sum"][k] - d["n"] * q[k] for d in group]) for k in PARTS}
            span = f"{lo:.1f} to {hi:.1f} m/s" if hi < 50 else f"{lo:.1f} m/s or more"
            # How hard each turned the struck head and the weight behind its fist (2026-12-17: does
            # a faster fist do more damage?).
            print(f"     {span:15s} {len(group):4d} punches, fell after {np.mean([d['fell'] for d in group]):5.1%}, "
                  f"head {np.mean([d['turn'] for d in group]):5.1f} rad/s, {np.mean([d['weight'] for d in group]):.2f} kg, "
                  f"hips {100 * np.mean([d['moved'] for d in group]):+5.1f} cm: "
                  + ", ".join(f"{k} {rel[k]:+.2f}" for k in PARTS))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", type=Path, nargs="+")
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--actions", type=int, default=900)
    parser.add_argument("--noisy", action="store_true", help="with training's own trial noise")
    parser.add_argument("--pay", choices=["damage", "rock", "hard", "speed"], default="damage")
    parser.add_argument("--fixed-weight", action="store_true",
                        help="a boxer's 2.9 kg behind every cross and 1.3 behind every jab, as `ppo.py --fixed-weight`")
    args = parser.parse_args()
    if args.fixed_weight:
        import pair_env

        pair_env.ARM_WEIGHT = False
    for policy in args.policies:
        ledger(policy, args.folder, args.pairs, args.actions, args.noisy, args.pay)


if __name__ == "__main__":
    main()
