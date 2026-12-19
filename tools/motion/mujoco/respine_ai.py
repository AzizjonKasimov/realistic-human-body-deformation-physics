"""Carries an AI practised on a back of two rods onto a copy with a back of
vertebrae (`Materials::fighter_spine`, `spine.rs`, 2026-12-19), so that it
goes on from what it knows rather than from nothing:

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\respine_ai.py RUN\\policy.pt --to NEW_COPY --out NEW_RUN
    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\ppo.py --init NEW_RUN\\policy.pt --folder NEW_COPY --out ...

The AI bends its back by two outputs, each from one end of its joint's range
(-1) to the other (1). The new back's two long muscles stand in the rods'
joints' places among its 16 hinges, but reach other ends: the lower back
bends further each way, the chest's spine less. Taken as they are, the same
outputs would ask for other bends (realneck17's "all the way back", 15
degrees on the rods, asked for 35 and threw it over). So the two outputs'
last layer is fitted anew, by ridge regression on what the layers before it
give over moments the AI plays on its old copy, to ask for the same bend:
what the chest's spine cannot bend goes to the lower back. Where the AI sees
its last action, its two numbers for the back are read through the same
change (the normaliser's mean and variance), and its trial noise on them is
kept as large in degrees. Every other number, weight and output is as it
was.

`--level-head` (2026-12-19) frees an AI's neck and head as well, for a practice
that asks it to keep its eyes on the other (`ppo.py --eyes`): the AIs held the
neck at 0.88 of its limit back and the head at 0.94 of its limit forward,
where tanh lets a trial change them 4 to 9 times less than in the middle of
their ranges, and nine minutes of practice had not moved them. The two
outputs are fitted anew to hold the face level whatever way the chest leans,
each taking half the turn: where practice begins, not what it is held to.
With it, `--to` may be the copy the AI already practised on, its back's
outputs then left as they are.

Prints how far the new outputs' bends are from the old ones' over moments
kept out of the fit, and how the AI stands and fights on both copies for
`--seconds` (falls a fighter-minute), before any practice on the new one.
Writes `NEW_RUN\\policy.pt` as `ppo.py` saves one.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BACK = (0, 1)  # the lower back's and the chest's outputs, among the AI's 16 hinges
NECK = (2, 3)  # the neck's and the head's
CHEST_LEAN = 4  # where the AI sees how far its chest leans forward
CHIN_DOWN = math.radians(6.0)  # how far under level a levelled face looks: a boxer's chin is down
LAST = 60  # where the AI's last action begins among what it sees
MOST = 0.985  # the furthest an output is fitted to ask, short of tanh's ends


def play(job) -> tuple[np.ndarray, int, float, float]:
    """One pair fighting with its AI and a little noise: what both saw, the
    falls, the fighter-minutes, and how far the face was off the other's on
    average past the eyes' room (degrees)."""
    import torch

    torch.set_num_threads(1)
    import pair_env
    from replay_ai import load_act

    policy, folder, seed, actions, noise = job
    act = load_act(Path(policy), Path(folder))
    world = pair_env.PairPractice(Path(folder), seed, vary=True, pay="hard")
    rng = np.random.default_rng(seed)
    obs, seen, falls, off = world.reset(), [], 0, []
    for _ in range(actions):
        seen.append(obs)
        a = np.clip(act(obs) + noise * rng.standard_normal((2, 20)).astype(np.float32), -1.0, 1.0)
        a[:, 16:18] = 0.0
        obs, _pay, fell, out, info = world.step(a)
        off += [i["eyes"] for i in info]
        falls += int(np.sum(fell))
        if np.any(fell | out):
            obs = world.reset()
    return np.concatenate(seen), falls, 2 * actions / 30.0 / 60.0, math.degrees(float(np.mean(off)))


def played(pool, policy: Path, folder: Path, pairs: int, seconds: float, noise: float, first_seed: int):
    jobs = [(str(policy), str(folder), first_seed + k, int(seconds * 30), noise) for k in range(pairs)]
    rows = list(pool.map(play, jobs))
    minutes = sum(r[2] for r in rows)
    return np.concatenate([r[0] for r in rows]), sum(r[1] for r in rows) / minutes, float(np.mean([r[3] for r in rows]))


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--to", type=Path, required=True, help="the copy with the back of vertebrae (build_model.py's folder)")
    parser.add_argument("--out", type=Path, required=True, help="the run folder to write")
    parser.add_argument("--from-folder", type=Path, default=None, help="the copy it practised on (default: the one it was saved with)")
    parser.add_argument("--level-head", action="store_true", help="fit the neck's and head's outputs anew to hold the face level")
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--seconds", type=float, default=40.0)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()

    from ppo import NORM_EPS, OBS, Actor, Normaliser, load_actor, stance_action

    saved = torch.load(args.policy, map_location="cpu", weights_only=False)
    old_folder = args.from_folder or Path(saved["model_folder"])
    read = lambda folder: json.loads((folder / "fighter_meta.json").read_text(encoding="utf-8"))  # noqa: E731
    old, new = (np.array(read(folder)["turn_ranges"])[list(BACK)] for folder in (old_folder, args.to))
    same_back = bool(np.allclose(old, new, atol=0.02))
    if "long_muscles" not in read(args.to):
        raise SystemExit(f"{args.to} has no back of vertebrae")
    actor, norm = Actor(stance_action(old_folder)), Normaliser(OBS)
    load_actor(actor, saved["actor"])
    norm.load_state_dict(saved["norm"])

    with ProcessPoolExecutor(args.jobs) as pool:
        obs, falls, off = played(pool, args.policy, old_folder, args.pairs, args.seconds, 0.05, 100)
        print(f"{args.policy} on {old_folder}: {falls:.2f} falls a fighter-minute, its face {off:.0f} degrees off the "
              f"other's past what its eyes turn ({len(obs):,} moments)", flush=True)

        # What the last layer is given, and the bends it asked for there.
        with torch.no_grad():
            features = actor.body(norm(torch.as_tensor(obs))).double().numpy()
            asked = np.tanh(actor.mean(torch.as_tensor(features, dtype=torch.float32)).numpy()[:, list(BACK)])
        rows = np.random.default_rng(0).permutation(len(features))
        kept, fit = rows[: len(rows) // 5], rows[len(rows) // 5 :]
        x = np.concatenate([features, np.ones((len(features), 1))], axis=1)

        def fitted(wanted: np.ndarray, ranges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """The last layer's rows that ask for the turns `wanted` (radians) of hinges turning
            through `ranges`, and how far off they are over the moments kept out (degrees)."""
            told = 2.0 * (wanted - ranges[:, 0]) / (ranges[:, 1] - ranges[:, 0]) - 1.0
            target = np.arctanh(np.clip(told, -MOST, MOST))
            ridge = 1e-4 * len(fit) * np.eye(x.shape[1])
            ridge[-1, -1] = 0.0
            weights = np.linalg.solve(x[fit].T @ x[fit] + ridge, x[fit].T @ target[fit])
            got = ranges[:, 0] + (np.tanh(x[kept] @ weights) + 1.0) / 2.0 * (ranges[:, 1] - ranges[:, 0])
            return weights, np.degrees(np.abs(got - wanted[kept]))

        bend = old[:, 0] + (asked + 1.0) / 2.0 * (old[:, 1] - old[:, 0])
        chest = np.clip(bend[:, 1], *new[1])
        lower = np.clip(bend[:, 0] + bend[:, 1] - chest, *new[0])
        wanted = np.stack([lower, chest], axis=1)
        weights, gap = fitted(wanted, new)
        if same_back:
            print("the back bends as far on both copies: its outputs are left as they are", flush=True)
        else:
            print(f"the same bends asked of the new back, over {len(kept):,} moments kept out of the fit: the lower back's "
              f"within {gap[:, 0].mean():.1f} degrees on average ({np.percentile(gap[:, 0], 95):.1f} at the 95th percentile), the "
              f"chest's {gap[:, 1].mean():.1f} ({np.percentile(gap[:, 1], 95):.1f}); the chest's spine could not bend as far as asked in "
              f"{np.mean(np.abs(bend[:, 1] - chest) > 1e-6):.0%} of them", flush=True)

        state = {k: v.clone() for k, v in saved["actor"].items()}
        scale = (old[:, 1] - old[:, 0]) / (new[:, 1] - new[:, 0])
        shift = (2.0 * (old[:, 0] - new[:, 0]) + old[:, 1] - old[:, 0]) / (new[:, 1] - new[:, 0]) - 1.0
        normal = {k: v.clone() for k, v in saved["norm"].items()}
        for row, place in enumerate(BACK if not same_back else ()):
            state["mean.weight"][place] = torch.as_tensor(weights[:-1, row], dtype=torch.float32)
            state["mean.bias"][place] = float(weights[-1, row])
            state["log_std"][place] += math.log(scale[row])
            seen = LAST + place
            normal["var"][seen] = max(scale[row] ** 2 * (float(normal["var"][seen]) + NORM_EPS) - NORM_EPS, 1e-6)
            normal["mean"][seen] = scale[row] * float(normal["mean"][seen]) + shift[row]
        if args.level_head:
            meta = read(args.to)
            ranges = np.array(meta["turn_ranges"])[list(NECK)]
            # The skull's lean is the chest's less the neck's and the head's turns (a turn forward is
            # negative), as far apart as the stance built them.
            from fighter_env import EYES_LEVEL, Fighter

            still = Fighter(args.to)
            still.reset_stance()
            skull = still.lean_up(still.own(still.skull[0]), still.own(still.skull[1]))
            apart = skull - still.leans()[1] + sum(still.turns()[list(NECK)])
            half = (obs[:, CHEST_LEAN] + apart - (EYES_LEVEL + CHIN_DOWN)) / 2.0
            first = np.clip(half, *ranges[0])
            turns = np.stack([first, np.clip(2.0 * half - first, *ranges[1])], axis=1)
            neck, gap = fitted(turns, ranges)
            for row, place in enumerate(NECK):
                state["mean.weight"][place] = torch.as_tensor(neck[:-1, row], dtype=torch.float32)
                state["mean.bias"][place] = float(neck[-1, row])
                state["log_std"][place] = math.log(0.2)
            print(f"the neck and head fitted to hold the face level: within {gap[:, 0].mean():.1f} and {gap[:, 1].mean():.1f} "
                  f"degrees on average of the turns that do", flush=True)
        args.out.mkdir(parents=True, exist_ok=True)
        out = dict(saved, actor=state, norm=normal, model_folder=str(args.to))
        # What it thought a moment was worth no longer holds.
        out.pop("critic", None)
        torch.save(out, args.out / "policy.pt")
        (args.out / "command.txt").write_text(
            f"python tools/motion/mujoco/respine_ai.py {args.policy} --to {args.to} --out {args.out}{' --level-head' if args.level_head else ''}\n", encoding="utf-8")
        _, falls, off = played(pool, args.out / "policy.pt", args.to, args.pairs, args.seconds, 0.05, 100)
        print(f"the same AI on {args.to}, before any practice there: {falls:.2f} falls a fighter-minute, its face {off:.0f} "
              f"degrees off -> {args.out / 'policy.pt'}")


if __name__ == "__main__":
    main()
