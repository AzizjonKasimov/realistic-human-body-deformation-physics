"""How much of a punch's push reaches the head it lands on, the touch itself solved by
MuJoCo, against the rule the game and the practice share (`land_fist_blows`,
`PairPractice._start_blow`): the rule works out one push from the fist's speed, the weight
behind it and how easily the struck place moves; here, from the same moment of the same
punch, the fist meets the face as two solid bodies with soft skin between, the arm's muscles
working on, a twentieth of a frame at a time.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\punch_contact.py RUN\\policy.pt
        [--seconds 15] [--seeds 8] [--soft 4,8,14]

The AI fights itself in the practice, each fighter's keys pressed as a player mashing them
would; every landing on a head is played on for 50 ms from where it touched, twice: with the
rule's push, and with the fist solid, skin and flesh between it and the face as a spring and a
damper along the punch (`--soft`: how soft, in the milliseconds they take to stop a kilogram
and a half; boxers' gloves stay on a head-heavy target 18.5 to 28.8 ms, Nakano et al. 2009). It prints for each the push
the arm brought and lost, the push the head took, how long the touch lasted and how far it
changed the head's turning within a blow's 17 ms, as a knockout is measured; and how heavy the
arm feels at the knuckles, its joints limp. Made on 2026-12-21, the user: "maybe the way we
calculate head damage is incorrect ... the programming behind how it is calculated". It is not: in
hard punches (5 m/s or faster) the solid fist gave the head 4 N s where the rule gives 5.6, of the
11.6 the arm brings; the chin is light and gives way.

Read-only. About a minute.
"""

from __future__ import annotations

import argparse
import copy
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

STEP, PLAYED = 0.0005, 0.050
# How much of the push back the skin's give takes away: 1 leaves no bounce.
DAMPED = 0.7


def spin_of(m, d, body: int) -> tuple:
    import mujoco

    v = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, body, v, 0)
    return v[:3], v[3:]


def turned(spins: list, every: int) -> float:
    """The most the head's turning changed within a blow, as `pair_env.blow_turn` reads it: over
    any four of the engine's substeps (1/240 s) in a row."""
    rows = [np.mean(spins[i:i + every]) for i in range(0, len(spins) - every + 1, every)]
    return max(max(rows[i:i + 4]) - min(rows[i:i + 4]) for i in range(max(len(rows) - 3, 1)))


def play_on(caught: dict, soft: float | None) -> dict:
    """One landing played on for `PLAYED`: the rule's push (`soft` None) or a solid fist."""
    import mujoco

    import pair_env as pe

    m, d = copy.copy(caught["model"]), copy.copy(caught["data"])
    m.opt.timestep = STEP
    d.xfrc_applied[:] = 0.0
    head, hand, way, at = (caught[k] for k in ("head", "hand", "way", "at"))
    mujoco.mj_forward(m, d)
    # The place touched, on the fist and on the face, each going with its body.
    on = [d.ximat[b].reshape(3, 3).T @ (at - d.xipos[b]) for b in (hand, head)]
    place = lambda b, own: d.xipos[b] + d.ximat[b].reshape(3, 3) @ own  # noqa: E731

    def going(b, own):
        spin, speed = spin_of(m, d, b)
        return speed + np.cross(spin, d.ximat[b].reshape(3, 3) @ own)
    masses = m.body_mass[caught["arm"]]
    arm_push = lambda: float(sum(w * (spin_of(m, d, b)[1] @ way) for w, b in zip(masses, caught["arm"])))  # noqa: E731
    # The head as it turned before the touch counts too: a stiff touch does most of its work at once.
    every = int(round(1 / 240 / STEP))
    before, spins, given, touching = arm_push(), [float(spin_of(m, d, head)[0][1])] * every, 0.0, 0.0
    least = before
    for k in range(int(round(PLAYED / STEP))):
        d.xfrc_applied[:] = 0.0
        push = np.zeros(3)
        if soft is not None:
            # Skin and flesh between two bones: a spring and its damper along the punch, which can
            # push and not pull, as stiff as brings a kilogram and a half to rest in `soft`.
            deep = float((place(hand, on[0]) - place(head, on[1])) @ way)
            closing = float((going(hand, on[0]) - going(head, on[1])) @ way)
            stiff = 1.5 / soft ** 2
            if deep > 0.0 or closing > 0.0 and k == 0:
                push = way * max(stiff * deep + 2.0 * DAMPED * np.sqrt(stiff * 1.5) * closing, 0.0)
            given += float(push @ way) * STEP
            touching += STEP * (float(push @ way) > 1.0)
            where = place(hand, on[0])
        else:
            where = at
            t0, t1 = k * STEP, min((k + 1) * STEP, pe.BLOW_SECONDS)
            if t0 < pe.BLOW_SECONDS:
                share = 0.5 * (np.cos(np.pi * t0 / pe.BLOW_SECONDS) - np.cos(np.pi * t1 / pe.BLOW_SECONDS))
                push = way * caught["momentum"] * share / STEP
                given += caught["momentum"] * share
                touching += STEP
        for body, f in ((head, push), (hand, -push)):
            d.xfrc_applied[body, :3] += f
            d.xfrc_applied[body, 3:] += np.cross(where - d.xipos[body], f)
        mujoco.mj_step(m, d)
        spins.append(float(spin_of(m, d, head)[0][1]))
        least = min(least, arm_push())
    return {"brought": before, "lost": before - least, "given": given, "ms": 1000 * touching,
            "turn": turned(spins, every)}


def feels(caught: dict) -> float:
    """How heavy the arm feels at its knuckles along the punch, every joint limp."""
    import mujoco

    m, d = caught["model"], copy.copy(caught["data"])
    mujoco.mj_forward(m, d)
    jac = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jac, None, caught["at"], caught["hand"])
    row, x = (caught["way"] @ jac)[None], np.zeros((1, m.nv))
    mujoco.mj_solveM(m, d, x, row)
    return 1.0 / float(row[0] @ x[0])


def fight(job) -> list:
    policy, seed, seconds, softs = job
    import torch

    import fighter_env as fe
    import pair_env as pe
    from ppo import Player, engine_action

    torch.set_num_threads(1)
    saved = torch.load(policy, map_location="cpu", weights_only=False)
    fe.MUSCLE_TIME_DEFAULT, fe.MUSCLE_TIMES = 0.015, (0.004, 0.03)
    pe.RISES, pe.START_DOWN, pe.PLACES, pe.PLAYERS = True, 0.0, True, pe.PLAYERS_MASHING

    class Watched(pe.PairPractice):
        caught: list = []

        def _start_blow(self, s, punch, moved, struck):
            waiting = len(s.pushing)
            drove = super()._start_blow(s, punch, moved, struck)
            if len(s.pushing) > waiting:
                _, hand, at, way, momentum, _ = s.pushing[-1]
                self.caught.append({
                    "model": copy.copy(self.model), "data": copy.copy(self.data), "at": at.copy(), "way": way.copy(),
                    "momentum": momentum, "speed": punch.landed_speed, "weight": punch.landed_weight, "cross": hand == 1,
                    "head": struck, "hand": s.hand_bodies[hand], "arm": s.arm_parts[hand],
                    "under": 100 * float(self.data.xipos[struck][2] - at[2])})
            return drove

    player = Player(saved)
    world = Watched(Path(saved["model_folder"]), 900 + seed, vary=False, pay="hard")
    world.caught = []
    obs, rows = world.reset(), []
    for _ in range(int(30 * seconds)):
        with torch.no_grad():
            act = engine_action(torch.tanh(player(torch.as_tensor(obs, dtype=torch.float32)))).numpy()
        obs = world.step(act)[0]
        if world.over:
            obs = world.reset()
    for c in world.caught:
        rows.append({"speed": c["speed"], "weight": c["weight"], "cross": c["cross"], "under": c["under"], "feels": feels(c),
                     "rule": play_on(c, None), **{s: play_on(c, s / 1000.0) for s in softs}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--soft", default="4,8,14", help="the skin's give, in ms, several apart by commas")
    args = parser.parse_args()
    softs = [float(s) for s in args.soft.split(",")]
    with ProcessPoolExecutor(min(args.seeds, 12)) as pool:
        rows = [r for part in pool.map(fight, [(args.policy, k, args.seconds, softs) for k in range(args.seeds)]) for r in part]
    mean = lambda of, some: float(np.mean([of(r) for r in some])) if some else float("nan")  # noqa: E731
    fast = [r for r in rows if r["speed"] >= 5.0]
    for name, some in (("all", rows), ("at 5 m/s or faster", fast), ("jabs of those", [r for r in fast if not r["cross"]]),
                       ("crosses of those", [r for r in fast if r["cross"]])):
        print(f"{name}: {len(some)} landings at {mean(lambda r: r['speed'], some):.2f} m/s, {mean(lambda r: r['weight'], some):.2f} kg "
              f"behind them by the rule; the arm feels {np.median([r['feels'] for r in some]) if some else 0:.1f} kg at the knuckles, limp "
              f"(half of them); {mean(lambda r: r['under'], some):.1f} cm under the head's middle")
        for kind in ["rule"] + softs:
            say = "the rule      " if kind == "rule" else f"solid, {kind:4.1f} ms"
            print(f"  {say}: the arm brought {mean(lambda r: r[kind]['brought'], some):5.1f} N s and lost {mean(lambda r: r[kind]['lost'], some):5.1f}; "
                  f"the head took {mean(lambda r: r[kind]['given'], some):5.1f} over {mean(lambda r: r[kind]['ms'], some):4.1f} ms; "
                  f"turned {mean(lambda r: r[kind]['turn'], some):5.1f} rad/s, past 34 in {np.mean([r[kind]['turn'] > 34 for r in some]):.0%}")


if __name__ == "__main__":
    main()
