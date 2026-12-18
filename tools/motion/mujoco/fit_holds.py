"""Fits each joint's flesh hold in the MuJoCo copy (`build_model.FLESH_HOLD`:
a spring toward the settled turn and a damper, at the joint) so that the
copy's joint answers an aim as the engine's does, on `hold_check.py`'s runs:
each joint aimed off the stance and held 1.2 s, up and down, on the engine's
left fighter and on the copy's first.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\fit_holds.py --folder COPY --holds HOLDS [--joints 0,1,7,8,9,13,14,15] [--evals 120]

`HOLDS` is the folder `hold_check.py --out` wrote (its `holdJ_up.csv` and
`holdJ_down.csv`, the actions, and `..._engine.csv`, the engine's runs), for
the same body as the copy (`RP_AIS` on `hold_check.py` names a run's).
For each joint, CMA-ES (pycma) searches the spring (N m/rad) and the damper
(N m s/rad), from none, for the least gap: the root mean square difference
of the joint's turn, each world's measured from where it stood before the
aim, over the hold and the 0.5 s after it, up and down. Then every joint's
fitted hold together is checked on all the holds: where each settles, how
far it swings past and how soon it gets two thirds of the way, as
`hold_check.py` prints them, with the copy as built beside it. Writes
`OUT/flesh_hold.json` (hinge name: [spring, damper]), which `build_model.py
--flesh-hold` builds into a copy. Read-only apart from `--out`.

Built on 2026-12-18, the user's "Yes, fit the copy": the AIs practised past
hipsfree17b stood in the copy and fell standing in the engine, whose joints
moved up to a quarter less far for the same aims, held by the 2D flesh as
the wrists' had been (fitted so on 2026-12-14).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Where a hold script's aim begins and how long the gap is counted after it
# (`hold_check.STANCE`, its hold and the stance after it).
START, END = 0.3, 2.0
MAX_SPRING, MAX_DAMPER = 400.0, 40.0

_PLAYER = None
_RUNS: dict = {}


def held(player, holds: dict[int, tuple[float, float]]) -> None:
    """Gives the copy's two fighters each hinge's hold in `holds` (hinge:
    (spring, damper)), on top of what the copy was built with."""
    m = player.p.model
    for s in player.p.sides:
        f = s.f
        for joint, (spring, damper) in holds.items():
            jid, q, v = f.jids[joint], f.qadr[joint], f.vadr[joint]
            if not hasattr(player, "_built"):
                player._built = {}
            key = (int(jid), int(v))
            base = player._built.setdefault(key, (float(m.jnt_stiffness[jid]), float(m.dof_damping[v])))
            m.jnt_stiffness[jid] = base[0] + spring
            m.qpos_spring[q] = m.qpos0[q]
            m.dof_damping[v] = base[1] + damper


def change(rows: np.ndarray, joint: int) -> tuple[np.ndarray, np.ndarray]:
    from replay import COL

    t, turn = rows[:, COL["time"]], rows[:, COL[f"turn{joint}"]]
    before = turn[(t > START - 0.1) & (t <= START)].mean()
    keep = (t > START) & (t <= END)
    return t[keep], turn[keep] - before


def _start(folder: str, holds_dir: str, joints: list[int]) -> None:
    global _PLAYER, _RUNS
    from replay_ai import PairPlayer

    _PLAYER = PairPlayer(Path(folder))
    for j in joints:
        for way in ("up", "down"):
            full = np.loadtxt(Path(holds_dir) / f"hold{j}_{way}.csv", delimiter=",", ndmin=2)
            engine = np.loadtxt(Path(holds_dir) / f"hold{j}_{way}_engine.csv", delimiter=",", skiprows=1, ndmin=2)
            _RUNS[(j, way)] = (full, change(engine, j)[1])


def gap(args) -> float:
    """How differently the copy's joint answers its two holds with `holds`
    on, against the engine's (rad, root mean square)."""
    joint, holds = args
    held(_PLAYER, holds)
    errors = []
    for way in ("up", "down"):
        full, engine = _RUNS[(joint, way)]
        copy = change(_PLAYER.play(full), joint)[1]
        n = min(len(copy), len(engine))
        errors.append(np.mean((copy[:n] - engine[:n]) ** 2))
    held(_PLAYER, {j: (0.0, 0.0) for j in holds})
    return float(math.sqrt(np.mean(errors)))


def to_hold(x) -> tuple[float, float]:
    """CMA-ES's coordinates (each 0 to 1) as a spring and a damper, on a
    square root's scale so that small ones are searched as finely."""
    a, b = (min(max(float(v), 0.0), 1.0) for v in x)
    return MAX_SPRING * a * a, MAX_DAMPER * b * b


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--holds", type=Path, required=True, help="hold_check.py's --out, for the same body")
    parser.add_argument("--joints", default="0,1,7,8,9,13,14,15")
    parser.add_argument("--evals", type=int, default=120, help="CMA-ES's tries for each joint")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("output/transfer/fit_holds"))
    args = parser.parse_args()
    import cma
    from replay import HINGES

    joints = [int(j) for j in args.joints.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    fitted: dict[int, tuple[float, float]] = {}
    with mp.Pool(args.workers, initializer=_start, initargs=(str(args.folder), str(args.holds), joints)) as pool:
        for j in joints:
            before = pool.map(gap, [(j, {j: (0.0, 0.0)})])[0]
            es = cma.CMAEvolutionStrategy([0.05, 0.05], 0.2, {"bounds": [0.0, 1.0], "popsize": args.workers,
                                                              "maxfevals": args.evals, "seed": 1, "verbose": -9})
            best, best_x = before, [0.0, 0.0]
            while not es.stop():
                xs = es.ask()
                scores = pool.map(gap, [(j, {j: to_hold(x)}) for x in xs])
                es.tell(xs, scores)
                for x, score in zip(xs, scores):
                    if score < best:
                        best, best_x = score, x
            fitted[j] = to_hold(best_x) if best < before else (0.0, 0.0)
            spring, damper = fitted[j]
            print(f"  {HINGES[j]:13s} spring {spring:7.2f} N m/rad, damper {damper:6.2f} N m s/rad: "
                  f"gap {before:.4f} -> {min(best, before):.4f} rad", flush=True)
        # Every hold together, on every joint's holds.
        together = pool.map(gap, [(j, fitted) for j in joints])
    names = {HINGES[j].replace(" ", "_"): [round(fitted[j][0], 3), round(fitted[j][1], 3)] for j in joints}
    (args.out / "flesh_hold.json").write_text(json.dumps(names, indent=1) + "\n", encoding="utf-8")
    print("  all the holds together, each joint's own gap (rad): "
          + ", ".join(f"{HINGES[j]} {g:.4f}" for j, g in zip(joints, together)))
    print(f"-> {args.out / 'flesh_hold.json'}")


if __name__ == "__main__":
    main()
