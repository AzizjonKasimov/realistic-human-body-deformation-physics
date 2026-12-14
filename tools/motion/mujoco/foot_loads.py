"""Which parts of the fighter the floor bears, and how hard, through a list
of actions played open loop in both worlds: the engine's feet through their
holds, heel and ball (`print_replay` with `RP_REPLAY_FEET`), and every part
of the copy's first fighter touching the floor (MuJoCo's contact forces),
in the body's weights, read every 1/60 s as `replay_ai.py` reads the moves.
What the engine's holds do not bear its flesh bears.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\foot_loads.py output\\mujoco\\replay_ai\\LABEL\\step_out.csv [more action files] [--times 0.9,1.0,1.1,1.2] [--folder DIR]

Takes the action files `replay_ai.py` writes (its stretches' 20 numbers a
line, 30 a second). Found on 2026-12-14: an AI's stance rested on its lead
heel and its rear foot's ball in both worlds, the engine's heel on its soft
flesh, and a copy's rear foot bore 38 to 67% of the weight where the
engine's bore 60% for the same moves, as the copy's heel was hard, gone, or
caught by the shin; the lighter a rear foot, the sooner it lifts to step.

Writes `OUT/NAME_engine.csv` and `OUT/NAME_feet_engine.csv` (the engine's
run and its feet), `OUT/NAME_feet_copy.csv` (the copy's, a column a part)
and `OUT/report.txt`. Read-only for the AIs.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay import REPO  # noqa: E402
from replay_ai import FAR, PairPlayer, reset_at, test_binary  # noqa: E402

FEET = ["lead_heel", "lead_ball", "rear_heel", "rear_ball"]


def engine_feet(binary: Path, actions: Path, out: Path) -> np.ndarray:
    """The engine's left fighter playing `actions`: each foot's holds' load."""
    feet = (out.parent / f"{out.stem}_feet_engine.csv").resolve()
    env = dict(**os.environ, RP_REPLAY_ACTIONS=str(actions.resolve()), RP_REPLAY_OUT=str(out.resolve()),
               RP_REPLAY_FEET=str(feet), RP_SPACING=f"{FAR}")
    done = subprocess.run([str(binary), "--ignored", "--nocapture", "--exact",
                           "simulation::ai_fighters::tests::replay::print_replay"],
                          cwd=REPO, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(done.stdout[-2000:] + done.stderr[-2000:])
    return np.loadtxt(feet, delimiter=",", skiprows=1, ndmin=2)


def copy_parts(player: PairPlayer, full: np.ndarray) -> tuple[list[str], np.ndarray]:
    """The copy's first fighter playing `full`: the floor's push on each of
    its parts that touched the floor, in its body's weights, a row each
    1/60 s (time first)."""
    p = player.p
    m, d = p.model, p.data
    s = p.sides[0]
    mine = {g for g in range(m.ngeom) if m.geom_bodyid[g] in set(s.bodies)}
    floor = m.geom("floor").id
    weight = sum(m.body_mass[b] for b in s.bodies) * float(-m.opt.gravity[2])
    force = np.zeros(6)
    reset_at(p, FAR)
    rows, time = [], [0.0]

    def read():
        time[0] += 4 * m.opt.timestep
        borne = {}
        for k in range(d.ncon):
            c = d.contact[k]
            if floor not in (c.geom1, c.geom2):
                continue
            part = c.geom2 if c.geom1 == floor else c.geom1
            if part in mine:
                mujoco.mj_contactForce(m, d, k, force)
                borne[part] = borne.get(part, 0.0) + force[0] / weight
        rows.append((time[0], borne))

    p.on_engine_step = read
    for action in full:
        p.step(np.stack([action, player.stance]))
    p.on_engine_step = None
    parts = sorted({g for _, borne in rows for g in borne})
    table = np.array([[t] + [borne.get(g, 0.0) for g in parts] for t, borne in rows])
    return [m.geom(g).name for g in parts], table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("actions", type=Path, nargs="+", help="action files, as replay_ai.py writes them")
    parser.add_argument("--times", default="0.9,1.0,1.1,1.2,1.3,1.4,1.6", help="seconds to print")
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--out", type=Path, default=Path("output/mujoco/foot_loads"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    times = [float(t) for t in args.times.split(",")]
    binary = test_binary()
    player = PairPlayer(args.folder)
    lines = []
    for path in args.actions:
        name = f"{path.parent.name}_{path.stem}"
        full = np.loadtxt(path, delimiter=",", ndmin=2)
        e = engine_feet(binary, path, args.out / f"{name}_engine.csv")
        parts, c = copy_parts(player, full)
        np.savetxt(args.out / f"{name}_feet_copy.csv", c, delimiter=",", fmt="%.4f",
                   header=",".join(["time"] + parts), comments="")
        lines.append(f"{name}: the floor's push in the body's weights; engine: its feet's holds (the rest on its flesh) "
                     f"| copy ({args.folder}): each part touching the floor")
        lines.append(f"  time  {'  '.join(f'{n:>9s}' for n in FEET)}  holds | {'  '.join(f'{n:>9s}' for n in parts)}")
        for t in times:
            ke = int(np.argmin(np.abs(e[:, 0] - t)))
            kc = int(np.argmin(np.abs(c[:, 0] - t)))
            lines.append(f"  {t:4.2f}  {'  '.join(f'{v:9.2f}' for v in e[ke, 1:])}  {e[ke, 1:].sum():5.2f} | "
                         f"{'  '.join(f'{v:9.2f}' for v in c[kc, 1:])}")
        print("\n".join(lines[-len(times) - 2:]), flush=True)
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
