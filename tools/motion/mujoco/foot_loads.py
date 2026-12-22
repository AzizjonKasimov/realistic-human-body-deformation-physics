"""Which parts of the fighter the floor bears, and how hard, through a list
of actions played open loop in both worlds: the engine's feet through their
holds and through the flesh lying on the floor, heel and ball, and the rest
of its flesh (`print_replay` with `RP_REPLAY_FEET`), and every part of the
copy's first fighter touching the floor (MuJoCo's contact forces), in the
body's weights, read every 1/60 s as `replay_ai.py` reads the moves; each
foot's whole load in both, its shin's touching included.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\foot_loads.py output\\mujoco\\replay_ai\\LABEL\\step_out.csv [more action files] [--times 0.9,1.0,1.1,1.2] [--folder DIR]

Takes the action files `replay_ai.py` writes (its stretches' 20 numbers a
line, 30 a second). Found on 2026-12-14: an AI's stance rested on its lead
heel and its rear foot's ball in both worlds; the engine's lead heel bears
mostly through its soft flesh (about 0.2 of the weight, its hold 0.06 to
0.1), its rear foot about 70% in all, and a copy's rear foot 60% with no
heel, 64% with a hard one, 68% with a soft one (0.03 s). The engine then
gripped a foot only by what its hold bore, so a lead foot resting on its flesh
slid where the copy's gripped; since that day its flesh's load counts too
(`World::measure_foot_flesh`).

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
FLESH = ["lh_flesh", "lb_flesh", "rh_flesh", "rb_flesh"]


def copy_feet(rig: dict) -> list[set[str]]:
    """The names of the copy's parts of each foot, the lead's first, its
    shin's touching included as the engine's flesh near the foot is counted
    with the foot (`feet_line`); the bones' numbers are the copy's own, a back
    of vertebrae moving them (`rig`, the copy's meta)."""
    return [{f"bone{shin}", f"bone{foot}", f"sole{foot}_0", f"sole{foot}_1"}
            for shin, foot in zip(rig["shins"], rig["feet"])]


def engine_totals(e: np.ndarray) -> np.ndarray:
    """Each row's lead and rear foot's whole load, holds and flesh, and the
    flesh's elsewhere, from `print_replay`'s feet file."""
    return np.stack([e[:, 1] + e[:, 2] + e[:, 5] + e[:, 6], e[:, 3] + e[:, 4] + e[:, 7] + e[:, 8], e[:, 9]], axis=1)


def copy_totals(parts: list[str], c: np.ndarray, rig: dict) -> np.ndarray:
    """Each row's lead and rear foot's whole load and the rest, from
    `copy_parts`."""
    named = copy_feet(rig)
    feet = [[k + 1 for k, n in enumerate(parts) if n in foot] for foot in named]
    rest = [k + 1 for k, n in enumerate(parts) if not any(n in foot for foot in named)]
    return np.stack([c[:, feet[0]].sum(axis=1), c[:, feet[1]].sum(axis=1), c[:, rest].sum(axis=1)], axis=1)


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
        et, ct = engine_totals(e), copy_totals(parts, c, player.p.sides[0].f.meta["rig"])
        lines.append(f"{name}: the floor's push in the body's weights; engine: each foot's holds and flesh, heel and ball "
                     f"| copy ({args.folder}): each part touching the floor | each foot's whole load, engine / copy")
        lines.append(f"  time  {'  '.join(f'{n:>9s}' for n in FEET)}  {'  '.join(f'{n:>9s}' for n in FLESH)} | "
                     f"{'  '.join(f'{n:>9s}' for n in parts)} |  lead  rear  other")
        for t in times:
            ke = int(np.argmin(np.abs(e[:, 0] - t)))
            kc = int(np.argmin(np.abs(c[:, 0] - t)))
            lines.append(f"  {t:4.2f}  {'  '.join(f'{v:9.2f}' for v in e[ke, 1:5])}  "
                         f"{'  '.join(f'{v:9.2f}' for v in e[ke, 5:9])} | "
                         f"{'  '.join(f'{v:9.2f}' for v in c[kc, 1:])} | "
                         + "  ".join(f"{et[ke, k]:.2f}/{ct[kc, k]:.2f}" for k in range(3)))
        print("\n".join(lines[-len(times) - 2:]), flush=True)
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
