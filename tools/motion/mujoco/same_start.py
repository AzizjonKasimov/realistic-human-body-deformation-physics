"""The same posture, the same speeds and the same commands, in the engine and in
its MuJoCo copy: where the two bodies part.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\same_start.py ROWS.csv MOVES.csv --folder COPY [--move in] [--most 200] [--seconds 0.6]

`replay_ai.py` plays a whole stretch of an AI's moves in both worlds from the
settled stance, and by the time something happens the two stand differently
already, so that what it shows mixes how they came to stand with how they
move. Here each stretch begins from the engine's own fight: `print_leaning`
(`src/simulation/ai_fighters/tests/leaning.rs`) writes both fighters on every
step of its fights (`RP_LEANING=ROWS.csv`, `RP_MOVES=MOVES.csv`), and for each
key of `--move` held for `--seconds` (a step in, a step out, the jab, the
cross) the copy's first fighter is set as the engine's stood `--before` actions
before it took effect, joints, speeds and all, its lowest sole as far off the
floor, the other fighter out of reach, and given the engine's actions from
there. It prints how far the hips and each foot then went in both, and how far
each joint of the legs was behind in the copy or ahead; for a punch, how far
and how fast its fist went, and how the arm and the trunk that carry it turned.

Built on 2026-12-20, when the engine's fighters were found to fall forward
over a lead foot that did not step: 0.6 s after a step-in key it had gone 25 to
35 cm in the copy and 11 to 15 in the engine, the hips as far in both.
Read-only. `--set NAME=VALUE` changes the copy first (`CHANGES`), to find what
makes it move as the engine does.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fighter_env as fe  # noqa: E402
import pair_env as pe  # noqa: E402
from replay import engine_actions, stance_and_ranges  # noqa: E402
from replay_ai import reset_at  # noqa: E402

MOVES = {"stand": 0, "in": 1, "out": 2, "jab": 3, "cross": 4}
LEGS = [7, 8, 9, 13, 14, 15]
# What carries the lead fist (the jab's) and the rear one's: the shoulder, the
# elbow and the wrist, and the two joints of the back.
ARMS = {"jab": (0, fe.ARM_PLACES[0]), "cross": (1, fe.ARM_PLACES[1])}


def table(path: Path) -> tuple[dict[str, int], np.ndarray]:
    """A read-out's table, kept beside it as numbers once read."""
    with open(path, encoding="utf-8") as f:
        names = f.readline().strip().split(",")
    kept = Path(str(path) + ".npy")
    if not kept.exists() or kept.stat().st_mtime < path.stat().st_mtime:
        np.save(kept, np.loadtxt(path, delimiter=",", skiprows=1))
    return {name: k for k, name in enumerate(names)}, np.load(kept)


def change(p: pe.PairPractice, name: str, value: float) -> None:
    """`--set`: something of the copy's made as the engine's may be."""
    m = p.model
    f = p.sides[0].f
    legs = [f.jids[k] for k in LEGS]
    dofs = [int(m.jnt_dofadr[j]) for j in legs]
    if name == "leg_armature":
        m.dof_armature[dofs] = value
    elif name == "leg_damping":
        m.dof_damping[dofs] = value
    elif name == "leg_friction":
        m.dof_frictionloss[dofs] = value
    elif name == "grip":
        m.geom_friction[p.sides[0].soles, 0] = value
        p.base["friction"][:, 0] = value
    elif name == "leg_mass":
        # Each foot and its shin and thigh, which every try begins from.
        for bone in f.meta["rig"]["feet"]:
            part = int(m.site_bodyid[f.site(bone, "a")])
            for _ in range(3):
                p.base["body_mass"][part] *= value
                p.base["body_inertia"][part] *= value
                part = int(m.body_parentid[part])
    elif name == "muscle_time":
        fe.MUSCLE_TIME_DEFAULT = value
    elif name == "leg_strength":
        p.up0[LEGS] *= value
        p.down0[LEGS] *= value
    else:
        raise SystemExit(f"--set: no such change, {name}")


class Copy:
    """The copy's pair, its first fighter set as an engine's fighter stood."""

    def __init__(self, folder: Path, changes: list[tuple[str, float]]):
        self.p = pe.PairPractice(folder, 0, vary=False)
        for name, value in changes:
            change(self.p, name, value)
        self.still = engine_actions(stance_and_ranges(folder)[0][None])[0]
        m, f = self.p.model, self.p.sides[0].f
        self.turn = int(m.jnt_qposadr[m.joint(f.prefix + "root_turn").id])
        self.root_dofs = [int(m.jnt_dofadr[m.joint(f.prefix + name).id]) for name in ("root_x", "root_z", "root_turn")]
        self.seats = [m.joint(f.prefix + name).id for name in fe.SEATS]
        self.ends = np.array([[m.geom(f"{f.prefix}sole{foot}_{at}").id for at in (0, 1)] for foot in f.meta["rig"]["feet"]])

    def places(self) -> np.ndarray:
        """The hips and each foot's heel and ball, forward, in centimetres,
        then how high each foot's lower end is off the floor, the pelvis's lean
        and the joints' turns."""
        p = self.p
        d, f = p.data, p.sides[0].f
        x = d.geom_xpos[self.ends, 0]
        off = (d.geom_xpos[self.ends, 2] - p.model.geom_size[self.ends, 0]).min(1)
        hips = f.own(f.pelvis[1]) * f.H
        return np.array([hips[0] * 100, *(x.flatten() * 100), *(off * 100), f.leans()[0], *f.turns(), hips[1] * 100,
                         *self.pulls()])

    def fists(self) -> np.ndarray:
        """How far forward of the hips each fist's knuckles are, then how far
        over them, and each shoulder forward of them, in centimetres."""
        d, s = self.p.data, self.p.sides[0]
        f = s.f
        hips = f.own(f.pelvis[1])
        fists = [(f.own(k) - hips) * f.H * 100 for k in s.knuckles]
        shoulders = [(f.own(k)[0] - hips[0]) * f.H * 100 for k in s.shoulders]
        return np.array([fists[0][0], fists[1][0], fists[0][1], fists[1][1], *shoulders])

    def pulls(self) -> np.ndarray:
        """How hard each joint's muscles pull, as a share of their fresh
        strength (a long muscle's left at 0)."""
        p = self.p
        f, m = p.sides[0].f, p.model
        torque = p.data.actuator_force[f.servo] + p.data.actuator_force[f.speed_act]
        out = np.zeros(fe.JOINTS)
        one = f.single
        low, high = m.jnt_actfrcrange[f.jids[one]].T
        out[one] = np.clip(torque[one], low, high) / f.max_torque[one]
        return out

    def pose(self, row: np.ndarray, then: np.ndarray, c: dict[str, int]) -> None:
        """The first fighter's joints as the engine's stood on `row`, its hips as
        far forward as they had gone since `then`."""
        p = self.p
        m, d, s = p.model, p.data, p.sides[0]
        f = s.f
        f.turn_to(row[c["turn0"]:c["turn0"] + fe.JOINTS] - f.turn_now)
        slid = np.array([row[c["trunk1"]], row[c["trunk2"]], 0.0, 0.0]) / 10.0 * f.H
        slid[2] = (row[c["trunk0"]] / 10.0 - f.stance_hip_turn) * f.H
        slid[3] = -slid[2]
        d.qpos[[m.jnt_qposadr[j] for j in self.seats]] = slid
        s.seats = slid
        # The pelvis's lean by the root's turn, whose way round is measured.
        d.qpos[self.turn] = 0.0
        mujoco.mj_kinematics(m, d)
        straight = f.leans()[0]
        d.qpos[self.turn] = 0.1
        mujoco.mj_kinematics(m, d)
        way = np.sign(f.leans()[0] - straight)
        d.qpos[self.turn] = way * (row[c["pelvis"]] - straight)
        mujoco.mj_kinematics(m, d)
        d.qpos[f.root_x] += (row[c["hips_x"]] - then[c["hips_x"]]) * f.H - (f.own(f.pelvis[1])[0] * f.H)

    def engine_fists(self, rows: np.ndarray, c: dict[str, int]) -> np.ndarray:
        """`fists` with the joints as the engine's stood on each of `rows`."""
        out = []
        for row in rows:
            self.pose(row, row, c)
            mujoco.mj_kinematics(self.p.model, self.p.data)
            out.append(self.fists())
        return np.array(out)

    def set(self, now: np.ndarray, then: np.ndarray, off_cm: float, c: dict[str, int]) -> None:
        """The first fighter as the engine's stood on row `now`, moving as it
        had from the row `then`, a step before."""
        p = self.p
        reset_at(p, 1.3)
        m, d, s = p.model, p.data, p.sides[0]
        f = s.f
        dt = 1.0 / 60.0
        self.pose(then, then, c)
        before = d.qpos.copy()
        self.pose(now, then, c)
        # The feet as far off the floor as the engine's lower foot.
        low = float((d.geom_xpos[self.ends, 2] - m.geom_size[self.ends, 0]).min())
        d.qpos[f.root_z] += off_cm / 100.0 - low
        before[f.root_z] = d.qpos[f.root_z] - (now[c["hips_y"]] - then[c["hips_y"]]) * f.H
        mine = [j for j in range(m.njnt) if m.joint(j).name.startswith(f.prefix) and (f.prefix or not m.joint(j).name.startswith("b_"))]
        for j in mine:
            d.qvel[m.jnt_dofadr[j]] = (d.qpos[m.jnt_qposadr[j]] - before[m.jnt_qposadr[j]]) / dt
        mujoco.mj_forward(m, d)
        if f.shoulders is not None:
            # Its shoulders' muscles as the engine's were (`Chain::as_numbers`).
            kept = now[c["shoulder0"]:c["shoulder0"] + 11]
            of = f.shoulders
            of.turned, of.turning, of.aim, of.on = kept[0], kept[1], kept[2:5].copy(), kept[5:].reshape(3, 2).copy()
            f.read_shoulders(s)
        s.before = f.reading()
        s.knuckles_then = [d.site_xpos[k].copy() for k in s.knuckles]
        s.arm_then = [d.xipos[parts].copy() for parts in s.arm_parts]
        s.activation = None

    def play(self, actions: np.ndarray, held: np.ndarray) -> np.ndarray:
        """`actions` one after another, `held` the one in force before them;
        every step of the engine's clock a row (`places`)."""
        p = self.p
        f = p.sides[0].f
        # The muscles' aims as they had settled on the action before.
        aims = f.aims(held)
        p.data.act[p.model.actuator_actadr[f.servo]] = aims
        read = lambda: np.concatenate([self.places(), self.fists()])  # noqa: E731
        rows = [read()]
        p.on_engine_step = lambda: rows.append(read())
        for action in actions:
            p.step(np.stack([action, self.still]).astype(np.float32))
        p.on_engine_step = None
        return np.array(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rows", type=Path, help="RP_LEANING's table")
    parser.add_argument("moves", type=Path, help="RP_MOVES's table, of the same fights")
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--move", choices=list(MOVES), default="in")
    parser.add_argument("--seconds", type=float, default=0.5, help="how long the move must be held")
    parser.add_argument("--before", type=int, default=2, help="actions before the move takes effect to begin from")
    parser.add_argument("--most", type=int, default=200, help="stretches to play")
    parser.add_argument("--rocked", action="store_true", help="fighters rocked by a blow to the head too")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="change the copy first")
    parser.add_argument("--paths", type=Path, help="write each stretch's two paths here (an .npz)")
    args = parser.parse_args()
    changes = [(name, float(value)) for name, value in (item.split("=") for item in args.set)]
    rc, rows = table(args.rows)
    mc, moves = table(args.moves)
    copy = Copy(args.folder, changes)
    order = np.lexsort((moves[:, mc["step"]], moves[:, mc["body"]], moves[:, mc["seed"]]))
    moves = moves[order]
    rows = rows[np.lexsort((rows[:, rc["step"]], rows[:, rc["body"]], rows[:, rc["seed"]]))]
    if not np.array_equal(moves[:, :3], rows[:, [rc["seed"], rc["step"], rc["body"]]]):
        raise SystemExit("the two tables are not of the same fights")
    wanted, steps = MOVES[args.move], int(round(args.seconds * 60))
    made, up, played = moves[:, mc["move"]].astype(int), moves[:, mc["up"]] > 0, moves[:, mc["played"]].astype(int)
    same = (np.diff(moves[:, mc["seed"]]) == 0) & (np.diff(moves[:, mc["body"]]) == 0)
    begun = np.flatnonzero(same & (made[1:] == wanted) & (made[:-1] != wanted)) + 1
    actions = slice(mc["action0"], mc["action0"] + fe.ACT)
    place = [rc[n] for n in ("hips_x", "lead_heel", "lead_ball", "rear_heel", "rear_ball", "lead_off", "rear_off")]
    engine, copied, kept, rocked = [], [], [], 0
    for at in begun:
        first = at - 1 - 2 * args.before  # the state before the first action played
        last = at + steps
        if first < 2 or last >= len(moves) or not same[first - 2:last].all() or not up[first - 2:last + 1].all():
            continue
        if (made[at:last] != wanted).any() or played[first] != 2 or rows[first, rc["hips_y"]] < 75:
            continue
        # A fighter rocked by a blow has weaker muscles, which the copy lacks.
        if moves[first:last + 1, mc["tone"]].min() < 0.999:
            rocked += 1
            if not args.rocked:
                continue
        off = min(rows[first, rc["lead_off"]], rows[first, rc["rear_off"]])
        if off > 1.0:
            continue
        copy.set(moves[first], moves[first - 1], off, mc)
        told = moves[first + 1:last + 1:2, actions]
        path = copy.play(told, moves[first, actions])
        n = min(len(path), last + 1 - first)
        own = np.concatenate([rows[first:first + n][:, place], moves[first:first + n][:, [mc["pelvis"]]],
                              moves[first:first + n][:, mc["turn0"]:mc["turn0"] + fe.JOINTS],
                              rows[first:first + n][:, [rc["hips_y"]]],
                              moves[first:first + n][:, mc["pull0"]:mc["pull0"] + fe.JOINTS],
                              copy.engine_fists(moves[first:first + n], mc)], axis=1)
        engine.append(own)
        copied.append(path[:n])
        kept.append((rows[first, rc["seed"]], rows[first, rc["step"]], rows[first, rc["body"]]))
        if len(kept) >= args.most:
            break
    e, c = np.array(engine), np.array(copied)
    start = 2 * args.before  # the row the move takes effect after
    print(f"{len(kept)} stretches of '{args.move}' held {args.seconds:.1f} s, the copy {args.folder} begun as the engine's "
          f"fighter stood {args.before} actions before{', with ' + ', '.join(args.set) if args.set else ''}; "
          f"{rocked} by a fighter rocked{' among them' if args.rocked else ' left out'}")
    print("  seconds after the key | forward since it, cm: the hips, the lead ball, the rear ball | the lead foot off the floor, cm "
          "| the pelvis's lean, the lead hip, knee and ankle, the rear hip, knee and ankle, degrees; engine / copy")
    deg = lambda a: np.degrees(a)  # noqa: E731
    for k in range(start, e.shape[1], 3):
        line = f"  {(k - start) / 60:+.2f} |"
        for col in (0, 2, 4):
            line += f" {np.mean(e[:, k, col] - e[:, start, col]):+5.1f}/{np.mean(c[:, k, col] - c[:, start, col]):+5.1f}"
        line += f" | {np.mean(e[:, k, 5]):4.1f}/{np.mean(c[:, k, 5]):4.1f} |"
        line += f" {deg(np.mean(e[:, k, 7])):+4.0f}/{deg(np.mean(c[:, k, 7])):+4.0f}"
        for j in LEGS:
            line += f" {deg(np.mean(e[:, k, 8 + j])):+5.1f}/{deg(np.mean(c[:, k, 8 + j])):+5.1f}"
        print(line)
    print("  how hard the muscles pull, % of their strength: the lead hip, knee and ankle, the rear hip, knee and ankle; engine / copy")
    for k in range(start - 2, e.shape[1], 2):
        if k < 0 or k > start + 24:
            continue
        line = f"  {(k - start) / 60:+.2f} |"
        for j in LEGS:
            line += f" {100 * np.mean(e[:, k, 25 + j]):+4.0f}/{100 * np.mean(c[:, k, 25 + j]):+4.0f}"
        print(line)
    if args.move in ARMS:
        hand, arm = ARMS[args.move]
        fist = e.shape[2] - 6 + hand
        gone = lambda w: w[:, :, fist] + w[:, :, 0]  # noqa: E731  (forward in the world: over the hips, and the hips)
        print("  the punching fist, engine / copy: seconds after the key | how far it went forward, cm | how fast, m/s | its shoulder forward "
              "of the hips, cm | the shoulder, elbow and wrist, and the two joints of the back, degrees | how hard the shoulder and elbow pull, %")
        for k in range(start, e.shape[1]):
            line = f"  {(k - start) / 60:+.3f} |"
            line += f" {np.mean(gone(e)[:, k] - gone(e)[:, start]):+5.1f}/{np.mean(gone(c)[:, k] - gone(c)[:, start]):+5.1f} |"
            line += f" {np.mean(gone(e)[:, k] - gone(e)[:, k - 1]) * 0.6:+5.2f}/{np.mean(gone(c)[:, k] - gone(c)[:, k - 1]) * 0.6:+5.2f} |"
            line += f" {np.mean(e[:, k, fist + 4]):+5.1f}/{np.mean(c[:, k, fist + 4]):+5.1f} |"
            for j in (*arm, *fe.TRUNK_PLACES):
                line += f" {deg(np.mean(e[:, k, 8 + j])):+5.0f}/{deg(np.mean(c[:, k, 8 + j])):+5.0f}"
            line += " |"
            for j in arm[:2]:
                line += f" {100 * np.mean(e[:, k, 25 + j]):+4.0f}/{100 * np.mean(c[:, k, 25 + j]):+4.0f}"
            print(line)
        most = [np.max(np.diff(gone(w)[:, start:], axis=1), axis=1) * 0.6 for w in (e, c)]
        print(f"  the fist's fastest forward: engine {np.mean(most[0]):.2f} m/s, copy {np.mean(most[1]):.2f}")
    if args.paths:
        np.savez(args.paths, engine=e, copy=c, kept=np.array(kept), start=start)
    # One number for how far the two part: the feet (cm) and the legs' joints
    # (degrees), over every step after the key.
    feet = np.abs((e[:, start:, 1:5] - e[:, start:start + 1, 1:5]) - (c[:, start:, 1:5] - c[:, start:start + 1, 1:5]))
    legs = deg(np.abs(e[:, start:, [8 + j for j in LEGS]] - c[:, start:, [8 + j for j in LEGS]]))
    print(f"  apart on average: the feet by {feet.mean():.2f} cm, the legs' joints by {legs.mean():.2f} degrees")
    end = e.shape[1] - 1
    for name, world in (("engine", e), ("copy", c)):
        went = world[:, end, 2] - world[:, start, 2]
        print(f"  {name}: the lead foot went {np.mean(went):+.1f} cm on average, 4 cm or more in {100 * np.mean(went >= 4):.0f}%, "
              f"the hips {np.mean(world[:, end, 0] - world[:, start, 0]):+.1f}")


if __name__ == "__main__":
    main()
