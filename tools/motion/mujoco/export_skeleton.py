"""Writes the MuJoCo copy of the fighter as the engine's own skeleton solver
reads it (`src/skeleton`), and steps of the real MuJoCo to check that solver by.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\export_skeleton.py [--pair FILE] [--out DIR]
        [--seeds N] [--seconds S] [--every K] [--keep src/skeleton/moments.bin]

Reads `pair.xml` (`build_model.py`, default `output/copy/pair.xml`) and writes
into `--out` (default `output/skeleton`):

- `skeleton.txt`: one fighter as MuJoCo compiled it, flat (x forward, z up),
  a line for each body, joint, long muscle, muscle, engine's bone and shape, in metres,
  kilograms, seconds and radians. The second fighter is the first one's
  mirror image, so it needs only its shapes' own touch bits; the script stops
  if the two differ in anything else.
- `steps.bin`: moments of two fighters moved by random commands (standing,
  stepping, punching, falling, lying on each other), each with everything a
  step starts from and what the real MuJoCo made of it, solved far past its
  usual tolerance so that a difference is the copy's and not the solver's
  stopping early. It also prints how far MuJoCo at its usual tolerance lies
  from that, the yardstick for the copy's own differences.
"""

from __future__ import annotations

import argparse
import struct
import time
from pathlib import Path

import mujoco
import numpy as np

HINGE, SLIDE = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)
SPHERE, CAPSULE = int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE)


def num(*values) -> str:
    """Numbers as text that reads back as the same doubles."""
    return " ".join(repr(float(v)) for v in values)


def flat(v) -> tuple[float, float]:
    """A place or way in the picture's plane; it must not leave it."""
    if abs(v[1]) > 1e-12:
        raise SystemExit(f"out of the plane: {v}")
    return float(v[0]), float(v[2])


def turned(quat, v) -> np.ndarray:
    out = np.zeros(3)
    mujoco.mju_rotVecQuat(out, np.asarray(v, dtype=float), np.asarray(quat, dtype=float))
    return out


def same(what: str, a, b, tolerance: float = 1e-9):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or np.any(np.abs(a - b) > tolerance * np.maximum(1.0, np.abs(a))):
        raise SystemExit(f"the second fighter's {what} differ from the first's: {a} {b}")


def skeleton_lines(m: mujoco.MjModel) -> list[str]:
    nb, nj, nu, nt = (m.nbody - 1) // 2, m.njnt // 2, m.nu // 2, m.ntendon // 2
    if m.nv != m.njnt or m.nq != m.njnt or np.any(m.jnt_pos) or np.any(m.dof_frictionloss) or m.neq:
        raise SystemExit("a joint, friction or tie the engine's solver does not know")
    o = m.opt
    if (o.solmix, o.fricmix, o.cone, o.integrator) != (0, 0, 1, 3) or o.noslip_iterations or o.disableflags or o.enableflags:
        raise SystemExit("an option the engine's solver does not know")
    lines = [
        "# One fighter's skeleton as MuJoCo compiled it (tools/motion/mujoco/export_skeleton.py).",
        f"step {num(o.timestep)}",
        f"gravity {num(-o.gravity[2])}",
        f"impratio {num(o.impratio)}",
    ]

    def grip(g: int) -> str:
        return (f"{int(m.geom_condim[g])} {num(*m.geom_friction[g])} {num(*m.geom_solref[g])} {num(*m.geom_solimp[g])}")

    floor = m.geom("floor").id
    lines.append(f"floor {m.geom_contype[floor]} {m.geom_conaffinity[floor]} {grip(floor)}")
    apart = m.body_pos[1 + nb][0] - m.body_pos[1][0]
    lines.append(f"apart {num(apart)}")

    for i in range(1, nb + 1):
        k = i + nb
        parent = int(m.body_parentid[i]) - 1
        if parent >= 0 and abs(m.body_quat[i][0] - 1.0) > 1e-12:
            raise SystemExit("a body turned in its parent")
        # The centre in the body's frame; the turning mass about the axis out
        # of the plane (every body here has the same about each).
        centre = flat(m.body_ipos[i])
        turning = float(m.body_inertia[i][0])
        same("bodies", [m.body_mass[i], *m.body_inertia[i], *m.body_ipos[i]], [m.body_mass[k], *m.body_inertia[k], *m.body_ipos[k]])
        same("give", m.body_invweight0[i], m.body_invweight0[k], 1e-6)
        lines.append(f"body {m.body(i).name} {parent} {num(*flat(m.body_pos[i]))} {num(m.body_mass[i])} {num(*centre)} "
                     f"{num(turning)} {num(*m.body_invweight0[i])}")

    for j in range(nj):
        k = j + nj
        if m.jnt_type[j] == HINGE:
            if tuple(np.round(m.jnt_axis[j], 12)) != (0.0, -1.0, 0.0):
                raise SystemExit("a hinge about another axis")
            way = "turn 0.0 0.0"
        elif m.jnt_type[j] == SLIDE:
            way = f"slide {num(*flat(m.jnt_axis[j]))}"
        else:
            raise SystemExit("a joint of another kind")
        for what in ("jnt_axis", "qpos0", "jnt_stiffness", "qpos_spring", "dof_damping", "dof_armature", "jnt_range",
                     "jnt_actfrcrange", "jnt_solref", "jnt_solimp"):
            same(what, getattr(m, what)[j], getattr(m, what)[k])
        same("dof_invweight0", m.dof_invweight0[j], m.dof_invweight0[k], 1e-6)
        lines.append(
            f"joint {m.joint(j).name} {int(m.jnt_bodyid[j]) - 1} {way} {num(m.qpos0[j])} "
            f"{int(m.jnt_limited[j])} {num(*m.jnt_range[j])} {num(m.jnt_stiffness[j], m.qpos_spring[j], m.dof_damping[j], m.dof_armature[j])} "
            f"{int(m.jnt_actfrclimited[j])} {num(*m.jnt_actfrcrange[j])} {num(m.dof_invweight0[j])} "
            f"{num(*m.jnt_solref[j])} {num(*m.jnt_solimp[j])}")

    for t in range(nt):
        if m.tendon_limited[t] or m.tendon_stiffness[t] or m.tendon_damping[t] or not m.tendon_actfrclimited[t]:
            raise SystemExit("a tendon the engine's solver does not know")
        a, n = m.tendon_adr[t], m.tendon_num[t]
        over = " ".join(f"{int(m.wrap_objid[a + i])} {num(m.wrap_prm[a + i])}" for i in range(n))
        lines.append(f"long_muscle {m.tendon(t).name} {num(m.tendon_armature[t])} {num(*m.tendon_actfrcrange[t])} {n} {over}")

    for i in range(nu):
        k = i + nu
        for what in ("actuator_gainprm", "actuator_biasprm", "actuator_dynprm", "actuator_ctrlrange", "actuator_forcerange"):
            same(what, getattr(m, what)[i], getattr(m, what)[k])
        on = {int(mujoco.mjtTrn.mjTRN_JOINT): "joint", int(mujoco.mjtTrn.mjTRN_TENDON): "long_muscle"}[int(m.actuator_trntype[i])]
        dyn = {int(mujoco.mjtDyn.mjDYN_NONE): 0.0, int(mujoco.mjtDyn.mjDYN_FILTEREXACT): m.actuator_dynprm[i][0]}[int(m.actuator_dyntype[i])]
        gain = m.actuator_gainprm[i][:3] if m.actuator_gaintype[i] == mujoco.mjtGain.mjGAIN_AFFINE else [m.actuator_gainprm[i][0], 0, 0]
        bias = m.actuator_biasprm[i][:3] if m.actuator_biastype[i] == mujoco.mjtBias.mjBIAS_AFFINE else [0, 0, 0]
        if not m.actuator_ctrllimited[i]:
            limits = (-1e300, 1e300)
        else:
            limits = tuple(m.actuator_ctrlrange[i])
        lines.append(f"muscle {m.actuator(i).name} {on} {int(m.actuator_trnid[i][0])} {num(dyn)} {num(*gain)} {num(*bias)} "
                     f"{num(*limits)} {int(m.actuator_forcelimited[i])} {num(*m.actuator_forcerange[i])}")

    # The engine's own bones, by their numbers in a fighter: each one's ends on
    # the body it moves with (`build_model.py`'s sites, and the toes' capsule).
    for i in range(1, nb + 1):
        name = m.body(i).name
        if name.startswith("toes"):
            g = m.geom(name).id
            half = turned(m.geom_quat[g], [0, 0, m.geom_size[g][1]])
            a, b = np.array(m.geom_pos[g]) - half, np.array(m.geom_pos[g]) + half
            if np.linalg.norm(a) > np.linalg.norm(b):
                a, b = b, a
            bone = int(name[4:]) + 1
        else:
            bone = int(name[4:].split("_")[0])
            a, b = (m.site_pos[m.site(f"bone{bone}_{end}").id] for end in "ab")
        lines.append(f"bone {bone} {i - 1} {num(*flat(a))} {num(*flat(b))}")

    # The shapes that can touch anything; the second fighter's bits beside the
    # first's. The first fighter's own lie between the floor and the second's.
    first = [g for g in range(m.ngeom) if 1 <= m.geom_bodyid[g] <= nb]
    second = [g for g in range(m.ngeom) if m.geom_bodyid[g] > nb]
    for g, k in zip(first, second):
        same("shapes", [*m.geom_size[g][:2], *m.geom_pos[g], *m.geom_friction[g]], [*m.geom_size[k][:2], *m.geom_pos[k], *m.geom_friction[k]])
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        at = np.array(m.geom_pos[g])
        if m.geom_type[g] == CAPSULE:
            half = turned(m.geom_quat[g], [0, 0, m.geom_size[g][1]])
        elif m.geom_type[g] == SPHERE:
            half = np.zeros(3)
        else:
            raise SystemExit("a shape of another kind")
        lines.append(f"shape {m.geom(g).name} {int(m.geom_bodyid[g]) - 1} {num(*flat(at - half))} {num(*flat(at + half))} "
                     f"{num(m.geom_size[g][0])} {m.geom_contype[g]} {m.geom_conaffinity[g]} {m.geom_contype[k]} {m.geom_conaffinity[k]} {grip(g)}")
    return lines


ARMS = [[["bone24", "bone25", "bone26"], ["bone31", "bone32", "bone33"]], [["b_bone24", "b_bone25", "b_bone26"], ["b_bone31", "b_bone32", "b_bone33"]]]
BESIDE = [(0, 1), (0, 1)]
STRIKING = [(8, 49), (64, 7)]


def record_steps(m: mujoco.MjModel, out: Path, seeds: int, seconds: float, every: int):
    """Two fighters moved by random commands; every `every`th step's start and
    end written out."""
    exact = mujoco.MjModel.from_xml_path(str(args_pair))
    exact.opt.tolerance = 1e-16
    exact.opt.ls_tolerance = 1e-6
    exact.opt.iterations = 200
    exact.opt.ls_iterations = 200
    usual = mujoco.MjData(m)
    d = mujoco.MjData(exact)
    arms = [[[exact.geom(n).id for n in arm] for arm in fighter] for fighter in ARMS]
    aims = np.array([exact.qpos0[exact.actuator_trnid[i][0]] if exact.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT else 0.0 for i in range(exact.nu)])
    toes = np.array([("toes" in exact.actuator(i).name) for i in range(exact.nu)])
    aims[toes] = 0.0
    records, off_v, off_q, contacts, touching = [], [], [], [], 0

    def set_arms(striking):
        for f in range(2):
            for a in range(2):
                bits = STRIKING[f] if striking[f][a] else BESIDE[f]
                for g in arms[f][a]:
                    for model in (exact, m):
                        model.geom_contype[g], model.geom_conaffinity[g] = bits
                        # MuJoCo passes over two bodies whose bits, as it loaded them,
                        # cannot touch (`pair_env.PairPractice.arm_strikes`).
                        body = model.geom_bodyid[g]
                        on = np.flatnonzero(model.geom_bodyid == body)
                        model.body_contype[body] = np.bitwise_or.reduce(model.geom_contype[on])
                        model.body_conaffinity[body] = np.bitwise_or.reduce(model.geom_conaffinity[on])

    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(exact, d)
        # Nearer or farther apart, some thrown up a little and turned.
        d.qpos[0] = rng.uniform(-0.1, 0.45)
        d.qpos[exact.njnt // 2] = rng.uniform(-0.1, 0.45)
        if seed % 3 == 2:
            d.qpos[1] = rng.uniform(0.0, 0.3)
            d.qpos[2] = rng.uniform(-1.5, 1.5)
        for i in range(exact.nu):
            if exact.actuator_actadr[i] >= 0:
                d.act[exact.actuator_actadr[i]] = aims[i]
        striking = np.zeros((2, 2), dtype=bool)
        set_arms(striking)
        wild = rng.uniform(0.05, 0.9)
        d.ctrl[:] = aims
        steps = int(seconds / exact.opt.timestep)
        for step in range(steps):
            if step % 8 == 0 and step > 0:
                span = exact.actuator_ctrlrange[:, 1] - exact.actuator_ctrlrange[:, 0]
                d.ctrl[:] = np.clip(aims + wild * span * rng.uniform(-0.5, 0.5, exact.nu), exact.actuator_ctrlrange[:, 0], exact.actuator_ctrlrange[:, 1])
                for i in np.flatnonzero(toes):
                    if exact.actuator_dyntype[i]:
                        d.ctrl[i] = rng.uniform(0, 1)
                striking = rng.random((2, 2)) < 0.6
                set_arms(striking)
            keep = step % every == every - 1
            if keep:
                before = np.concatenate([striking.reshape(-1).astype(float), d.qpos, d.qvel, d.act, d.ctrl, d.qacc_warmstart])
                usual.qpos[:], usual.qvel[:], usual.act[:], usual.ctrl[:] = d.qpos, d.qvel, d.act, d.ctrl
                usual.qacc_warmstart[:] = d.qacc_warmstart
                mujoco.mj_step(m, usual)
            mujoco.mj_step(exact, d)
            if keep:
                off_v.append(np.abs(usual.qvel - d.qvel).max())
                off_q.append(np.abs(usual.qpos - d.qpos).max())
                contacts.append(d.ncon)
                touching += any(exact.geom_bodyid[c.geom1] > 0 for c in d.contact)
                records.append(np.concatenate([before, d.qpos, d.qvel, d.act, d.qacc, d.qfrc_bias, d.qfrc_smooth, d.qfrc_constraint,
                                               [d.ncon, d.nefc]]))
    table = np.array(records)
    with open(out / "steps.bin", "wb") as f:
        f.write(struct.pack("<II", *table.shape))
        f.write(table.astype("<f8").tobytes())
    if args.keep:
        # What a step starts from (the arms, the joints and their speeds, the
        # muscles switched and told) and the speeds MuJoCo ends it with.
        starts = 4 + 2 * m.nq + m.na + m.nu
        after = starts + m.nv + m.nq
        rows = table[np.linspace(0, len(table) - 1, args.keep_moments).round().astype(int)]
        kept = np.concatenate([rows[:, :starts], rows[:, after:after + m.nv]], axis=1)
        with open(args.keep, "wb") as f:
            f.write(struct.pack("<II", *kept.shape))
            f.write(kept.astype("<f8").tobytes())
        print(f"{len(kept)} of them, their starts and speeds after alone -> {args.keep}")
    print(f"{len(records)} steps -> {out / 'steps.bin'}; contacts {np.mean(contacts):.1f} on average, {max(contacts)} at most, "
          f"the fighters touching in {touching}")
    print(f"MuJoCo at its usual tolerance against itself solved exactly, over one step: speeds {np.median(off_v):.2e} (middle), "
          f"{np.max(off_v):.2e} (most); places {np.median(off_q):.2e}, {np.max(off_q):.2e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pair", type=Path, default=Path("output/copy/pair.xml"))
    parser.add_argument("--out", type=Path, default=Path("output/skeleton"))
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--every", type=int, default=12)
    parser.add_argument("--keep", type=Path, help="also write a few of the steps, briefly, for the engine's own test (src/skeleton/moments.bin)")
    parser.add_argument("--keep-moments", type=int, default=40)
    args = parser.parse_args()
    args_pair = args.pair
    args.out.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(args.pair))
    lines = skeleton_lines(model)
    (args.out / "skeleton.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(lines)} lines -> {args.out / 'skeleton.txt'}")
    began = time.time()
    record_steps(model, args.out, args.seeds, args.seconds, args.every)
    print(f"{time.time() - began:.1f} s")
