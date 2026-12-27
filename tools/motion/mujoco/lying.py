"""Fighters lying on the floor, for practice that goes on after a fall
(`pair_env.RISES`, `ppo.py --rises`): a share of its tries begins with a
fighter lying, so that the AI meets the floor far more often than it falls.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\lying.py COPY [--count 1024] [--sheet OUT.png]

`lying_pool(COPY)` gives `COUNT` ways of lying, made once for a copy and kept
in its folder (`lying.npz`): the copy dropped limp from a hand's height, each
joint anywhere in the middle `SPREAD` of its range and its whole body at any
angle, left until it lies still. Nobody chose or recorded them. Beside them it
keeps as many ways of being halfway up (`halfway`): the same random postures,
leaning no further than `LEAN`, set on the floor and let go at once, so that a
fighter still learning meets what comes after the floor, its feet under it, and
how standing pays, from the first minute, and works its way back down to lying
(a reverse curriculum: Florensa et al. 2017). The practice on the CPU and on the
GPU draw from the same ones. The command makes them if they are not there yet
and tells how they lie; `--sheet` draws some of them (`--halfway` those).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fighter_env import Fighter  # noqa: E402

COUNT = 1024
# How much of each joint's range, about its middle, a fighter is dropped with,
# and how far each of the back's two long muscles is bent at most (radians).
SPREAD, BEND = 0.8, 0.4
# How high the lowest part of it is dropped from (m), how long it is left (s) and
# how still it must lie then (the fastest joint, rad/s), or it is left as long again.
DROP, LEFT, STILL, MOST_LEFT = 0.10, 1.5, 0.3, 6.0
# How far from upright one halfway up leans at most (radians).
LEAN = 1.2


def drop(folder: Path, seeds) -> tuple[list, list, list]:
    """One way of lying for each of `seeds`: its joints' places (without its
    place along the floor), and whether it lies on its front; and one way of
    being halfway up."""
    f = Fighter(folder)
    m, d = f.model, f.data
    # The sparring partner of the copy alone is out of the way, and the fighter limp.
    for g in range(m.ngeom):
        if m.geom(g).name.startswith("partner"):
            m.geom_contype[g] = m.geom_conaffinity[g] = 0
    m.jnt_actfrcrange[f.jids[f.single]] = 0.0
    if m.ntendon:
        m.tendon_actfrcrange[:] = 0.0
    if f.shoulders is not None:
        # Nothing pushes its shoulders; what lies about them slows them.
        m.dof_damping[f.seat_v[:2]] = f.shoulders.slow
    own = [g for g in range(m.ngeom) if m.geom(g).name.startswith(("bone", "back", "sole"))]
    _names, places = fighter_joints(m)
    turn = m.jnt_qposadr[m.joint("root_turn").id]
    lying, front, halfway = [], [], []
    low, high = f.ranges[f.single].T
    middle, half = (low + high) / 2.0, SPREAD * (high - low) / 2.0
    for seed in seeds:
        r = np.random.default_rng(seed)
        def posed(lean: float, height: float) -> None:
            f.reset_stance()
            d.qpos[f.qadr[f.single]] = middle + half * r.uniform(-1.0, 1.0, len(half))
            for muscle in f.long.values():
                d.qpos[muscle.qadr] = muscle.now + BEND * r.uniform(-1.0, 1.0) * muscle.share
            d.qpos[turn] = r.uniform(-lean, lean)
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
            lowest = min(float(d.geom_xpos[g][2] - m.geom_size[g][0]
                               - (abs(d.geom_xmat[g].reshape(3, 3)[2, 2]) * m.geom_size[g][1]
                                  if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0)) for g in own)
            d.qpos[f.root_z] += height - lowest

        posed(LEAN, 0.0)
        halfway.append(d.qpos[places].copy())
        posed(math.pi, DROP)
        left = 0.0
        while left < MOST_LEFT:
            mujoco.mj_step(m, d, int(round(LEFT / m.opt.timestep)))
            left += LEFT
            if np.abs(d.qvel).max() < STILL:
                break
        if not np.all(np.isfinite(d.qpos)):
            raise RuntimeError(f"the copy dropped with seed {seed} broke")
        # The whole turns its body made falling are taken back.
        q = d.qpos[places].copy()
        at = places.index(turn)
        q[at] = (q[at] + math.pi) % (2.0 * math.pi) - math.pi
        lying.append(q)
        front.append(f.leans()[1] > 0.0)
    return lying, front, halfway


def fighter_joints(m, prefix: str = "") -> tuple[list[str], list[int]]:
    """The names (without `prefix`) of a fighter's joints but its place along
    the floor, and where each stands among the positions."""
    names = []
    for j in range(m.njnt):
        name = m.joint(j).name
        theirs = name.startswith("b_") if prefix == "" else not name.startswith(prefix)
        if theirs or name.startswith("partner") or name == prefix + "root_x":
            continue
        names.append(name[len(prefix):])
    return names, [int(m.jnt_qposadr[m.joint(prefix + name).id]) for name in names]


def lying_pool(folder: Path, count: int = COUNT) -> dict:
    """`count` ways of lying for the copy in `folder` (module text): `names`
    the joints, `qpos` a row each of their places, `front` whether each lies on
    its front, and `halfway` as many ways of being halfway up."""
    path = Path(folder) / "lying.npz"
    if path.exists():
        kept = np.load(path, allow_pickle=False)
        if len(kept["qpos"]) == count and "halfway" in kept:
            return {name: kept[name] for name in ("names", "qpos", "front", "halfway")}
    cores = max(1, (os.cpu_count() or 2) - 2)
    parts = [range(start, count, cores) for start in range(cores)]
    with ThreadPoolExecutor(cores) as pool:
        done = list(pool.map(lambda part: drop(Path(folder), part), parts))
    names, _ = fighter_joints(mujoco.MjModel.from_xml_path(str(Path(folder) / "fighter.xml")))
    rows, front, up = [None] * count, [False] * count, [None] * count
    for part, (lying, on_front, halfway) in zip(parts, done):
        for at, q, way, half in zip(part, lying, on_front, halfway):
            rows[at], front[at], up[at] = q, way, half
    made = {"names": np.array(names), "qpos": np.array(rows), "front": np.array(front), "halfway": np.array(up)}
    np.savez(path, **made)
    return made


def sheet(folder: Path, made: dict, out: Path, rows: int = 4, columns: int = 6) -> None:
    """Draws the first ways of lying, a picture each."""
    from PIL import Image

    f = Fighter(folder)
    m, d = f.model, f.data
    _, places = fighter_joints(m)
    for g in range(m.ngeom):
        if m.geom(g).name.startswith("partner"):
            m.geom_rgba[g][3] = 0.0
    width, height = 360, 150
    renderer = mujoco.Renderer(m, height, width)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = 90.0, -2.0, 2.2
    whole = Image.new("RGB", (columns * width, rows * height))
    for k in range(rows * columns):
        f.reset_stance()
        d.qpos[places] = made["qpos"][k]
        mujoco.mj_forward(m, d)
        camera.lookat[:] = (float(d.qpos[f.root_x]), 0.0, 0.3)
        renderer.update_scene(d, camera)
        whole.paste(Image.fromarray(renderer.render()), (k % columns * width, k // columns * height))
    whole.save(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=COUNT)
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--halfway", action="store_true", help="draw the ways of being halfway up")
    args = parser.parse_args()
    made = lying_pool(args.folder, args.count)
    f = Fighter(args.folder)
    _, places = fighter_joints(f.model)
    hips, chest = [], []
    for q in made["qpos"]:
        f.data.qpos[places] = q
        mujoco.mj_kinematics(f.model, f.data)
        hips.append(f.own(f.pelvis[1])[1])
        chest.append(math.degrees(f.leans()[1]))
    print(f"{len(made['qpos'])} ways of lying ({args.folder / 'lying.npz'}): {100 * made['front'].mean():.0f}% on the "
          f"front; hips {np.median(hips):.2f} body heights up at the middle, {np.max(hips):.2f} at the most; the chest "
          f"leaning {np.percentile(np.abs(chest), 5):.0f} degrees or more in 19 of 20")
    if args.sheet:
        sheet(args.folder, {**made, "qpos": made["halfway"]} if args.halfway else made, args.sheet)
        print(f"drew the first ones: {args.sheet}")


if __name__ == "__main__":
    main()
