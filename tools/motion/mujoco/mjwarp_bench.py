"""Times the pairs' physics on the GPU with MuJoCo Warp (MJWarp), against CPU MuJoCo, on states of
real practice (`mjwarp_states.py`), and checks how far the GPU's results lie from the CPU's.

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\mjwarp_bench.py [--folder output\\mujoco_firm]
        [--states output\\mujoco\\mjwarp_states.npz] [--worlds 1024,2048,4096,8192] [--actions 20]
        [--rules] [--restore] [--dense] [--cpu-procs 1,8,16] [--compare 256]

Its environment is `.venv_mjwarp` in the main checkout (`uv venv .venv_mjwarp --python 3.12`, then
`uv pip install --python .venv_mjwarp\\Scripts\\python.exe --compile-bytecode mujoco-warp`), kept
apart from `.venv_mujoco`, which every gym session uses. Its first run compiles MJWarp's kernels
for the model (about 85 s), cached afterwards (about 1.5 s) until the model's make-up changes.

A world is one pair world (two fighters); an action is 8 physics steps and gives 2 samples, so
samples a second = world physics steps a second / 4, the physics alone (no practice rules, no AI).
- Each world gets a recorded state and that world's own model values (masses and turning masses,
  servo gains and biases, the muscle time, the soles' grip, each joint's strength range), all of
  which MJWarp lets differ from world to world (`put_model(batch_sizes=...)`).
- MJWarp fixes the pairs of geoms that may touch as it loads the model, so the model is loaded
  with every pair any recorded world lets touch, and `--rules` switches the arms' contacts per
  world with a contact filter (`arm_filter`, as `PairPractice.arm_strikes` does on the CPU).
- `--rules` also writes each joint's strength range before every physics step from its speed and
  its muscles switching on (`muscle_rule`, a stand-in for `PairPractice.step`'s rule: the
  strengths are the meta's, not each try's).
- `--restore` starts every action from the recorded states again, so a long timing keeps meeting
  practice's own states (the solver's 4 to 5 iterations a step) rather than drifting open loop.
- `--cpu-procs` times CPU `mj_step` on the same states in that many processes at once.
- `--compare N` steps N states 1 and 4 actions on the CPU (float64) and the GPU (float32) and sets
  the gap beside the CPU's own for a nudge of 1e-6 in the start.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

BATCHED = ("body_mass", "body_inertia", "actuator_gainprm", "actuator_biasprm", "actuator_dynprm",
           "geom_friction", "jnt_actfrcrange")
CONTACTS = ("geom_contype", "geom_conaffinity", "body_contype", "body_conaffinity")
DATA = ("qpos", "qvel", "act", "ctrl", "qfrc_applied", "xfrc_applied")
STEPS_PER_ACTION = 8


def _kernels():
    """The GPU stand-ins, made only where Warp is (the CPU workers import none of it)."""
    import warp as wp

    hill, stretched_most, stretched_at = wp.constant(0.25), wp.constant(1.4), wp.constant(0.4)
    on_seconds, off_seconds = wp.constant(0.015), wp.constant(0.05)

    @wp.func
    def speed_strength(v: float) -> float:
        # fighter_env.speed_strength: Hill's hyperbola shortening, stronger stretched.
        if v >= 0.0:
            if v >= 1.0:
                return 0.0
            return (1.0 - v) / (1.0 + v / hill)
        short = (stretched_at - wp.min(-v, stretched_at)) / stretched_at
        return stretched_most - (stretched_most - 1.0) * short * short

    @wp.kernel
    def muscle_rule(qvel: wp.array2d(dtype=float), force: wp.array2d(dtype=float), dofadr: wp.array(dtype=int),
                    servo: wp.array(dtype=int), speed: wp.array(dtype=int), jnt: wp.array(dtype=int),
                    fastest: wp.array(dtype=float), speed_on: wp.array(dtype=int), switching: wp.array(dtype=int),
                    up: wp.array(dtype=float), down: wp.array(dtype=float), h: float,
                    act_up: wp.array2d(dtype=float), act_down: wp.array2d(dtype=float),
                    frcrange: wp.array2d(dtype=wp.vec2)):
        w, j = wp.tid()
        v = float(0.0)
        if speed_on[j] != 0:
            v = qvel[w, dofadr[j]] / fastest[j]
        a_up = float(1.0)
        a_down = float(1.0)
        if switching[j] != 0:
            wanted = force[w, servo[j]] + force[w, speed[j]]
            ask_up = wp.clamp(wanted / up[j], 0.0, 1.0)
            ask_down = wp.clamp(-wanted / down[j], 0.0, 1.0)
            a_up = act_up[w, j]
            a_down = act_down[w, j]
            t_up = off_seconds
            if ask_up > a_up:
                t_up = on_seconds
            t_down = off_seconds
            if ask_down > a_down:
                t_down = on_seconds
            a_up = a_up + (ask_up - a_up) * wp.min(h / t_up, 1.0)
            a_down = a_down + (ask_down - a_down) * wp.min(h / t_down, 1.0)
            act_up[w, j] = a_up
            act_down[w, j] = a_down
        frcrange[w, jnt[j]] = wp.vec2(-down[j] * speed_strength(-v) * a_down, up[j] * speed_strength(v) * a_up)

    @wp.kernel
    def arm_filter(nacon: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), worldid: wp.array(dtype=int),
                   contype: wp.array2d(dtype=int), conaffinity: wp.array2d(dtype=int), ctype: wp.array(dtype=int)):
        # A contact is solved only where its world's own contype and conaffinity let it touch.
        c = wp.tid()
        if c >= nacon[0]:
            return
        g = geom[c]
        w = worldid[c]
        if (contype[w, g[0]] & conaffinity[w, g[1]]) == 0 and (contype[w, g[1]] & conaffinity[w, g[0]]) == 0:
            ctype[c] = ctype[c] & ~1  # off ContactType.CONSTRAINT

    return muscle_rule, arm_filter


def load(folder: Path, states, dense: bool = False):
    import mujoco

    mjm = mujoco.MjModel.from_xml_path(str(folder / "pair.xml"))
    if dense:
        mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    for name in CONTACTS:
        getattr(mjm, name)[:] = np.bitwise_or.reduce(states[f"m_{name}"], axis=0)
    return mjm


def joint_tables(mjm, folder: Path):
    import warp as wp

    meta = json.loads((folder / "fighter_meta.json").read_text())
    rows = {k: [] for k in ("dofadr", "servo", "speed", "jnt", "fastest", "speed_on", "switching", "up", "down")}
    for prefix in ("", "b_"):
        for i, name in enumerate(meta["hinge_names"]):
            j = mjm.joint(prefix + name).id
            rows["jnt"].append(j)
            rows["dofadr"].append(int(mjm.jnt_dofadr[j]))
            rows["servo"].append(mjm.actuator(prefix + name + "_servo").id)
            rows["speed"].append(mjm.actuator(prefix + name + "_speed").id)
            rows["fastest"].append(meta["fastest"][i])
            rows["speed_on"].append(int(i in meta["speed_strength_joints"]))
            rows["switching"].append(int(i in meta["switching_joints"]))
            rows["up"].append(meta["strength_up"][i])
            rows["down"].append(meta["strength_down"][i])
    return {k: wp.array(np.array(v, dtype=np.float32 if k in ("fastest", "up", "down") else np.int32))
            for k, v in rows.items()}


def gpu_worlds(mjm, states, pick, nconmax: int, njmax: int, folder: Path, muscles: bool, contact_filter: bool):
    """MJWarp's model and data for the recorded states `pick`, and what runs before each step."""
    import mujoco_warp as mjw
    import warp as wp

    muscle_rule, arm_filter = _kernels()
    n = len(pick)
    m = mjw.put_model(mjm, batch_sizes={name: n for name in BATCHED})
    d = mjw.make_data(mjm, nworld=n, nconmax=nconmax, njmax=njmax)
    for name in BATCHED:
        getattr(m, name).assign(states[f"m_{name}"][pick].astype(np.float32))
    for name in DATA:
        getattr(d, name).assign(states[f"d_{name}"][pick].astype(np.float32))
    if contact_filter:
        contype = wp.array(states["m_geom_contype"][pick].astype(np.int32))
        conaffinity = wp.array(states["m_geom_conaffinity"][pick].astype(np.int32))

        def contactfilter(m_, d_):
            wp.launch(arm_filter, dim=d_.naconmax,
                      inputs=[d_.nacon, d_.contact.geom, d_.contact.worldid, contype, conaffinity, d_.contact.type])

        m.callback.contactfilter = contactfilter
    before = None
    if muscles:
        tables = joint_tables(mjm, folder)
        act_up, act_down = wp.ones((n, 32), dtype=float), wp.ones((n, 32), dtype=float)
        h = float(mjm.opt.timestep)

        def before():
            wp.launch(muscle_rule, dim=(n, 32),
                      inputs=[d.qvel, d.actuator_force, tables["dofadr"], tables["servo"], tables["speed"],
                              tables["jnt"], tables["fastest"], tables["speed_on"], tables["switching"],
                              tables["up"], tables["down"], h, act_up, act_down, m.jnt_actfrcrange])
    return m, d, before


def time_gpu(mjm, states, n: int, args, rng, rules: bool) -> dict:
    import mujoco_warp as mjw
    import warp as wp

    pick = rng.integers(0, len(states["ncon"]), n)
    m, d, before = gpu_worlds(mjm, states, pick, args.nconmax, args.njmax, args.folder, rules, rules)
    saved = {name: wp.clone(getattr(d, name)) for name in DATA} if args.restore else {}

    def action():
        for name, array in saved.items():
            wp.copy(getattr(d, name), array)
        for _ in range(STEPS_PER_ACTION):
            if before is not None:
                before()
            mjw.step(m, d)

    with wp.ScopedCapture() as capture:
        action()
    wp.capture_launch(capture.graph)
    wp.synchronize()
    began = time.perf_counter()
    for _ in range(args.actions):
        wp.capture_launch(capture.graph)
    wp.synchronize()
    seconds = time.perf_counter() - began
    niter, nefc, nacon = [], [], []
    for _ in range(4):  # what the solver met (reading waits on the GPU, so this is not timed)
        wp.capture_launch(capture.graph)
        niter.append(d.solver_niter.numpy())
        nefc.append(d.nefc.numpy())
        nacon.append(int(d.nacon.numpy()[0]))
    niter, nefc = np.concatenate(niter), np.concatenate(nefc)
    steps = n * STEPS_PER_ACTION * args.actions
    return {"worlds": n, "rules": rules, "world_steps_a_second": round(steps / seconds),
            "samples_a_second": round(steps / seconds / 4), "ms_an_action": round(1e3 * seconds / args.actions, 2),
            "solver_iterations": [round(float(niter.mean()), 2), int(niter.max())],
            "constraint_rows": [round(float(nefc.mean()), 1), int(nefc.max())],
            "contacts_a_world": round(float(np.mean(nacon)) / n, 2),
            "overflowed_worlds": int(np.count_nonzero(d.overflow.numpy())),
            "nan_worlds": int(np.count_nonzero(np.isnan(d.qpos.numpy()).any(axis=1)))}


def set_cpu(model, data, states, i: int) -> None:
    import mujoco

    for name in BATCHED + CONTACTS:
        getattr(model, name)[:] = states[f"m_{name}"][i]
    mujoco.mj_resetData(model, data)
    for name in DATA:
        getattr(data, name)[:] = states[f"d_{name}"][i]


def _cpu_worker(folder: str, states_path: str, seconds: float, offset: int, start, out) -> None:
    import mujoco

    states = dict(np.load(states_path))
    model = mujoco.MjModel.from_xml_path(str(Path(folder) / "pair.xml"))
    data = mujoco.MjData(model)
    n, steps, busy, i = len(states["ncon"]), 0, 0.0, offset
    start.wait()
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        set_cpu(model, data, states, i % n)
        began = time.perf_counter()
        for _ in range(STEPS_PER_ACTION):
            mujoco.mj_step(model, data)
        busy += time.perf_counter() - began
        steps += STEPS_PER_ACTION
        i += 1
    out.put((steps, busy))


def time_cpu(folder: Path, states_path: Path, procs: int, seconds: float) -> dict:
    start, out = mp.Barrier(procs + 1), mp.Queue()
    workers = [mp.Process(target=_cpu_worker, args=(str(folder), str(states_path), seconds, 997 * w, start, out))
               for w in range(procs)]
    for w in workers:
        w.start()
    start.wait()
    results = [out.get() for _ in workers]
    for w in workers:
        w.join()
    steps = sum(r[0] for r in results)
    busy = sum(r[1] for r in results) / procs
    return {"cpu_processes": procs, "world_steps_a_second": round(steps / busy),
            "samples_a_second": round(steps / busy / 4), "us_a_world_step": round(1e6 * busy * procs / steps, 1)}


def compare(mjm, folder: Path, states, count: int, rng, actions: int) -> dict:
    import mujoco
    import mujoco_warp as mjw

    pick = rng.choice(len(states["ncon"]), count, replace=False)
    model = mujoco.MjModel.from_xml_path(str(folder / "pair.xml"))
    data = mujoco.MjData(model)
    cpu, nudged = [], []
    for i in pick:
        for kept, nudge in ((cpu, 0.0), (nudged, 1e-6)):
            set_cpu(model, data, states, i)
            data.qpos[:] += nudge * rng.standard_normal(model.nq)
            for _ in range(STEPS_PER_ACTION * actions):
                mujoco.mj_step(model, data)
            kept.append(data.qpos.copy())
    m, d, _ = gpu_worlds(mjm, states, pick, 32, 128, folder, muscles=False, contact_filter=True)
    for _ in range(STEPS_PER_ACTION * actions):
        mjw.step(m, d)
    gpu = d.qpos.numpy().astype(np.float64)
    cpu, nudged = np.array(cpu), np.array(nudged)
    hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
              and not model.joint(j).name.endswith("root_turn")]
    qadr = model.jnt_qposadr[hinges]
    hips = np.array([model.jnt_qposadr[model.joint(n).id] for n in ("root_x", "b_root_x")])

    def gap(a, b):
        joints, x = np.abs(a[:, qadr] - b[:, qadr]), np.abs(a[:, hips] - b[:, hips])
        return {"joint_rad_median": float(f"{np.median(joints):.3g}"),
                "joint_rad_99%": float(f"{np.percentile(joints, 99):.3g}"),
                "joint_rad_max": float(f"{joints.max():.3g}"), "hips_mm_max": float(f"{1e3 * x.max():.3g}")}

    return {"actions": actions, "gpu_against_cpu": gap(gpu, cpu), "cpu_nudged_1e-6": gap(nudged, cpu)}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--folder", type=Path, default=Path("output/mujoco_firm"))
    p.add_argument("--states", type=Path, default=Path("output/mujoco/mjwarp_states.npz"))
    p.add_argument("--worlds", default="1024,2048,4096,8192")
    p.add_argument("--actions", type=int, default=20, help="actions timed a world count (8 physics steps each)")
    p.add_argument("--nconmax", type=int, default=24, help="contacts held a world")
    p.add_argument("--njmax", type=int, default=96, help="constraint rows held a world")
    p.add_argument("--rules", action="store_true", help="also time with the muscle rule and the arms' contact filter")
    p.add_argument("--restore", action="store_true", help="each action starts from the recorded states again")
    p.add_argument("--dense", action="store_true", help="dense constraint Jacobian (slower here)")
    p.add_argument("--cpu-procs", default="", help="time CPU mj_step in these many processes, e.g. 1,8,16")
    p.add_argument("--cpu-seconds", type=float, default=10.0)
    p.add_argument("--compare", type=int, default=0, help="compare GPU and CPU on this many states")
    args = p.parse_args()
    states = dict(np.load(args.states))
    for procs in [int(x) for x in args.cpu_procs.split(",") if x]:
        print(json.dumps(time_cpu(args.folder, args.states, procs, args.cpu_seconds)), flush=True)
    worlds = [int(x) for x in args.worlds.split(",") if x]
    if not (worlds or args.compare):
        return
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    wp.config.quiet = True
    wp.config.log_level = wp.LOG_WARNING  # no line for each kernel module loaded
    wp.init()
    mjm = load(args.folder, states, args.dense)
    print(f"{wp.get_device().name}; mujoco {mujoco.__version__}, mujoco_warp {mjw.__version__}, "
          f"warp {wp.config.version}; jacobian {'dense' if args.dense else 'sparse'}", flush=True)
    rng = np.random.default_rng(7)
    for actions in (1, 4) if args.compare else ():
        print(json.dumps(compare(mjm, args.folder, states, args.compare, rng, actions)), flush=True)
    for n in worlds:
        for rules in (False, True) if args.rules else (False,):
            print(json.dumps(time_gpu(mjm, states, n, args, rng, rules)), flush=True)


if __name__ == "__main__":
    main()
