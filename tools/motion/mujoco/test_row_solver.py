"""Checks the practice's constraint solver (`row_solver.RowSolver`) against MuJoCo's own, moment by
moment: `PairPractice` worlds play with an AI on the CPU, each physics step's problem and MuJoCo's
answer to it (double precision) are kept, and the row solver answers the same problems.

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\test_row_solver.py --policy RUN\\policy.pt
        [--folder output\\mujoco_firm] [--worlds 8] [--actions 60] [--device cpu]

Prints how far each moment's worst joint ends up from MuJoCo's after the step, in radians, and fails
past `MOST`: solved as in practice, then each as a crowded world and as a heap is, then with the rows kept that cannot
matter, so that the kernels for the rare worlds and their widest contacts are checked on every moment too. As a yardstick, the same for the accelerations with no constraint at all, which only the
single precision of M's factor sets apart. `--device cpu` needs no graphics card; `test_pair_gpu.py
--lockstep` checks the whole practice with the solver in it, on the card. About half a minute."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair_env as pe  # noqa: E402

# How far a joint may end up from MuJoCo's after a step (radians): the median moment, and all of them.
# Written down with what the solver gave on 2026-12-27 on 2,400 moments: 6e-7, and 2.5e-5 at most.
MIDDLE, MOST = 1e-5, 5e-4
ELLIPTIC = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)


def record(folder: Path, policy: Path, worlds: int, actions: int) -> tuple[mujoco.MjModel, list[dict]]:
    """Moments of `worlds` practising pairs, one action in four, as `mj_step2` met them and left them."""
    import test_pair_gpu

    play = test_pair_gpu.PolicyActions(policy, 5)
    pairs = [pe.PairPractice(folder, 900 + i, vary=True, punches=True, pay="hard") for i in range(worlds)]
    kept, real, keep = [], mujoco.mj_step2, SimpleNamespace(on=False)

    def step2(m, d):
        if not keep.on:
            return real(m, d)
        mass = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, mass)
        rows = np.zeros((d.nefc, m.nv))
        for i in range(d.nefc):
            at, n = d.efc_J_rowadr[i], d.efc_J_rownnz[i]
            rows[i, d.efc_J_colind[at:at + n]] = d.efc_J[at:at + n]
        moment = dict(mass=mass, J=rows, D=d.efc_D.copy(), aref=d.efc_aref.copy(), loss=d.efc_frictionloss.copy(),
                      type=d.efc_type.copy(), id=d.efc_id.copy(), before=d.qacc_warmstart.copy(),
                      dim=d.contact.dim.copy(), friction=d.contact.friction.copy(), at=d.contact.efc_address.copy())
        real(m, d)
        moment.update(smooth=d.qacc_smooth.copy(), qacc=d.qacc.copy(), rounds=int(d.solver_niter[0]))
        kept.append(moment)

    mujoco.mj_step2 = step2
    try:
        obs = np.concatenate([pair.reset() for pair in pairs])
        for action in range(actions):
            keep.on = action % 4 == 3
            asked = play(obs).reshape(worlds, 2, -1)
            seen = []
            for w, pair in enumerate(pairs):
                got = pair.step(asked[w])
                seen.append(pair.reset() if pair.over else got[0])
            obs = np.concatenate(seen)
    finally:
        mujoco.mj_step2 = real
    return pairs[0].model, kept


def as_warp(m: mujoco.MjModel, moments: list[dict], device: str) -> SimpleNamespace:
    """The moments as MJWarp's arrays hold them: a world each, its rows sparse, their joints listed from
    a chain's end to the hips."""
    import warp as wp

    from row_solver import mjw

    worlds, most = len(moments), max(max(len(r["D"]) for r in moments), 1)
    adr, nnz, col = m.M_rowadr, m.M_rownnz, m.M_colind
    chain = lambda k: list(col[adr[k]:adr[k] + nnz[k]][::-1])  # noqa: E731
    f = lambda *shape: np.zeros((worlds,) + shape, dtype=np.float32)  # noqa: E731
    i = lambda *shape: np.zeros((worlds,) + shape, dtype=np.int32)  # noqa: E731
    wide = most * 2 * int(nnz.max())
    touches = max(sum(len(r["dim"]) for r in moments), 1)
    a = SimpleNamespace(M=f(m.nC), smooth=f(m.nv), before=f(m.nv), nefc=i(), type=i(most), id=i(most), D=f(most), aref=f(most),
                        frictionloss=f(most), J_rownnz=i(most), J_rowadr=i(most), J_colind=i(1, wide), J=f(1, wide),
                        friction=np.zeros((touches, 5), dtype=np.float32), at=np.full((touches, 6), -1, dtype=np.int32))
    second = int(m.tree_dofadr[1]) if m.ntree > 1 else m.nv
    base = 0
    for w, r in enumerate(moments):
        n = len(r["D"])
        for k in range(m.nv):
            row = slice(adr[k], adr[k] + nnz[k])
            a.M[w, row] = r["mass"][k, col[row]]
        a.smooth[w], a.before[w], a.nefc[w] = r["mass"] @ r["smooth"], r["before"], n
        a.type[w, :n], a.D[w, :n], a.aref[w, :n], a.frictionloss[w, :n] = r["type"], r["D"], r["aref"], r["loss"]
        a.id[w, :n] = r["id"] + base * (r["type"] == ELLIPTIC)
        for c, dim in enumerate(r["dim"]):
            a.friction[base + c] = r["friction"][c]
            if r["at"][c] >= 0:
                a.at[base + c, :dim] = r["at"][c] + np.arange(dim)
        end = 0
        for e in range(n):
            touching = r["type"][e] == ELLIPTIC
            together = slice(r["at"][r["id"][e]], r["at"][r["id"][e]] + r["dim"][r["id"][e]]) if touching else slice(e, e + 1)
            moved = np.flatnonzero(np.abs(r["J"][together]).max(axis=0))
            ends = [k.max() for k in (moved[moved >= second], moved[moved < second]) if len(k)]
            cols = sum((chain(k) for k in ends), []) if touching else list(moved)
            a.J_rownnz[w, e], a.J_rowadr[w, e] = len(cols), end
            a.J_colind[w, 0, end:end + len(cols)], a.J[w, 0, end:end + len(cols)] = cols, r["J"][e, cols]
            end += len(cols)
        base += len(r["dim"])
    out = {name: wp.array(value, device=device) for name, value in vars(a).items() if name != "friction"}
    return SimpleNamespace(**out, friction=wp.array(a.friction, dtype=mjw._src.types.vec5, device=device), rows=most)


def check(folder: Path, policy: Path, worlds: int, actions: int, device: str) -> int:
    import warp as wp

    from row_solver import RowSolver

    began = time.perf_counter()
    m, moments = record(folder, policy, worlds, actions)
    a = as_warp(m, moments, device)
    made = lambda *shape, dtype=float: wp.zeros((len(moments),) + shape, dtype=dtype, device=device)  # noqa: E731
    x, mx, pull, force, rounds = made(m.nv), made(m.nv), made(m.nv), made(a.rows), made(dtype=int)
    efc = SimpleNamespace(type=a.type, id=a.id, aref=a.aref, D=a.D, frictionloss=a.frictionloss, J_rownnz=a.J_rownnz,
                          J_rowadr=a.J_rowadr, J_colind=a.J_colind, J=a.J)
    share = wp.array([1.0 / np.sqrt(m.opt.impratio)], dtype=float, device=device)
    step, bad = m.opt.timestep**2, 0
    print(f"{len(moments):,} moments of {worlds} pairs, recorded in {time.perf_counter() - began:.0f} s, "
          f"{np.mean([len(r['D']) for r in moments]):.1f} rows a world, solved on {device}:")
    # As the practice solves them; every world by the kernel for the crowded ones, and for the heaps; and
    # with the rows kept that cannot matter, so that contacts six rows wide are met as well.
    for name, how in (("as in practice", {}), ("each as a crowded world", dict(caps=(2, 64, 144))),
                      ("each as a heap", dict(caps=(2, 3, 144))), ("with every row kept", dict(every=True))):
        solver = RowSolver(m, len(moments), a.rows, device, **how)
        solver.solve(a.M, a.smooth, a.before, efc, SimpleNamespace(efc_address=a.at, friction=a.friction), a.nefc, share, x,
                     mx, pull, force, rounds)
        bad |= judge(name, moments, solver, x, rounds, step)
    print("RESULT:", "the row solver parts from MuJoCo's own" if bad else "the row solver gives MuJoCo's own answers, to rounding")
    return bad


def judge(name: str, moments: list[dict], solver, x, rounds, step: float) -> int:
    """How far the answers `x` leave each moment's worst joint from MuJoCo's own, printed; 1 past the limits."""
    truth, bare = np.array([r["qacc"] for r in moments]), np.array([r["smooth"] for r in moments])
    off = np.abs(x.numpy() - truth).max(axis=1) * step
    off0 = np.abs(solver.x0.numpy() - bare).max(axis=1) * step
    counted, crowded = solver.count.numpy(), int(solver.crowded.numpy().sum())
    mine, theirs = rounds.numpy(), np.array([r["rounds"] for r in moments])
    bad = not (np.median(off) <= MIDDLE and off.max() <= MOST) or crowded > 0
    print(f"  {name}: worst joint after the step off MuJoCo's by, radians: median {np.median(off):.1e}, 99% "
          f"{np.percentile(off, 99):.1e}, most {off.max():.1e} (with no constraint at all {np.median(off0):.1e}, {off0.max():.1e}); "
          f"{counted.mean():.1f} rows that count, {counted.max()} at most; {mine.mean():.1f} rounds, {mine.max()} at most (MuJoCo's "
          f"{theirs.mean():.1f} and {theirs.max()}); more rows than fit {crowded} times{'; TOO FAR' if bad else ''}")
    return int(bad)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--folder", type=Path, default=Path("output/mujoco_firm"))
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--actions", type=int, default=60)
    p.add_argument("--device", default="cuda:0", help="cuda:0 (the graphics card, as training) or cpu")
    args = p.parse_args()
    # (Some begin lying on the floor, whose moments have the most rows.)
    pe.RISES, pe.START_DOWN = True, 0.35
    sys.exit(check(args.folder, args.policy, args.worlds, args.actions, args.device))


if __name__ == "__main__":
    main()
