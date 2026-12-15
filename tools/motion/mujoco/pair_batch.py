"""The pair practice's fast path: one worker's pair worlds stepped together,
by exactly the rules of `pair_env.PairPractice`, read with numpy over all of
them at once instead of one world at a time in Python, as
`batch_env.PracticeBatch` does for a fighter alone.

`PairPractice` stays the reference, the readable one, where the rules are
written and changed. `PairBatch` is its twin for speed: given the same seeds
and actions, every fighter sees, is paid, falls and is begun again bit for
bit as in its own `PairPractice` (`test_pair_batch.py` checks it; `pool.Pool`
checks it again at start-up and falls back to `pair_env.PairList` when the
two differ, so a rule changed in `PairPractice` alone slows training down but
never changes what it learns). Measured before it was built (2026-12-15, one
core): of the 1,600 us a pair sample cost, MuJoCo's physics took 160; the
rest was Python reading and moving the copies a world at a time.

How it keeps to `PairPractice` exactly: each world is a `PairPractice`
(built, varied and begun again by its own code, with its own random numbers,
which this draws the players' keys from in the same order); `step` does what
`PairPractice.step` does for every world at once, with the same arithmetic in
the same order (numpy's batched arctan2, norms, three-number dot products,
cos, sin, exp and hypot give the bits its scalars and Python's `math` give
here; a float's square stays a `pow`, as in `batch_env`), and the rare
events one fighter at a time: a punch landing, the blow it passes on
(`PairPractice._start_blow` and `_push_blows` themselves) and the damage it
is paid by, the keys, a punch begun or over (`arm_strikes`).

Where it is not like `PairPractice`: its worlds take their physics steps a
group at a time (`group`), each group's eight steps in a row so that its
worlds stay in the CPU's cache, and what the engine's two steps (1/60 s)
read is kept as it was after the 4th and 8th physics step and read for all
the worlds at once afterwards. The worlds do not touch each other, so this
changes nothing they do. A head's turning is kept for the last `RING`
physics steps only, all a blow's measure reads.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

import fighter_env as fe
import pair_env as pe

A = fe.ACTION_SECONDS
J = fe.JOINTS
# The head's turning kept for this many physics steps (a blow is measured
# over `pe.BLOW_SPAN` of them from at most 4 steps before its landing).
RING = 32


def _as_slice(index):
    """A slice for an evenly spaced, rising run of indices (a cheaper write
    into a MuJoCo array), else the indices."""
    index = np.asarray(index)
    if index.size >= 2:
        step = int(index[1] - index[0])
        if step > 0 and np.array_equal(index, np.arange(index[0], index[0] + step * index.size, step)):
            return slice(int(index[0]), int(index[-1]) + 1, step)
    return index


class PairBatch:
    """`pair_env.PairList`'s interface over `len(seeds) // 2` worlds stepped
    together, each world (rows 2w and 2w + 1, its first fighter's first) as
    its own `PairPractice(folder, seeds[2w], vary, punches, pay)` would step;
    `info` names the columns of the info rows (`pair_env.INFO_NAMES`); `group`
    worlds at a time go through their physics steps (0: all)."""

    def __init__(self, folder: Path, seeds, vary: bool = True, punches: bool = True, info=pe.INFO_NAMES,
                 pay: str = "damage", group: int = 0):
        if len(seeds) % 2:
            raise ValueError("pairs need an even number of rows (--envs)")
        self.worlds = [pe.PairPractice(Path(folder), int(seeds[k]), vary, punches, pay) for k in range(0, len(seeds), 2)]
        self.W = W = len(self.worlds)
        self.n = 2 * W
        self.pay = pay
        # Every pay but the fist's speed (the control) pays a landing by the
        # damage its blow does, measured over `BLOW_SPAN` physics steps, by
        # `pair_env`'s `<pay>_share` (`damage_share`, `rock_share`, ...), as
        # `PairPractice._measure_blows` chooses it.
        self.measured = pay != "speed"
        self.share = getattr(pe, f"{pay}_share", pe.damage_share)
        self.info_names = list(info)
        for name in self.info_names:
            if name not in pe.INFO_NAMES:
                raise KeyError(f"PairBatch cannot report {name!r}")
        w0 = self.worlds[0]
        m0 = w0.model
        self.H, self.h = w0.H, m0.opt.timestep
        sides = w0.sides
        f0, f1 = sides[0].f, sides[1].f

        def both(get, dtype=None):
            return np.array([get(s) for s in sides], dtype=dtype)

        # What is the same for both fighters, as the readers have it.
        for name in ("rest_own", "ranges", "max_torque", "trunk_still"):
            if not np.array_equal(getattr(f0, name), getattr(f1, name)):
                raise RuntimeError(f"the two fighters differ in {name}")
        if (f0.total_strength != f1.total_strength or f0.stance_hip_turn != f1.stance_hip_turn
                or list(f0.speed_strength_joints) != list(f1.speed_strength_joints)
                or list(sides[0].switching) != list(sides[1].switching) or f0.turns_trunk != f1.turns_trunk
                or f0.arms[0][1] != f1.arms[0][1] or f0.arms[1][1] != f1.arms[1][1]):
            raise RuntimeError("the two fighters are read differently")
        self.rest_own, self.ranges = f0.rest_own, f0.ranges
        self.max_torque, self.total_strength = f0.max_torque, f0.total_strength
        self.trunk_still, self.stance_hip_turn, self.turns_trunk = f0.trunk_still, f0.stance_hip_turn, f0.turns_trunk
        self.speed_joints, self.room = f0.speed_strength_joints, f0.meta["guard_room_m"]
        # The joints whose muscles switch fully on at once (`fe.switch_muscles`).
        self.always_on = np.ones(J, dtype=bool)
        self.always_on[sides[0].switching] = False
        self.fastest = w0.fastest
        # Each move's speed (`PairPractice.speeds`), the punches' two after
        # them never read: a fighter not punching stands or walks.
        self.move_speeds = np.array(list(w0.speeds) + [0.0, 0.0])
        # Where things are, by fighter (first axis).
        self.facing = both(lambda s: s.f.facing, float)
        self.jids = both(lambda s: s.f.jids)
        self.servo = both(lambda s: s.f.servo)
        self.speed_act = both(lambda s: s.f.speed_act)
        self.pelvis_a, self.pelvis_b = both(lambda s: s.f.pelvis[0]), both(lambda s: s.f.pelvis[1])
        self.thorax_a, self.thorax_b = both(lambda s: s.f.thorax[0]), both(lambda s: s.f.thorax[1])
        self.feet, self.fists = both(lambda s: s.f.feet), both(lambda s: s.f.fists)
        self.bone_a, self.bone_b = both(lambda s: s.f.bone_a), both(lambda s: s.f.bone_b)
        self.arm_a = both(lambda s: [[a for a, _ in ends] for ends, _ in s.f.arms])
        self.arm_b = both(lambda s: [[b for _, b in ends] for ends, _ in s.f.arms])
        self.arm_j = np.array([joints for _, joints in f0.arms])
        self.arm_share = np.array([1.0, 1.0, 0.5])
        self.knuckles, self.shoulders = both(lambda s: s.knuckles), both(lambda s: s.shoulders)
        self.jaw_site = both(lambda s: s.jaw_site)
        self.skull_a, self.skull_b = both(lambda s: s.skull_ends[0, 0]), both(lambda s: s.skull_ends[0, 1])
        self.head_geom = both(lambda s: s.head_geom)
        # Each arm's length, lead then rear, by world (`PairPractice.arm_length`).
        self.arm_length = np.array([w.arm_length for w in self.worlds])
        # The head's capsule: its half length and its radius (never varied).
        self.head_half = np.array([float(m0.geom_size[g][1]) for g in self.head_geom])
        self.head_radius = np.array([float(m0.geom_size[g][0]) for g in self.head_geom])
        # The aims' jump's weights while a punch goes out, by its hand (the
        # trunk's and legs' share `fighter_env.PUNCH_BODY_JUMP` where the
        # practice has it), and the joints whose work counts while a
        # punch's is free.
        self.punch_weights = np.ones((2, J))
        for hand in range(2):
            self.punch_weights[hand, fe.ARM_PLACES[hand]] = 0.0
            self.punch_weights[hand, fe.TRUNK_PLACES + fe.LEG_PLACES] = getattr(fe, "PUNCH_BODY_JUMP", 0.25)
        self.effort_places = np.array([fe.ARM_PLACES[1 - hand] + fe.NECK_AND_HEAD for hand in range(2)])
        # Each world's MuJoCo arrays, held for the whole run (MuJoCo keeps
        # them where they are for as long as the model and data live).
        self.models = [w.model for w in self.worlds]
        self.datas = [w.data for w in self.worlds]
        self.rngs = [w.rng for w in self.worlds]
        self.v_xpos = [d.site_xpos for d in self.datas]
        self.v_qvel = [d.qvel for d in self.datas]
        self.v_qpos = [d.qpos for d in self.datas]
        self.v_ctrl = [d.ctrl for d in self.datas]
        self.v_force = [d.actuator_force for d in self.datas]
        self.v_xfrc = [d.xfrc_applied for d in self.datas]
        self.v_gpos = [d.geom_xpos for d in self.datas]
        self.v_gmat = [d.geom_xmat for d in self.datas]
        self.v_frc = [m.jnt_actfrcrange for m in self.models]
        # Writes into each world as slices where they can be.
        self.servo_at = [_as_slice(i) for i in self.servo]
        self.speed_at = [_as_slice(i) for i in self.speed_act]
        if self.turns_trunk:
            self.seat_at = [_as_slice(s.f.seat_act) for s in sides]
        # The joints the muscles turn as one block of the model's rows (the
        # rows between them, such as the roots and the trunk's slides, written
        # back as they were), so that each world's limits go in in one slice.
        if not (np.array_equal(f0.vadr, f0.jids) and np.array_equal(f1.vadr, f1.jids)):
            raise RuntimeError("the hinges' speeds and limits are not in the same rows")
        lo, hi = int(self.jids.min()), int(self.jids.max()) + 1
        self.frc_rows, self.frc_cols = slice(lo, hi), self.jids - lo
        self.frc_block = np.repeat(m0.jnt_actfrcrange[lo:hi][None], W, axis=0)
        self.nq, self.nv, self.nu, self.nsite = m0.nq, m0.nv, m0.nu, m0.nsite
        group = group or W
        self.groups = [slice(a, min(a + group, W)) for a in range(0, W, group)]
        # Each fighter's practice, as its `Side` and `PairPractice` keep it,
        # one field an array (world, fighter, ...).
        z = lambda *shape, dtype=float: np.zeros((W, 2) + shape, dtype=dtype)  # noqa: E731
        self.X = np.zeros((W, self.nsite, 3))
        self.up, self.down, self.neg_down = z(J), z(J), z(J)
        self.act, self.act_new = z(2, J), z(dtype=bool)
        self.seats, self.seat_speeds, self.seat_wanted = z(4), z(4), z(4)
        self.delay = z(dtype=int)
        self.skull_angle, self.spins, self.nspins = z(), z(RING), np.zeros(W, dtype=int)
        self.knuckles_then = z(2, 3)
        self.player, self.move, self.age = z(dtype=int), z(dtype=int), z()
        self.walk_left, self.walk_forward, self.first = z(), z(dtype=bool), z(dtype=bool)
        self.keys = [[[], []] for _ in range(W)]
        self.last = np.zeros((W, 2, fe.ACT), dtype=np.float32)
        self.phi, self.owed = z(), z()
        self.hips_before, self.turns_before = z(2), z(J)
        self.obs = np.zeros((W, 2, fe.OBS), dtype=np.float32)
        self.time, self.knocked_out = np.zeros(W), np.zeros(W, dtype=bool)
        # Whether a world's `xfrc_applied` may hold a blow's push.
        self.pushed = np.zeros(W, dtype=bool)
        # The punch under way (`fighter_env.Punch`), and a count of each
        # fighter's punches so that a blow measured after its punch was
        # replaced pays without touching the new one.
        self.p_on, self.p_hand, self.p_guard, self.p_set_off, self.p_age = z(dtype=bool), z(dtype=int), z(), z(dtype=bool), z()
        self.p_thrown, self.p_bent_back, self.p_fastest, self.p_proper_done = z(dtype=bool), z(dtype=bool), z(), z(dtype=bool)
        self.p_landed, self.p_landed_sub, self.p_landed_speed, self.p_landed_after = z(dtype=bool), z(dtype=int), z(), z()
        self.p_paid_on, self.p_paid, self.p_back_paid, self.p_counted = z(dtype=bool), z(), z(dtype=bool), z(dtype=bool)
        self.p_head_turn, self.p_id = z(), z(dtype=int)
        # Blows on each fighter's head waiting to be measured: (the physics
        # step they are measured from, the striker, its punch's count, how
        # long after its key it landed).
        self.blows = [[[], []] for _ in range(W)]
        self.ww = np.arange(W)[:, None]
        self.kk = np.arange(2)[None, :]
        # Each `PairPractice` began its first try as it was built: taken as it
        # stands, what its fighters saw then seen again (nothing has moved).
        for w, world in enumerate(self.worlds):
            self._pull(w, np.stack([world.observe(k, None) for k in range(2)]))

    # -- worlds begun again ---------------------------------------------
    def _pull(self, w: int, obs: np.ndarray) -> None:
        """Takes world `w`'s practice from its `PairPractice`, just reset
        (`obs`: what its fighters saw as it began)."""
        world = self.worlds[w]
        for k, s in enumerate(world.sides):
            if s.punch is not None or s.activation is not None or s.spins or s.blows or s.pushing or s.keys:
                raise RuntimeError("a world began with something under way")
            self.up[w, k], self.down[w, k], self.neg_down[w, k] = s.up, s.down, -s.down
            self.act_new[w, k] = True
            self.seats[w, k], self.seat_speeds[w, k], self.seat_wanted[w, k] = s.seats, s.seat_speeds, s.seat_wanted
            self.delay[w, k] = s.delay
            self.skull_angle[w, k] = s.skull_angle
            self.knuckles_then[w, k] = s.knuckles_then
            self.player[w, k], self.move[w, k], self.age[w, k] = s.player, s.move, s.age
            self.walk_left[w, k], self.walk_forward[w, k], self.first[w, k] = s.walk_left, s.walk_forward, s.first_after_key
            self.keys[w][k] = []
            self.blows[w][k] = []
            self.last[w, k] = s.last
            self.phi[w, k], self.owed[w, k] = s.phi, s.owed
            self.hips_before[w, k], self.turns_before[w, k] = s.before["hips"], s.before["turns"]
            self.p_on[w, k] = False
        self.nspins[w] = 0
        self.obs[w] = obs
        self.time[w], self.knocked_out[w] = world.time, world.knocked_out
        self.pushed[w] = False
        self.X[w] = self.v_xpos[w]

    def reset(self) -> np.ndarray:
        """Every world begun again (`PairPractice.reset`), as the worker's
        `reset`."""
        for w, world in enumerate(self.worlds):
            self._pull(w, world.reset())
        return self.obs.reshape(self.n, fe.OBS).copy()

    # -- reading every world at once ----------------------------------------
    def _own_x(self, X: np.ndarray, sites: np.ndarray) -> np.ndarray:
        """`Fighter.own`'s forward of `sites` (fighter, ...) for every world."""
        shape = (1, 2) + (1,) * (sites.ndim - 1)
        return X[:, sites, 0] * self.facing.reshape(shape) / self.H

    def _turns(self, X: np.ndarray) -> np.ndarray:
        """`Fighter.turns` of every fighter: (W, 2, 16)."""
        facing = self.facing[None, :, None]
        a, b = X[:, self.bone_a[..., 0]], X[:, self.bone_a[..., 1]]
        angle_a = np.arctan2(b[..., 2] - a[..., 2], (b[..., 0] - a[..., 0]) * facing)
        a, b = X[:, self.bone_b[..., 0]], X[:, self.bone_b[..., 1]]
        angle_b = np.arctan2(b[..., 2] - a[..., 2], (b[..., 0] - a[..., 0]) * facing)
        return fe.wrap(angle_b - angle_a - self.rest_own)

    def _guard_off(self, X: np.ndarray, turns: np.ndarray) -> np.ndarray:
        """`Fighter.guard_off` of every fighter: (W, 2, 2), lead hand then
        rear."""
        a, b = X[:, self.arm_a], X[:, self.arm_b]  # (W, fighter, arm, part, xyz)
        along_x = (b[..., 0] - a[..., 0]) * self.facing[None, :, None, None] * self.arm_share
        along_z = (b[..., 2] - a[..., 2]) * self.arm_share
        # Each part turned back by its joints' turns so far, summed part by
        # part in `guard_off`'s order.
        off = np.cumsum(turns[:, :, self.arm_j], axis=-1)
        c, s = np.cos(-off), np.sin(-off)
        held_x, held_z = along_x * c - along_z * s, along_x * s + along_z * c
        now_x = along_x[..., 0] + along_x[..., 1] + along_x[..., 2]
        now_z = along_z[..., 0] + along_z[..., 1] + along_z[..., 2]
        back_x = held_x[..., 0] + held_x[..., 1] + held_x[..., 2]
        back_z = held_z[..., 0] + held_z[..., 1] + held_z[..., 2]
        return np.hypot(now_x - back_x, now_z - back_z)

    def _seat_aims(self, actions: np.ndarray) -> np.ndarray:
        """`Fighter.seat_aims` of every fighter: (W, 2, 4) metres."""
        hip = np.clip(actions[..., 18], -1.0, 1.0).astype(float)
        chest = np.clip(actions[..., 19], -1.0, 1.0).astype(float)[..., None]
        stance = self.stance_hip_turn
        hip_turn = np.where(hip >= 0.0, stance + hip * (fe.HIP_TURNS[1] - stance), stance + hip * (stance - fe.HIP_TURNS[0]))
        slide = np.where(chest >= 0.0, fe.CHEST_TURNED_IN * chest, fe.CHEST_TURNED_OUT * (-chest))
        return np.stack([slide[..., 0], slide[..., 1], hip_turn - stance, -(hip_turn - stance)], axis=-1) * self.H

    def _seat_step(self, g: slice) -> None:
        """`PairPractice._seat_step` of the fighters of the worlds in `g`."""
        dt = 4 * self.h
        speeds = self.seat_speeds[g]
        step = np.clip(self.seat_wanted[g] - self.seats[g], -fe.SEAT_SPEED * dt, fe.SEAT_SPEED * dt)
        change = step / dt - speeds
        most = fe.SEAT_PICKUP * dt
        too_fast = np.abs(change) > most
        step = np.where(too_fast, (speeds + np.sign(change) * most) * dt, step)
        self.seat_speeds[g] = step / dt

    # -- the physics ---------------------------------------------------------
    def _physics(self, g: slice, aims, seat_aims, seen_x, seen_force) -> None:
        """`PairPractice.step`'s eight physics steps for the worlds of `g`: the
        blows passed on, the new aims a moment late, the trunk's seats, each
        joint's muscles switched on as asked and no stronger than their speed
        lets them, a step, the heads' turning, a punch landing and the blows
        measured; and what the engine's two steps read after the 4th and 8th
        (`seen_x`, `seen_force`), read for all the worlds afterwards."""
        h = self.h
        ws = range(g.start, g.stop)
        G = len(ws)
        worlds, datas, models = self.worlds, self.datas, self.models
        delayed = [[] for _ in range(fe.STEPS_PER_ACTION)]
        for w in ws:
            for k in range(2):
                delayed[self.delay[w, k]].append((w, k))
        trunk = self.turns_trunk
        mj_step = mujoco.mj_step
        frc_rows = self.frc_rows
        block = self.frc_block[g]
        Xg = np.empty((G, self.nsite, 3))
        qv = np.empty((G, self.nv))
        af = np.empty((G, self.nu))
        for i, w in enumerate(ws):
            qv[i] = self.v_qvel[w]
            af[i] = self.v_force[w]
        ww = np.arange(g.start, g.stop)[:, None]
        for sub in range(fe.STEPS_PER_ACTION):
            # The blows under way pass on their share (`_push_blows`, which
            # also clears what the last physics step pushed).
            for w in ws:
                world = worlds[w]
                if world.sides[0].pushing or world.sides[1].pushing:
                    world._push_blows()
                    self.pushed[w] = True
                elif self.pushed[w]:
                    self.v_xfrc[w][:] = 0.0
                    self.pushed[w] = False
            # The new aims a moment late (0 to 2 of the copy's steps).
            for w, k in delayed[sub]:
                ctrl = self.v_ctrl[w]
                ctrl[self.servo_at[k]] = aims[w, k]
                ctrl[self.speed_at[k]] = aims[w, k]
                if trunk:
                    self.seat_wanted[w, k] = seat_aims[w, k]
            if trunk:
                if sub % 4 == 0:
                    self._seat_step(g)
                self.seats[g] = self.seats[g] + self.seat_speeds[g] * h
                seats = self.seats
                at0, at1 = self.seat_at
                for w in ws:
                    ctrl = self.v_ctrl[w]
                    ctrl[at0] = seats[w, 0]
                    ctrl[at1] = seats[w, 1]
            # Each way's muscles switched on toward what the joint last asked,
            # and no stronger than their speed lets them (`switch_muscles`,
            # `strength_shares`).
            shares = fe.strength_shares(qv[:, self.jids] / self.fastest, self.speed_joints)
            wanted = af[:, self.servo] + af[:, self.speed_act]
            up, down, neg_down = self.up[g], self.down[g], self.neg_down[g]
            asked = np.stack([np.clip(wanted / up, 0.0, 1.0), np.clip(-wanted / down, 0.0, 1.0)], axis=-2)
            act = self.act[g]
            rate = np.minimum(h / np.where(asked > act, fe.MUSCLE_ON_SECONDS, fe.MUSCLE_OFF_SECONDS), 1.0)
            moved = act + (asked - act) * rate
            moved = np.where(self.act_new[g][..., None, None], asked, moved)
            act = np.where(self.always_on, 1.0, moved)
            self.act[g] = act
            self.act_new[g] = False
            shares = shares * act.reshape(G, 2, 2 * J)
            block[:, self.frc_cols, 1] = up * shares[..., :J]
            block[:, self.frc_cols, 0] = neg_down * shares[..., J:]
            for i, w in enumerate(ws):
                self.v_frc[w][frc_rows] = block[i]
                mj_step(models[w], datas[w])
            for i, w in enumerate(ws):
                Xg[i] = self.v_xpos[w]
                qv[i] = self.v_qvel[w]
                af[i] = self.v_force[w]
            # How fast each head turned over the step.
            a, b = Xg[:, self.skull_a], Xg[:, self.skull_b]
            angle = np.arctan2(b[..., 2] - a[..., 2], (b[..., 0] - a[..., 0]) * self.facing)
            spin = fe.wrap(angle - self.skull_angle[g]) / h
            self.skull_angle[g] = angle
            self.spins[ww, self.kk, (self.nspins[g] % RING)[:, None]] = spin
            self.nspins[g] += 1
            # A punch under way landing: its knuckles within the fist's reach
            # of the other's head, faster than `LANDING_SPEED`.
            watch = self.p_on[g] & ~self.p_landed[g]
            if watch.any():
                self._landings(g, sub, watch, Xg, seen_x)
            if self.measured:
                for w in ws:
                    for o in range(2):
                        if self.blows[w][o]:
                            self._measure(w, o)
            if sub % 4 == 3:
                seen_x[sub // 4][g] = Xg
                seen_force[sub // 4][g] = af
        self.frc_block[g] = block

    def _landings(self, g: slice, sub: int, watch: np.ndarray, Xg: np.ndarray, seen_x) -> None:
        """`PairPractice.step`'s landing check for the fighters of `g` with a
        punch under way (`watch`), right after the physics step `sub`."""
        h = self.h
        wi, ki = np.nonzero(watch)
        w_abs = wi + g.start
        other = 1 - ki
        hand = self.p_hand[w_abs, ki]
        heads = self.head_geom[other]
        gpos = np.array([self.v_gpos[w][hg] for w, hg in zip(w_abs.tolist(), heads.tolist())])
        gmat = np.array([self.v_gmat[w][hg] for w, hg in zip(w_abs.tolist(), heads.tolist())])
        # `knuckles_reach`: from the knuckles to the head's capsule.
        axis = gmat[:, [2, 5, 8]]
        half = self.head_half[other][:, None]
        a, b = gpos - half * axis, gpos + half * axis
        point = Xg[wi, self.knuckles[ki, hand]]
        ba = b - a
        along = np.clip(((point - a) * ba).sum(-1) / np.maximum((ba * ba).sum(-1), 1e-12), 0.0, 1.0)
        gap = point - (a + along[:, None] * (b - a))
        reach = np.sqrt((gap * gap).sum(-1)) - self.head_radius[other]
        for j in np.flatnonzero(reach <= pe.FIST_REACH).tolist():
            w, k, hk = int(w_abs[j]), int(ki[j]), int(hand[j])
            then = self.knuckles_then[w, k, hk] if sub < 4 else seen_x[0][w, self.knuckles[k, hk]]
            p = Xg[wi[j], self.knuckles[k, hk]]
            speed = float(np.linalg.norm(p - then)) / (h * (sub % 4 + 1))
            if speed <= pe.LANDING_SPEED:
                continue
            self.p_landed[w, k] = True
            self.p_landed_sub[w, k] = sub
            self.p_landed_speed[w, k] = speed
            self.p_landed_after[w, k] = self.p_age[w, k]
            world = self.worlds[w]
            world._start_blow(world.sides[k], world.sides[1 - k], SimpleNamespace(hand=hk, landed_speed=speed), p - then)
            if self.measured:
                # Measured from this engine step's first physics step.
                self.blows[w][1 - k].append((int(self.nspins[w]) - 1 - sub % 4, k, int(self.p_id[w, k]),
                                             float(self.p_age[w, k])))

    def _measure(self, w: int, o: int) -> None:
        """`PairPractice._measure_blows` for the blows on fighter `o` of world
        `w`: each measured in full is paid to its striker by the damage it
        did; one past a knockout's ends the try."""
        waiting = []
        count = int(self.nspins[w])
        share = self.share
        for start, k, punch_id, landed_after in self.blows[w][o]:
            if count < start + pe.BLOW_SPAN:
                waiting.append((start, k, punch_id, landed_after))
                continue
            spins = [float(self.spins[w, o, (start + i) % RING]) for i in range(pe.BLOW_SPAN)]
            turn = pe.blow_turn(spins, 0)
            paid = fe.LANDING_PAY * share(turn, landed_after)
            if self.p_on[w, k] and self.p_id[w, k] == punch_id:
                self.p_head_turn[w, k] = turn
                self.p_paid_on[w, k] = True
                self.p_paid[w, k] = paid
            self.owed[w, k] = float(self.owed[w, k]) + paid
            if turn >= pe.KNOCKOUT_TURN:
                self.knocked_out[w] = True
        self.blows[w][o] = waiting

    # -- an action for every world ---------------------------------------------
    def step(self, actions: np.ndarray):
        """One action for every fighter ((2W, 20), each world's first fighter
        first): what each sees next, its pay, whether it fell, whether its try
        ran out, what it saw as its try ended (zero for the rest) and its info
        rows, a world whose try ended begun again (as `PairList.step`)."""
        W, H, h = self.W, self.H, self.h
        actions = np.asarray(actions, dtype=np.float32).reshape(W, 2, -1)
        # `Fighter.aims`, its clip and halving in single precision as there.
        along = (np.clip(actions[..., :J], -1.0, 1.0) + 1.0) / 2.0
        aims = self.ranges[:, 0] + along * (self.ranges[:, 1] - self.ranges[:, 0])
        seat_aims = self._seat_aims(actions) if self.turns_trunk else None
        X = self.X
        # Where each saw the other's jaw as the action began, and its hips.
        jaw_x = X[:, self.jaw_site[::-1], 0] * self.facing / H
        jaw_z = X[:, self.jaw_site[::-1], 2] / H
        hips_x_before = self._own_x(X, self.pelvis_b)
        punch = self.p_on.copy()
        hand = np.where(punch, self.p_hand, -1)
        hand_row = np.where(punch, self.p_hand, 0)
        self.p_landed_sub[:] = -1
        seen_x = [np.empty_like(X) for _ in range(2)]
        seen_force = [np.empty((W, self.nu)) for _ in range(2)]
        for g in self.groups:
            self._physics(g, aims, seat_aims, seen_x, seen_force)
        effort, guard, unasked, proper = np.zeros((W, 2)), np.zeros((W, 2)), np.zeros((W, 2)), np.zeros((W, 2))
        for at in range(2):
            # A step of the engine (1/60 s) had played (`_engine_step`).
            Xs = seen_x[at]
            knuckles = Xs[:, self.knuckles]
            speeds = np.linalg.norm(knuckles - self.knuckles_then, axis=-1) / (4 * h)
            self.knuckles_then = knuckles
            force = seen_force[at]
            torque = force[:, self.servo] + force[:, self.speed_act]
            share = np.clip(np.abs(torque) / self.max_torque, 0.0, 1.0)
            worked = self.max_torque * share * share
            used = np.sum(worked, axis=-1) / self.total_strength
            free = punch & (self.p_age < fe.PUNCH_EFFORT_FREE)
            if free.any():
                fw, fk = np.nonzero(free)
                places = self.effort_places[self.p_hand[fw, fk]]
                used[fw, fk] = np.sum(worked[fw[:, None], fk[:, None], places], axis=-1) / self.total_strength
            effort = effort + used
            turns = self._turns(Xs)
            off = self._guard_off(Xs, turns) - self.room
            off = np.where(off > 0.0, off, 0.0)
            guard = guard + (np.where(hand != 0, off[..., 0], 0.0) + np.where(hand != 1, off[..., 1], 0.0))
            straight = np.linalg.norm(knuckles - Xs[:, self.shoulders], axis=-1) / self.arm_length[:, None, :]
            past = (straight - fe.UNASKED_REACH) / (1.0 - fe.UNASKED_REACH)
            past = np.where(0.0 > past, 0.0, past)
            past = np.where(1.0 < past, 1.0, past)
            for side in range(2):
                is_hand = hand == side
                s = straight[..., side]
                thrown = is_hand & ~self.p_thrown & (s > fe.PUNCH_THROWN)
                bent = is_hand & self.p_thrown & (s < fe.PUNCH_BENT_BACK)
                self.p_thrown |= thrown
                self.p_bent_back |= bent
                adds = np.where(is_hand, self.p_bent_back, True)
                unasked = np.where(adds, unasked + past[..., side], unasked)
            live = punch & ~self.p_proper_done
            if live.any():
                lw, lk = np.nonzero(live)
                lh = self.p_hand[lw, lk]
                fastest, now = self.p_fastest[lw, lk], speeds[lw, lk, lh]
                self.p_fastest[lw, lk] = np.where(now > fastest, now, fastest)
                landed = self.p_landed[lw, lk] & (self.p_landed_sub[lw, lk] <= 4 * at + 3)
                done = landed | (straight[lw, lk, lh] > fe.PROPER_REACH)
                for j in np.flatnonzero(done).tolist():
                    w, k, hk = int(lw[j]), int(lk[j]), int(lh[j])
                    self.p_proper_done[w, k] = True
                    if self.pay == "speed":
                        fist = Xs[w, self.knuckles[k, hk]][2] / H
                        jaw = Xs[w, self.jaw_site[1 - k]][2] / H
                        aim_off = (fist - jaw) * fe.METRES / fe.PROPER_AIM
                        proper[w, k] = float(proper[w, k]) + fe.PROPER_PUNCH_PAY * fe.landing_share(
                            float(self.p_fastest[w, k]), float(self.p_age[w, k])) * float(np.exp(-aim_off * aim_off))
            # The players' keys on this step of the engine, if any come, each
            # world's from its own random numbers in `_engine_step`'s order.
            apart = (Xs[:, self.pelvis_b[1], 0] - Xs[:, self.pelvis_b[0], 0]) / H
            players = self.player.tolist()
            for w in range(W):
                r = self.rngs[w]
                for k in range(2):
                    player = players[w][k]
                    if player == pe.IDLE:
                        continue
                    every = pe.PACED_EVERY if player == pe.PACED else pe.MOVE_EVERY
                    if r.integers(every) == 0:
                        key = pe.drawn_key(player, int(r.integers(10)), float(apart[w]))
                        if key != pe.NO_KEY:
                            self.keys[w][k].append(key)
        X = seen_x[1]
        self.X = X
        return self._after(actions, X, hips_x_before, jaw_x, jaw_z, punch, hand, hand_row, effort, guard, unasked,
                           proper)

    def _after(self, actions, X, hips_x_before, jaw_x, jaw_z, punch, hand, hand_row, effort, guard, unasked, proper):
        """`PairPractice._after` and `_next_move` for every world, then the
        worlds whose try ended begun again."""
        W, H = self.W, self.H
        self.time = self.time + A
        qpos = np.empty((W, self.nq))
        for w in range(W):
            qpos[w] = self.v_qpos[w]
        finite = np.all(np.isfinite(qpos), axis=1)
        facing = self.facing
        hips_x, hips_z = self._own_x(X, self.pelvis_b), X[:, self.pelvis_b, 2] / H
        high_x, high_z = self._own_x(X, self.pelvis_a), X[:, self.pelvis_a, 2] / H
        lean_pelvis = np.arctan2(high_x - hips_x, high_z - hips_z)
        low_x, low_z = self._own_x(X, self.thorax_a), X[:, self.thorax_a, 2] / H
        top_x, top_z = self._own_x(X, self.thorax_b), X[:, self.thorax_b, 2] / H
        lean_chest = np.arctan2(top_x - low_x, top_z - low_z)
        fell = (hips_z < fe.FALLEN_HIPS) | (np.abs(lean_chest) > fe.FALLEN_LEAN) | ~finite[:, None]
        speed = (hips_x - hips_x_before) / A * H
        reach = self._own_x(X, self.fists) - hips_x[..., None]
        # The pay.
        paid = self.owed.copy()
        self.owed[:] = 0.0
        if self.pay == "speed":
            for w, k in zip(*np.nonzero(punch & self.p_landed & ~self.p_paid_on)):
                self.p_paid_on[w, k] = True
                self.p_paid[w, k] = fe.LANDING_PAY * fe.landing_share(float(self.p_landed_speed[w, k]),
                                                                       float(self.p_landed_after[w, k]))
                paid[w, k] = float(paid[w, k]) + float(self.p_paid[w, k])
        out = reach[self.ww, self.kk, hand_row] - self.p_guard
        back = punch & self.p_paid_on & self.p_set_off & (out < fe.FIST_SET_OFF) & ~self.p_back_paid
        for w, k in zip(*np.nonzero(back)):
            self.p_back_paid[w, k] = True
            since = float(self.p_age[w, k]) + A - float(self.p_landed_after[w, k])
            paid[w, k] = float(paid[w, k]) + float(self.p_paid[w, k]) * fe.BACK_PAY * fe.back_share(since)
        wrong = np.where(punch, speed, speed - self.move_speeds[self.move])
        # Squared with `pow`, as `PairPractice` squares a float.
        squared = np.array([v**2 for v in wrong.ravel().tolist()]).reshape(W, 2)
        task = paid + np.exp(-4.0 * squared)
        weights = np.where(self.first[..., None], 0.0, np.where(punch[..., None], self.punch_weights[hand_row], 1.0))
        jump = np.mean(weights * (actions[..., :J] - self.last[..., :J]) ** 2, axis=-1)
        pay = (task + proper - fe.EFFORT_COST * effort / 2 - fe.GUARD_COST * guard / 2
               - fe.UNASKED_PUNCH_COST * unasked / 2 - fe.AIM_JUMP_COST * jump)
        self.last = actions.copy()
        counted = punch & self.p_paid_on & ~self.p_counted
        self.p_counted |= counted
        info = {"task": task, "effort": effort / 2, "guard": guard / 2, "jump": jump, "speed": speed,
                "move": self.move.astype(float), "proper": proper, "landed": counted.astype(float),
                "landing_speed": np.where(counted, self.p_landed_speed, 0.0), "guard_hit": np.zeros((W, 2)),
                "guard_hit_speed": np.zeros((W, 2)), "head_turn": np.where(counted, self.p_head_turn, 0.0)}
        info["punched"] = self._next_move(punch, reach, hand_row)
        # How each try ends: a fall ends it for both, the other as a time
        # limit; a knockout and the time limit for both.
        ended = fell.any(axis=1)
        ran_out = (ended[:, None] & ~fell) | self.knocked_out[:, None] | (self.time >= fe.TRY_SECONDS)[:, None]
        # The punches' shaping (`PairPractice.potential`), none but with the
        # speed pay.
        phi = np.zeros((W, 2))
        if self.pay == "speed":
            shaped = ~fell & self.p_on & ~self.p_proper_done & ~self.p_landed
            if shaped.any():
                pw, pk = np.nonzero(shaped)
                ph = self.p_hand[pw, pk]
                knuckle = X[pw, self.knuckles[pk, ph]]
                shoulder = X[pw, self.shoulders[pk, ph]]
                phi[pw, pk] = fe.PUNCH_SHAPE * (np.linalg.norm(knuckle - shoulder, axis=-1) / self.arm_length[pw, ph])
        shaping = fe.SHAPE_GAMMA * phi - self.phi
        self.phi = phi
        pay = pay + shaping
        info["shaping"] = shaping
        # What each sees next (`Fighter.observation`), but a fighter that
        # fell; one whose other fell sees the other's jaw where it was as the
        # action began.
        turns = self._turns(X)
        o = np.zeros((W, 2, fe.OBS), dtype=np.float32)
        o[..., fe.HIPS] = hips_z
        o[..., fe.SPEED] = (hips_x - self.hips_before[..., 0]) / A
        o[..., fe.SPEED + 1] = (hips_z - self.hips_before[..., 1]) / A
        o[..., fe.LEANS] = lean_pelvis
        o[..., fe.LEANS + 1] = lean_chest
        o[..., fe.TURNS : fe.TURNS + J] = turns
        o[..., fe.TURN_SPEEDS : fe.TURN_SPEEDS + J] = fe.wrap(turns - self.turns_before) / A * 0.1
        feet_x, feet_z = self._own_x(X, self.feet), X[:, self.feet, 2] / H
        fists_x, fists_z = self._own_x(X, self.fists), X[:, self.fists, 2] / H
        for side in range(2):
            at = fe.PLACES + 4 * side
            o[..., at] = feet_x[..., side] - hips_x
            o[..., at + 1] = feet_z[..., side] - hips_z
            o[..., at + 2] = fists_x[..., side] - hips_x
            o[..., at + 3] = fists_z[..., side] - hips_z
        if self.turns_trunk:
            seats, speeds = self.seats, self.seat_speeds
            o[..., fe.TRUNK : fe.TRUNK + 6] = np.stack([
                10.0 * (self.stance_hip_turn + seats[..., 2] / H), 10.0 * seats[..., 0] / H, 10.0 * seats[..., 1] / H,
                speeds[..., 2] / H, speeds[..., 0] / H, speeds[..., 1] / H], axis=-1).astype(np.float32)
        else:
            o[..., fe.TRUNK : fe.TRUNK + 6] = self.trunk_still
        o[self.ww, self.kk, fe.MOVE + self.move] = 1.0
        o[..., fe.AGE] = np.where(fe.MOVE_AGE_MOST < self.age, fe.MOVE_AGE_MOST, self.age) / fe.MOVE_AGE_MOST
        then = fell[:, ::-1]
        now_jaw_x = X[:, self.jaw_site[::-1], 0] * facing / H
        now_jaw_z = X[:, self.jaw_site[::-1], 2] / H
        o[..., fe.OTHER] = 1.0
        o[..., fe.OTHER + 1] = np.where(then, jaw_x, now_jaw_x) - hips_x
        o[..., fe.OTHER + 2] = np.where(then, jaw_z, now_jaw_z) - hips_z
        o[..., fe.LAST :] = self.last
        o[fell] = 0.0
        stood = ~(ended | self.knocked_out)
        self.hips_before[stood, :, 0] = hips_x[stood]
        self.hips_before[stood, :, 1] = hips_z[stood]
        self.turns_before[stood] = turns[stood]
        self.obs = o
        # A world whose try ended begins again.
        done = fell | ran_out
        final = np.zeros((W, 2, fe.OBS), dtype=np.float32)
        restart = np.flatnonzero(done.any(axis=1))
        final[restart] = o[restart]
        infos = np.stack([info[name] for name in self.info_names], axis=-1).astype(np.float32)
        pays = pay.astype(np.float32)
        for w in restart.tolist():
            self._pull(w, self.worlds[w].reset())
        n = self.n
        return (self.obs.reshape(n, fe.OBS).copy(), pays.reshape(n), fell.reshape(n), ran_out.reshape(n),
                final.reshape(n, fe.OBS), infos.reshape(n, -1))

    def _next_move(self, punch, reach, hand_row) -> np.ndarray:
        """`PairPractice._next_move` for every fighter: the punch under way
        goes on or is over, and the keys that came over the action take
        effect, a punch's key starting its punch, a step's key a walk, which
        goes before a punch under way. Gives whether a punch began."""
        W = self.W
        self.first[:] = False
        self.p_age = np.where(punch, self.p_age + A, self.p_age)
        out = reach[self.ww, self.kk, hand_row] - self.p_guard
        over = np.where(self.p_set_off, out < fe.FIST_SET_OFF, ~(out > fe.FIST_SET_OFF) & (self.p_age > fe.PUNCH_WAITS))
        self.p_set_off = np.where(punch & ~self.p_set_off, out > fe.FIST_SET_OFF, self.p_set_off)
        for w, k in zip(*np.nonzero(punch & over)):
            world = self.worlds[w]
            world.arm_strikes(world.sides[k], int(self.p_hand[w, k]), False)
        self.p_on = punch & ~over
        left = self.walk_left - A
        self.walk_left = np.where(0.0 > left, 0.0, left)
        was = self.move.copy()
        walked = np.zeros((W, 2), dtype=bool)
        new_hand = np.full((W, 2), -1)
        for w in range(W):
            for k in range(2):
                keys = self.keys[w][k]
                if not keys:
                    continue
                self.keys[w][k] = []
                punched = [key for key in keys if key in (pe.JAB_KEY, pe.CROSS_KEY)]
                steps = [key for key in keys if key in (pe.IN_KEY, pe.OUT_KEY)]
                if steps:
                    walked[w, k] = True
                    self.walk_left[w, k], self.walk_forward[w, k] = pe.WALK_SECONDS, steps[-1] == pe.IN_KEY
                if punched:
                    new_hand[w, k] = 0 if punched[-1] == pe.JAB_KEY else 1
        began = new_hand >= 0
        for w, k in zip(*np.nonzero(began)):
            world, hk = self.worlds[w], int(new_hand[w, k])
            if self.p_on[w, k]:
                world.arm_strikes(world.sides[k], int(self.p_hand[w, k]), False)
            self._new_punch(w, k, hk, float(reach[w, k, hk]))
            world.arm_strikes(world.sides[k], hk, True)
            self.move[w, k] = fe.JAB if hk == 0 else fe.CROSS
            self.age[w, k] = fe.PUNCH_CLOCK_START
            self.first[w, k] = True
        stopped = walked & ~began & self.p_on
        for w, k in zip(*np.nonzero(stopped)):
            world = self.worlds[w]
            world.arm_strikes(world.sides[k], int(self.p_hand[w, k]), False)
        self.p_on = self.p_on & ~stopped
        going_on = ~began & self.p_on
        rest = ~began & ~self.p_on
        move = np.where(self.walk_left > 0.0, np.where(self.walk_forward, fe.ADVANCE, fe.RETREAT), fe.STAND)
        self.move = np.where(rest, move, self.move)
        aged = np.where(rest & ((move != was) | walked), 0.0, self.age + A)
        self.age = np.where(going_on | rest, aged, self.age)
        return began.astype(float)

    def _new_punch(self, w: int, k: int, hand: int, guard: float) -> None:
        """A new punch (`fighter_env.Punch`) for fighter `k` of world `w`."""
        self.p_on[w, k], self.p_hand[w, k], self.p_guard[w, k] = True, hand, guard
        self.p_set_off[w, k], self.p_age[w, k] = False, 0.0
        self.p_thrown[w, k] = self.p_bent_back[w, k] = self.p_proper_done[w, k] = False
        self.p_fastest[w, k] = 0.0
        self.p_landed[w, k] = self.p_paid_on[w, k] = self.p_back_paid[w, k] = self.p_counted[w, k] = False
        self.p_landed_sub[w, k] = -1
        self.p_landed_speed[w, k] = self.p_landed_after[w, k] = self.p_paid[w, k] = self.p_head_turn[w, k] = 0.0
        self.p_id[w, k] += 1
