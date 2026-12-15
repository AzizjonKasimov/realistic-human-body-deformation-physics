"""The practice gym's fast path: one worker's copies stepped together, by
exactly the rules of `fighter_env.Practice`, read with numpy over all of
them at once instead of one copy at a time in Python.

`Practice` stays the reference, the readable one, where the rules are
written and changed. `PracticeBatch` is its twin for speed: given the same
seeds and actions, every copy sees, is paid, falls and is reset bit for bit
as its own `Practice` would (`test_batch.py` checks it, and `pool.Pool`
checks it again at start-up and falls back to `Practice` when the two
differ, so a rule changed in `Practice` alone slows training down but never
changes what it learns).

How it keeps to `Practice` exactly: each copy is a `Practice` (built,
varied and reset by `Practice`'s own code, with its own random numbers, so
those draws stay in the same order); `step` does what `Practice.step` does
for every copy at once, with the same arithmetic in the same order, and the
rare events (a key, a push, a punch landing) one copy at a time as
`Practice` does. Numpy's arrays give the same bits as its scalars and
Python's `math` here, with two exceptions it keeps to: a float's square,
which `Practice` takes with `pow` (an array's `** 2` multiplies, which
rounds differently now and then), and sums of a few numbers, which
`Practice` adds one by one (`+=`) where numpy's `sum` adds them in another
order. What `Practice` reads after a physics step is MuJoCo's `site_xpos`
as that step left it (the positions it started from), and so is what this
reads.

Where it is not like `Practice`: its copies take their physics steps a
group at a time (`group`), each group's eight steps in a row so that its
copies' models and data (about 150 KB each) stay in the CPU's cache, and
what the engine's steps read after the 4th and 8th physics step is kept and
read for all the copies at once afterwards. The copies do not touch each
other, so this changes nothing they do.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

import fighter_env as fe

# What `step` can report for each copy, by the names `Practice.step`'s info
# gives them.
INFO_NAMES = ("task", "effort", "guard", "jump", "speed", "move", "proper", "landed", "landing_speed", "punched",
              "guard_hit", "guard_hit_speed", "shaping")


def _gather(views, out: np.ndarray) -> np.ndarray:
    """Copies each copy's MuJoCo array (a view held for the whole run) into
    a row of `out`."""
    for k, v in enumerate(views):
        out[k] = v
    return out


class PracticeBatch:
    """`len(seeds)` copies practising together, each as its own
    `fighter_env.Practice(folder, seed, vary, punches)` would; `info` names
    the columns of the info rows `step` gives (`INFO_NAMES`); `group` copies
    at a time go through their physics steps (0: all)."""

    def __init__(self, folder: Path, seeds, vary: bool = True, punches: bool = True, info=INFO_NAMES,
                 group: int = 0):
        self.games = [fe.Practice(Path(folder), int(s), vary, punches) for s in seeds]
        self.n = n = len(self.games)
        self.speed_joints = self.games[0].f.speed_strength_joints
        self.vary, self.punches = vary, punches
        self.info_names = list(info)
        for name in self.info_names:
            if name not in INFO_NAMES:
                raise KeyError(f"PracticeBatch cannot report {name!r}")
        g0 = self.games[0]
        f0 = g0.f
        m0 = f0.model
        self.H = f0.H
        self.h = m0.opt.timestep
        # Each copy's MuJoCo arrays, held for the whole run (MuJoCo keeps
        # them where they are for as long as the model and data live).
        self.models = [g.f.model for g in self.games]
        self.datas = [g.f.data for g in self.games]
        self.rngs = [g.rng for g in self.games]
        self.xpos = [d.site_xpos for d in self.datas]
        self.qvel = [d.qvel for d in self.datas]
        self.qpos = [d.qpos for d in self.datas]
        self.ctrl = [d.ctrl for d in self.datas]
        self.force = [d.actuator_force for d in self.datas]
        self.mocap = [d.mocap_pos for d in self.datas]
        self.xfrc = [d.xfrc_applied for d in self.datas]
        self.frc = [m.jnt_actfrcrange for m in self.models]
        # Where things are (the same in every copy).
        self.pelvis_a, self.pelvis_b = f0.pelvis
        self.thorax_a, self.thorax_b = f0.thorax
        self.feet = np.array(f0.feet)
        self.fists = np.array(f0.fists)
        self.bone_a, self.bone_b = f0.bone_a, f0.bone_b
        self.rest_own = f0.rest_own
        self.arm_a = np.array([[a for a, _ in ends] for ends, _ in f0.arms])
        self.arm_b = np.array([[b for _, b in ends] for ends, _ in f0.arms])
        self.arm_j = np.array([joints for _, joints in f0.arms])
        self.arm_share = np.array([1.0, 1.0, 0.5])
        self.knuckles = np.array(g0.knuckles)
        self.shoulders = np.array(g0.shoulders)
        self.arm_length = np.array([g.arm_length for g in self.games])
        self.jaw_site = g0.jaw_site
        self.chest = g0.chest_body
        self.vadr, self.servo, self.speed_act, self.jids = f0.vadr, f0.servo, f0.speed_act, g0.jids
        self.fastest = g0.fastest
        self.move_speeds = np.array(g0.speeds)
        self.ranges = f0.ranges
        self.trunk_still = f0.trunk_still
        self.max_torque, self.total_strength = f0.max_torque, f0.total_strength
        # The trunk's turn, if the copy has it (`Fighter.turns_trunk`).
        self.turns_trunk = f0.turns_trunk
        self.seat_act = f0.seat_act
        self.stance_hip_turn = f0.stance_hip_turn
        self.room = f0.meta["guard_room_m"]
        self.hand_geoms, self.head_geom = g0.hand_geoms, g0.head_geom
        self.guard_geoms = {int(g) for g in g0.guard_geoms}
        # The aims' jump's weights while a punch goes out, by its hand (the
        # trunk's and legs' share `fighter_env.PUNCH_BODY_JUMP` where the
        # practice has it).
        self.punch_weights = np.ones((2, fe.JOINTS))
        for hand in range(2):
            self.punch_weights[hand, fe.ARM_PLACES[hand]] = 0.0
            self.punch_weights[hand, fe.TRUNK_PLACES + fe.LEG_PLACES] = getattr(fe, "PUNCH_BODY_JUMP", 0.25)
        self.effort_places = np.array([fe.ARM_PLACES[1 - hand] + fe.NECK_AND_HEAD for hand in range(2)])
        # Room for what is gathered from the copies.
        self.X = np.zeros((n, m0.nsite, 3))
        self._qp = np.zeros((n, m0.nq))
        self._af = np.zeros((n, m0.nu))
        self.rows = np.arange(n)
        # The joints the muscles turn as one block of the model's rows (with
        # the rows between them, such as the trunk's slides, written back as
        # they were), so that each copy's limits go in, and its joints'
        # speeds come out, in one slice.
        if not np.array_equal(self.vadr, self.jids):
            raise RuntimeError("the hinges' speeds and limits are not in the same rows")
        first, last = int(self.jids.min()), int(self.jids.max()) + 1
        self.j_rows, self.j_cols = slice(first, last), self.jids - first
        self.frc_block = np.repeat(m0.jnt_actfrcrange[first:last][None], n, axis=0)
        self._v = np.zeros((n, last - first))
        if self.turns_trunk:
            seat = np.asarray(self.seat_act)
            contiguous = np.array_equal(seat, np.arange(seat[0], seat[0] + len(seat)))
            self.seat_ctrl = slice(int(seat[0]), int(seat[0]) + len(seat)) if contiguous else seat
        group = group or n
        self.groups = [slice(a, min(a + group, n)) for a in range(0, n, group)]
        # Each copy's practice, as its `Practice` keeps it.
        z = lambda dtype=float: np.zeros(n, dtype=dtype)  # noqa: E731
        self.time, self.held, self.move, self.move_left, self.age = z(), z(int), z(int), z(), z()
        self.first = z(bool)
        self.last = np.zeros((n, fe.ACT), dtype=np.float32)
        self.push_in, self.push_left, self.push_force = z(), z(), z()
        self.gap, self.gap_left, self.partner_x = z(), z(), z()
        self.delay = z(int)
        self.up = np.zeros((n, fe.JOINTS))
        self.neg_down = np.zeros((n, fe.JOINTS))
        self.knuckles_then = np.zeros((n, 2, 3))
        self.hips_before = np.zeros((n, 2))
        self.turns_before = np.zeros((n, fe.JOINTS))
        self.obs = np.zeros((n, fe.OBS), dtype=np.float32)
        self.phi = z()
        self.seats = np.zeros((n, 4))
        self.seat_speeds = np.zeros((n, 4))
        self.seat_wanted = np.zeros((n, 4))
        # The punch under way (`fighter_env.Punch`), one field an array.
        self.p_on, self.p_hand, self.p_guard, self.p_set_off, self.p_age = z(bool), z(int), z(), z(bool), z()
        self.p_thrown, self.p_bent_back, self.p_fastest, self.p_proper_done = z(bool), z(bool), z(), z(bool)
        self.p_landed, self.p_landed_speed, self.p_landed_after = z(bool), z(), z()
        self.p_paid_on, self.p_paid, self.p_back_paid, self.p_counted = z(bool), z(), z(bool), z(bool)
        self.p_guard_share, self.p_guard_speed, self.p_guard_paid, self.p_guard_counted = z(), z(), z(), z(bool)
        for k in range(n):
            self._pull(k)

    # -- copies begun again ---------------------------------------------
    def _pull(self, k: int) -> None:
        """Takes copy `k`'s practice from its `Practice`, just reset."""
        g = self.games[k]
        if g.punch is not None:
            raise RuntimeError("a copy began with a punch under way")
        self.time[k], self.held[k], self.move[k], self.move_left[k], self.age[k] = g.time, g.held, g.move, g.move_left, g.age
        self.first[k] = g.first_after_key
        self.last[k] = g.last
        self.push_in[k], self.push_left[k] = g.push_in, g.push_left
        self.gap[k], self.gap_left[k] = g.gap, g.gap_left
        self.partner_x[k] = self.mocap[k][0, 0]
        self.delay[k] = g.delay
        self.up[k], self.neg_down[k] = g.up, -g.down
        self.knuckles_then[k] = g.knuckles_then
        self.hips_before[k] = g.before["hips"]
        self.turns_before[k] = g.before["turns"]
        self.obs[k] = g.obs
        self.phi[k] = g.phi
        self.seats[k], self.seat_speeds[k], self.seat_wanted[k] = g.seats, g.seat_speeds, g.seat_wanted
        self.X[k] = self.xpos[k]
        self.p_on[k] = False

    def _new_punch(self, k: int, hand: int, guard: float) -> None:
        self.p_on[k], self.p_hand[k], self.p_guard[k], self.p_set_off[k], self.p_age[k] = True, hand, guard, False, 0.0
        self.p_thrown[k] = self.p_bent_back[k] = self.p_proper_done[k] = False
        self.p_fastest[k] = 0.0
        self.p_landed[k] = self.p_paid_on[k] = self.p_back_paid[k] = self.p_counted[k] = False
        self.p_guard_share[k] = self.p_guard_speed[k] = self.p_guard_paid[k] = 0.0
        self.p_guard_counted[k] = False

    def reset(self) -> np.ndarray:
        """Every copy begun again (`Practice.reset`), as the worker's `reset`."""
        for k, g in enumerate(self.games):
            g.reset()
            self._pull(k)
        return self.obs.copy()

    # -- reading every copy at once ----------------------------------------
    def _turns(self, X: np.ndarray) -> np.ndarray:
        """`Fighter.turns` of every copy."""
        a, b = X[:, self.bone_a[:, 0]], X[:, self.bone_a[:, 1]]
        angle_a = np.arctan2(b[..., 2] - a[..., 2], b[..., 0] - a[..., 0])
        a, b = X[:, self.bone_b[:, 0]], X[:, self.bone_b[:, 1]]
        angle_b = np.arctan2(b[..., 2] - a[..., 2], b[..., 0] - a[..., 0])
        return fe.wrap(angle_b - angle_a - self.rest_own)

    def _guard_off(self, X: np.ndarray, turns: np.ndarray) -> np.ndarray:
        """`Fighter.guard_off` of every copy: (n, 2), lead hand then rear."""
        a, b = X[:, self.arm_a], X[:, self.arm_b]  # (n, side, part, xyz)
        along_x = (b[..., 0] - a[..., 0]) * self.arm_share
        along_z = (b[..., 2] - a[..., 2]) * self.arm_share
        # Each part turned back by its joints' turns so far, both arms at
        # once; summed part by part in `guard_off`'s order (numpy's `sum`
        # would add them in another order and round differently).
        off = np.cumsum(turns[:, self.arm_j], axis=2)
        c, s = np.cos(-off), np.sin(-off)
        held_x, held_z = along_x * c - along_z * s, along_x * s + along_z * c
        now_x = along_x[..., 0] + along_x[..., 1] + along_x[..., 2]
        now_z = along_z[..., 0] + along_z[..., 1] + along_z[..., 2]
        back_x = held_x[..., 0] + held_x[..., 1] + held_x[..., 2]
        back_z = held_z[..., 0] + held_z[..., 1] + held_z[..., 2]
        return np.hypot(now_x - back_x, now_z - back_z)

    def _fist_touches(self, k: int, hand: int) -> tuple[bool, bool]:
        """`Practice.fist_on_head` and `Practice.fist_on_guard` for copy `k`,
        from one look at its contacts."""
        d = self.datas[k]
        if d.ncon == 0:
            return False, False
        fist, head, guard = self.hand_geoms[hand], self.head_geom, self.guard_geoms
        on_head = on_guard = False
        for g1, g2 in d.contact.geom.tolist():
            other = g2 if g1 == fist else g1 if g2 == fist else None
            if other == head:
                on_head = True
            elif other in guard:
                on_guard = True
        return on_head, on_guard

    def _seat_aims(self, actions: np.ndarray) -> np.ndarray:
        """`Fighter.seat_aims` of every copy: (n, 4) metres."""
        hip = np.clip(actions[:, 18], -1.0, 1.0).astype(float)
        chest = np.clip(actions[:, 19], -1.0, 1.0).astype(float)
        stance = self.stance_hip_turn
        hip_turn = np.where(hip >= 0.0, stance + hip * (fe.HIP_TURNS[1] - stance), stance + hip * (stance - fe.HIP_TURNS[0]))
        slide = np.where(chest[:, None] >= 0.0, fe.CHEST_TURNED_IN * chest[:, None], fe.CHEST_TURNED_OUT * (-chest)[:, None])
        return np.stack([slide[:, 0], slide[:, 1], hip_turn - stance, -(hip_turn - stance)], axis=1) * self.H

    def _seat_step(self, group: slice) -> None:
        """`Practice._seat_step` of the copies of `group`."""
        dt = 4 * self.h
        speeds = self.seat_speeds[group]
        step = np.clip(self.seat_wanted[group] - self.seats[group], -fe.SEAT_SPEED * dt, fe.SEAT_SPEED * dt)
        change = step / dt - speeds
        most = fe.SEAT_PICKUP * dt
        too_fast = np.abs(change) > most
        step = np.where(too_fast, (speeds + np.sign(change) * most) * dt, step)
        self.seat_speeds[group] = step / dt

    def _physics(self, group: slice, aims, seat_aims, punch, proper, seen_x, seen_force) -> None:
        """`Practice.step`'s eight physics steps for the copies of `group`:
        the new aims a moment late, the trunk's seats, each joint's muscles
        no stronger than their speed lets them, a step, a punch landing on
        the head or into the guard; and after the 4th and 8th steps a punch's
        fastest and whether it is done as a proper punch (`proper` its pay),
        which the later steps read, and what the rest of the engine's steps
        read (`seen_x`, `seen_force`), read for all the copies afterwards."""
        h, H = self.h, self.H
        ks = range(group.start, group.stop)
        delayed = [[] for _ in range(fe.STEPS_PER_ACTION)]
        for k in ks:
            delayed[self.delay[k]].append(k)
        watching = [k for k in ks if punch[k] and not self.p_landed[k]]
        up, neg_down = self.up[group], self.neg_down[group]
        block = self.frc_block[group]
        speeds = self._v[group]
        trunk = self.turns_trunk
        seats = self.seats[group]
        j_rows, j_cols, seat_ctrl, fastest = self.j_rows, self.j_cols, getattr(self, "seat_ctrl", None), self.fastest
        mj_step = mujoco.mj_step
        # Each copy's arrays and its row in the group, looked up once (the
        # loops below run eight times a copy).
        members = [(i, self.qvel[k], self.frc[k], self.ctrl[k], self.models[k], self.datas[k], seats[i], block[i], speeds[i])
                   for i, k in enumerate(ks)]
        for sub in range(fe.STEPS_PER_ACTION):
            for k in delayed[sub]:
                self.ctrl[k][self.servo] = aims[k]
                self.ctrl[k][self.speed_act] = aims[k]
                if trunk:
                    self.seat_wanted[k] = seat_aims[k]
            if trunk:
                if sub % 4 == 0:
                    self._seat_step(group)
                seats += self.seat_speeds[group] * h
                for _, qvel, _, ctrl, _, _, seat, _, speed in members:
                    ctrl[seat_ctrl] = seat
                    speed[:] = qvel[j_rows]
            else:
                for _, qvel, _, _, _, _, _, _, speed in members:
                    speed[:] = qvel[j_rows]
            # Each way's muscles no stronger than their speed lets them.
            v = speeds[:, j_cols] / fastest
            shares = fe.strength_shares(v, self.speed_joints)
            block[:, j_cols, 1] = up * shares[:, : fe.JOINTS]
            block[:, j_cols, 0] = neg_down * shares[:, fe.JOINTS :]
            for _, _, frc, _, model, data, _, rows, _ in members:
                frc[j_rows] = rows
                mj_step(model, data)
            for k in watching[:]:
                hk = self.p_hand[k]
                on_head, on_guard = self._fist_touches(k, hk)
                on_guard = not on_head and not self.p_proper_done[k] and on_guard
                if on_head or on_guard:
                    then = self.knuckles_then[k, hk] if sub < 4 else seen_x[0][k, self.knuckles[hk]]
                    p = self.xpos[k][self.knuckles[hk]]
                    speed_now = float(np.linalg.norm(p - then)) / (h * (sub % 4 + 1))
                    if on_head:
                        self.p_landed_speed[k], self.p_landed_after[k] = speed_now, self.p_age[k]
                        self.p_landed[k] = True
                        watching.remove(k)
                    else:
                        share = fe.landing_share(speed_now, self.p_age[k])
                        if share > self.p_guard_share[k]:
                            self.p_guard_share[k], self.p_guard_speed[k] = share, speed_now
            if sub % 4 == 3:
                at = sub // 4
                for k in ks:
                    seen_x[at][k] = self.xpos[k]
                    seen_force[at][k] = self.force[k]
                    if not punch[k] or self.p_proper_done[k]:
                        continue
                    # The punch's fastest so far, and whether it is done as
                    # a proper punch (a guard hit later in this action reads it).
                    hk = self.p_hand[k]
                    xp = self.xpos[k]
                    knuckle = xp[self.knuckles[hk]]
                    then = self.knuckles_then[k, hk] if at == 0 else seen_x[0][k, self.knuckles[hk]]
                    self.p_fastest[k] = max(self.p_fastest[k], float(np.linalg.norm(knuckle - then)) / (4 * h))
                    straight = float(np.linalg.norm(knuckle - xp[self.shoulders[hk]]) / self.arm_length[k, hk])
                    if self.p_landed[k] or straight > fe.PROPER_REACH:
                        self.p_proper_done[k] = True
                        aim_off = (knuckle[2] / H - xp[self.jaw_site][2] / H) * fe.METRES / fe.PROPER_AIM
                        proper[k] += fe.PROPER_PUNCH_PAY * fe.landing_share(self.p_fastest[k], self.p_age[k]) * math.exp(-aim_off * aim_off)

    # -- an action for every copy ------------------------------------------
    def step(self, actions: np.ndarray):
        """One action for every copy ((n, 20)): what each sees next, its pay,
        whether it fell, whether its try ran out, what it saw as it ended
        (zero for the rest) and its info rows, a copy that fell or ran out
        begun again (as the worker does: `Practice.step`, then
        `Practice.reset`)."""
        n, H, A, h = self.n, self.H, fe.ACTION_SECONDS, self.h
        actions = np.asarray(actions, dtype=np.float32)
        # `Fighter.aims`, its clip and halving in single precision as there.
        along = (np.clip(actions[:, : fe.JOINTS], -1.0, 1.0) + 1.0) / 2.0
        aims = self.ranges[:, 0] + along * (self.ranges[:, 1] - self.ranges[:, 0])
        X = self.X
        hips_before = X[:, self.pelvis_b][:, [0, 2]] / H
        if self.punches:
            # `Practice._move_partner`.
            self.gap_left = self.gap_left - A
            for k in np.flatnonzero(self.gap_left <= 0.0):
                r = self.rngs[k]
                self.gap[k] = r.uniform(*fe.PARTNER_GAPS)
                self.gap_left[k] = r.uniform(1.0, 3.0)
            hips_x = X[:, self.pelvis_b, 0]
            x = self.partner_x
            wanted = hips_x + self.gap * H
            most = fe.PARTNER_SPEED * A
            moved = x + np.clip(wanted - x, -most, most)
            nearest = hips_x + fe.PARTNER_NEAREST * H
            x = np.where(nearest > moved, nearest, moved)
            for k in range(n):
                self.mocap[k][0, 0] = x[k]
            self.partner_x = x
        # Pushed now and then.
        self.push_in = self.push_in - A
        if self.vary:
            for k in np.flatnonzero(self.push_in <= 0.0):
                r = self.rngs[k]
                self.push_in[k] = r.uniform(1.5, 4.0)
                self.push_left[k] = 0.1
                self.push_force[k] = r.choice([-1.0, 1.0]) * r.uniform(50.0, 250.0)
        for k in np.flatnonzero(self.push_left > 0.0):
            self.xfrc[k][self.chest, 0] = self.push_force[k]
        seat_aims = self._seat_aims(actions) if self.turns_trunk else None
        punch = self.p_on.copy()
        hand = np.where(punch, self.p_hand, -1)
        # The physics, a group of copies at a time (each group's eight steps
        # in a row, so that its copies stay in the CPU's cache), what the
        # engine's steps read kept as they were after its 4th and 8th step.
        effort, guard, unasked, proper = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        seen_x = [np.empty_like(self.X) for _ in range(2)]
        seen_force = [np.empty_like(self._af) for _ in range(2)]
        for group in self.groups:
            self._physics(group, aims, seat_aims, punch, proper, seen_x, seen_force)
        steps = 0
        turns = straight = None
        for at in range(2):
            # A step of the engine (1/60 s) had played.
            steps += 1
            X = seen_x[at]
            knuckles = X[:, self.knuckles]
            self.knuckles_then = knuckles
            force = seen_force[at]
            torque = force[:, self.servo] + force[:, self.speed_act]
            share = np.clip(np.abs(torque) / self.max_torque, 0.0, 1.0)
            worked = self.max_torque * share * share
            used = np.sum(worked, axis=1) / self.total_strength
            free = np.flatnonzero(punch & (self.p_age < fe.PUNCH_EFFORT_FREE))
            if free.size:
                places = self.effort_places[self.p_hand[free]]
                used[free] = np.sum(worked[free[:, None], places], axis=1) / self.total_strength
            effort = effort + used
            turns = self._turns(X)
            off = self._guard_off(X, turns) - self.room
            off = np.where(off > 0.0, off, 0.0)
            guard = guard + (np.where(hand != 0, off[:, 0], 0.0) + np.where(hand != 1, off[:, 1], 0.0))
            straight = np.linalg.norm(knuckles - X[:, self.shoulders], axis=-1) / self.arm_length
            past = (straight - fe.UNASKED_REACH) / (1.0 - fe.UNASKED_REACH)
            past = np.where(0.0 > past, 0.0, past)
            past = np.where(1.0 < past, 1.0, past)
            for side in range(2):
                is_hand = hand == side
                s = straight[:, side]
                thrown = is_hand & ~self.p_thrown & (s > fe.PUNCH_THROWN)
                bent = is_hand & self.p_thrown & (s < fe.PUNCH_BENT_BACK)
                self.p_thrown |= thrown
                self.p_bent_back |= bent
                adds = np.where(is_hand, self.p_bent_back, True)
                unasked = np.where(adds, unasked + past[:, side], unasked)
        self.X = X
        pushed = self.push_left > 0.0
        self.push_left = np.where(pushed, self.push_left - A, self.push_left)
        for k in np.flatnonzero(pushed & (self.push_left <= 0.0)):
            self.xfrc[k][self.chest, :] = 0.0
        self.time = self.time + A
        hips = X[:, self.pelvis_b][:, [0, 2]] / H
        speed = (hips[:, 0] - hips_before[:, 0]) / A * H
        hips_x = X[:, self.pelvis_b, 0] / H
        reach = X[:, self.fists, 0] / H - hips_x[:, None]
        # The pay.
        paid = np.zeros(n)
        hand_row = np.where(punch, self.p_hand, 0)
        for k in np.flatnonzero(punch):
            pk = 0.0
            # A hard punch into the guard, by its hardest contact so far.
            owed = fe.GUARD_HIT_SHARE * fe.LANDING_PAY * self.p_guard_share[k]
            if owed > self.p_guard_paid[k] and not self.p_paid_on[k]:
                pk += owed - self.p_guard_paid[k]
                self.p_guard_paid[k] = owed
            if self.p_landed[k] and not self.p_paid_on[k]:
                self.p_paid_on[k] = True
                self.p_paid[k] = fe.LANDING_PAY * fe.landing_share(self.p_landed_speed[k], self.p_landed_after[k])
                pk += max(self.p_paid[k] - self.p_guard_paid[k], 0.0)
            out = reach[k, hand_row[k]] - self.p_guard[k]
            if self.p_paid_on[k] and self.p_set_off[k] and out < fe.FIST_SET_OFF and not self.p_back_paid[k]:
                self.p_back_paid[k] = True
                pk += self.p_paid[k] * fe.BACK_PAY * fe.back_share(self.p_age[k] + A - self.p_landed_after[k])
            paid[k] = pk
        wrong = np.where(punch, speed, speed - self.move_speeds[self.held])
        # Squared with `pow`, as `Practice` squares a float.
        squared = np.array([w**2 for w in wrong.tolist()])
        going = np.exp(-4.0 * squared)
        task = np.where(punch, paid + going, going)
        weights = np.where(self.first[:, None], 0.0, np.where(punch[:, None], self.punch_weights[hand_row], 1.0))
        jump = np.mean(weights * (actions[:, : fe.JOINTS] - self.last[:, : fe.JOINTS]) ** 2, axis=1)
        steps = max(steps, 1)
        pay = (task + proper - fe.EFFORT_COST * effort / steps - fe.GUARD_COST * guard / steps
               - fe.UNASKED_PUNCH_COST * unasked / steps - fe.AIM_JUMP_COST * jump)
        # `Fighter.fallen` and `Fighter.leans`.
        pelvis_high = X[:, self.pelvis_a][:, [0, 2]] / H
        thorax_low, thorax_high = X[:, self.thorax_a][:, [0, 2]] / H, X[:, self.thorax_b][:, [0, 2]] / H
        lean_pelvis = np.arctan2(pelvis_high[:, 0] - hips[:, 0], pelvis_high[:, 1] - hips[:, 1])
        lean_chest = np.arctan2(thorax_high[:, 0] - thorax_low[:, 0], thorax_high[:, 1] - thorax_low[:, 1])
        finite = np.all(np.isfinite(_gather(self.qpos, self._qp)), axis=1)
        fell = (hips[:, 1] < fe.FALLEN_HIPS) | (np.abs(lean_chest) > fe.FALLEN_LEAN) | ~finite
        self.last = actions.copy()
        info = {"task": task, "effort": effort / steps, "guard": guard / steps, "jump": jump, "speed": speed,
                "move": self.move.astype(float), "proper": proper}
        guarded = punch & (self.p_guard_paid > 0.0) & ~self.p_guard_counted
        self.p_guard_counted |= guarded
        info["guard_hit"] = guarded.astype(float)
        info["guard_hit_speed"] = np.where(guarded, self.p_guard_speed, 0.0)
        counted = punch & self.p_paid_on & ~self.p_counted
        self.p_counted |= counted
        info["landed"] = counted.astype(float)
        info["landing_speed"] = np.where(counted, self.p_landed_speed, 0.0)
        # The punch goes on, or is over (`World::follow_punch`).
        self.first[:] = False
        self.p_age = np.where(punch, self.p_age + A, self.p_age)
        out = reach[self.rows, hand_row] - self.p_guard
        over = np.where(self.p_set_off, out < fe.FIST_SET_OFF, ~(out > fe.FIST_SET_OFF) & (self.p_age > fe.PUNCH_WAITS))
        self.p_set_off = np.where(punch & ~self.p_set_off, out > fe.FIST_SET_OFF, self.p_set_off)
        ended = punch & over
        self.p_on = punch & ~over
        self.move = np.where(ended, self.held, self.move)
        self.age = np.where(ended, 0.0, self.age + A)
        # The keys, as the engine's `World::choose_move` takes them: a new
        # held move ends a punch under way, a punch's key replaces one.
        self.move_left = self.move_left - A
        punched = np.zeros(n)
        chance = A / fe.PUNCH_EVERY
        for k in range(n):
            r = self.rngs[k]
            if self.move_left[k] <= 0.0:
                self.p_on[k] = False
                self.held[k] = int(r.choice([0, 0, 1, 2]))
                self.move_left[k] = r.uniform(0.5, 3.0)
                self.move[k] = self.held[k]
                self.age[k] = 0.0
            elif self.punches and r.random() < chance:
                hk = int(r.integers(0, 2))
                self._new_punch(k, hk, reach[k, hk])
                self.move[k] = fe.JAB if hk == 0 else fe.CROSS
                self.age[k] = fe.PUNCH_CLOCK_START
                self.first[k] = True
                punched[k] = 1.0
        info["punched"] = punched
        out_of_time = self.time >= fe.TRY_SECONDS
        # The punches' shaping (`Practice.potential`).
        shaped = ~fell & self.p_on & ~self.p_proper_done & ~self.p_landed
        phi = np.where(shaped, fe.PUNCH_SHAPE * straight[self.rows, np.where(self.p_on, self.p_hand, 0)], 0.0)
        shaping = fe.SHAPE_GAMMA * phi - self.phi
        self.phi = phi
        pay = pay + shaping
        info["shaping"] = shaping
        # What each sees next (`Fighter.observation`), but a copy that fell.
        o = np.zeros((n, fe.OBS), dtype=np.float32)
        o[:, fe.HIPS] = hips[:, 1]
        o[:, fe.SPEED : fe.SPEED + 2] = (hips - self.hips_before) / A
        o[:, fe.LEANS] = lean_pelvis
        o[:, fe.LEANS + 1] = lean_chest
        o[:, fe.TURNS : fe.TURNS + fe.JOINTS] = turns
        o[:, fe.TURN_SPEEDS : fe.TURN_SPEEDS + fe.JOINTS] = fe.wrap(turns - self.turns_before) / A * 0.1
        feet = X[:, self.feet][..., [0, 2]] / H
        fists = X[:, self.fists][..., [0, 2]] / H
        for side in range(2):
            at = fe.PLACES + 4 * side
            o[:, at : at + 2] = feet[:, side] - hips
            o[:, at + 2 : at + 4] = fists[:, side] - hips
        if self.turns_trunk:
            seats, speeds = self.seats, self.seat_speeds
            o[:, fe.TRUNK : fe.TRUNK + 6] = np.stack([
                10.0 * (self.stance_hip_turn + seats[:, 2] / H), 10.0 * seats[:, 0] / H, 10.0 * seats[:, 1] / H,
                speeds[:, 2] / H, speeds[:, 0] / H, speeds[:, 1] / H], axis=1).astype(np.float32)
        else:
            o[:, fe.TRUNK : fe.TRUNK + 6] = self.trunk_still
        o[self.rows, fe.MOVE + self.move] = 1.0
        o[:, fe.AGE] = np.where(fe.MOVE_AGE_MOST < self.age, fe.MOVE_AGE_MOST, self.age) / fe.MOVE_AGE_MOST
        if self.punches:
            jaw = X[:, self.jaw_site][:, [0, 2]] / H
            o[:, fe.OTHER] = 1.0
            o[:, fe.OTHER + 1 : fe.OTHER + 3] = jaw - hips
        o[:, fe.LAST :] = self.last
        stood = ~fell
        self.obs[stood] = o[stood]
        self.hips_before[stood] = hips[stood]
        self.turns_before[stood] = turns[stood]
        # A copy that fell or ran out begins again.
        done = fell | out_of_time
        final = np.zeros((n, fe.OBS), dtype=np.float32)
        final[done] = self.obs[done]
        for k in np.flatnonzero(done):
            self.games[k].reset()
            self._pull(k)
        infos = np.stack([info[name] for name in self.info_names], axis=1).astype(np.float32)
        return self.obs.copy(), pay.astype(np.float32), fell, out_of_time, final, infos


class PracticeList:
    """The same interface as `PracticeBatch` over plain `Practice` copies,
    stepped one at a time (the old worker's loop): the reference, and what
    the pool falls back to."""

    def __init__(self, folder: Path, seeds, vary: bool = True, punches: bool = True, info=INFO_NAMES):
        self.games = [fe.Practice(Path(folder), int(s), vary, punches) for s in seeds]
        self.n = len(self.games)
        self.info_names = list(info)

    def reset(self) -> np.ndarray:
        return np.stack([g.reset() for g in self.games])

    def step(self, actions: np.ndarray):
        n = self.n
        obs = np.zeros((n, fe.OBS), dtype=np.float32)
        final = np.zeros((n, fe.OBS), dtype=np.float32)
        pay = np.zeros(n, dtype=np.float32)
        fell = np.zeros(n, dtype=bool)
        out = np.zeros(n, dtype=bool)
        infos = np.zeros((n, len(self.info_names)), dtype=np.float32)
        for k, g in enumerate(self.games):
            o, r, f, t, info = g.step(actions[k])
            pay[k], fell[k], out[k] = r, f, t
            infos[k] = [info[name] for name in self.info_names]
            if f or t:
                final[k] = o
                o = g.reset()
            obs[k] = o
        return obs, pay, fell, out, final, infos
