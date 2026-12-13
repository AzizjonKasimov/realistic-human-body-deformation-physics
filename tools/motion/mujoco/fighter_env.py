"""The MuJoCo practice gym's fighter: the rigid copy `build_model.py` writes,
read as the engine reads its fighter, so that an AI trained here sees and
acts exactly as the engine's one AI does (`one_ai::free_observation`,
`one_ai::free_turns`, `--last-action`): 80 numbers in, 20 out, 30 times a
second.

What it sees, in order (`learner_health.py`'s names):
  0      hips height (the pelvis's lower end over the floor, body heights)
  1, 2   hips speed forward and up over the last action (body heights a second)
  3, 4   pelvis lean, chest lean (radians from upright)
  5-20   each joint's turn (radians from its aim in the stance)
  21-36  each joint's turning speed over the last action, times 0.1
  37-44  the lead foot's and fist's, then the rear's, place from the hips
  45-50  the trunk's turn and slides and their speeds (pinned here: the stance's)
  51-55  the move: stand, advance, retreat, jab, cross (one of them 1)
  56     the move's age over 2 s, at most 1
  57-59  whether there is another fighter, and its jaw from the hips (none here)
  60-79  its own last action
What it does: 20 numbers in [-1, 1], each of the first 16 a joint's aim from
the low end of its range (-1) to the high (1); the toes' two (16, 17) and the
trunk's two (18, 19) are not read here, the trunk held as the stance holds it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

OBS = 80
ACT = 20
JOINTS = 16
FIGHT = 60  # what it sees of the fight, before its own last action
STEPS_PER_ACTION = 8  # 1/30 s at the copy's 1/240 s step
ACTION_SECONDS = 1.0 / 30.0
MOVE_AGE_MOST = 2.0
FALLEN_HIPS = 0.30
FALLEN_LEAN = 1.1
# Indices of what it sees.
HIPS, SPEED, LEANS, TURNS, TURN_SPEEDS, PLACES, TRUNK, MOVE, AGE, OTHER, LAST = (
    0, 1, 3, 5, 21, 37, 45, 51, 56, 57, 60,
)
STAND, ADVANCE, RETREAT = 0, 1, 2


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class Fighter:
    """One copy of the fighter in its own world, read and moved as the
    engine's one AI reads and moves its fighter."""

    def __init__(self, folder: Path = Path("output/mujoco")):
        self.model = mujoco.MjModel.from_xml_path(str(folder / "fighter.xml"))
        self.data = mujoco.MjData(self.model)
        meta = json.loads((folder / "fighter_meta.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.H = meta["height_m"]
        m = self.model
        self.qadr = np.array([m.jnt_qposadr[m.joint(name).id] for name in meta["hinge_names"]])
        self.vadr = np.array([m.jnt_dofadr[m.joint(name).id] for name in meta["hinge_names"]])
        self.ranges = np.array(meta["turn_ranges"])
        self.rest_own = np.array(meta["rest_own"])
        self.turn_now = np.array(meta["turn_now"])
        rig = meta["rig"]
        self.site = lambda bone, end: m.site(f"bone{bone}_{end}").id
        self.pelvis = (self.site(rig["pelvis"], "a"), self.site(rig["pelvis"], "b"))
        self.thorax = (self.site(rig["thoracic"], "a"), self.site(rig["thoracic"], "b"))
        self.feet = [self.site(b, "mid") for b in rig["feet"]]
        self.fists = [self.site(b, "mid") for b in rig["hands"]]
        pairs = meta["hinge_bones"]
        self.bone_a = np.array([[self.site(a, "a"), self.site(a, "b")] for a, _ in pairs])
        self.bone_b = np.array([[self.site(b, "a"), self.site(b, "b")] for _, b in pairs])
        # The arms, for how far each hand stands off its guard
        # (`World::guard_off`): upper arm, forearm, hand, and their joints.
        self.arms = []
        for side, (upper, fore, hand) in enumerate(zip(rig["upper_arms"], rig["forearms"], rig["hands"])):
            base = 4 if side == 0 else 10
            self.arms.append(([(self.site(b, "a"), self.site(b, "b")) for b in (upper, fore, hand)], [base, base + 1, base + 2]))
        self.trunk_seen = np.array(meta["observation"][TRUNK:MOVE], dtype=np.float32)
        self.total_strength = float(np.sum(meta["max_torque"])) * 2.0
        self.max_torque = np.array(meta["max_torque"])
        self.servo = np.arange(0, 2 * JOINTS, 2)
        self.speed_act = self.servo + 1
        self.root_z = m.jnt_qposadr[m.joint("root_z").id]

    # -- reading -------------------------------------------------------
    def own(self, site: int) -> np.ndarray:
        """A site's place in the fighter's own frame (forward, up), in body
        heights: the copy's world x and z over its height (it stands at x 0)."""
        p = self.data.site_xpos[site]
        return np.array([p[0], p[2]]) / self.H

    def bone_angle(self, ends) -> np.ndarray:
        p = self.data.site_xpos
        a, b = p[ends[..., 0]], p[ends[..., 1]]
        return np.arctan2(b[..., 2] - a[..., 2], b[..., 0] - a[..., 0])

    def turns(self) -> np.ndarray:
        """Each joint's turn as the engine reads it (`read_fighter`): the
        angle between its bones less the one its aim in the stance holds."""
        return wrap(self.bone_angle(self.bone_b) - self.bone_angle(self.bone_a) - self.rest_own)

    def reading(self) -> dict:
        hips = self.own(self.pelvis[1])
        return {
            "hips": hips,
            "turns": self.turns(),
            "feet": [self.own(s) for s in self.feet],
            "fists": [self.own(s) for s in self.fists],
        }

    @staticmethod
    def lean_up(low: np.ndarray, high: np.ndarray) -> float:
        return math.atan2(high[0] - low[0], high[1] - low[1])

    def leans(self) -> tuple[float, float]:
        pelvis = self.lean_up(self.own(self.pelvis[1]), self.own(self.pelvis[0]))
        chest = self.lean_up(self.own(self.thorax[0]), self.own(self.thorax[1]))
        return pelvis, chest

    def guard_off(self) -> list[float]:
        """How far each hand stands from where its guard holds it, in metres
        (`World::guard_off`): the arm's bones as they are, set against them
        turned back by their joints' turns."""
        p = self.data.site_xpos
        turns = self.turns()
        out = []
        for ends, joints in self.arms:
            now = np.zeros(2)
            held = np.zeros(2)
            off = 0.0
            for part, ((a, b), j) in enumerate(zip(ends, joints)):
                off += turns[j]
                share = 0.5 if part == 2 else 1.0
                along = np.array([p[b][0] - p[a][0], p[b][2] - p[a][2]]) * share
                c, s = math.cos(-off), math.sin(-off)
                now += along
                held += np.array([along[0] * c - along[1] * s, along[0] * s + along[1] * c])
            out.append(float(np.hypot(*(now - held))))
        return out

    def observation(self, before: dict | None, move: int, age: float, last_action: np.ndarray) -> np.ndarray:
        """What the one AI sees (`one_ai::free_observation`), `before` the
        reading an action ago (None: a fighter just begun sees itself still)."""
        now = self.reading()
        before = before or now
        out = np.zeros(OBS, dtype=np.float32)
        out[HIPS] = now["hips"][1]
        out[SPEED : SPEED + 2] = (now["hips"] - before["hips"]) / ACTION_SECONDS
        out[LEANS : LEANS + 2] = self.leans()
        out[TURNS : TURNS + JOINTS] = now["turns"]
        out[TURN_SPEEDS : TURN_SPEEDS + JOINTS] = wrap(now["turns"] - before["turns"]) / ACTION_SECONDS * 0.1
        places = []
        for side in range(2):
            places += list(now["feet"][side] - now["hips"]) + list(now["fists"][side] - now["hips"])
        out[PLACES : PLACES + 8] = places
        out[TRUNK : TRUNK + 6] = self.trunk_seen
        out[MOVE + move] = 1.0
        out[AGE] = min(age, MOVE_AGE_MOST) / MOVE_AGE_MOST
        out[LAST:] = last_action
        return out

    # -- acting --------------------------------------------------------
    def aims(self, action: np.ndarray) -> np.ndarray:
        """Each joint's aim for an action (`one_ai::free_turns`)."""
        along = (np.clip(action[:JOINTS], -1.0, 1.0) + 1.0) / 2.0
        return self.ranges[:, 0] + along * (self.ranges[:, 1] - self.ranges[:, 0])

    def set_aims(self, aims: np.ndarray) -> None:
        self.data.ctrl[self.servo] = aims
        self.data.ctrl[self.speed_act] = aims

    def effort(self) -> float:
        """How hard the muscles work now, 0 at rest to 1 with every one
        pulling its hardest (`World::muscle_effort`, each joint's pull over
        its strength standing for how far its muscles are switched on)."""
        torque = self.data.actuator_force[self.servo] + self.data.actuator_force[self.speed_act]
        share = np.clip(np.abs(torque) / self.max_torque, 0.0, 1.0)
        return float(np.sum(self.max_torque * share * share) / self.total_strength)

    def fallen(self) -> bool:
        hips = self.own(self.pelvis[1])[1]
        _, chest = self.leans()
        return hips < FALLEN_HIPS or abs(chest) > FALLEN_LEAN

    def reset_stance(self) -> None:
        """Standing in the stance as the engine's fighter stood settled, its
        muscles aimed at the stance."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = self.turn_now
        # The filtered aims start at the stance's.
        self.data.act[:] = 0.0
        self.set_aims(np.zeros(JOINTS))
        mujoco.mj_forward(self.model, self.data)


# Practice ----------------------------------------------------------------

# What the copy's trunk and neck carry less than the engine's fighter does,
# standing in the stance (newton metres, `+` turning the joint up its turn):
# the engine's muscles hold 57.7, 52.3, 27.4 and -3.1 N m at the lower back,
# middle back, neck and head, where the copy's pieces need 44.8, 40.7, 5.3
# and 1.4 (2026-12-13; likely the soft flesh's own pull), laid on the copy's
# joints so that its muscles carry what the engine's carry.
EXTRA_LOAD = {"lower_back": -12.9, "middle_back": -11.6, "neck": -22.1, "head": 4.5}
# The pay (`one_ai::task_reward`, `training::Practice`, fixed20's `pay.txt`):
# going at the move's speed, less the muscles' work and a hand off its guard.
EFFORT_COST = 2.0
GUARD_COST = 0.33
# A price on the aims jumping from one action to the next (robot makers'
# action-rate penalty; not in the engine's recipe, which smooths its actor
# by Grad-CAPS instead).
AIM_JUMP_COST = 0.5
TRY_SECONDS = 20.0


class Practice:
    """One copy practising standing and stepping, as the engine's one AI
    practises, its body varied a little each try (masses, strength, the
    muscles' stiffness and speed, the soles' grip, the flesh's load, a
    moment's delay), as robot makers vary theirs to carry what the AI learns
    to a real robot; and pushed now and then."""

    def __init__(self, folder: Path, seed: int, vary: bool = True):
        self.f = Fighter(folder)
        self.rng = np.random.default_rng(seed)
        self.vary = vary
        m = self.f.model
        self.base = {
            "body_mass": m.body_mass.copy(),
            "body_inertia": m.body_inertia.copy(),
            "actfrcrange": m.jnt_actfrcrange.copy(),
            "gainprm": m.actuator_gainprm.copy(),
            "biasprm": m.actuator_biasprm.copy(),
            "dynprm": m.actuator_dynprm.copy(),
            "friction": m.geom_friction.copy(),
        }
        self.soles = [g for g in range(m.ngeom) if m.geom(g).name.startswith("sole")]
        self.extra = np.zeros(JOINTS)
        for j, name in enumerate(self.f.meta["hinge_names"]):
            self.extra[j] = EXTRA_LOAD.get(name, 0.0)
        self.K = np.array(self.f.meta["stiffness"])
        self.D = np.array(self.f.meta["damping"])
        self.speeds = [0.0, self.f.meta["move_speeds"]["advance"], self.f.meta["move_speeds"]["retreat"]]
        self.chest_body = m.body(f"bone{self.f.meta['rig']['thoracic']}_spine").id
        self.reset()

    def _vary_body(self) -> None:
        m, b, r = self.f.model, self.base, self.rng
        vary = self.vary
        scale = r.uniform(0.85, 1.15, m.nbody) if vary else np.ones(m.nbody)
        m.body_mass[:] = b["body_mass"] * scale
        m.body_inertia[:] = b["body_inertia"] * scale[:, None]
        strength = (r.uniform(0.85, 1.15) * r.uniform(0.9, 1.1, JOINTS)) if vary else np.ones(JOINTS)
        for j in range(JOINTS):
            jid = m.joint(self.f.meta["hinge_names"][j]).id
            m.jnt_actfrcrange[jid] = b["actfrcrange"][jid] * strength[j]
        tight = r.uniform(0.8, 1.2) if vary else 1.0
        T = r.uniform(0.01, 0.05) if vary else MUSCLE_TIME_DEFAULT
        K, D = self.K * tight, self.D * tight
        servo, speed = self.f.servo, self.f.speed_act
        m.actuator_gainprm[servo, 0] = K - D / T
        m.actuator_biasprm[servo, 1] = -K
        m.actuator_biasprm[servo, 2] = -D
        m.actuator_dynprm[servo, 0] = T
        m.actuator_gainprm[speed, 0] = D / T
        grip = r.uniform(0.6, 1.1) if vary else self.base["friction"][self.soles[0], 0]
        m.geom_friction[self.soles, 0] = grip
        load = self.extra * (r.uniform(0.5, 1.5) if vary else 1.0)
        if vary:
            load = load + r.normal(0.0, 3.0, JOINTS)
        self.load = load
        self.delay = int(r.integers(0, 3)) if vary else 0

    def reset(self) -> np.ndarray:
        self._vary_body()
        f, r = self.f, self.rng
        f.reset_stance()
        if self.vary:
            f.data.qpos[f.qadr] += r.normal(0.0, 0.03, JOINTS)
            mujoco.mj_forward(f.model, f.data)
        f.data.qfrc_applied[:] = 0.0
        f.data.qfrc_applied[f.vadr] = self.load
        self.time = 0.0
        self.move = int(r.integers(0, 3))
        self.move_left = r.uniform(1.0, 4.0)
        self.age = 0.0
        self.before = None
        self.last = np.zeros(ACT, dtype=np.float32)
        self.aims = np.zeros(JOINTS)
        self.push_in = r.uniform(1.5, 4.0)
        self.push_left = 0.0
        self.obs = f.observation(None, self.move, self.age, self.last)
        self.before = f.reading()
        return self.obs

    def step(self, action: np.ndarray):
        """Plays one action (20 numbers; the first 16 read); gives what the AI
        sees next, the pay, whether it fell, and whether the try ran out."""
        f, m, d, r = self.f, self.f.model, self.f.data, self.rng
        action = np.asarray(action, dtype=np.float32)
        aims = f.aims(action)
        hips_before = f.own(f.pelvis[1])
        # Pushed now and then, at the chest, forward or back.
        self.push_in -= ACTION_SECONDS
        if self.vary and self.push_in <= 0.0:
            self.push_in = r.uniform(1.5, 4.0)
            self.push_left = 0.1
            self.push_force = r.choice([-1.0, 1.0]) * r.uniform(50.0, 250.0)
        if self.push_left > 0.0:
            d.xfrc_applied[self.chest_body, 0] = self.push_force
        # The new aims a moment late (0 to 2 of the copy's steps).
        if self.delay:
            mujoco.mj_step(m, d, nstep=self.delay)
        f.set_aims(aims)
        mujoco.mj_step(m, d, nstep=STEPS_PER_ACTION - self.delay)
        if self.push_left > 0.0:
            self.push_left -= ACTION_SECONDS
            if self.push_left <= 0.0:
                d.xfrc_applied[self.chest_body, :] = 0.0
        self.time += ACTION_SECONDS
        self.age += ACTION_SECONDS
        hips = f.own(f.pelvis[1])
        speed = (hips[0] - hips_before[0]) / ACTION_SECONDS * f.H
        wanted = self.speeds[self.move]
        task = math.exp(-4.0 * (speed - wanted) ** 2)
        guard = sum(max(0.0, off - f.meta["guard_room_m"]) for off in f.guard_off())
        jump = float(np.mean((action[:JOINTS] - self.last[:JOINTS]) ** 2))
        effort = f.effort()
        pay = task - EFFORT_COST * effort - GUARD_COST * guard - AIM_JUMP_COST * jump
        fell = f.fallen() or not np.all(np.isfinite(d.qpos))
        self.last = action.copy()
        # The move goes on, or another key is pressed.
        self.move_left -= ACTION_SECONDS
        if self.move_left <= 0.0:
            self.move = int(r.integers(0, 3))
            self.move_left = r.uniform(1.0, 4.0)
            self.age = 0.0
        out_of_time = self.time >= TRY_SECONDS
        if not fell:
            self.obs = f.observation(self.before, self.move, self.age, self.last)
            self.before = f.reading()
        info = {"task": task, "effort": effort, "guard": guard, "jump": jump, "speed": speed, "move": self.move}
        return self.obs, pay, fell, out_of_time, info


MUSCLE_TIME_DEFAULT = 0.02
