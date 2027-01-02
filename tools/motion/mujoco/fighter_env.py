"""The MuJoCo practice gym's fighter: the rigid copy `build_model.py` writes,
read as the engine reads its fighter, so that an AI trained here sees and
acts exactly as the engine's one AI does (`one_ai::free_observation`,
`one_ai::free_turns`, `--last-action`, `ai_sees_body`, `ai_keeps_place`): 153
numbers in, 23 out, 30 times a second.

What it sees, in order (`learner_health.py`'s names):
  0      hips height (the pelvis's lower end over the floor, body heights)
  1, 2   hips speed forward and up over the last action (body heights a second)
  3, 4   pelvis lean, chest lean (radians from upright)
  5-20   each joint's turn (radians from its aim in the stance)
  21-36  each joint's turning speed over the last action, times 0.1
  37-44  the lead foot's and fist's, then the rear's, place from the hips
  45-50  the trunk's turn and slides and their speeds (`one_ai::trunk_now`)
  51-55  the move: stand, advance, retreat, jab, cross (one of them 1)
  56     the move's age over 2 s, at most 1
  57-59  whether there is another fighter, and its jaw from the hips (none here)
  60-81  its own last action
  82-149 the other fighter's whole body (`one_ai::body_seen`, the user's decision
         of 2026-12-21; before it, 80 numbers): for each of `BODY_PARTS`, its
         place forward and up from the hips, then its speed forward and up over
         the last action (body heights a second), all 0 with no other fighter
  150    how far forward of where it stands its place is, where its steps' keys
         have sent it (`pair_env.PLACES`, `one_ai::PlaceKept`; body heights), 0
         in a practice without places
  151, 152  whether it is asked for a kick (`KICK`), and to block (`BLOCK`): 1, and the
         five moves' numbers all 0 then
What it does: 23 numbers in [-1, 1], each of the first 16 a joint's aim from
the low end of its range (-1) to the high (1); the toes' two (16, 17) press
a whole foot's toes down (-1) or lift them (1), and are not read on other feet;
the trunk's two (18, 19) turn the pelvis and the chest (`one_ai::trunk_turns`);
and the shoulder blades' two (20, 21, since 2026-12-27) slide each blade on the
ribs by itself, back (-1) or forward (1) of where the chest's turn has it
(`one_ai::BLADE_AIMS`, `Shoulders`), the lead one's first. An AI from before those
saw and did two numbers fewer (`seen_now`). The last (22, `ARM`, since 2027-01-01) is the
arm the next punch is thrown with, should its key come now: the rear one over 0, else the
lead one. It is not shown among its last action's numbers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

# The range the soles' grip is drawn from in a varied copy (`ppo.py --grip`
# sets it): the AIs practised on 0.6 to 1.1 learned to stand on the rear foot, which the
# engine's floor lets slide where the copy's held it (2026-12-15).
SOLE_GRIP = (0.6, 1.1)

# How long the copy's muscles take to follow what the AI asks, in seconds, on
# top of switching on (`switch_muscles`): as built, and the range it is drawn
# from in a varied copy (`ppo.py --muscle-time` sets both). The engine's fighters
# follow as the copy is built, which their skeleton's file carries
# (`World::joint_aim`).
MUSCLE_TIME_DEFAULT = 0.02
MUSCLE_TIMES = (0.01, 0.05)

ACT = 23
# The toes' two places in an action, the lead foot's first (`one_ai::toes_asked`), the
# trunk's (the pelvis's turn, then the chest's), and the shoulder blades', the lead one's
# first (`one_ai::BLADE_AIMS`), without which an action held 20 numbers.
TOES = [16, 17]
TRUNK_TURNS = [18, 19]
BLADES = [20, 21]
ACT_BEFORE_BLADES = 20
# The arm a punch is thrown with (`one_ai::ARM_CHOICE`), and how many of its last action's numbers it sees: all
# before that.
ARM = 22
SEEN_ACT = 22
JOINTS = 16
FIGHT = 60  # what it sees of the fight, before its own last action
# The parts of the other fighter's body it sees, in the engine's order
# (`one_ai::BODY_PARTS`), after its own last action, four numbers each; and how
# many numbers an AI from before it saw them takes (`ppo.load_actor` widens it).
BODY_PARTS = ["hips", "waist", "neck", "jaw", "crown", "lead shoulder", "rear shoulder", "lead elbow", "rear elbow",
              "lead fist", "rear fist", "lead knee", "rear knee", "lead heel", "rear heel", "lead ball", "rear ball"]
# What an AI sees that does not look at the other fighter (`PairPractice.looks`): a man in his stance, his hips 0.8
# body heights ahead of its own, standing still; each of `BODY_PARTS`, forward of its hips and up from the floor (the
# engine's `one_ai::NOBODY`).
NOBODY = np.array([
    [0.8000, 0.5072], [0.8208, 0.6689], [0.7855, 0.7976], [0.7477, 0.8647], [0.7295, 0.9368], [0.7130, 0.7776],
    [0.7963, 0.7945], [0.5955, 0.6335], [0.7137, 0.6279], [0.5566, 0.7974], [0.6393, 0.7791], [0.6658, 0.2814],
    [0.8861, 0.2694], [0.7050, 0.0327], [1.0390, 0.0683], [0.6190, 0.0131], [0.9701, 0.0133]])
JAW_PART = BODY_PARTS.index("jaw")
# (Where the chest ends and the belly begins.)
BELLY_PART = BODY_PARTS.index("waist")
BODY = FIGHT + SEEN_ACT
PLACE = BODY + 4 * len(BODY_PARTS)
# Whether it is asked for a kick (`Kick`): last, where an AI from before its kick, which has
# no number for it, reads none (`one_ai::KICK_SEEN`). The five moves' numbers are all 0 then. After it, and in the
# same way, whether it is asked to block (`one_ai::BLOCK_SEEN`), and whether its punch is at the other's body (`one_ai::AT_BODY_SEEN`).
KICK = PLACE + 1
BLOCK = PLACE + 2
AT_BODY = PLACE + 3
OBS = PLACE + 4
STEPS_PER_ACTION = 8  # 1/30 s at the copy's 1/240 s step
ACTION_SECONDS = 1.0 / 30.0
MOVE_AGE_MOST = 2.0
# Below which a fighter's hips have fallen, in body heights: the game's (`mover::FALLEN_HIPS`). At 0.30, as until 2027-01-02, a
# knee on the floor was a fall here and none there.
FALLEN_HIPS = 0.25
FALLEN_LEAN = 1.1
# The trunk's turn (`one_ai.rs`, `mover.rs`): how far the lead hip lies
# forward of the hips' middle along the pelvis at the ends of its turn, and
# how far each shoulder slides across the chest turned all the way in and
# out (body heights, the lead side's first); how fast a shoulder's and a
# hip's seat slide at most (m/s) and how fast that speed changes (m/s^2).
HIP_TURNS = (-0.05, 0.05)
CHEST_TURNED_IN = np.array([-0.055, 0.135])
CHEST_TURNED_OUT = np.array([0.045, -0.020])
SEAT_SPEED = np.array([3.0, 3.0, 1.0, 1.0])
SEAT_PICKUP = np.array([60.0, 60.0, 20.0, 20.0])
SEATS = ["lead_shoulder_seat", "rear_shoulder_seat", "lead_hip_seat", "rear_hip_seat"]
# Indices of what it sees.
HIPS, SPEED, LEANS, TURNS, TURN_SPEEDS, PLACES, TRUNK, MOVE, AGE, OTHER, LAST = (
    0, 1, 3, 5, 21, 37, 45, 51, 56, 57, 60,
)
STAND, ADVANCE, RETREAT = 0, 1, 2
# The moves told it by a number each of their own, from `MOVE` on; a kick is told in `KICK`, a block in `BLOCK`.
MOVES_TOLD = 5


def seen_now(size: int) -> list[int]:
    """Where each of the `size` numbers that a saved AI saw lies among today's `OBS`: what
    one from before its shoulder blades (`BLADES`) saw after its own last action lies two
    places on. One from before it saw the other's body, or its place, saw fewer at the end."""
    if size > PLACE:
        return list(range(min(size, OBS)))
    after = LAST + ACT_BEFORE_BLADES
    return [at if at < after else at + SEEN_ACT - ACT_BEFORE_BLADES for at in range(size)]


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


# The place of a hinge that has no joint of its own, a long muscle of a back
# of vertebrae: used as an index, it stops the program rather than reading
# some other joint.
NO_JOINT = 2**31 - 1
# More than any muscle gives (N m): an answering joint's pull is held within its
# strength by `Fighter.answer`, not by MuJoCo.
NO_LIMIT = 1e6


class LongMuscle:
    """A hinge that is a muscle over several joints of a back of vertebrae
    (`spine.rs`; MuJoCo's fixed tendon): its tendon, its joints' places among
    the positions and the speeds, the share of its bend each takes, and where
    each stands settled."""

    def __init__(self, m, prefix: str, name: str, told: dict):
        self.tendon = m.tendon(prefix + name).id
        joints = [m.joint(prefix + joint).id for joint in told["joints"]]
        self.qadr = np.array([m.jnt_qposadr[j] for j in joints])
        self.vadr = np.array([m.jnt_dofadr[j] for j in joints])
        self.share, self.now = np.array(told["share"]), np.array(told["now"])


# How far from the trunk's middle a shoulder lies (m), as the engine's trunk turns it
# (`shoulder_muscles.rs`): what makes a blade's newtons a joint's newton metres (`effort`).
BLADE_LEVER = 0.175


class Shoulders:
    """What moves a fighter's shoulders: the trunk turns, each shoulder blade slides on the
    ribs that turn with it, and the arm hangs on the blade. `push` is the engine's
    `shoulder_muscles::Chain::push`, number for number, and all its numbers come with the
    copy (`told`, the export's `shoulders`). They work one behind the other: what a
    blade's muscles push the shoulder forward with, they push the ribs back with, and
    the trunk's muscles have to hold that. Lengths in metres, forces in newtons.

    The three, in order: how far the trunk's turn brings the lead shoulder forward and the
    rear one back, and how far the lead blade and the rear one go forward on the ribs."""

    # How much farther each of the three goes for each metre of the trunk's turn, with the
    # shoulders where they are.
    WITH_THE_TURN = np.array([1.0, -1.0, 1.0])

    def __init__(self, told: dict):
        self.strength, self.fastest = np.array(told["strength"]), np.array(told["fastest"])
        self.stiffness, self.damping = float(told["stiffness"]), np.array(told["damping"])
        self.follows = float(told["follows_within"])
        self.switch_on, self.switch_off = float(told["switch_on"]), float(told["switch_off"])
        self.weighs, self.slow = float(told["trunk_turns_with_kg"]), float(told["tissues_slow"])
        self.stops, self.rounds = float(told["stops"]), int(told["rounds"])
        self.low, self.high = np.array(told["reaches_m"]).T
        # What turning the chest all the way in, and out, does to the trunk and to both
        # blades, and how far back and forward a blade goes by itself.
        self.chest, self.go = np.array(told["chest_turns_m"]), np.array(told["blades_go_m"])
        # What share of its strength each has.
        self.left = np.ones(3)
        self.begin(np.zeros(2))

    def aims(self, action: np.ndarray) -> np.ndarray:
        """How far an action wants each of the three (`one_ai::slides_with_blades`)."""
        chest = float(np.clip(action[TRUNK_TURNS[1]], -1.0, 1.0))
        turned, both = self.chest[0 if chest >= 0.0 else 1] * abs(chest)
        asked = np.clip(np.asarray(action, dtype=float)[BLADES], -1.0, 1.0)
        return np.array([turned, *(both + asked * np.where(asked >= 0.0, self.go[1], self.go[0]))])

    def begin(self, slid: np.ndarray) -> None:
        """Begins with the shoulders slid `slid`, still, no muscle pulling yet."""
        self.turned = float(np.clip(0.5 * (slid[0] - slid[1]), self.low[0], self.high[0]))
        self.turning = 0.0
        self.aim = np.array([self.turned, slid[0] - self.turned, slid[1] + self.turned])
        self.told, self.on = self.aim.copy(), np.zeros((3, 2))
        # What each blade's muscles gave last.
        self.gave = np.zeros(2)

    def push(self, slid: np.ndarray, speed: np.ndarray, h: float) -> np.ndarray:
        """How hard each shoulder is pushed forward along the chest over a physics step `h`
        long, slid `slid` and going `speed` as it begins, the trunk turned on."""
        turn, stiff = self.WITH_THE_TURN, self.stiffness
        at = np.array([self.turned, slid[0] + speed[0] * h - self.turned, slid[1] + speed[1] * h + self.turned])
        speeds = np.array([0.0, speed[0], speed[1]])
        told = np.clip(self.told, self.low, self.high)
        pull = stiff * (self.aim - at) + self.damping * ((told - self.aim) / self.follows - speeds)
        self.aim = self.aim + (told - self.aim) * (1.0 - math.exp(-h / self.follows))
        eases = -turn * (stiff * h + self.damping)
        # Its muscles switch on by what is asked of them, the trunk turning as it does now.
        ways = np.array([1.0, -1.0])
        most = self.strength * self.left[:, None]
        share = np.clip(ways * (pull + eases * self.turning)[:, None] / np.maximum(most, 1e-9), 0.0, 1.0)
        within = np.where(share > self.on, self.switch_on, self.switch_off)
        self.on = self.on + (share - self.on) * np.minimum(h / within, 1.0)
        goes = (speeds + turn * self.turning) / self.fastest
        gives = most * speed_strength(ways * goes[:, None]) * self.on

        def pushed(turning: float):
            wanted = pull + eases * turning
            muscles = np.clip(wanted, -gives[:, 1], gives[:, 0])
            there = at + turn * turning * h
            past = there - np.clip(there, self.low, self.high)
            force = muscles - self.slow * (speeds + turn * turning) - self.stops * past
            falls = -self.slow * turn + np.where(muscles == wanted, eases, 0.0) - np.where(past != 0.0, self.stops * turn * h, 0.0)
            return force, falls, muscles

        # How fast the trunk turns by the step's end: what turns it, less what the blades
        # push back on the ribs with, both as they are by then.
        heavy, turning = self.weighs / h, self.turning
        for _ in range(self.rounds):
            force, falls, _ = pushed(turning)
            turning += (heavy * (self.turning - turning) + float(turn @ force)) / (heavy - float(turn @ falls))
        force, _, muscles = pushed(turning)
        self.turning += float(turn @ force) / heavy
        self.turned += self.turning * h
        self.gave = muscles[1:]
        return force[1:]


class Fighter:
    """One copy of the fighter, read and moved as the engine's one AI reads
    and moves its fighter: alone in its own world (`fighter.xml`), or one of
    the two in a shared one (`pair.xml`, `pair_env.py`), its names begun with
    `prefix` and facing `facing` (1 forward along the world's x, -1 back
    along it, as the second fighter faces the first)."""

    def __init__(self, folder: Path = Path("output/mujoco"), model=None, data=None, prefix: str = "",
                 facing: float = 1.0):
        if model is None:
            model = mujoco.MjModel.from_xml_path(str(folder / "fighter.xml"))
            data = mujoco.MjData(model)
        self.model, self.data = model, data
        self.prefix, self.facing = prefix, float(facing)
        meta = json.loads((folder / "fighter_meta.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.H = meta["height_m"]
        m = self.model
        told = meta.get("long_muscles", {})
        self.long = {k: LongMuscle(m, prefix, name, told[name])
                     for k, name in enumerate(meta["hinge_names"]) if name in told}
        # The hinges with a joint of their own: all of them, for a back of rods.
        self.single = np.array([k for k in range(JOINTS) if k not in self.long])
        self.jids = np.array([NO_JOINT if k in self.long else m.joint(prefix + name).id
                              for k, name in enumerate(meta["hinge_names"])])
        self.qadr = np.array([NO_JOINT if k in self.long else m.jnt_qposadr[j] for k, j in enumerate(self.jids)])
        self.vadr = np.array([NO_JOINT if k in self.long else m.jnt_dofadr[j] for k, j in enumerate(self.jids)])
        self.ranges = np.array(meta["turn_ranges"])
        self.rest_own = np.array(meta["rest_own"])
        self.turn_now = np.array(meta["turn_now"])
        rig = meta["rig"]
        self.site = lambda bone, end: m.site(f"{prefix}bone{bone}_{end}").id
        self.pelvis = (self.site(rig["pelvis"], "a"), self.site(rig["pelvis"], "b"))
        if "chest_sites" in meta:
            self.thorax = tuple(m.site(prefix + name).id for name in meta["chest_sites"])
        else:
            self.thorax = (self.site(rig["thoracic"], "a"), self.site(rig["thoracic"], "b"))
        self.skull = (self.site(rig["skull"], "a"), self.site(rig["skull"], "b"))
        self.feet = [self.site(b, "mid") for b in rig["feet"]]
        self.fists = [self.site(b, "mid") for b in rig["hands"]]
        # `BODY_PARTS`, as the other fighter's AI sees them (`one_ai::body_places`).
        self.parts = np.array(
            [self.pelvis[1], *self.thorax, *self.skull]
            + [self.site(b, "a") for name in ("upper_arms", "forearms") for b in rig[name]] + self.fists
            + [self.site(b, "a") for name in ("shins", "feet") for b in rig[name]] + [self.site(b, "b") for b in rig["feet"]])
        pairs = meta["hinge_bones"]
        self.bone_a = np.array([[self.site(a, "a"), self.site(a, "b")] for a, _ in pairs])
        self.bone_b = np.array([[self.site(b, "a"), self.site(b, "b")] for _, b in pairs])
        # The arms, for how far each hand stands off its guard
        # (`World::guard_off`): upper arm, forearm, hand, and their joints.
        self.arms = []
        for side, (upper, fore, hand) in enumerate(zip(rig["upper_arms"], rig["forearms"], rig["hands"])):
            base = 4 if side == 0 else 10
            self.arms.append(([(self.site(b, "a"), self.site(b, "b")) for b in (upper, fore, hand)], [base, base + 1, base + 2]))
        self.trunk_still = np.array(meta["observation"][TRUNK:MOVE], dtype=np.float32)
        self.total_strength = float(np.sum(meta["max_torque"])) * 2.0
        self.max_torque = np.array(meta["max_torque"])
        self.servo = np.array([m.actuator(f"{prefix}{name}_servo").id for name in meta["hinge_names"]])
        self.speed_act = np.array([m.actuator(f"{prefix}{name}_speed").id for name in meta["hinge_names"]])
        # The trunk's four slides and their servos (`build_model.py`), if the
        # copy has them.
        try:
            self.seat_act = np.array([m.actuator(f"{prefix}{name}_drive").id for name in SEATS])
        except KeyError:
            self.seat_act = None
        self.turns_trunk = self.seat_act is not None
        # Where those slides stand among the positions and the speeds; and what moves its
        # shoulders, if they have muscles: without, they slide as the hips do.
        self.shoulders = None
        if self.turns_trunk:
            slides = [m.joint(prefix + name).id for name in SEATS]
            self.seat_q, self.seat_v = m.jnt_qposadr[slides], m.jnt_dofadr[slides]
            if meta.get("shoulders"):
                self.shoulders = Shoulders(meta["shoulders"])
        self.stance_hip_turn = meta.get("trunk", {}).get("stance_hip_turn", 0.0)
        # The joints whose muscles weaken with speed, as the copy was built
        # (`build_model.SPEED_STRENGTH_JOINTS`).
        self.speed_strength_joints = meta.get("speed_strength_joints", SPEED_STRENGTH_JOINTS)
        # The muscles of a whole foot's toes (`build_model.py`), each foot's that
        # press and that lift, if the copy has them, and how hard each is.
        self.toes_act = None
        if meta.get("toes"):
            self.toes_act = np.array([[m.actuator(f"{prefix}{side}_toes_{way}").id for way in ("press", "lift")]
                                      for side in ("lead", "rear")])
            self.toes_most = np.array([meta["toes"]["press"][2], meta["toes"]["lift"]])
        self.root_x = m.jnt_qposadr[m.joint(prefix + "root_x").id]
        self.root_speed = m.jnt_dofadr[m.joint(prefix + "root_x").id]
        self.root_z = m.jnt_qposadr[m.joint(prefix + "root_z").id]
        # The hinges whose muscles answer within the step (`answer`), if the copy
        # names any, and how long each takes to change its pull by its whole
        # strength; what they gave last and were asked for.
        told = meta.get("answering", {})
        self.answering = np.array([k for k, name in enumerate(meta["hinge_names"]) if name in told], dtype=int)
        self.rise = np.array([told[meta["hinge_names"][k]] for k in self.answering])
        self.given, self.wanted = np.zeros(len(self.answering)), np.zeros(len(self.answering))
        self.pulling = np.array([k for k in self.single if k not in self.answering], dtype=int)

    # -- reading -------------------------------------------------------
    def own(self, site: int) -> np.ndarray:
        """A site's place in the fighter's own frame (forward, up), in body
        heights: the copy's world x (along the way it faces) and z over its
        height."""
        p = self.data.site_xpos[site]
        return np.array([p[0] * self.facing, p[2]]) / self.H

    def places(self, sites: np.ndarray) -> np.ndarray:
        """Many sites' places in the fighter's own frame, a row each (`own`)."""
        p = self.data.site_xpos[sites]
        return np.stack([p[:, 0] * self.facing, p[:, 2]], axis=1) / self.H

    def bone_angle(self, ends) -> np.ndarray:
        p = self.data.site_xpos
        a, b = p[ends[..., 0]], p[ends[..., 1]]
        return np.arctan2(b[..., 2] - a[..., 2], (b[..., 0] - a[..., 0]) * self.facing)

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

    def turn_to(self, noise=None) -> None:
        """Every hinge where the engine's fighter stood settled, each turned
        `noise` further, if given (a long muscle's by its joints' shares)."""
        q = self.data.qpos
        one = self.single
        q[self.qadr[one]] = self.turn_now[one]
        if noise is not None:
            q[self.qadr[one]] += noise[one]
        for k, muscle in self.long.items():
            q[muscle.qadr] = muscle.now if noise is None else muscle.now + noise[k] * muscle.share

    def load(self, load: np.ndarray) -> None:
        """Lays `load` on the hinges (newton metres up each one's turn): a
        long muscle's on each joint it crosses, as it pulls on each alike."""
        applied = self.data.qfrc_applied
        applied[self.vadr[self.single]] = load[self.single]
        for k, muscle in self.long.items():
            applied[muscle.vadr] = load[k]

    def speeds(self) -> np.ndarray:
        """How fast each hinge turns, up its turn (radians a second)."""
        v = np.zeros(JOINTS)
        v[self.single] = self.data.qvel[self.vadr[self.single]]
        for k, muscle in self.long.items():
            v[k] = self.data.qvel[muscle.vadr].sum()
        return v

    def asked(self) -> np.ndarray:
        """What each hinge's muscles are asked to give, before their strength
        holds them back, up its turn (newton metres): what switches them on
        (`switch_muscles`). A joint's as MuJoCo's last step worked it out. A
        long muscle's worked out here from where it stands now: MuJoCo leaves
        a joint's actuators' forces whole and limits what reaches the joint,
        but scales a tendon's own down to its limit, so a long muscle read as
        asking no more than it was let give and never switched on; the copy's
        back bent 0.06 rad where it was asked for 0.15 (`hold_check.py`,
        2026-12-19)."""
        m, d = self.model, self.data
        asked = d.actuator_force[self.servo] + d.actuator_force[self.speed_act]
        for k, muscle in self.long.items():
            servo, speed = self.servo[k], self.speed_act[k]
            bias = m.actuator_biasprm[servo]
            asked[k] = (m.actuator_gainprm[servo, 0] * d.act[m.actuator_actadr[servo]]
                        + m.actuator_gainprm[speed, 0] * d.ctrl[speed]
                        + bias[0] + bias[1] * d.qpos[muscle.qadr].sum() + bias[2] * d.qvel[muscle.vadr].sum())
        asked[self.answering] = self.wanted
        return asked

    def set_strength(self, up: np.ndarray, down: np.ndarray) -> None:
        """The most each hinge's muscles give now, up its turn and down it."""
        m, one = self.model, self.pulling
        m.jnt_actfrcrange[self.jids[one], 1] = up[one]
        m.jnt_actfrcrange[self.jids[one], 0] = -down[one]
        for k, muscle in self.long.items():
            m.tendon_actfrcrange[muscle.tendon] = (-down[k], up[k])
        self.now = (up[self.answering], down[self.answering])

    def tune(self, K: np.ndarray, D: np.ndarray, T: float) -> None:
        """Each hinge's muscles as stiff as `K` and as damped as `D`, their aims
        following what the AI asks with the time constant `T` (`build_model.py`'s
        `actuators`)."""
        m, a = self.model, self.answering
        m.actuator_gainprm[self.servo, 0] = K - D / T
        m.actuator_biasprm[self.servo, 1] = -K
        m.actuator_biasprm[self.servo, 2] = -D
        m.actuator_dynprm[self.servo, 0] = T
        m.actuator_gainprm[self.speed_act, 0] = D / T
        if len(a):
            # The answering ones pull in the solver alone (`answer`): a row of its
            # own for each, set anew each step, and all of them solved together
            # (MuJoCo's islands keep copies of the rows).
            for actuators in (self.servo[a], self.speed_act[a]):
                m.actuator_gainprm[actuators, 0] = 0.0
                m.actuator_biasprm[actuators, :3] = 0.0
            m.dof_frictionloss[self.vadr[a]] = 1.0
            m.jnt_actfrcrange[self.jids[a]] = (-NO_LIMIT, NO_LIMIT)
            m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_ISLAND)
        self.tuned = (K[a], D[a], T)

    def _answers(self) -> tuple[np.ndarray, np.ndarray]:
        """What the answering hinges' muscles ask for, held still over the step, and
        how much less they pull for each unit their joint speeds up."""
        m, d, a = self.model, self.data, self.answering
        K, D, T = self.tuned
        h = m.opt.timestep
        turn, speed = d.qpos[self.qadr[a]], d.qvel[self.vadr[a]]
        aim, told = d.act[m.actuator_actadr[self.servo[a]]], d.ctrl[self.servo[a]]
        return K * (aim - (turn + h * speed)) + D * ((told - aim) / T - speed), h * (D + h * K)

    def begin_answering(self, up: np.ndarray, down: np.ndarray) -> None:
        """The answering muscles, of strengths `up` and `down`, already pulling with
        what the joints ask as they stand and turn now."""
        a = self.answering
        if len(a):
            self.wanted = self._answers()[0]
            self.given = np.clip(self.wanted, -down[a], up[a])

    def answer(self, up: np.ndarray, down: np.ndarray) -> None:
        """The pull of the answering hinges' muscles, of strengths `up` and `down`, set
        for the step being made, between `mj_step1` and `mj_step2`: as the joint will
        stand and turn once the step is made, not as it did when the step began, no
        harder than they are switched on for (`set_strength`) and no further from what
        they gave last than they can go in a step (`rise`). As the game's skeleton has
        it (`src/skeleton`, `Answer`), and for the same reason: MuJoCo damps muscles
        within the step only while they pull under their strength, and muscles held to
        a narrow band are at its edge nearly always, so that their pull turned round a
        step late and shook the head. Each is a row of MuJoCo's friction in a joint:
        a pull that falls as the joint speeds up, held between two limits, the middle
        of which the servo gives."""
        a = self.answering
        if not len(a):
            return
        m, d = self.model, self.data
        most = np.maximum(up[a], down[a]) * m.opt.timestep / self.rise
        high = np.clip(self.now[0], self.given - most, self.given + most)
        low = np.clip(-self.now[1], self.given - most, self.given + most)
        pull, falls = self._answers()
        middle, half = (low + high) / 2.0, np.maximum((high - low) / 2.0, 1e-6)
        m.actuator_biasprm[self.servo[a], 0] = middle
        rows = np.flatnonzero(d.efc_type == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF))
        at = {int(d.efc_id[row]): row for row in rows}
        rows = np.array([at[int(dof)] for dof in self.vadr[a]])
        d.efc_D[rows], d.efc_R[rows] = falls, 1.0 / falls
        d.efc_aref[rows] = (pull - middle) / falls
        d.efc_frictionloss[rows] = half
        self.answered_by = (pull, falls, middle, half)

    def answered(self) -> None:
        """What the answering muscles were asked for and gave over the step just made."""
        a = self.answering
        if not len(a):
            return
        pull, falls, middle, half = self.answered_by
        self.wanted = pull - falls * self.data.qacc[self.vadr[a]]
        self.given = np.clip(self.wanted, middle - half, middle + half)
        # Read as every other muscle's pull is (`effort`).
        self.data.actuator_force[self.servo[a]] = self.given

    def eyes_off(self, other: np.ndarray) -> float:
        """How far the face is turned up or down from the other fighter's, at
        `other` (its jaw, in this fighter's own frame), past what the eyes
        themselves turn (`EYES_ROOM`), in radians."""
        jaw = self.own(self.skull[0])
        rise = math.atan2(other[1] - jaw[1], max(other[0] - jaw[0], 0.05))
        off = self.lean_up(jaw, self.own(self.skull[1])) - EYES_LEVEL + rise
        return max(0.0, abs(off) - EYES_ROOM)

    def past_ends(self, legs: bool = True) -> float:
        """How far the joints of the trunk, the neck and (but in a kick) the
        legs stand past nine tenths of the way to their stops, in radians, all
        together (`SOFT_RANGE`)."""
        places = ENDS_PLACES if legs else TRUNK_PLACES + NECK_AND_HEAD
        low, high = self.ranges[places].T
        past = np.abs(self.turns()[places] - (low + high) / 2.0) - SOFT_RANGE * (high - low) / 2.0
        return float(np.maximum(past, 0.0).sum())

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
                along = np.array([(p[b][0] - p[a][0]) * self.facing, p[b][2] - p[a][2]]) * share
                c, s = math.cos(-off), math.sin(-off)
                now += along
                held += np.array([along[0] * c - along[1] * s, along[0] * s + along[1] * c])
            out.append(float(np.hypot(*(now - held))))
        return out

    def trunk_seen(self, seats: np.ndarray, speeds: np.ndarray) -> np.ndarray:
        """What the AI sees of its trunk's turn (`one_ai::trunk_now`), its
        seats slid `seats` metres from where the stance holds them and moving
        at `speeds` m/s: ten times how far the lead hip lies forward along
        the pelvis and each shoulder has slid across the chest (body
        heights), then how fast each slides (body heights a second)."""
        H = self.H
        return np.array([
            10.0 * (self.stance_hip_turn + seats[2] / H), 10.0 * seats[0] / H, 10.0 * seats[1] / H,
            speeds[2] / H, speeds[0] / H, speeds[1] / H,
        ], dtype=np.float32)

    def observation(self, before: dict | None, move: int, age: float, last_action: np.ndarray,
                    jaw: np.ndarray | None = None, trunk: np.ndarray | None = None,
                    others: np.ndarray | None = None, others_before: np.ndarray | None = None,
                    place_off: float = 0.0, at_body: bool = False) -> np.ndarray:
        """What the one AI sees (`one_ai::free_observation`), `before` the
        reading an action ago (None: a fighter just begun sees itself still),
        `jaw` where the other fighter's jaw is in the fighter's own frame
        (body heights), if there is one, `others` where each of its
        `BODY_PARTS` is there and `others_before` an action ago (None: seen
        still), `place_off` how far forward of it its place is, and
        `at_body` whether its punch is at the other's body."""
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
        out[TRUNK : TRUNK + 6] = self.trunk_still if trunk is None else trunk
        out[MOVE + move if move < MOVES_TOLD else BLOCK if move == BLOCKING else KICK] = 1.0
        out[AGE] = min(age, MOVE_AGE_MOST) / MOVE_AGE_MOST
        if jaw is not None:
            out[OTHER] = 1.0
            out[OTHER + 1 : OTHER + 3] = jaw - now["hips"]
        out[LAST:BODY] = last_action[:SEEN_ACT]
        if others is not None:
            speeds = (others - (others if others_before is None else others_before)) / ACTION_SECONDS
            out[BODY:PLACE] = np.concatenate([others - now["hips"], speeds], axis=1).reshape(-1)
        out[PLACE], out[AT_BODY] = place_off, at_body
        return out

    # -- acting --------------------------------------------------------
    def aims(self, action: np.ndarray) -> np.ndarray:
        """Each joint's aim for an action (`one_ai::free_turns`)."""
        along = (np.clip(action[:JOINTS], -1.0, 1.0) + 1.0) / 2.0
        return self.ranges[:, 0] + along * (self.ranges[:, 1] - self.ranges[:, 0])

    def seat_aims(self, action: np.ndarray) -> np.ndarray:
        """Where the AI's two trunk outputs (18, 19) want each seat, in metres
        slid from where the stance holds it: the lead and rear shoulders',
        then the lead and rear hips' (`one_ai::trunk_turns`, `mover.rs`)."""
        hip = float(np.clip(action[18], -1.0, 1.0))
        chest = float(np.clip(action[19], -1.0, 1.0))
        stance = self.stance_hip_turn
        if hip >= 0.0:
            hip_turn = stance + hip * (HIP_TURNS[1] - stance)
        else:
            hip_turn = stance + hip * (stance - HIP_TURNS[0])
        slide = CHEST_TURNED_IN * chest if chest >= 0.0 else CHEST_TURNED_OUT * (-chest)
        if self.shoulders is not None:
            slide = np.zeros(2)  # (told their muscles: `aim_trunk`)
        return np.array([slide[0], slide[1], hip_turn - stance, -(hip_turn - stance)]) * self.H

    def begin_trunk(self, s) -> None:
        """The trunk of `s`, a practice's fighter, which keeps where each of its slides is
        (`seats`, metres from the stance's), how fast it slides (`seat_speeds`) and where
        the AI wants it (`seat_wanted`): begun where the world just begun has it."""
        s.seats, s.seat_speeds, s.seat_wanted = np.zeros(4), np.zeros(4), np.zeros(4)
        if self.turns_trunk:
            self.data.ctrl[self.seat_act] = 0.0
        if self.shoulders is not None:
            self.shoulders.begin(self.data.qpos[self.seat_q[:2]])
            self.read_shoulders(s)

    def aim_trunk(self, s, action: np.ndarray) -> None:
        """The trunk of `s` told what an action asks of it."""
        if self.turns_trunk:
            s.seat_wanted = self.seat_aims(action)
        if self.shoulders is not None:
            self.shoulders.told = self.shoulders.aims(action)

    def move_trunk(self, s, sub: int) -> None:
        """The trunk of `s` over physics step `sub` of an action, about to be made: its hips'
        seats, and its shoulders' without muscles, slide toward where the AI wants them, each
        at a speed set for a step of the engine (1/60 s), no faster than `SEAT_SPEED` and
        changing no faster than `SEAT_PICKUP` (`mover.rs`'s `at_most`); shoulders with
        muscles are pushed by them."""
        if not self.turns_trunk:
            return
        d, h = self.data, self.model.opt.timestep
        slides = slice(2 if self.shoulders is not None else 0, 4)
        if sub % 4 == 0:
            dt = 4 * h
            step = np.clip(s.seat_wanted - s.seats, -SEAT_SPEED * dt, SEAT_SPEED * dt)
            change = step / dt - s.seat_speeds
            most = SEAT_PICKUP * dt
            step = np.where(np.abs(change) > most, (s.seat_speeds + np.sign(change) * most) * dt, step)
            s.seat_speeds = np.concatenate([s.seat_speeds[: slides.start], (step / dt)[slides]])
        s.seats = np.concatenate([s.seats[: slides.start], (s.seats + s.seat_speeds * h)[slides]])
        d.ctrl[self.seat_act[slides]] = s.seats[slides]
        if self.shoulders is not None:
            slid, speed = d.qpos[self.seat_q[:2]], d.qvel[self.seat_v[:2]]
            d.ctrl[self.seat_act[:2]] = self.shoulders.push(slid, speed, h)

    def read_shoulders(self, s) -> None:
        """Where the shoulders of `s` have slid to and how fast, after a physics step."""
        if self.shoulders is not None:
            s.seats[:2], s.seat_speeds[:2] = self.data.qpos[self.seat_q[:2]], self.data.qvel[self.seat_v[:2]]

    def set_toes(self, action: np.ndarray) -> None:
        """The toes' muscles asked for what an action asks of them (`one_ai::toes_asked`)."""
        if self.toes_act is not None:
            self.data.ctrl[self.toes_act] = self.toes_asked(action)

    def toes_asked(self, action: np.ndarray) -> np.ndarray:
        """How much an action asks of each foot's toes' muscles that press and that lift, 0 to 1."""
        asked = np.asarray(action, dtype=float)[TOES]
        return np.clip(np.stack([-asked, asked], axis=-1), 0.0, 1.0)

    def toes_effort(self, action: np.ndarray) -> float:
        """What an action's asking of the toes adds to `effort`, out of the same strength."""
        if self.toes_act is None:
            return 0.0
        return float(np.sum(self.toes_most * self.toes_asked(action) ** 2) / self.total_strength)

    def blades_effort(self, free: int | None = None) -> float:
        """What the shoulder blades' muscles add to `effort`, as a joint's would that turned
        `BLADE_LEVER` from them, that of arm `free` left out."""
        if self.shoulders is None:
            return 0.0
        most = self.shoulders.strength[1:].max(axis=1)
        share = np.clip(np.abs(self.shoulders.gave) / most, 0.0, 1.0)
        worked = BLADE_LEVER * most * share * share
        if free is not None:
            worked[free] = 0.0
        return float(np.sum(worked) / self.total_strength)

    def set_aims(self, aims: np.ndarray) -> None:
        self.data.ctrl[self.servo] = aims
        self.data.ctrl[self.speed_act] = aims

    def effort(self, places=None) -> float:
        """How hard the muscles work now, 0 at rest to 1 with every one
        pulling its hardest (`World::muscle_effort`, each joint's pull over
        its strength standing for how far its muscles are switched on); with
        `places`, those joints' share of it, still out of the whole body's
        strength (`World::muscle_effort_of`)."""
        torque = self.data.actuator_force[self.servo] + self.data.actuator_force[self.speed_act]
        share = np.clip(np.abs(torque) / self.max_torque, 0.0, 1.0)
        worked = self.max_torque * share * share
        if places is not None:
            worked = worked[places]
        return float(np.sum(worked) / self.total_strength)

    def fallen(self) -> bool:
        hips = self.own(self.pelvis[1])[1]
        _, chest = self.leans()
        return hips < FALLEN_HIPS or abs(chest) > FALLEN_LEAN

    def reset_stance(self) -> None:
        """Standing in the stance as the engine's fighter stood settled, its
        muscles aimed at the stance."""
        mujoco.mj_resetData(self.model, self.data)
        self.turn_to()
        # The filtered aims start at the stance's.
        self.data.act[:] = 0.0
        self.set_aims(np.zeros(JOINTS))
        mujoco.mj_forward(self.model, self.data)

    def stand(self) -> None:
        """This fighter in the stance, its muscles aimed at it, in a world
        just reset (`mj_resetData`) that holds another (`reset_stance` for a
        fighter alone)."""
        self.turn_to()
        self.data.act[self.model.actuator_actadr[self.servo]] = 0.0
        self.set_aims(np.zeros(JOINTS))


def step_physics(m, d, fighters, strengths) -> None:
    """A physics step of `fighters`, each of `strengths` (up, down), their answering
    muscles solved in it (`Fighter.answer`)."""
    if not any(len(f.answering) for f in fighters):
        mujoco.mj_step(m, d)
        return
    mujoco.mj_step1(m, d)
    for f, (up, down) in zip(fighters, strengths):
        f.answer(up, down)
    mujoco.mj_step2(m, d)
    for f in fighters:
        f.answered()


# Practice ----------------------------------------------------------------

# What the copy's trunk and neck carry less than the engine's fighter does,
# standing in the stance (newton metres, `+` turning the joint up its turn):
# the engine's muscles hold 57.7, 52.3, 27.4 and -3.1 N m at the lower back,
# middle back, neck and head, where the copy's pieces need 44.8, 40.7, 5.3
# and 1.4 (2026-12-13; likely the soft flesh's own pull), laid on the copy's
# joints so that its muscles carry what the engine's carry.
# A copy of a back of vertebrae brings its own (`build_model.py`, the meta's
# `extra_load`).
EXTRA_LOAD = {"lower_back": -12.9, "middle_back": -11.6, "neck": -22.1, "head": 4.5}


def extra_load(meta: dict) -> np.ndarray:
    """What each hinge of the copy `meta` tells of carries besides its
    pieces' weight, by the AI's order."""
    loads = meta.get("extra_load", EXTRA_LOAD)
    return np.array([loads.get(name, 0.0) for name in meta["hinge_names"]])


# Where the eyes are, for a practice that asks the AI to keep them on the
# other fighter (`pair_env.EYES`, 2026-12-19): how far the skull leans forward
# with the face level (the figure's, standing upright looking ahead), and how
# far up or down from the line to the other's face the face may turn at no
# cost, since the eyes turn about 25 degrees up or down with ease themselves.
EYES_LEVEL = math.atan2(0.008, 0.074)
EYES_ROOM = math.radians(25.0)
# The pay, as the engine's one AI practises (fixed20's `pay.txt`,
# `one_ai::task_reward`, `ai_fighters::World::note_hits` and `judge`): going
# at the move's speed, or standing still while a punch goes out; a punch
# landing on the head, up to `LANDING_PAY` by how hard and how soon after its
# key, and a quarter of that again as its fist comes back soon; a proper
# punch, up to `PROPER_PUNCH_PAY` once as its arm reaches full length or it
# lands, by its fist's fastest, how soon and how level with the jaw, landed
# or not; less the muscles' work (free for `PUNCH_EFFORT_FREE` after a
# punch's key but for the other arm and the head), a hand off its guard
# (the punching hand's left out), and an arm straightened with no punch of
# its own under way.
EFFORT_COST = 2.0
GUARD_COST = 0.33
LANDING_PAY = 10.0
PROPER_PUNCH_PAY = 5.0
UNASKED_PUNCH_COST = 1.0
PUNCH_EFFORT_FREE = 0.5
BACK_PAY = 0.25
# A price on the aims jumping from one action to the next (robot makers'
# action-rate penalty; not in the engine's recipe, which smooths its actor
# by Grad-CAPS instead), the punching arm free while it punches, the trunk
# and the legs at a quarter while it goes out, and every joint free for the
# first action after a key, as the engine's smoothing frees them.
AIM_JUMP_COST = 0.5
# The trunk's and legs' share of that price while a punch goes out
# (`ppo.py --punch-body-jump` sets it): every practice from a copied punch with
# the body behind it softened it (landings from 4.7 m/s to 3.8 to 4.2, rocks
# expected from 4.0 to 1.4 to 3.7; 2026-12-15), and a punch driven by the
# trunk and legs is their aims jumping.
PUNCH_BODY_JUMP = 0.25
TRY_SECONDS = 20.0
# Shaping for the punches' discovery, not in the engine's pay (2026-12-13:
# with white trial noise no punch of an AI that only stood and stepped
# reached full length or landed in 2.4 minutes): while a punch goes out,
# before it lands or is paid as proper, a potential of `PUNCH_SHAPE` times
# its arm's straightness, paid as `SHAPE_GAMMA` times the potential after
# an action less the one before (Ng, Harada and Russell 1999), so that
# straightening pays at once and bending back takes it back; over a whole
# punch it pays nothing, and what the best punch is stays the engine's pay's.
PUNCH_SHAPE = 4.0
SHAPE_GAMMA = 0.99
# A hard punch into the partner's guard, paid this share of what the same
# punch would earn landing on the head (the user's idea, 2026-12-13: "it will
# get good rewards for punching the guard as well"), by its hardest contact
# with the guard on its way out (at close range the fists already touch the
# guard, so the first touch is soft); a punch that then reaches the head
# earns the rest of a landing's pay, so the head stays worth more. Not in the
# engine's pay yet.
GUARD_HIT_SHARE = 0.5
# The engine's measures of a punch (`one_ai.rs`, `ai_fighters.rs`): how fast
# a punch landing is paid in full (m/s), how soon after its key (s) for its
# pay to be in full and how late for none; how soon after landing its fist
# back at its guard is paid in full and how late for none; where the AI's
# clock of a punch starts (s); how far forward of its guard the fist goes
# (body heights) for the punch to have set off, and back within for it to be
# over; how long a punch waits for its fist to set off (s); how straight an
# arm stands (share of its length) to cost unasked, to have been thrown, to
# have bent back, and for a proper punch; and how far above or below the
# jaw's height a proper punch's fist may come for its aim to be paid a third.
HARD_PUNCH = 9.0
# (A landing earns the same up to half a second after its key: paid more the sooner it came, in
# full to 0.2 s, as before 2026-12-21, the AI learned to flick a bent arm out at once and shake it
# by the other's head. The user: "we should not reward AIs for punch speed because I think they
# find some loophole".)
LANDING_SOON, PUNCH_LATE = 0.5, 0.7
BACK_SOON, BACK_LATE = 0.3, 0.8
PUNCH_CLOCK_START = 0.3
FIST_SET_OFF = 0.03
PUNCH_WAITS = 1.0
UNASKED_REACH, PUNCH_THROWN, PUNCH_BENT_BACK, PROPER_REACH = 0.8, 0.9, 0.75, 0.95
PROPER_AIM = 0.15
METRES = 1.75
# The muscles' strength by how fast they shorten, as a share of what they
# give held still (`stance::speed_strength`, `fatigue::HILL_CURVATURE`).
HILL_CURVATURE, STRETCHED_MOST, STRETCHED_AT = 0.25, 1.4, 0.4
# Practice's keys: a punch key on average this often while none is under way
# (s); and the partner: the gap between the two fighters' hips it prefers (a
# new one every 1 to 3 s), the nearest it lets the fighter come, and how fast
# it moves to its preferred gap (m/s).
PUNCH_EVERY = 1.0
PARTNER_GAPS = (0.47, 0.80)
PARTNER_NEAREST = 0.47
PARTNER_SPEED = 0.5
# Indices of the joints (`Hinge::ALL`): each arm's, the trunk's, the legs'.
ARM_PLACES = ([4, 5, 6], [10, 11, 12])
NECK_AND_HEAD = [2, 3]
TRUNK_PLACES = [0, 1]
LEG_PLACES = [7, 8, 9, 13, 14, 15]
JAB, CROSS, KICKING, BLOCKING = 3, 4, 5, 6
# The joints a practice may charge for resting on the ends of their ranges
# (`pair_env.ENDS`), the arms' left free (a punch straightens the elbow to its
# end), and how much of a joint's range, about its middle, costs nothing: nine
# tenths, as ETH's and NVIDIA's legged_gym gives its robots
# (`soft_dof_pos_limit`, `_reward_dof_pos_limits`).
ENDS_PLACES = TRUNK_PLACES + NECK_AND_HEAD + LEG_PLACES
SOFT_RANGE = 0.9


def landing_share(speed: float, after: float) -> float:
    """How much of a punch's pay a fist landing at `speed` m/s, `after` s
    after its key, earns (`one_ai::landing_share`)."""
    hard = min(speed / HARD_PUNCH, 1.0)
    soon = min(max((PUNCH_LATE - after) / (PUNCH_LATE - LANDING_SOON), 0.0), 1.0)
    return hard * hard * soon


def back_share(since: float) -> float:
    """How much of a landed punch's coming-back pay its fist earns, back at its
    guard `since` s after landing (`one_ai::back_share`)."""
    return min(max((BACK_LATE - since) / (BACK_LATE - BACK_SOON), 0.0), 1.0)


# The joints whose muscles weaken with speed in a copy whose meta names none
# (built before 2026-12-14): the arms' alone. Copies built since name theirs
# (`build_model.SPEED_STRENGTH_JOINTS`, the legs' too). On every joint, with
# the copy's heels still touching the floor, fresh AIs had stopped learning
# to step forward, and the engine's fighter, turning its lead hip on, slid
# its lead foot 34 cm forward where the copy's stayed (`replay.py`, the hip
# script's gap 9.12 with the rule on the legs, 5.34 without; 2026-12-13).
SPEED_STRENGTH_JOINTS = [4, 5, 6, 10, 11, 12]


def strength_shares(v: np.ndarray, joints) -> np.ndarray:
    """Each joint's muscles' shares of their strength held still, turning at
    `v` of their fastest (the last axis the 16 joints): the 16 pulling one
    way, then the 16 pulling the other, by `speed_strength` on `joints`
    (`Fighter.speed_strength_joints`) and whole on the rest."""
    on = np.zeros(v.shape[-1], dtype=bool)
    on[joints] = True
    v = np.where(on, v, 0.0)
    return speed_strength(np.concatenate([v, -v], axis=-1))


# Muscles that switch on and off as the engine's do (`JointDrive::activation`,
# `World::command_muscles`): each way's share of its strength follows
# what the joint last asked of it, rising with a time constant of 15 ms and
# falling with one of 50 ms (Thelen 2003, OpenSim's defaults). The pair
# (`pair_env`) switches the joints its copy names so (`Side.switching`: the
# neck's and the head's, and since 2026-12-14 the legs'): without it,
# holding the head at once with all its strength, the copy's neck let a blow
# turn the head 2 to 3 times less than the engine's did for the same jab
# (`replay.py --blows`, 2026-12-14). Every joint switching so, the copy moved
# less like the engine (the replay's gap 2.74 to 4.92, standing 1.78 to 5.01),
# and the arms' alone did not keep the copy's cross from setting off early.
MUSCLE_ON_SECONDS, MUSCLE_OFF_SECONDS = 0.015, 0.05


def switch_muscles(activation: np.ndarray | None, wanted: np.ndarray, up: np.ndarray, down: np.ndarray,
                   h: float, joints) -> np.ndarray:
    """Each way's muscles' share switched on (`activation`, the ways pulling
    up then down along the second-to-last axis, the joints along the last),
    moved toward what the joints ask (`wanted`, N m, positive up) over a
    physics step `h` long, at once given none; the joints not in `joints`
    switched fully on."""
    asked = np.stack([np.clip(wanted / up, 0.0, 1.0), np.clip(-wanted / down, 0.0, 1.0)], axis=-2)
    if activation is None:
        moved = asked
    else:
        rate = np.minimum(h / np.where(asked > activation, MUSCLE_ON_SECONDS, MUSCLE_OFF_SECONDS), 1.0)
        moved = activation + (asked - activation) * rate
    off = np.ones(moved.shape[-1], dtype=bool)
    off[joints] = False
    return np.where(off, 1.0, moved)


def speed_strength(v: np.ndarray) -> np.ndarray:
    """A muscle's strength as a share of what it gives held still, shortening
    at `v` of its fastest (negative stretched): Hill's hyperbola shortening,
    rising to `STRETCHED_MOST` stretched (`stance::speed_strength`)."""
    shortening = np.where(v >= 1.0, 0.0, (1.0 - v) / (1.0 + np.maximum(v, 0.0) / HILL_CURVATURE))
    short = (STRETCHED_AT - np.minimum(-v, STRETCHED_AT)) / STRETCHED_AT
    stretched = STRETCHED_MOST - (STRETCHED_MOST - 1.0) * short * short
    return np.where(v >= 0.0, shortening, stretched)


class Punch:
    """A punch asked for and under way (`ai_fighters::Punch`, and what the
    practice keeps of it): its hand, how far forward of the hips its fist
    stood as the key came, whether it has set off, its age since the key,
    and what its pay has seen."""

    def __init__(self, hand: int, guard: float, at_body: bool = False):
        # (Whether it is at the other's body, and not at his head, and the joules it drove in there.)
        self.hand, self.at_body, self.hit = hand, at_body, 0.0
        self.guard = guard
        self.set_off = False
        self.age = 0.0
        self.thrown = False
        self.bent_back = False
        self.fastest = 0.0
        self.proper_done = False
        self.landed_speed = None
        self.landed_weight = None
        # The cosine of the angle between where the fist went and where it or its forearm
        # pointed, whichever was further off.
        self.landed_straight = 0.0
        self.landed_after = None
        self.landing_paid = None
        self.back_paid = False
        self.guard_speed = None
        self.guard_share = 0.0
        self.guard_paid = 0.0
        # Which parts of the other's arms its knuckles have been clear of while he blocks, and whether it landed on one
        # (`pair_env.PairPractice.guard_met`).
        self.clear, self.blocked = np.zeros(6, dtype=bool), False
        # Whether its knuckles are outside what it is aimed at: a fist lands on that as it comes at it from outside, and one that
        # lies in it, having set off there or gone in with its side first, lands on nothing until it is out again
        # (`World::decide_which_fists_can_land`).
        self.outside = False
        # Whether the other lay on the floor as it began, how far from his jaw its fist was then, and how much nearer it has
        # come since, as a share of that (`pair_env.FIST_TOWARD_SHARE`).
        self.over_him, self.off, self.come = False, 1.0, 0.0


class Practice:
    """One copy practising as the engine's one AI practises: standing,
    stepping forward and back, and the jab and the cross at a sparring
    partner (`punches`), its body varied a little each try (masses,
    strength, the muscles' stiffness and speed, the soles' grip, the flesh's
    load, a moment's delay), as robot makers vary theirs to carry what the AI
    learns to a real robot, and pushed now and then. Played one physics step
    at a time, so that each joint's muscles give no more than their speed
    lets them (`speed_strength`)."""

    def __init__(self, folder: Path, seed: int, vary: bool = True, punches: bool = True):
        self.f = Fighter(folder)
        self.rng = np.random.default_rng(seed)
        self.vary = vary
        self.punches = punches
        m = self.f.model
        meta = self.f.meta
        self.base = {
            "body_mass": m.body_mass.copy(),
            "body_inertia": m.body_inertia.copy(),
            "gainprm": m.actuator_gainprm.copy(),
            "biasprm": m.actuator_biasprm.copy(),
            "dynprm": m.actuator_dynprm.copy(),
            "friction": m.geom_friction.copy(),
        }
        self.ours = [b for b in range(m.nbody) if m.body(b).name.startswith("bone")]
        self.soles = [g for g in range(m.ngeom) if m.geom(g).name.startswith("sole")]
        self.extra = extra_load(meta)
        self.K = np.array(meta["stiffness"])
        self.D = np.array(meta["damping"])
        self.up0 = np.array(meta["strength_up"])
        self.down0 = np.array(meta["strength_down"])
        self.fastest = np.array(meta["fastest"])
        self.speeds = [0.0, meta["move_speeds"]["advance"], meta["move_speeds"]["retreat"]]
        # Called after each of the engine's steps (1/60 s) inside an action,
        # for the tools that read the copy as often as the engine reads its
        # fighter (`replay.py`); nothing else.
        self.on_engine_step = None
        self.chest_body = m.body(f"bone{meta['rig']['thoracic']}_spine").id
        rig = meta["rig"]
        self.hand_geoms = [m.geom(name).id for name in meta["hands_geoms"]]
        self.head_geom = m.geom("partner_head").id
        partner_root = m.body("partner").id
        self.guard_geoms = np.array([g for g in range(m.ngeom) if m.geom(g).name.startswith("partner_bone")
                                     and m.geom_bodyid[g] != partner_root])
        self.jaw_site = m.site("partner_jaw").id
        self.knuckles = [self.f.site(hand, "b") for hand in rig["hands"]]
        self.shoulders = [self.f.site(upper, "a") for upper in rig["upper_arms"]]
        self.guards = [m.joint(f"partner_{side}_{joint}").id for side in ("lead", "rear") for joint in ("shoulder", "elbow")]
        self.head_joints = [m.joint("partner_head_x").id, m.joint("partner_head_z").id]
        self.partner_stand = meta["partner_apart"] * self.f.H
        self.f.reset_stance()
        p = self.f.data.site_xpos
        self.arm_length = []
        for upper, fore, hand in zip(rig["upper_arms"], rig["forearms"], rig["hands"]):
            length = sum(np.linalg.norm(p[self.f.site(b, "b")] - p[self.f.site(b, "a")]) for b in (upper, fore, hand))
            self.arm_length.append(length)
        self.reset()

    # -- the body, varied each try --------------------------------------
    def _vary_body(self) -> None:
        m, b, r = self.f.model, self.base, self.rng
        vary = self.vary
        scale = np.ones(m.nbody)
        if vary:
            scale[self.ours] = r.uniform(0.85, 1.15, len(self.ours))
        m.body_mass[:] = b["body_mass"] * scale
        m.body_inertia[:] = b["body_inertia"] * scale[:, None]
        strength = (r.uniform(0.85, 1.15) * r.uniform(0.9, 1.1, JOINTS)) if vary else np.ones(JOINTS)
        self.up, self.down = self.up0 * strength, self.down0 * strength
        if self.f.shoulders is not None:
            self.f.shoulders.left = r.uniform(0.85, 1.15) * r.uniform(0.9, 1.1, 3) if vary else np.ones(3)
        tight = r.uniform(0.8, 1.2) if vary else 1.0
        T = r.uniform(*MUSCLE_TIMES) if vary else MUSCLE_TIME_DEFAULT
        K, D = self.K * tight, self.D * tight
        self.f.tune(K, D, T)
        grip = r.uniform(*SOLE_GRIP) if vary else self.base["friction"][self.soles[0], 0]
        m.geom_friction[self.soles, 0] = grip
        load = self.extra * (r.uniform(0.5, 1.5) if vary else 1.0)
        if vary:
            load = load + r.normal(0.0, 3.0, JOINTS)
        self.load = load
        self.delay = int(r.integers(0, 3)) if vary else 0
        # The partner's guard: its shoulders and elbows held a little
        # differently each try, so that the jaw is sometimes open.
        held = r.uniform(-0.35, 0.35, len(self.guards)) if vary else np.zeros(len(self.guards))
        m.qpos_spring[m.jnt_qposadr[self.guards]] = held
        self.guard_held = held

    def reset(self) -> np.ndarray:
        self._vary_body()
        f, m, d, r = self.f, self.f.model, self.f.data, self.rng
        f.reset_stance()
        if self.vary:
            f.turn_to(r.normal(0.0, 0.03, JOINTS))
        d.qpos[m.jnt_qposadr[self.guards]] = self.guard_held
        self.gap = r.uniform(*PARTNER_GAPS)
        self.gap_left = r.uniform(1.0, 3.0)
        hips_x = d.site_xpos[f.pelvis[1]][0]
        # Without the punches the partner stands far off, out of everything's
        # way: left in front, where nothing moves it on, the stepping
        # fighter's arms ran into it (found by the speed session, 2026-12-13).
        far = 0.0 if self.punches else 1000.0
        d.mocap_pos[0] = [hips_x + self.gap * f.H + far, 0.0, 0.0]
        mujoco.mj_forward(m, d)
        d.qfrc_applied[:] = 0.0
        f.load(self.load)
        d.xfrc_applied[:] = 0.0
        self.time = 0.0
        self.held = int(r.choice([0, 0, 1, 2]))
        self.move = self.held
        self.move_left = r.uniform(0.5, 3.0)
        self.age = 0.0
        self.punch = None
        self.first_after_key = False
        self.last = np.zeros(ACT, dtype=np.float32)
        self.push_in = r.uniform(1.5, 4.0)
        self.push_left = 0.0
        self.knuckles_then = [d.site_xpos[s].copy() for s in self.knuckles]
        self.phi = self.potential()
        # The trunk's seats where the stance holds them, still.
        f.begin_trunk(self)
        self.before = None
        self.obs = f.observation(None, self.move, self.age, self.last, self.jaw() if self.punches else None, self.trunk())
        self.before = f.reading()
        return self.obs

    # -- what the practice reads ------------------------------------------
    def jaw(self) -> np.ndarray:
        """Where the partner's jaw is, in the fighter's own frame."""
        p = self.f.data.site_xpos[self.jaw_site]
        return np.array([p[0], p[2]]) / self.f.H

    def reach(self, hand: int) -> float:
        """How far forward of the hips the fist stands, in body heights
        (`World::punch_reach`)."""
        r = self.f.reading()
        return float(r["fists"][hand][0] - r["hips"][0])

    def straightness(self, hand: int) -> float:
        """How straight the arm stands, shoulder to knuckles over its length
        (`World::arm_straightness`)."""
        p = self.f.data.site_xpos
        return float(np.linalg.norm(p[self.knuckles[hand]] - p[self.shoulders[hand]]) / self.arm_length[hand])

    def trunk(self) -> np.ndarray | None:
        """What the AI sees of its trunk's turn, for a copy that turns it."""
        if not self.f.turns_trunk:
            return None
        return self.f.trunk_seen(self.seats, self.seat_speeds)

    def potential(self) -> float:
        """The punches' shaping potential now (`PUNCH_SHAPE`)."""
        punch = self.punch
        if punch is None or punch.proper_done or punch.landed_after is not None:
            return 0.0
        return PUNCH_SHAPE * self.straightness(punch.hand)

    def fist_on_head(self, hand: int) -> bool:
        d = self.f.data
        n = d.ncon
        if n == 0:
            return False
        g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
        fist, head = self.hand_geoms[hand], self.head_geom
        return bool(np.any(((g1 == fist) & (g2 == head)) | ((g1 == head) & (g2 == fist))))

    def fist_on_guard(self, hand: int) -> bool:
        """Whether the fist touches the partner's guard (its arms)."""
        d = self.f.data
        n = d.ncon
        if n == 0:
            return False
        g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
        fist = self.hand_geoms[hand]
        return bool(np.any(((g1 == fist) & np.isin(g2, self.guard_geoms)) | (np.isin(g1, self.guard_geoms) & (g2 == fist))))

    def _move_partner(self) -> None:
        """The partner moves toward the gap it prefers, no faster than
        `PARTNER_SPEED`, and never lets the fighter's hips nearer than
        `PARTNER_NEAREST` body heights."""
        f, d, r = self.f, self.f.data, self.rng
        self.gap_left -= ACTION_SECONDS
        if self.gap_left <= 0.0:
            self.gap = r.uniform(*PARTNER_GAPS)
            self.gap_left = r.uniform(1.0, 3.0)
        hips_x = d.site_xpos[f.pelvis[1]][0]
        x = d.mocap_pos[0][0]
        wanted = hips_x + self.gap * f.H
        step = np.clip(wanted - x, -PARTNER_SPEED * ACTION_SECONDS, PARTNER_SPEED * ACTION_SECONDS)
        x = max(x + step, hips_x + PARTNER_NEAREST * f.H)
        d.mocap_pos[0][0] = x

    # -- an action ------------------------------------------------------
    def step(self, action: np.ndarray):
        """Plays one action (`ACT` numbers); gives what the AI
        sees next, the pay, whether it fell, and whether the try ran out."""
        f, m, d, r = self.f, self.f.model, self.f.data, self.rng
        action = np.asarray(action, dtype=np.float32)
        aims = f.aims(action)
        hips_before = f.own(f.pelvis[1])
        if self.punches:
            self._move_partner()
        # Pushed now and then, at the chest, forward or back.
        self.push_in -= ACTION_SECONDS
        if self.vary and self.push_in <= 0.0:
            self.push_in = r.uniform(1.5, 4.0)
            self.push_left = 0.1
            self.push_force = r.choice([-1.0, 1.0]) * r.uniform(50.0, 250.0)
        if self.push_left > 0.0:
            d.xfrc_applied[self.chest_body, 0] = self.push_force
        punch = self.punch
        effort = guard = unasked = 0.0
        proper = 0.0
        steps = 0
        h = m.opt.timestep
        for sub in range(STEPS_PER_ACTION):
            # The new aims a moment late (0 to 2 of the copy's steps).
            if sub == self.delay:
                f.set_aims(aims)
                f.set_toes(action)
                f.aim_trunk(self, action)
            f.move_trunk(self, sub)
            # Each way's muscles no stronger than their speed lets them, both
            # ways in one call.
            v = f.speeds() / self.fastest
            shares = strength_shares(v, f.speed_strength_joints)
            f.set_strength(self.up * shares[:JOINTS], self.down * shares[JOINTS:])
            if self.time == 0.0 and sub == 0:
                f.begin_answering(self.up, self.down)
            step_physics(m, d, [f], [(self.up, self.down)])
            f.read_shoulders(self)
            if punch is not None and punch.landed_after is None:
                on_head = self.fist_on_head(punch.hand)
                on_guard = not on_head and not punch.proper_done and self.fist_on_guard(punch.hand)
                if on_head or on_guard:
                    p = d.site_xpos[self.knuckles[punch.hand]]
                    speed_now = float(np.linalg.norm(p - self.knuckles_then[punch.hand])) / (h * (sub % 4 + 1))
                    if on_head:
                        punch.landed_speed, punch.landed_after = speed_now, punch.age
                    else:
                        share = landing_share(speed_now, punch.age)
                        if share > punch.guard_share:
                            punch.guard_share, punch.guard_speed = share, speed_now
            if sub % 4 == 3:
                # A step of the engine (1/60 s) has played: what its practice
                # reads each step.
                steps += 1
                if self.on_engine_step is not None:
                    self.on_engine_step()
                speeds = [float(np.linalg.norm(d.site_xpos[s] - then)) / (4 * h) for s, then in zip(self.knuckles, self.knuckles_then)]
                self.knuckles_then = [d.site_xpos[s].copy() for s in self.knuckles]
                hand = punch.hand if punch is not None else None
                if punch is not None and punch.age < PUNCH_EFFORT_FREE:
                    effort += f.effort(ARM_PLACES[1 - hand] + NECK_AND_HEAD) + f.blades_effort(free=hand)
                else:
                    effort += f.effort() + f.blades_effort()
                offs = f.guard_off()
                guard += sum(max(0.0, off - f.meta["guard_room_m"]) for side, off in enumerate(offs) if side != hand)
                for side in range(2):
                    straight = self.straightness(side)
                    past = min(max((straight - UNASKED_REACH) / (1.0 - UNASKED_REACH), 0.0), 1.0)
                    if side == hand:
                        if not punch.thrown and straight > PUNCH_THROWN:
                            punch.thrown = True
                        elif punch.thrown and straight < PUNCH_BENT_BACK:
                            punch.bent_back = True
                        if punch.bent_back:
                            unasked += past
                    else:
                        unasked += past
                if punch is not None and not punch.proper_done:
                    punch.fastest = max(punch.fastest, speeds[hand])
                    if punch.landed_after is not None or self.straightness(hand) > PROPER_REACH:
                        punch.proper_done = True
                        fist = d.site_xpos[self.knuckles[hand]][2] / f.H
                        off = (fist - self.jaw()[1]) * METRES / PROPER_AIM
                        proper += PROPER_PUNCH_PAY * landing_share(punch.fastest, punch.age) * math.exp(-off * off)
        if self.push_left > 0.0:
            self.push_left -= ACTION_SECONDS
            if self.push_left <= 0.0:
                d.xfrc_applied[self.chest_body, :] = 0.0
        self.time += ACTION_SECONDS
        hips = f.own(f.pelvis[1])
        speed = (hips[0] - hips_before[0]) / ACTION_SECONDS * f.H
        if punch is not None:
            # A punch under way: paid as it lands, and as its fist comes back
            # after landing; each action as standing in the guard is.
            paid = 0.0
            # A hard punch into the guard: half what it would earn on the
            # head (`GUARD_HIT_SHARE`), by its hardest contact so far.
            owed = GUARD_HIT_SHARE * LANDING_PAY * punch.guard_share
            if owed > punch.guard_paid and punch.landing_paid is None:
                paid += owed - punch.guard_paid
                punch.guard_paid = owed
            if punch.landed_after is not None and punch.landing_paid is None:
                punch.landing_paid = LANDING_PAY * landing_share(punch.landed_speed, punch.landed_after)
                paid += max(punch.landing_paid - punch.guard_paid, 0.0)
            out = self.reach(punch.hand) - punch.guard
            if punch.landing_paid is not None and punch.set_off and out < FIST_SET_OFF and not punch.back_paid:
                punch.back_paid = True
                paid += punch.landing_paid * BACK_PAY * back_share(punch.age + ACTION_SECONDS - punch.landed_after)
            task = paid + math.exp(-4.0 * speed**2)
        else:
            task = math.exp(-4.0 * (speed - self.speeds[self.held]) ** 2)
        # The aims' jump, the punching arm free while it punches, the trunk
        # and legs at a quarter, every joint free just after a key.
        weights = np.ones(JOINTS)
        if self.first_after_key:
            weights[:] = 0.0
        elif punch is not None:
            weights[ARM_PLACES[punch.hand]] = 0.0
            weights[TRUNK_PLACES + LEG_PLACES] = PUNCH_BODY_JUMP
        jump = float(np.mean(weights * (action[:JOINTS] - self.last[:JOINTS]) ** 2))
        steps = max(steps, 1)
        pay = (task + proper - EFFORT_COST * effort / steps - GUARD_COST * guard / steps
               - UNASKED_PUNCH_COST * unasked / steps - AIM_JUMP_COST * jump)
        fell = f.fallen() or not np.all(np.isfinite(d.qpos))
        self.last = action.copy()
        info = {"task": task, "effort": effort / steps, "guard": guard / steps, "jump": jump, "speed": speed,
                "move": self.move, "proper": proper, "landed": 0.0, "landing_speed": 0.0, "punched": 0.0,
                "guard_hit": 0.0, "guard_hit_speed": 0.0}
        if punch is not None and punch.guard_paid > 0.0 and not getattr(punch, "guard_counted", False):
            punch.guard_counted = True
            info["guard_hit"] = 1.0
            info["guard_hit_speed"] = punch.guard_speed
        if punch is not None and punch.landing_paid is not None and not getattr(punch, "counted", False):
            punch.counted = True
            info["landed"] = 1.0
            info["landing_speed"] = punch.landed_speed
        # The punch goes on, or is over (`World::follow_punch`).
        self.first_after_key = False
        if punch is not None:
            punch.age += ACTION_SECONDS
            out = self.reach(punch.hand) - punch.guard
            if punch.set_off:
                over = out < FIST_SET_OFF
            else:
                punch.set_off = out > FIST_SET_OFF
                over = not punch.set_off and punch.age > PUNCH_WAITS
            if over:
                self.punch = None
                self.move = self.held
                self.age = 0.0
            else:
                self.age += ACTION_SECONDS
        else:
            self.age += ACTION_SECONDS
        # The keys: the held move goes on or changes, and a punch's key comes
        # now and then. As the engine's `World::choose_move` takes them, a new
        # held move goes before a punch under way, and a punch's key replaces
        # one under way: kept until its fist came back, a punch whose fist
        # stopped short of its guard held its move for the rest of the try
        # (73% of the copied AI's moments, 2026-12-13).
        self.move_left -= ACTION_SECONDS
        if self.move_left <= 0.0:
            self.punch = None
            self.held = int(r.choice([0, 0, 1, 2]))
            self.move_left = r.uniform(0.5, 3.0)
            self.move = self.held
            self.age = 0.0
        elif self.punches and r.random() < ACTION_SECONDS / PUNCH_EVERY:
            hand = int(r.integers(0, 2))
            self.punch = Punch(hand, self.reach(hand))
            self.move = JAB if hand == 0 else CROSS
            self.age = PUNCH_CLOCK_START
            self.first_after_key = True
            info["punched"] = 1.0
        out_of_time = self.time >= TRY_SECONDS
        # The punches' shaping, the potential after the action (none after
        # a fall, which ends the try) less the one before.
        phi = 0.0 if fell else self.potential()
        shaping = SHAPE_GAMMA * phi - self.phi
        self.phi = phi
        pay += shaping
        info["shaping"] = shaping
        if not fell:
            self.obs = f.observation(self.before, self.move, self.age, self.last, self.jaw() if self.punches else None, self.trunk())
            self.before = f.reading()
        return self.obs, pay, fell, out_of_time, info
