"""Plays the same actions in the engine and in its MuJoCo copy and sets how
each fighter moved side by side: the tool for finding where the copy moves
differently, and by how much, so that the copy can be fixed (the user's
decision of 2026-12-13: MuJoCo is the movement AI's main training place).
`fit_copy.py` tunes the copy's settings on what this writes.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\replay.py [--scripts jab,cross] [--engine-cached] [--set armature_legs=0.02,...]

For each script it writes the actions (`SCRIPT.csv`: `fighter_env.ACT` numbers an action, 30
a second, as the one AI acts), plays them on the engine's left fighter
(`cargo test --release --lib print_replay`, `RP_REPLAY_ACTIONS`,
`RP_REPLAY_OUT`; the other fighter 0.9 body heights off, holding its stance)
and on the copy (`Practice` with nothing varied and no partner), reads both
every 1/60 s as the copy reads itself, and draws them over each other
(`SCRIPT.png`: the moving fist's knuckles forward of the hips and their
speed, the hips and feet, the trunk's leans, and the joints that move most),
with the largest differences and a gap score (one number, lower is closer)
in `report.txt`. Both start from the settled stance. `--engine-cached`
reuses the engine's runs already written for unchanged actions, and `--set`
tries other copy settings (`SETTINGS`).

The scripts, each after 0.3 s of stance and then back to it: `stand` holds
the stance; `jab` and `cross` throw the copied scripted punch
(`copy_teacher.SCRIPT`: out, then back to the guard); `elbow` straightens the
lead elbow alone for 0.3 s; `hip` turns the lead hip to 0.3 rad for 0.5 s,
`rearhip` the rear hip 0.3 rad on; `squat` bends both hips and knees;
`lean` bends the back forward; `ankles` turns both ankles; `wave` swings the
lead shoulder faster and faster. A script plays open loop, nothing
correcting it, so its first second or so says the most.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fighter_env  # noqa: E402
from copy_teacher import ARMS, BACK_FOR, SCRIPT  # noqa: E402
from fighter_env import JOINTS, Practice  # noqa: E402

REPO = HERE.parents[2]
HINGES = ["lower back", "middle back", "neck", "head", "lead shoulder", "lead elbow", "lead wrist", "lead hip",
          "lead knee", "lead ankle", "rear shoulder", "rear elbow", "rear wrist", "rear hip", "rear knee", "rear ankle"]
SCRIPTS = ["stand", "jab", "cross", "elbow", "hip", "rearhip", "squat", "lean", "ankles", "wave"]
TRUNK, ARMS_J, LEGS = [0, 1, 2, 3], [4, 5, 6, 10, 11, 12], [7, 8, 9, 13, 14, 15]
# The copy's settings a replay may try and `fit_copy.py` may tune: each one's
# value as the copy has it now, the least and most to try, and whether to
# search it by its logarithm.
SETTINGS = {
    "armature_trunk": (0.0, 1e-4, 0.2, True),   # kg m^2 added to each joint's turning mass
    "armature_arms": (0.0, 1e-4, 0.1, True),
    "armature_legs": (0.02, 1e-4, 0.2, True),  # build_model.LEG_ARMATURE
    "muscle_time": (0.02, 0.003, 0.06, True),   # s, the aims' lag (`MUSCLE_TIME`)
    "trunk_tight": (1.0, 0.3, 3.0, True),       # the trunk joints' stiffness and damping, times
    "arm_tight": (1.0, 0.3, 3.0, True),
    "leg_tight": (1.0, 0.3, 3.0, True),
    "sole_time": (0.01, 0.0085, 0.04, True),    # s, the floor's give (`SOLE_CONTACT`)
    "grip": (0.9, 0.4, 1.5, False),             # the soles' friction
    "strength": (1.0, 0.5, 2.0, True),          # every joint's strength, times
}


@functools.lru_cache(maxsize=None)
def stance_and_ranges(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """The action that holds the stance (the AI's 18) and each joint's range."""
    from ppo import stance_action

    meta = json.loads((folder / "fighter_meta.json").read_text(encoding="utf-8"))
    return stance_action(folder), np.array(meta["turn_ranges"])


def script_actions(name: str, folder: Path) -> np.ndarray:
    """A script's actions, the AI's 18 each, 30 a second."""
    guard, ranges = stance_and_ranges(folder)
    low, high = ranges[:, 0], ranges[:, 1]
    rows = []

    def hold(action, seconds):
        rows.extend([action.copy() for _ in range(int(round(seconds * 30)))])

    def turned(changes: dict[int, float]) -> np.ndarray:
        """The stance with some joints turned on by so many radians."""
        out = guard.copy()
        for j, delta in changes.items():
            turn = low[j] + (out[j] + 1.0) / 2.0 * (high[j] - low[j]) + delta
            out[j] = np.clip(2.0 * (turn - low[j]) / (high[j] - low[j]) - 1.0, -1.0, 1.0)
        return out

    hold(guard, 0.3)
    if name == "stand":
        hold(guard, 1.7)
    elif name in ("jab", "cross"):
        hand = 0 if name == "jab" else 1
        script = SCRIPT[hand]
        out = guard.copy()
        shoulder, elbow, _ = ARMS[hand]
        out[shoulder], out[elbow] = script["shoulder"], -1.0
        out[JOINTS], out[JOINTS + 1] = script["pelvis"], script["chest"]
        hold(out, script["out_for"])
        hold(guard, BACK_FOR)
        hold(guard, 1.0)
    elif name == "elbow":
        out = guard.copy()
        out[5] = -1.0
        hold(out, 0.3)
        hold(guard, 1.0)
    elif name == "hip":
        out = guard.copy()
        out[7] = 2.0 * (0.3 - low[7]) / (high[7] - low[7]) - 1.0
        hold(out, 0.5)
        hold(guard, 1.0)
    elif name == "rearhip":
        hold(turned({13: 0.3}), 0.5)
        hold(guard, 1.0)
    elif name == "squat":
        hold(turned({7: 0.25, 13: 0.25, 8: -0.35, 14: -0.35}), 0.6)
        hold(guard, 1.0)
    elif name == "lean":
        hold(turned({0: 0.15, 1: 0.15}), 0.5)
        hold(guard, 1.0)
    elif name == "ankles":
        hold(turned({9: 0.15, 15: 0.15}), 0.4)
        hold(guard, 1.0)
    elif name == "wave":
        for k in range(45):
            t = k / 30.0
            phase = 2.0 * np.pi * (1.0 * t + 1.0 * t * t)  # 1 Hz rising to 4 Hz
            rows.append(turned({4: 0.4 * np.sin(phase)}))
        hold(guard, 0.7)
    else:
        raise SystemExit(f"no script {name}")
    return np.stack(rows)


def engine_actions(actions: np.ndarray) -> np.ndarray:
    """The engine's numbers for each of the AI's 18."""
    import torch
    from ppo import engine_action

    return engine_action(torch.as_tensor(actions)).numpy()


def apply_settings(p: Practice, settings: dict) -> None:
    """Sets the copy's settings named in `settings` (`SETTINGS`) on a
    practice just reset, the others as they are."""
    f, m = p.f, p.f.model
    for name, group in (("armature_trunk", TRUNK), ("armature_arms", ARMS_J), ("armature_legs", LEGS)):
        if name in settings:
            m.dof_armature[f.vadr[group]] = settings[name]
    if any(k in settings for k in ("muscle_time", "trunk_tight", "arm_tight", "leg_tight")):
        T = settings.get("muscle_time", fighter_env.MUSCLE_TIME_DEFAULT)
        tight = np.ones(JOINTS)
        tight[TRUNK] = settings.get("trunk_tight", 1.0)
        tight[ARMS_J] = settings.get("arm_tight", 1.0)
        tight[LEGS] = settings.get("leg_tight", 1.0)
        K, D = p.K * tight, p.D * tight
        m.actuator_gainprm[f.servo, 0] = K - D / T
        m.actuator_biasprm[f.servo, 1] = -K
        m.actuator_biasprm[f.servo, 2] = -D
        m.actuator_dynprm[f.servo, 0] = T
        m.actuator_gainprm[f.speed_act, 0] = D / T
    if "sole_time" in settings:
        m.geom_solref[p.soles + [m.geom("floor").id], 0] = settings["sole_time"]
    if "grip" in settings:
        m.geom_friction[p.soles, 0] = settings["grip"]
    if "strength" in settings:
        p.up, p.down = p.up0 * settings["strength"], p.down0 * settings["strength"]


COLUMNS = (["time", "action", "hips_x", "hips_y", "pelvis_lean", "chest_lean"] + [f"turn{j}" for j in range(16)]
           + [f"{s}_{p}_{a}" for s in ("lead", "rear") for p in ("knuckles", "fist") for a in ("x", "y")]
           + [f"{s}_foot_{a}" for s in ("lead", "rear") for a in ("x", "y")]
           + [f"trunk{k}" for k in range(6)] + ["down"])
COL = {name: i for i, name in enumerate(COLUMNS)}


class CopyPlayer:
    """One copy kept for playing scripts again and again (`fit_copy.py`)."""

    def __init__(self, folder: Path):
        self.p = Practice(folder, 0, vary=False, punches=False)
        f = self.p.f
        rig = f.meta["rig"]
        self.knuckles = [f.site(hand, "b") for hand in rig["hands"]]

    def play(self, full: np.ndarray, settings: dict | None = None) -> np.ndarray:
        """The copy playing `full` (the engine's numbers an action), read
        every 1/60 s as the engine's read-out reads its fighter."""
        p = self.p
        p.reset()
        if settings:
            apply_settings(p, settings)
        f = p.f
        rows = []
        state = {"time": 0.0, "action": 0}
        h4 = 4 * f.model.opt.timestep

        def read():
            state["time"] += h4
            r = f.reading()
            pelvis, chest = f.leans()
            row = [state["time"], state["action"], r["hips"][0], r["hips"][1], pelvis, chest, *r["turns"]]
            for side in range(2):
                k = f.data.site_xpos[self.knuckles[side]]
                row += [k[0] / f.H, k[2] / f.H, r["fists"][side][0], r["fists"][side][1]]
            for side in range(2):
                row += [r["feet"][side][0], r["feet"][side][1]]
            trunk = p.trunk()
            row += list(trunk if trunk is not None else np.zeros(6))
            row.append(1.0 if f.fallen() else 0.0)
            rows.append(row)

        p.on_engine_step = read
        for k, action in enumerate(full):
            state["action"] = k + 1
            p.step(action)
        p.on_engine_step = None
        return np.array(rows)


def play_engine(full: np.ndarray, csv: Path, out: Path) -> np.ndarray:
    """The engine's left fighter playing `full`, through `print_replay`."""
    np.savetxt(csv, full, delimiter=",", fmt="%.6f")
    env = dict(**os.environ, RP_REPLAY_ACTIONS=str(csv), RP_REPLAY_OUT=str(out))
    done = subprocess.run(
        ["cargo", "test", "--release", "--lib", "print_replay", "--", "--ignored", "--nocapture", "--exact",
         "simulation::ai_fighters::tests::replay::print_replay"],
        cwd=REPO, env=env, capture_output=True, text=True,
    )
    if done.returncode != 0:
        raise SystemExit(done.stdout[-2000:] + done.stderr[-2000:])
    return np.loadtxt(out, delimiter=",", skiprows=1, ndmin=2)


def engine_run(name: str, folder: Path, out: Path, cached: bool) -> tuple[np.ndarray, np.ndarray]:
    """A script's actions (the engine's numbers) and the engine's run of
    them, from `out` if `cached` and its actions are unchanged."""
    full = engine_actions(script_actions(name, folder))
    csv, engine_csv = (out / f"{name}.csv").resolve(), (out / f"{name}_engine.csv").resolve()
    if cached and engine_csv.exists() and csv.exists():
        before = np.loadtxt(csv, delimiter=",", ndmin=2)
        if before.shape == full.shape and np.allclose(before, full, atol=2e-6):
            engine = np.loadtxt(engine_csv, delimiter=",", skiprows=1, ndmin=2)
            if engine.shape[1] == len(COLUMNS):
                return full, engine
    return full, play_engine(full, csv, engine_csv)


def gap_score(e: np.ndarray, c: np.ndarray) -> float:
    """One number for how differently the two moved over the script's first
    second and a half (lower is closer): the root mean square of the hips',
    both fists' and both feet's places in centimetres, the leans and the
    joints' turns in hundredths of a radian, so that a centimetre and 0.01
    rad weigh the same."""
    n = min(len(e), len(c), 90)
    e, c = e[:n], c[:n]
    places = (["hips_x", "hips_y"] + [f"{s}_knuckles_{a}" for s in ("lead", "rear") for a in ("x", "y")]
              + [f"{s}_foot_{a}" for s in ("lead", "rear") for a in ("x", "y")])
    cm = np.concatenate([(e[:, COL[k]] - c[:, COL[k]]) * 175.0 for k in places])
    turns = ["pelvis_lean", "chest_lean"] + [f"turn{j}" for j in range(16)]
    rad = np.concatenate([(e[:, COL[k]] - c[:, COL[k]]) * 100.0 for k in turns])
    return float(np.sqrt(np.mean(np.concatenate([cm, rad]) ** 2)))


def compare(name: str, engine: np.ndarray, copy: np.ndarray, out: Path, label: str = "MuJoCo copy") -> list[str]:
    """Draws the two over each other and gives the report's lines."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(len(engine), len(copy))
    e, c = engine[:n], copy[:n]
    t = e[:, COL["time"]]
    hand = "rear" if name == "cross" else "lead"
    lines = [f"{name}: {n} steps of 1/60 s"]

    def reach(rows):
        return (rows[:, COL[f"{hand}_knuckles_x"]] - rows[:, COL["hips_x"]]) * 1.75

    def speed(rows):
        x, y = rows[:, COL[f"{hand}_knuckles_x"]] * 1.75, rows[:, COL[f"{hand}_knuckles_y"]] * 1.75
        return np.concatenate([[0.0], np.hypot(np.diff(x), np.diff(y)) * 60.0])

    joints_moved = np.argsort(-np.abs(np.diff(e[:, COL["turn0"]:COL["turn0"] + 16], axis=0)).sum(0))[:4]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    panels = [
        (f"{hand} knuckles forward of the hips (m)", reach(e), reach(c)),
        (f"{hand} knuckles' speed (m/s)", speed(e), speed(c)),
        ("hips (solid), lead and rear feet (dashed, dotted) moved forward (m)",
         (e[:, COL["hips_x"]] - e[0, COL["hips_x"]]) * 1.75, (c[:, COL["hips_x"]] - c[0, COL["hips_x"]]) * 1.75),
        ("chest lean (rad)", e[:, COL["chest_lean"]], c[:, COL["chest_lean"]]),
    ]
    for ax, (title, ev, cv) in zip(axes.flat[:4], panels):
        ax.plot(t, ev, color="#d9773b", label="engine")
        ax.plot(t, cv, color="#3b7dd9", label=label)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("seconds")
        ax.legend(fontsize=8)
    for side, style in (("lead", "--"), ("rear", ":")):
        for rows, color in ((e, "#d9773b"), (c, "#3b7dd9")):
            axes.flat[2].plot(t, (rows[:, COL[f"{side}_foot_x"]] - rows[0, COL[f"{side}_foot_x"]]) * 1.75,
                              color=color, linestyle=style, linewidth=1)
    for ax, pair in zip(axes.flat[4:], (joints_moved[:2], joints_moved[2:4])):
        for j, style in zip(pair, ("-", "--")):
            ax.plot(t, e[:, COL[f"turn{j}"]], color="#d9773b", linestyle=style, label=f"engine {HINGES[j]}")
            ax.plot(t, c[:, COL[f"turn{j}"]], color="#3b7dd9", linestyle=style, label=f"copy {HINGES[j]}")
        ax.set_title("turns of the joints that move most (rad)", fontsize=10)
        ax.set_xlabel("seconds")
        ax.legend(fontsize=7)
    fig.suptitle(f"The same actions ({name}): our engine against its MuJoCo copy")
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=90)
    plt.close(fig)

    lines.append(f"  {hand} knuckles' fastest: engine {speed(e).max():.2f} m/s, copy {speed(c).max():.2f}; "
                 f"farthest forward of the hips: engine {reach(e).max():.3f} m, copy {reach(c).max():.3f}")
    slid = [abs(rows[-1, COL[f"{s}_foot_x"]] - rows[0, COL[f"{s}_foot_x"]]) * 175.0 for rows in (e, c) for s in ("lead", "rear")]
    lines.append(f"  hips moved forward at most: engine {np.ptp(e[:, COL['hips_x']]) * 1.75:.3f} m, copy {np.ptp(c[:, COL['hips_x']]) * 1.75:.3f}; "
                 f"feet moved (lead, rear): engine {slid[0]:.1f} and {slid[1]:.1f} cm, copy {slid[2]:.1f} and {slid[3]:.1f}; "
                 f"chest lean range: engine {np.ptp(e[:, COL['chest_lean']]):.3f} rad, copy {np.ptp(c[:, COL['chest_lean']]):.3f}")
    gaps = np.abs(e[:, COL["turn0"]:COL["turn0"] + 16] - c[:, COL["turn0"]:COL["turn0"] + 16]).max(0)
    worst = np.argsort(-gaps)[:5]
    lines.append("  joints whose turns differ most (rad): " + ", ".join(f"{HINGES[j]} {gaps[j]:.3f}" for j in worst))
    lines.append(f"  down: engine {int(e[:, COL['down']].max())}, copy {int(c[:, COL['down']].max())}")
    lines.append(f"  gap score (root mean square, cm and 0.01 rad, first 1.5 s): {gap_score(e, c):.2f}")
    return lines


# The blows (`--blows`): where in the jab's and the cross's scripts their
# punch begins (after 0.3 s of stance), and how many engine steps of the
# struck head's turning are read from a landing's step on.
PUNCH_STARTS_AT = 9


def blow_engine(name: str, spacing: float, full: np.ndarray, out: Path, starts_at: int = PUNCH_STARTS_AT,
                label: str = "") -> np.ndarray:
    """The engine's left fighter throwing `full` (the engine's numbers an
    action) with the punch's key, so that action `starts_at` (counted from 1)
    begins it, at the right standing still `spacing` body heights off
    (`print_blow`)."""
    csv = (out / f"blow_{label}{name}_{spacing:.2f}.csv").resolve()
    written = (out / f"blow_{label}{name}_{spacing:.2f}_engine.csv").resolve()
    np.savetxt(csv, full, delimiter=",", fmt="%.6f")
    env = dict(**os.environ, RP_REPLAY_ACTIONS=str(csv), RP_REPLAY_OUT=str(written), RP_SPACING=f"{spacing}",
               RP_REPLAY_KEY=f"{starts_at}:{name}")
    done = subprocess.run(
        ["cargo", "test", "--release", "--lib", "print_blow", "--", "--ignored", "--nocapture", "--exact",
         "simulation::ai_fighters::tests::replay::print_blow"],
        cwd=REPO, env=env, capture_output=True, text=True,
    )
    if done.returncode != 0:
        raise SystemExit(done.stdout[-2000:] + done.stderr[-2000:])
    return np.loadtxt(written, delimiter=",", skiprows=1, ndmin=2)


def blow_copy(name: str, spacing: float, full: np.ndarray, folder: Path, starts_at: int = PUNCH_STARTS_AT) -> np.ndarray:
    """The copy's first fighter throwing `full` with the punch's key (action
    `starts_at`, counted from 1, begins it) at the second standing still
    `spacing` body heights off, the pair's damage pay and blows (`pair_env`);
    each engine step written as `print_blow` writes its own."""
    import pair_env
    from pair_env import CROSS_KEY, IDLE, JAB_KEY, PairPractice

    kept = pair_env.START_SPACINGS
    pair_env.START_SPACINGS = (spacing,)
    try:
        p = PairPractice(folder, 0, vary=False)  # reset as built, at `spacing`
    finally:
        pair_env.START_SPACINGS = kept
    for s in p.sides:
        s.player = IDLE
    s0, s1 = p.sides
    stance = engine_actions(stance_and_ranges(folder)[0][None])[0]
    rows, state = [], {"action": 0, "time": 0.0, "landed": None}

    def read():
        state["time"] += 4 * p.model.opt.timestep
        knuckles = [s0.f.own(k) for k in s0.knuckles]
        spins = s1.spins[-4:] if len(s1.spins) >= 4 else [0.0] * 4
        landed = 0.0
        punch = s0.punch
        if punch is not None and punch.landed_after is not None and state["landed"] is not punch:
            state["landed"], landed = punch, punch.landed_speed
        rows.append([state["time"], state["action"], *knuckles[0], *knuckles[1], *spins, landed])

    p.on_engine_step = read
    for k, action in enumerate(full):
        if k == starts_at - 1:
            s0.keys.append(JAB_KEY if name == "jab" else CROSS_KEY)
        state["action"] = k + 1
        p.step(np.stack([action, stance]))
    return np.array(rows)


def blow_line(name: str, spacing: float, rows: np.ndarray, label: str) -> str:
    """A blow's landing and the head turning it gave, as a knockout reads it."""
    from pair_env import blow_turn

    landed = np.flatnonzero(rows[:, -1] > 0.0)
    if not len(landed):
        hand = 4 if name == "cross" else 2
        return f"   {label:7s} {name} from {spacing:.2f}: missed (its knuckles at most {rows[:, hand].max():.3f} body heights forward)"
    step = int(landed[0])
    spins = rows[:, 6:10].reshape(-1).tolist()
    turn = blow_turn(spins + [0.0] * 12, 4 * step)
    return (f"   {label:7s} {name} from {spacing:.2f}: landed at {rows[step, -1]:.1f} m/s, "
            f"{1000 * rows[step, 0]:.0f} ms in; the head's turning changed by {turn:.1f} rad/s")


def parse_settings(text: str | None) -> dict:
    settings = {}
    for part in (text or "").split(","):
        if part.strip():
            name, value = part.split("=")
            if name.strip() not in SETTINGS:
                raise SystemExit(f"no setting {name}; there are {', '.join(SETTINGS)}")
            settings[name.strip()] = float(value)
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scripts", default=",".join(SCRIPTS))
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--out", type=Path, default=Path("output/mujoco/replay"))
    parser.add_argument("--set", default=None, help="copy settings to try, as name=value,...")
    parser.add_argument("--engine-cached", action="store_true",
                        help="use the engine's runs already in --out for scripts whose actions are unchanged")
    parser.add_argument("--blows", default=None,
                        help="instead: throw the jab and the cross at the other standing still from these spacings "
                             "(body heights, comma-separated) in both, and set the struck head's turning side by side")
    args = parser.parse_args()
    if args.blows:
        args.out.mkdir(parents=True, exist_ok=True)
        for name in ("jab", "cross"):
            full = engine_actions(script_actions(name, args.folder))
            for spacing in (float(v) for v in args.blows.split(",")):
                print(blow_line(name, spacing, blow_engine(name, spacing, full, args.out), "engine"), flush=True)
                print(blow_line(name, spacing, blow_copy(name, spacing, full, args.folder), "MuJoCo"), flush=True)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    settings = parse_settings(args.set)
    player = CopyPlayer(args.folder)
    report, scores = [], []
    for name in args.scripts.split(","):
        full, engine = engine_run(name, args.folder, args.out, args.engine_cached)
        copy = player.play(full, settings)
        np.savetxt(args.out / f"{name}_copy.csv", copy, delimiter=",", fmt="%.6f", header=",".join(COLUMNS), comments="")
        lines = compare(name, engine, copy, args.out)
        scores.append(gap_score(engine, copy))
        report += lines
        print("\n".join(lines), flush=True)
    report.append(f"mean gap score: {np.mean(scores):.2f}" + (f" (settings {args.set})" if args.set else ""))
    print(report[-1])
    (args.out / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
