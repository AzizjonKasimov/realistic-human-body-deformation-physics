"""Plays an AI's own moves, as it makes them in the MuJoCo copy, on the
engine's fighter too, to find where the copy moves differently for the moves
an AI has learned, and whether longer practice in the copy finds moves the
copy gets more wrong (2026-12-14: AIs practised past about 2 million samples
did worse in the engine while the copy said they did as well or better).
`replay.py` does the same for ten scripts written by hand.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\replay_ai.py RUN\\policy_10.pt RUN\\policy.pt [--spacings 0.52,0.58,0.64] [--plays 6]

For each AI: it throws the jab and the cross in the copy's pair at the other
fighter standing still, from each spacing, as `throw_check.py` throws them
(0.5 s standing, the key, 1 s more), and steps in and out as `print_ai_walk`
asks the engine's fighter to (1 s standing, then the key held 1.4 s), its
moves answering what it sees (closed loop); with `--plays N`, it also plays
N stretches of the pair's own practice (players drawn as in training, the
bodies as built, `--seconds` each). Each stretch's actions (the engine's 20 numbers, 30 a second) are then
played again with nothing correcting them (open loop), from the settled
stance with the other fighter 0.9 body heights off, on the copy's first
fighter and on the engine's left fighter (`print_replay`), and the two are
set side by side as `replay.py` sets its scripts: the gap score over the
stretch's first 1.5 s and over its punch (from the key, 0.5 s), the joints
that part most, where the punching fist stands at its farthest, and for the
steps how fast the hips went, in both. The engine's runs go straight to the
test binary, several at once; `--folder` plays a copy built elsewhere
(`build_model.py --out DIR`).

Writes `OUT/LABEL/` (each stretch's actions and both runs, as `replay.py`
writes them) and `OUT/report.txt`. Read-only for the AIs.

`--blows` (2026-12-16, to find where the practised AIs' punches lose speed in the engine: they
land at 5.0 m/s in the copy and 4.3 to 4.7 in the engine) throws each AI's jab and cross at the
other standing still from `--spacings`, closed loop in the copy, then the same actions in both
worlds at the same spacing (`replay.blow_engine` and `blow_copy`): how fast each lands, the fist's
fastest on the way, and how far the struck head's turning changes, into `OUT/blows.txt`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pair_env  # noqa: E402
from pair_env import CROSS_KEY, IDLE, IN_KEY, JAB_KEY, OUT_KEY, PairPractice  # noqa: E402
from replay import COL, COLUMNS, HINGES, REPO, engine_actions, gap_score, stance_and_ranges  # noqa: E402

SETTLE, WATCH = 0.5, 1.0
FAR = 0.9  # body heights: where neither fighter reaches the other
PUNCH_WINDOW = 0.5  # s from the key


def load_act(policy: Path, folder: Path):
    """The AI saved at `policy` as a function from both fighters' sights to
    both fighters' actions (the engine's 20 numbers each)."""
    import torch
    from ppo import OBS, Actor, Normaliser, engine_action, load_actor, stance_action

    saved = torch.load(policy, map_location="cpu", weights_only=False)
    actor, norm = Actor(stance_action(folder)), Normaliser(OBS)
    load_actor(actor, saved["actor"])
    norm.load_state_dict(saved["norm"])

    def act(obs):
        with torch.no_grad():
            return engine_action(torch.tanh(actor(norm(torch.as_tensor(obs, dtype=torch.float32))))).numpy()

    return act


def reset_at(p: PairPractice, spacing: float) -> np.ndarray:
    """`p` reset with its fighters `spacing` body heights apart, both
    players idle; what both see."""
    kept = pair_env.START_SPACINGS
    pair_env.START_SPACINGS = (spacing,)
    try:
        obs = p.reset()
    finally:
        pair_env.START_SPACINGS = kept
    for s in p.sides:
        s.player = IDLE
    return obs


def throw_actions(act, folder: Path, spacing: float, key: int) -> tuple[np.ndarray, int, str]:
    """The first fighter's actions throwing `key`'s punch in the copy at the
    other standing still, closed loop; the action its key comes before; what
    became of it."""
    p = PairPractice(folder, 0, vary=False)
    obs = reset_at(p, spacing)
    s0 = p.sides[0]
    rows, outcome = [], "missed"
    at = int(round(SETTLE * 30))
    for k in range(at + 1 + int(round(WATCH * 30))):
        if k == at:
            s0.keys.append(key)
        a = act(obs)
        rows.append(a[0].copy())
        obs, _pay, fell, _out, _info = p.step(a)
        punch = s0.punch
        if punch is not None and punch.landed_after is not None and outcome == "missed":
            outcome = f"landed at {punch.landed_speed:.1f} m/s"
        if fell.any():
            outcome += ", a fighter fell"
            break
    return np.array(rows), at, outcome


def step_actions(act, folder: Path, key: int) -> tuple[np.ndarray, str]:
    """The first fighter's actions stepping in or out in the copy, closed
    loop, as `print_ai_walk` asks the engine's: the other 0.9 body heights
    off told nothing, 1 s standing, then the step's key held 1.4 s."""
    p = PairPractice(folder, 0, vary=False)
    obs = reset_at(p, FAR)
    s0 = p.sides[0]
    rows = []
    x0 = None
    for k in range(30 + 42):
        if k == 30:
            x0 = s0.f.own(s0.f.pelvis[1])[0]
        if k >= 30 and (k - 30) % 15 == 0:
            s0.keys.append(key)  # held: renewed before its walk runs out
        a = act(obs)
        rows.append(a[0].copy())
        obs, *_ = p.step(a)
    moved = (s0.f.own(s0.f.pelvis[1])[0] - x0) * p.H
    return np.array(rows), f"hips {moved / 1.4:+.2f} m/s"


def play_actions(act, folder: Path, seed: int, seconds: float) -> tuple[np.ndarray, int | None, str]:
    """The first fighter's actions over a stretch of the pair's practice as
    it trains (players drawn, the bodies as built), closed loop; the action
    its first punch's key came before, if one did."""
    p = PairPractice(folder, seed, vary=False)
    obs = p.reset()
    s0 = p.sides[0]
    rows, first_key, landed = [], None, 0
    for k in range(int(round(seconds * 30))):
        if first_key is None and any(key in (JAB_KEY, CROSS_KEY) for key in s0.keys):
            first_key = k
        a = act(obs)
        rows.append(a[0].copy())
        obs, _pay, fell, _out, info = p.step(a)
        landed += int(info[0]["landed"] > 0)
        if first_key is None and s0.punch is not None:
            first_key = k
        if fell.any():
            break
    return np.array(rows), first_key, f"{landed} landed, {len(rows) / 30:.1f} s"


class PairPlayer:
    """The copy's first fighter playing a list of actions open loop, the
    other 0.9 body heights off holding its stance, read every 1/60 s as
    `replay.CopyPlayer` reads (the pair's physics, as the punches practise)."""

    def __init__(self, folder: Path):
        self.p = PairPractice(folder, 0, vary=False)
        self.stance = engine_actions(stance_and_ranges(folder)[0][None])[0]

    def play(self, full: np.ndarray) -> np.ndarray:
        p = self.p
        reset_at(p, FAR)
        s = p.sides[0]
        f = s.f
        rows, state = [], {"time": 0.0, "action": 0}
        h4 = 4 * p.model.opt.timestep

        def read():
            state["time"] += h4
            r = f.reading()
            pelvis, chest = f.leans()
            row = [state["time"], state["action"], r["hips"][0], r["hips"][1], pelvis, chest, *r["turns"]]
            for side in range(2):
                k = f.own(s.knuckles[side])
                row += [k[0], k[1], r["fists"][side][0], r["fists"][side][1]]
            for side in range(2):
                row += [r["feet"][side][0], r["feet"][side][1]]
            row += list(f.trunk_seen(s.seats, s.seat_speeds) if f.turns_trunk else np.zeros(6))
            row.append(1.0 if f.fallen() else 0.0)
            rows.append(row)

        p.on_engine_step = read
        for k, action in enumerate(full):
            state["action"] = k + 1
            p.step(np.stack([action, self.stance]))
        p.on_engine_step = None
        return np.array(rows)


def test_binary() -> Path:
    """The engine's library tests, built, as a program to run straight."""
    done = subprocess.run(["cargo", "test", "--release", "--lib", "--no-run", "--message-format=json"],
                          cwd=REPO, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(done.stderr[-3000:])
    for line in done.stdout.splitlines():
        if not line.startswith("{"):
            continue
        msg = json.loads(line)
        if msg.get("reason") == "compiler-artifact" and msg.get("executable") and msg["target"]["kind"] == ["lib"]:
            return Path(msg["executable"])
    raise SystemExit("no test binary for the library")


def engine_play(binary: Path, full: np.ndarray, csv: Path, out: Path) -> np.ndarray:
    np.savetxt(csv, full, delimiter=",", fmt="%.6f")
    env = dict(**os.environ, RP_REPLAY_ACTIONS=str(csv), RP_REPLAY_OUT=str(out), RP_SPACING=f"{FAR}")
    done = subprocess.run([str(binary), "--ignored", "--nocapture", "--exact",
                           "simulation::ai_fighters::tests::replay::print_replay"],
                          cwd=REPO, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(done.stdout[-2000:] + done.stderr[-2000:])
    return np.loadtxt(out, delimiter=",", skiprows=1, ndmin=2)


def window_gap(e: np.ndarray, c: np.ndarray, start: float, length: float) -> float:
    """`replay.gap_score` over `length` seconds from `start` (the places
    measured from where each stood at `start`, so drift before it is left out)."""
    t = e[:, COL["time"]]
    rows = np.flatnonzero((t > start) & (t <= start + length))
    rows = rows[rows < min(len(e), len(c))]
    if len(rows) < 2:
        return float("nan")
    first = rows[0] - 1
    places = (["hips_x", "hips_y"] + [f"{s}_knuckles_{a}" for s in ("lead", "rear") for a in ("x", "y")]
              + [f"{s}_foot_{a}" for s in ("lead", "rear") for a in ("x", "y")])
    cm = np.concatenate([((e[rows, COL[k]] - e[first, COL[k]]) - (c[rows, COL[k]] - c[first, COL[k]])) * 175.0
                         for k in places])
    turns = ["pelvis_lean", "chest_lean"] + [f"turn{j}" for j in range(16)]
    rad = np.concatenate([(e[rows, COL[k]] - c[rows, COL[k]]) * 100.0 for k in turns])
    return float(np.sqrt(np.mean(np.concatenate([cm, rad]) ** 2)))


def joint_gaps(e: np.ndarray, c: np.ndarray, start: float, length: float) -> np.ndarray:
    """Each joint's root mean square difference in turn (rad) over the window."""
    t = e[:, COL["time"]]
    rows = np.flatnonzero((t > start) & (t <= start + length))
    rows = rows[rows < min(len(e), len(c))]
    a, b = COL["turn0"], COL["turn0"] + 16
    return np.sqrt(np.mean((e[rows, a:b] - c[rows, a:b]) ** 2, axis=0))


def farthest(rows: np.ndarray, hand: str, start: float, length: float) -> tuple[float, float, float]:
    """The punching fist at its farthest forward of the hips in the window:
    how far (m), how high over the floor (m), and when (s)."""
    t = rows[:, COL["time"]]
    w = np.flatnonzero((t > start) & (t <= start + length))
    reach = rows[w, COL[f"{hand}_knuckles_x"]] - rows[w, COL["hips_x"]]
    i = w[int(np.argmax(reach))]
    return float(reach.max() * 1.75), float(rows[i, COL[f"{hand}_knuckles_y"]] * 1.75), float(t[i])


def fist_speed(rows: np.ndarray, name: str, starts_at: int) -> float:
    """The punching fist's fastest (m/s) from its key until it landed, or 0.5 s on, from rows as
    `replay.blow_copy` and `print_blow` write them (its knuckles forward and up, body heights)."""
    col = 4 if name == "cross" else 2
    v = np.linalg.norm(np.diff(rows[:, col:col + 2], axis=0), axis=1) * 1.75 * 60.0
    t = rows[1:, 0]
    key = (starts_at - 1) / 30.0
    landed = np.flatnonzero(rows[:, -1] > 0.0)
    end = rows[landed[0], 0] if len(landed) else key + PUNCH_WINDOW
    w = (t > key) & (t <= end + 1e-9)
    return float(v[w].max()) if w.any() else float("nan")


def blows(args, spacings) -> None:
    """Each AI's jab and cross thrown in the copy at the other standing still (closed loop), then
    the same actions thrown in both worlds (open loop, as `replay.py --blows` throws its scripts):
    whether the same punch lands as fast, and turns the head as far, in the engine."""
    from replay import blow_copy, blow_engine, blow_line

    report = []
    for policy in args.policies:
        label = f"{policy.parent.name}_{policy.stem}"
        out = args.out / label
        out.mkdir(parents=True, exist_ok=True)
        act = load_act(policy, args.folder)
        lines = [f"{label} ({policy}), the same actions in both worlds:"]
        for name, key in (("jab", JAB_KEY), ("cross", CROSS_KEY)):
            for spacing in spacings:
                full, at, outcome = throw_actions(act, args.folder, spacing, key)
                starts = at + 1
                e = blow_engine(name, spacing, full, out, starts_at=starts, label=f"{label}_")
                c = blow_copy(name, spacing, full, args.folder, starts_at=starts)
                lines.append(f"   {name} from {spacing:.2f}, thrown by the AI in the copy: {outcome}")
                for rows, world in ((e, "engine"), (c, "MuJoCo")):
                    lines.append(blow_line(name, spacing, rows, world)
                                 + f"; the fist at most {fist_speed(rows, name, starts):.1f} m/s")
        print("\n".join(lines), flush=True)
        report += lines
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "blows.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"-> {args.out / 'blows.txt'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", type=Path, nargs="+")
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--out", type=Path, default=Path("output/mujoco/replay_ai"))
    parser.add_argument("--spacings", default="0.52,0.58,0.64")
    parser.add_argument("--plays", type=int, default=0, help="stretches of the pair's practice to play too")
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--jobs", type=int, default=6, help="engine runs at once")
    parser.add_argument("--blows", action="store_true",
                        help="instead: each AI's punches thrown at the other standing still from --spacings, and the "
                             "same actions in both worlds, to see whether the same punch lands as fast in the engine")
    args = parser.parse_args()
    spacings = [float(v) for v in args.spacings.split(",") if v.strip()]
    if args.blows:
        blows(args, spacings)
        return
    binary = test_binary()
    player = PairPlayer(args.folder)
    report = []
    for policy in args.policies:
        label = f"{policy.parent.name}_{policy.stem}"
        out = args.out / label
        out.mkdir(parents=True, exist_ok=True)
        act = load_act(policy, args.folder)
        stretches = []  # (name, actions, key action or None, hand, outcome)
        for name, key in (("jab", JAB_KEY), ("cross", CROSS_KEY)):
            for spacing in spacings:
                full, at, outcome = throw_actions(act, args.folder, spacing, key)
                stretches.append((f"{name}_{spacing:.2f}", full, at, "lead" if name == "jab" else "rear", outcome))
        for name, key in (("step_in", IN_KEY), ("step_out", OUT_KEY)):
            full, outcome = step_actions(act, args.folder, key)
            stretches.append((name, full, None, None, outcome))
        for k in range(args.plays):
            full, at, outcome = play_actions(act, args.folder, 1000 + k, args.seconds)
            stretches.append((f"play{k}", full, at, None, outcome))

        def run(item):
            name, full = item[0], item[1]
            return engine_play(binary, full, (out / f"{name}.csv").resolve(), (out / f"{name}_engine.csv").resolve())

        with ThreadPoolExecutor(args.jobs) as pool:
            engines = list(pool.map(run, stretches))
        lines = [f"{label} ({policy}):"]
        gaps, punch_gaps, worst = [], [], np.zeros(16)
        for (name, full, at, hand, outcome), e in zip(stretches, engines):
            c = player.play(full)
            np.savetxt(out / f"{name}_copy.csv", c, delimiter=",", fmt="%.6f", header=",".join(COLUMNS), comments="")
            n = min(len(e), len(c))
            g = gap_score(e[:n], c[:n])
            gaps.append(g)
            line = f"   {name:10s} gap {g:5.2f}"
            if at is not None:
                start = at / 30.0
                pg = window_gap(e, c, start, PUNCH_WINDOW)
                punch_gaps.append(pg)
                jg = joint_gaps(e, c, start, PUNCH_WINDOW)
                worst += jg
                top = np.argsort(-jg)[:3]
                line += f", punch {pg:5.2f} ({', '.join(f'{HINGES[j]} {jg[j]:.2f}' for j in top)})"
                if hand is not None:
                    er, eh, et = farthest(e, hand, start, PUNCH_WINDOW)
                    cr, ch, ct = farthest(c, hand, start, PUNCH_WINDOW)
                    line += (f"; fist at its farthest: engine {100 * er:.0f} cm out, {100 * eh:.0f} high at {1000 * (et - start):.0f} ms, "
                             f"copy {100 * cr:.0f} out, {100 * ch:.0f} high at {1000 * (ct - start):.0f} ms")
            if name.startswith("step"):
                t = e[:, COL["time"]]
                for label, rows in (("engine", e), ("copy", c)):
                    tt = rows[:, COL["time"]]
                    x = rows[:, COL["hips_x"]]
                    line += f"; {label} hips {(x[tt <= 2.4][-1] - x[tt <= 1.0][-1]) * 1.75 / 1.4:+.2f} m/s"
            line += f"; falls engine {int(e[:, COL['down']].max())}, copy {int(c[:, COL['down']].max())}; in the pair: {outcome}"
            lines.append(line)
        lines.append(f"   mean gap {np.mean(gaps):.2f}, over the punches {np.nanmean(punch_gaps):.2f}; joints that part most in punches: "
                     + ", ".join(f"{HINGES[j]} {worst[j] / max(len(punch_gaps), 1):.2f}" for j in np.argsort(-worst)[:5]))
        print("\n".join(lines), flush=True)
        report += lines
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
