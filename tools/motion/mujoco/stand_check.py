"""Does an AI that stands in the MuJoCo copy stand in the engine on the same
moves? Its own moves standing with no key, closed loop in the copy's pair
(the other 0.9 body heights off), are played again with nothing correcting
them on the copy's fighter and on the engine's left fighter (`print_replay`:
settled a second, then handed over as the fight's AIs are), and the two are
set side by side every tenth of a second: the chest's and pelvis's leans,
the trunk's turn, the hips' height, the joints that part most, and when each
falls.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\stand_check.py RUN\\policy.pt --folder COPY --ais RUN\\engine\\ais [--seconds 3]

`--ais` names the run's exported AIs, whose `settings.txt` builds the
engine's fighter on the body the AI learned on (`RP_AIS`). Built on
2026-12-18: the AIs practised past long17 fell in the engine within two
seconds of being handed their fighter, with no key pressed, after twisting
the chest toward the viewer and leaning back, where the copy's stood. If
the engine's fighter falls on the copy's own moves too, the engine carries
the same moves out differently; if it stands, the AI chose other moves in
the engine. Writes `OUT/stand.csv`, `OUT/stand_engine.csv` and
`OUT/stand_copy.csv`. Read-only for the AIs.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay import COL, HINGES, REPO  # noqa: E402
from replay_ai import FAR, PairPlayer, load_act, reset_at, test_binary  # noqa: E402
from pair_env import PairPractice  # noqa: E402


def slowed(p: PairPractice, armature: dict[int, float], sole_time: float | None = None) -> PairPractice:
    """`p` with the joints `armature` names given that much turning mass
    (kg m^2) on top of their own, on both fighters, as robot makers fit a
    motor's: a joint that answers its aim slower, to try whether the
    engine's slower joints alone would fell the copy's fighter; and with
    `sole_time`, every sole's contact that soft (MuJoCo's contact time, s:
    the copy's 0.01 hard, 0.02 MuJoCo's default, which let the soles sink 15
    to 24 mm), as the engine's foot rests on pads of flesh."""
    for s in p.sides:
        for joint, extra in armature.items():
            p.model.dof_armature[s.f.vadr[joint]] += extra
        if sole_time is not None:
            p.model.geom_solref[s.soles, 0] = sole_time
    return p


def stand_actions(act, folder: Path, seconds: float, armature: dict[int, float] | None = None,
                  sole_time: float | None = None) -> tuple[np.ndarray, str]:
    """The first fighter's actions standing with no key in the copy's pair,
    closed loop, the other moved by the same AI, both 0.9 body heights apart."""
    p = slowed(PairPractice(folder, 0, vary=False), armature or {}, sole_time)
    obs = reset_at(p, FAR)
    rows, outcome = [], "stood"
    for k in range(int(round(seconds * 30))):
        a = act(obs)
        rows.append(a[0].copy())
        obs, _pay, fell, _out, _info = p.step(a)
        if fell[0]:
            outcome = f"fell after {(k + 1) / 30:.2f} s"
            break
    return np.array(rows), outcome


def engine_play(binary: Path, full: np.ndarray, out: Path, ais: Path) -> np.ndarray:
    csv = out / "stand.csv"
    np.savetxt(csv, full, delimiter=",", fmt="%.6f")
    env = {**os.environ, "RP_REPLAY_ACTIONS": str(csv.resolve()), "RP_REPLAY_OUT": str((out / "stand_engine.csv").resolve()),
           "RP_SPACING": f"{FAR}", "RP_AIS": str(ais.resolve())}
    done = subprocess.run([str(binary), "--ignored", "--nocapture", "--exact",
                           "simulation::ai_fighters::tests::replay::print_replay"],
                          cwd=REPO, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(done.stdout[-2000:] + done.stderr[-2000:])
    return np.loadtxt(out / "stand_engine.csv", delimiter=",", skiprows=1, ndmin=2)


def first_down(rows: np.ndarray) -> str:
    down = np.flatnonzero(rows[:, COL["down"]] > 0.5)
    return f"down at {rows[down[0], COL['time']]:.2f} s" if len(down) else "up throughout"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policy", type=Path)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--ais", type=Path, required=True, help="the run's exported ais folder (its settings.txt)")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--out", type=Path, default=Path("output/transfer/stand_check"))
    p.add_argument("--armature", default="",
                   help="only stand in the copy, closed loop, with these joints slowed: 9,15=0.02 adds 0.02 kg m^2 "
                        "of turning mass to both ankles (several values: 9,15=0,0.01,0.02); with `--hold`, also how "
                        "soon each joint gets two thirds of the way to an aim, as hold_check.py measures it")
    p.add_argument("--hold", action="store_true")
    p.add_argument("--sole-times", default="",
                   help="only stand in the copy, closed loop, with every sole's contact this soft (s), "
                        "several separated by commas: 0.01,0.02,0.03")
    args = p.parse_args()
    out = args.out / args.policy.parent.name
    out.mkdir(parents=True, exist_ok=True)
    act = load_act(args.policy, args.folder)
    if args.sole_times:
        probe = PairPractice(args.folder, 0, vary=False)
        print(f"  the copy's soles' contact time as built: {probe.model.geom_solref[probe.sides[0].soles, 0]}")
        for sole_time in (float(v) for v in args.sole_times.split(",")):
            full, outcome = stand_actions(act, args.folder, args.seconds, None, sole_time)
            line = f"  the copy's soles at a {sole_time:.3f} s contact: standing, closed loop, {outcome}"
            if args.hold:
                from hold_check import HALF_AS_FAR, hold_actions, settle

                player = PairPlayer(args.folder)
                slowed(player.p, {}, sole_time)
                times = []
                for j in (7, 9):
                    by = 0.15
                    settled, _past, when = settle(player.play(hold_actions(args.folder, j, by)), j, by)
                    times.append(f"{HINGES[j]} {by:+.2f}: {settled:+.3f} in {when:.0f} ms")
                line += "; aims held: " + ", ".join(times)
            print(line, flush=True)
        return
    if args.armature:
        joints_text, values_text = args.armature.split("=")
        joints = [int(j) for j in joints_text.split(",")]
        for value in (float(v) for v in values_text.split(",")):
            armature = {j: value for j in joints}
            full, outcome = stand_actions(act, args.folder, args.seconds, armature)
            line = f"  the copy's joints {joints} with {value:.3f} kg m^2 more: standing, closed loop, {outcome}"
            if args.hold:
                from hold_check import HALF_AS_FAR, hold_actions, settle

                times = []
                player = PairPlayer(args.folder)
                slowed(player.p, armature)
                for j in joints:
                    for sign in (1.0, -1.0):
                        by = sign * (0.15 if j in HALF_AS_FAR else 0.3)
                        _settled, _past, when = settle(player.play(hold_actions(args.folder, j, by)), j, by)
                        times.append(f"{HINGES[j]} {by:+.2f} {when:.0f} ms")
                line += "; two thirds of the way: " + ", ".join(times)
            print(line, flush=True)
        return
    full, outcome = stand_actions(act, args.folder, args.seconds)
    print(f"{args.policy}: standing with no key in the copy, closed loop: {outcome} ({len(full)} actions)")
    copy = PairPlayer(args.folder).play(full)
    np.savetxt(out / "stand_copy.csv", copy, delimiter=",", fmt="%.6f")
    engine = engine_play(test_binary(), full, out, args.ais)
    print(f"  the same actions open loop: the copy {first_down(copy)}, the engine {first_down(engine)}")
    print("  time   chest lean (copy/engine)  pelvis lean   hips height (m)   trunk turn 0, 1 (copy/engine)")
    n = min(len(copy), len(engine))
    for i in range(5, n, 6):
        c, e = copy[i], engine[i]
        print(f"  {e[COL['time']]:4.2f}   {c[COL['chest_lean']]:+.2f} / {e[COL['chest_lean']]:+.2f}"
              f"            {c[COL['pelvis_lean']]:+.2f} / {e[COL['pelvis_lean']]:+.2f}"
              f"   {c[COL['hips_y']] * 1.75:.3f} / {e[COL['hips_y']] * 1.75:.3f}"
              f"   {c[COL['trunk0']]:+.3f} {c[COL['trunk1']]:+.3f} / {e[COL['trunk0']]:+.3f} {e[COL['trunk1']]:+.3f}")
    a, b = COL["turn0"], COL["turn0"] + 16
    for start, length in ((0.0, 0.5), (0.5, 0.5), (1.0, 1.0)):
        t = engine[:n, COL["time"]]
        w = np.flatnonzero((t > start) & (t <= start + length))
        if len(w) == 0:
            continue
        gaps = np.sqrt(np.mean((engine[w, a:b] - copy[w, a:b]) ** 2, axis=0))
        worst = np.argsort(-gaps)[:4]
        print(f"  {start:.1f} to {start + length:.1f} s, the joints that part most (rad): "
              + ", ".join(f"{HINGES[j]} {gaps[j]:.2f}" for j in worst))


if __name__ == "__main__":
    main()
