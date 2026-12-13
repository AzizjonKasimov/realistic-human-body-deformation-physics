"""Tunes the MuJoCo copy's settings so that it moves as the engine's
fighter does: the system identification robot makers run on their
simulators before training in them (the user's decision of 2026-12-13 made
MuJoCo the movement AI's main training place, its gaps to be fixed in the
copy). It searches the settings named (`replay.SETTINGS`: joint armature,
the muscles' lag, stiffness, the floor's give, the soles' grip, strength)
with CMA-ES (pycma), as Hansen's method is used to fit armature, damping and
friction to recorded runs, on the engine's runs of `replay.py`'s scripts,
keeping some scripts out of the fit to check it on.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\replay.py              (the engine's runs, once)
    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\fit_copy.py --fit armature_trunk,armature_arms,armature_legs [--evals 400]

Its score is `replay.gap_score` (centimetres and hundredths of a radian,
root mean square over a script's first 1.5 s), the mean over the fitted
scripts; it prints the best settings with each script's score as the copy
is now and with them, and writes them to `--out` (`fit.json`). It changes
nothing in the copy itself: the settings found go into `build_model.py` and
`fighter_env.py` by hand, with what they were fitted on. Read-only apart
from `--out`.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FIT_SCRIPTS = "stand,jab,elbow,hip,squat,lean,wave"
CHECK_SCRIPTS = "cross,rearhip,ankles"

_PLAYER = None
_RUNS = None


def _start(folder: str, replays: str, names: list[str]) -> None:
    global _PLAYER, _RUNS
    from replay import COLUMNS, CopyPlayer

    _PLAYER = CopyPlayer(Path(folder))
    _RUNS = []
    for name in names:
        full = np.loadtxt(Path(replays) / f"{name}.csv", delimiter=",", ndmin=2)
        engine = np.loadtxt(Path(replays) / f"{name}_engine.csv", delimiter=",", skiprows=1, ndmin=2)
        if engine.shape[1] != len(COLUMNS):
            raise SystemExit(f"{name}: the engine's run is from an older replay; run replay.py again")
        _RUNS.append((name, full, engine))


def _scores(settings: dict) -> list[float]:
    from replay import gap_score

    out = []
    for _, full, engine in _RUNS:
        try:
            copy = _PLAYER.play(full, settings)
            score = gap_score(engine, copy)
        except Exception:  # a setting MuJoCo cannot play counts as far off
            score = 1e3
        out.append(score if math.isfinite(score) else 1e3)
    return out


def to_settings(x: np.ndarray, names: list[str]) -> dict:
    """Settings from CMA-ES's coordinates (each 0 to 1 between its least
    and most)."""
    from replay import SETTINGS

    settings = {}
    for value, name in zip(np.clip(x, 0.0, 1.0), names):
        _, low, high, log = SETTINGS[name]
        settings[name] = float(math.exp(math.log(low) + value * (math.log(high) - math.log(low)))) if log \
            else float(low + value * (high - low))
    return settings


def to_coordinates(settings: dict, names: list[str]) -> np.ndarray:
    from replay import SETTINGS

    x = []
    for name in names:
        _, low, high, log = SETTINGS[name]
        value = min(max(settings[name], low), high)
        x.append((math.log(value) - math.log(low)) / (math.log(high) - math.log(low)) if log else (value - low) / (high - low))
    return np.array(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", required=True, help="the settings to tune, comma-separated (replay.SETTINGS)")
    parser.add_argument("--start", default=None, help="settings to start from and keep, as name=value,...")
    parser.add_argument("--scripts", default=FIT_SCRIPTS)
    parser.add_argument("--check", default=CHECK_SCRIPTS)
    parser.add_argument("--evals", type=int, default=400)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--replays", type=Path, default=Path("output/mujoco/replay"))
    parser.add_argument("--out", type=Path, default=Path("output/mujoco/fit"))
    args = parser.parse_args()
    import cma
    from replay import SETTINGS, parse_settings

    names = [n.strip() for n in args.fit.split(",") if n.strip()]
    for name in names:
        if name not in SETTINGS:
            raise SystemExit(f"no setting {name}; there are {', '.join(SETTINGS)}")
    kept = parse_settings(args.start)
    fit_names, check_names = args.scripts.split(","), args.check.split(",")
    now = {name: kept.get(name, SETTINGS[name][0]) for name in names}
    # Armature 0 is the copy as it is; the search starts it at its least.
    start = {name: max(value, SETTINGS[name][1]) for name, value in now.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, _start, (str(args.folder), str(args.replays), fit_names)) as pool, \
            ctx.Pool(2, _start, (str(args.folder), str(args.replays), check_names)) as checker:
        before_fit = pool.apply(_scores, ({**kept, **now},))
        before_check = checker.apply(_scores, ({**kept, **now},))
        print(f"as it is: fitted scripts {np.mean(before_fit):.2f} ({', '.join(f'{n} {s:.2f}' for n, s in zip(fit_names, before_fit))}); "
              f"kept out {np.mean(before_check):.2f}", flush=True)
        es = cma.CMAEvolutionStrategy(to_coordinates(start, names), 0.25,
                                      {"bounds": [0.0, 1.0], "popsize": max(2 * args.workers, 4 + int(3 * math.log(len(names)))),
                                       "seed": args.seed, "verbose": -9})
        best, best_score, used, began = None, float("inf"), 0, time.time()
        while used < args.evals and not es.stop():
            xs = es.ask()
            tries = [{**kept, **to_settings(x, names)} for x in xs]
            scores = [float(np.mean(s)) for s in pool.map(_scores, tries)]
            es.tell(xs, scores)
            used += len(xs)
            k = int(np.argmin(scores))
            if scores[k] < best_score:
                best, best_score = tries[k], scores[k]
            print(f"{used:4d} tries, {time.time() - began:5.0f} s: best {best_score:.2f} with "
                  + ", ".join(f"{n} {best[n]:.4g}" for n in names), flush=True)
        after_fit = pool.apply(_scores, (best,))
        after_check = checker.apply(_scores, (best,))
    print(f"fitted scripts: {np.mean(before_fit):.2f} -> {np.mean(after_fit):.2f} "
          f"({', '.join(f'{n} {a:.2f}->{b:.2f}' for n, a, b in zip(fit_names, before_fit, after_fit))})")
    print(f"kept out: {np.mean(before_check):.2f} -> {np.mean(after_check):.2f} "
          f"({', '.join(f'{n} {a:.2f}->{b:.2f}' for n, a, b in zip(check_names, before_check, after_check))})")
    print("best: " + ",".join(f"{n}={best[n]:.5g}" for n in best))
    record = {"fit": names, "settings": best, "scripts": fit_names, "check": check_names,
              "before": dict(zip(fit_names + check_names, before_fit + before_check)),
              "after": dict(zip(fit_names + check_names, after_fit + after_check))}
    (args.out / "fit.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"-> {args.out / 'fit.json'}")


if __name__ == "__main__":
    main()
