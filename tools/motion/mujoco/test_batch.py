"""Checks that the gym's fast path, `batch_env.PracticeBatch`, practises
exactly as `fighter_env.Practice` does: the same copies (same seeds), the
same actions, and every number each step gives (what each copy sees, its
pay, falls, tries run out, what it saw as a try ended, the info rows) must
be equal bit for bit; and times the two on one core.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\test_batch.py [--copies 8] [--steps 1500] [--no-vary] [--no-punches]

Its actions hold the stance with noise, some copies more than others, and
now and then throw the arm of a punch key forward hard and turn the trunk,
so that tries fall, run out, punch, land on the head or the guard and come
back. Prints what the run went through, and
the first difference if there is one (exit 1). `pool.Pool` runs `check` for
a moment before it trusts the fast path.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fighter_env as fe  # noqa: E402
from batch_env import INFO_NAMES, PracticeBatch, PracticeList  # noqa: E402

FIELDS = ("obs", "pay", "fell", "out", "final", "infos")


def stance_action(folder: Path) -> np.ndarray:
    import json

    meta = json.loads((Path(folder) / "fighter_meta.json").read_text(encoding="utf-8"))
    ranges = np.array(meta["turn_ranges"])
    return (2.0 * (0.0 - ranges[:, 0]) / (ranges[:, 1] - ranges[:, 0]) - 1.0).astype(np.float32)


class Actions:
    """Practice-like actions for `copies` copies, from what each sees."""

    def __init__(self, folder: Path, copies: int, seed: int):
        self.rng = np.random.default_rng(seed)
        self.stance = np.arctanh(np.clip(stance_action(folder), -0.97, 0.97))
        # Some copies hold still, some move a lot.
        self.noise = np.linspace(0.05, 0.6, copies)[:, None]
        self.held = np.zeros((copies, fe.JOINTS))
        self.trunk = np.zeros((copies, 2))

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        n = obs.shape[0]
        u = self.stance + self.noise * self.rng.standard_normal((n, fe.JOINTS))
        # A punch key's arm thrown hard one way for the whole punch.
        for hand, key in enumerate((fe.MOVE + 3, fe.MOVE + 4)):
            arm = fe.ARM_PLACES[hand]
            punching = obs[:, key] > 0.5
            fresh = punching & (obs[:, fe.AGE] < 0.2)
            self.held[np.ix_(fresh, arm)] = self.rng.uniform(-2.5, 2.5, (int(fresh.sum()), len(arm)))
            u[np.ix_(punching, arm)] = self.held[np.ix_(punching, arm)]
        a = np.zeros((n, fe.ACT), dtype=np.float32)
        a[:, : fe.JOINTS] = np.tanh(u)
        # The trunk's two (the hips' and the chest's turn), held a while.
        change = (self.rng.random(n) < 0.1) & (self.noise[:, 0] > 0.3)
        self.trunk[change] = self.rng.uniform(-1.0, 1.0, (int(change.sum()), 2))
        a[:, 18:20] = self.trunk
        return a


def check(folder: Path, seeds, vary: bool = True, punches: bool = True, steps: int = 200, info=INFO_NAMES,
          quiet: bool = True, group: int = 0):
    """Steps a `PracticeList` and a `PracticeBatch` of the same copies side
    by side; returns (equal, what differed or what was gone through, the
    two's seconds)."""
    ref = PracticeList(folder, seeds, vary, punches, info)
    fast = PracticeBatch(folder, seeds, vary, punches, info, group)
    act = Actions(folder, len(seeds), 12345)
    obs_ref, obs_fast = ref.reset(), fast.reset()
    if not np.array_equal(obs_ref, obs_fast):
        return False, "what the copies saw as they began differs", (0.0, 0.0)
    names = list(info)
    went = {"falls": 0, "tries run out": 0, "punch keys": 0, "landed": 0, "into the guard": 0, "proper pays": 0,
            "shaping paid": 0}
    seconds = [0.0, 0.0]
    for t in range(steps):
        actions = act(obs_ref)
        began = time.perf_counter()
        got_ref = ref.step(actions)
        seconds[0] += time.perf_counter() - began
        began = time.perf_counter()
        got_fast = fast.step(actions)
        seconds[1] += time.perf_counter() - began
        for field, a, b in zip(FIELDS, got_ref, got_fast):
            if not np.array_equal(a, b):
                bad = np.argwhere(a != b)[0]
                where = f"copy {bad[0]}" + (f", {names[bad[1]] if field == 'infos' else bad[1]}" if len(bad) > 1 else "")
                return False, (f"step {t}: {field} differs at {where}: Practice {a[tuple(bad)]!r}, "
                               f"PracticeBatch {b[tuple(bad)]!r}"), tuple(seconds)
        obs_ref = got_ref[0]
        _, _, fell, out, _, infos = got_ref
        went["falls"] += int(fell.sum())
        went["tries run out"] += int((out & ~fell).sum())
        column = {name: infos[:, i] for i, name in enumerate(names)}
        if "punched" in column:
            went["punch keys"] += int(column["punched"].sum())
        if "landed" in column:
            went["landed"] += int(column["landed"].sum())
        if "guard_hit" in column:
            went["into the guard"] += int(column["guard_hit"].sum())
        if "proper" in column:
            went["proper pays"] += int((column["proper"] != 0).sum())
        if "shaping" in column:
            went["shaping paid"] += int((column["shaping"] != 0).sum())
        if not quiet and (t + 1) % 250 == 0:
            print(f"  {t + 1} steps equal", flush=True)
    return True, ", ".join(f"{v} {k}" for k, v in went.items()), tuple(seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--copies", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-vary", action="store_true")
    parser.add_argument("--no-punches", action="store_true")
    parser.add_argument("--group", type=int, default=0, help="copies at a time through their physics steps (0: all)")
    args = parser.parse_args()
    seeds = [args.seed * 1000 + k for k in range(args.copies)]
    ok, said, (s_ref, s_fast) = check(args.folder, seeds, not args.no_vary, not args.no_punches, args.steps,
                                      list(INFO_NAMES), quiet=False, group=args.group)
    samples = args.copies * args.steps
    if not ok:
        print(f"DIFFERENT: {said}")
        sys.exit(1)
    print(f"Equal bit for bit over {args.steps} steps of {args.copies} copies ({said}).")
    print(f"One core: Practice {s_ref / samples * 1e6:.0f} us a sample, PracticeBatch {s_fast / samples * 1e6:.0f} "
          f"({s_ref / s_fast:.1f} times as fast).")


if __name__ == "__main__":
    main()
