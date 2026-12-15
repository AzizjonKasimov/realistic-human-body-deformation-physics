"""Checks that the pairs' fast path, `pair_batch.PairBatch`, practises exactly
as `pair_env.PairPractice` does (through `pair_env.PairList`): the same worlds
(same seeds), the same actions, and every number each step gives (what each
fighter sees, its pay, falls, tries run out, what it saw as a try ended, the
info rows) must be equal bit for bit; and times the two on one core.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\test_pair_batch.py --folder output\\mujoco_firm [--worlds 6] [--steps 1500] [--pay damage|rock|speed] [--no-vary] [--group 0] [--policy RUN\\policy.pt]

Its actions are `test_batch.Actions` (the stance with noise, a punch key's arm
thrown hard), or with `--policy` an AI's own (`ppo.py`'s actor, its trial
noise and the held arm noise left out), whose punches land on heads, pass
their blows on and are paid by the damage they do, as practice has them.
Prints what the run went through (falls, tries run out, punch keys, landings,
knockouts, the heads' turning) and the first difference if there is one
(exit 1). `pool.Pool` runs `check` for a moment before it trusts the fast path.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair_env as pe  # noqa: E402
from pair_batch import PairBatch  # noqa: E402
from test_batch import Actions  # noqa: E402

FIELDS = ("obs", "pay", "fell", "out", "final", "infos")


class PolicyActions:
    """An AI's own actions (the mean of `ppo.py`'s actor, on the CPU), with a
    little noise so that the two fighters' tries differ."""

    def __init__(self, path: Path, rows: int, seed: int, noise: float = 0.1):
        import torch

        import ppo

        saved = torch.load(path, map_location="cpu", weights_only=False)
        self.actor = ppo.Actor(np.zeros(ppo.OUTS, dtype=np.float32))
        ppo.load_actor(self.actor, saved["actor"])
        self.norm = ppo.Normaliser(ppo.OBS)
        self.norm.load_state_dict(saved["norm"])
        self.torch, self.ppo = torch, ppo
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        torch.set_num_threads(1)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            mean = self.actor(self.norm(torch.as_tensor(obs))).numpy()
        u = mean + self.noise * self.rng.standard_normal(mean.shape)
        a = self.ppo.engine_action(torch.as_tensor(np.tanh(u), dtype=torch.float32)).numpy()
        return a.astype(np.float32)


def check(folder: Path, seeds, vary: bool = True, steps: int = 200, info=pe.INFO_NAMES, pay: str = "damage",
          quiet: bool = True, group: int = 0, policy: Path | None = None):
    """Steps a `PairList` and a `PairBatch` of the same worlds side by side;
    returns (equal, what differed or what was gone through, the two's
    seconds)."""
    ref = pe.PairList(folder, seeds, vary, True, info, pay)
    fast = PairBatch(folder, seeds, vary, True, info, pay, group)
    act = PolicyActions(policy, len(seeds), 12345) if policy else Actions(folder, len(seeds), 12345)
    obs_ref, obs_fast = ref.reset(), fast.reset()
    if not np.array_equal(obs_ref, obs_fast):
        return False, "what the fighters saw as they began differs", (0.0, 0.0)
    names = list(info)
    went = {"falls": 0, "tries run out": 0, "punch keys": 0, "landed": 0, "knockouts": 0}
    turns = []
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
            if a.shape != b.shape or a.dtype != b.dtype:
                return False, f"step {t}: {field} is {b.dtype}{b.shape}, not {a.dtype}{a.shape}", tuple(seconds)
            if not np.array_equal(a, b, equal_nan=True):
                bad = np.argwhere(~((a == b) | (np.isnan(a) & np.isnan(b)) if a.dtype.kind == "f" else a == b))[0]
                where = f"row {bad[0]}" + (f", {names[bad[1]] if field == 'infos' else bad[1]}" if len(bad) > 1 else "")
                return False, (f"step {t}: {field} differs at {where}: PairPractice {a[tuple(bad)]!r}, "
                               f"PairBatch {b[tuple(bad)]!r}"), tuple(seconds)
        obs_ref = got_ref[0]
        _, _, fell, out, _, infos = got_ref
        went["falls"] += int(fell.sum())
        went["tries run out"] += int((out & ~fell).sum())
        column = {name: infos[:, i] for i, name in enumerate(names)}
        if "punched" in column:
            went["punch keys"] += int(column["punched"].sum())
        if "landed" in column:
            went["landed"] += int(column["landed"].sum())
            if "head_turn" in column:
                landed = column["head_turn"][column["landed"] > 0]
                turns += landed.tolist()
                went["knockouts"] += int(np.sum(landed >= pe.KNOCKOUT_TURN))
        if not quiet and (t + 1) % 250 == 0:
            print(f"  {t + 1} steps equal", flush=True)
    said = ", ".join(f"{v} {k}" for k, v in went.items())
    if turns:
        said += f", heads turned {np.mean(turns):.1f} rad/s a landing (most {np.max(turns):.1f})"
    return True, said, tuple(seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--worlds", type=int, default=6)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pay", choices=pe.PAYS, default="damage")
    parser.add_argument("--no-vary", action="store_true")
    parser.add_argument("--group", type=int, default=0, help="worlds at a time through their physics steps (0: all)")
    parser.add_argument("--policy", type=Path, help="the actions of this AI (a ppo.py policy.pt), so that punches land")
    args = parser.parse_args()
    seeds = [args.seed * 1000 + k for k in range(2 * args.worlds)]
    ok, said, (s_ref, s_fast) = check(args.folder, seeds, not args.no_vary, args.steps, list(pe.INFO_NAMES), args.pay,
                                      quiet=False, group=args.group, policy=args.policy)
    samples = 2 * args.worlds * args.steps
    if not ok:
        print(f"DIFFERENT: {said}")
        sys.exit(1)
    print(f"Equal bit for bit over {args.steps} steps of {args.worlds} worlds ({said}).")
    print(f"One core: PairPractice {s_ref / samples * 1e6:.0f} us a sample, PairBatch {s_fast / samples * 1e6:.0f} "
          f"({s_ref / s_fast:.1f} times as fast).")


if __name__ == "__main__":
    main()
