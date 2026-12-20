"""Makes one AI of two: the one that fights on its feet and the teacher that gets
up off the floor (`riser.py`).

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\merge_riser.py RUN\\riser.pt --out RUN2
        [--minutes 3] [--start-down 0.5] [--init POLICY]

The user's wish is one AI for everything (2026-12-04, and again on 2026-12-20: "why
don't you just start from teaching 1 AI only"); learned by that one network from
nothing, getting up went nowhere (`ppo.py`'s runs rise1 to rise3). So the one AI
learns it by copying: it begins as the fighter, is told when it is down on the
floor (`ppo.TOLD`), and in the practice fights of both (`pair_env.RISES`) is taught,
moment by moment, to do what the fighter does on its feet and what the teacher
does on the floor, half the fights played by the two it copies and half by
itself, so that it also learns what to do where its own mistakes take it
(DAgger: Ross, Gordon and Bagnell 2011; robots' many skills are put into one
policy so, AHC, X-Loco). How far off counts by the trial noise the fighter
practised with: an error of that size is one its balance stood up to.

Writes `RUN2\\policy.pt`, an AI like any other (`ppo.py --init` with `--rises`,
`export_to_engine.py`), and prints how near it came. `rising.py` and `leaning.py`
then say whether it gets up and stands as the two did.
"""

from __future__ import annotations

import argparse
import math
import shlex
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fighter_env as fe  # noqa: E402
import pair_env as pe  # noqa: E402
from ppo import MASKED, NORM_EPS, OBS, OUTS, TOLD, Actor, Normaliser, Player, engine_action, is_down, save  # noqa: E402

# A teacher's answer past this (before the tanh) is as good as it: an aim at the
# end of its range.
FARTHEST = 2.5
# The size of error that counts as one, down on the floor, as the fighter's trial
# noise does on its feet.
DOWN_ERROR = 0.2


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("riser", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=3.0)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--updates", type=int, default=16, help="learning updates an action of every fighter")
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--memory", type=int, default=1_000_000)
    parser.add_argument("--start-down", type=float, default=0.5)
    parser.add_argument("--noise", type=float, default=0.05, help="noise the fights are played with, for variety")
    parser.add_argument("--init", type=Path, help="go on from an AI merged before")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "command.txt").write_text(shlex.join(["python"] + sys.argv) + "\n", encoding="utf-8")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    saved = torch.load(args.riser, map_location="cpu", weights_only=False)
    both = Player(saved).to(device)
    fighter = saved["fighter"]
    one, norm = Actor(torch.zeros(OUTS).numpy()).to(device), Normaliser(OBS, [i for i in MASKED if i != TOLD[0]]).to(device)
    if args.init:
        begun = torch.load(args.init, map_location="cpu", weights_only=False)
        one.load_state_dict(begun["actor"])
        norm.load_state_dict(begun["norm"])
    else:
        # The fighter as it is, what tells it that it is down read as it comes and moving
        # nothing yet.
        one.load_state_dict(both.actor.state_dict())
        kept = norm.mask.clone()
        norm.load_state_dict(both.norm.state_dict())
        norm.mask.copy_(kept)
        with torch.no_grad():
            norm.mean[TOLD[0]], norm.var[TOLD[0]] = 0.0, 1.0 - NORM_EPS
            one.body[0].weight[:, TOLD] = 0.0
    spread = torch.where(torch.arange(2, device=device)[:, None] == 1, torch.full((OUTS,), DOWN_ERROR, device=device),
                         both.actor.log_std.detach().exp())

    fe.MUSCLE_TIME_DEFAULT, fe.MUSCLE_TIMES = 0.015, (0.004, 0.03)
    pe.RISES, pe.START_DOWN = True, args.start_down
    from pair_gpu import PairGpu

    copies = PairGpu(Path(saved["model_folder"]), args.worlds, args.seed, vary=True, pay="hard")
    W, n = args.worlds, 2 * args.worlds
    seen, told = torch.zeros((args.memory, OBS), device=device), torch.zeros((args.memory, OUTS), device=device)
    filled, at = 0, 0
    learned = [p for name, p in one.named_parameters() if name != "log_std"]
    opt = torch.optim.Adam(learned, lr=1e-3, eps=1e-8)
    obs = copies.reset()
    # The first half of the worlds' fighters moved by the two it copies, the rest by itself.
    by_both = (torch.arange(n, device=device) < n // 2)[:, None]
    began, said = time.perf_counter(), 0.5
    falls, minutes_up = torch.zeros(2, device=device), torch.zeros(2, device=device)
    while (gone := (time.perf_counter() - began) / 60.0) < args.minutes:
        with torch.no_grad():
            theirs = both(obs).clamp(-FARTHEST, FARTHEST)
            mine = one(norm(obs))
            where = (torch.arange(n, device=device) + at) % args.memory
            seen[where], told[where] = obs, theirs
            at, filled = (at + n) % args.memory, min(filled + n, args.memory)
            u = torch.where(by_both, theirs, mine) + args.noise * torch.randn_like(mine)
            up = ~is_down(obs)[:, 0]
            obs, _pay, fell, _out, _final, _info = copies.step(engine_action(torch.tanh(u)))
            for k, who in enumerate((by_both[:, 0], ~by_both[:, 0])):
                falls[k] += (fell & who).sum()
                minutes_up[k] += (up & who).sum() / 1800.0
        for group in opt.param_groups:
            group["lr"] = 1e-3 * (0.5 + 0.5 * math.cos(math.pi * gone / args.minutes)) + 1e-5
        for _ in range(args.updates):
            idx = (torch.rand(args.batch, device=device) * filled).long()
            x, target = seen[idx], told[idx]
            down = is_down(x)[:, 0]
            off = (((one(norm(x)) - target) / spread[down.long()]) ** 2).mean(1)
            # Each of the two kinds of moment weighs as much as the other.
            loss = sum((off * group).sum() / group.sum().clamp(min=1.0) for group in (down.float(), (~down).float()))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(learned, 1.0)
            opt.step()
        if gone >= said:
            said += 0.5
            with torch.no_grad():
                idx = (torch.rand(100_000, device=device) * filled).long()
                x = seen[idx]
                down = is_down(x)[:, 0]
                off = (one(norm(x)) - told[idx]).abs()
                share = ((off / spread[down.long()]) ** 2).mean(1).sqrt()
            f, m = falls.cpu().numpy(), minutes_up.cpu().numpy()
            falls.zero_()
            minutes_up.zero_()
            print(f"{gone:4.1f} min, {filled:,} moments kept: off by {float(share[~down].mean()):.2f} of the trial noise on its "
                  f"feet ({float(off[~down].mean()):.3f} before the tanh) and {float(off[down].mean()):.3f} down; falls a "
                  f"fighter-minute up: {f[1] / max(m[1], 1e-9):.2f} by itself, {f[0] / max(m[0], 1e-9):.2f} by the two", flush=True)
    path = args.out / "policy.pt"
    save(path, one, norm, Path(saved["model_folder"]), 0, args.minutes, None, torch.full((OUTS,), math.log(0.15)))
    if "critic" in fighter:
        # The fighter's value, for `ppo.py --keep-critic` to go on from.
        made = torch.load(path, map_location="cpu", weights_only=False)
        torch.save({**made, "critic": fighter["critic"]}, path)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
