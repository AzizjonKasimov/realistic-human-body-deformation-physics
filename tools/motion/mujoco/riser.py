"""Teaches getting up off the floor, from nothing, in minutes: fighters laid
down in the copy on the GPU (`pair_env.RISES`) and moved by an AI that learns
off-policy (XQC, `tools/motion/xqc.py`), from every moment again and again.

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\riser.py --out RUN --fighter FIGHTER\\policy.pt
        [--folder COPY] [--total 105000] [--worlds 512] [--updates 32] [--init RUN0\\riser.pt]

It is a teacher, not an AI the game plays: `merge_riser.py` trains the one AI to
do what the fighter (`--fighter`) does on its feet and what this does on the
floor. PPO, which the fighter learned by, changes an AI by a small set distance an
update and a 5-minute run makes about 100: 10 million moments down on the floor
taught it nothing (run rise3, 2026-12-20; robots learn it so in thousands of
updates, HoST, ReLoco). Learning from a memory of moments makes tens of
thousands of updates in that time, as it did in the engine's own practice on
2026-12-11 (150,000 moments, 7 minutes).

What it learns on, from lying or halfway up (`lying.py`): an action down is paid
as `pair_env` pays it, for how far up the fighter is, less its work and its
jumps. Once it stands the fighter's AI takes it, and the pay is that of standing;
having stood for `pair_env.STEADY_SECONDS` it is done, worth standing on for good.
Sinking back before that only costs the time, and the value of standing up
badly is learned from what then comes of it. No recording, no pose to keep to, no
help lifting.

Writes `RUN\\riser.pt` and `log.csv`; `rising.py RUN\\riser.pt` counts how well it
gets up.
"""

from __future__ import annotations

import argparse
import csv
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pair_env as pe  # noqa: E402
import xqc  # noqa: E402
from ppo import OBS, OUTS, Player, engine_action  # noqa: E402
from xqc import ATOMS, TAU, V_MAX, V_MIN, project_distribution, project_weights  # noqa: E402

GAMMA = 0.99
# Standing on for good: about 0.95 an action, for ever after.
STANDS = 0.95 / (1.0 - GAMMA)
# The critics' values lie between -5 and 5: what standing for good is worth, at 4.75.
SCALE = 0.05


class RiserLearner(xqc.Learner):
    """XQC for the moments down on the floor and the first moments after them:
    where the fighter has stood up, its own AI chooses the next action, not
    the one learning, so the value there is of what that AI does, and the one
    learning is taught by the moments down alone."""

    def __init__(self, capacity: int, device, batch: int, smooth: float):
        super().__init__(1, OBS, OUTS, [GAMMA], capacity, device, batch=batch, smooth=smooth)
        # Whether each moment is down, whether the next is, and what the fighter's AI does there.
        self.down = torch.zeros(capacity, device=device)
        self.down2 = torch.zeros(capacity, device=device)
        self.b2 = torch.zeros((capacity, OUTS), device=device)
        self.scale.fill_(SCALE)

    def put(self, s, a, r, s2, done, down, down2, b2) -> None:
        """A batch of moments, on the GPU, into the memory."""
        many = len(s)
        at = (torch.arange(many, device=self.device) + self.next[0]) % self.capacity
        for memory, rows in ((self.s[0], s), (self.a[0], a), (self.r[0], r), (self.s2[0], s2), (self.d[0], done),
                             (self.down, down), (self.down2, down2), (self.b2, b2)):
            memory[at] = rows.to(memory.dtype)
        self.next[0] = (self.next[0] + many) % self.capacity
        self.size[0] = min(self.size[0] + many, self.capacity)
        self.filled.fill_(float(self.size[0]))

    def _step(self, full: bool) -> None:
        B = self.batch
        index = (torch.rand(B, device=self.device) * self.filled[0, 0]).long()
        s, a, s2 = self.s[0, index], self.a[0, index], self.s2[0, index]
        r, done = self.r[0, index] * self.scale[0, 0], self.d[0, index]
        down, down2 = self.down[index], self.down2[index]
        alpha = self.log_alpha.exp().detach()[0]
        with torch.no_grad():
            self.actors.eval()
            a2, log_prob2 = (x[0] for x in self.actors.sample(s2[None]))
            self.actors.train()
            a2 = torch.where(down2[:, None] > 0.5, a2, self.b2[index])
            log_prob2 = log_prob2 * down2
        # The moments and the next ones as one batch, for both critics (as `xqc.Learner._step`).
        joint = torch.cat([torch.cat([s, a], -1), torch.cat([s2, a2], -1)], 0).expand(2, -1, -1)
        with torch.no_grad():
            probs = F.softmax(self.targets(joint)[:, B:], dim=-1)
            values = (probs * self.atoms).sum(-1)
            next_probs = torch.where((values[1] < values[0])[:, None], probs[1], probs[0])
            shifted = r[:, None] + GAMMA * (1.0 - done)[:, None] * (self.atoms - alpha * log_prob2[:, None])
            target = project_distribution(shifted.clamp(V_MIN, V_MAX), next_probs, self.atoms)
        logits = self.critics(joint)[:, :B]
        loss = -(target * F.log_softmax(logits, dim=-1)).sum(-1).mean(-1).sum()
        loss.backward()
        self.critic_opt.step()
        project_weights(self.critics)
        with torch.no_grad():
            targets, critics = list(self.targets.parameters()), list(self.critics.parameters())
            torch._foreach_mul_(targets, 1.0 - TAU)
            torch._foreach_add_(targets, critics, alpha=TAU)
        if not full:
            with torch.no_grad():
                self.actors(s[None])
            return
        self.critics.eval()
        for parameter in self.critics.parameters():
            parameter.requires_grad_(False)
        action, log_prob = (x[0] for x in self.actors.sample(s[None]))
        q = (F.softmax(self.critics(torch.cat([s, action], -1).expand(2, -1, -1)), dim=-1) * self.atoms).sum(-1).min(0).values
        many = down.sum().clamp(min=1.0)
        actor_loss = ((alpha * log_prob - q) * down).sum() / many
        if self.smooth:
            # Its aims at a moment and the next kept close (CAPS, Mysore et al. 2021), both down.
            with xqc.stats_frozen(self.actors):
                both = self.actors.deterministic(torch.cat([s, s2], 0)[None])[0]
            change = (((both[:B] - both[B:]) ** 2) * self.smooth_weights).sum(-1)
            actor_loss = actor_loss + (change * down * down2).sum() / many
        actor_loss.backward()
        self.actor_opt.step()
        project_weights(self.actors)
        for parameter in self.critics.parameters():
            parameter.requires_grad_(True)
        self.critics.train()
        entropy = -(log_prob.detach() * down).sum() / many
        (self.log_alpha.exp() * (entropy - self.entropy_target)).sum().backward()
        self.alpha_opt.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fighter", type=Path, required=True, help="the AI that moves the fighters on their feet")
    parser.add_argument("--folder", type=Path, default=None, help="the copy (default: the fighter's own)")
    parser.add_argument("--total", type=int, default=105_000,
                        help="stop after this many updates (about 5 minutes), however busy the PC")
    parser.add_argument("--minutes", type=float, default=15.0, help="or after this long")
    parser.add_argument("--worlds", type=int, default=512)
    parser.add_argument("--updates", type=int, default=32, help="learning updates an action of every fighter")
    parser.add_argument("--batch", type=int, default=256, help="moments an update")
    parser.add_argument("--memory", type=int, default=600_000, help="moments remembered")
    parser.add_argument("--smooth", type=float, default=0.02, help="what its aims' jumps cost it as it learns")
    parser.add_argument("--start-down", type=float, default=1.0,
                        help="the share of fighters that begin a try on the floor (the rest stand near, as in a fight)")
    parser.add_argument("--rise-pay", type=float, help="as ppo.py")
    parser.add_argument("--rise-effort", type=float, help="the price of the muscles' work down (pair_env.RISE_EFFORT)")
    parser.add_argument("--rise-jump", type=float, default=0.0,
                        help="the price of the aims' jumps down (pair_env.RISE_JUMP), of which its trials are full; --smooth "
                             "teaches it quiet aims instead")
    parser.add_argument("--muscle-time", type=float, nargs=3, default=(0.015, 0.004, 0.03), metavar=("BUILT", "LOW", "HIGH"),
                        help="as ppo.py")
    parser.add_argument("--init", type=Path, help="go on from a saved riser.pt")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "command.txt").write_text(shlex.join(["python"] + sys.argv) + "\n", encoding="utf-8")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    saved = torch.load(args.fighter, map_location="cpu", weights_only=False)
    folder = args.folder or Path(saved["model_folder"])
    fighter = Player(saved).to(device).eval()
    import fighter_env as fe

    fe.MUSCLE_TIME_DEFAULT, fe.MUSCLE_TIMES = args.muscle_time[0], tuple(args.muscle_time[1:])
    pe.RISES, pe.START_DOWN = True, args.start_down
    pe.EYES, pe.ENDS = 0.5, 5.0
    if args.rise_pay is not None:
        pe.RISE_PAY = args.rise_pay
    if args.rise_effort is not None:
        pe.RISE_EFFORT = args.rise_effort
    pe.RISE_JUMP = args.rise_jump
    from pair_gpu import PairGpu

    copies = PairGpu(folder, args.worlds, args.seed, vary=True, pay="hard")
    W, n = args.worlds, 2 * args.worlds
    learner = RiserLearner(args.memory, device, args.batch, args.smooth)
    if args.init:
        learner.load_state(torch.load(args.init, map_location="cpu", weights_only=False)["learner"], [0])
        learner.scale.fill_(SCALE)
    names = list(pe.INFO_NAMES)
    at = {name: names.index(name) for name in ("down", "rose", "effort", "jump")}
    log = open(args.out / "log.csv", "w", newline="", encoding="utf-8")
    writer = csv.writer(log)
    writer.writerow(["minutes", "moments", "updates", "down_share", "rises_per_min", "steady_per_min", "how_far_up",
                     "effort", "jump", "pay", "noise", "temperature"])
    obs = copies.reset()
    began = time.perf_counter()
    moments, steps = 0, 0
    tally = torch.zeros(8, device=device)
    held = torch.zeros((n, OUTS), device=device)
    next_said = 0.25
    print(f"{W} worlds of two fighters; {args.updates} updates of {args.batch} moments an action", flush=True)
    while learner.updates < args.total and (time.perf_counter() - began) / 60.0 < args.minutes:
        with torch.no_grad():
            down = copies.floored.reshape(n).clone()
            before = copies.up_for.reshape(n).clone()
            by_fighter = torch.tanh(fighter(obs))
            if moments < 20_000 and not args.init:
                # Its first tries: any aim, held for a few actions.
                held = torch.where(torch.rand((n, 1), device=device) < 0.25, 2.0 * torch.rand((n, OUTS), device=device) - 1.0, held)
                by_riser = held
            else:
                learner.actors.eval()
                by_riser = learner.actors.sample(obs[None])[0][0]
                learner.actors.train()
            action = torch.where(down[:, None], by_riser, by_fighter)
            nxt, pay, _fell, out, final, info = copies.step(engine_action(action))
            over = out.reshape(W, 2).any(1).repeat_interleave(2)
            s2 = torch.where(over[:, None], final, nxt)
            down2 = s2[:, pe.DOWN_SEEN] > 0.5
            # In the task: down, or stood up less than `STEADY_SECONDS` ago; done once it has stood so long.
            live = down | (before < pe.STEADY_SECONDS)
            after = torch.where(down, torch.zeros_like(before), before + fe.ACTION_SECONDS)
            steady = live & ~down2 & (after >= pe.STEADY_SECONDS)
            reward = pay + steady * GAMMA * STANDS
            learner.put(obs[live], action[live], reward[live], s2[live], steady[live], down[live], down2[live],
                        torch.tanh(fighter(s2[live])))
            share = info[:, at["down"]]
            tally += torch.stack([share.sum(), info[:, at["rose"]].sum(), steady.sum().float(),
                                  ((pay + pe.RISE_EFFORT * info[:, at["effort"]] + pe.RISE_JUMP * info[:, at["jump"]])
                                   / pe.RISE_PAY * share).sum(),
                                  (info[:, at["effort"]] * share).sum(), (info[:, at["jump"]] * share).sum(),
                                  (pay * share).sum(), torch.as_tensor(float(n), device=device)])
            obs = nxt
        moments += int(live.sum())
        steps += 1
        if learner.size[0] >= 20_000:
            for _ in range(args.updates):
                learner.update()
        minutes = (time.perf_counter() - began) / 60.0
        if minutes >= next_said:
            next_said += 0.25
            torch.cuda.synchronize()
            t = tally.cpu().numpy()
            tally.zero_()
            lying = max(t[0], 1.0)
            fighter_minutes = t[7] / 1800.0
            with torch.no_grad():
                noise = float(learner.actors(obs[None])[1].exp().mean())
                temperature = float(learner.log_alpha.exp()[0])
            row = [minutes, moments, learner.updates, t[0] / t[7], t[1] / fighter_minutes, t[2] / fighter_minutes, t[3] / lying,
                   t[4] / lying, t[5] / lying, t[6] / lying, noise, temperature]
            writer.writerow([f"{v:.5g}" for v in row])
            log.flush()
            print(f"{minutes:4.2f} min, {moments / 1e6:5.2f}M moments, {learner.updates:>6,} updates: down {row[3]:.0%} of the "
                  f"time, up {row[4]:.1f} times a fighter-minute and steady {row[5]:.1f}; down, {row[6]:.2f} of the way up, the "
                  f"muscles at {100 * row[7]:.0f}%, jumps {row[8]:.2f}, pay {row[9]:+.2f}; noise {noise:.2f}, "
                  f"temperature {row[11]:.4f}", flush=True)
    # (Without its memory: a run that goes on from it gathers its own.)
    kept = learner.state()
    kept.pop("buffers")
    torch.save({"riser": learner.actor_states()[0], "learner": kept, "fighter": saved, "model_folder": str(folder)},
               args.out / "riser.pt")
    print(f"done: {moments:,} moments, {learner.updates:,} updates in {(time.perf_counter() - began) / 60:.1f} min -> "
          f"{args.out / 'riser.pt'}")


if __name__ == "__main__":
    main()
