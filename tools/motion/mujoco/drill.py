"""Drills a fighter's blows, each kind by itself, paid by the harm they do alone, in the pairs' practice:

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\drill.py KIND --fighter RUN\\policy.pt --out RUN2 [--rounds 40]
        [--init RUN3\\drilled_kick.pt] [--folder COPY]

`kick`, `kick_near`, `punch` (at his head) and `body_down` (at his body) are blows at a man on the floor.
One of the two lies there, limp, as one knocked out does in the game; the other, moved by the AI of `--fighter`, is told to strike him
again and again: each time he goes where that blow reaches him, and strikes (`pair_env.STRIKE_FROM`; a kick from farther off is `kick`, one
from close by `kick_near`). The moments in which his strikes begin are kept. To what he answers while the strike goes out a little is added: so much at each joint, by how
long ago it began and by how near he stands (`Added`), nothing at first. Each round 256 ways of changing that are tried, each from the same
16 of those moments (`PairGpu.worlds_own`), others every round, and what was added in those that earned the most in all 16 together is where the next round
begins, tried closer about it (the cross-entropy method, as evolution strategies learn: Salimans et al. 2017, arXiv 1703.03864; Mania et al. 2018,
arXiv 1803.07055). What they earn is the practice's own pay (`pair_env`: the harm, less what a low blow costs), no moment more than a kick of
250 J, the most that one can hurt, and less `--fall-cost` where he goes down. Nobody shows him a strike, and no other program makes one: it grows out of
his own. (On 2027-01-02, in 30 to 40 rounds, 3 to 4 minutes: kicks of 65 J on average came to 230, near ones of 73 J to 220, punches that reached
his head from none in 100 to 62.)

Why not `ppo.py` alone: in 60 million samples of schools for just this (runs over_f, over_h, flat_a to flat_g) the
kicks at one who lies flat got no harder than 30 J on average, and no punch landed on his head, where the same body from the same moments can
drive in 326 J and turn his head by 32 rad/s, and stay on its feet: between a light step on him and a stamp lies a knee pulled up high, which
earns nothing, and a learner that takes a small step after all its tries never gets there. Nor does this where the moments are too unlike each other:
in the middle of a step, over his legs, over his head (one of 112 ways that each did it from one such moment did it from 19 in 100 others). Hence the
place that he goes to first.

`back` drills his step away from over such a man instead, paid as every step is, for standing where it was sent (`pair_env.place_share`,
`PLACE_COST`): walked in on him he stands in a long stance, from which the steps back that he had took a second to begin.

`body` and `body_close` drill his punch at the body of a man who stands there (the user, 2027-01-02: "I still want to be able to do body
hits as well"), from where a punch reaches him and from nearer, chest to chest. Half of those who throw it walk on into him as they do. (A
punch at his head needs none: aimed at it, and going through all else of him, the AI's own lands from every distance. Drilled chest to chest,
as until that evening, it came twice as fast, 18 m/s, but he leapt up into it and fell over who it knocked out.)

It prints round by round what the middle of its tries does. Writes `RUN2\\drilled_kick.pt` and so on, which `lay_moves.py --drilled
RUN2` adds to the fighter's answers as it teaches them to his AI.
"""

from __future__ import annotations

import argparse
import math
import shlex
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fighter_env as fe  # noqa: E402
import pair_env as pe  # noqa: E402
from ppo import CROSS_SEEN, JAB_SEEN, TRUNK_OUTS  # noqa: E402

# What is drilled, and how far from his middle it is done, in body heights.
# (At one who stands there, `STANDS`, hip to hip; `body_close` no farther than `CLOSE`.)
KINDS = {"kick": pe.STRIKE_FROM[0][0], "kick_near": pe.STRIKE_FROM[0][1], "punch": pe.STRIKE_FROM[1][0], "body_down": pe.STRIKE_FROM[1][0], "back": 0.25,
         "body_close": 0.32, "body": 0.53}
STANDS = {"body_close": (0.22, 0.26, 0.30, 0.34, 0.38, 0.42, 0.46), "body": (0.44, 0.47, 0.50, 0.53, 0.56, 0.59, 0.62)}
CLOSE = 0.47
# After how many actions from the key each part of what is added is there in full, one going over into the next; after the last it goes
# within so many more. How near he stands, in body heights, is told by how far that is from where he goes to strike, in so much.
TIMES, GOES, NEAR = (1, 7, 13, 19, 25), 7, 0.08
# What is added to: the back, the legs and the trunk's turn, and in a punch the arms.
ARMS = fe.ARM_PLACES[0] + fe.ARM_PLACES[1]
BODY = [0, 1] + fe.LEG_PLACES + TRUNK_OUTS
ADDED_TO = {kind: BODY if kind.startswith("kick") or kind == "back" else BODY + ARMS for kind in KINDS}
# An answer past this (before the tanh) is as good as it (`lay_moves.FARTHEST`).
FARTHEST = 2.5


def parts_at(since: torch.Tensor) -> torch.Tensor:
    """How much of each part is there so many actions after the key ((n, parts))."""
    times = torch.tensor((-5.0, *TIMES, TIMES[-1] + GOES), device=since.device, dtype=torch.float32)
    since = since.float()[:, None]
    up = (since - times[:-2]) / (times[1:-1] - times[:-2])
    down = (times[2:] - since) / (times[2:] - times[1:-1])
    there = torch.minimum(up, down).clamp(0.0, 1.0)
    # (The first is there from the key on.)
    there[:, 0] = torch.where(since[:, 0] <= TIMES[0], 1.0, there[:, 0])
    return there


class Added:
    """What a drill adds to a fighter's answers in the blow that it drilled."""

    def __init__(self, kind: str, values: torch.Tensor):
        # By part, by whether how near he stands weighs it, and by joint.
        self.kind, self.values = kind, values
        self.to = torch.tensor(ADDED_TO[kind], device=values.device)

    @classmethod
    def read(cls, path: Path, device) -> "Added":
        saved = torch.load(path, map_location="cpu", weights_only=False)
        return cls(saved["kind"], saved["values"].to(device))

    def save(self, path: Path) -> None:
        torch.save({"kind": self.kind, "values": self.values.cpu()}, path)

    def near_as(self, off: torch.Tensor) -> torch.Tensor:
        """How near he stands, as what is added takes it."""
        return ((off - KINDS[self.kind]) / (NEAR if self.kind != "back" else 2.0 * NEAR)).clamp(-1.5, 1.5)

    def over(self, answers: torch.Tensor, since: torch.Tensor, off: torch.Tensor, values: torch.Tensor | None = None) -> torch.Tensor:
        """`answers` with what is added `since` actions after the key to one who stood `off` from his middle then (a row each, `values` too)."""
        values = self.values.expand(len(answers), -1, -1, -1) if values is None else values
        there = parts_at(since)
        adds = (values[:, :, 0] + values[:, :, 1] * self.near_as(off)[:, None, None]) * there[:, :, None]
        out = answers.clone()
        out[:, self.to] = (out[:, self.to] + adds.sum(1)).clamp(-FARTHEST, FARTHEST)
        return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=tuple(KINDS))
    p.add_argument("--fighter", type=Path, required=True, help="the AI that moves him (a policy.pt)")
    p.add_argument("--init", type=Path, help="what an earlier drill of the same kind added, to go on from")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--folder", type=Path, help="the copy to practise on (default: the AI's own)")
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--tries", type=int, default=256)
    p.add_argument("--moments", type=int, default=16, help="from how many moments each is tried")
    p.add_argument("--pool", type=int, default=768, help="of how many moments a round's are drawn; the last eighth are kept to judge by")
    p.add_argument("--wide", type=float, default=0.9, help="how widely is tried at first (before the tanh)")
    p.add_argument("--follow", type=int, default=32, help="for how many actions a strike is followed")
    p.add_argument("--fall-cost", type=float, default=150.0, help="what it costs him to go down by then (a kick's 200 J earn 400)")
    p.add_argument("--fist-toward", type=float, default=0.3, help="as ppo.py --fist-toward: what bringing the fist to what it is aimed at earns, as a share of a knockout's pay")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "command.txt", "a", encoding="utf-8") as told:
        told.write(shlex.join(["python"] + sys.argv) + "\n")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    from lay_moves import practise_kicks
    from ppo import Player, engine_action

    practise_kicks()
    pe.EYES, pe.ENDS, pe.CROWDING, pe.TIRED_ARMS, pe.PLACE_COST, pe.HIT_COST, pe.UP_PAY = 0.5, 5.0, 15.0, 0.4, 6.0, 1.0, 3.0
    pe.KICK_PAY, pe.LOW_COST, pe.HURTS, pe.ONE_PUNCH = 4.0, 4.0, 0.0, True
    pe.START_DOWN, pe.START_HALFWAY, pe.LIMP, pe.ONE_DOWN, pe.HIT_THE_FALLEN = 0.5, 0.0, 9.0, True, True
    pe.FALLEN_APART, pe.FIST_TOWARD_SHARE, pe.RISE_TRY_SECONDS = (-0.2, 1.0), args.fist_toward, 1e6
    pe.PLAYERS = pe.players_kicking(40)
    close, at_body = args.kind in STANDS, args.kind.startswith("body")
    if close:
        pe.ONE_DOWN, pe.START_DOWN, pe.LIMP, pe.START_SPACINGS = False, 0.0, 0.0, STANDS[args.kind]
        nearest_off, farthest_off = STANDS[args.kind][0] - 0.07, STANDS[args.kind][-1] + 0.01
    from pair_gpu import PairGpu

    saved = torch.load(args.fighter, map_location="cpu", weights_only=False)
    fighter = Player(saved).to(device)
    W = args.tries * args.moments
    copies = PairGpu(args.folder or Path(saved["model_folder"]), W, args.seed, vary=True, pay="hard", nconmax=128)
    at, world = {name: i for i, name in enumerate(pe.INFO_NAMES)}, torch.arange(W, device=device)
    kicks, back, place = args.kind.startswith("kick"), args.kind == "back", KINDS[args.kind]
    key = pe.KICK_KEY if kicks else pe.BODY_KEY if at_body else pe.CROSS_KEY
    began = time.perf_counter()
    shape = (len(TIMES), 2, len(ADDED_TO[args.kind]))
    added = Added.read(args.init, device) if args.init else Added(args.kind, torch.zeros(shape, device=device))

    def strikes(mine: torch.Tensor) -> torch.Tensor:
        """Which of what he sees (a row each) are moments of such a strike of his, or step."""
        if back:
            return (mine[:, fe.MOVE + fe.RETREAT] > 0.5) & (mine[:, pe.DOWN_SEEN] < 0.5) & (mine[:, pe.OTHER_DOWN_SEEN] > 0.99)
        strikes = mine[:, fe.KICK] > 0.5 if kicks else ((mine[:, JAB_SEEN] > 0.5) | (mine[:, CROSS_SEEN] > 0.5)) & ((mine[:, fe.AT_BODY] > 0.5) == at_body)
        if close:
            return strikes & (mine[:, pe.DOWN_SEEN] < 0.5) & (mine[:, pe.OTHER_DOWN_SEEN] < 0.99)
        return strikes & (mine[:, pe.DOWN_SEEN] < 0.5) & (mine[:, pe.OTHER_DOWN_SEEN] > 0.99)

    def far_off(him: torch.Tensor) -> torch.Tensor:
        """How far from him the other lies, or stands."""
        if close:
            hips = copies.t_xpos[:, copies.hips_site, 0]
            return ((hips[:, 1] - hips[:, 0]) / copies.H).float()
        return copies._to_his_middle(copies.t_xpos)[world, him].float()

    with torch.no_grad():
        pool, off_then, him_then, obs_then, away_then = [], [], [], [], []
        obs = copies.reset()
        him = world % 2 if close else copies.floored[:, 0].long()
        row, since, from_there = 2 * world + him, torch.zeros(W, device=device), torch.zeros(W, device=device)
        # (For `back`: how near he walks before he turns to go, and for how long he goes.)
        nearest, leaves = 0.5 * torch.rand(W, device=device), torch.zeros(W, device=device)
        for t in range(110):
            copies.player[:] = pe.IDLE
            off = far_off(him)
            if close:
                # (Every other pair of them walks on into the other, and back out again from too near.)
                walks = torch.where(off < nearest_off + 0.05, -1, torch.where(off > farthest_off - 0.05, 1, copies.held[world, him])) if args.kind == "body" else 1
                copies.held[world, him] = torch.where(world % 4 < 2, walks, 0)
            else:
                copies.limp_left[world, 1 - him] = 9.0
            begins = copies.strikes_now()[row] & strikes(obs[row]) if not back else strikes(obs[row]) & (leaves == 1.0)
            # (Of a kick from the one place or the other, those that are drilled.)
            begins = begins & ((off - place).abs() <= (off - KINDS["kick" if args.kind == "kick_near" else "kick_near"]).abs()) if kicks else begins
            begins = begins & (off > nearest_off) & (off < farthest_off) if close else begins
            since, from_there = torch.where(begins, 0.0, since + 1.0), torch.where(begins, off, from_there)
            # (Whether the other lies with his head away from him, as one does who was knocked back. Few lie the other way round in a fight.)
            hips, jaw = (copies.t_xpos[world, copies.upright[1 - him, end], 0] for end in range(2))
            away = (jaw - hips) * copies.facing[him] > 0
            # (Of all his strikes so many are kept as are wanted, his first as well as those that follow.)
            of = (begins & (torch.rand(W, device=device) < 3.2 * args.pool / (2.5 * W) * torch.where(away, 1.0, 0.15))).nonzero()[:, 0]
            if len(of):
                pool.append([value[of].clone() for value in copies.worlds_own()])
                off_then.append(off[of]), him_then.append(him[of]), obs_then.append(obs.reshape(W, 2, -1)[of].clone())
                away_then.append(away[of])
            free = ~(copies.s["p_on"].bool() | copies.s["k_on"].bool() | copies.holds)[world, him] & ~copies.floored[world, him]
            again = copies.walk_left[world, him] <= 0.9
            if back:
                leaves = torch.where((leaves > 0) | (off < nearest) & (torch.rand(W, device=device) < 0.15), leaves + 1.0, leaves)
                leaves = torch.where(leaves > 40, 0.0, leaves)
                walks = torch.where(leaves > 0, pe.OUT_KEY, pe.IN_KEY)
                again = again & ((leaves > 0) | (off > nearest)) | (leaves == 1.0)
                copies.walk_key[world, him] = torch.where(free & again, walks, copies.walk_key[world, him])
            else:
                near = close | (off - place < (0.12 if args.kind == "kick_near" else 0.45))
                copies.punch_key[world, him] = torch.where(free & near, key, copies.punch_key[world, him])
                copies.walk_key[world, him] = torch.where(free & ~near & again, pe.IN_KEY, copies.walk_key[world, him])
            # (What bringing the fist to what it is aimed at earns, as at one who lies there.)
            copies.p_over |= close
            act = fighter(obs)
            act[row] = torch.where(strikes(obs[row])[:, None], added.over(act[row], since, from_there), act[row])
            obs, *_ = copies.step(engine_action(torch.tanh(act)))
        pool = [torch.cat(parts) for parts in zip(*pool)]
        off_then, him_then, obs_then, away_then = (torch.cat(part) for part in (off_then, him_then, obs_then, away_then))
        size = len(off_then)
        # (The last eighth are for judging.)
        mixed = torch.randperm(size, device=device)
        practised, judged = mixed[: size * 7 // 8], mixed[size * 7 // 8:]
        print(f"{size} moments after {time.perf_counter() - began:.0f} s", flush=True)

        def play(moment: torch.Tensor, values: torch.Tensor):
            """Strikes from `moment` (a world each) with `values` added: what each earned, the joules in his body, how far it turned his head, and whether he went
            down."""
            for value, then in zip(copies.worlds_own(), pool):
                value.copy_(then[moment])
            obs, him, off = obs_then[moment].reshape(2 * W, -1), him_then[moment], off_then[moment]
            row = 2 * world + him
            copies.limp_left[world, 1 - him] = 0.0 if close else 9.0
            stood = copies._stands_at(copies.t_xpos)[world, him].clone()
            earned, joules, turned = (torch.zeros(W, device=device) for _ in range(3))
            fell = torch.zeros(W, dtype=torch.bool, device=device)
            for t in range(args.follow):
                if back:
                    copies.walk_key[world, him] = torch.where(copies.walk_left[world, him] <= 0.9, pe.OUT_KEY, copies.walk_key[world, him])
                copies.p_over |= close
                act, mine = fighter(obs), obs[row]
                with_it = added.over(act[row], torch.full((W,), t, device=device), off, values)
                act[row] = torch.where(strikes(mine)[:, None], with_it, act[row])
                obs, _pay, falls, _out, _final, info = copies.step(engine_action(torch.tanh(act)))
                info = info[row]
                down = copies.floored[world, him] | falls[row]
                earned += torch.where(fell, 0.0, info[:, at["task"]] if back else info[:, at["paid"]])
                fell |= down
                drove = torch.where(copies.s["k_on"][world, him] > 0, copies.s["k_most"][world, him, 0], 0.0)
                if not back:
                    joules = torch.maximum(joules, torch.maximum(drove, torch.maximum(info[:, at["kick_hit"]], info[:, at["body_hit"]])))
                    turned = torch.maximum(turned, info[:, at["head_turn"]])
                if back and t in (14, args.follow - 1):
                    # (How far back he is, in hundredths of his height, half a second on and at the end.)
                    gone = 100.0 * (stood - copies._stands_at(copies.t_xpos)[world, him]).float()
                    joules, turned = (gone, turned) if t == 14 else (joules, gone)
            # (No more than a kick of 250 J earns, with what it earns for its feet's coming back: then it hurts as much as one can.)
            return earned.clamp(max=3.0 * pe.BODY_FULL) - args.fall_cost * fell.float(), joules, turned, fell

        mean, best_judged = added.values.clone(), -math.inf
        spread = torch.full(shape, args.wide, device=device)
        spread[:, 1] *= 0.4
        if not kicks:
            spread[:, :, len(BODY):] *= 0.8
        best_few = max(args.tries // 8, 4)
        weights = torch.log(torch.tensor(best_few + 0.5, device=device)) - torch.log(torch.arange(1, best_few + 1, device=device).float())
        weights = weights / weights.sum()
        for turn in range(args.rounds + 1):
            if turn % 10 == 0:
                # From moments that were never practised, as many times over as there are worlds.
                which = judged[world % len(judged)]
                earned, joules, turned, fell = play(which, mean.expand(W, *shape))
                hits, does = turned > 0, []
                there = (off_then[which] < place) if close else away_then[which]
                for name, of in zip(("near", "farther") if args.kind == "body" else ("chest to chest", "nearly") if close else ("his head away from him", "toward him"), (there, ~there)):
                    if of.any() and back:
                        does.append(f"{name} ({100 * float(of.float().mean()):.0f}%): {float(joules[of].mean()) / 100:+.2f} back after half a second, "
                                    f"{float(turned[of].mean()) / 100:+.2f} after {args.follow / 30:.1f}")
                    elif of.any():
                        does.append(f"{name} ({100 * float(of.float().mean()):.0f}%): " + (
                            f"{float(joules[of].mean()):.0f} J, {100 * float((joules[of] >= pe.BODY_FELT).float().mean()):.0f}% hurt" if kicks or at_body
                            else f"{100 * float(hits[of].float().mean()):.0f}% on the head, turning it by {float(turned[of & hits].mean()) if (of & hits).any() else 0.0:.0f} rad/s"))
                print(f"after {turn} rounds, {(time.perf_counter() - began) / 60:.1f} min, from moments never practised: earns {float(earned.mean()):.0f}; {'; '.join(does)}; "
                      f"he goes down in {100 * float(fell.float().mean()):.0f}%; tried {float(spread[:, 0].mean()):.2f} wide", flush=True)
                # (What did best there is what is kept.)
                if float(earned.mean()) > best_judged:
                    best_judged = float(earned.mean())
                    Added(args.kind, mean).save(args.out / f"drilled_{args.kind}.pt")
            if turn == args.rounds:
                break
            tries = mean + spread * torch.randn(args.tries, *shape, device=device)
            tries[0] = mean
            which = practised[torch.randperm(len(practised), device=device)[: args.moments]]
            earned, *_ = play(which.repeat(args.tries), tries.repeat_interleave(args.moments, dim=0))
            came = earned.reshape(args.tries, args.moments).mean(1)
            best = tries[came.topk(best_few).indices]
            middle = (weights[:, None, None, None] * best).sum(0)
            wide = (weights[:, None, None, None] * (best - mean).square()).sum(0).sqrt()
            mean = 0.2 * mean + 0.8 * middle
            spread = (0.75 * spread + 0.25 * wide).clamp(min=0.06)
    print(f"-> {args.out / f'drilled_{args.kind}.pt'}")


if __name__ == "__main__":
    main()
