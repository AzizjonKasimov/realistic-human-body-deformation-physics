"""Widens a one-AI run's networks (`train.py --one-ai`), so that a wider
actor and critics go on from what the narrower ones learned, for the Fighter
AI plan's test of network size (2026-12-05: 5 minutes at today's size, actor
4 x 256 and critics 4 x 512, against 5 minutes wider; BRC, Nauman et al.
2025, found bigger critics help one AI learn many tasks).

    python tools/motion/widen_ai.py --from RUN --out NEW --actor-width 512 --critic-width 1024

Each hidden layer gains units whose outgoing weights are zero (Net2Net's
wider network, Chen, Goodfellow and Shlens 2016, with new units started
afresh rather than copied): their incoming weights are random rows of unit
length, as XQC's weight normalisation keeps them, their batch norms plain,
and the next layer, or the head, takes them in at zero weight. So the wider
networks compute exactly what the narrower ones did, in play and in
learning, until they learn to use the new units; `train.py --one-ai --init
NEW --actor-width ... --critic-width ...` goes on from them, the buffer and
the judge included. It writes NEW/learner.pt, judge.pt, policy.pt, and
ais/free.bin with the run's settings.txt, and checks that the widened actor
and critics give what the old ones gave.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_policy  # noqa: E402
import xqc  # noqa: E402

# The hidden layers' places in a body's `net` (`xqc.Bodies`): a linear layer,
# then its batch norm, then a ReLU, four times, after the input's norm.
LINEARS = [1, 4, 7, 10]


def widen_body(state: dict, count: int, width: int, heads: list) -> dict:
    """A batch of `count` networks (`body.net.*`, and the weights named in
    `heads`, which take the last hidden layer in) widened to `width` hidden
    units a layer, as the module says."""
    state = dict(state)
    old = state[f"body.net.{LINEARS[0]}.weight"].shape[1]
    if width <= old:
        return state
    generator = torch.Generator().manual_seed(0)
    for n, at in enumerate(LINEARS):
        key = f"body.net.{at}.weight"
        weight = state[key]
        inputs_old = weight.shape[2]
        inputs_new = inputs_old if n == 0 else width
        grown = torch.zeros(count, width, inputs_new, dtype=weight.dtype)
        grown[:, :old, :inputs_old] = weight
        rows = torch.randn(count, width - old, inputs_new, generator=generator, dtype=weight.dtype)
        grown[:, old:, :] = rows / rows.norm(dim=2, keepdim=True)
        state[key] = grown
        norm = f"body.net.{at + 1}.norm."
        for name, fill in (("weight", 1.0), ("bias", 0.0), ("running_mean", 0.0), ("running_var", 1.0)):
            value = state[norm + name].view(count, old)
            out = torch.full((count, width), fill, dtype=value.dtype)
            out[:, :old] = value
            state[norm + name] = out.reshape(-1)
    for key in heads:
        weight = state[key]
        grown = torch.zeros(weight.shape[0], weight.shape[1], width, dtype=weight.dtype)
        grown[:, :, :old] = weight
        state[key] = grown
    return state


@torch.no_grad()
def check(old_module, new_module, inputs: torch.Tensor, what: str) -> float:
    old_module.eval()
    new_module.eval()
    a, b = old_module(inputs), new_module(inputs)
    if isinstance(a, tuple):
        a, b = torch.cat(a, -1), torch.cat(b, -1)
    worst = float((a - b).abs().max())
    if worst > 1e-4:
        raise SystemExit(f"the widened {what} differs from the old by {worst:.2g}")
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--actor-width", type=int, default=xqc.ACTOR_WIDTH)
    parser.add_argument("--critic-width", type=int, default=512)
    args = parser.parse_args()

    saved = torch.load(args.source / "learner.pt", map_location="cpu", weights_only=False)
    learner = dict(saved["learner"])
    actor_old = learner["actors"]["body.net.1.weight"].shape[1]
    critic_old = learner["critics"]["body.net.1.weight"].shape[1]
    obs = learner["actors"]["body.net.1.weight"].shape[2]
    act = learner["actors"]["mean.weight"].shape[1]
    critics = learner["critics"]["body.net.1.weight"].shape[0]

    learner["actors"] = widen_body(learner["actors"], 1, args.actor_width, ["mean.weight", "log_std.weight"])
    for key in ("critics", "targets"):
        learner[key] = widen_body(learner[key], critics, args.critic_width, ["head.weight"])

    # The widened networks give what the old ones gave.
    inputs = torch.randn(1, 64, obs)
    old_actor, new_actor = xqc.Actors(1, obs, act, actor_old), xqc.Actors(1, obs, act, args.actor_width)
    xqc.Learner._copy_members(old_actor, saved["learner"]["actors"], [0], [0])
    xqc.Learner._copy_members(new_actor, learner["actors"], [0], [0])
    actor_off = check(old_actor, new_actor, inputs, "actor")
    joint = torch.randn(critics, 64, obs + act)
    old_critic = xqc.Critics(critics, obs + act, critic_old, 4)
    new_critic = xqc.Critics(critics, obs + act, args.critic_width, 4)
    xqc.Learner._copy_members(old_critic, saved["learner"]["critics"], list(range(critics)), list(range(critics)))
    xqc.Learner._copy_members(new_critic, learner["critics"], list(range(critics)), list(range(critics)))
    critic_off = check(old_critic, new_critic, joint, "critics")

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"clips": saved["clips"], "learner": learner}, args.out / "learner.pt")
    if (args.source / "judge.pt").exists():
        shutil.copyfile(args.source / "judge.pt", args.out / "judge.pt")
    state = new_actor.actor_state(0)
    folder = args.out / "ais"
    folder.mkdir(parents=True, exist_ok=True)
    settings = args.source / "ais" / "settings.txt"
    if settings.exists():
        shutil.copyfile(settings, folder / "settings.txt")
    exported = export_policy.write_policy(state, obs, act, folder / "free.bin")
    torch.save({"algo": "xqc", "actors": {"all": state}, "obs": obs, "act": act, "one_ai": True, "minutes": 0.0}, args.out / "policy.pt")
    print(
        f"Widened {args.source}: actor {actor_old} -> {args.actor_width}, critics {critic_old} -> {args.critic_width} a layer; "
        f"the actor within {actor_off:.1e} of the old, the critics within {critic_off:.1e}.\n{exported}"
    )


if __name__ == "__main__":
    main()
