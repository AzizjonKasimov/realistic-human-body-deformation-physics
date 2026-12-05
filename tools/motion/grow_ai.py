"""Grows a one-AI run (`train.py --one-ai`) to a fighter built another way,
so that a retrain starts from the AI it was, not from nothing (the Fighter
AI plan's step 3, 2026-12-05: the released AI learned on feet with toes in
the game's stance, and the AI's fighter is now a boxer's stance on stiff
feet with a trunk that turns).

    python tools/motion/grow_ai.py --from RUN --bodies BODIES.txt --out NEW_RUN --set boxer_stance=true --set fighter_toes=false

`BODIES.txt` is what `cargo test --release --lib print_bodies_for_growing
-- --ignored --nocapture` prints (`pairs.rs`): each body's joints' ranges as
the one AI's action spans them, the action that holds its stance, and what
a fighter settled in its stance sees at the start of a try.

What the AI sees and does is laid onto the new body as it stood to its own
stance on the old one: everything it saw on both is kept, each input's
running mean in its networks' first batch norm moved by how far the new
body's settled fighter reads from the old one's (the boxer's hips are lower,
its feet farther apart), so that a fighter settled in its stance reads to the
AI as its old one did; its joints' aims are moved by how far the new stance's
aims lie from the old one's (`stance_action`), through the tanh, so that it
holds the new stance as it held the old; what only the old body had (the
toes' turns and speeds) is dropped, its share of the next layer taken into
that layer's running mean; and what only the new body has (the trunk's turn
and speed, and the action's two numbers that turn it) enters at zero weight,
the trunk's aims at 0, which holds the stance's own turn
(`one_ai::trunk_turns`). Weight normalisation would blow a zero row of the
action's head up to full length at the first update, so those rows are
marked growing (`xqc.Actors`): they keep the length they learn until they
reach 1. The replay buffer, gathered on the old body, is left behind; the
critics, the temperature, the reward scale and the judge come along.

It writes NEW_RUN/learner.pt (for `train.py --one-ai --init NEW_RUN`),
judge.pt, policy.pt, and ais/free.bin with its settings.txt, so that the grown
AI can be measured on the new body before it practises (`RP_AIS`).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_policy  # noqa: E402
import xqc  # noqa: E402

POSE_JOINTS = 16
# What every fighter sees of its body before the toes (`one_ai::free_observation`):
# hips and leans (5), each joint's turn and speed (32), feet and fists (8).
BODY = 5 + 2 * POSE_JOINTS + 8
TOES = 4
TRUNK = 6
# The move (5), its age (1), the other's jaw (3).
TAIL = 9
# The action: each joint, then the toes' two places, then the trunk's two.
ACTION_JOINTS = POSE_JOINTS + 2
TRUNK_AIMS = 2


def layout(toes: bool, trunk: bool) -> list:
    """Each number a fighter sees, named, in order."""
    names = [f"body{i}" for i in range(BODY)]
    names += [f"toes{i}" for i in range(TOES)] if toes else []
    names += [f"trunk{i}" for i in range(TRUNK)] if trunk else []
    names += [f"tail{i}" for i in range(TAIL)]
    return names


def read_bodies(path: Path) -> dict:
    bodies = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("{"):
            body = json.loads(line)
            bodies[body["body"]] = body
    return bodies


def mapping(old_names: list, new_names: list) -> list:
    """For each new place, the old place of the same number, or None."""
    where = {name: i for i, name in enumerate(old_names)}
    return [where.get(name) for name in new_names]


def grow_columns(weight: torch.Tensor, places: list) -> torch.Tensor:
    """`weight` [..., old inputs] made [..., new inputs]: each new input's
    column the old one's, or zeros."""
    shape = list(weight.shape[:-1]) + [len(places)]
    out = torch.zeros(shape, dtype=weight.dtype)
    for new, old in enumerate(places):
        if old is not None:
            out[..., new] = weight[..., old]
    return out


def grow_first_layer(state: dict, prefix: str, count: int, places: list, shifts: np.ndarray, old_inputs: int) -> None:
    """A batch of `count` networks' first batch norm and linear layer
    (`prefix` + `net.0.norm.*`, `net.1.weight`, `net.2.norm.*`) grown from
    `old_inputs` to `len(places)` inputs: kept inputs keep their statistics,
    their running means moved by `shifts` (new places); new ones enter at
    zero weight with a plain norm; dropped ones' share of each first-layer
    output (their weights times their norm's bias: what a number held at its
    running mean gives) is taken into the next norm's running mean, and each
    first-layer row put back to unit length with the next norm's statistics
    scaled to match, so that the networks compute in play what they did."""
    new_inputs = len(places)
    norm = f"{prefix}net.0.norm."
    old_stats = {name: state[norm + name].view(count, old_inputs) for name in ("weight", "bias", "running_mean", "running_var")}
    fills = {"weight": 1.0, "bias": 0.0, "running_mean": 0.0, "running_var": 1.0}
    for name, old in old_stats.items():
        out = torch.full((count, new_inputs), fills[name], dtype=old.dtype)
        for new, place in enumerate(places):
            if place is not None:
                out[:, new] = old[:, place]
        if name == "running_mean":
            out += torch.as_tensor(shifts, dtype=out.dtype).unsqueeze(0)
        state[norm + name] = out.reshape(-1)
    linear = f"{prefix}net.1.weight"
    weight = state[linear]
    kept = {place for place in places if place is not None}
    dropped = [i for i in range(old_inputs) if i not in kept]
    # What the dropped inputs gave each output, held at their running means.
    given = torch.zeros(weight.shape[:2], dtype=weight.dtype)
    for i in dropped:
        given += weight[:, :, i] * old_stats["bias"][:, i].unsqueeze(1)
    grown = grow_columns(weight, places)
    length = grown.norm(dim=2).clamp_min(1e-12)
    state[linear] = grown / length.unsqueeze(2)
    after = f"{prefix}net.2.norm."
    width = weight.shape[1]
    mean = state[after + "running_mean"].view(count, width)
    var = state[after + "running_var"].view(count, width)
    state[after + "running_mean"] = ((mean - given) / length).reshape(-1)
    state[after + "running_var"] = (var / length**2).reshape(-1)


def grow_heads(state: dict, act_places: list, mean_shift: torch.Tensor, log_std_bias: float) -> None:
    """The actor's two heads (`mean`, `log_std`) grown to the new action:
    kept rows as they were, `mean`'s biases moved by `mean_shift`, new rows
    zero with their biases at 0 (the trunk at its stance) and
    `log_std_bias`, marked growing (`xqc.Actors`)."""
    for head, fill in (("mean", 0.0), ("log_std", log_std_bias)):
        weight, bias = state[f"{head}.weight"], state[f"{head}.bias"]
        count, _, width = weight.shape
        rows = len(act_places)
        new_weight = torch.zeros((count, rows, width), dtype=weight.dtype)
        new_bias = torch.full((count, 1, rows), fill, dtype=bias.dtype)
        growing = torch.zeros((count, rows), dtype=torch.bool)
        for new, old in enumerate(act_places):
            if old is None:
                growing[:, new] = True
            else:
                new_weight[:, new] = weight[:, old]
                new_bias[:, 0, new] = bias[:, 0, old]
        if head == "mean":
            new_bias[:, 0, :] += mean_shift.to(new_bias.dtype)
        state[f"{head}.weight"] = new_weight
        state[f"{head}.bias"] = new_bias
        state[f"{head}.growing"] = growing


@torch.no_grad()
def actor_outputs(state: dict, obs: int, act: int, seen: np.ndarray) -> tuple:
    """The saved actor's pre-tanh mean and log-std for each row of `seen`, in play."""
    actor = xqc.Actors(1, obs, act)
    xqc.Learner._copy_members(actor, state, [0], [0])
    actor.eval()
    x = torch.as_tensor(seen, dtype=torch.float32).unsqueeze(0)
    mean, log_std = actor(x)
    return mean[0].numpy(), log_std[0].numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="source", type=Path, required=True, help="the one-AI run to grow (its learner.pt and judge.pt)")
    parser.add_argument("--bodies", type=Path, required=True, help="print_bodies_for_growing's output")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="the new body's settings, for its settings.txt")
    args = parser.parse_args()

    bodies = read_bodies(args.bodies)
    old, new = bodies["old"], bodies["new"]
    old_names, new_names = layout(old["toes"], old["trunk"]), layout(new["toes"], new["trunk"])
    old_seen, new_seen = np.array(old["seen"]), np.array(new["seen"])
    assert old_seen.shape[1] == len(old_names), (old_seen.shape, len(old_names))
    assert new_seen.shape[1] == len(new_names), (new_seen.shape, len(new_names))
    obs_old, obs_new = len(old_names), len(new_names)
    places = mapping(old_names, new_names)
    act_old = ACTION_JOINTS + (TRUNK_AIMS if old["trunk"] else 0)
    act_new = ACTION_JOINTS + (TRUNK_AIMS if new["trunk"] else 0)
    act_places = [i if i < act_old else None for i in range(act_new)]

    # How far the new body's settled fighter reads from the old one's.
    shifts = np.zeros(obs_new)
    for i, place in enumerate(places):
        if place is not None:
            shifts[i] = new_seen[:, i].mean() - old_seen[:, place].mean()
        else:
            shifts[i] = new_seen[:, i].mean()
    # The new stance's aims against the old one's, in the action's units.
    stance_old = np.zeros(act_new)
    stance_new = np.zeros(act_new)
    stance_old[: min(len(old["stance_action"]), act_new)] = old["stance_action"][:act_new]
    stance_new[: len(new["stance_action"])] = new["stance_action"]
    # The toes' places of a body without toes, unread, stay as they were.
    if not new["toes"]:
        stance_new[POSE_JOINTS:ACTION_JOINTS] = stance_old[POSE_JOINTS:ACTION_JOINTS]
    moved = stance_new - stance_old
    moved[act_old:] = 0.0

    saved = torch.load(args.source / "learner.pt", map_location="cpu", weights_only=False)
    learner = dict(saved["learner"])
    actors = dict(learner["actors"])
    # The pre-tanh shift that moves the AI's settled action by `moved`.
    mean, log_std = actor_outputs(dict(actors), obs_old, act_old, old_seen)
    wanted = np.clip(np.tanh(mean) + moved[:act_old], -0.995, 0.995)
    mean_shift = np.zeros(act_new)
    mean_shift[:act_old] = (np.arctanh(wanted) - mean).mean(0)
    log_std_bias = float(log_std.mean())

    grow_first_layer(actors, "body.", 1, places, shifts, obs_old)
    grow_heads(actors, act_places, torch.as_tensor(mean_shift, dtype=torch.float32), log_std_bias)
    learner["actors"] = actors
    # The critics see what the AI sees, then its action: the toes' places a
    # body without toes leaves unread are dropped from what they judge by,
    # the trunk's aims enter at zero weight.
    act_in_places = [i if (i < act_old and (new["toes"] or i < POSE_JOINTS)) else None for i in range(act_new)]
    critic_places = places + [None if p is None else obs_old + p for p in act_in_places]
    critic_shifts = np.concatenate([shifts, moved])
    critic_shifts[obs_new:][[p is None for p in act_in_places]] = 0.0
    for key in ("critics", "targets"):
        critic = dict(learner[key])
        count = critic["body.net.1.weight"].shape[0]
        grow_first_layer(critic, "body.", count, critic_places, critic_shifts, obs_old + act_old)
        learner[key] = critic
    # The buffer was gathered on the old body: left behind.
    learner.pop("buffers", None)

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"clips": ["all"], "learner": learner}, args.out / "learner.pt")
    if (args.source / "judge.pt").exists():
        shutil.copyfile(args.source / "judge.pt", args.out / "judge.pt")

    # Checks: the grown actor on the new body's settled fighters gives the
    # old one's settled action moved by `moved`, and the trunk at its stance.
    grown_actor = xqc.Actors(1, obs_new, act_new)
    xqc.Learner._copy_members(grown_actor, actors, [0], [0])
    grown_actor.eval()
    with torch.no_grad():
        got = torch.tanh(grown_actor(torch.as_tensor(new_seen, dtype=torch.float32).unsqueeze(0))[0][0]).numpy()
    before = np.tanh(mean).mean(0)
    after = got.mean(0)
    state = grown_actor.actor_state(0)
    folder = args.out / "ais"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.txt").write_text("".join(f"{setting}\n" for setting in args.set), encoding="utf-8")
    exported = export_policy.write_policy(state, obs_new, act_new, folder / "free.bin")
    torch.save(
        {"algo": "xqc", "actors": {"all": state}, "obs": obs_new, "act": act_new, "one_ai": True, "minutes": 0.0, "settings": list(args.set)},
        args.out / "policy.pt",
    )
    kept = {p for p in places if p is not None}
    lines = [
        f"Grown from {args.source}: {obs_old} numbers seen and {act_old} aimed, to {obs_new} and {act_new} ({', '.join(args.set)}).",
        f"Dropped: {[old_names[i] for i in range(obs_old) if i not in kept]}; "
        f"new at zero weight: {[name for name, p in zip(new_names, places) if p is None]}.",
        "Settled action, old body (tanh of the mean):        " + " ".join(f"{v:+.3f}" for v in before),
        "Wanted on the new body (moved by the stances' aims): " + " ".join(f"{v:+.3f}" for v in np.clip(before + moved[:act_old], -1, 1)),
        "Grown actor on the new body's settled fighters:      " + " ".join(f"{v:+.3f}" for v in after),
        f"Exploration's log-std of the new aims: {log_std_bias:.2f}.",
        exported,
    ]
    (args.out / "grown.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
