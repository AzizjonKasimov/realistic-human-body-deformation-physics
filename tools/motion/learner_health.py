"""A one-AI run's learner checked for the signs of a learner that has
stopped learning well, on its own buffer, so that a run that improves and
then declines can be told apart from one whose rewards are at fault.

    python tools\\motion\\learner_health.py --run output\\movement_ai\\combined15 [--run ...]

For each run's `learner.pt` (its networks and buffer, saved at the run's
end) it reads the newest `--samples` moments of the buffer and prints:

- the temperature (alpha) and the actions' spread before the tanh;
- the critic's values against its fixed scale (`xqc.V_MIN` to `V_MAX`): the
  expected value of the actions taken, and how much of each value's
  probability lies in the two atoms at either end, where returns beyond
  the scale are piled up (the rewards are divided by the running spread of
  the discounted return, so a mean return large beside its spread puts the
  values near an end);
- the bootstrapped target's share that falls past either end before it is
  clipped (`r * scale + gamma * value`);
- dormant units: the share of each hidden layer's units whose mean output
  over the batch is under a fortieth of the layer's mean (Sokar et al.
  2023, "The Dormant Neuron Phenomenon in Deep Reinforcement Learning"), for
  the critics and the actor;
- the actor's saturation: the share of its actions' means past tanh's 0.96
  (an aim pinned at a joint's end);
- the actor's batch norm: how far the running mean and variance it plays
  with (the game's AI is exported with them) sit from the newest moments'
  own, layer by layer, in the moments' spreads. Before 2026-12-08 the
  smoothing pass of a run gone on with its buffer fed rows of zeros through
  it, which this shows as a large shift and a variance ratio far from 1;
- the policy's entropy (minus the mean log-probability of its own sampled
  actions) against XQC's target of -0.5 an action: at the target the
  temperature binds, and every output's share of it, a dead output's
  (the toes' on stiff feet) included, is taken from the others' noise.

With --actions, over the newest moments and the standing ones (the move's
stand flag), each output's deterministic action (median and 5-95%), its
share past 0.9, tanh's slope there, its noise before and after the tanh,
and its entropy: a joint held where tanh is flat (slope near 0) is either
held at a range's end or aimed past where it stands, as a push. With
--inputs, how far each input moves the actions: each nudged by its own
spread on the newest moments, the RMS change of the outputs other than the
toes', the strongest listed and the AI's own last action's in a line (a
dead output fed back that moves the others would show there). These three
read-outs answered whether to build 0 at the guard (2026-12-08, the user's
"Yes, skip it"; `notes/improving-the-engine.md`).

Read-only: it loads the run's networks and buffer and writes nothing.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import xqc

# The one AI's outputs (`one_ai::free_action_size`): each joint in
# `profile::Hinge::ALL`'s order, the toes' two places, the trunk's two turns.
ACTION_NAMES = [
    "lower back", "middle back", "neck", "head",
    "lead shoulder", "lead elbow", "lead wrist", "lead hip", "lead knee", "lead ankle",
    "rear shoulder", "rear elbow", "rear wrist", "rear hip", "rear knee", "rear ankle",
    "lead toes", "rear toes", "pelvis turn", "chest turn",
]
# The toes' two places, which a fighter on stiff feet never reads.
TOE_OUTPUTS = (16, 17)
# What the one AI sees (`one_ai::free_observation`): its body; then its
# toes' (if its feet bend), its trunk's (if it turns), the present lean
# speeds (`Materials::ai_present_speeds`); then the move and the jaw.
BODY_NAMES = (
    ["hips height", "hips speed forward", "hips speed up", "pelvis lean", "chest lean"]
    + [f"{name} turn" for name in ACTION_NAMES[:16]]
    + [f"{name} speed" for name in ACTION_NAMES[:16]]
    + [f"{side} {part} {axis}" for side in ("lead", "rear") for part in ("foot", "fist") for axis in ("forward", "up")]
)
TOE_NAMES = ["lead toes turn", "rear toes turn", "lead toes speed", "rear toes speed"]
TRUNK_NAMES = ["pelvis turned", "lead shoulder slid", "rear shoulder slid", "pelvis turning", "lead shoulder sliding", "rear shoulder sliding"]
PRESENT_NAMES = ["pelvis lean speed", "chest lean speed"]
TAIL_NAMES = ["stand", "advance", "retreat", "jab", "cross", "move's age", "other there", "jaw forward", "jaw up"]


def input_names(obs: int, act: int) -> tuple[list, int, bool]:
    """Each number the actor sees, named; how many of them are the fight's
    (any after them are its own last action, `--last-action`); and whether
    it sees its toes (its feet bend at them, so it reads their outputs)."""
    trunk = act == len(ACTION_NAMES)
    toes_in_action = act >= 18 and not trunk
    for fight, last in ((obs - act, True), (obs, False)):
        middle = fight - len(BODY_NAMES) - len(TAIL_NAMES)
        rest = middle - (len(TRUNK_NAMES) if trunk else 0) - (len(TOE_NAMES) if toes_in_action else 0)
        if rest not in (0, 2, 4, 6) or (toes_in_action and rest not in (0, 2)):
            continue
        toes = toes_in_action or rest >= 4
        present = rest in (2, 6)
        names = BODY_NAMES + (TOE_NAMES if toes else []) + (TRUNK_NAMES if trunk else []) + (PRESENT_NAMES if present else [])
        names += TAIL_NAMES + ([f"its last {name}" for name in ACTION_NAMES[:act]] if last else [])
        return names, fight, toes
    return [f"input {i}" for i in range(obs)], obs, True


def action_lines(a: torch.Tensor, std: torch.Tensor, entropy: torch.Tensor, names: list) -> list:
    """Each output's deterministic action `a` (after the tanh), its noise
    before the tanh `std` and its entropy, over the moments given, a line
    each."""
    q = lambda x, p: float(torch.quantile(x, p))
    slope = 1.0 - a**2
    lines = []
    for j, name in enumerate(names):
        x = a[:, j]
        lines.append(
            f"    {name:>14}: {q(x, 0.5):+.2f} [{q(x, 0.05):+.2f}, {q(x, 0.95):+.2f}], past 0.9 {float((x.abs() > 0.9).float().mean()):4.0%}, "
            f"tanh's slope {q(slope[:, j], 0.5):.2f}; noise {q(std[:, j], 0.5):.3f} before the tanh, "
            f"{q(slope[:, j] * std[:, j], 0.5):.3f} after; entropy {float(entropy[:, j].mean()):+.2f}"
        )
    return lines


def hidden(net: nn.Sequential, x: torch.Tensor) -> tuple[list, torch.Tensor]:
    """Each ReLU's output in `net` (a `Bodies`'s layers) for `x`, and the last."""
    outs = []
    for layer in net:
        x = layer(x)
        if isinstance(layer, nn.ReLU):
            outs.append(x)
    return outs, x


def norm_drift(net: nn.Sequential, x: torch.Tensor) -> list:
    """Each batch norm in `net` (a `Bodies`'s layers, in eval mode) for `x`:
    how far its input's own mean sits from the running mean it normalises
    by, in running spreads, and its input's variance over the running one,
    channel by channel."""
    drifts = []
    for layer in net:
        if isinstance(layer, xqc.Norms):
            flat = x.transpose(0, 1).reshape(x.shape[1], -1)
            norm = layer.norm
            spread = (norm.running_var + norm.eps).sqrt()
            drifts.append(((flat.mean(0) - norm.running_mean).abs() / spread, flat.var(0, unbiased=False) / spread**2))
        x = layer(x)
    return drifts


def drift_line(drifts: list) -> str:
    """The batch norms' drift in a few numbers, and a warning when the AI
    plays with statistics unlike its own inputs'."""
    parts, off = [], False
    for at, (shift, ratio) in enumerate(drifts):
        far = float(((shift > 1.0) | (ratio > 3.0) | (ratio < 1.0 / 3.0)).float().mean())
        off = off or far > 0.05
        name = "inputs" if at == 0 else f"layer {at}"
        parts.append(
            f"{name} shift median {float(shift.median()):.2f}, most {float(shift.max()):.2f} (#{int(shift.argmax())}); "
            f"variance ratio {float(ratio.quantile(0.05)):.2f}-{float(ratio.quantile(0.95)):.2f}; {far:.0%} of channels far off"
        )
    return "  actor batch norm, running statistics against the newest moments': " + " | ".join(parts) + (
        "  << the AI plays with statistics unlike its inputs" if off else ""
    )


def dormant(outs: list, tau: float = 0.025) -> list:
    """Each layer's share of units under `tau` of the layer's mean output."""
    shares = []
    for out in outs:
        score = out.abs().mean(1)
        shares.append(float((score / score.mean(-1, keepdim=True).clamp_min(1e-12) <= tau).float().mean()))
    return shares


def check(run: Path, samples: int, device: torch.device, actions: bool = False, inputs: bool = False) -> None:
    state = torch.load(run / "learner.pt", map_location="cpu", weights_only=False)["learner"]
    buffer = state["buffers"][0]
    n, obs = buffer["s"].shape
    act = buffer["a"].shape[1]
    width = state["critics"]["body.net.1.weight"].shape[1]
    depth = sum(1 for key in state["critics"] if key.startswith("body.net.") and key.endswith(".weight") and state["critics"][key].dim() == 3)
    actor_width = state["actors"]["body.net.1.weight"].shape[1]
    # The actor's own inputs: all but what only the critics see (`--critic-inputs`).
    seen = state["actors"]["body.net.0.norm.running_mean"].shape[0]
    learner = xqc.Learner(1, obs, act, [0.995], 1000, device, width, depth, actor_width=actor_width, critic_only=obs - seen)
    learner.graphs = False
    learner.load_state({key: value for key, value in state.items() if key != "buffers"}, [0])
    learner.critics.eval()
    learner.targets.eval()
    learner.actors.eval()
    # The newest moments, which the AI as saved played.
    newest = torch.arange(max(0, n - samples), n)
    take = lambda name: buffer[name][newest].float().to(device).unsqueeze(0)
    s, a, r, s2, done = take("s"), take("a"), take("r"), take("s2"), take("d")
    count, _, m2 = state["ret"][0]
    scale = 1.0 / math.sqrt(m2 / count + 1e-8)
    atoms = learner.atoms
    with torch.no_grad():
        x = torch.cat([s, a], -1).repeat_interleave(2, dim=0)
        critic_outs, last = hidden(learner.critics.body.net, x)
        probs = F.softmax(learner.critics.head(last), dim=-1)
        value = (probs * atoms).sum(-1)
        edge_low = probs[..., :2].sum(-1)
        edge_high = probs[..., -2:].sum(-1)
        # The target as the update forms it, before the projection clips it.
        mean2, _ = learner.actors(s2)
        x2 = torch.cat([s2, torch.tanh(mean2)], -1).repeat_interleave(2, dim=0)
        next_value = (F.softmax(learner.targets(x2), dim=-1) * atoms).sum(-1).min(0).values
        target = r * scale + 0.995 * (1.0 - done) * next_value
        past = ((target > xqc.V_MAX) | (target < xqc.V_MIN)).float().mean()
        actor_outs, last_actor = hidden(learner.actors.body.net, s[..., :seen])
        mean = learner.actors.mean(last_actor)
        log_std = learner.actors.log_std(last_actor)
        drifts = norm_drift(learner.actors.body.net, s[..., :seen])
    alpha = float(state["log_alpha"][0].exp())
    print(
        f"== {run.name}: {n:,} moments in the buffer, the newest {len(newest):,} read"
        + (f"; the critics also see {obs - seen} numbers the AI does not (--critic-inputs)" if obs > seen else "")
    )
    print(f"  reward scale 1/{1.0 / scale:.1f} (the discounted return's spread), mean return {state['ret'][0][1]:.1f}; temperature {alpha:.2e}")
    print(
        f"  critic values (scale {xqc.V_MIN:g} to {xqc.V_MAX:g}): mean {float(value.mean()):.2f}, 10% {float(value.quantile(0.1)):.2f}, "
        f"90% {float(value.quantile(0.9)):.2f}; probability in the two top atoms {float(edge_high.mean()):.1%}, the two bottom {float(edge_low.mean()):.1%}"
    )
    print(f"  bootstrapped targets past the scale's ends before clipping: {float(past):.1%}")
    print(f"  dormant units, critic layers: {', '.join(f'{share:.0%}' for share in dormant(critic_outs))}; actor layers: {', '.join(f'{share:.0%}' for share in dormant(actor_outs))}")
    print(
        f"  actor: means past tanh 0.96 {float((mean.abs() > 2.0).float().mean()):.1%}; spread before the tanh "
        f"{float(log_std.clamp(-20, 2).exp().mean()):.3f} (log {float(log_std.mean()):.2f})"
    )
    print(drift_line(drifts))

    # The entropy as the update measures it (`xqc.Actors.sample`), output by
    # output: each moment's own sampled action's log-probability.
    mean, log_std = mean[0], log_std[0].clamp(-10.0, 2.0)
    std = log_std.exp()
    u = mean + std * torch.randn_like(mean)
    log_prob = -0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)
    entropy = -(log_prob - 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u)))
    names = ACTION_NAMES[:act] if act <= len(ACTION_NAMES) else [f"output {j}" for j in range(act)]
    seen_names, fight, toes_seen = input_names(seen, act)
    dead = [j for j in TOE_OUTPUTS if j < act and not toes_seen]
    names = [f"{name} (unread)" if j in dead else name for j, name in enumerate(names)]
    total = float(entropy.mean(0).sum())
    dead_share = float(entropy[:, dead].mean(0).sum()) if dead else 0.0
    print(
        f"  entropy {total:+.2f} nats against XQC's target {-0.5 * act:+.1f} (-0.5 an action)"
        + (f"; the toes' two places, which stiff feet never read, {dead_share:+.2f} of it" if dead else "")
    )
    if actions:
        a = torch.tanh(mean)
        standing = s[0, :, fight - len(TAIL_NAMES)] > 0.5 if fight - len(TAIL_NAMES) >= 0 else torch.zeros(len(a), dtype=torch.bool, device=a.device)
        for label, rows in (("all moments read", slice(None)), (f"standing ({int(standing.sum()):,} of them)", standing)):
            if isinstance(rows, torch.Tensor) and not bool(rows.any()):
                continue
            print(f"  each output, {label}: deterministic action median [5%, 95%], share past 0.9, tanh's slope there, noise, entropy")
            for line in action_lines(a[rows].float().cpu(), std[rows].float().cpu(), entropy[rows].float().cpu(), names):
                print(line)
    if inputs:
        live = [j for j in range(act) if j not in dead]
        spread = s[0].std(0)
        with torch.no_grad():
            base = learner.actors.deterministic(s)[0][:, live]
            pulls = []
            for i in range(seen):
                nudged = s.clone()
                nudged[..., i] += spread[i]
                moved = learner.actors.deterministic(nudged)[0][:, live]
                pulls.append(float(((moved - base) ** 2).mean().sqrt()))
        order = sorted(range(seen), key=lambda i: -pulls[i])
        print(f"  inputs moving the actions most (each nudged by its own spread, the RMS change of the {len(live)} outputs read):")
        print("    " + "; ".join(f"{seen_names[i]} {pulls[i]:.3f}" for i in order[:12]))
        if fight < seen:
            own = ", ".join(f"{ACTION_NAMES[j] if j < len(ACTION_NAMES) else j} {pulls[fight + j]:.3f}" for j in range(seen - fight))
            print(f"    its own last action: {own}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, action="append", required=True, help="a one-AI run's folder (repeat for several)")
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--actions", action="store_true", help="each output's action, tanh's slope, noise and entropy, standing and in all")
    parser.add_argument("--inputs", action="store_true", help="how far each input moves the actions")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    for run in args.run:
        check(run, args.samples, device, args.actions, args.inputs)


if __name__ == "__main__":
    main()
