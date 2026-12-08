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
  it, which this shows as a large shift and a variance ratio far from 1.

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


def check(run: Path, samples: int, device: torch.device) -> None:
    state = torch.load(run / "learner.pt", map_location="cpu", weights_only=False)["learner"]
    buffer = state["buffers"][0]
    n, obs = buffer["s"].shape
    act = buffer["a"].shape[1]
    width = state["critics"]["body.net.1.weight"].shape[1]
    depth = sum(1 for key in state["critics"] if key.startswith("body.net.") and key.endswith(".weight") and state["critics"][key].dim() == 3)
    actor_width = state["actors"]["body.net.1.weight"].shape[1]
    learner = xqc.Learner(1, obs, act, [0.995], 1000, device, width, depth, actor_width=actor_width)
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
        actor_outs, last_actor = hidden(learner.actors.body.net, s)
        mean = learner.actors.mean(last_actor)
        log_std = learner.actors.log_std(last_actor)
        drifts = norm_drift(learner.actors.body.net, s)
    alpha = float(state["log_alpha"][0].exp())
    print(f"== {run.name}: {n:,} moments in the buffer, the newest {len(newest):,} read")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, action="append", required=True, help="a one-AI run's folder (repeat for several)")
    parser.add_argument("--samples", type=int, default=4096)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for run in args.run:
        check(run, args.samples, device)


if __name__ == "__main__":
    main()
