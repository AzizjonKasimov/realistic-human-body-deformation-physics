"""What makes a one-AI run's aims zigzag from one action to the next: how
its actor answers its own last action, which it sees (`--last-action`), and
which of its inputs carry the zigzag.

    python tools\\motion\\action_feedback.py --run output\\movement_ai\\fixed20 [--samples 4096]

From the run's `learner.pt` (its networks and buffer) it takes moments in a
row whose moment before is known (`s0`, `v0` 1) and whose next does not end
a try, and plays the actor on them as the game does: each moment's last
action is the AI's own deterministic one at the moment before, not the
noisy one practice stored. Then:

- the loop through its last action: the change of each aim for a change of
  each aim it took last (the actor's Jacobian over those inputs, the toes'
  unread aims left out), and that matrix's eigenvalues. An eigenvalue below
  0 sends an aim back the other way at the next action; one below -1 makes
  it flip back and forth every action by itself, the body aside;
- the zigzag over three moments (a2 - 2 a1 + a0) split by what the AI sees:
  each input's part of each step's change (integrated gradients along the
  way from one moment to the next, `--steps` points), the two steps' parts
  differenced, and each group's share of the zigzag (its part projected on
  the whole), for the biggest quarter of zigzags and for all.

Read-only: it loads the run and writes nothing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from critic_ridges import load
from learner_health import input_names
from one_ai import TOE_AIMS

GROUPS = [
    ("its own last action", lambda name: name.startswith("its last")),
    ("the key and the move", lambda name: name in ("stand", "advance", "retreat", "jab", "cross", "move's age")),
    ("the other fighter", lambda name: name in ("other there", "jaw forward", "jaw up")),
    ("its joints' and body's speeds", lambda name: "speed" in name or name.endswith("ing")),
    ("its feet and fists", lambda name: "foot" in name or "fist" in name),
    ("its joints' angles and its lean", lambda name: True),
]


def group_of(name: str) -> str:
    return next(group for group, test in GROUPS if test(name))


def jacobian(actor, s: torch.Tensor, live: list) -> torch.Tensor:
    """d(action)/d(input) for each moment: [B, len(live), inputs]."""
    s = s.detach().clone().requires_grad_(True)
    rows = []
    with torch.enable_grad():
        a = actor.deterministic(s.unsqueeze(0))[0]
        for j in live:
            (g,) = torch.autograd.grad(a[:, j].sum(), s, retain_graph=True)
            rows.append(g)
    return torch.stack(rows, 1)


def parts(actor, start: torch.Tensor, end: torch.Tensor, live: list, steps: int) -> torch.Tensor:
    """Each input's part of the change in the aims from `start` to `end`
    (integrated gradients): [B, len(live), inputs], summing over inputs to
    about the whole change."""
    total = torch.zeros(len(start), len(live), start.shape[1], device=start.device)
    for k in range(steps):
        t = (k + 0.5) / steps
        total += jacobian(actor, start + t * (end - start), live)
    return total / steps * (end - start).unsqueeze(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, required=True, help="a one-AI run's folder, with its learner.pt")
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=8, help="points along each step for integrated gradients")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    learner, buffer = load(args.run, device)
    actor = learner.actors
    seen = actor.inputs
    act = buffer["a"].shape[1]
    names, fight, _ = input_names(seen, act)
    if fight >= seen:
        raise SystemExit("this AI does not see its own last action")
    last = list(range(fight, fight + act))
    live = [j for j in range(act) if j not in TOE_AIMS]

    usable = torch.nonzero((buffer["v0"] > 0.5) & (buffer["d"] < 0.5)).squeeze(1)
    picked = usable[-args.samples :]
    take = lambda name: buffer[name][picked].float().to(device)[:, :seen]  # noqa: E731
    s0, s1, s2 = take("s0"), take("s"), take("s2")
    with torch.no_grad():
        a0 = actor.deterministic(s0.unsqueeze(0))[0]
        s1[:, last] = a0
        a1 = actor.deterministic(s1.unsqueeze(0))[0]
        s2[:, last] = a1
        a2 = actor.deterministic(s2.unsqueeze(0))[0]

    # The loop through the last action, at the middle moment.
    loop = jacobian(actor, s1, live)[:, :, [last[j] for j in live]]
    eigen = torch.linalg.eigvals(loop.double().cpu()).real
    lowest = eigen.min(1).values
    q = lambda x, p: float(torch.quantile(x.float(), p))  # noqa: E731
    print(f"{args.run.name}: {len(picked)} moments in a row from its buffer, played as the game plays them")
    print("the loop through its own last action (eigenvalues of d aim / d last aim, real parts):")
    print(f"  the most negative: median {q(lowest, 0.5):+.2f} [5% {q(lowest, 0.05):+.2f}, 95% {q(lowest, 0.95):+.2f}]; "
          f"moments with one below -0.5: {float((lowest < -0.5).float().mean()):.0%}, below -1 (flips by itself): {float((lowest < -1.0).float().mean()):.0%}")
    diagonal = torch.diagonal(loop, dim1=1, dim2=2)
    print("  each aim's answer to its own last value (the diagonal), median: "
          + "; ".join(f"{('lower back', 'middle back', 'neck', 'head', 'lead shoulder', 'lead elbow', 'lead wrist', 'lead hip', 'lead knee', 'lead ankle', 'rear shoulder', 'rear elbow', 'rear wrist', 'rear hip', 'rear knee', 'rear ankle', 'lead toes', 'rear toes', 'pelvis turn', 'chest turn')[j]} {float(diagonal[:, i].median()):+.2f}"
                      for i, j in enumerate(live)))

    zigzag = (a2 - 2.0 * a1 + a0)[:, live]
    size = zigzag.pow(2).mean(1).sqrt()
    first = parts(actor, s0, s1, live, args.steps)
    second = parts(actor, s1, s2, live, args.steps)
    each = second - first  # [B, live, inputs]
    whole = each.sum(2)
    groups = [group for group, _ in GROUPS]
    by_group = torch.zeros(len(picked), len(live), len(groups), device=device)
    for i, name in enumerate(names[:seen]):
        by_group[:, :, groups.index(group_of(name))] += each[:, :, i]
    share = (by_group * zigzag.unsqueeze(2)).sum(1) / zigzag.pow(2).sum(1, keepdim=True).clamp_min(1e-12)
    biggest = torch.argsort(size)[-len(picked) // 4 :]
    covered = float(((whole - zigzag).pow(2).sum() / zigzag.pow(2).sum()).sqrt())
    print(f"the zigzag over three moments split by what the AI sees (integrated gradients, {args.steps} points; "
          f"what they leave unexplained {covered:.0%} of it):")
    print(f"  {'':>34} {'biggest quarter':>16} {'all':>8}")
    for g, group in enumerate(groups):
        print(f"  {group:>34} {float(share[biggest, g].mean()):16.0%} {float(share[:, g].mean()):8.0%}")


if __name__ == "__main__":
    main()
