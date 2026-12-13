"""How hard each extra term of the one AI's actor loss would pull on its
weights, against the actor's own loss (XQC's), on a run's own buffer: so that
a weight such as `--aim-smooth` or `--lcp` is chosen by measurement, not by
guess (the LCP weight of run retrain2 and the Grad-CAPS weight of run
smooth5j were set this way, the first by a throwaway script).

    python tools\\motion\\loss_pull.py --run output\\movement_ai\\effort5j

For a run whose `learner.pt` kept its buffer, it reads up to `--samples`
moments whose moment before is in the buffer too (a moment's state is the
state its moment before led to), and prints:

- the gradient norm on the actor's weights of its own loss (alpha times the
  log-probability less the critics' value of a sampled action);
- the same for each term at weight 1: Grad-CAPS's zigzag over three moments
  (`--aim-smooth`, the order 2 default), CAPS's squared change over two
  (`--aim-smooth-order 1`), each with the punching arm and the first actions
  after a key left out as training leaves them out (`one_ai.aim_smoothing`),
  and LCP's squared Jacobian of the played action (`--lcp`), over everything
  the AI sees and over its body's readings alone (`--lcp-free-keys`);
- the weight at which each pulls as hard as the actor's own loss;
- how much the run's AI zigzags and changes its aims an action now, joint
  group by group, in action units (-1 to 1 spans a joint's range).

Read-only: it loads the run's networks and buffer and writes nothing.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import one_ai
import xqc

GROUPS = {"trunk": [0, 1, 18, 19], "neck and head": [2, 3], "arms": [4, 5, 6, 10, 11, 12], "legs": one_ai.LEG_AIMS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, required=True, help="a one-AI run's folder, its learner.pt holding its buffer")
    parser.add_argument("--samples", type=int, default=1024, help="moments to measure on")
    parser.add_argument("--legs", type=float, default=1.0, help="the legs' share of the smoothing's weight (--aim-smooth-legs)")
    parser.add_argument("--key", type=int, default=0, help="actions after a key's first on which every joint is free (--aim-smooth-key)")
    parser.add_argument("--punch-body", type=float, default=0.25, help="the trunk's and legs' share while a punch goes out (--aim-smooth-punch-body)")
    parser.add_argument("--scale", type=float, default=0.1, help="how far a move one way goes before it is no zigzag (--aim-smooth-scale)")
    parser.add_argument("--no-last-action", action="store_true", help="the run's AI did not see its last action")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    state = torch.load(args.run / "learner.pt", map_location="cpu", weights_only=False)["learner"]
    if "buffers" not in state:
        raise SystemExit(f"{args.run / 'learner.pt'} kept no buffer")
    buffer = state["buffers"][0]
    s_all, s2_all = buffer["s"], buffer["s2"]
    n, obs = s_all.shape
    act = buffer["a"].shape[1]
    led_to = {s2_all[i].numpy().tobytes(): i for i in range(n)}
    pairs = [(led_to[key], j) for j in range(n) if (key := s_all[j].numpy().tobytes()) in led_to]
    print(f"{args.run.name}: {n:,} moments, {obs} inputs, {act} actions; {len(pairs):,} with their moment before ({len(pairs) / max(n, 1):.0%})")
    if not pairs:
        raise SystemExit("no moment's moment before is in the buffer")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    asked = SimpleNamespace(
        aim_smooth=1.0,
        aim_smooth_legs=args.legs,
        aim_smooth_key=args.key,
        aim_smooth_punch_body=args.punch_body,
        aim_smooth_scale=args.scale,
        aim_smooth_order=2,
        last_action=not args.no_last_action,
    )
    smoothing = one_ai.aim_smoothing(asked, obs, act)
    learner = xqc.Learner(1, obs, act, [0.995], 1000, device, **smoothing)
    learner.graphs = False
    learner.load_state({key: value for key, value in state.items() if key != "buffers"}, [0])
    learner.critics.eval()
    for parameter in learner.critics.parameters():
        parameter.requires_grad_(False)

    pick = np.random.default_rng(args.seed).choice(len(pairs), size=min(args.samples, len(pairs)), replace=False)
    first = torch.as_tensor([pairs[k][0] for k in pick])
    second = torch.as_tensor([pairs[k][1] for k in pick])
    on = lambda tensor: tensor.float().to(device).unsqueeze(0)
    s0, s, s2, done = on(s_all[first]), on(s_all[second]), on(s2_all[second]), on(buffer["d"][second])
    batch = s.shape[1]
    weights = [parameter for parameter in learner.actors.parameters() if parameter.requires_grad]

    def pull(loss) -> float:
        grads = torch.autograd.grad(loss, weights, allow_unused=True, retain_graph=True)
        return float(torch.sqrt(sum((grad**2).sum() for grad in grads if grad is not None)))

    # The actor's own loss, as `xqc.Learner._step` has it.
    alpha = learner.log_alpha.exp().detach().unsqueeze(1)
    action, log_prob = learner.actors.sample(s)
    x = torch.cat([s, action], -1).repeat_interleave(2, dim=0)
    q = (F.softmax(learner.critics(x), dim=-1) * learner.atoms).sum(-1).view(1, 2, batch).min(1).values
    own = pull((alpha * log_prob - q).mean(-1).sum())

    three = learner.actors.deterministic(torch.cat([s0, s, s2], 1))
    before, now, after = three[:, :batch], three[:, batch : 2 * batch], three[:, 2 * batch :]
    triple = learner.smooth_triple_weights(s0, s, s2)
    both = learner.smooth_mask(s0, s) * learner.smooth_mask(s, s2)
    zigzag = learner.zigzag_price(before, now, after)
    grad_caps = pull(((zigzag * triple).sum(-1) * (1.0 - done)).mean(-1).sum())
    change = ((now - before) ** 2 * learner.smooth_pair_weights(s0, s)).sum(-1)
    caps = pull((change * (1.0 - done)).mean(-1).sum())
    seen = learner.actors.body.net[0](s)
    played = torch.tanh(learner.actors.mean(learner.actors.body.net[1:](seen)))
    jacobian = torch.autograd.grad((played * torch.randn_like(played)).sum(), seen, create_graph=True)[0]
    lcp = pull(jacobian.pow(2).sum(-1).mean(-1).sum())
    # The same on the body's readings alone (`--lcp-free-keys`).
    free = one_ai.lcp_free_inputs(SimpleNamespace(lcp_free_keys=True, set=[], last_action=not args.no_last_action), obs, act)
    body_only = torch.ones(jacobian.shape[-1], device=device)
    body_only[free] = 0.0
    lcp_body = pull((jacobian * body_only).pow(2).sum(-1).mean(-1).sum())

    print(f"pull on the actor's weights (gradient norm): its own loss {own:.4f}")
    for name, flag, value in (
        ("Grad-CAPS, the zigzag over three moments", "--aim-smooth", grad_caps),
        ("CAPS, the squared change over two", "--aim-smooth with --aim-smooth-order 1", caps),
        ("LCP, the squared Jacobian of the played action", "--lcp", lcp),
        ("LCP on the body's readings alone", "--lcp with --lcp-free-keys", lcp_body),
    ):
        print(f"  {name}, at weight 1: {value:.4f}; as hard as its own loss at {flag} {own / max(value, 1e-12):.4g}")
    with torch.no_grad():
        print("the run's AI now (action units; the punching arm and the first actions after a key left out):")
        for name, joints in GROUPS.items():
            joints = [joint for joint in joints if joint < act]
            mask = both[0][:, joints]
            zig = (after - 2.0 * now + before)[0][:, joints].abs()
            moved = (now - before)[0][:, joints].abs()
            way = (after - before)[0][:, joints].abs()[mask > 0]
            quantiles = torch.quantile(way, torch.tensor([0.5, 0.9, 0.99], device=way.device)).tolist() if way.numel() else [0.0] * 3
            print(
                f"  {name:>13}: zigzag {float((zig * mask).sum() / mask.sum()):.3f}, change an action {float((moved * mask).sum() / mask.sum()):.3f}, "
                f"way over three moments {quantiles[0]:.3f} / {quantiles[1]:.3f} / {quantiles[2]:.3f} (median / 90% / 99%), "
                f"counted on {float(mask.mean()):.0%} of its joints' moments"
            )


if __name__ == "__main__":
    main()
