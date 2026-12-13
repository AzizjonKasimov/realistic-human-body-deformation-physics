"""Whether a one-AI run's critics hold several hills of good actions that its
actor hops between from one moment to the next: in an actor-critic learner
the critic's best action can jump between ridges as the state changes a
little, and the actor follows it, which a price on the actor's own aims
leaves in place (POISE, Lee, Kim and Hwang 2026, arXiv 2611.31835).

    python tools\\motion\\critic_ridges.py --run output\\movement_ai\\fixed20 [--samples 4096] [--chart OUT.png]

From the run's `learner.pt` (its networks and buffer, saved at the run's
end) it takes the newest moments whose moment before is known (`s0`, `v0`
1: the same fighter, one action before, in the same try) and whose next
does not end a try, and plays the actor as the game does (`deterministic`,
its batch norm on its running statistics) at the three moments in a row:
a0, a1 and a2. For the AI's jump from a1 to a2 it reads the critics' value
(the lower of the two, as the actor's loss reads it) along the line through
the two aims, at a1's moment and at a2's, and asks:

- whether the line dips between a1 and a2 below both ends by at least
  `--dip` of the value's spread along it (a valley: two hills, not one),
  at either moment and at both;
- whether each moment's critic rates its own aim above the other (the
  preference flips between the two moments), and where along the line its
  best value lies;
- the same for a line as long as the jump from a1 in a random direction
  (how bumpy the critic is anyway).

It compares the AI's biggest zigzags (the top quarter of `a2 - 2 a1 + a0`,
root mean square over the aims, the toes' unread ones left out) with its
smallest quarter. With `--chart`, the shares and a few of the biggest
zigzags' lines as a picture. Read-only: it writes nothing but the chart.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import xqc
from one_ai import TOE_AIMS

# Along the line from a1 (0) to a2 (1), and a quarter of the jump beyond
# each end.
GRID = np.linspace(-0.25, 1.25, 31)
AT_A1, AT_A2 = 5, 25


def load(run: Path, device: torch.device):
    """The run's learner, its networks as saved, and its buffer."""
    state = torch.load(run / "learner.pt", map_location="cpu", weights_only=False)["learner"]
    buffer = state["buffers"][0]
    obs = buffer["s"].shape[1]
    act = buffer["a"].shape[1]
    width = state["critics"]["body.net.1.weight"].shape[1]
    depth = sum(1 for key in state["critics"] if key.startswith("body.net.") and key.endswith(".weight") and state["critics"][key].dim() == 3)
    actor_width = state["actors"]["body.net.1.weight"].shape[1]
    seen = state["actors"]["body.net.0.norm.running_mean"].shape[0]
    learner = xqc.Learner(1, obs, act, [0.995], 1000, device, width, depth, actor_width=actor_width, critic_only=obs - seen)
    learner.graphs = False
    learner.load_state({key: value for key, value in state.items() if key != "buffers"}, [0])
    learner.critics.eval()
    learner.actors.eval()
    return learner, buffer


def _values(learner, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """The lower of the two critics' expected values of aims `a` [N, act]
    at moments `s` [N, obs]."""
    x = torch.cat([s, a], -1).unsqueeze(0).repeat_interleave(2, dim=0)
    probs = F.softmax(learner.critics(x), dim=-1)
    return (probs * learner.atoms).sum(-1).min(0).values


@torch.no_grad()
def values(learner, s: torch.Tensor, a: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
    """`_values` in chunks, without gradients."""
    return torch.cat([_values(learner, s[at : at + chunk], a[at : at + chunk]) for at in range(0, len(s), chunk)])


def slope(learner, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Which way the critics' value rises fastest from aims `a` at moments
    `s`: its gradient over the aims [N, act], the way the actor's loss
    pushes the aims."""
    a = a.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        (gradient,) = torch.autograd.grad(_values(learner, s, a).sum(), a)
    return gradient


def cosine(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (x * y).sum(1) / (x.norm(dim=1) * y.norm(dim=1)).clamp_min(1e-12)


@torch.no_grad()
def along(learner, s: torch.Tensor, a1: torch.Tensor, way: torch.Tensor) -> torch.Tensor:
    """The values at moments `s` [B, obs] along `a1 + t way` for each t of
    `GRID`, aims kept within -1 to 1: [B, len(GRID)]."""
    t = torch.as_tensor(GRID, dtype=a1.dtype, device=a1.device)
    aims = (a1[:, None, :] + t[None, :, None] * way[:, None, :]).clamp(-1.0, 1.0)
    moments = s[:, None, :].expand(-1, len(GRID), -1)
    return values(learner, moments.reshape(-1, s.shape[1]), aims.reshape(-1, a1.shape[1])).view(len(s), len(GRID))


def valleys(f: torch.Tensor, dip: float) -> torch.Tensor:
    """Whether each line dips between its two ends (t 0 and 1) below both
    by at least `dip` of its whole spread along the grid."""
    ends = torch.minimum(f[:, AT_A1], f[:, AT_A2])
    low = f[:, AT_A1 : AT_A2 + 1].min(1).values
    spread = (f.max(1).values - f.min(1).values).clamp_min(1e-9)
    return (ends - low) >= dip * spread


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, required=True, help="a one-AI run's folder, with its learner.pt")
    parser.add_argument("--samples", type=int, default=4096, help="the newest moments with their moment before known")
    parser.add_argument("--dip", type=float, default=0.05, help="a valley's least depth, as a share of the value's spread along the line")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chart", help="also draw the result, to this PNG")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    learner, buffer = load(args.run, device)
    if "v0" not in buffer:
        raise SystemExit("the buffer keeps no moment before (a run without --aim-smooth's three moments)")

    usable =torch.nonzero((buffer["v0"] > 0.5) & (buffer["d"] < 0.5)).squeeze(1)
    if len(usable) == 0:
        raise SystemExit("no moment in the buffer has its moment before known")
    picked = usable[-args.samples :]
    take = lambda name: buffer[name][picked].float().to(device)  # noqa: E731
    s0, s1, s2 = take("s0"), take("s"), take("s2")
    with torch.no_grad():
        a0, a1, a2 = (learner.actors.deterministic(s.unsqueeze(0))[0] for s in (s0, s1, s2))
    read = torch.ones(a1.shape[1], dtype=torch.bool, device=device)
    read[[toe for toe in TOE_AIMS if toe < a1.shape[1]]] = False
    zigzag = (a2 - 2.0 * a1 + a0)[:, read].pow(2).mean(1).sqrt()
    jump = a2 - a1

    at_a1 = along(learner, s1, a1, jump)
    at_a2 = along(learner, s2, a1, jump)
    noise = torch.randn_like(jump) * read
    random_way = noise / noise.norm(dim=1, keepdim=True).clamp_min(1e-9) * jump.norm(dim=1, keepdim=True)
    random_line = along(learner, s1, a1, random_way)
    # The critics' slope at a1 at its own moment and at the next (PAVE's and
    # POISE's change of the action gradient across a transition), the toes'
    # unread aims left out.
    slope1 = slope(learner, s1, a1)[:, read]
    slope2 = slope(learner, s2, a1)[:, read]
    turns = cosine(slope1, slope2)
    follows = cosine(jump[:, read], slope2)
    # How much value the jump puts at stake, at a1's moment, against how
    # much the value of what the AI does changes from moment to moment.
    stake = (at_a1[:, AT_A2] - at_a1[:, AT_A1]).abs()
    stake_random = (random_line[:, AT_A2] - random_line[:, AT_A1]).abs()
    spread = at_a1[:, AT_A1].std()

    quarter = len(picked) // 4
    order = torch.argsort(zigzag)
    groups = {"biggest zigzags": order[-quarter:], "smallest zigzags": order[:quarter]}
    t = torch.as_tensor(GRID, device=device)
    rows = {}
    for name, members in groups.items():
        f1, f2, fr = at_a1[members], at_a2[members], random_line[members]
        v1, v2, vr = valleys(f1, args.dip), valleys(f2, args.dip), valleys(fr, args.dip)
        prefers_own = (f1[:, AT_A1] > f1[:, AT_A2]) & (f2[:, AT_A2] > f2[:, AT_A1])
        best1 = t[f1.argmax(1)]
        best2 = t[f2.argmax(1)]
        rows[name] = {
            "the zigzag, action units (root mean square)": float(zigzag[members].median()),
            "the jump a1 to a2, action units (root mean square)": float(jump[members][:, read].pow(2).mean(1).sqrt().median()),
            "a valley between a1 and a2 at a1's moment": float(v1.float().mean()),
            "a valley at a2's moment": float(v2.float().mean()),
            "a valley at both moments": float((v1 & v2).float().mean()),
            "each moment's critic prefers its own aim": float(prefers_own.float().mean()),
            "a1's moment: the best value within 0.1 of a1": float(((best1 - 0.0).abs() <= 0.1).float().mean()),
            "a2's moment: the best value within 0.1 of a2": float(((best2 - 1.0).abs() <= 0.1).float().mean()),
            "a random way as long: a valley at a1's moment": float(vr.float().mean()),
            "a1's moment: the best value past either end of the line": float(((best1 <= -0.2) | (best1 >= 1.2)).float().mean()),
            "the slope at a1, a1's moment against a2's: cosine (median)": float(turns[members].median()),
            "the slope turned back (cosine below 0)": float((turns[members] < 0).float().mean()),
            "the jump a1 to a2 against a2's moment's slope: cosine (median)": float(follows[members].median()),
            "the jump went uphill at a2's moment (cosine above 0)": float((follows[members] > 0).float().mean()),
            "value at stake in the jump, a1's moment (median)": float(stake[members].median()),
            "the same, as a share of the value's spread over moments": float((stake[members] / spread).median()),
            "value at stake in a random change as big (median)": float(stake_random[members].median()),
        }
    print(f"{args.run.name}: {len(picked)} moments in a row from the newest of {len(usable)} usable in its buffer; "
          f"a valley at least {args.dip:.0%} of the value's spread along the line")
    names = list(groups)
    print(f"{'':>56} " + " ".join(f"{name:>17}" for name in names))
    for key in rows[names[0]]:
        cells = []
        for name in names:
            value = rows[name][key]
            if "action units" in key or "(median)" in key:
                cells.append(f"{value:17.3f}")
            else:
                cells.append(f"{value:17.1%}" if "spread" in key else f"{value:17.0%}")
        print(f"{key:>56} " + " ".join(cells))

    if args.chart:
        draw(args.chart, args.run.name, rows, at_a1[order[-6:]].cpu().numpy(), at_a2[order[-6:]].cpu().numpy())


def draw(out: str, run: str, rows: dict, lines1: np.ndarray, lines2: np.ndarray) -> None:
    """The shares for the biggest and smallest zigzags, and six of the
    biggest zigzags' lines at both moments."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, big, small, other = "#333333", "#d1462f", "#9fb8d8", "#2a7bde"
    shown = [
        ("a valley at both moments", "two hills, seen\nat both moments"),
        ("each moment's critic prefers its own aim", "preference flips\nbetween the moments"),
        ("a random way as long: a valley at a1's moment", "a valley on a\nrandom line"),
    ]
    figure = plt.figure(figsize=(13, 5.6))
    left = figure.add_axes([0.05, 0.14, 0.33, 0.72])
    x = np.arange(len(shown))
    for offset, (name, colour) in zip((-0.2, 0.2), (("biggest zigzags", big), ("smallest zigzags", small))):
        heights = [rows[name][key] * 100 for key, _ in shown]
        bars = left.bar(x + offset, heights, 0.38, color=colour, label=f"the AI's {name}")
        for bar, height in zip(bars, heights):
            left.text(bar.get_x() + bar.get_width() / 2, height + 1, f"{height:.0f}%", ha="center", fontsize=9, color=ink)
    left.set_xticks(x, [label for _, label in shown], fontsize=9, color=ink)
    left.set_ylim(0, 115)
    left.set_ylabel("% of the AI's jumps", fontsize=9, color=ink)
    left.set_title("Does the AI hop between two hills?", fontsize=10.5, color=ink, loc="left")
    left.legend(frameon=False, fontsize=9, loc="upper right")
    for side in ("top", "right"):
        left.spines[side].set_visible(False)
    for k in range(6):
        ax = figure.add_axes([0.45 + (k % 3) * 0.185, 0.52 - (k // 3) * 0.4, 0.16, 0.32])
        for line, colour, label in ((lines1[k], other, "at a1's moment"), (lines2[k], big, "at a2's moment")):
            ax.plot(GRID, line - line.max(), color=colour, lw=1.8, label=label)
        ax.axvline(0.0, color="#bbbbbb", lw=0.8)
        ax.axvline(1.0, color="#bbbbbb", lw=0.8)
        ax.set_xticks([0, 1], ["a1", "a2"], fontsize=8)
        ax.tick_params(labelsize=7, colors=ink)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if k == 0:
            ax.legend(frameon=False, fontsize=7, loc="lower center")
    figure.text(0.45, 0.9, "Six of the biggest zigzags: the critic's value along the jump (0 = its best on the line)",
                fontsize=10.5, color=ink)
    figure.suptitle(f"{run}: the critic's values along the AI's jumps from one moment to the next", fontsize=12, color=ink, x=0.01, ha="left")
    figure.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
