"""Writes a trained XQC AI as the engine reads it (`rp::training::Policy`).

    python tools/motion/export_policy.py output/movement_ai/RUN --out src/trained/MOVE.bin [--checkpoint N] [--clip MOVE]
    python tools/motion/export_policy.py output/movement_ai/RUN --all --out src/trained

`train.py` writes each move it trained this way itself, into the run's
`ais` folder; `--all` writes them from a saved policy.

The actor's batch norms, which in play only scale and shift by what they
learned, are folded into its linear layers, so the engine runs a plain
network: linear layers with ReLU between them, then tanh, the action
without exploration's noise (`xqc.Actor.deterministic`). The file also
keeps the actor's own answers to a few inputs, so the engine's test can
check that it computes the same actions.

The file, little-endian: b"RPAI", version 1, inputs, outputs, the layer
count (u32 each); for each layer its outputs and inputs (u32), its weights
row by row and its biases (f32); then the example count (u32) and each
example's inputs and the actor's action (f32).
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xqc  # noqa: E402

# Inputs the stored answers are for: no input, then random ones.
EXAMPLES = 8


@torch.no_grad()
def folded_layers(actor: xqc.Actor) -> list[tuple[np.ndarray, np.ndarray]]:
    """The actor's mean as plain linear layers (weights, biases), its batch
    norms folded in."""
    body = list(actor.body)
    norm = body[0]
    # The input's batch norm: x' = scale * x + shift.
    scale = (norm.weight / torch.sqrt(norm.running_var + norm.eps)).double()
    shift = (norm.bias.double() - norm.running_mean.double() * scale)
    layers = []
    for at in range(1, len(body), 3):
        linear, norm = body[at], body[at + 1]
        weight = linear.weight.double()
        # The linear layer has no bias of its own; it takes the last shift.
        w = weight * scale[None, :]
        b = weight @ shift
        # Its batch norm: y = s * (z - mean) + beta.
        s = norm.weight.double() / torch.sqrt(norm.running_var.double() + norm.eps)
        w = w * s[:, None]
        b = (b - norm.running_mean.double()) * s + norm.bias.double()
        layers.append((w.numpy(), b.numpy()))
        scale = torch.ones(w.shape[0], dtype=torch.float64)
        shift = torch.zeros(w.shape[0], dtype=torch.float64)
    layers.append((actor.mean.weight.double().numpy(), actor.mean.bias.double().numpy()))
    return layers


def run_folded(layers, inputs: np.ndarray) -> np.ndarray:
    x = inputs.astype(np.float64)
    for at, (w, b) in enumerate(layers):
        x = x @ w.T + b
        if at < len(layers) - 1:
            x = np.maximum(x, 0.0)
    return np.tanh(x)


def write_policy(state: dict, obs: int, act: int, out: Path) -> str:
    """Writes one actor (an `xqc.Actor` state dict) as the engine reads it;
    gives a line saying what was written."""
    actor = xqc.Actor(obs, act, state["body.1.weight"].shape[0])
    actor.load_state_dict(state)
    actor.eval()
    layers = folded_layers(actor)

    random = np.random.default_rng(0)
    inputs = np.concatenate([np.zeros((1, obs)), random.normal(size=(EXAMPLES - 1, obs))]).astype(np.float32)
    with torch.no_grad():
        actions = actor.deterministic(torch.from_numpy(inputs)).numpy()
    folded = run_folded(layers, inputs)
    worst = float(np.abs(folded - actions).max())
    if worst > 1e-4:
        raise SystemExit(f"the folded network differs from the actor by {worst:.2g}")

    data = bytearray(b"RPAI")
    data += struct.pack("<4I", 1, obs, act, len(layers))
    for w, b in layers:
        data += struct.pack("<2I", *w.shape)
        data += w.astype("<f4").tobytes()
        data += b.astype("<f4").tobytes()
    data += struct.pack("<I", len(inputs))
    for x, a in zip(inputs, actions):
        data += x.astype("<f4").tobytes()
        data += a.astype("<f4").tobytes()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(data))
    return (
        f"{len(layers)} layers, {obs} inputs, {act} outputs; folded network within {worst:.1e} of the actor; "
        f"{len(data) / 1e6:.2f} MB -> {out}"
    )


def actor_of(saved: dict, clip):
    """The actor of `clip` in a saved policy: one run's moves each have one
    (`actors`), a run of one move before 2026-12-03 has `actor`."""
    if "actors" in saved:
        if clip is None:
            if len(saved["actors"]) != 1:
                raise SystemExit(f"the run trained {', '.join(saved['actors'])}: say which with --clip")
            clip = next(iter(saved["actors"]))
        return saved["actors"][clip]
    return saved["actor"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="the file to write, or with --all the folder")
    parser.add_argument("--checkpoint", type=int, default=None)
    parser.add_argument("--clip", default=None, help="which move of a run that trained several")
    parser.add_argument("--all", action="store_true", help="write each move the run trained as --out/<move>.bin")
    args = parser.parse_args()

    name = f"policy_{args.checkpoint}.pt" if args.checkpoint else "policy.pt"
    saved = torch.load(args.run / name, map_location="cpu", weights_only=False)
    if saved.get("algo") != "xqc":
        raise SystemExit(f"{args.run / name} was not trained with XQC")
    if args.all:
        for clip, state in saved["actors"].items():
            print(f"{args.run / name} {clip}: " + write_policy(state, saved["obs"], saved["act"], args.out / f"{clip}.bin"))
    else:
        state = actor_of(saved, args.clip)
        print(f"{args.run / name}: " + write_policy(state, saved["obs"], saved["act"], args.out))


if __name__ == "__main__":
    main()
