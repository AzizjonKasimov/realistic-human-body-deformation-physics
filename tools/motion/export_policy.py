"""Writes a trained XQC AI as the engine reads it (`rp::training::Policy`).

    python tools/motion/export_policy.py output/movement_ai/RUN --out src/trained/MOVE.bin [--checkpoint N]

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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=int, default=None)
    args = parser.parse_args()

    name = f"policy_{args.checkpoint}.pt" if args.checkpoint else "policy.pt"
    saved = torch.load(args.run / name, map_location="cpu", weights_only=False)
    if saved.get("algo") != "xqc":
        raise SystemExit(f"{args.run / name} was not trained with XQC")
    actor = xqc.Actor(saved["obs"], saved["act"])
    actor.load_state_dict(saved["actor"])
    actor.eval()
    layers = folded_layers(actor)

    random = np.random.default_rng(0)
    inputs = np.concatenate([np.zeros((1, saved["obs"])), random.normal(size=(EXAMPLES - 1, saved["obs"]))]).astype(np.float32)
    with torch.no_grad():
        actions = actor.deterministic(torch.from_numpy(inputs)).numpy()
    folded = run_folded(layers, inputs)
    worst = float(np.abs(folded - actions).max())
    if worst > 1e-4:
        raise SystemExit(f"the folded network differs from the actor by {worst:.2g}")

    out = bytearray(b"RPAI")
    out += struct.pack("<4I", 1, saved["obs"], saved["act"], len(layers))
    for w, b in layers:
        out += struct.pack("<2I", *w.shape)
        out += w.astype("<f4").tobytes()
        out += b.astype("<f4").tobytes()
    out += struct.pack("<I", len(inputs))
    for x, a in zip(inputs, actions):
        out += x.astype("<f4").tobytes()
        out += a.astype("<f4").tobytes()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(bytes(out))
    print(
        f"{args.run / name}: {len(layers)} layers, {saved['obs']} inputs, {saved['act']} outputs; "
        f"folded network within {worst:.1e} of the actor; {len(out) / 1e6:.2f} MB -> {args.out}"
    )


if __name__ == "__main__":
    main()
