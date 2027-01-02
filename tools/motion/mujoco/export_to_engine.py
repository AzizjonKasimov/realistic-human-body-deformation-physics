"""Folds an AI trained in the MuJoCo copy (`ppo.py`'s `policy.pt`) into the
engine's actor (`xqc.Actor`) and writes it as the engine plays it, with a
run folder that `train.py --init` goes on from.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\export_to_engine.py RUN [--policy policy.pt] [--base FIXED20] [--fresh] [--set NAME=VALUE]

Writes `RUN\\engine\\`: `ais\\free.bin` (the engine's AI file, `export_policy.py`),
`ais\\settings.txt` and `ais\\pay.txt` (the body and pay of `--base`, the
best AI so far, so that the engine builds the body the copy was made from;
the body is the settings the copy was built from instead, its
`fighter_meta.json`'s, where they are not `--base`'s, as a copy with the real
neck's are, 2026-12-17; `ai_sees_body=true` always, since the AI takes the
other's whole body in, one from before it saw that with no weight on it, and
`ai_keeps_place=true` for one that practised with places, `ppo.py --places`, and
`ai_looks_to_strike=true`, since practice shows it the other only while it strikes, blocks or is down;
`--set
NAME=VALUE` lays a setting over them),
and `learner.pt`: `--base`'s learner with this actor in place of its own and
no practice memory, for `train.py --init RUN\\engine --fresh-critics
--fresh-buffer`. `--fresh` writes the control instead, into `RUN\\fresh\\`: a new
actor as XQC starts one, in the same learner.

The fold is exact in play (eval mode): the input batch norm holds the
normaliser's mean and variance (the masked numbers' columns zero); each
hidden layer's weights, each row brought to unit length as XQC keeps them
(`project_weights`), go into the linear layer, and its batch norm holds the
layer's own mean and variance over moments the AI played in the copy, its
scale and shift set so that it gives back the PPO layer's output with its
bias; so in training too, where batch norm reads each batch's own
statistics, the actor computes about what it computes in play. The head
keeps its rows' lengths (marked growing while under 1, as XQC lets a new
row grow); the trunk's two outputs (18, 19) are its own (zero for an AI from
before the trunk turned: the stance's turn), what it asks of its toes' muscles in 16 and 17
and of its shoulder blades in 20 and 21 (zero for an AI from before it had them).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import export_policy  # noqa: E402
import xqc  # noqa: E402
from fighter_env import ACT, ARM, BLADES, JOINTS, OBS, TOES, TRUNK_TURNS, Practice  # noqa: E402
from ppo import OUTS, engine_action, load_actor  # noqa: E402
from ppo import Actor as PpoActor  # noqa: E402
from ppo import Normaliser  # noqa: E402

# Where each of the AI's outputs goes among the engine's.
ROWS = (list(range(JOINTS)) + TRUNK_TURNS + TOES + BLADES + [ARM])[:OUTS]
FIXED20 = Path(r"E:\PersonalProjects\realistic_physics\output\movement_ai\fixed20")
EPS = 1e-3


def played_moments(actor: PpoActor, norm: Normaliser, folder: Path, count: int = 8000) -> torch.Tensor:
    """What the AI saw playing deterministically in the copy, body varied."""
    games = [Practice(folder, 9000 + k) for k in range(8)]
    obs = [g.reset() for g in games]
    seen = []
    while len(seen) < count:
        x = torch.as_tensor(np.stack(obs))
        with torch.no_grad():
            a = engine_action(torch.tanh(actor(norm(x)))).numpy()
        for k, g in enumerate(games):
            seen.append(obs[k])
            o, _, fell, out, _ = g.step(a[k])
            obs[k] = g.reset() if (fell or out) else o
    return torch.as_tensor(np.stack(seen))


def fold(actor: PpoActor, norm: Normaliser, moments: torch.Tensor, log_std: torch.Tensor) -> dict:
    """The PPO actor as one `xqc.Actor`'s state dict."""
    target = xqc.Actor(OBS, ACT)
    state = {k: v.clone() for k, v in target.state_dict().items()}
    mask = norm.mask
    state["body.0.weight"] = torch.ones(OBS)
    state["body.0.bias"] = torch.zeros(OBS)
    state["body.0.running_mean"] = torch.where(mask > 0, norm.mean, torch.zeros(OBS))
    state["body.0.running_var"] = torch.where(mask > 0, norm.var, torch.ones(OBS))
    h = norm(moments).double()
    linears = [layer for layer in actor.body if isinstance(layer, torch.nn.Linear)]
    for i, linear in enumerate(linears):
        w = linear.weight.detach().double()
        if i == 0:
            w = w * mask.double()[None, :]
        length = w.norm(dim=1)
        unit = w / length[:, None]
        z = h @ unit.T
        mean, var = z.mean(0), z.var(0, unbiased=False)
        at = 1 + 3 * i
        state[f"body.{at}.weight"] = unit.float()
        state[f"body.{at + 1}.running_mean"] = mean.float()
        state[f"body.{at + 1}.running_var"] = var.float()
        state[f"body.{at + 1}.weight"] = (length * torch.sqrt(var + EPS)).float()
        state[f"body.{at + 1}.bias"] = (length * mean + linear.bias.detach().double()).float()
        h = torch.relu(h @ w.T + linear.bias.detach().double())
    # The AI's outputs into the engine's 23 (`ppo.engine_action`): the joints'
    # 16, the trunk's two, the toes' two, the shoulder blades' two, the punch's arm.
    rows = ROWS
    mean_w = torch.zeros(ACT, xqc.ACTOR_WIDTH)
    mean_b = torch.zeros(ACT)
    mean_w[rows] = actor.mean.weight.detach()
    mean_b[rows] = actor.mean.bias.detach()
    state["mean.weight"], state["mean.bias"] = mean_w, mean_b
    state["log_std.weight"] = torch.zeros(ACT, xqc.ACTOR_WIDTH)
    state["log_std.bias"] = log_std
    return state


def check(state: dict, actor: PpoActor, norm: Normaliser, moments: torch.Tensor) -> float:
    """How far the folded actor's play is from the PPO actor's, at most."""
    folded = xqc.Actor(OBS, ACT)
    folded.load_state_dict(state)
    folded.eval()
    random = torch.as_tensor(np.random.default_rng(0).normal(size=(256, OBS)), dtype=torch.float32)
    x = torch.cat([moments[:4000], moments[:4000] + 0.05 * random[:1].expand(4000, -1), random])
    with torch.no_grad():
        mine = folded.deterministic(x)
        theirs = engine_action(torch.tanh(actor(norm(x))))
    return float((mine - theirs).abs().max())


def learner_with(state: dict | None, base: Path) -> dict:
    """`base`'s learner state with this actor (or, `state` None, a new one)
    and no practice memory."""
    saved = torch.load(base / "learner.pt", map_location="cpu", weights_only=False)
    learner = saved["learner"]
    actors = xqc.Actors(1, OBS, ACT)
    if state is not None:
        actors.load_actor(0, state)
        with torch.no_grad():
            # The head's rows keep their learned length while under 1.
            for head in (actors.mean, actors.log_std):
                length = head.weight.norm(dim=2)
                head.growing.copy_(length < 1.0)
    learner["actors"] = {k: v.cpu() for k, v in actors.state_dict().items()}
    learner.pop("buffers", None)
    return {"clips": saved["clips"], "learner": learner}


def known_settings() -> set[str]:
    """The names of the engine's settings (`src/simulation/tuning.rs`)."""
    told = (Path(__file__).resolve().parents[3] / "src" / "simulation" / "tuning.rs").read_text(encoding="utf-8")
    return set(re.findall(r"^\s+(\w+),$", told, re.M))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--policy", default="policy.pt")
    parser.add_argument("--base", type=Path, default=FIXED20)
    parser.add_argument("--fresh", action="store_true", help="write the control: a new actor in the same learner")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="an engine setting laid over the body's, in the AI's settings.txt")
    args = parser.parse_args()

    out = args.run / ("fresh" if args.fresh else "engine")
    (out / "ais").mkdir(parents=True, exist_ok=True)
    for name in ("settings.txt", "pay.txt"):
        shutil.copyfile(args.base / "ais" / name, out / "ais" / name)
    if args.fresh:
        torch.save(learner_with(None, args.base), out / "learner.pt")
        state = xqc.Actors(1, OBS, ACT).actor_state(0)
        print(export_policy.write_policy(state, OBS, ACT, out / "ais" / "free.bin"))
        print(f"the control's learner -> {out / 'learner.pt'}")
        return

    saved = torch.load(args.run / args.policy, map_location="cpu", weights_only=False)
    folder = Path(saved["model_folder"])
    built = json.loads((folder / "fighter_meta.json").read_text(encoding="utf-8")).get("settings")
    base_body = (args.base / "ais" / "settings.txt").read_text(encoding="utf-8").split()
    if built and built != base_body:
        (out / "ais" / "settings.txt").write_bytes(("\n".join(built) + "\n").encode("utf-8"))
    path = out / "ais" / "settings.txt"
    laid = dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").split())
    learned = ["ai_sees_body=true", "ai_looks_to_strike=true"] + (["ai_keeps_place=true"] if saved.get("places") else [])
    laid.update(item.split("=", 1) for item in learned + args.set)
    # (What the copy was built with and the engine has no more is left out: it refuses a setting it does not know.)
    gone = [name for name in laid if name not in known_settings()]
    for name in gone:
        del laid[name]
    if gone:
        print(f"no settings of the engine's any more, left out: {', '.join(gone)}")
    path.write_bytes(("\n".join(f"{name}={value}" for name, value in laid.items()) + "\n").encode("utf-8"))
    if built and built != base_body:
        print(f"the body the copy was built from ({folder}): {', '.join(s for s in built if s not in base_body)} besides --base's")
    actor = PpoActor(np.zeros(OUTS, dtype=np.float32))
    load_actor(actor, saved["actor"])
    norm = Normaliser(OBS)
    norm.load_state_dict(saved["norm"])
    actor.eval()
    moments = played_moments(actor, norm, folder)
    log_std = torch.full((ACT,), float(np.log(0.05)))
    log_std[ROWS] = actor.log_std.detach()
    state = fold(actor, norm, moments, log_std)
    worst = check(state, actor, norm, moments)
    print(f"folded actor within {worst:.1e} of the PPO actor ({len(moments):,} moments played in the copy, and random ones)")
    if worst > 1e-4:
        raise SystemExit("the fold is not exact")
    print(export_policy.write_policy(state, OBS, ACT, out / "ais" / "free.bin"))
    torch.save(learner_with(state, args.base), out / "learner.pt")
    lengths = state["mean.weight"][:JOINTS].norm(dim=1)
    print(f"head rows' lengths {float(lengths.min()):.3f} to {float(lengths.max()):.3f} (growing while under 1); learner -> {out / 'learner.pt'}")


if __name__ == "__main__":
    main()
