"""States of the pairs' real practice, for timing the physics on the GPU with MuJoCo Warp
(`mjwarp_bench.py`), and the AI's own cost on the GPU at the batch sizes the GPU needs.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\mjwarp_states.py --folder output\\mujoco_firm
        --policy RUN\\policy.pt [--out output\\mujoco\\mjwarp_states.npz] [--worlds 32] [--actions 360]
    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\mjwarp_states.py --ai-cost [--fighters 480,4096,8192]

The first plays `pair_batch.PairBatch` driven by an AI (`test_pair_batch.PolicyActions`, punches
landing) and saves, every few actions, each world's state (`DATA`) and the model values that differ
from world to world or change as practice goes (`MODEL`): the bodies varied each try, the muscles'
strength each physics step, the arms' contacts as a punch begins and ends. A GPU timing from the
model's own start (both fighters standing) flatters the GPU: practice steps, punches and falls.
`--ai-cost` times `ppo.py`'s actor and critic acting for n fighters and one update as `ppo.py`
makes it (32 actions of n fighters, 5 epochs of 4 minibatches) on the GPU.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODEL = ("body_mass", "body_inertia", "actuator_gainprm", "actuator_biasprm", "actuator_dynprm",
         "geom_friction", "jnt_actfrcrange", "geom_contype", "geom_conaffinity", "body_contype",
         "body_conaffinity")
DATA = ("qpos", "qvel", "act", "ctrl", "qfrc_applied", "xfrc_applied")


def record(folder: Path, policy: Path, out: Path, worlds: int, actions: int, every: int, pay: str) -> None:
    from pair_batch import PairBatch
    from test_pair_batch import PolicyActions

    seeds = list(range(1000, 1000 + 2 * worlds))
    batch = PairBatch(folder, seeds, True, True, pay=pay)
    act = PolicyActions(policy, len(seeds), 4321)
    obs = batch.reset()
    rec = {f"d_{n}": [] for n in DATA}
    rec.update({f"m_{n}": [] for n in MODEL})
    rec.update(ncon=[], nefc=[], niter=[])
    falls = 0
    began = time.perf_counter()
    for t in range(actions):
        obs, _, fell, _, _, _ = batch.step(act(obs))
        falls += int(fell.sum())
        if t % every:
            continue
        for w in batch.worlds:
            m, d = w.model, w.data
            for n in DATA:
                rec[f"d_{n}"].append(np.array(getattr(d, n), copy=True))
            for n in MODEL:
                rec[f"m_{n}"].append(np.array(getattr(m, n), copy=True))
            rec["ncon"].append(d.ncon)
            rec["nefc"].append(d.nefc)
            rec["niter"].append(int(d.solver_niter[0]))
    arrays = {k: np.stack(v) if isinstance(v[0], np.ndarray) else np.array(v) for k, v in rec.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    ncon, nefc, niter = arrays["ncon"], arrays["nefc"], arrays["niter"]
    print(f"{len(ncon)} states from {worlds} worlds x {actions} actions in {time.perf_counter() - began:.1f} s "
          f"({falls} falls) -> {out}")
    print(f"contacts a world: mean {ncon.mean():.1f}, 99% {np.percentile(ncon, 99):.0f}, max {ncon.max()}; "
          f"constraint rows: mean {nefc.mean():.1f}, max {nefc.max()}; "
          f"solver iterations: mean {niter.mean():.1f}, max {niter.max()}")


def ai_cost(fighters) -> None:
    import torch

    import ppo

    dev = torch.device("cuda")
    actor = ppo.Actor(np.zeros(ppo.OUTS, dtype=np.float32)).to(dev)
    critic = ppo.Critic().to(dev)
    norm = ppo.Normaliser(ppo.OBS).to(dev)
    params = list(actor.parameters()) + list(critic.parameters())
    opt = torch.optim.Adam(params, lr=3e-4, eps=1e-5)
    steps, epochs, minibatches = 32, 5, 4
    for n in fighters:
        obs = torch.randn(n, ppo.OBS, device=dev)

        def acting():
            with torch.no_grad():
                x = norm(obs)
                mean = actor(x)
                return mean + 0.3 * torch.randn_like(mean), critic(x)

        for _ in range(5):
            acting()
        torch.cuda.synchronize()
        began = time.perf_counter()
        for _ in range(50):
            acting()
        torch.cuda.synchronize()
        act_s = (time.perf_counter() - began) / 50
        total = steps * n
        b_obs, b_u = torch.randn(total, ppo.OBS, device=dev), torch.randn(total, ppo.OUTS, device=dev)
        b_ret, b_adv, b_logp = (torch.randn(total, device=dev) for _ in range(3))
        size = total // minibatches

        def update():
            for _ in range(epochs):
                order = torch.randperm(total, device=dev)
                for k in range(minibatches):
                    idx = order[k * size:(k + 1) * size]
                    x = norm(b_obs[idx])
                    ratio = (-((b_u[idx] - actor(x)) ** 2).sum(-1) - b_logp[idx]).exp()
                    a = b_adv[idx]
                    loss = torch.max(-a * ratio, -a * ratio.clamp(0.8, 1.2)).mean() \
                        + (critic(x) - b_ret[idx]).pow(2).mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    loss.item()  # ppo.py reads each minibatch's KL, which waits on the GPU

        update()
        torch.cuda.synchronize()
        began = time.perf_counter()
        update()
        torch.cuda.synchronize()
        update_s = time.perf_counter() - began
        per_sample = (act_s * steps + update_s) / total
        print(f"{n} fighters: acting {1e3 * act_s:.2f} ms an action, an update of {total:,} samples "
              f"{update_s:.2f} s: {1e6 * per_sample:.2f} us a sample ({1 / per_sample:,.0f} samples a second alone)")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--folder", type=Path, default=Path("output/mujoco_firm"))
    p.add_argument("--policy", type=Path, help="the AI that plays the practice (a ppo.py policy.pt)")
    p.add_argument("--out", type=Path, default=Path("output/mujoco/mjwarp_states.npz"))
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--actions", type=int, default=360)
    p.add_argument("--every", type=int, default=3, help="record every this many actions")
    p.add_argument("--pay", default="rock")
    p.add_argument("--ai-cost", action="store_true", help="time the AI's acting and update on the GPU instead")
    p.add_argument("--fighters", default="480,4096,8192,16384")
    args = p.parse_args()
    if args.ai_cost:
        ai_cost([int(x) for x in args.fighters.split(",")])
    elif args.policy is None:
        p.error("--policy is needed to record states")
    else:
        record(args.folder, args.policy, args.out, args.worlds, args.actions, args.every, args.pay)


if __name__ == "__main__":
    main()
