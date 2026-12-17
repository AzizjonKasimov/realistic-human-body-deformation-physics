"""Starts the MuJoCo gym's AI punching by copying a scripted punch: the
AI's own standing and stepping kept, and while a punch is under way its arm
and trunk doing what a simple script does, as the engine's one AI began by
copying its five teachers (`one_ai.py`'s `copy_teachers`). PPO practice then
goes on from the copy (`ppo.py --init RUN\\policy.pt`).

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\copy_teacher.py --init RUN\\policy.pt --out RUN2 [--samples 64000]

The script (`teach`): for `out_for` seconds after the key the punching arm's
shoulder aimed at `shoulder` (-1 to 1 of its range), its elbow straight, the
chest turned toward the punch (the jab's lead shoulder forward, -1; the
cross's rear shoulder forward, +1) and, for the cross, the pelvis turned with
it; then for `BACK_FOR` seconds the arm aimed back at its guard and the trunk
turned as the stance turns it (left to the AI's own aims, a copied jab's fist
stopped 26 cm short of its guard and its punch never ended); then the AI's
own aims. Found by trying aims and times in the
copy at 0.47 to 0.62 body heights from the partner (2026-12-13): the jab's
fist met the guard at 1.4 to 4.2 m/s and now and then the head, the cross's
met the guard at 4.3 to 6.5 m/s.

It plays `--samples` actions in the copy (body varied, keys pressed as in
practice), the AI's own actions with a little noise and the script's while a
punch goes out, and teaches the AI's mean those actions (mean squared error
before the tanh, a punch's moments weighed `--punch-weight` times), keeping
its input statistics for what it saw before and measuring them for the
numbers it never saw. Writes RUN2\\policy.pt as ppo.py writes one, and prints
how the copy punches.

With `--script SCRIPT.json` the punches copied are a script `teacher_search.py`
found (2026-12-15): the trunk and legs driving the punch too, each joint's
turn and the times as that search chose them, laid over the AI's own as
`teacher_search.scripted` lays them. A punch the script leaves out (`null`)
stays the AI's own: the search held to a boxer's posture (`search4.json`)
found a cross and no jab worth copying (2026-12-15).

With `--steps STEPS.json` the steps copied are those `step_search.py` found
(2026-12-17, the body check: the copy's body stepped in at 0.95 m/s and back
at 0.83 where the AI stepped at 0.60 and 0.23): while a step forward or back
is held, its legs' and back's turns laid over the AI's own as
`step_search.scripted` lays them, over each walk of `pair_env.WALK_SECONDS`
from the move's start, as a held key steps. Alone, the punches stay the
AI's own; with `--script` too, both are copied.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fighter_env import ACT, JOINTS, OBS, Practice  # noqa: E402
from ppo import MASKED, OUTS, Actor, Normaliser, engine_action, load_actor, save, stance_action  # noqa: E402

# The script's aims, by hand (lead, rear): the shoulder's aim, how long the
# punch goes out (s), the chest's turn and the pelvis's.
SCRIPT = {
    0: {"shoulder": 0.40, "out_for": 0.33, "chest": -1.0, "pelvis": 0.0},
    1: {"shoulder": 0.25, "out_for": 0.20, "chest": 1.0, "pelvis": 1.0},
}
ARMS = ([4, 5, 6], [10, 11, 12])
BACK_FOR = 0.3


def teach(action: np.ndarray, practice: Practice, guard: np.ndarray) -> tuple[np.ndarray, bool]:
    """`action` (the AI's 18) with the script laid over it while a punch goes
    out and comes back, `guard` the actions that hold the stance; and whether
    it was."""
    punch = practice.punch
    if punch is None:
        return action, False
    script = SCRIPT[punch.hand]
    out = action.copy()
    arm = ARMS[punch.hand]
    if punch.age < script["out_for"]:
        shoulder, elbow, _ = arm
        out[shoulder] = script["shoulder"]
        out[elbow] = -1.0
        out[JOINTS + 0] = script["pelvis"]
        out[JOINTS + 1] = script["chest"]
        return out, True
    if punch.age < script["out_for"] + BACK_FOR:
        out[arm] = guard[arm]
        out[JOINTS:] = 0.0
        return out, True
    return action, False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", type=Path, required=True, help="the AI to go on from (a policy.pt)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folder", type=Path, default=Path("output/mujoco"))
    parser.add_argument("--samples", type=int, default=64000)
    parser.add_argument("--copies", type=int, default=32)
    parser.add_argument("--punch-weight", type=float, default=5.0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--script", type=Path, help="copy this script (teacher_search.py's JSON) rather than SCRIPT")
    parser.add_argument("--steps", type=Path, help="copy these steps (step_search.py's JSON), the punches left the AI's own "
                                                   "unless --script is given")
    args = parser.parse_args()
    found = None
    walks = None
    if args.steps:
        import json

        from fighter_env import ADVANCE, RETREAT
        from pair_env import WALK_SECONDS
        from step_search import scripted as stepped
        from teacher_search import Body

        steps = json.loads(args.steps.read_text(encoding="utf-8"))
        walks = {ADVANCE: steps.get("in"), RETREAT: steps.get("out")}
        step_body = Body(args.folder)
    if args.script:
        import json

        from teacher_search import Body, scripted

        found = json.loads(args.script.read_text(encoding="utf-8"))
        body = Body(args.folder)
        # A punch the script leaves out (null) stays the AI's own.
        by_hand = (found.get("jab"), found.get("cross"))

        def lay(action, practice, guard):
            punch = practice.punch
            if punch is None:
                return action, False
            script = by_hand[punch.hand]
            if script is None or punch.age >= script["out_for"] + 0.3:
                return action, False
            return scripted(action, punch, script, body), True
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    saved = torch.load(args.init, map_location="cpu", weights_only=False)
    actor = Actor(stance_action(args.folder))
    load_actor(actor, saved["actor"])
    norm = Normaliser(OBS)
    kept_mask = norm.mask.clone()
    norm.load_state_dict(saved["norm"])
    norm.mask.copy_(kept_mask)
    newly_seen = [i for i in saved.get("masked", []) if i not in MASKED]
    with torch.no_grad():
        first = next(layer for layer in actor.body if isinstance(layer, torch.nn.Linear))
        first.weight[:, newly_seen] = 0.0

    # Play: the AI's own actions with a little noise, the script's over them.
    guard = stance_action(args.folder)
    games = [Practice(args.folder, 5000 + k) for k in range(args.copies)]
    obs = np.stack([g.reset() for g in games])
    seen, wanted, punching = [], [], []
    rng = np.random.default_rng(args.seed)
    while len(seen) < args.samples:
        with torch.no_grad():
            mean = torch.tanh(actor(norm(torch.as_tensor(obs)))).numpy()
        for k, g in enumerate(games):
            own = np.clip(mean[k] + rng.normal(0.0, 0.05, OUTS), -1.0, 1.0).astype(np.float32)
            if walks is not None and g.punch is None and walks.get(g.move) is not None:
                act, was = stepped(own, g.age % WALK_SECONDS, walks[g.move], step_body), True
            elif walks is not None and not found:
                act, was = own, False
            else:
                act, was = lay(own, g, guard) if found else teach(own, g, guard)
            label = act if was else mean[k]
            seen.append(obs[k].copy())
            wanted.append(label.copy())
            punching.append(was)
            o, _, fell, out, _ = g.step(engine_action(torch.as_tensor(act[None])).numpy()[0])
            obs[k] = g.reset() if (fell or out) else o
    x = torch.as_tensor(np.stack(seen))
    y = torch.as_tensor(np.stack(wanted))
    w = torch.where(torch.as_tensor(punching), args.punch_weight, 1.0)
    print(f"{len(x):,} moments, {int(sum(punching)):,} of them scripted", flush=True)

    # The numbers it never saw: their statistics from what was played.
    with torch.no_grad():
        norm.mean[newly_seen] = x[:, newly_seen].mean(0)
        norm.var[newly_seen] = x[:, newly_seen].var(0, unbiased=False)
        norm.count.fill_(2e5)

    actor, norm = actor.to(device), norm.to(device)
    x, y, w = x.to(device), y.to(device), w.to(device)
    target = torch.atanh(y.clamp(-0.97, 0.97))
    opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    n = len(x)
    for epoch in range(args.epochs):
        order = torch.randperm(n, device=device)
        total = 0.0
        for at in range(0, n, 4096):
            idx = order[at : at + 4096]
            loss = (w[idx, None] * (actor(norm(x[idx])) - target[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        if epoch % 10 == 9 or epoch == 0:
            print(f"epoch {epoch + 1}: loss {total / n:.4f}", flush=True)
    actor, norm = actor.cpu(), norm.cpu()
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "policy.pt", actor, norm, args.folder, len(x), 0.0)

    # How the copy punches, on its own (no noise, no script).
    games = [Practice(args.folder, 7000 + k) for k in range(16)]
    obs = np.stack([g.reset() for g in games])
    punches = landed = guarded = falls = 0
    speeds, guard_speeds = [], []
    walked = {1: [], 2: []}
    for _ in range(900):
        with torch.no_grad():
            act = engine_action(torch.tanh(actor(norm(torch.as_tensor(obs))))).numpy()
        for k, g in enumerate(games):
            o, _, fell, out, info = g.step(act[k])
            if int(info["move"]) in walked:
                walked[int(info["move"])].append(info["speed"])
            punches += info["punched"]
            landed += info["landed"]
            guarded += info["guard_hit"]
            if info["landed"]:
                speeds.append(info["landing_speed"])
            if info["guard_hit"]:
                guard_speeds.append(info["guard_hit_speed"])
            falls += fell
            obs[k] = g.reset() if (fell or out) else o
    minutes = 16 * 900 / 30 / 60
    print(f"the copy on its own, {minutes:.0f} fighter-minutes: {punches:.0f} punches, {landed:.0f} landed "
          f"({np.mean(speeds) if speeds else 0:.1f} m/s), {guarded:.0f} met the guard ({np.mean(guard_speeds) if guard_speeds else 0:.1f} m/s), "
          f"{falls} falls ({falls / minutes:.1f} a fighter-minute); the hips stepping in at "
          f"{np.mean(walked[1]) if walked[1] else float('nan'):+.2f} m/s and back at "
          f"{np.mean(walked[2]) if walked[2] else float('nan'):+.2f} -> {args.out / 'policy.pt'}")


if __name__ == "__main__":
    main()
