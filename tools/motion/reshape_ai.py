"""Reshapes a one-AI run's networks for a change to what the one AI sees,
so that a run with the change starts from the AI it was, acting exactly as
it did, and a test of the change against the same AI without it is fair:

    python tools/motion/reshape_ai.py --from RUN --out NEW_RUN --present-speeds
    python tools/motion/train.py --one-ai --init NEW_RUN --fresh-buffer ... --set ai_present_speeds=true

--present-speeds (`Materials::ai_present_speeds`, 2026-12-08): the AI sees
its speeds as the solver carries them on, over the world's last step, where
it saw the change over its last action (the same numbers, measured over 17
ms rather than 33), and two numbers more, how fast its pelvis and its chest
lean (`one_ai::PRESENT_SEEN`), placed before the move so that everything
read counting from either end keeps its place. The two enter the actor and
both critics at zero weight with a plain batch norm (`grow_ai`'s
`grow_first_layer`), so that every output stays as it was until practice
uses them; the reshaped actor is checked against the old one on the run's
own buffer.

--targets (`Materials::ai_targets`, 2026-12-12, the user's decision of a body
AI under a move list): the AI sees where its move list wants its fists, hips
and chest, now and 0.1 and 0.2 s ahead (`one_ai::TARGETS_SEEN`, 21 numbers),
placed before the move (after the lean speeds, if both are given) so that
everything read counting from either end keeps its place, entering at zero
weight as the lean speeds do.

It writes NEW_RUN/learner.pt (its buffer left behind: it was gathered
seeing the old numbers), judge.pt, policy.pt, and ais/free.bin with the
run's settings.txt and pay.txt and the new settings added, so that the AI
can be measured before it practises (`RP_AIS`).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_policy  # noqa: E402
import grow_ai  # noqa: E402
import xqc  # noqa: E402

# The move (5), its age (1) and the other's jaw (3), which end what the AI
# sees of the fight (`one_ai::free_observation`).
TAIL = grow_ai.TAIL
PRESENT_SEEN = 2
# Where its move list wants it (`one_ai::TARGETS_SEEN`): at each of three
# moments, each fist's and the hips' place and the chest's lean.
TARGETS_SEEN = 21


def seen_without_last_action(obs: int, act: int) -> tuple[int, bool]:
    """How many numbers of `obs` are the fight's, and whether the AI's own
    last action (`act` numbers) follows them (`train.py --last-action`):
    the fight's are the body (45), the toes' (4) and the trunk's (6) if the
    body has them, and the tail (9)."""
    sizes = {grow_ai.BODY + toes + trunk + TAIL for toes in (0, grow_ai.TOES) for trunk in (0, grow_ai.TRUNK)}
    if obs - act in sizes:
        return obs - act, True
    if obs in sizes:
        return obs, False
    raise SystemExit(f"{obs} numbers seen and {act} aimed fit no layout this tool knows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="source", type=Path, required=True, help="the one-AI run to reshape (its learner.pt and judge.pt)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--present-speeds", action="store_true", help="add the two lean speeds of Materials::ai_present_speeds")
    parser.add_argument("--targets", action="store_true", help="add the move list's 21 targets of Materials::ai_targets")
    args = parser.parse_args()
    if not (args.present_speeds or args.targets):
        raise SystemExit("nothing to reshape: give --present-speeds or --targets")
    added = (PRESENT_SEEN if args.present_speeds else 0) + (TARGETS_SEEN if args.targets else 0)
    new_settings = (["ai_present_speeds"] if args.present_speeds else []) + (["ai_targets"] if args.targets else [])

    saved = torch.load(args.source / "learner.pt", map_location="cpu", weights_only=False)
    learner = dict(saved["learner"])
    actors = dict(learner["actors"])
    obs_old = actors["body.net.0.norm.running_mean"].shape[0]
    act = actors["mean.bias"].shape[-1]
    if learner["critics"]["body.net.1.weight"].shape[-1] != obs_old + act:
        raise SystemExit("its critics see more than its AI (--critic-inputs): this tool reshapes only runs without that")
    fight, last_action = seen_without_last_action(obs_old, act)
    at = fight - TAIL
    places = list(range(at)) + [None] * added + list(range(at, obs_old))
    obs_new = len(places)
    shifts = np.zeros(obs_new)

    old_actor = xqc.Actors(1, obs_old, act)
    xqc.Learner._copy_members(old_actor, actors, [0], [0])
    grow_ai.grow_first_layer(actors, "body.", 1, places, shifts, obs_old)
    learner["actors"] = actors
    critic_places = places + [obs_old + i for i in range(act)]
    for key in ("critics", "targets"):
        critic = dict(learner[key])
        count = critic["body.net.1.weight"].shape[0]
        grow_ai.grow_first_layer(critic, "body.", count, critic_places, np.zeros(obs_new + act), obs_old + act)
        learner[key] = critic

    # Check: on the run's own buffer, the new numbers anything at all, the
    # reshaped actor acts as the old one did.
    buffer = learner.get("buffers", [{}])[0]
    seen = buffer["s"].float() if "s" in buffer else torch.randn(4096, obs_old)
    seen = seen[-4096:]
    new_actor = xqc.Actors(1, obs_new, act)
    xqc.Learner._copy_members(new_actor, actors, [0], [0])
    old_actor.eval()
    new_actor.eval()
    widened = torch.cat([seen[:, :at], torch.randn(len(seen), added) * 3.0, seen[:, at:]], 1)
    with torch.no_grad():
        before = old_actor.deterministic(seen.unsqueeze(0))[0]
        after = new_actor.deterministic(widened.unsqueeze(0))[0]
    difference = float((before - after).abs().max())
    assert difference < 1e-4, f"the reshaped actor acts differently: {difference}"

    learner.pop("buffers", None)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"clips": ["all"], "learner": learner}, args.out / "learner.pt")
    if (args.source / "judge.pt").exists():
        shutil.copyfile(args.source / "judge.pt", args.out / "judge.pt")
    folder = args.out / "ais"
    folder.mkdir(parents=True, exist_ok=True)
    settings = []
    if (args.source / "ais" / "settings.txt").exists():
        settings = [line.strip() for line in (args.source / "ais" / "settings.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    settings = [line for line in settings if line.split("=")[0] not in new_settings] + [f"{name}=true" for name in new_settings]
    (folder / "settings.txt").write_text("".join(f"{line}\n" for line in settings), encoding="utf-8")
    if (args.source / "ais" / "pay.txt").exists():
        shutil.copyfile(args.source / "ais" / "pay.txt", folder / "pay.txt")
    state = new_actor.actor_state(0)
    exported = export_policy.write_policy(state, obs_new, act, folder / "free.bin")
    torch.save(
        {"algo": "xqc", "actors": {"all": state}, "obs": obs_new, "act": act, "one_ai": True, "minutes": 0.0, "settings": settings},
        args.out / "policy.pt",
    )
    lines = [
        f"Reshaped from {args.source}: {obs_old} numbers seen ({'with' if last_action else 'without'} its last action) to {obs_new}, "
        f"{' and '.join(('the pelvis and chest lean speeds (2)' if name == 'ai_present_speeds' else 'the move list targets (21)') for name in new_settings)} entering at zero weight before the move (at {at}).",
        f"On the run's newest {len(seen):,} moments, the reshaped actor's actions differ from the old one's by at most {difference:.1e}.",
        f"Settings: {', '.join(settings)}.",
        exported,
    ]
    (args.out / "reshaped.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
