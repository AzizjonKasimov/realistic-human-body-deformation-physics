"""Checks of `xqc.py` against XQC's own code, for mistakes a review found on
2026-12-08 (notes: "Two independent reviews of the one AI's code"): the
actor's batch-norm statistics moved only by its own loss pass, the moment
before each sample kept through saving and loading, and the one AI's
discount and learning-rate decay as XQC's code makes them; and that what
only the critics see (`--critic-inputs`) never reaches the actor.

Runs on the CPU in a few seconds, with pytest or alone:
    .venv_motion\\Scripts\\python.exe -I tools\\motion\\test_xqc.py
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import one_ai  # noqa: E402
import xqc  # noqa: E402

OBS, ACT, N = 6, 3, 64


def make(smooth: bool = True, lcp: float = 0.0, anchor: bool = False) -> xqc.Learner:
    """A small learner on the CPU, its networks the same for the same seed."""
    torch.manual_seed(0)
    learner = xqc.Learner(
        1, OBS, ACT, [0.99], 256, torch.device("cpu"), critic_width=16, critic_depth=2, batch=8,
        smooth=0.01 if smooth else 0.0, lcp=lcp, actor_width=16, smooth_second=smooth,
    )
    if anchor:
        learner.anchoring = True
        learner.anchor.fill_(1.0)
    return learner


def fill(learner: xqc.Learner, before: bool = True) -> None:
    """N samples whose inputs have a mean large beside their spread, as the
    fighter's heights and stance angles do."""
    rng = np.random.default_rng(1)
    s = rng.normal(5.0, 0.5, (N, OBS)).astype(np.float32)
    s2 = s + rng.normal(0.0, 0.1, (N, OBS)).astype(np.float32)
    a = rng.uniform(-1.0, 1.0, (N, ACT)).astype(np.float32)
    r = rng.normal(size=N).astype(np.float32)
    done = np.zeros(N, np.float32)
    s0 = (s - 0.1) if before else None
    v0 = np.ones(N, np.float32) if before else None
    learner.store(np.zeros(N, np.int64), np.arange(N), s, a, r, s2, done, s0=s0, v0=v0)


def running(learner: xqc.Learner) -> list:
    return [
        (layer.running_mean.clone(), layer.running_var.clone())
        for layer in learner.actors.modules()
        if isinstance(layer, torch.nn.BatchNorm1d)
    ]


def full_update(learner: xqc.Learner) -> None:
    torch.manual_seed(1)
    learner._step(True)


def test_saving_keeps_the_moment_before_and_the_runs_progress() -> None:
    learner = make()
    fill(learner)
    learner.decay_done = 0.4
    state = learner.state()
    other = make()
    other.load_state(state, [0])
    assert torch.allclose(other.s0[0, :N], learner.s0[0, :N], atol=1e-2)
    assert torch.equal(other.v0[0, :N], learner.v0[0, :N])
    assert other.decay_done == 0.4
    assert other.ret_max == learner.ret_max
    assert other.saved_gammas == [0.99]


def test_a_buffer_saved_without_the_moment_before_gets_the_moment_itself() -> None:
    learner = make()
    fill(learner)
    state = learner.state()
    for buffer in state["buffers"]:
        buffer.pop("s0")
        buffer.pop("v0")
    other = make()
    other.load_state(state, [0])
    assert torch.equal(other.s0[0, :N], other.s[0, :N]), "rows of zeros would go through the actor's batch norm"
    assert bool((other.v0[0, :N] == 0).all())


def test_a_sample_stored_without_the_moment_before_gets_the_moment_itself() -> None:
    learner = make()
    fill(learner, before=False)
    assert torch.equal(learner.s0[0, :N], learner.s[0, :N])
    assert bool((learner.v0[0, :N] == 0).all())


def test_the_extra_passes_leave_the_actors_statistics_alone() -> None:
    """With its anchor, LCP and smoothing terms, a full update leaves the
    actor's running statistics as its own loss pass alone leaves them; the
    same check without the freeze fails, so it sees the mistake."""
    plain = make(smooth=False)
    fill(plain)
    full_update(plain)
    extras = make(smooth=True, lcp=0.01, anchor=True)
    fill(extras)
    full_update(extras)
    for (mean_a, var_a), (mean_b, var_b) in zip(running(plain), running(extras)):
        assert torch.allclose(mean_a, mean_b, atol=1e-6) and torch.allclose(var_a, var_b, atol=1e-6)
    unfrozen = make(smooth=True, lcp=0.01, anchor=True)
    fill(unfrozen)
    kept = xqc.stats_frozen
    xqc.stats_frozen = lambda module: contextlib.nullcontext()
    try:
        full_update(unfrozen)
    finally:
        xqc.stats_frozen = kept
    moved = any(
        not torch.allclose(mean_a, mean_b, atol=1e-6) for (mean_a, _), (mean_b, _) in zip(running(plain), running(unfrozen))
    )
    assert moved, "without the freeze the extra passes should have moved the statistics"


def test_a_critic_update_refreshes_the_actors_statistics() -> None:
    """As in XQC's code, where the actor's loss pass runs at every update."""
    learner = make()
    fill(learner)
    before = running(learner)
    torch.manual_seed(1)
    learner._step(False)
    after = running(learner)
    assert any(not torch.equal(mean_a, mean_b) for (mean_a, _), (mean_b, _) in zip(before, after))


def test_the_one_ais_discount_follows_xqcs_rule() -> None:
    gamma, actions = one_ai.xqc_discount(None)
    assert actions == 600 and abs(gamma - (1.0 - 5.0 / 600.0)) < 1e-12
    assert one_ai.xqc_discount(1.0)[0] == 0.95
    assert one_ai.xqc_discount(600.0)[0] == 0.995


def test_the_decay_paces_the_actor_and_temperature_as_xqcs_code() -> None:
    learner = make()
    one_ai.set_decayed_rates(learner, 3e-4, 1.0)
    rate = lambda optimizer: float(optimizer.param_groups[0]["lr"])
    assert abs(rate(learner.critic_opt) - 3e-5) < 1e-12
    assert abs(rate(learner.actor_opt) - 2.1e-4) < 1e-12
    assert abs(rate(learner.alpha_opt) - 2.1e-4) < 1e-12
    assert learner.decay_done == 1.0


def test_the_critics_own_inputs_reach_the_critics_alone() -> None:
    """With `critic_only`, the last numbers of each state are the critics'
    (`train.py --critic-inputs`): the actor reads the numbers before them
    and acts the same whatever they hold, the critics read them all, and a
    full update runs on states holding them, LCP and smoothing included."""
    extra = 4
    torch.manual_seed(0)
    learner = xqc.Learner(
        1, OBS + extra, ACT, [0.99], 256, torch.device("cpu"), critic_width=16, critic_depth=2, batch=8,
        smooth=0.01, lcp=0.01, actor_width=16, smooth_second=True, critic_only=extra,
    )
    assert learner.actors.inputs == OBS
    assert learner.critics.body.net[1].weight.shape[-1] == OBS + extra + ACT
    rng = np.random.default_rng(1)
    s = rng.normal(5.0, 0.5, (N, OBS + extra)).astype(np.float32)
    other = s.copy()
    other[:, OBS:] = rng.normal(0.0, 3.0, (N, extra))
    acts = [learner.act(rows, np.zeros(N, np.int64), deterministic=True) for rows in (s, other)]
    assert np.array_equal(acts[0], acts[1]), "the actor read the critics' own numbers"
    s2 = s + rng.normal(0.0, 0.1, s.shape).astype(np.float32)
    a = rng.uniform(-1.0, 1.0, (N, ACT)).astype(np.float32)
    learner.store(np.zeros(N, np.int64), np.arange(N), s, a, rng.normal(size=N), s2, np.zeros(N), s0=s - 0.1, v0=np.ones(N))
    full_update(learner)
    critic_weights = learner.critics.body.net[1].weight.detach()[..., OBS : OBS + extra]
    assert float(critic_weights.abs().sum()) > 0.0


def test_hidden_numbers_reach_the_actor_as_zeros_by_their_share() -> None:
    """With `Actors.hide` (`one_ai.py --hide-moves-over`), the actor sees
    the hidden numbers as they are at a share of 0 and as zeros at a share
    of 1, whatever they hold, and an update runs with them hidden; nothing
    of the hiding is saved with the actor."""
    torch.manual_seed(0)
    learner = xqc.Learner(1, OBS, ACT, [0.99], 256, torch.device("cpu"), critic_width=16, critic_depth=2, batch=8, actor_width=16)
    hidden = [OBS - 3, OBS - 2]
    learner.actors.hide(hidden)
    rng = np.random.default_rng(2)
    s = rng.normal(5.0, 0.5, (N, OBS)).astype(np.float32)
    other = s.copy()
    other[:, hidden] = rng.normal(0.0, 3.0, (N, len(hidden)))
    zeroed = s.copy()
    zeroed[:, hidden] = 0.0
    act = lambda rows: learner.act(rows, np.zeros(N, np.int64), deterministic=True)  # noqa: E731
    assert not np.array_equal(act(s), act(other)), "at a share of 0 the actor read nothing of them"
    learner.actors.hide_share.fill_(1.0)
    assert np.array_equal(act(s), act(other)), "at a share of 1 the actor still read them"
    assert np.array_equal(act(s), act(zeroed)), "at a share of 1 the actor saw them as something but zeros"
    s2 = s + rng.normal(0.0, 0.1, s.shape).astype(np.float32)
    a = rng.uniform(-1.0, 1.0, (N, ACT)).astype(np.float32)
    learner.store(np.zeros(N, np.int64), np.arange(N), s, a, rng.normal(size=N), s2, np.zeros(N))
    full_update(learner)
    assert not any("masked" in key or "hide" in key for key in learner.actors.state_dict())


def test_a_learner_gone_on_from_gets_the_critics_own_inputs_at_zero_weight() -> None:
    """A run without `--critic-inputs` gone on from with them: the actor as
    it was, the critics taking the new numbers in at zero weight after all
    they saw, before the action, and the buffer's states (and the moments
    before them) padded with zeros there."""
    import train

    extra = 4
    learner = make()
    fill(learner)
    state = train.pad_learner_state(learner.state(), OBS + extra, ACT, critic_only=extra)
    assert state["actors"]["body.net.1.weight"].shape[-1] == OBS
    for key in ("critics", "targets"):
        weight = state[key]["body.net.1.weight"]
        assert weight.shape[-1] == OBS + extra + ACT
        assert float(weight[..., OBS : OBS + extra].abs().sum()) == 0.0
        assert torch.equal(weight[..., OBS + extra :], learner.state()[key]["body.net.1.weight"][..., OBS:])
    for name in ("s", "s2", "s0"):
        rows = state["buffers"][0][name]
        assert rows.shape[1] == OBS + extra and float(rows[:, OBS:].abs().sum()) == 0.0
    torch.manual_seed(0)
    wider = xqc.Learner(
        1, OBS + extra, ACT, [0.99], 256, torch.device("cpu"), critic_width=16, critic_depth=2, batch=8,
        smooth=0.01, actor_width=16, smooth_second=True, critic_only=extra,
    )
    wider.load_state(state, [0])
    rows = learner.s[0, :N].numpy()
    padded = np.concatenate([rows, np.zeros((N, extra), np.float32)], 1)
    assert np.array_equal(
        learner.act(rows, np.zeros(N, np.int64), deterministic=True),
        wider.act(padded, np.zeros(N, np.int64), deterministic=True),
    )


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} checks passed")
