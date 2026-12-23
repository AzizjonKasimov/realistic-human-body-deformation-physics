"""Train the AI that moves the side-view fighters, on the engine itself.

The engine plays pairs of fighters at once on all cores
(`src/bin/train_env.rs`, `rp::training`), each fighter moved as the game
moves it, its moves told it by a player, taking the other's real punches.
One AI for all of a fighter's moves learns from them by XQC (`xqc.py`,
Palenicek et al. 2026: off-policy, from far fewer samples than PPO): it aims
each joint anywhere in its range, sees the move asked for, how long ago the
move began and the other fighter, and is never held to a recording
(`one_ai.py` says what it is paid for).

A run goes on from an earlier one (`--init RUN`): one of this trainer, or an
AI trained in the MuJoCo copy (`mujoco/ppo.py`) folded into this trainer's
form (`mujoco/export_to_engine.py`), or one grown to a new body or a wider
network (`grow_ai.py`, `reshape_ai.py`, `widen_ai.py`). A run that saw fewer
numbers takes the new ones in at zero weight, its samples reading them as
0, so its AI acts as before until it learns to use them
(`pad_learner_state`).

One command trains, exports, and checks:

  .venv_motion\\Scripts\\python.exe -I tools\\motion\\train.py --init RUN --out output\\movement_ai\\NEW_RUN
      [--minutes 5] [--style-share 0.5] [--envs 48] [--threads 8] [--groups 2] [--set NAME=VALUE ...]

It practises for --minutes (or --stop-samples), then writes into --out:
`one_ai_log.csv` (the practice, a row each 64 steps), `policy.pt` (the
actor), `learner.pt` and `judge.pt` (everything to go on learning from),
`ais/` (`free.bin`, the AI as the engine reads it (`export_policy.py`), which
the game's fighters play when RP_AIS names the folder, with the body it
learned on, `settings.txt`, and how it was paid, `pay.txt`), `summary.txt`
(what it practised, how it went, and where the time went), and `checkup.txt`
(`checkup.py`: what is wrong with the AI and what to work on).

Each step's updates run on the GPU while the engine steps on the CPU:
`summary.txt` says how long the loop waited for either, by the GPU's own
clock (`xqc.Learner.wait`). `train_env --bench` times the engine alone.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
SUFFIX = ".exe" if sys.platform == "win32" else ""
EXE = REPO / "target" / "release" / f"train_env{SUFFIX}"

sys.path.insert(0, str(Path(__file__).resolve().parent))


class Engine:
    """The engine's pairs of fighters, over a pipe (`train_env`)."""

    def __init__(
        self,
        envs: int,
        threads: int,
        settings=(),
        seed=0,
        max_try=None,
        last_action=False,
        critic_inputs=False,
        fight_on=False,
        blow_cost=0.0,
        effort_cost=0.0,
        punch_effort_free=0.0,
        hard_hit_pay=0.0,
        landing_pay=0.0,
        force_rate_cost=0.0,
        punch_effort_others=False,
        guard_cost=0.0,
        unasked_punch_cost=0.0,
        proper_punch_pay=0.0,
        groups=1,
    ):
        if not EXE.exists():
            sys.exit(f"build it first: cargo build --release --bin train_env ({EXE})")
        self.process = subprocess.Popen(
            [str(EXE), "--envs", str(envs), "--threads", str(threads)]
            + [part for setting in settings for part in ("--set", setting)]
            + (["--seed", str(seed)] if seed else [])
            + (["--max-try", str(max_try)] if max_try else [])
            + (["--last-action"] if last_action else [])
            + (["--critic-inputs"] if critic_inputs else [])
            + (["--fight-on"] if fight_on else [])
            + (["--blow-cost", str(blow_cost)] if blow_cost else [])
            + (["--effort-cost", str(effort_cost)] if effort_cost else [])
            + (["--punch-effort-free", str(punch_effort_free)] if punch_effort_free else [])
            + (["--hard-hit-pay", str(hard_hit_pay)] if hard_hit_pay else [])
            + (["--landing-pay", str(landing_pay)] if landing_pay else [])
            + (["--force-rate-cost", str(force_rate_cost)] if force_rate_cost else [])
            + (["--punch-effort-others"] if punch_effort_others else [])
            + (["--guard-cost", str(guard_cost)] if guard_cost else [])
            + (["--unasked-punch-cost", str(unasked_punch_cost)] if unasked_punch_cost else [])
            + (["--proper-punch-pay", str(proper_punch_pay)] if proper_punch_pay else [])
            + (["--groups", str(groups)] if groups > 1 else []),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        header = self.process.stdout.readline().decode().split()
        sizes = dict(part.split("=") for part in header[1:])
        self.obs, self.act, self.envs = int(sizes["obs"]), int(sizes["act"]), int(sizes["envs"])
        # How many numbers say what each fighter did over its action, for the
        # judge.
        self.amp = int(sizes["amp"])
        # How many numbers at the end of what each fighter sees are for the
        # critics alone (`--critic-inputs`): the actor reads all but these.
        self.critic = int(sizes.get("critic", 0))
        self.amp_seen = None
        # Whether a blow landed by each fighter or on it lately, what it did
        # then not to be judged (`ai_fighters::BLOW_HOLD`).
        self.blows = None
        # The pairs' groups, each its fighters' (first, end), that can be
        # under way at once (`--groups`: `start` and `wait`).
        bounds = [int(part) for part in sizes["groups"].split(",")]
        self.groups = list(zip(bounds[:-1], bounds[1:]))

    def _read(self, count: int, dtype) -> np.ndarray:
        size = np.dtype(dtype).itemsize * count
        data = self.process.stdout.read(size)
        if len(data) != size:
            raise RuntimeError("the engine stopped")
        return np.frombuffer(data, dtype=dtype)

    def reset(self):
        """What each fighter sees, and the move it is asked for, by its place
        in `one_ai.MOVES`."""
        self.process.stdin.write(b"R")
        self.process.stdin.flush()
        seen = self._read(self.envs * self.obs, "<f4").reshape(self.envs, self.obs)
        return seen, self._read(self.envs, "u1")

    def start(self, group: int, actions: np.ndarray):
        """Hands group `group`'s fighters' actions in (`self.groups`) and
        returns at once: the engine's threads step its pairs while the
        learner reads what another group gave. `wait` gives what came of
        them."""
        self.process.stdin.write(b"G" + bytes([group]) + np.ascontiguousarray(actions, dtype="<f4").tobytes())
        self.process.stdin.flush()

    def wait(self, group: int):
        """What came of group `group`'s actions, handed in by `start`: what
        each of its fighters sees for its next action, what each saw as its
        action ended in the move that played it, the rewards, how tries
        ended (0 going on, 1 fell, 2 time up, 4 took no action), and each
        fighter's move now; `amp_seen` and `blows` are then theirs."""
        self.process.stdin.write(b"W" + bytes([group]))
        self.process.stdin.flush()
        first, end = self.groups[group]
        count = end - first
        seen = self._read(count * self.obs, "<f4").reshape(count, self.obs)
        after = self._read(count * self.obs, "<f4").reshape(count, self.obs)
        rewards = self._read(count, "<f4")
        ended = self._read(count, "u1")
        numbers = self._read(count, "u1")
        self.amp_seen = self._read(count * self.amp, "<f4").reshape(count, self.amp).copy()
        self.blows = self._read(count, "u1").astype(bool)
        return seen, after, rewards, ended, numbers

    def reference(self):
        """What the recordings did over each thirtieth of a second, for the
        judge, and each one's move (`rp::training::amp_reference`)."""
        self.process.stdin.write(b"A")
        self.process.stdin.flush()
        count = int(self._read(1, "<u4")[0])
        features = self._read(count * self.amp, "<f4").reshape(count, self.amp).copy()
        return features, self._read(count, "u1").copy()

    def practice_line(self) -> str:
        """How the practice went since it was last asked
        (`PairVecEnv::practice_line`)."""
        self.process.stdin.write(b"P")
        self.process.stdin.flush()
        size = int(self._read(1, "<u4")[0])
        return self._read(size, "u1").tobytes().decode("utf-8")

    def close(self):
        try:
            self.process.stdin.write(b"Q")
            self.process.stdin.flush()
        except OSError:
            pass
        self.process.wait(timeout=30)


def pad_learner_state(state: dict, obs: int, act: int, critic_only: int = 0) -> dict:
    """A saved learner's state (`xqc.Learner.state`) made to see `obs`
    numbers where it saw fewer: the numbers it never saw (such as its last
    action, `--last-action`, which come after all the others) enter each
    network at zero weight, through an input norm that passes them as they
    are, and its replay samples read them as 0. So
    every network acts and judges as it did until it learns to use them;
    XQC's weight normalisation keeps each row's length, which zeros do not
    change. The last `critic_only` of the `obs` numbers are the critics'
    alone (`--critic-inputs`): the actor never sees them, and the critics
    take in those they did not see the same way, at the end of what they
    see, before the action."""
    old = state["actors"]["body.net.1.weight"].shape[-1]
    old_seen = state["critics"]["body.net.1.weight"].shape[-1] - act
    extra = obs - critic_only - old
    tail = critic_only - (old_seen - old)
    if extra < 0 or tail < 0:
        sys.exit(f"the run gone on from sees more than this one: its actor {old} numbers and its critics {old_seen}, against {obs - critic_only} and {obs}")
    if extra == 0 and tail == 0:
        return state
    state = dict(state)

    def norm_keys(saved: dict, width: int, at: int, count: int) -> dict:
        saved = dict(saved)
        for name, fill in (("weight", 1.0), ("bias", 0.0), ("running_mean", 0.0), ("running_var", 1.0)):
            key = f"body.net.0.norm.{name}"
            value = saved[key].view(-1, width)
            pad = torch.full((value.shape[0], count), fill, dtype=value.dtype)
            saved[key] = torch.cat([value[:, :at], pad, value[:, at:]], 1).reshape(-1)
        key = "body.net.1.weight"
        value = saved[key]
        pad = torch.zeros(value.shape[0], value.shape[1], count, dtype=value.dtype)
        saved[key] = torch.cat([value[..., :at], pad, value[..., at:]], -1)
        return saved

    # The actors see the numbers alone; the critics see them, then the
    # action: the actor's new numbers after its own, the critics' own new
    # ones after all they saw.
    if extra:
        state["actors"] = norm_keys(state["actors"], old, old, extra)
        for key in ("critics", "targets"):
            state[key] = norm_keys(state[key], old_seen + act, old, extra)
    if tail:
        for key in ("critics", "targets"):
            state[key] = norm_keys(state[key], old_seen + extra + act, old_seen + extra, tail)
    buffers = []
    for saved in state.get("buffers", []):
        saved = dict(saved)
        # The moment before each (`s0`) too, which the smoothing reads.
        for name in ("s", "s2", "s0"):
            if name not in saved:
                continue
            value = saved[name]
            zeros = lambda count: torch.zeros(value.shape[0], count, dtype=value.dtype)
            saved[name] = torch.cat([value[:, :old], zeros(extra), value[:, old:], zeros(tail)], 1)
        buffers.append(saved)
    if "buffers" in state:
        state["buffers"] = buffers
    return state


def warm_start(learner, run: Path, obs: int, act: int, critic_only: int = 0) -> None:
    """Starts the learner from an earlier run (`--init`): its AI, critics,
    temperature and practice (its `learner.pt`), made to see `obs` numbers
    where they saw fewer (`pad_learner_state`), the last `critic_only` of
    them the critics' alone."""
    saved = torch.load(run / "learner.pt", map_location="cpu", weights_only=False)
    if saved["clips"] != ["all"]:
        sys.exit(f"{run / 'learner.pt'} holds an AI for each of {', '.join(saved['clips'])}, not one for all moves")
    learner.load_state(pad_learner_state(saved["learner"], obs, act, critic_only), [0])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "output" / "movement_ai" / "run")
    parser.add_argument("--init", type=Path, required=True, metavar="RUN", help="the run to go on from: its AI, critics, practice and judge")
    parser.add_argument("--minutes", type=float, default=0, help="how long to practise")
    parser.add_argument("--max-try", type=float, default=None, help="end a try after this many seconds (a time limit, not a failure; 20 s with --fight-on, if not given)")
    parser.add_argument("--groups", type=int, default=2, help="the pairs in this many groups, the engine stepping one while the learner reads what another gave (1: all at once)")
    parser.add_argument("--style-share", type=float, default=0.5, help="the share of the reward for moving as the recordings do")
    parser.add_argument("--actor-rate", type=float, default=3e-4, help="the AI's own learning rate in practice: XQC's 3e-4 (the default since 2026-12-08; it was 3e-5, which the user's direction of 2026-12-06 set aside)")
    parser.add_argument("--entropy-per-action", type=float, default=-0.5, help="how widely the AI tries actions around its own, as XQC's entropy target for each action: XQC's own -0.5, a spread of about 0.15 before the tanh (the default since 2026-12-08); -2 about 0.03")
    parser.add_argument("--anchor", type=float, default=0.0, help="how strongly practice keeps the AI's actions near those it took (TD3+BC); 0, none, as XQC (the default since 2026-12-08; it was 2)")
    parser.add_argument("--arm-anchor", type=float, default=None, help="how strongly practice keeps the arms' aims near those they took, in place of --anchor for them")
    parser.add_argument("--shake-cost", type=float, default=0.0, help="what shaking costs an action's reward, times how much its joints wobbled over it against the recorded person (the punching arm free while it punches)")
    parser.add_argument("--bold-punches", type=float, default=0.0, help="the share of punches thrown in practice with the punching arm aimed at random across its range, held while the fist goes out")
    parser.add_argument("--envs", type=int, default=48)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--utd",
        type=float,
        default=1.0,
        help="updates of the networks for each sample (1, the user's choice: about 1.5 times as fast as XQC's 2, and as good in a test)",
    )
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--critic-width", type=int, default=512)
    parser.add_argument("--actor-width", type=int, default=256, help="the actor's layers' width (an AI grown to it by grow_ai.py --actor-width)")
    parser.add_argument(
        "--aim-smooth",
        type=float,
        default=0.0,
        help="how strongly the AI is taught to keep its own aims from zigzagging (one_ai.aim_smoothing; 0 for not at all): the punching arm free while it punches and every joint free on the first actions after a key, so no key is answered later; the game plays the aims as they come, with no filter",
    )
    parser.add_argument("--aim-smooth-legs", type=float, default=1.0, help="with --aim-smooth: the legs' share of its weight")
    parser.add_argument(
        "--aim-smooth-key",
        type=int,
        default=0,
        help="with --aim-smooth: actions after a key's first on which every joint is free (0: only the first jump; -1: none; with 2 the AI put its zigzags there, run smooth5j)",
    )
    parser.add_argument(
        "--aim-smooth-scale",
        type=float,
        default=0.1,
        help="with --aim-smooth: how far an aim must go one way over three moments, in action units (2 spans a joint's range), to be priced as a move rather than a zigzag (0.1, run smooth5s; the paper's 1 priced a move of a whole unit at 0.76 of a zigzag and the AI left its fists out, run smooth15p)",
    )
    parser.add_argument(
        "--aim-smooth-punch-body",
        type=float,
        default=0.25,
        help="with --aim-smooth: the trunk's and the legs' share of their weight while a punch goes out (0.25, run smooth5s; in full the AI threw its cross with the arm alone, run smooth5k)",
    )
    parser.add_argument(
        "--aim-smooth-order",
        type=int,
        default=2,
        choices=(1, 2),
        help="with --aim-smooth: 2 prices the zigzag over three moments in a row (Grad-CAPS), 1 the change over two (CAPS)",
    )
    parser.add_argument("--lcp", type=float, default=0.0, help="how strongly the played action is kept from changing faster than what the AI sees (a Lipschitz-constrained policy on the action without noise, xqc.py)")
    parser.add_argument("--fight-on", action="store_true", help="pairs fight on after a fall, as the game does, the fallen fighter's AI getting it up (tries of --max-try, 20 s if none)")
    parser.add_argument("--discount", type=float, default=None, help="the discount a step: how far ahead the AI weighs what comes; unless given, XQC's rule for the try's length (1 - 5 / T clipped to 0.95-0.995: 0.992 for tries of 20 s); the return statistics start afresh when it differs from the run gone on from")
    parser.add_argument("--save-every", type=float, default=0.0, help="also save the AI every this many minutes (RUN/minute_K/ais), to see how far it swings")
    parser.add_argument("--blow-cost", type=float, default=0.0, help="what each blow taken costs an action's reward, times its speed over 9 m/s (the guard kept for what it is for)")
    parser.add_argument("--effort-cost", type=float, default=0.0, help="what the muscles' work costs an action's reward, times how hard they worked, 0 at rest to 1 all pulling their hardest (World::muscle_effort)")
    parser.add_argument("--no-checkup", action="store_true", help="skip the check-up at the end (checkup.py, RUN/checkup.txt)")
    parser.add_argument("--punch-effort-free", type=float, default=0.0, help="with --effort-cost: the muscles' work costs nothing for this many seconds after a punch's key")
    parser.add_argument("--hard-hit-pay", type=float, default=0.0, help="a punch landing on the head is paid up to this once more, by its speed over 9 m/s squared and how soon after its key")
    parser.add_argument(
        "--punch-effort-others",
        action="store_true",
        help="with --punch-effort-free: the other arm and the head still pay for their work while a punch's work is free, only the punching arm, the trunk and the legs going free (with the whole body free, one jab key brought the rear hand's punch too in 6 of 8 presses, run smooth5s)",
    )
    parser.add_argument(
        "--guard-cost",
        type=float,
        default=0.0,
        help="what a hand off its guard costs an action, times how far each hand not punching stands from where its guard holds it beyond 0.10 m, in metres (World::guard_off)",
    )
    parser.add_argument("--lr-decay", action="store_true", help="the learning rates decay linearly to a tenth over the run's --minutes, as XQC's own config has it (lr_end), the actor's and the temperature's at a third of that pace as XQC's code counts them")
    parser.add_argument("--stop-samples", type=int, default=0, help="end practice at this many samples (and --minutes, if given, whichever comes first), so that runs on a busy PC can be set side by side; the learning-rate decay then follows the samples")
    parser.add_argument("--lr-decay-carry", action="store_true", help="with --lr-decay: go on with the decay from where the run gone on from left it, one decay over the runs together, rather than from full rates")
    parser.add_argument("--bounded-scale", action="store_true", help="rewards also divided by the largest discounted return over the critics' top atom, if larger than its spread (SimbaV2's normaliser), so no target lies past the critics' scale")
    parser.add_argument("--fresh-critics", action="store_true", help="new critics, the AI kept (the carried-on critics' deeper layers held 16 to 36%% dormant units)")
    parser.add_argument(
        "--proper-punch-pay",
        type=float,
        default=0.0,
        help="what a proper punch is paid once, by its fist's speed, how soon after its key it reached full length or landed, and how level with the jaw, whether or not it landed; with it nothing pays the fist for coming nearer the jaw, so stepping or lunging in earns nothing (the user: the player decides the distance)",
    )
    parser.add_argument(
        "--unasked-punch-cost",
        type=float,
        default=0.0,
        help="what a punch no key asked for costs an action, times how straight each arm stands past 0.8 of its length with no punch of its own under way, or straightening again within its punch (the user's rule: one key, one punch with that arm)",
    )
    parser.add_argument("--force-rate-cost", type=float, default=0.0, help="what the muscles switching on and off cost each action's reward, times how far they changed how hard they are switched on over it, weighed by strength (1 for every muscle switched fully once), the punching arm free while its punch is under way: building force fast costs a person energy (van der Zee and Kuo 2021)")
    parser.add_argument("--landing-pay", type=float, default=0.0, help="a punch paid by what it does: up to this, once, as it lands on the head, by its speed over 9 m/s squared and how soon after its key, and a quarter of that again as its fist comes back to the guard soon after; its fist coming to the jaw paid only while it goes out (until it lands, at most 0.7 s), each action after paid as standing is (0: each action paid as before, a fist held out or touching the jaw paid on every action)")
    parser.add_argument("--last-action", action="store_true", help="the AI also sees the action it chose last, after all it sees (a run gone on from that did not takes it in at zero weight)")
    parser.add_argument(
        "--critic-inputs",
        action="store_true",
        help="the critics also see what the AI does not (the floor's push on the feet; the other fighter's hips, fists, lean and move), after all it sees; the AI's own inputs unchanged (asymmetric actor-critic)",
    )
    parser.add_argument("--fresh-buffer", action="store_true", help="leave the run's buffer behind (its samples gathered under other rewards or recordings)")
    parser.add_argument("--judge-window", type=int, default=1, help="how many actions in a row the style judge sees (one cannot show a shake)")
    parser.add_argument("--critic-depth", type=int, default=4)
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="change one of the fighters' Materials, as strike_scenarios --set does (repeatable)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0, help="seeds the networks, the actions, and the players' keys")
    parser.add_argument("--actor-freeze", type=int, default=0, help="updates of the critics before the AI's actions learn, for critics that must first learn a new reward")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    import export_policy
    import one_ai

    one_ai.train(args, Engine, warm_start, export_policy, args.discount or one_ai.xqc_discount(args.max_try)[0])


if __name__ == "__main__":
    main()
