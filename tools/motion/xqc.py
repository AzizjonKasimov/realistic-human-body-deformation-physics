"""XQC (Palenicek et al., ICLR 2026, https://arxiv.org/abs/2509.25174, code
MIT at https://github.com/danielpalenicek/xqc), rebuilt in PyTorch for
`train.py --algo xqc`: soft actor-critic whose critics normalise every layer
(batch norm before each activation, each layer's weights projected back to
unit length per output after every step) and learn a categorical value (101
atoms on -5 to 5, C51's projection), the actor and temperature updated every
third update. The paper makes two updates a sample; `train.py` makes one
(`--utd 1`, the user's choice on 2026-12-04): with two, the GPU's learning,
not the engine, was the slower half of each step on this PC, and a move
alone took about 394 samples a second against 600 with one, while one
learned the advance about as well (from scratch to 50,000 samples, one
seed, scores within 0.05 of each other). Off-policy, it learns from far
fewer samples than PPO, and `train.py`'s summary says which half was slower
in each run.

Followed from the paper and its code (`conf/agent/base_agent.yaml`,
`xqc.yaml`): 4 x 512 critic and 4 x 256 actor layers, batch norm eps 1e-3
and momentum 0.01 (flax's 0.99); the
current and next state-actions pass each critic, and the target critic,
together, so batch norm sees both; the target critic picks, per sample, the
one of two with the lower expected value; Polyak 0.005; Adam 3e-4, which
the code decays linearly to 3e-5 over the run, the actor's and
temperature's schedules counting only the updates they make (`one_ai.py`,
`--lr-decay`); temperature from 0.01 toward an entropy of -|A|/2; rewards
divided by the running spread of the discounted return; discount 1 - 5 / T
clipped to 0.95-0.995 for episodes of T steps (`train.py`); the actor's
batch-norm statistics moved by its own loss's pass alone, at every update;
5,000 random actions to start. No observation scaling: the input's batch
norm scales them.

Several moves learn at once, each with its own actor, critics and
temperature, all of them updated together as one batch of networks (each
layer one batched matrix product, each batch norm one over every network's
channels, Adam fused): on this PC's RTX 4060 laptop GPU, with it free, one
update of five moves' networks, for a fighter that sees 67 numbers and turns
18 joints, takes 5.7 ms (`train.py --bench-learner --clips ...`), so a step
of 48 fighters, 19.2 updates at two a sample, takes the GPU about 110 ms,
longer than the engine takes to step them (80 to 95 ms). Batches are 128
rather than the paper's 256: its Figure 10 found 128 and 512 learn as 256
does, and so it did here
(the advance alone, 140,000 samples: tracking score 0.63 and kept up 97%,
the runs with 256 0.62-0.68 and 83-95%), for less work an update; smaller
critics did not keep up (4 x 256 reached 0.57, 2 x 512 0.58, 3 x 512 about
0.60), though `--critic-width` and `--critic-depth` set them for quick
trials.
"""

from __future__ import annotations

import contextlib
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ATOMS, V_MIN, V_MAX = 101, -5.0, 5.0
TAU = 0.005
LR = 3e-4
POLICY_DELAY = 3
WARMUP = 5000
ACTOR_WIDTH, ACTOR_DEPTH = 256, 4
# Grad-CAPS's small constant under the aim's way over three moments (its
# paper gives none), in action units (-1 to 1): a zigzag is priced in full.
SMOOTH_EPSILON = 0.01


def _body(inputs: int, width: int, depth: int) -> nn.Sequential:
    """Batch norm on the inputs, then `depth` x [linear (no bias), batch norm, ReLU]."""
    layers: list[nn.Module] = [nn.BatchNorm1d(inputs, eps=1e-3, momentum=0.01)]
    size = inputs
    for _ in range(depth):
        linear = nn.Linear(size, width, bias=False)
        nn.init.orthogonal_(linear.weight, math.sqrt(2))
        layers += [linear, nn.BatchNorm1d(width, eps=1e-3, momentum=0.01), nn.ReLU()]
        size = width
    return nn.Sequential(*layers)


@torch.no_grad()
def project_weights(module: nn.Module) -> None:
    """Each linear layer's weights back onto unit length per output (XQC's
    weight normalisation, done after every optimiser step, not a
    reparametrisation). A row marked growing (`Actors`'s heads, a new
    output an AI grown to a new body starts at zero, `grow_ai.py`) keeps
    the length it has learned while that is under 1, and is a row like the
    others from when it reaches it: projected at once, the first update's
    tiny step would come out at full length, a new aim at full swing."""
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            layer.weight.div_(layer.weight.norm(dim=1, keepdim=True).clamp_min(1e-12))
        elif isinstance(layer, Linears):
            length = layer.weight.norm(dim=2, keepdim=True)
            growing = getattr(layer, "growing", None)
            if growing is None:
                layer.weight.div_(length.clamp_min(1e-12))
            else:
                grow = growing.unsqueeze(-1)
                layer.weight.div_(torch.where(grow, length.clamp_min(1.0), length.clamp_min(1e-12)))
                growing.logical_and_(length.squeeze(-1) < 1.0)


@contextlib.contextmanager
def stats_frozen(module: nn.Module):
    """Batch norm in `module` normalising each batch by its own statistics,
    as in training, while the running statistics the AI plays with stay as
    they are: for the actor's extra passes (its anchor, LCP and smoothing
    terms). In XQC's code only the actor's own loss pass moves them; ours
    moved them two to four times an update, on batches a third of which,
    in the smoothing pass of a run gone on with its buffer, were rows of
    zeros (the moment before, never saved), so the game's AI read its
    inputs scaled as it had never learned on (2026-12-08 review). Momentum
    0 leaves them as they are; read when a CUDA graph is recorded, it
    holds at every replay."""
    norms = [layer for layer in module.modules() if isinstance(layer, nn.BatchNorm1d)]
    kept = [layer.momentum for layer in norms]
    for layer in norms:
        layer.momentum = 0.0
    try:
        yield
    finally:
        for layer, momentum in zip(norms, kept):
            layer.momentum = momentum


class Actor(nn.Module):
    """One move's actor, as it is saved, played (`train.py --play`), and
    exported for the engine (`export_policy.py`)."""

    def __init__(self, obs: int, act: int, width: int = ACTOR_WIDTH):
        super().__init__()
        self.body = _body(obs, width, ACTOR_DEPTH)
        self.mean = nn.Linear(width, act)
        self.log_std = nn.Linear(width, act)
        nn.init.orthogonal_(self.log_std.weight, 1.0)
        project_weights(self)

    def forward(self, obs: torch.Tensor):
        hidden = self.body(obs)
        return self.mean(hidden), self.log_std(hidden).clamp(-10.0, 2.0)

    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self(obs)[0])


class Linears(nn.Module):
    """`count` linear layers side by side: x [count, B, inputs] -> [count, B,
    outputs], one batched matrix product. Each is initialised as one
    `nn.Linear` would be (orthogonal with `gain`, or PyTorch's default)."""

    def __init__(self, count: int, inputs: int, outputs: int, gain=None, bias=False):
        super().__init__()
        weight = torch.empty(count, outputs, inputs)
        for k in range(count):
            if gain is None:
                nn.init.kaiming_uniform_(weight[k], a=math.sqrt(5))
            else:
                nn.init.orthogonal_(weight[k], gain)
        self.weight = nn.Parameter(weight)
        bound = 1.0 / math.sqrt(inputs)
        self.bias = nn.Parameter(torch.empty(count, 1, outputs).uniform_(-bound, bound)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.bmm(x, self.weight.transpose(1, 2))
        return y if self.bias is None else y + self.bias


class Norms(nn.Module):
    """Batch norm for `count` networks side by side: x [count, B, D], each
    network's channels normalised over its own batch (one `BatchNorm1d` over
    all their channels)."""

    def __init__(self, count: int, size: int):
        super().__init__()
        self.count, self.size = count, size
        self.norm = nn.BatchNorm1d(count * size, eps=1e-3, momentum=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        count, batch, size = x.shape
        y = self.norm(x.transpose(0, 1).reshape(batch, count * size))
        return y.view(batch, count, size).transpose(0, 1)


class Bodies(nn.Module):
    """`count` networks' bodies side by side, each as `_body` builds one."""

    def __init__(self, count: int, inputs: int, width: int, depth: int):
        super().__init__()
        layers: list[nn.Module] = [Norms(count, inputs)]
        size = inputs
        for _ in range(depth):
            layers += [Linears(count, size, width, gain=math.sqrt(2)), Norms(count, width), nn.ReLU()]
            size = width
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Critics(nn.Module):
    """`count` categorical critics side by side."""

    def __init__(self, count: int, inputs: int, width: int, depth: int):
        super().__init__()
        self.body = Bodies(count, inputs, width, depth)
        self.head = Linears(count, width, ATOMS, bias=True)
        project_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


class Actors(nn.Module):
    """One actor for each move, side by side."""

    def __init__(self, count: int, obs: int, act: int, width: int = ACTOR_WIDTH):
        super().__init__()
        self.width = width
        # What it sees: the first `inputs` numbers of any state given it, so
        # that states ending with what only the critics see
        # (`Learner(critic_only=...)`) pass through it unchanged.
        self.inputs = obs
        self.body = Bodies(count, obs, width, ACTOR_DEPTH)
        self.mean = Linears(count, width, act, bias=True)
        self.log_std = Linears(count, width, act, gain=1.0, bias=True)
        # The heads' rows still growing from zero (`project_weights`): none
        # in a new actor.
        for head in (self.mean, self.log_std):
            head.register_buffer("growing", torch.zeros(count, act, dtype=torch.bool))
        project_weights(self)
        # Numbers it sees that are hidden from it, each state's with the
        # share `hide_share` (`hide`): none until asked. Kept out of its
        # saved state, so that a run gone on from, and the exported AI, see
        # no trace of them.
        self.masked = None
        self.hide_share = None

    def hide(self, columns) -> None:
        """Hides the numbers at `columns` of what it sees, each state's all at
        once with the share `hide_share` (a tensor on its device, 0 until
        filled; filled in place, so that updates recorded as CUDA graphs read
        it at their next replay): the one AI's move and the move's age, taken
        from it as it learns to move by its targets alone (`one_ai.py`'s
        `--hide-moves-over`). Asked before the first update, which records
        the graphs."""
        device = next(self.parameters()).device
        self.masked = torch.zeros(self.inputs, device=device)
        self.masked[list(columns)] = 1.0
        self.hide_share = torch.zeros((), device=device)

    def forward(self, obs: torch.Tensor):
        seen = obs[..., : self.inputs]
        if self.masked is not None:
            dropped = (torch.rand(seen.shape[:-1] + (1,), device=seen.device) < self.hide_share).to(seen.dtype)
            seen = seen * (1.0 - dropped * self.masked)
        hidden = self.body(seen)
        return self.mean(hidden), self.log_std(hidden).clamp(-10.0, 2.0)

    def sample(self, obs: torch.Tensor):
        """Tanh-squashed Gaussian actions and their log-probabilities."""
        mean, log_std = self(obs)
        std = log_std.exp()
        u = mean + std * torch.randn_like(mean)
        action = torch.tanh(u)
        log_prob = (-0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        log_prob = log_prob - (2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))).sum(-1)
        return action, log_prob

    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self(obs)[0])

    def _pairs(self):
        """(this module's per-network tensors, the `Actor`'s name for one
        network's slice, how to slice), body first."""
        pairs = []
        body = list(self.body.net)
        for at, layer in enumerate(body):
            if isinstance(layer, Norms):
                size = layer.size
                for name in ("weight", "bias", "running_mean", "running_var"):
                    pairs.append((getattr(layer.norm, name), f"body.{at}.{name}", ("norm", size)))
            elif isinstance(layer, Linears):
                pairs.append((layer.weight, f"body.{at}.weight", ("linear", None)))
        for head in ("mean", "log_std"):
            layer = getattr(self, head)
            pairs.append((layer.weight, f"{head}.weight", ("linear", None)))
            pairs.append((layer.bias, f"{head}.bias", ("bias", None)))
        return pairs

    @torch.no_grad()
    def actor_state(self, k: int) -> dict:
        """Network `k` as one `Actor`'s state dict."""
        state = {}
        for tensor, name, (kind, size) in self._pairs():
            if kind == "norm":
                state[name] = tensor[k * size : (k + 1) * size].detach().cpu().clone()
            elif kind == "linear":
                state[name] = tensor[k].detach().cpu().clone()
            else:
                state[name] = tensor[k, 0].detach().cpu().clone()
        # BatchNorm1d's step counters, which `Actor` keeps too (unused with
        # a momentum set).
        for name in Actor(1, 1).state_dict():
            if name.endswith("num_batches_tracked"):
                state[name] = torch.tensor(0)
        return state

    @torch.no_grad()
    def load_actor(self, k: int, state: dict) -> None:
        """Network `k` set from one `Actor`'s state dict (a warm start)."""
        for tensor, name, (kind, size) in self._pairs():
            value = state[name].to(tensor.device)
            if kind == "norm":
                tensor[k * size : (k + 1) * size].copy_(value)
            elif kind == "linear":
                tensor[k].copy_(value)
            else:
                tensor[k, 0].copy_(value)


def project_distribution(target_atoms: torch.Tensor, probs: torch.Tensor, atoms: torch.Tensor) -> torch.Tensor:
    """C51's projection of `probs` at shifted atom places back onto the fixed atoms."""
    delta = (V_MAX - V_MIN) / (ATOMS - 1)
    place = (target_atoms - V_MIN) / delta
    lower, upper = place.floor(), place.ceil()
    lower_weight = upper - place
    upper_weight = place - lower
    exact = lower == upper
    lower_weight = torch.where(exact, torch.ones_like(lower_weight), lower_weight)
    out = torch.zeros_like(probs)
    out.scatter_add_(-1, lower.long().clamp(0, ATOMS - 1), probs * lower_weight)
    out.scatter_add_(-1, upper.long().clamp(0, ATOMS - 1), probs * upper_weight)
    return out


class Learner:
    """XQC for `moves` moves at once: a replay buffer for each on the device,
    and their actors, critics (two each), targets and temperatures as
    batches of networks, updated together."""

    def __init__(
        self,
        moves: int,
        obs: int,
        act: int,
        gammas,
        capacity: int,
        device: torch.device,
        critic_width: int = 512,
        critic_depth: int = 4,
        batch: int = 128,
        smooth=0.0,
        lcp=0.0,
        actor_width: int = ACTOR_WIDTH,
        smooth_free=None,
        smooth_second: bool = False,
        bounded_scale: bool = False,
        critic_only: int = 0,
        lcp_free=None,
    ):
        self.moves, self.obs_size, self.act_size, self.device = moves, obs, act, device
        # The last `critic_only` of the `obs` numbers a state holds are for
        # the critics alone (`train.py --critic-inputs`, an asymmetric
        # actor-critic, Pinto et al. 2017): the actors see the numbers before
        # them, the critics all of them; the buffers keep them all.
        self.critic_only = critic_only
        # How strongly the actors are kept from changing what they do faster
        # than what they see changes (`_step`, LCP), and which of what they
        # see it leaves out (`lcp_free`, places in the actor's inputs): the
        # one AI's key, move and the other fighter (`one_ai.lcp_free_inputs`),
        # so that it still answers a key at once.
        self.lcp = float(lcp)
        self.lcp_mask = torch.ones(obs - critic_only, device=device)
        if lcp_free is not None:
            self.lcp_mask[list(lcp_free)] = 0.0
        self.batch = batch
        # How much the actors are taught to keep their aim from jumping
        # between one moment and the next (`_step`, CAPS): one weight for
        # every joint, or one each.
        weights = np.broadcast_to(np.asarray(smooth, np.float32), (act,))
        self.smooth = float(weights.sum()) > 0.0
        self.smooth_weights = torch.as_tensor(weights.copy(), device=device)
        # Moments left out of it, joint by joint (`smooth_mask`), for the
        # one AI: a dict of where the jab's and the cross's flags and the
        # move's age are in what it sees ("jab", "cross", "age"), the age
        # until which a punch's arm is free ("free_until"), each punch's
        # arm's joints ("arms"), the age a punch's clock starts at
        # ("punch_start"), and how long after a move's start every joint is
        # free ("key_free", as the move's age counts it), so that the first
        # actions after a key answer it at once; None for none.
        self.smooth_free = smooth_free
        if smooth_free is not None:
            arms = torch.zeros((2, act), device=device)
            for k, joints in enumerate(smooth_free["arms"]):
                arms[k, list(joints)] = 1.0
            self.smooth_arms = arms
            # The joints that drive a punch from the floor up (the trunk
            # and the legs, "body"), counted at "body_share" of their weight
            # while a punch goes out ("body_until", as the move's age counts
            # it); 1 for all the time.
            body = torch.zeros(act, device=device)
            body[list(smooth_free.get("body", []))] = 1.0
            self.smooth_body = body
            self.smooth_body_share = float(smooth_free.get("body_share", 1.0))
        # How far an aim must go one way over three moments, in action units,
        # to count as a move rather than a zigzag (`zigzag_price`): the
        # paper's 1 (its own actions' scale) still priced a move of a whole
        # unit at 0.76 of a zigzag and half a unit at 0.96, so the AI left
        # its fists out after punching rather than pay to bring them back
        # (run smooth15p).
        self.smooth_scale = float((smooth_free or {}).get("scale", 1.0))
        # The smoothing on how each aim's change changes, over three moments
        # in a row (Grad-CAPS, `_step`), in place of on its change over two:
        # each sample keeps the moment before its own (`s0`, and `v0` 1 where
        # it was the same fighter's, one action before, in the same try).
        self.smooth_second = bool(smooth_second) and self.smooth
        self.graphs = device.type == "cuda"
        if self.graphs:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        # Network 2k and 2k + 1 are move k's two critics.
        self.critics = Critics(2 * moves, obs + act, critic_width, critic_depth).to(device)
        self.targets = copy.deepcopy(self.critics)
        self.actors = Actors(moves, obs - critic_only, act, actor_width).to(device)
        self.log_alpha = torch.full((moves,), math.log(0.01), device=device, requires_grad=True)
        self.entropy_target = -act / 2.0
        # Adam fused into one kernel per step, and safe to record in a CUDA graph.
        # Learning rates as tensors on the device, which a recorded update
        # reads when it is replayed, so that they can change during a run
        # (`set_rates`, XQC's own linear decay to a tenth, `--lr-decay`).
        self.critic_opt = self._adam(self.critics.parameters())
        self.actor_opt = self._adam(self.actors.parameters())
        self.alpha_opt = self._adam([self.log_alpha])
        self.atoms = torch.linspace(V_MIN, V_MAX, ATOMS, device=device)
        self.gamma = torch.as_tensor(np.asarray(gammas, np.float32), device=device).view(moves, 1)
        self.gamma_of = [float(gamma) for gamma in gammas]
        # What each update reads, set before it runs: how many samples each
        # buffer holds, and each move's reward scale.
        self.filled = torch.ones(moves, 1, device=device)
        self.scale = torch.ones(moves, 1, device=device)
        self.critic_graph = None
        self.full_graph = None
        self.capacity = capacity
        self.s = torch.zeros((moves, capacity, obs), device=device)
        self.a = torch.zeros((moves, capacity, act), device=device)
        self.r = torch.zeros((moves, capacity), device=device)
        self.s2 = torch.zeros((moves, capacity, obs), device=device)
        self.d = torch.zeros((moves, capacity), device=device)
        if self.smooth_second:
            self.s0 = torch.zeros((moves, capacity, obs), device=device)
            self.v0 = torch.zeros((moves, capacity), device=device)
        self.size = [0] * moves
        self.next = [0] * moves
        self.updates = 0
        # The updates queued since the last `wait`, and events before the
        # first and after the last, so that the GPU's own clock times them.
        self.queued = 0
        if self.graphs:
            self.queued_from = torch.cuda.Event(enable_timing=True)
            self.queued_to = torch.cuda.Event(enable_timing=True)
        # Updates before the actors learn: for actors taken from an earlier
        # run with critics learned afresh (`train.py --init`).
        self.actor_frozen_until = 0
        # How strongly the actors are kept near the actions they actually
        # took, the ones in their buffers (`_step`), when `anchoring` (set
        # before the first update): a weight for each action on the device,
        # so that it can change between replays of the recorded updates.
        self.anchoring = False
        self.anchor = torch.zeros(act, device=device)
        # Each move's running spread of the discounted return, which its
        # rewards are divided by (XQC's reward normalisation), followed per
        # fighter.
        self.returns: dict = {}
        self.ret = [[1e-4, 0.0, 0.0] for _ in range(moves)]
        # With `bounded_scale`, the rewards are also divided by the largest
        # discounted return seen over the critics' top atom, whichever is
        # larger (SimbaV2's normaliser, Lee et al. 2025, arXiv 2502.15280:
        # r / max(sqrt(var G + eps), max|G| / G_max)), so that no target lies
        # past the critics' scale however large the mean return grows beside
        # its spread; XQC divides by the spread alone.
        self.bounded_scale = bounded_scale
        self.ret_max = [0.0] * moves
        # How far through XQC's learning-rate decay the learner is, from 0
        # (full rates) to 1 (a tenth), carried from run to run (`state`), so
        # that a run gone on from a decayed one does not start again at
        # full rate (`one_ai.py`, `--lr-decay`).
        self.decay_done = 0.0
        # The discounts the returns were measured under, saved with them.
        self.saved_gammas = None

    def ready(self) -> bool:
        """Every move has its first random samples: learning may start."""
        return min(self.size) >= WARMUP

    def _refresh_scale(self) -> None:
        """Each move's reward scale from its running return statistics: one
        over the discounted return's spread (XQC), or with `bounded_scale` one
        over the larger of that and the largest return over the top atom."""
        self.scale.copy_(
            torch.tensor(
                [
                    [1.0 / max(math.sqrt(m2 / count + 1e-8), self.ret_max[m] / V_MAX if self.bounded_scale else 0.0)]
                    for m, (count, _, m2) in enumerate(self.ret)
                ]
            )
        )

    def _adam(self, parameters) -> torch.optim.Adam:
        """XQC's Adam at `LR`: fused into one kernel, safe to record in a CUDA
        graph, and its rate a tensor there (`set_rates`)."""
        if self.graphs:
            return torch.optim.Adam(parameters, lr=torch.tensor(LR, device=self.device), capturable=True, fused=True)
        return torch.optim.Adam(parameters, lr=LR)

    def set_rates(self, critic=None, actor=None, alpha=None) -> None:
        """Sets the learning rates of the critics, the actors and the
        temperature (those given), in place, so that updates already
        recorded as CUDA graphs take them at their next replay."""
        for optimizer, rate in ((self.critic_opt, critic), (self.actor_opt, actor), (self.alpha_opt, alpha)):
            if rate is None:
                continue
            for group in optimizer.param_groups:
                if torch.is_tensor(group["lr"]):
                    group["lr"].fill_(float(rate))
                else:
                    group["lr"] = float(rate)

    def reset_critics(self) -> None:
        """New critics, targets and their optimiser, the actors kept: for a run
        gone on from another whose critics have worn (dormant units, 16 to 36%
        of the deeper layers' in the long runs, `learner_health.py`), as the
        resets of Nikishin et al. 2022 renew a network's plasticity. Call it
        before the first update, which records the graphs."""
        count = self.critics.body.net[1].weight.shape[0]
        width = self.critics.body.net[1].weight.shape[1]
        depth = sum(1 for layer in self.critics.body.net if isinstance(layer, Linears))
        rate = self.critic_opt.param_groups[0]["lr"]
        rate = float(rate) if torch.is_tensor(rate) else rate
        self.critics = Critics(count, self.obs_size + self.act_size, width, depth).to(self.device)
        self.targets = copy.deepcopy(self.critics)
        self.critic_opt = self._adam(self.critics.parameters())
        self.set_rates(critic=rate)

    def act(self, obs: np.ndarray, moves: np.ndarray, deterministic=False) -> np.ndarray:
        """An action for each fighter from its move's actor: sampled to
        explore, or its mean; the actors' batch norms on their running
        statistics."""
        self.actors.eval()
        with torch.no_grad():
            x = torch.as_tensor(np.array(obs, np.float32), device=self.device)
            x = x.unsqueeze(0).expand(self.moves, -1, -1)
            action = self.actors.deterministic(x) if deterministic else self.actors.sample(x)[0]
            pick = torch.as_tensor(np.asarray(moves), dtype=torch.long, device=self.device)
            chosen = action[pick, torch.arange(len(pick), device=self.device)]
        self.actors.train()
        return chosen.cpu().numpy()

    def store(self, moves, fighters, s, a, r, s2, done, s0=None, v0=None) -> None:
        """Each fighter's transition into its move's buffer: `moves` the
        move of each, `fighters` which fighter it is (for its running
        return); with `smooth_second`, `s0` the moment before each and `v0`
        1 where that was the same fighter's, one action before, in the same
        try (none given: none known)."""
        moves = np.asarray(moves)
        r, done = np.asarray(r, np.float32), np.asarray(done, np.float32)
        # Where each goes: its move's buffer, at that buffer's next slots.
        slots = np.zeros(len(moves), np.int64)
        for m in range(self.moves):
            pick = np.nonzero(moves == m)[0]
            if len(pick) == 0:
                continue
            slots[pick] = (np.arange(len(pick)) + self.next[m]) % self.capacity
            self.next[m] = (self.next[m] + len(pick)) % self.capacity
            self.size[m] = min(self.size[m] + len(pick), self.capacity)
            # The discounted return per fighter, and its running spread
            # (Welford), for this move.
            gamma = float(self.gamma_of[m])
            stats = self.ret[m]
            for i in pick:
                key = (m, int(fighters[i]))
                value = float(r[i]) + gamma * self.returns.get(key, 0.0)
                self.returns[key] = 0.0 if done[i] else value
                stats[0] += 1.0
                delta = value - stats[1]
                stats[1] += delta / stats[0]
                stats[2] += delta * (value - stats[1])
                self.ret_max[m] = max(self.ret_max[m], abs(value))
        # One copy to the GPU of the samples and one of where they go: each
        # copy from the CPU waits for the GPU to finish what is queued, so
        # copying piece by piece, or before each update, kept the GPU from
        # working while the engine stepped.
        data = np.concatenate([np.asarray(s), np.asarray(a), r[:, None], np.asarray(s2), done[:, None]], 1)
        data = torch.as_tensor(data.astype(np.float32), device=self.device)
        where = torch.as_tensor(np.stack([moves.astype(np.int64), slots]), device=self.device)
        o, k = self.obs_size, self.act_size
        self.s[where[0], where[1]] = data[:, :o]
        self.a[where[0], where[1]] = data[:, o : o + k]
        self.r[where[0], where[1]] = data[:, o + k]
        self.s2[where[0], where[1]] = data[:, o + k + 1 : 2 * o + k + 1]
        self.d[where[0], where[1]] = data[:, -1]
        if self.smooth_second:
            if s0 is None:
                # No moment before known: the moment itself stands in, as
                # `one_ai.Moments.before` does, so that batch norm never
                # sees rows of zeros; `known` keeps it out of the loss.
                before = data[:, :o]
                known = torch.zeros(len(moves), device=self.device)
            else:
                before = torch.as_tensor(np.asarray(s0, np.float32), device=self.device)
                known = torch.as_tensor(np.asarray(v0, np.float32), device=self.device)
            self.s0[where[0], where[1]] = before
            self.v0[where[0], where[1]] = known
        # What the updates read, refreshed once a step: how full each buffer
        # is, and each move's reward scale.
        self.filled.copy_(torch.tensor([[float(max(size, 1))] for size in self.size]))
        self._refresh_scale()

    def empty_buffers(self) -> None:
        """Every move's buffer emptied, the networks kept: a run gone on
        from (`train.py --init`) whose samples were gathered under other
        rewards or what the fighters see (`--fresh-buffer`)."""
        self.size = [0] * self.moves
        self.next = [0] * self.moves
        self.returns = {}
        self.filled.copy_(torch.ones(self.moves, 1))

    def forget_returns(self, fighter: int) -> None:
        """A fighter's move changed or its try ended: its running returns
        start again."""
        for m in range(self.moves):
            self.returns.pop((m, fighter), None)

    def update(self) -> None:
        """One update of every move's critics, and every third of their
        actors and temperatures too, replayed from a CUDA graph on the GPU:
        nothing in it waits for the GPU, so updates queue up while the engine
        steps, until `wait`."""
        self.updates += 1
        full = self.updates % POLICY_DELAY == 0 and self.updates > self.actor_frozen_until
        if not self.graphs:
            self._step(full)
            return
        if self.full_graph is None:
            self._capture()
        # Marked after the graphs are first recorded, which runs updates of
        # its own and waits for them, so that only the replays are timed.
        if not self.queued:
            self.queued_from.record()
        (self.full_graph if full else self.critic_graph).replay()
        self.queued_to.record()
        self.queued += 1

    def wait(self) -> float:
        """Waits until the updates queued since the last wait have run, and
        gives the GPU's time on them in seconds, by its own clock (0 if none
        were queued, and without the GPU, where each update runs as it is
        asked for). Any copy between the CPU and the GPU would wait for them
        too (`store`, `act`), unseen: `train.py` waits here right after the
        engine's step, so that its report can say how long the loop waited
        and whether the GPU's learning or the engine was the slower half."""
        if not self.queued:
            return 0.0
        self.queued_to.synchronize()
        self.queued = 0
        return self.queued_from.elapsed_time(self.queued_to) / 1000.0

    def smooth_mask(self, s: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        """Which joints' aims the smoothing counts from moment `s` to the
        next, `s2` (1 counted, 0 free), [moves, batch, act]: the punching
        arm is free while its punch is under way, as `one_ai.ShakePrice`
        frees it, so that a punch goes out as fast as the arm throws it; and
        every joint is free on the first actions after a key (the move's age
        at `s2` under "key_free"), so that a key is answered at once. Only
        arithmetic on the batch, so it can be recorded in a CUDA graph."""
        free = self.smooth_free
        punching = (s[..., free["age"]] < free["free_until"]).float()
        jab = (s[..., free["jab"]] > 0.5).float() * punching
        cross = (s[..., free["cross"]] > 0.5).float() * punching
        mask = 1.0 - jab.unsqueeze(-1) * self.smooth_arms[0] - cross.unsqueeze(-1) * self.smooth_arms[1]
        # A punch's clock starts at "punch_start" (`one_ai::move_clock_start`),
        # every other move's at 0.
        struck = ((s2[..., free["jab"]] > 0.5) | (s2[..., free["cross"]] > 0.5)).float()
        fresh = (s2[..., free["age"]] - free["punch_start"] * struck < free["key_free"]).float()
        return mask * (1.0 - fresh).unsqueeze(-1)

    def punch_body(self, *states: torch.Tensor) -> torch.Tensor:
        """Each joint's share of its smoothing while a punch goes out at any
        of `states` (`smooth_body_share` for the trunk and the legs, which
        drive a punch from the floor up, 1 for the rest), [moves, batch,
        act]: priced in full, they made the AI throw its cross with the arm
        alone, lifting it first, and land 483 ms after the key where it had
        landed at 150 (run smooth5k). A share, not freed: joints left free
        after each key took all the AI's zigzags (run smooth5j)."""
        free = self.smooth_free
        out = torch.zeros(states[0].shape[:-1], device=states[0].device)
        for state in states:
            punching = ((state[..., free["jab"]] > 0.5) | (state[..., free["cross"]] > 0.5)).float()
            out = torch.maximum(out, punching * (state[..., free["age"]] < free["body_until"]).float())
        return 1.0 - (1.0 - self.smooth_body_share) * out.unsqueeze(-1) * self.smooth_body

    def zigzag_price(self, before: torch.Tensor, now: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        """Each joint's Grad-CAPS price for its aims at three moments in a
        row: how much the aim's change changed, times tanh(scale / (how far
        the aim went over the three + epsilon)), so that a zigzag costs in
        full and a move one way further than `smooth_scale` costs little.
        The discount is a weight, out of the gradient, so that the AI is not
        taught to move further to earn it (with the paper's scale its pull
        that way was a few hundredths of the price's own, at a scale of 0.1
        several times larger)."""
        way = (after - before).abs().detach()
        return (after - 2.0 * now + before).abs() * torch.tanh(self.smooth_scale / (way + SMOOTH_EPSILON))

    def smooth_pair_weights(self, s: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        """Each joint's smoothing weight for the change from `s` to `s2`."""
        weights = self.smooth_weights
        if self.smooth_free is not None:
            weights = weights * self.smooth_mask(s, s2)
            if self.smooth_body_share != 1.0:
                weights = weights * self.punch_body(s)
        return weights

    def smooth_triple_weights(self, s0: torch.Tensor, s: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        """Each joint's smoothing weight for the zigzag over `s0`, `s` and
        `s2`."""
        weights = self.smooth_weights
        if self.smooth_free is not None:
            weights = weights * self.smooth_mask(s0, s) * self.smooth_mask(s, s2)
            if self.smooth_body_share != 1.0:
                weights = weights * self.punch_body(s0, s)
        return weights

    def _capture(self) -> None:
        """Records the two updates, the critics' alone and the whole one, as
        CUDA graphs, after warming them up on a side stream as PyTorch's
        whole-network capture does (those warm-up steps are real updates)."""
        optimizers = (self.critic_opt, self.actor_opt, self.alpha_opt)

        def clear() -> None:
            # Gradients cleared to none before each capture, so that a
            # replay writes them afresh rather than adding to the last.
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                clear()
                self._step(True)
        torch.cuda.current_stream().wait_stream(side)
        clear()
        self.critic_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.critic_graph):
            self._step(False)
        clear()
        self.full_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.full_graph):
            self._step(True)

    def _step(self, full: bool) -> None:
        """The update's work, reading only tensors that stay put, so that it
        can be recorded and replayed."""
        M, B = self.moves, self.batch
        if not self.graphs:
            for optimizer in (self.critic_opt, self.actor_opt, self.alpha_opt):
                optimizer.zero_grad(set_to_none=True)
        index = (torch.rand(M, B, device=self.device) * self.filled).long()
        rows = torch.arange(M, device=self.device).unsqueeze(1)
        s, a, s2 = self.s[rows, index], self.a[rows, index], self.s2[rows, index]
        r, done = self.r[rows, index] * self.scale, self.d[rows, index]
        alpha = self.log_alpha.exp().detach().unsqueeze(1)
        with torch.no_grad():
            self.actors.eval()
            a2, log_prob2 = self.actors.sample(s2)
            self.actors.train()
        # Each move's current and next state-actions as one batch, for both
        # of its critics.
        joint = torch.cat([torch.cat([s, a], -1), torch.cat([s2, a2], -1)], 1).repeat_interleave(2, dim=0)
        with torch.no_grad():
            # The targets see the joint batch in training mode, as the
            # critics do, and the one with the lower expected value is
            # followed, per sample.
            probs = F.softmax(self.targets(joint)[:, B:], dim=-1).view(M, 2, B, ATOMS)
            values = (probs * self.atoms).sum(-1)
            lower = (values[:, 1] < values[:, 0]).unsqueeze(-1)
            next_probs = torch.where(lower, probs[:, 1], probs[:, 0])
            shifted = r.unsqueeze(-1) + self.gamma.unsqueeze(-1) * (1.0 - done).unsqueeze(-1) * (
                self.atoms.view(1, 1, -1) - alpha.unsqueeze(-1) * log_prob2.unsqueeze(-1)
            )
            target_probs = project_distribution(shifted.clamp(V_MIN, V_MAX), next_probs, self.atoms)
        logits = self.critics(joint)[:, :B].view(M, 2, B, ATOMS)
        loss = -(target_probs.unsqueeze(1) * F.log_softmax(logits, dim=-1)).sum(-1).mean(-1).sum()
        loss.backward()
        self.critic_opt.step()
        project_weights(self.critics)
        with torch.no_grad():
            targets, critics = list(self.targets.parameters()), list(self.critics.parameters())
            torch._foreach_mul_(targets, 1.0 - TAU)
            torch._foreach_add_(targets, critics, alpha=TAU)
        if not full:
            # The actor's batch-norm statistics follow every update's batch,
            # as in XQC's code, where its loss pass runs at every update and
            # only its optimiser waits for every third.
            with torch.no_grad():
                self.actors(s)
            return
        # The actors and the temperatures, every third update, the critics on
        # their running statistics and out of the gradient.
        self.critics.eval()
        for parameter in self.critics.parameters():
            parameter.requires_grad_(False)
        action, log_prob = self.actors.sample(s)
        x = torch.cat([s, action], -1).repeat_interleave(2, dim=0)
        q = (F.softmax(self.critics(x), dim=-1) * self.atoms).sum(-1).view(M, 2, B).min(1).values
        actor_loss = (alpha * log_prob - q).mean(-1).sum()
        # The extra terms read the actor in training mode, as its own loss
        # does, but only that pass moves its batch-norm statistics.
        with stats_frozen(self.actors):
            if self.anchoring:
                # Kept near the actions it took, by `anchor` (TD3+BC, Fujimoto
                # and Gu 2021, "A Minimalist Approach to Offline Reinforcement
                # Learning"): the one AI, copied and then practising with critics
                # still new, leapt toward actions those critics wrongly valued and
                # fell 40 times a fighter-minute (`one_ai.py`, run one2). Its own
                # actions, which follow it as it learns: no recording's.
                kept = torch.tanh(self.actors(s)[0])
                actor_loss = actor_loss + (self.anchor * (kept - a) ** 2).sum(-1).mean(-1).sum()
            if self.lcp > 0:
                # A Lipschitz-constrained policy (Chen et al. 2024, "Learning
                # Smooth Humanoid Locomotion through Lipschitz-Constrained
                # Policies", arXiv 2410.11825; MimicKit's `lcp_agent.py`,
                # Apache-2.0): the actor is kept from changing what it does
                # faster than what it sees changes. They penalise the squared
                # gradient of the log-probability of the buffer's actions with
                # respect to the normalised observation, at 0.002, for PPO with
                # its broad action noise. This actor's noise is far narrower
                # (a spread of about 0.04 before the tanh), which that gradient
                # grows with as one over the spread squared: on run retrain1's
                # actor and buffer it pulled on the actor's weights 160 times as
                # hard as the actor's own loss (19.6 against 0.12), and in
                # practice the fighters fell 22 times a fighter-minute within two
                # minutes (run retrain2). So the same constraint is put on what
                # the fighter plays, the action without noise: the squared
                # Jacobian of tanh(mean) with respect to the normalised
                # observation (its first batch norm's output), by one random
                # projection an update (Hutchinson's estimator), at weight `lcp`.
                seen = self.actors.body.net[0](s[..., : self.actors.inputs])
                hidden = self.actors.body.net[1:](seen)
                played = torch.tanh(self.actors.mean(hidden))
                probe = torch.randn_like(played)
                grad = torch.autograd.grad((played * probe).sum(), seen, create_graph=True)[0] * self.lcp_mask
                actor_loss = actor_loss + self.lcp * grad.pow(2).sum(-1).mean(-1).sum()
            if self.smooth:
                # The aim it plays at a moment and at the next kept close (CAPS's
                # temporal term, Mysore et al. 2021, "Regularizing Action
                # Policies for Smooth Control with Reinforcement Learning"),
                # within a try: the trained AIs changed each joint's aim by 2 to
                # 5 degrees every thirtieth of a second, and their head, neck,
                # trunk and arms wobbled 4 to 90 times as much as the recorded
                # person's (`play_check --joints`).
                if self.smooth_second:
                    # How each aim's change changes over three moments in a row,
                    # joint by joint, priced by its size, less where the aim goes
                    # far one way over them (Grad-CAPS, Lee et al. 2024,
                    # "Gradient-based Regularization for Action Smoothness in
                    # Robotic Control with Reinforcement Learning", arXiv
                    # 2407.04315, eq. 18, here for each joint apart, since over
                    # the whole action one joint barely moving always made the
                    # discount none): a zigzag costs in full and a quick move one
                    # way little, so a joint may still move as fast as it moves.
                    # The AI's aims jumped by a fresh 25 degrees at the lead hip
                    # each action, half of that change faster than 15 a second,
                    # which the body barely follows and shows as shaking.
                    s0, known = self.s0[rows, index], self.v0[rows, index]
                    three = self.actors.deterministic(torch.cat([s0, s, s2], 1))
                    before, now, after = three[:, :B], three[:, B : 2 * B], three[:, 2 * B :]
                    weights = self.smooth_triple_weights(s0, s, s2)
                    change = (self.zigzag_price(before, now, after) * weights).sum(-1)
                    actor_loss = actor_loss + (change * known * (1.0 - done)).mean(-1).sum()
                else:
                    both = self.actors.deterministic(torch.cat([s, s2], 1))
                    weights = self.smooth_pair_weights(s, s2)
                    change = (((both[:, :B] - both[:, B:]) ** 2) * weights).sum(-1)
                    actor_loss = actor_loss + self.smooth * (change * (1.0 - done)).mean(-1).sum()
        actor_loss.backward()
        self.actor_opt.step()
        project_weights(self.actors)
        for parameter in self.critics.parameters():
            parameter.requires_grad_(True)
        self.critics.train()
        entropy = -log_prob.detach().mean(-1)
        alpha_loss = (self.log_alpha.exp() * (entropy - self.entropy_target)).sum()
        alpha_loss.backward()
        self.alpha_opt.step()

    def actor_states(self) -> list:
        """Each move's actor as one `Actor`'s state dict."""
        return [self.actors.actor_state(k) for k in range(self.moves)]

    def state(self) -> dict:
        """Everything to go on learning from later (`train.py --init`):
        the networks, temperatures and return spreads, and each move's
        buffer as far as it is filled (states and actions in half
        precision, about 300 bytes a sample). A run continued with an empty
        buffer learned from its first few thousand samples alone and fell
        more for its first 40,000 samples a move."""
        buffers = []
        for m in range(self.moves):
            n = self.size[m]
            buffer = {
                "s": self.s[m, :n].half().cpu(),
                "a": self.a[m, :n].half().cpu(),
                "r": self.r[m, :n].cpu(),
                "s2": self.s2[m, :n].half().cpu(),
                "d": self.d[m, :n].cpu(),
                "next": self.next[m],
            }
            if self.smooth_second:
                # The moment before each, which the smoothing reads: lost,
                # a run gone on with this buffer fed rows of zeros through
                # the actor's batch norm (2026-12-08 review).
                buffer["s0"] = self.s0[m, :n].half().cpu()
                buffer["v0"] = self.v0[m, :n].cpu()
            buffers.append(buffer)
        return {
            "critics": self.critics.state_dict(),
            "targets": self.targets.state_dict(),
            "actors": self.actors.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "ret": [list(stats) for stats in self.ret],
            "ret_max": list(self.ret_max),
            "decay_done": self.decay_done,
            "gammas": list(self.gamma_of),
            "buffers": buffers,
        }

    def load_state(self, state: dict, moves) -> None:
        """Goes on from `state` (`state()`), its moves `moves[k]` taken as
        this learner's move k (None: left as it is), their buffers too."""
        with torch.no_grad():
            for k, other in enumerate(moves):
                if other is None:
                    continue
                for mine, saved in ((self.critics, state["critics"]), (self.targets, state["targets"])):
                    self._copy_members(mine, saved, [2 * k, 2 * k + 1], [2 * other, 2 * other + 1])
                self._copy_members(self.actors, state["actors"], [k], [other])
                self.log_alpha[k] = state["log_alpha"][other].to(self.device)
                self.ret[k] = list(state["ret"][other])
                if "ret_max" in state:
                    self.ret_max[k] = float(state["ret_max"][other])
                if "buffers" in state:
                    saved = state["buffers"][other]
                    # The newest samples, if the saved buffer is the larger.
                    n = min(len(saved["r"]), self.capacity)
                    for mine, name in ((self.s, "s"), (self.a, "a"), (self.r, "r"), (self.s2, "s2"), (self.d, "d")):
                        mine[k, :n] = saved[name][-n:].to(self.device, torch.float32)
                    if self.smooth_second:
                        if "s0" in saved:
                            self.s0[k, :n] = saved["s0"][-n:].to(self.device, torch.float32)
                            self.v0[k, :n] = saved["v0"][-n:].to(self.device, torch.float32)
                        else:
                            # Saved before the moment before was kept: the
                            # moment itself stands in, unknown (`store`).
                            self.s0[k, :n] = self.s[k, :n]
                            self.v0[k, :n] = 0.0
                    self.size[k] = n
                    self.next[k] = n % self.capacity
            self.decay_done = float(state.get("decay_done", 0.0))
            self.saved_gammas = state.get("gammas")
            self.filled.copy_(torch.tensor([[float(max(size, 1))] for size in self.size]))
            self._refresh_scale()

    @staticmethod
    def _copy_members(module: nn.Module, saved: dict, mine: list, theirs: list) -> None:
        """Copies networks `theirs` of a saved batch of them (a state dict of
        the same shape of network) into networks `mine`."""
        count = next(layer.weight.shape[0] for layer in module.modules() if isinstance(layer, Linears))
        for name, tensor in module.state_dict().items():
            # A state saved before the heads marked rows growing has none.
            if name.endswith("num_batches_tracked") or (name.endswith(".growing") and name not in saved):
                continue
            value = saved[name].to(tensor.device)
            if ".norm." in name:
                # A batch norm's channels: every network's in turn.
                width = tensor.shape[0] // count
                for m, t in zip(mine, theirs):
                    tensor[m * width : (m + 1) * width].copy_(value[t * width : (t + 1) * width])
            else:
                for m, t in zip(mine, theirs):
                    tensor[m].copy_(value[t])
