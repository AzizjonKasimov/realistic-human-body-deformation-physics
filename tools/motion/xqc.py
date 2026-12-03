"""XQC (Palenicek et al., ICLR 2026, https://arxiv.org/abs/2509.25174, code
MIT at https://github.com/danielpalenicek/xqc), rebuilt in PyTorch for
`train.py --algo xqc`: soft actor-critic whose critics normalise every layer
(batch norm before each activation, each layer's weights projected back to
unit length per output after every step) and learn a categorical value (101
atoms on -5 to 5, C51's projection), with two updates a sample and the actor
and temperature updated every third. Off-policy, it can learn from far fewer
samples than PPO, which matters here since the engine, not the network, is
slow.

Followed from the paper and its code (`conf/agent/base_agent.yaml`,
`xqc.yaml`): 4 x 512 critic and 4 x 256 actor layers, batch norm eps 1e-3
and momentum 0.01 (flax's 0.99); the current and next state-actions pass
each critic, and the target critic, together, so batch norm sees both; the
target critic picks, per sample, the one of two with the lower expected
value; Polyak 0.005; batch 256; Adam 3e-4 (the paper's constant rate; the
code decays it to 3e-5); temperature from 0.01 toward an entropy of -|A|/2;
rewards divided by the running spread of the discounted return; discount 1 -
5 / T clipped to 0.95-0.995 for episodes of T steps; 5,000 random actions to
start. No observation scaling: the input's batch norm scales them.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ATOMS, V_MIN, V_MAX = 101, -5.0, 5.0
BATCH = 256
TAU = 0.005
LR = 3e-4
POLICY_DELAY = 3
WARMUP = 5000
UPDATES_PER_SAMPLE = 2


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
    reparametrisation)."""
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            layer.weight.div_(layer.weight.norm(dim=1, keepdim=True).clamp_min(1e-12))


class Critic(nn.Module):
    def __init__(self, obs: int, act: int):
        super().__init__()
        self.body = _body(obs + act, 512, 4)
        self.head = nn.Linear(512, ATOMS)
        project_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


class Actor(nn.Module):
    def __init__(self, obs: int, act: int):
        super().__init__()
        self.body = _body(obs, 256, 4)
        self.mean = nn.Linear(256, act)
        self.log_std = nn.Linear(256, act)
        nn.init.orthogonal_(self.log_std.weight, 1.0)
        project_weights(self)

    def forward(self, obs: torch.Tensor):
        hidden = self.body(obs)
        return self.mean(hidden), self.log_std(hidden).clamp(-10.0, 2.0)

    def sample(self, obs: torch.Tensor):
        """A tanh-squashed Gaussian action and its log-probability."""
        mean, log_std = self(obs)
        std = log_std.exp()
        u = mean + std * torch.randn_like(mean)
        action = torch.tanh(u)
        log_prob = (-0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        log_prob = log_prob - (2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))).sum(-1)
        return action, log_prob

    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self(obs)[0])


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
    out.scatter_add_(1, lower.long().clamp(0, ATOMS - 1), probs * lower_weight)
    out.scatter_add_(1, upper.long().clamp(0, ATOMS - 1), probs * upper_weight)
    return out


class XQC:
    """The learner: a replay buffer on the device, two critics and their
    targets, the actor, and the temperature."""

    def __init__(self, obs: int, act: int, gamma: float, capacity: int, device: torch.device):
        self.obs_size, self.act_size, self.gamma, self.device = obs, act, gamma, device
        # On the GPU each update is recorded once as a CUDA graph and
        # replayed: launched op by op it is some 470 small kernels, and on
        # Windows with the CPU busy each launch took about 60 us, so an
        # update took 66 ms against the GPU's 3 ms of work (15 updates a
        # second). TF32 matrix products speed the work itself.
        self.graphs = device.type == "cuda"
        if self.graphs:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.critics = nn.ModuleList([Critic(obs, act), Critic(obs, act)]).to(device)
        self.targets = copy.deepcopy(self.critics)
        self.actor = Actor(obs, act).to(device)
        self.log_alpha = torch.tensor(math.log(0.01), device=device, requires_grad=True)
        self.entropy_target = -act / 2.0
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=LR, capturable=self.graphs)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=LR, capturable=self.graphs)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=LR, capturable=self.graphs)
        self.atoms = torch.linspace(V_MIN, V_MAX, ATOMS, device=device)
        # What each update reads, filled before it runs: which samples, and
        # the reward scale.
        self.index = torch.zeros(BATCH, dtype=torch.long, device=device)
        self.scale = torch.ones((), device=device)
        self.critic_graph = None
        self.full_graph = None
        self.capacity = capacity
        self.s = torch.zeros((capacity, obs), device=device)
        self.a = torch.zeros((capacity, act), device=device)
        self.r = torch.zeros(capacity, device=device)
        self.s2 = torch.zeros((capacity, obs), device=device)
        self.d = torch.zeros(capacity, device=device)
        self.size, self.next = 0, 0
        self.updates = 0
        # The running spread of the discounted return, which rewards are
        # divided by (XQC's reward normalisation).
        self.returns = None
        self.ret_count, self.ret_mean, self.ret_m2 = 1e-4, 0.0, 0.0

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Actions to explore with: sampled, the actor's batch norm on its
        running statistics."""
        self.actor.eval()
        with torch.no_grad():
            action, _ = self.actor.sample(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        self.actor.train()
        return action.cpu().numpy()

    def store(self, s, a, r, s2, done) -> None:
        n = len(r)
        index = (torch.arange(n) + self.next) % self.capacity
        as_tensor = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)
        self.s[index], self.a[index], self.r[index] = as_tensor(s), as_tensor(a), as_tensor(r)
        self.s2[index], self.d[index] = as_tensor(s2), as_tensor(done)
        self.next = (self.next + n) % self.capacity
        self.size = min(self.size + n, self.capacity)
        # The discounted return per fighter, and its running spread (Welford).
        r, done = np.asarray(r, dtype=np.float64), np.asarray(done, dtype=np.float64)
        self.returns = r if self.returns is None else self.gamma * self.returns * (1.0 - done) + r
        for value in self.returns:
            self.ret_count += 1.0
            delta = value - self.ret_mean
            self.ret_mean += delta / self.ret_count
            self.ret_m2 += delta * (value - self.ret_mean)

    def reward_scale(self) -> float:
        return 1.0 / math.sqrt(self.ret_m2 / self.ret_count + 1e-8)

    def update(self) -> None:
        """One update: the critics, and every third the actor and the
        temperature too, replayed from a CUDA graph on the GPU."""
        self.index.copy_(torch.randint(0, self.size, (BATCH,), device=self.device))
        self.scale.fill_(self.reward_scale())
        self.updates += 1
        full = self.updates % POLICY_DELAY == 0
        if not self.graphs:
            self._step(full)
            return
        if self.full_graph is None:
            self._capture()
        (self.full_graph if full else self.critic_graph).replay()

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
        """The update's work, reading only tensors that stay put
        (`index`, `scale`), so that it can be recorded and replayed."""
        index = self.index
        s, a, s2, done = self.s[index], self.a[index], self.s2[index], self.d[index]
        r = self.r[index] * self.scale
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            self.actor.eval()
            a2, log_prob2 = self.actor.sample(s2)
            self.actor.train()
        joint = torch.cat([torch.cat([s, a], 1), torch.cat([s2, a2], 1)], 0)
        with torch.no_grad():
            # The targets see the joint batch in training mode, as the
            # critics do, and the one with the lower expected value is
            # followed, per sample.
            probs = [F.softmax(target(joint)[BATCH:], dim=-1) for target in self.targets]
            values = [(p * self.atoms).sum(-1) for p in probs]
            lower = (values[1] < values[0]).unsqueeze(-1)
            next_probs = torch.where(lower, probs[1], probs[0])
            shifted = r.unsqueeze(-1) + self.gamma * (1.0 - done).unsqueeze(-1) * (
                self.atoms.unsqueeze(0) - alpha * log_prob2.unsqueeze(-1)
            )
            target_probs = project_distribution(shifted.clamp(V_MIN, V_MAX), next_probs, self.atoms)
        loss = sum(
            -(target_probs * F.log_softmax(critic(joint)[:BATCH], dim=-1)).sum(-1).mean() for critic in self.critics
        )
        if not self.graphs:
            self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_opt.step()
        project_weights(self.critics)
        with torch.no_grad():
            targets, critics = list(self.targets.parameters()), list(self.critics.parameters())
            torch._foreach_mul_(targets, 1.0 - TAU)
            torch._foreach_add_(targets, critics, alpha=TAU)
        if not full:
            return
        # The actor and the temperature, every third update, the critics on
        # their running statistics and out of the gradient.
        self.critics.eval()
        for parameter in self.critics.parameters():
            parameter.requires_grad_(False)
        action, log_prob = self.actor.sample(s)
        x = torch.cat([s, action], 1)
        q = torch.min(
            torch.stack([(F.softmax(critic(x), dim=-1) * self.atoms).sum(-1) for critic in self.critics]), dim=0
        ).values
        actor_loss = (alpha * log_prob - q).mean()
        if not self.graphs:
            self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        project_weights(self.actor)
        for parameter in self.critics.parameters():
            parameter.requires_grad_(True)
        self.critics.train()
        entropy = -log_prob.detach().mean()
        alpha_loss = self.log_alpha.exp() * (entropy - self.entropy_target)
        if not self.graphs:
            self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

    def state(self) -> dict:
        """What `train.py` saves to play the AI again: the actor alone."""
        return {"actor": self.actor.state_dict()}
