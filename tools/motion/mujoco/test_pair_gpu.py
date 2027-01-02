"""Checks the pairs' practice on the GPU (`pair_gpu.PairGpu`), which training runs on, against
`pair_env.PairPractice`, the same rules written plainly for one world on the CPU (the checker the
user chose to keep, 2026-12-16), and times it. The GPU computes in single precision and draws its
own random numbers, so the check is not one of equality:

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\test_pair_gpu.py --lockstep --policy RUN\\policy.pt
        [--folder output\\mujoco_firm] [--worlds 32] [--actions 600] [--pay rock]
    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\test_pair_gpu.py --stats --policy RUN\\policy.pt
        [--gpu-worlds 256] [--cpu-worlds 64] [--actions 600]
    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\test_pair_gpu.py --begin --policy RUN\\policy.pt [--gpu-worlds 256]
    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\test_pair_gpu.py --whole-check --policy RUN\\policy.pt [--gpu-worlds 256]
    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\test_pair_gpu.py --time --policy RUN\\policy.pt
        [--sizes 1024,2048,4096] [--profile] [--plain]

- `--lockstep`: `PairPractice` worlds played by the AI; before every action each world's whole
  state (MuJoCo's, the body's varied values, the arms' contact bits, and the practice's: the punch
  under way, the blows being passed on and measured, the heads' turning, the muscles, the seats,
  the players, the keys' moves) is copied into the GPU's worlds, the players' keys for the action
  are drawn once and given to both, both play the same action, and everything they give is set
  side by side: what each fighter sees (by block), its pay and info, falls, tries run out, the
  punch's state and the joints' places. Only single precision and the thresholds it may tip
  should part them. `ppo.py` runs a short one (`lockstep_check`) as each run starts.
- `--stats`: the GPU's worlds and `PairPractice`'s, played by the same AI, from their own random
  draws, each try begun and varied on its own: falls, punches, landings, their speed and the
  head's turning, the pay and its parts, set side by side with how far chance alone might part them.
- `--begin` (`--gpu-worlds`): the worlds begun again read as the whole forward pass would leave
  them, bit for bit (`PairGpu._begin` runs only the parts the next action reads).
- `--whole-check`: each action as one CUDA graph (`PairGpu(whole=True)`, as training steps) against
  plain steps, from the same seed and actions, beside two plain ones as the yardstick.
- `--time`: samples a second of the practice with the AI acting on the GPU (no learning);
  `--profile` adds how long each part of an action takes (`PairGpu.profile`); `--plain` (with
  `--stats` and `--time`) steps plainly, not each action one graph.
- `--kernels` (`--sizes 2048`): each GPU kernel's own time an action, and the rounds, rows and
  contacts of the constraints: where to look when the practice has become slower (2026-12-27: it had
  lost half its speed in ten days as the body grew).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fighter_env as fe  # noqa: E402
import pair_env as pe  # noqa: E402
from pair_gpu import RING, PairGpu  # noqa: E402

BLOCKS = {"hips": (fe.HIPS, fe.SPEED), "speed": (fe.SPEED, fe.LEANS), "leans": (fe.LEANS, fe.TURNS),
          "turns": (fe.TURNS, fe.TURN_SPEEDS), "turn speeds": (fe.TURN_SPEEDS, fe.PLACES),
          "places": (fe.PLACES, fe.TRUNK), "trunk": (fe.TRUNK, fe.MOVE), "move": (fe.MOVE, fe.AGE),
          "age": (fe.AGE, fe.OTHER), "other": (fe.OTHER, fe.LAST), "last": (fe.LAST, fe.BODY),
          "the other's body": (fe.BODY, fe.PLACE), "its place": (fe.PLACE, fe.KICK), "a kick": (fe.KICK, fe.BLOCK),
          "a block": (fe.BLOCK, fe.AT_BODY), "a punch at the body": (fe.AT_BODY, fe.OBS)}


class PolicyActions:
    """An AI's own actions on the CPU (the mean of `ppo.py`'s actor), with a little noise so that
    the two fighters' tries differ; `source` a saved `policy.pt` or a dict of its actor's and
    normaliser's state (`ppo.py`'s start-of-run check)."""

    def __init__(self, source, seed: int, noise: float = 0.1):
        import ppo

        saved = source if isinstance(source, dict) else torch.load(source, map_location="cpu", weights_only=False)
        self.player = ppo.Player(saved)
        self.ppo = ppo
        self.rng = np.random.default_rng(seed)
        self.noise = noise

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            mean = self.player(torch.as_tensor(obs)).numpy()
        u = mean + self.noise * self.rng.standard_normal(mean.shape)
        a = self.ppo.engine_action(torch.as_tensor(np.tanh(u), dtype=torch.float32)).numpy()
        return a.astype(np.float32)


class GpuPolicy:
    """`PolicyActions` on the GPU: an AI's mean and a little noise."""

    def __init__(self, path: Path, seed: int, noise: float = 0.1, device: str = "cuda:0"):
        import ppo

        self.player = ppo.Player(torch.load(path, map_location="cpu", weights_only=False)).to(device)
        self.ppo, self.noise = ppo, noise
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        mean = self.player(obs)
        u = mean + self.noise * torch.randn(mean.shape, device=mean.device, generator=self.gen)
        return self.ppo.engine_action(torch.tanh(u))


# -- the lockstep check ------------------------------------------------------------------------

def load_practice(gpu: PairGpu, worlds) -> None:
    """Each `PairPractice` of `worlds` copied into the GPU's world of the same index, as it stands
    between two actions."""
    import warp as wp

    W = gpu.W
    s = gpu.s
    t = lambda name: wp.to_torch(getattr(gpu.d, name))  # noqa: E731
    dev = gpu.dev
    with torch.cuda.stream(gpu.stream), wp.ScopedStream(gpu.wp_stream):
        for name in ("qpos", "qvel", "act", "ctrl", "qfrc_applied", "xfrc_applied", "qacc_warmstart", "site_xpos",
                     "xipos", "actuator_force"):
            t(name).copy_(torch.as_tensor(np.stack([getattr(w.data, name) for w in worlds]), device=dev))
        for name, target in (("body_mass", gpu.t_mass), ("body_inertia", gpu.t_inertia),
                             ("actuator_gainprm", gpu.t_gain), ("actuator_biasprm", gpu.t_bias),
                             ("actuator_dynprm", gpu.t_dyn), ("geom_friction", gpu.t_friction),
                             ("jnt_actfrcrange", gpu.t_frc),
                             *((("tendon_actfrcrange", gpu.t_ten_frc),) if gpu.long else ())):
            target.copy_(torch.as_tensor(np.stack([getattr(w.model, name) for w in worlds]), device=dev))
        gpu.t_contype.copy_(torch.as_tensor(np.stack([w.model.geom_contype for w in worlds]), device=dev))
        gpu.t_conaffinity.copy_(torch.as_tensor(np.stack([w.model.geom_conaffinity for w in worlds]), device=dev))
        host = {name: value.cpu().numpy() for name, value in s.items()}
        torch_state = {name: getattr(gpu, name).cpu().numpy() for name in (
            "p_guard", "p_set_off", "p_thrown", "p_bent_back", "p_back_paid", "p_counted", "player", "move", "age",
            "walk_left", "walk_forward", "first", "punch_key", "walk_key", "last", "hips_before", "turns_before", "jaw_began",
            "others_before", "others_began", "place", "called", "creep", "load", "time", "p_age", "p_landed_after", "shove_in", "shove_left", "floored", "up_for", "limit",
            "on_feet", "k_age", "k_set_off", "k_paid", "k_cost", "k_out", "k_off", "k_counted", "k_worst_after", "k_landed_after", "since_kick",
            "since_kicked", "kick_hurts", "belly_since", "belly_joules", "rock_since", "rock_depth", "up_whole", "down_whole",
            "left_whole", "hurting", "block_left", "guards", "arms_left", "k_arms_felt", "passing", "limp_left",
            "held", "held_for", "walks_on", "stood_at", "near_him", "leaves", "holds", "aims", "settled", "k_over", "p_over", "p_off", "p_come", "knock_in", "knock_limp", "knock_back", "k_touched",
            "k_touched_after")}
        for w, world in enumerate(worlds):
            host["knocked_out"][w] = world.knocked_out
            torch_state["time"][w], torch_state["limit"][w] = world.time, world.limit
            torch_state["hurting"][w], torch_state["passing"][w] = world.hurting, world.passing
            n = len(world.sides[0].spins)
            host["nspins"][w] = n
            for k, side in enumerate(world.sides):
                torch_state["up_whole"][w, k], torch_state["down_whole"][w, k] = side.up, side.down
                # What hurts it (`pair_env.HURTS`).
                for i, (since, joules) in enumerate(side.belly):
                    torch_state["belly_since"][w, k, i], torch_state["belly_joules"][w, k, i] = since, joules
                torch_state["rock_since"][w, k], torch_state["rock_depth"][w, k] = side.rock
                # Its block, and what its arms have stopped (`pair_env.BLOCKS`).
                torch_state["block_left"][w, k], torch_state["guards"][w, k] = side.block_left, side.guards
                host["guarding"][w, k], torch_state["arms_left"][w, k] = side.guards, side.arms_left
                host["arms_took"][w, k] = side.arms_took
                torch_state["limp_left"][w, k] = side.limp_left
                torch_state["near_him"][w, k] = side.near_him
                torch_state["leaves"][w, k] = side.leaves
                for name in ("holds", "aims", "settled", "held", "held_for", "walks_on", "stood_at"):
                    torch_state[name][w, k] = getattr(side, name)
                for name in ("knock_in", "knock_limp", "knock_back"):
                    torch_state[name][w, k] = getattr(side, name)
                torch_state["k_over"][w, k] = side.kick is not None and side.kick.over_him
                torch_state["kick_hurts"][w, k] = side.kick is not None and side.kick.struck
                torch_state["load"][w, k] = side.load
                host["delay"][w, k] = side.delay
                if side.activation is None:
                    host["act_new"][w, k] = 1
                else:
                    host["act_new"][w, k] = 0
                    host["act"][w, k] = side.activation
                if len(side.f.answering):
                    host["a_k"][w, k], host["a_d"][w, k], host["a_t"][w, k] = side.f.tuned
                    host["a_given"][w, k], host["a_asked"][w, k] = side.f.given, side.f.wanted
                host["seats"][w, k], host["seat_speeds"][w, k] = side.seats, side.seat_speeds
                host["seat_wanted"][w, k] = side.seat_wanted
                if side.f.shoulders is not None:
                    of = side.f.shoulders
                    host["sh_told"][w, k], torch_state["left_whole"][w, k] = of.told, side.left
                    host["sh_turned"][w, k], host["sh_turning"][w, k] = of.turned, of.turning
                    host["sh_aim"][w, k], host["sh_on"][w, k], host["sh_gave"][w, k] = of.aim, of.on, of.gave
                host["skull_angle"][w, k] = side.skull_angle
                for i, spin in enumerate(side.spins[-RING:]):
                    host["spins"][w, k, (n - min(n, RING) + i) % RING] = spin
                host["knuckles_then"][w, k] = np.array(side.knuckles_then)
                host["arm_then"][w, k] = np.concatenate(side.arm_then)
                punch = side.punch
                host["p_on"][w, k] = punch is not None
                host["p_id"][w, k] = 1
                if punch is not None:
                    host["p_hand"][w, k] = punch.hand
                    torch_state["p_guard"][w, k] = punch.guard
                    torch_state["p_set_off"][w, k] = punch.set_off
                    host["p_age"][w, k] = torch_state["p_age"][w, k] = punch.age
                    torch_state["p_thrown"][w, k], torch_state["p_bent_back"][w, k] = punch.thrown, punch.bent_back
                    host["p_landed"][w, k] = punch.landed_after is not None
                    host["p_clear"][w, k], host["p_blocked"][w, k], host["p_outside"][w, k] = punch.clear, punch.blocked, punch.outside
                    host["p_at_body"][w, k], host["p_hit"][w, k] = punch.at_body, punch.hit
                    host["p_landed_speed"][w, k] = punch.landed_speed or 0.0
                    host["p_landed_weight"][w, k] = punch.landed_weight or 0.0
                    host["p_straight"][w, k] = punch.landed_straight
                    host["p_landed_after"][w, k] = torch_state["p_landed_after"][w, k] = punch.landed_after or 0.0
                    host["p_paid_on"][w, k] = punch.landing_paid is not None
                    host["p_paid"][w, k] = punch.landing_paid or 0.0
                    torch_state["p_back_paid"][w, k] = punch.back_paid
                    torch_state["p_over"][w, k], torch_state["p_off"][w, k] = punch.over_him, punch.off
                    torch_state["p_come"][w, k] = punch.come
                    torch_state["p_counted"][w, k] = getattr(punch, "counted", False)
                    host["p_head_turn"][w, k] = getattr(punch, "head_turn", 0.0)
                # Its kick (`pair_env.Kick`).
                kick = side.kick
                host["k_on"][w, k] = kick is not None
                host["k_force"][w, k] = host["k_touch"][w, k] = host["k_head"][w, k] = 0
                host["foot_then"][w, k], host["foot_speed"][w, k] = side.foot_then, side.foot_speed
                host["k_meets"][w, k] = 0 if kick is None else kick.meets
                host["k_arms"][w, k] = 0 if kick is None else kick.arms
                torch_state["since_kick"][w, k], torch_state["since_kicked"][w, k] = side.since_kick, side.since_kicked
                torch_state["on_feet"][w, k] = side.on_feet
                if kick is not None:
                    landed = kick.landed_after is not None
                    host["k_landed"][w, k], host["k_steps"][w, k], host["k_push"][w, k] = landed, kick.steps, kick.push
                    host["k_speed"][w, k], host["k_up"][w, k] = kick.landed_speed, kick.landed_up
                    host["k_sum"][w, k], host["k_headed"][w, k] = [*kick.driven, *kick.into_arms], kick.headed
                    host["k_past"][w, k], host["k_subs"][w, k] = [*kick.past, *kick.arms_past], kick.age_steps
                    host["k_most"][w, k], host["k_fouled"][w, k] = (kick.hit, kick.low, *kick.arms_most), kick.foul
                    torch_state["k_arms_felt"][w, k] = kick.arms_felt
                    torch_state["k_landed_after"][w, k] = kick.landed_after if landed else 0.0
                    torch_state["k_touched"][w, k] = kick.touched_after is not None
                    torch_state["k_touched_after"][w, k] = kick.touched_after or 0.0
                    torch_state["k_worst_after"][w, k] = kick.worst_after or 0.0
                    for name in ("age", "set_off", "paid", "cost", "out", "off", "counted"):
                        torch_state[f"k_{name}"][w, k] = getattr(kick, name)
                # Blows on this fighter waiting to be measured.
                host["blow_on"][w, k] = 0
                if len(side.blows) > 2:
                    raise RuntimeError("more blows waiting than the GPU's two slots")
                for i, (start, striker, punched) in enumerate(side.blows):
                    host["blow_on"][w, k, i] = 1
                    host["blow_start"][w, k, i] = start
                    host["blow_punch"][w, k, i] = 1 if punched is striker.punch else -1
                    host["blow_after"][w, k, i] = punched.landed_after
                    host["blow_straight"][w, k, i] = punched.landed_straight
                # Blows being passed on by this fighter's punches.
                host["push_on"][w, k] = 0
                if len(side.pushing) > 2:
                    raise RuntimeError("more blows passed on at once than the GPU's two slots")
                for i, (struck, hand, at, way, momentum, done) in enumerate(side.pushing):
                    host["push_on"][w, k, i], host["push_hand"][w, k, i], host["push_body"][w, k, i] = 1, hand, struck
                    host["push_at"][w, k, i], host["push_way"][w, k, i] = at, way
                    host["push_momentum"][w, k, i], host["push_done"][w, k, i] = momentum, done
                host["owed"][w, k] = side.owed
                torch_state["player"][w, k], torch_state["move"][w, k] = side.player, side.move
                torch_state["age"][w, k], torch_state["walk_left"][w, k] = side.age, side.walk_left
                torch_state["walk_forward"][w, k], torch_state["first"][w, k] = side.walk_forward, side.first_after_key
                torch_state["last"][w, k] = side.last
                torch_state["hips_before"][w, k] = side.before["hips"]
                torch_state["turns_before"][w, k] = side.before["turns"]
                torch_state["jaw_began"][w, k] = side.jaw_began
                torch_state["others_before"][w, k] = side.others_before
                torch_state["others_began"][w, k] = side.others_began
                torch_state["place"][w, k] = side.place
                torch_state["called"][w, k] = side.called
                torch_state["creep"][w, k] = side.creep
                # The shove under way and the next one's time (`pair_env.PUSHES`): the GPU pushes
                # with the CPU's, whose draws are its own.
                host["shove"][w, k] = side.shove_force
                torch_state["shove_in"][w, k] = side.shove_in if math.isfinite(side.shove_in) else 0.0
                torch_state["shove_left"][w, k] = side.shove_left
                torch_state["floored"][w, k], torch_state["up_for"][w, k] = side.floored, side.up_for
                # A blow's key waiting for the one going out (`pair_env.PUNCH_GOES_OUT`), and a step's for
                # a kick (`KICK_GOES_OUT`).
                blows = [key for key in side.keys if key in pe.STRIKE_KEYS]
                steps = [key for key in side.keys if key in (pe.IN_KEY, pe.OUT_KEY)]
                if steps and kick is None:
                    raise RuntimeError("a step's key waiting between actions with no kick")
                torch_state["punch_key"][w, k] = blows[-1] if blows else pe.NO_KEY
                torch_state["walk_key"][w, k] = steps[-1] if steps else pe.NO_KEY
        for name, value in host.items():
            s[name].copy_(torch.as_tensor(value, device=dev))
        for name, value in torch_state.items():
            getattr(gpu, name).copy_(torch.as_tensor(value, device=dev))
    torch.cuda.synchronize()
    if W != len(worlds):
        raise ValueError("as many GPU worlds as PairPractice worlds")


class ScriptedKeys:
    """Stands for a `PairPractice`'s random numbers over one action: the keys given."""

    def __init__(self, values):
        self.values = list(values)

    def integers(self, n):
        return self.values.pop(0)


def lockstep_check(folder: Path, policy, worlds: int = 32, moves: int = 600, pay: str = "rock",
                   key_rate: float = 1 / 15, quiet: bool = True) -> tuple[bool, str]:
    """`worlds` `PairPractice` worlds and as many GPU worlds, played `moves` actions by `policy`
    (numpy sights to numpy actions), each GPU world loaded with its CPU world's whole state and
    both given the same keys before every action; gives (whether they part beyond rounding, a
    line saying what was compared), and with `quiet` off prints every gap."""
    W = worlds
    seeds = list(range(500, 500 + 2 * W, 2))
    worlds = [pe.PairPractice(folder, seed, True, True, pay) for seed in seeds]
    # Deterministic, so that a state stepped from the same loading gives the same bits (MJWarp's
    # order-free sums fit in memory at this size, not at training's).
    gpu = PairGpu(folder, W, seed=3, pay=pay, deterministic=True)
    rng = np.random.default_rng(11)
    obs = np.concatenate([w.reset() for w in worlds])
    names = list(pe.INFO_NAMES)
    # A try's first action apart from the rest: its first physics step switches the muscles on at
    # exactly what they pull already, so each joint's strength limit equals its force and whether
    # the implicit step damps it is the rounding's to decide, in PairPractice itself (nudged by
    # 1e-9 rad it parts from itself by up to about 3e-2 rad there, by 3e-9 a few actions later).
    groups = ("later", "first")
    obs_gap = {g: {name: [] for name in BLOCKS} for g in groups}
    pay_gap, qpos_gap = {g: [] for g in groups}, {g: [] for g in groups}
    where_gaps = []
    events = {"compared": 0, "falls": 0, "tries out": 0, "punch keys": 0, "landed": 0, "knockouts": 0, "down": 0, "rose": 0,
              "kicked": 0, "kick_landed": 0, "blocks": 0, "guard_hit": 0}
    differ = {g: {"fell": 0, "out": 0, "landed": 0, "punched": 0, "move": 0, "down": 0, "rose": 0, "kicked": 0, "kick_landed": 0,
                  "blocks": 0, "guard_hit": 0, "punch on": 0, "kick on": 0, "passing": 0}
              for g in groups}
    examples = []
    began = time.perf_counter()
    for t in range(moves):
        actions = policy(obs).reshape(W, 2, -1)
        load_practice(gpu, worlds)
        starting = [world.time == 0.0 for world in worlds]
        hit = rng.random((W, 2, 2)) < key_rate
        pick = rng.integers(0, 10, (W, 2, 2))
        cpu = []
        for w, world in enumerate(worlds):
            values = []
            for at in range(2):
                for k in range(2):
                    if world.sides[k].player != pe.IDLE:
                        values.append(0 if hit[w, at, k] else 1)
                        if hit[w, at, k]:
                            values.append(int(pick[w, at, k]))
            real, world.rng = world.rng, ScriptedKeys(values)
            cpu.append(world.step(actions[w]))
            world.rng = real
        g_obs, g_pay, g_fell, g_out, g_final, g_infos = (x.cpu().numpy() for x in gpu.step(
            torch.as_tensor(actions.reshape(2 * W, -1)), (torch.as_tensor(hit), torch.as_tensor(pick))))
        g_qpos = gpu.t_qpos.cpu().numpy()
        g_on, g_kick = gpu.s["p_on"].cpu().numpy(), gpu.s["k_on"].cpu().numpy()
        g_passing = gpu.passing.cpu().numpy()
        for w, world in enumerate(worlds):
            c_obs, c_pay, c_fell, c_out, c_infos = cpu[w]
            g = groups[int(starting[w])]
            rows = slice(2 * w, 2 * w + 2)
            ended = world.over
            same_end = bool(np.array_equal(c_fell, g_fell[rows]) and np.array_equal(c_out, g_out[rows]))
            differ[g]["fell"] += int(np.sum(c_fell != g_fell[rows]))
            differ[g]["out"] += int(np.sum(c_out != g_out[rows]))
            c_info = np.array([[i[name] for name in names] for i in c_infos])
            g_info = g_infos[rows]
            for name in ("landed", "punched", "move", "down", "rose", "kicked", "kick_landed", "blocks", "guard_hit"):
                differ[g][name] += int(np.sum(c_info[:, names.index(name)] != g_info[:, names.index(name)]))
            events["compared"] += 2
            events["falls"] += int(c_fell.sum())
            events["tries out"] += int((c_out & ~c_fell).sum())
            events["punch keys"] += int(c_info[:, names.index("punched")].sum())
            for name in ("landed", "down", "rose", "kicked", "kick_landed", "blocks", "guard_hit"):
                events[name] += int(c_info[:, names.index(name)].sum())
            events["knockouts"] += int(world.knocked_out)
            if not same_end:
                continue
            got = g_final[rows] if ended else g_obs[rows]
            for name, (lo, hi) in BLOCKS.items():
                obs_gap[g][name].append(np.abs(c_obs[:, lo:hi] - got[:, lo:hi]).max(axis=1))
            gap = np.abs(c_pay - g_pay[rows])
            pay_gap[g].append(gap)
            if g == "later" and gap.max() > 1e-2 and len(examples) < 6:
                k = int(np.argmax(gap))
                examples.append(f"action {t}, world {w}, fighter {k}: pay {c_pay[k]:.4f} on the CPU, {g_pay[2 * w + k]:.4f} "
                                f"on the GPU; info " + ", ".join(
                                    f"{name} {c_info[k, i]:.4g}/{g_info[k, i]:.4g}" for i, name in enumerate(names)
                                    if abs(c_info[k, i] - g_info[k, i]) > 1e-3))
            if not ended:
                differ[g]["punch on"] += int(np.sum(np.array([s.punch is not None for s in world.sides])
                                                    != g_on[w].astype(bool)))
                differ[g]["kick on"] += int(np.sum(np.array([s.kick is not None for s in world.sides])
                                                   != g_kick[w].astype(bool)))
                differ[g]["passing"] += int(world.passing != bool(g_passing[w]))
                qpos_gap[g].append(np.abs(world.data.qpos - g_qpos[w]).max())
                if g == "later":
                    where_gaps.append((float(qpos_gap[g][-1]), float(gap.max()), t, w, float(world.time)))
        # The CPU worlds go on (a try that ended begun again), the AI seeing what they saw.
        out_obs = []
        for w, world in enumerate(worlds):
            c_obs, _, c_fell, c_out, _ = cpu[w]
            out_obs.append(world.reset() if world.over else c_obs)
        obs = np.concatenate(out_obs)
    seconds = time.perf_counter() - began
    p = np.concatenate(pay_gap["later"] or [np.zeros(1)])
    discrete = sum(differ["later"].values())
    bad = discrete > 0.002 * len(p) or np.percentile(p, 99.9) > 0.05
    went = ", ".join(f"{name.replace('_', ' ')} {count}" for name, count in events.items() if name != "compared")
    said = (f"{events['compared']:,} fighter-actions of {W} worlds ({went}): {discrete} discrete partings, pay gaps "
            f"{np.percentile(p, 99.9):.1e} at the 99.9th percentile")
    if quiet:
        return bad, said
    print(f"{events['compared']:,} fighter-actions compared from PairPractice's own states in {seconds:.0f} s "
          f"({W} worlds x {moves} actions, pay {pay}, keys {key_rate:.0%} of the engine's steps)")
    print("went through: " + went)
    for g, title in (("later", "every action but a try's first"), ("first", "a try's first action")):
        p, q = np.concatenate(pay_gap[g] or [np.zeros(0)]), np.array(qpos_gap[g])
        print(f"{title} ({len(p):,} fighter-actions):")
        print("  parted: " + ", ".join(f"{name} {count}" for name, count in differ[g].items()))
        if not len(p):
            continue
        print("  what each fighter sees, largest gap a fighter-action (median, 99.9%, most):")
        for name, gaps in obs_gap[g].items():
            x = np.concatenate(gaps)
            print(f"    {name:12s} {np.median(x):.2e}  {np.percentile(x, 99.9):.2e}  {x.max():.2e}")
        print(f"  pay gap: median {np.median(p):.2e}, 99.9% {np.percentile(p, 99.9):.2e}, most {p.max():.2e}; "
              f"{int(np.sum(p > 1e-2))} fighter-actions over 0.01")
        if len(q):
            print(f"  joints' and roots' places after the action (largest a world): median {np.median(q):.2e}, "
                  f"99.9% {np.percentile(q, 99.9):.2e}, most {q.max():.2e}")
    for line in examples:
        print("  " + line)
    worst = sorted(where_gaps, reverse=True)[:6]
    print("largest joint gaps past a try's first action: " + "; ".join(
        f"{q:.1e} (pay {pg:.1e}) at action {t}, world {w}, {s:.2f} s into its try" for q, pg, t, w, s in worst))
    print("RESULT:", "the GPU's practice parts from PairPractice's beyond rounding" if bad
          else "the GPU's practice follows PairPractice's to rounding")
    return bad, said


# The files the practice's rules are written in, and what the check itself does.
RULES = ("fighter_env.py", "pair_env.py", "pair_gpu.py", "row_solver.py", "test_pair_gpu.py")
BODY = ("pair.xml", "fighter.xml", "fighter_meta.json", "stance_moment.jsonl")


def practice_key(folder: Path, starting: dict, **how) -> str:
    """One name for all that `lockstep_check` hangs on: the rules' files, the body's, every setting of
    `fighter_env` and `pair_env` as it stands now (a run's options set them), the libraries, the AI that
    plays it (`starting`, as `PolicyActions` takes it: another AI comes into other postures), and `how`
    the check is made. Anything of these changed gives another name."""
    import hashlib

    import mujoco
    import mujoco_warp
    import warp

    told = hashlib.sha256()
    here = Path(__file__).resolve().parent
    for path in [here / name for name in RULES] + [Path(folder) / name for name in BODY]:
        told.update(path.name.encode() + path.read_bytes())
    for module in (fe, pe):
        settings = {name: value for name, value in vars(module).items() if name.isupper()}
        told.update(repr(sorted((name, repr(value)) for name, value in settings.items())).encode())
    for part in sorted(starting):
        for name, value in sorted(starting[part].items()):
            told.update(f"{part}.{name}".encode() + value.detach().cpu().numpy().tobytes())
    told.update(repr((mujoco.__version__, mujoco_warp.__version__, warp.__version__, sorted(how.items()))).encode())
    return told.hexdigest()[:20]


def lockstep(args) -> int:
    policy = PolicyActions(args.policy, 77)
    bad, _ = lockstep_check(args.folder, policy, args.worlds, args.actions, args.pay,
                            args.key_rate, quiet=False)
    return 1 if bad else 0


# -- the statistics -------------------------------------------------------------------------------

STATS = ("falls", "tries", "punch keys", "landings", "landing speed", "head turn", "pay", "task", "effort",
         "guard", "jump", "speed")


def collect(step, reset, act, actions: int, worlds: int, to_numpy):
    """Plays `actions` actions; gives, per world, the counts and sums the statistics need."""
    names = list(pe.INFO_NAMES)
    col = {name: names.index(name) for name in names}
    per = {name: np.zeros(worlds) for name in ("samples", "falls", "tries", "punch keys", "landings", "pay", "task",
                                               "effort", "guard", "jump", "speed")}
    speeds, turns = [], []
    obs = reset()
    for _ in range(actions):
        obs, pay, fell, out, _, infos = step(act(obs))
        pay, fell, out, infos = (to_numpy(x) for x in (pay, fell, out, infos))
        w = np.arange(len(pay)) // 2
        np.add.at(per["samples"], w, 1)
        np.add.at(per["falls"], w, fell)
        np.add.at(per["tries"], w, fell | out)
        np.add.at(per["punch keys"], w, infos[:, col["punched"]])
        landed = infos[:, col["landed"]] > 0
        np.add.at(per["landings"], w, landed)
        speeds.append(infos[landed, col["landing_speed"]])
        turns.append(infos[landed, col["head_turn"]])
        np.add.at(per["pay"], w, pay)
        for name in ("task", "effort", "guard", "jump", "speed"):
            np.add.at(per[name], w, infos[:, col[name]])
    return per, np.concatenate(speeds), np.concatenate(turns)


def summarise(per, speeds, turns):
    """Each statistic's value and its standard error from the spread between worlds."""
    minutes = per["samples"] / 1800.0
    out = {}
    for name in ("falls", "tries", "punch keys", "landings"):
        rate = per[name] / minutes
        out[name] = (per[name].sum() / minutes.sum(), rate.std() / np.sqrt(len(rate)))
    for name in ("pay", "task", "effort", "guard", "jump", "speed"):
        mean = per[name] / per["samples"]
        out[name] = (per[name].sum() / per["samples"].sum(), mean.std() / np.sqrt(len(mean)))
    for name, values in (("landing speed", speeds), ("head turn", turns)):
        out[name] = (values.mean() if len(values) else float("nan"),
                     values.std() / np.sqrt(max(len(values), 1)))
    return out


def stats(args) -> int:
    """The GPU's practice and `PairPractice`'s, the same AI playing both, side by side."""
    gpu = PairGpu(args.folder, args.gpu_worlds, seed=21, pay=args.pay, whole=not args.plain)
    policy = GpuPolicy(args.policy, 5)
    began = time.perf_counter()
    g = collect(gpu.step, gpu.reset, policy, args.actions, args.gpu_worlds, lambda x: x.cpu().numpy())
    g_seconds = time.perf_counter() - began
    seeds = list(range(9000, 9000 + 2 * args.cpu_worlds))
    cpu = pe.PairList(args.folder, seeds, True, True, pay=args.pay)
    act = PolicyActions(args.policy, 6)
    began = time.perf_counter()
    c = collect(cpu.step, cpu.reset, act, args.actions, args.cpu_worlds, np.asarray)
    c_seconds = time.perf_counter() - began
    gs, cs = summarise(*g), summarise(*c)
    print(f"GPU: {args.gpu_worlds} worlds x {args.actions} actions ({g[0]['samples'].sum() / 1800:.0f} fighter-minutes, "
          f"{g_seconds:.0f} s); CPU PairPractice: {args.cpu_worlds} worlds ({c[0]['samples'].sum() / 1800:.0f} "
          f"fighter-minutes, {c_seconds:.0f} s); the same AI ({args.policy}), pay {args.pay}")
    print(f"{'':22s}{'GPU':>12s}{'CPU':>12s}{'apart, in chance':>18s}")
    worst = 0.0
    for name, unit in (("falls", "a fighter-minute"), ("tries", "a fighter-minute"),
                       ("punch keys", "a fighter-minute"), ("landings", "a fighter-minute"),
                       ("landing speed", "m/s"), ("head turn", "rad/s"), ("pay", "an action"),
                       ("task", "an action"), ("effort", "an action"), ("guard", "an action"), ("jump", "an action"),
                       ("speed", "m/s")):
        (gv, ge), (cv, ce) = gs[name], cs[name]
        z = (gv - cv) / max(np.hypot(ge, ce), 1e-12)
        worst = max(worst, abs(z))
        print(f"{name + ' (' + unit + ')':40s}{gv:10.4g}{cv:12.4g}{z:+12.1f}")
    print("(apart, in chance: the gap over its standard error; beyond about 3 chance alone rarely parts them)")
    return 0


# -- the worlds begun again -------------------------------------------------------------------------

def begin_check(args) -> int:
    """The worlds `PairGpu._begin` begins again read as `mjw.forward` would leave them: it runs only
    the parts of the forward pass that the next action reads (`KEPT`), so each of those must equal
    the whole pass's, bit for bit, in every world begun again."""
    import mujoco_warp as mjw
    import warp as wp

    from pair_gpu import KEPT

    gpu = PairGpu(args.folder, args.gpu_worlds, seed=41, pay=args.pay)
    policy = GpuPolicy(args.policy, 9)
    gen = torch.Generator(device=gpu.dev)
    gen.manual_seed(3)
    obs = gpu.reset()
    worst, begun = {name: 0.0 for name in KEPT}, 0
    for _ in range(5):
        for _ in range(30):
            obs = gpu.step(policy(obs))[0]
        with torch.cuda.stream(gpu.stream), wp.ScopedStream(gpu.wp_stream):
            again = torch.rand(gpu.W, device=gpu.dev, generator=gen) < 0.3
            gpu._begin(again)
            ours = {name: wp.to_torch(getattr(gpu.d, name))[again].clone() for name in KEPT}
            mjw.forward(gpu.m, gpu.d)
            whole = {name: wp.to_torch(getattr(gpu.d, name))[again].clone() for name in KEPT}
        torch.cuda.synchronize()
        begun += int(again.sum())
        for name in KEPT:
            worst[name] = max(worst[name], float((ours[name] - whole[name]).abs().max()))
        # The whole pass changed the other worlds' kept values: begin them all again.
        obs = gpu.reset()
    print(f"{begun} worlds begun again: the largest gap to the whole forward pass, " +
          ", ".join(f"{name} {gap:.1e}" for name, gap in worst.items()))
    same = all(gap == 0.0 for gap in worst.values())
    print("RESULT:", "the same, bit for bit" if same else "they differ")
    return 0 if same else 1


# -- a whole action as one graph -------------------------------------------------------------------

def twins(args, whole: bool) -> dict:
    """Two GPU practices built alike from one seed, the second with each action one CUDA graph
    (`whole`) or not, fed the same actions: how far apart what they give drifts. Two plain ones
    drift too (MJWarp's parallel sums keep no one order), which is the yardstick."""
    a = PairGpu(args.folder, args.gpu_worlds, seed=51, pay=args.pay, whole=False)
    b = PairGpu(args.folder, args.gpu_worlds, seed=51, pay=args.pay, whole=whole)
    policy = GpuPolicy(args.policy, 10)
    obs_a, obs_b = a.reset(), b.reset()
    names = list(pe.INFO_NAMES)
    events = {name: 0 for name in ("fell", "out", "landed", "punched")}
    parted = dict(events)
    gaps = []
    for t in range(args.actions):
        act = policy(obs_a)
        got_a, got_b = a.step(act), b.step(act)
        obs_a, obs_b = got_a[0], got_b[0]
        for name, i, col in (("fell", 2, None), ("out", 3, None), ("landed", 5, "landed"), ("punched", 5, "punched")):
            x, y = got_a[i], got_b[i]
            if col is not None:
                x, y = x[:, names.index(col)] > 0, y[:, names.index(col)] > 0
            events[name] += int(x.sum())
            parted[name] += int((x != y).sum())
        gaps.append(float((obs_a - obs_b).abs().max()))
    gaps = np.array(gaps)
    return {"events": events, "parted": parted, "gap at 10": gaps[min(9, len(gaps) - 1)],
            "gap at 50": gaps[min(49, len(gaps) - 1)], "gap at end": gaps[-1]}


def whole_check(args) -> int:
    """A whole action as one CUDA graph (`PairGpu(whole=True)`) against plain steps."""
    plain = twins(args, whole=False)
    graphed = twins(args, whole=True)
    for label, got in (("two plain ones", plain), ("plain and whole-graph", graphed)):
        print(f"{label}: over {args.actions} actions of {args.gpu_worlds} worlds, events " +
              ", ".join(f"{name} {got['events'][name]} ({got['parted'][name]} parted)" for name in got["events"]) +
              f"; what they see, largest gap after 10 actions {got['gap at 10']:.1e}, 50 {got['gap at 50']:.1e}, "
              f"the end {got['gap at end']:.1e}")
    # The graph parts from plain steps no faster than plain steps part from each other.
    worse = sum(graphed["parted"].values()) > 2 * sum(plain["parted"].values()) + 10
    print("RESULT:", "the whole-action graph parts from plain steps more than they part from each other" if worse
          else "the whole-action graph steps as plain steps do, to the GPU's own rounding")
    return 1 if worse else 0


# -- the timing -----------------------------------------------------------------------------------

def timing(args) -> int:
    for worlds in [int(x) for x in args.sizes.split(",")]:
        gpu = PairGpu(args.folder, worlds, seed=31, pay=args.pay, whole=not args.plain)
        policy = GpuPolicy(args.policy, 8)
        obs = gpu.reset()
        for _ in range(10):
            obs = gpu.step(policy(obs))[0]
        torch.cuda.synchronize()
        began = time.perf_counter()
        for _ in range(args.actions):
            obs = gpu.step(policy(obs))[0]
        torch.cuda.synchronize()
        seconds = time.perf_counter() - began
        samples = 2 * worlds * args.actions
        print(f"{worlds} worlds: {samples / seconds:,.0f} samples a second ({1e3 * seconds / args.actions:.1f} ms an "
              f"action, the AI acting on the GPU, no learning); blows crowded out: {gpu.crowded()}", flush=True)
        if args.profile:
            # As many actions again, the GPU finished at each of `step`'s clock readings (so a
            # little slower in all), to see which part of an action takes the time.
            gpu.profile = True
            for _ in range(args.actions):
                obs = gpu.step(policy(obs))[0]
            gpu.profile = False
            parts = "; ".join(f"{part} {1e3 * t / args.actions:.1f}" for part, t in gpu.spent.items())
            print(f"  an action's parts, ms: {parts}; in all {1e3 * sum(gpu.spent.values()) / args.actions:.1f}",
                  flush=True)
        del gpu
        torch.cuda.empty_cache()
    return 0


def kernels(args) -> int:
    """Where the practice's time on the GPU goes: each Warp kernel's own time an action, and how many
    rounds, rows and contacts a world's constraints take (run it when the practice has become slower)."""
    import collections

    import warp as wp

    worlds, actions = int(args.sizes.split(",")[0]), 3
    gpu = PairGpu(args.folder, worlds, seed=31, pay=args.pay)
    policy = GpuPolicy(args.policy, 8)
    obs = gpu.reset()
    for _ in range(40):
        obs = gpu.step(policy(obs))[0]
    # Plain launches, which alone can be timed one by one.
    gpu.use_graph = gpu.whole = False
    rounds, rows, touches = [], [], []
    stepped = gpu._kernels

    def watched(sub: int) -> None:
        stepped(sub)
        rounds.append(gpu.d.solver_niter.numpy().copy())
        rows.append(gpu.d.nefc.numpy().copy())
        touching = gpu.d.contact.worldid.numpy()[:int(gpu.d.nacon.numpy()[0])]
        touches.append(np.bincount(touching, minlength=worlds))

    gpu._kernels = watched
    obs = gpu.step(policy(obs))[0]
    gpu._kernels = stepped
    for name, values in (("rounds of the constraint solver", rounds), ("constraint rows", rows), ("contacts", touches)):
        x = np.concatenate(values)
        print(f"{name} a world and physics step: {x.mean():.1f} on average, {np.percentile(x, 99):.0f} at 99%, {x.max()} at most")
    torch.cuda.synchronize()
    wp.timing_begin(cuda_filter=wp.TIMING_KERNEL)
    for _ in range(actions):
        obs = gpu.step(policy(obs))[0]
    took, launched = collections.Counter(), collections.Counter()
    for one in wp.timing_end():
        name = one.name.replace("forward kernel ", "").split("__locals__")[0]
        took[name] += one.elapsed / actions
        launched[name] += 1
    print(f"{sum(took.values()):.1f} ms of kernels an action at {worlds} worlds, {sum(launched.values()) / actions:.0f} launches "
          f"(one after another; in training some run side by side, and torch's rules come on top):")
    for name, ms in took.most_common(25):
        print(f"  {ms:6.2f} ms {ms / sum(took.values()):4.0%} {launched[name] / actions:5.0f} launches  {name}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--folder", type=Path, default=Path("output/mujoco_firm"))
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--pay", default="rock")
    p.add_argument("--lockstep", action="store_true")
    p.add_argument("--stats", action="store_true")
    p.add_argument("--time", action="store_true")
    p.add_argument("--kernels", action="store_true",
                   help="each GPU kernel's time an action, at the first of --sizes: where the practice's time goes")
    p.add_argument("--begin", action="store_true",
                   help="the worlds begun again as the whole forward pass would leave them, bit for bit")
    p.add_argument("--whole-check", action="store_true",
                   help="each action as one CUDA graph (PairGpu whole) against plain steps, from the same seed")
    p.add_argument("--plain", action="store_true",
                   help="with --stats and --time: plain steps, not each action one CUDA graph (PairGpu whole)")
    p.add_argument("--library-solver", action="store_true",
                   help="with MJWarp's own constraint solver in place of the practice's (row_solver), for a control")
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--actions", type=int, default=600)
    p.add_argument("--key-rate", type=float, default=1 / 15, help="the lockstep's chance of a key on each engine step")
    p.add_argument("--gpu-worlds", type=int, default=256)
    p.add_argument("--cpu-worlds", type=int, default=64)
    p.add_argument("--sizes", default="1024,2048,4096")
    p.add_argument("--profile", action="store_true", help="with --time: which part of an action takes the time")
    p.add_argument("--pushes", action="store_true", help="the fighters shoved now and then (pair_env.PUSHES)")
    p.add_argument("--eyes", type=float, default=0.0, help="what turning the face off the other costs (pair_env.EYES)")
    p.add_argument("--ends", type=float, default=0.0, help="what resting on the joints' stops costs (pair_env.ENDS)")
    p.add_argument("--crowding", type=float, default=0.0, help="what standing too near the other costs (pair_env.CROWDING)")
    p.add_argument("--places", action="store_true", help="each fighter paid for standing at its place (pair_env.PLACES)")
    p.add_argument("--tiring", type=float, default=0.0, help="what tiring its arms costs (pair_env.TIRING)")
    p.add_argument("--tired-arms", type=float, default=1.0, help="how weak an arm may begin (pair_env.TIRED_ARMS)")
    p.add_argument("--punch-creep", type=float, default=0.0, help="how far a punch leaves a fighter ahead of its place (pair_env.PUNCH_CREEP)")
    p.add_argument("--mashers", action="store_true", help="players among them who mash the punches (pair_env.PLAYERS_MASHING)")
    p.add_argument("--kicks", action="store_true", help="the fighters kick, with kickers among the players (pair_env.KICKS)")
    p.add_argument("--rises", type=float, metavar="SHARE",
                   help="practice going on after a fall, this share of fighters beginning on the floor (pair_env.RISES)")
    args = p.parse_args()
    import pair_gpu

    pair_gpu.BY_ROWS = not args.library_solver
    pe.PUSHES = args.pushes
    pe.EYES, pe.ENDS = args.eyes, args.ends
    pe.CROWDING, pe.PLACES = args.crowding, args.places
    pe.TIRING, pe.TIRED_ARMS, pe.PUNCH_CREEP = args.tiring, args.tired_arms, args.punch_creep
    if args.mashers:
        pe.PLAYERS = pe.PLAYERS_MASHING
    if args.kicks:
        pe.KICKS, pe.PLAYERS = True, pe.PLAYERS_KICKING
    if args.rises is not None:
        pe.RISES, pe.START_DOWN = True, args.rises
    result = 0
    if args.lockstep:
        result |= lockstep(args)
    if args.stats:
        result |= stats(args)
    if args.begin:
        result |= begin_check(args)
    if args.whole_check:
        result |= whole_check(args)
    if args.time:
        result |= timing(args)
    if args.kernels:
        result |= kernels(args)
    sys.exit(result)


if __name__ == "__main__":
    main()
