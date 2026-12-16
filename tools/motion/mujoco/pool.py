"""The practising copies for `ppo.py`, faster: the same interface as
`ppo.Copies` (`reset`, `step`, `stats`, `close`, `count`, `envs`), but

- the arrays go through one block of shared memory, each worker woken by a
  semaphore, instead of being pickled through pipes;
- each worker steps its copies together (`batch_env.PracticeBatch`, read
  with numpy over all of them at once, `group` of them at a time through
  their physics steps), after a start-up check that they practise exactly
  as `fighter_env.Practice` (`test_batch.check`); if they ever differ, as
  when `Practice` changed and its twin did not, the pool says so and steps
  plain `Practice` copies instead, slower but the same.

The copies are the same as `Copies`' (copy `k` of worker `w` seeded
`(seed * 100 + w) * 1000 + k`) and lie in the same order, so a run gives
the same numbers with either.

With the punches, the copies practise in pairs (the two fighters of a world
in two rows next to each other, as the engine's practice has them since the
user's go of 2026-12-14): each worker steps its worlds together with
`pair_batch.PairBatch`, after a start-up check that they practise exactly as
`pair_env.PairPractice` (`test_pair_batch.check`), else one world at a time
(`pair_env.PairList`), slower but the same.

`GpuPool` is the pairs' practice on the GPU (`pair_gpu.PairGpu`, MuJoCo
Warp; `ppo.py --gpu`) behind the same interface, its arrays torch tensors on
the GPU.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fighter_env import ACT, OBS  # noqa: E402

STEP, RESET, STATS, CLOSE = 1, 2, 3, 4
RING = 4  # commands a worker may have waiting
# Copies at a time through their physics steps: 10 of 30 a worker was the
# fastest on the laptop (2026-12-13, `bench.py --practice`); for the pairs,
# worlds at a time, all of a worker's (0) the fastest of 5, 10 and 30 of 30
# (2026-12-15, `bench.py --profile`).
GROUP = 10
PAIR_GROUP = 0


def _layout(count: int, workers: int, info: int):
    return [
        ("actions", (count, ACT), np.float32),
        ("obs", (count, OBS), np.float32),
        ("final", (count, OBS), np.float32),
        ("pay", (count,), np.float32),
        ("fell", (count,), np.bool_),
        ("out", (count,), np.bool_),
        ("infos", (count, info), np.float32),
        ("ring", (workers, RING), np.int32),
    ]


def _views(buffer, layout) -> dict:
    out, at = {}, 0
    for name, shape, dtype in layout:
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        out[name] = np.ndarray(shape, dtype=dtype, buffer=buffer, offset=at)
        at += (size + 63) // 64 * 64
    return out


def _size(layout) -> int:
    return sum((int(np.prod(shape)) * np.dtype(dtype).itemsize + 63) // 64 * 64 for _, shape, dtype in layout)


def _worker(name, layout, w, folder, envs, seed, vary, punches, info, fast, group, go, done, pipe, pay="damage"):
    from batch_env import PracticeBatch, PracticeList

    shm = shared_memory.SharedMemory(name=name)
    arrays = ring = None
    try:
        arrays = _views(shm.buf, layout)
        seeds = [seed * 1000 + k for k in range(envs)]
        if punches and fast:
            from pair_batch import PairBatch

            copies = PairBatch(Path(folder), seeds, vary, punches, info, pay, group)
        elif punches:
            from pair_env import PairList

            copies = PairList(Path(folder), seeds, vary, punches, info, pay)
        elif fast:
            copies = PracticeBatch(Path(folder), seeds, vary, punches, info, group)
        else:
            copies = PracticeList(Path(folder), seeds, vary, punches, info)
        rows = slice(w * envs, (w + 1) * envs)
        returns, lengths = np.zeros(envs), np.zeros(envs, dtype=int)
        stats = {"length": [], "return": [], "fell": []}
        ring = arrays["ring"][w]
        seq = 0
        pipe.send("ready")
        while True:
            go.acquire()
            code = int(ring[seq % RING])
            seq += 1
            if code == STEP:
                obs, pay, fell, out, final, infos = copies.step(arrays["actions"][rows])
                arrays["obs"][rows], arrays["pay"][rows], arrays["fell"][rows] = obs, pay, fell
                arrays["out"][rows], arrays["final"][rows], arrays["infos"][rows] = out, final, infos
                returns += pay
                lengths += 1
                for k in np.flatnonzero(fell | out):
                    stats["length"].append(int(lengths[k]))
                    stats["return"].append(float(returns[k]))
                    stats["fell"].append(bool(fell[k]))
                    returns[k], lengths[k] = 0.0, 0
                done.release()
            elif code == RESET:
                arrays["obs"][rows] = copies.reset()
                done.release()
            elif code == STATS:
                pipe.send(stats)
                stats = {"length": [], "return": [], "fell": []}
            elif code == CLOSE:
                return
    except BaseException as e:  # noqa: BLE001 - told to the main process, then raised
        import traceback

        pipe.send(("error", f"worker {w}: {e!r}\n{traceback.format_exc()}"))
        raise
    finally:
        arrays = ring = None
        try:
            shm.close()
        except BufferError:  # a view still held as the process ends
            pass


class Pool:
    """`workers` processes of `envs` copies each (`ppo.Copies`' arguments),
    `info` the names of the info columns (`ppo.INFO`); `fast` steps them
    with `PracticeBatch` (with the punches, the pairs' `PairBatch`), `group`
    copies (worlds) at a time through their physics steps (None: `GROUP`,
    for the pairs `PAIR_GROUP`), once `check_steps` steps of it matched
    `Practice` (`PairPractice`; 0: trust it unchecked)."""

    def __init__(self, folder: str, workers: int, envs: int, seed: int, vary: bool, punches: bool, info=None,
                 fast: bool = True, group: int | None = None, check_steps: int = 200, pay: str = "damage"):
        if punches:
            from pair_env import INFO_NAMES
        else:
            from batch_env import INFO_NAMES

        info = list(info) if info is not None else list(INFO_NAMES)
        self.envs, self.workers = envs, workers
        self.count = count = workers * envs
        self.check_message = "not checked"
        if punches and envs % 2:
            raise ValueError("the pairs need an even number of copies a worker (--envs)")
        if group is None:
            group = PAIR_GROUP if punches else GROUP
        if fast and check_steps > 0:
            twin, reference, test = (("pair_batch.PairBatch", "pair_env.PairPractice", "test_pair_batch.py") if punches
                                     else ("batch_env.PracticeBatch", "fighter_env.Practice", "test_batch.py"))
            try:
                if punches:
                    from test_pair_batch import check

                    # Six worlds for 3/4 of the steps: about 5 s.
                    seeds = [(seed * 100) * 1000 + k for k in range(min(envs, 12))]
                    ok, said, _ = check(Path(folder), seeds, vary, check_steps * 3 // 4, info, pay)
                else:
                    from test_batch import check

                    seeds = [(seed * 100) * 1000 + k for k in range(min(envs, 6))]
                    ok, said, _ = check(Path(folder), seeds, vary, punches, check_steps, info)
            except Exception as e:  # noqa: BLE001 - any failure means: do not trust it
                ok, said = False, f"it failed: {e!r}"
            self.check_message = said
            if not ok:
                print(f"WARNING: the fast copies ({twin}) no longer practise as {reference} ({said}); stepping "
                      f"{reference.split('.')[1]} copies instead, slower. Bring {twin.split('.')[1]} in step with "
                      f"{reference.split('.')[1]} ({test}).", flush=True)
                fast = False
        self.fast = fast
        layout = _layout(count, workers, len(info))
        self.shm = shared_memory.SharedMemory(create=True, size=_size(layout))
        self.arrays = _views(self.shm.buf, layout)
        self.arrays["ring"][:] = 0
        ctx = mp.get_context("spawn")
        self.go = [ctx.Semaphore(0) for _ in range(workers)]
        self.done = [ctx.Semaphore(0) for _ in range(workers)]
        self.pipes, self.procs, self.seq = [], [], [0] * workers
        for w in range(workers):
            here, there = ctx.Pipe()
            proc = ctx.Process(target=_worker, daemon=True, args=(
                self.shm.name, layout, w, folder, envs, seed * 100 + w, vary, punches, info, fast, group, self.go[w],
                self.done[w], there, pay))
            proc.start()
            self.pipes.append(here)
            self.procs.append(proc)
        for w in range(workers):
            self._expect(w, "ready")

    # -- talking to the workers -----------------------------------------
    def _expect(self, w: int, what):
        got = self.pipes[w].recv()
        if isinstance(got, tuple) and got and got[0] == "error":
            raise RuntimeError(got[1])
        if what is not None and got != what:
            raise RuntimeError(f"worker {w} said {got!r}")
        return got

    def _command(self, w: int, code: int) -> None:
        self.arrays["ring"][w, self.seq[w] % RING] = code
        self.seq[w] += 1
        self.go[w].release()

    def _wait(self, w: int) -> None:
        while not self.done[w].acquire(timeout=5.0):
            if self.pipes[w].poll():
                self._expect(w, None)
            if not self.procs[w].is_alive():
                raise RuntimeError(f"worker {w} stopped")

    # -- the interface ----------------------------------------------------
    def reset(self) -> np.ndarray:
        for w in range(self.workers):
            self._command(w, RESET)
        for w in range(self.workers):
            self._wait(w)
        return self.arrays["obs"].copy()

    def step(self, actions: np.ndarray):
        """Every copy one action (`Copies.step`)."""
        self.arrays["actions"][:] = actions
        for w in range(self.workers):
            self._command(w, STEP)
        for w in range(self.workers):
            self._wait(w)
        a = self.arrays
        return [a["obs"].copy(), a["pay"].copy(), a["fell"].copy(), a["out"].copy(), a["final"].copy(),
                a["infos"].copy()]

    def stats(self) -> dict:
        for w in range(self.workers):
            self._command(w, STATS)
        merged = {"length": [], "return": [], "fell": []}
        for w in range(self.workers):
            s = self._expect(w, None)
            for key in merged:
                merged[key] += s[key]
        return merged

    def close(self) -> None:
        for w, proc in enumerate(self.procs):
            if proc.is_alive():
                self._command(w, CLOSE)
        for proc in self.procs:
            proc.join(timeout=5)
        self.arrays = None
        self.shm.close()
        self.shm.unlink()


class GpuPool:
    """`Pool`'s interface over the pairs' practice on the GPU (`pair_gpu.PairGpu`, in
    `.venv_mjwarp`): `worlds` worlds, rows 2w and 2w + 1 world w's fighters; `reset` and `step` give
    torch tensors on the GPU and `step` takes them, the info columns `info` by name (`ppo.INFO_PAIRS`).
    The tries ended are tallied on the GPU and read by `stats` once an update, so that no action
    waits on the CPU reading them."""

    def __init__(self, folder: str, worlds: int, seed: int, vary: bool, info, pay: str = "rock",
                 device: str = "cuda:0"):
        import torch

        import pair_env as pe
        from pair_gpu import PairGpu

        self.torch = torch
        self.copies = PairGpu(Path(folder), worlds, seed, vary=vary, pay=pay, device=device)
        names = list(pe.INFO_NAMES)
        dev = self.copies.dev
        self.columns = torch.as_tensor([names.index(name) for name in info], device=dev)
        self.count = 2 * worlds
        self.envs, self.workers, self.fast = self.count, 1, True
        self.check_message = "the GPU's own (pair_gpu.PairGpu; test_pair_gpu.py --lockstep and --stats check it)"
        self.lengths = torch.zeros(self.count, dtype=torch.long, device=dev)
        self.returns = torch.zeros(self.count, device=dev)
        self.ended = []

    def reset(self):
        self.lengths.zero_()
        self.returns.zero_()
        self.ended = []
        return self.copies.reset()

    def step(self, actions):
        """Every fighter one action (`Pool.step`), on the GPU."""
        torch = self.torch
        obs, pay, fell, out, final, infos = self.copies.step(actions)
        done = fell | out
        self.lengths += 1
        self.returns += pay
        # Each try ended this action: its length, what it earned, whether it fell (0 elsewhere).
        self.ended.append((torch.where(done, self.lengths, 0), torch.where(done, self.returns, 0.0), fell & done))
        self.lengths.masked_fill_(done, 0)
        self.returns.masked_fill_(done, 0.0)
        return obs, pay, fell, out, final, infos[:, self.columns]

    def stats(self) -> dict:
        """The tries ended since the last call (`Pool.stats`)."""
        if not self.ended:
            return {"length": [], "return": [], "fell": []}
        torch = self.torch
        lengths, returns, fell = (torch.stack(parts).flatten() for parts in zip(*self.ended))
        self.ended = []
        kept = lengths > 0
        return {"length": lengths[kept].tolist(), "return": returns[kept].tolist(), "fell": fell[kept].tolist()}

    def close(self) -> None:
        self.ended = []
