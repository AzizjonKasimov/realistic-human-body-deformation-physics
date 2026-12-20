"""How surely and how fast an AI gets its fighter up off the floor by itself, in
practice (`pair_env.RISES`): thousands of fighters laid down and left to it, on
the GPU, in seconds.

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\rising.py RUN\\policy.pt [RUN2\\policy.pt ...]
        [--folder COPY] [--worlds 1024] [--seconds 8] [--noise 0.0] [--worst SHEET.png] [--stuck SHEET.png]

Every fighter begins lying one of the copy's ways (`lying.lying_pool`), the two
of a world far enough apart not to meet, no key pressed, the AI acting as the
game plays it (no trial noise). It prints, for those that began on the back, on
the front, and all: how many stood again within 3 s and within the time, how
long that took at the middle and for the slowest tenth, how many still stood a
second and three after, and how hard the muscles, the neck's most of all,
worked on the way up. `--worst` names the ways of lying it got up from least
(of those tried three times or more) and draws them. `--bodies-vary` plays
practice's varied bodies instead of the one built.

Then it lets as many pairs fight for `--fight-seconds` (60; 0: not at all), both
standing as they begin, in tries of `FIGHT_SECONDS` so that a long stay on the
floor is not cut short, practice's bodies, players and keys, and tells how often
a fighter falls while the other stands and while the other is down already, a
minute of each, how long the fallen stay down, how many for 4 and for 8 s (a
count of ten ends a bout), and how often one falls again within a second of
standing up. `--stuck` draws the pairs in which one had been down for 8 s: what
it does then says why (2026-12-20: nearly all stood on their feet, bent over,
and were not counted as up). Read-only but for the sheets.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fighter_env as fe  # noqa: E402
import pair_env as pe  # noqa: E402


PLAYERS = pe.PLAYERS
# A fall the fighter is this long down from, in seconds, is counted, and after the
# longer it is drawn (`--stuck`).
LONG, STUCK = 4.0, 8.0
FIGHT_SECONDS = 30.0


def drawn(code: str, *given) -> None:
    """Runs `code` (a sheet drawn from files) where MuJoCo can draw: the GPU's
    environment has no window library, the CPU's beside it has."""
    place = Path(sys.prefix)
    python = place.with_name(".venv_mujoco") / "Scripts" / "python.exe"
    here = f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
    subprocess.run([str(python if python.exists() else sys.executable), "-I", "-c", here + code, *map(str, given)],
                   check=True, env={**os.environ, "PYTHONUTF8": "1"})


def draw_pairs(folder: Path, kept: Path, out: Path, columns: int = 5, most: int = 30) -> None:
    """Draws the pairs saved in `kept` (`fight`), a picture each, named by
    which of the two had been down."""
    import mujoco
    from PIL import Image, ImageDraw

    m = mujoco.MjModel.from_xml_path(str(folder / "pair.xml"))
    d = mujoco.MjData(m)
    saved = np.load(kept)
    width, height, n = 360, 260, min(len(saved["qpos"]), most)
    renderer, camera = mujoco.Renderer(m, height, width), mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = 90.0, -2.0, 3.6
    whole = Image.new("RGB", (columns * width, -(-n // columns) * height))
    for k in range(n):
        d.qpos[:] = saved["qpos"][k]
        mujoco.mj_forward(m, d)
        camera.lookat[:] = (float(np.median(d.xpos[1:, 0])), 0.0, 0.8)
        renderer.update_scene(d, camera)
        frame = Image.fromarray(renderer.render())
        ImageDraw.Draw(frame).text((6, 4), f"{k + 1}: the {'right' if saved['side'][k] else 'left'} one counts as down",
                                   fill=(255, 255, 0))
        whole.paste(frame, (k % columns * width, k // columns * height))
    whole.save(out)


def rise(policy: Path, folder: Path, worlds: int, seconds: float, noise: float, vary: bool, seed: int = 0) -> dict:
    """Every fighter of `worlds` worlds laid down and left to the AI for
    `seconds`; a row a fighter of what came of it."""
    from lying import lying_pool
    from pair_gpu import PairGpu
    from test_pair_gpu import GpuPolicy

    pe.RISES, pe.START_DOWN, pe.START_HALFWAY, pe.RISE_TRY_SECONDS = True, 1.0, 0.0, seconds + 1.0
    pe.PLAYERS = np.array([pe.IDLE])
    copies = PairGpu(folder, worlds, seed, vary=vary, pay="hard")
    act = GpuPolicy(policy, 1, noise)
    obs = copies.reset()
    dev, n = copies.dev, 2 * worlds
    # Which way each lies, by its joints' places.
    pool = lying_pool(folder)
    rows = torch.stack([copies.t_qpos[:, copies.lying_at[k]] for k in range(2)], 1).reshape(n, -1)
    which = torch.cdist(rows, copies.lying).argmin(1).cpu().numpy()
    names = list(pe.INFO_NAMES)
    up_at = torch.full((n,), torch.inf, device=dev)
    stood = {1.0: torch.zeros(n, dtype=torch.bool, device=dev), 3.0: torch.zeros(n, dtype=torch.bool, device=dev)}
    worked, neck, neck_full, down_for = (torch.zeros(n, device=dev) for _ in range(4))
    for t in range(int(round(seconds * 30))):
        was_down = copies.floored.reshape(n).clone()
        obs, _pay, _fell, _out, _final, info = copies.step(act(obs))
        now = (t + 1) / 30.0
        first = was_down & torch.isinf(up_at)
        torque = copies.t_force[:, copies.servo] + copies.t_force[:, copies.speed_act]
        share = (torque.abs() / copies.max_torque).clamp(0.0, 1.0).reshape(n, -1)
        worked += torch.where(first, info[:, names.index("effort")], 0.0)
        neck += torch.where(first, share[:, fe.NECK_AND_HEAD].amax(1), 0.0)
        neck_full += torch.where(first, (share[:, fe.NECK_AND_HEAD].amax(1) > 0.98).float(), 0.0)
        down_for += first.float()
        up_at = torch.where(first & ~copies.floored.reshape(n), now, up_at)
        for after, kept in stood.items():
            kept |= ((now - up_at - after).abs() < 0.5 / 30.0) & ~copies.floored.reshape(n)
    out = {"up_at": up_at, "worked": worked / down_for.clamp(min=1), "neck": neck / down_for.clamp(min=1),
           "neck_full": neck_full / down_for.clamp(min=1), **{f"stood_{after:g}": kept for after, kept in stood.items()}}
    out = {name: value.cpu().numpy() for name, value in out.items()}
    out["front"], out["which"] = pool["front"][which], which
    return out


def fight(policy: Path, folder: Path, worlds: int, seconds: float, noise: float, stuck: Path | None = None) -> None:
    """Pairs fighting on through their falls, and what came of those; those
    still down after `STUCK` seconds drawn into `stuck`."""
    from pair_gpu import PairGpu
    from test_pair_gpu import GpuPolicy

    pe.RISES, pe.START_DOWN, pe.PLAYERS = True, 0.0, PLAYERS
    fe.TRY_SECONDS = FIGHT_SECONDS
    copies = PairGpu(folder, worlds, 5, vary=True, pay="hard")
    act = GpuPolicy(policy, 2, noise)
    obs = copies.reset()
    names = list(pe.INFO_NAMES)
    minutes, falls = torch.zeros(3, device=copies.dev), torch.zeros(3, device=copies.dev)
    sank, landed, down_for = torch.zeros((), device=copies.dev), torch.zeros((), device=copies.dev), []
    since = torch.zeros((worlds, 2), device=copies.dev)
    went_down, long, kept = 0, {LONG: 0, STUCK: 0}, []
    for _ in range(int(round(seconds * 30))):
        down = copies.floored.clone()
        # 0: both up; 1: up beside one that is down; 2: down.
        state = torch.where(down, 2, torch.where(down.flip(1), 1, 0))
        obs, _pay, fell, _out, _final, info = copies.step(act(obs))
        fell = fell.view(worlds, 2)
        minutes += torch.bincount(state.flatten(), minlength=3)
        falls += torch.bincount(state[fell], minlength=3)
        landed += info[:, names.index("landed")].sum()
        rose = info[:, names.index("rose")].view(worlds, 2) > 0
        since = torch.where(down, since + 1.0 / 30.0, 0.0)
        down_for.append(since[rose])
        went_down += int((copies.floored & ~down).sum())
        for after in long:
            now = copies.floored & ((since - after).abs() < 0.5 / 30.0)
            long[after] += int(now.sum())
            if stuck and after == STUCK:
                kept += [(copies.t_qpos[w].cpu().numpy().copy(), side) for w, side in now.nonzero().tolist()]
        # (Down without a fall: it had stood up less than a second before.)
        sank += (copies.floored & ~down & ~fell).sum()
    minutes, falls = (minutes / 1800.0).cpu().numpy(), falls.cpu().numpy()
    down_for = torch.cat(down_for).cpu().numpy()
    print(f"  fighting {minutes.sum():.0f} fighter-minutes: {falls[:2].sum() / minutes[:2].sum():.2f} falls a fighter-minute up: "
          f"{falls[0] / max(minutes[0], 1e-9):.2f} with the other up, {falls[1] / max(minutes[1], 1e-9):.2f} beside one that is "
          f"down; down {100 * minutes[2] / minutes.sum():.1f}% of the time, "
          + (f"{np.median(down_for):.1f} s at the middle, {np.percentile(down_for, 90):.1f} the slowest tenth; " if len(down_for) else "")
          + f"{long[LONG]} of {went_down} down for {LONG:g} s and {long[STUCK]} for {STUCK:g}; "
            f"down again within a second of standing up {int(sank)} times of {len(down_for)}; {float(landed) / minutes[:2].sum():.0f} "
            f"punches landed on a head a fighter-minute up")
    if kept:
        saved = stuck.with_suffix(".npz")
        np.savez(saved, qpos=np.array([q for q, _ in kept]), side=np.array([side for _, side in kept]))
        drawn("from pathlib import Path; from rising import draw_pairs; draw_pairs(*map(Path, sys.argv[1:]))", folder, saved, stuck)
        saved.unlink()
        print(f"  those down for {STUCK:g} s: {stuck}")


def tell(name: str, got: dict, seconds: float) -> None:
    print(name)
    for title, rows in (("from the back", ~got["front"]), ("from the front", got["front"]),
                        ("all", np.ones(len(got["front"]), dtype=bool))):
        up = got["up_at"][rows]
        stood = np.isfinite(up)
        # A fighter that stood up late has not had its one or three seconds yet.
        had = {after: up <= seconds - after - 0.05 for after in (1.0, 3.0)}
        stay = ", ".join(f"{after:g} s on {100 * got[f'stood_{after:g}'][rows][late].mean():.0f}%" if late.any()
                         else f"{after:g} s on -" for after, late in had.items())
        times = up[stood]
        print(f"  {title:15s} {len(up):5d} fighters: {100 * (up <= 3.0).mean():3.0f}% up within 3 s, "
              f"{100 * stood.mean():3.0f}% within {seconds:g}; "
              + (f"{np.median(times):.1f} s at the middle, {np.percentile(times, 90):.1f} the slowest tenth; "
                 f"still standing {stay}; " if len(times) else "")
              + f"the muscles at {100 * got['worked'][rows].mean():.0f}% of their strength, the neck at "
                f"{100 * got['neck'][rows].mean():.0f}%, all of it {100 * got['neck_full'][rows].mean():.0f}% of the time")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", type=Path, nargs="+")
    parser.add_argument("--folder", type=Path, default=None, help="the copy they practise on (default: each one's own)")
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--noise", type=float, default=0.0, help="the trial noise the AI acts with (before the tanh)")
    parser.add_argument("--bodies-vary", action="store_true")
    parser.add_argument("--fight-seconds", type=float, default=60.0)
    parser.add_argument("--worst", type=Path, help="draw the ways of lying it got up from least")
    parser.add_argument("--stuck", type=Path, help="draw the fights' pairs in which one was down for long")
    parser.add_argument("--muscle-time", type=float, nargs=3, metavar=("BUILT", "LOW", "HIGH"),
                        help="as `ppo.py --muscle-time`")
    args = parser.parse_args()
    if args.muscle_time:
        fe.MUSCLE_TIME_DEFAULT, fe.MUSCLE_TIMES = args.muscle_time[0], tuple(args.muscle_time[1:])
    for policy in args.policies:
        folder = args.folder or Path(torch.load(policy, map_location="cpu", weights_only=False)["model_folder"])
        got = rise(policy, folder, args.worlds, args.seconds, args.noise, args.bodies_vary)
        tell(f"{policy.parent.name} ({policy.name}):", got, args.seconds)
        torch.cuda.empty_cache()
        if args.fight_seconds > 0:
            fight(policy, folder, args.worlds, args.fight_seconds, args.noise, args.stuck)
        if args.worst:
            from lying import lying_pool

            ways = np.unique(got["which"])
            tried = np.array([(got["which"] == way).sum() for way in ways])
            up = np.array([np.isfinite(got["up_at"][got["which"] == way]).mean() for way in ways])
            least = ways[np.argsort(np.where(tried >= 3, up, 2.0), kind="stable")][:24]
            saved = args.worst.with_suffix(".npz")
            np.savez(saved, qpos=lying_pool(folder)["qpos"][least])
            drawn("from pathlib import Path; import numpy as np; from lying import sheet; "
                  "folder, saved, out = map(Path, sys.argv[1:]); sheet(folder, np.load(saved), out)", folder, saved, args.worst)
            saved.unlink()
            print(f"  the ways it got up from least: {', '.join(str(int(way)) for way in least)} ({args.worst})")


if __name__ == "__main__":
    main()
