"""Films the practice's crowd for a video: the thousand fighters that learn at
once on the GPU, each in its own place on one floor, seen by a moving camera,
blue while they are down and gold while they stand (the YouTube Short of
2026-12-22 on getting up).

    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\film_crowd.py record OUT.npz RUN\\riser.pt
        [--folder COPY] [--worlds 512] [--seconds 4] [--down 1.0] [--halfway 0.5]
    .venv_mjwarp\\Scripts\\python.exe -I tools\\motion\\mujoco\\film_crowd.py practise OUT_FOLDER --fighter RUN\\policy.pt
        --folder COPY [--minutes 5] [--hips 0.25]
    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\film_crowd.py draw SHOT.json OUT_FOLDER [--only 1,60] [--jobs 6]

`record` plays an AI (a `riser.pt`, or a `policy.pt` with `--down 0` for a
crowd of fights) in as many pairs as the practice has and keeps every
fighter's joints at each action, 30 a second, with the body they belong to.
`practise` runs `riser.py`'s practice itself and keeps the crowd as it
practises, trial noise and all, for the 8 s of a try from the start and from
the first try of each minute after (`minute-3.22.npz`), so that a film of
learning shows learning; `--hips` is `pair_env.RISE_HIPS`, 0.5 for run
riser1's points. It writes only to its folder, the AI it teaches too.

`draw` saves f-0001.png, f-0002.png, ... of a shot, shared among `--jobs`
processes: about 14 pictures of 1,024 fighters a second on the laptop's
RTX 4060, whose 8 GB six of them fill (eight took three times as long).
`--only` draws just those pictures, by number, to look at first. It also
writes the shot's sound.wav: a soft note for each fighter that gets up, higher
as more of them stand, a chirp for each headstand, a tone that climbs with the
line, and the air as the camera flies; and words.txt, the words in the shot's
pictures, for the video toolkit's check that a viewer has time to read them.
The shot's JSON, its places in metres (x along the fight, y away from the
camera, z up) and its times in seconds:

    sim        the recording (.npz)
    seconds    how long the shot lasts; "fps" (60) and "size" ([1080, 1920])
    start      where in the recording it begins (0), played at real speed; or
    time       [[second of the shot, second of the recording], ...], the speed
               between them even and its changes smoothed, for slow motion
    camera     [[second, x, y, z, distance, azimuth, elevation], ...]: the
               point it looks at and from where (azimuth 90 is from the side),
               eased from one to the next; "even": true moves it steadily
    cast       [[world, side, x, y], ...]: fighters set apart from the crowd,
               their hips there as the shot begins (side 0 or 1 of the pair)
    follow     how much of the first of the cast's way along x the camera
               goes with it, 0 (the default) to 1
    crowd      whether the crowd is there (true without a cast)
    columns, apart, at   the crowd's pairs to a row (8), how far apart they
               stand ([4.3, 1.25]) and where the first row's middle is ([0, 0])
    order      a number that shuffles which pair stands where (without it, as the
               recording numbers them), each number its own way
    headstands true turns each fighter pink that goes through a headstand on its way
               up: its hips over its neck and both feet over its hips for 0.2 s or
               more in a row, and standing later in the recording; "cast" has the
               cast pink from the first picture on
    gold       false leaves the ones that stand blue, so that only the pink show
    rings      the second from which each pink one of the crowd gets a ring around it, one
               after the other
    line       ["hips" or "shoulders", second]: from then on a line across the first of
               the cast at that part's height, with how many centimetres it is up
    points     [most, metres]: the line tells what that height earns in the practice
               instead (`pair_env.rise_share`): `most` points at `metres` or higher,
               and as large a share of them as the height is of `metres` below
    headroom   the crowd stays below this line of the picture, in pixels: where the
               camera would tilt further down, it looks up as far as that takes,
               so that a caption above the line has nothing behind it
    count      "standing", "headstands", or both: how many there are at the moment, the
               first in large figures under the caption ("612", "of 1,024 standing": those
               drawn in gold), the second in a small line under it
    count_since the second from which the count shows (0)
    count_at     the second of the recording whose counts it shows all along, instead
               of the moment's: all the headstands there will be, say
    count_beside a line of small words under the count, such as "55 before training"
    count_left   true sets the count at the left, halfway up, in a low and wide picture,
               such as one of several crowds above each other (short.py's "grid")
    haze       how many metres it takes to hide what is far behind (100): less sets
               the cast off from the crowd
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

ACTIONS = 30  # a second
# A try from the floor lasts `pair_env.RISE_TRY_SECONDS`, and every world's begins at once.
TRY_ACTIONS = 240
# Blue for those who are down: a crowd of grey ones looked like a field of the dead to three viewers in a row (2026-12-22).
DOWN, GOLD, PINK = np.array([0.33, 0.56, 0.86]), np.array([1.0, 0.71, 0.20]), np.array([1.0, 0.25, 0.55])
STAR = 1.3  # how much lighter the cast is than the crowd while it is down
# Gold comes once a fighter has stood this many actions, so that one tumbling past its feet does not flash,
# and comes and goes by these much an action.
STOOD, WARMS, COOLS = 8, 0.2, 0.34
COLOURS = 0.3  # and pink by this much
GROUND, FLOOR, LINE = 0.068, 0.045, 0.05
INK = {"standing": (255, 196, 64), "headstands": (255, 112, 168), "line": (96, 224, 255)}
LINE_ENDS = 84, 900  # where the height's line begins and ends across the picture, clear of the player's buttons
FOVY = 38  # how much the camera sees from the picture's bottom to its top, in degrees
PARTS = {"hips": "bone0_pelvis", "shoulders": "bone9_spine"}  # the ones the practice pays for, the neck's foot for the shoulders
FEET = ("bone20_foot", "bone26_foot")
UPSIDE = 6  # the actions in a row upside down that make a headstand, 0.2 s


# -- recording, on the GPU -----------------------------------------------------------------------------------------

def record(args) -> None:
    import torch

    import fighter_env as fe
    import pair_env as pe

    fe.MUSCLE_TIME_DEFAULT, fe.MUSCLE_TIMES = 0.015, (0.004, 0.03)  # `riser.py`'s and `ppo.py`'s
    pe.RISES, pe.START_DOWN, pe.START_HALFWAY = True, args.down, args.halfway
    pe.RISE_TRY_SECONDS = max(pe.RISE_TRY_SECONDS, args.seconds + 1.0)
    from pair_gpu import PairGpu
    from test_pair_gpu import GpuPolicy

    folder = args.folder or Path(torch.load(args.ai, map_location="cpu", weights_only=False)["model_folder"])
    copies = PairGpu(folder, args.worlds, args.seed, vary=True, pay="hard")
    act = GpuPolicy(args.ai, 1, 0.0)
    obs = copies.reset()
    qpos, down = [copies.t_qpos.clone()], [copies.floored.clone()]
    for _ in range(round(args.seconds * ACTIONS)):
        obs, *_ = copies.step(act(obs))
        qpos.append(copies.t_qpos.clone())
        down.append(copies.floored.clone())
    keep(args.out, qpos, down, folder)


def keep(out: Path, qpos: list, down: list, folder: Path) -> None:
    import torch

    down = torch.stack(down).cpu().numpy()
    out.parent.mkdir(parents=True, exist_ok=True)
    model = (folder / "pair.xml").read_text(encoding="utf-8")  # so that it can be drawn once the run's folder is gone
    np.savez(out, qpos=torch.stack(qpos).cpu().numpy().astype(np.float32), down=down, model=model)
    up = 1.0 - down.reshape(len(down), -1).mean(1)
    told = ", ".join(f"{up[s * ACTIONS]:.0%} after {s} s" for s in range(1, (len(up) - 1) // ACTIONS + 1))
    print(f"-> {out}: {down[0].size} fighters; standing: {told}", flush=True)


def practise(args, rest: list[str]) -> None:
    """`riser.py`'s own practice, watched: nothing it does is changed but the points for the hips."""
    import pair_env as pe
    import pair_gpu
    import riser

    pe.RISE_HIPS = args.hips
    step, reset = pair_gpu.PairGpu.step, pair_gpu.PairGpu.reset
    watched = {"began": None, "minute": 0.0, "next": 1.0, "qpos": None, "down": None}

    def look(copies) -> None:
        watched["qpos"].append(copies.t_qpos.clone())
        watched["down"].append(copies.floored.clone())

    def save() -> None:
        keep(args.out / f"minute-{watched['minute']:.2f}.npz", watched["qpos"], watched["down"], args.folder)
        watched["qpos"] = None

    def begins(copies, minute: float) -> None:
        watched.update(minute=minute, next=math.floor(minute) + 1.0, qpos=[], down=[])
        look(copies)

    def watched_reset(copies):
        seen = reset(copies)
        watched["began"] = time.perf_counter()
        begins(copies, 0.0)
        return seen

    def watched_step(copies, *given, **named):
        result = step(copies, *given, **named)
        if watched["qpos"] is not None:
            look(copies)
            if len(watched["qpos"]) == TRY_ACTIONS - 1:
                save()
        else:
            minute = (time.perf_counter() - watched["began"]) / 60.0
            if minute >= watched["next"] and float(copies.time.median()) < 1.5 / ACTIONS:
                begins(copies, minute)
        return result

    pair_gpu.PairGpu.step, pair_gpu.PairGpu.reset = watched_step, watched_reset
    sys.argv = ["riser.py", "--out", str(args.out), "--fighter", str(args.fighter), "--folder", str(args.folder),
                "--minutes", str(args.minutes), *rest]
    riser.main()
    if watched["qpos"]:  # the practice ended within a window
        save()


# -- drawing -------------------------------------------------------------------------------------------------------

def ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


class Stage:
    """A shot's fighters, floor, light, and camera."""

    def __init__(self, shot: dict, draws: bool = True):
        import mujoco
        from OpenGL import GL

        self.mj, self.gl, self.shot = mujoco, GL, shot
        sim = np.load(shot["sim"])
        self.qpos, self.down = sim["qpos"], sim["down"]
        self.actions, self.worlds = self.qpos.shape[:2]
        self.pair = m = mujoco.MjModel.from_xml_string(str(sim["model"]))
        self.data = mujoco.MjData(m)
        body = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        # The neck's two shapes lie in the same place, where the light would count twice: one is left out.
        drawn = [g for g in range(m.ngeom) if m.geom_bodyid[g] and not m.geom(g).name.endswith("back9")]
        self.shapes = [np.array([g for g in drawn if body[g].startswith("b_") == bool(k)]) for k in range(2)]
        self.parts = {name: [m.body(prefix + part).id for prefix in ("", "b_")] for name, part in PARTS.items()}
        self.hips = self.parts["hips"]
        self.shade = np.random.default_rng(3).uniform(0.88, 1.08, (self.worlds, 2))
        self.gold = self.warmth()
        self.warm = float(shot.get("gold", True))
        counts = shot.get("count", [])
        self.counts = [counts] if isinstance(counts, str) else counts
        self.over = self.headstands() if shot.get("headstands") or "headstands" in self.counts else None
        self.always = shot.get("headstands") == "cast"
        self.at = self.clock()
        self.places = self.set_out()
        self.way = self.star_way()
        self.far = max(y for *_, y, _ in self.places)  # the last row
        self.size = width, height = shot.get("size", [1080, 1920])
        if not draws:
            return
        self.floor = mujoco.MjModel.from_xml_string(self.scenery(width, height))
        self.floor_data = mujoco.MjData(self.floor)
        mujoco.mj_forward(self.floor, self.floor_data)
        self.renderer = mujoco.Renderer(self.floor, height, width, max_geom=m.ngeom * (self.worlds + 1) + 100)
        self.option = mujoco.MjvOption()
        self.option.sitegroup[:] = 0  # the points the practice measures by
        self.option.tendongroup[:] = 0

    @staticmethod
    def scenery(width: int, height: int) -> str:
        grey = lambda v: f"{v * 1.10:.3f} {v:.3f} {v * 0.97:.3f}"  # noqa: E731 (a warm grey)
        ground, floor, line = grey(GROUND), grey(GROUND + FLOOR), grey(GROUND + FLOOR + LINE)
        return f"""<mujoco>
          <visual>
            <global offwidth="{width}" offheight="{height}" fovy="{FOVY}"/>
            <quality shadowsize="16384" offsamples="8" numslices="28" numstacks="14"/>
            <headlight ambient="0.36 0.35 0.34" diffuse="0.32 0.31 0.30" specular="0.05 0.05 0.05"/>
            <map znear="0.005" zfar="60"/>
            <rgba fog="{ground} 1" haze="{ground} 1"/>
          </visual>
          <statistic extent="10" center="0 0 0.8"/>
          <asset>
            <texture name="sky" type="skybox" builtin="flat" rgb1="{ground}" rgb2="{ground}" width="32" height="192"/>
            <texture name="tiles" type="2d" builtin="flat" rgb1="{floor}" rgb2="{floor}" mark="edge" markrgb="{line}"
                     width="512" height="512"/>
            <material name="tiles" texture="tiles" texuniform="true" texrepeat="0.5 0.5" specular="0.1" shininess="0.1"/>
          </asset>
          <worldbody>
            <light directional="true" dir="-0.45 0.55 -1" diffuse="0.78 0.75 0.70" specular="0.2 0.2 0.2"/>
            <geom type="plane" size="400 400 0.1" material="tiles"/>
          </worldbody>
        </mujoco>"""

    def warmth(self) -> np.ndarray:
        """How gold each fighter is at each action, 0 to 1."""
        stood, gold = np.zeros(self.down.shape[1:]), np.zeros(self.down.shape)
        for i in range(1, self.actions):
            stood = np.where(self.down[i], 0, stood + 1)
            gold[i] = np.clip(gold[i - 1] + np.where(stood >= STOOD, WARMS, -COOLS), 0.0, 1.0)
        return gold

    def headstands(self) -> np.ndarray:
        """The action at which each fighter goes into its headstand; one that does none, or that does not stand after
        it, past the recording's end."""
        m, d = self.pair, self.data
        neck, feet = self.parts["shoulders"], [[m.body(prefix + foot).id for foot in FEET] for prefix in ("", "b_")]
        up = np.empty(self.down.shape, bool)
        for i in range(self.actions):
            for world in range(self.worlds):
                d.qpos[:] = self.qpos[i, world]
                self.mj.mj_kinematics(m, d)
                z = d.xpos[:, 2]
                for k in range(2):
                    up[i, world, k] = z[self.hips[k]] > z[neck[k]] + 0.25 and z[feet[k]].min() > z[self.hips[k]] + 0.10
        since, row = np.full(up.shape[1:], self.actions + 1), np.zeros(up.shape[1:], int)
        for i in range(self.actions):
            row = np.where(up[i], row + 1, 0)
            begins = (row == UPSIDE) & (since > self.actions) & (~self.down[i:]).any(0)
            since[begins] = i - UPSIDE + 1
        return since

    def clock(self) -> np.ndarray:
        """Where in the recording each picture is, in actions."""
        fps, seconds = self.shot.get("fps", 60), self.shot["seconds"]
        t = np.arange(round(seconds * fps)) / fps
        if "time" not in self.shot:
            return (self.shot.get("start", 0.0) + t) * ACTIONS
        shot_at, sim_at = np.array(self.shot["time"], float).T
        # The speed's changes spread over 0.3 s, by averaging the way each side of a picture.
        spread = np.linspace(-0.15, 0.15, 19)
        inside = np.clip(t[:, None] + spread, shot_at[0], shot_at[-1])
        return np.interp(inside, shot_at, sim_at).mean(1) * ACTIONS

    def set_out(self) -> list[tuple]:
        """Every fighter drawn: its world, which of the pair, where it is moved to, and whether it is of the cast."""
        first, places = int(self.at[0]), []
        for world, side, x, y in self.shot.get("cast", []):
            self.pose(world, first)
            places.append((world, (side,), x - self.data.xpos[self.hips[side], 0], y, True))
        if self.shot.get("crowd", not places):
            columns, (gap_x, gap_y) = self.shot.get("columns", 8), self.shot.get("apart", [4.3, 1.25])
            x0, y0 = self.shot.get("at", [0.0, 0.0])
            apart = {place[0] for place in places}
            order = np.arange(self.worlds)
            if "order" in self.shot:
                np.random.default_rng(self.shot["order"]).shuffle(order)
            for spot, world in enumerate(w for w in order if w not in apart):
                row, column = divmod(spot, columns)
                # Every other row half a place aside, and each pair's middle about where its place is.
                x = x0 + (column - (columns - 1) / 2 + (row % 2) / 2 - 0.25) * gap_x - 1.0
                places.append((world, (0, 1), x, y0 + row * gap_y, False))
        return places

    def star_way(self) -> np.ndarray:
        """How far along x the camera goes with the first of the cast, a picture at a time, smoothed."""
        share = self.shot.get("follow", 0.0)
        if not share or not self.shot.get("cast"):
            return np.zeros(len(self.at))
        world, (side,), *_ = self.places[0]
        x = np.empty(self.actions)
        for i in range(self.actions):
            self.pose(world, i)
            x[i] = self.data.xpos[self.hips[side], 0]
        reach = np.exp(-0.5 * (np.arange(-24, 25) / 8.0) ** 2)
        smooth = np.convolve(np.pad(x, 24, mode="edge"), reach / reach.sum(), mode="valid")
        way = np.interp(self.at, np.arange(self.actions), smooth)
        return share * (way - way[0])

    def pose(self, world: int, at: float) -> None:
        """World `world` at `at` actions into the recording, between two actions by a Catmull-Rom curve."""
        q, last = self.qpos, self.actions - 1
        i = min(max(int(at), 0), last - 1)
        f = min(at - i, 1.0)
        before, here, there, after = q[max(i - 1, 0), world], q[i, world], q[i + 1, world], q[min(i + 2, last), world]
        if np.abs(there - here).max() > 2.5:  # a try begun again between the two
            self.data.qpos[:] = here if f < 0.5 else there
        else:
            self.data.qpos[:] = 0.5 * (2 * here + (there - before) * f + (2 * before - 5 * here + 4 * there - after) * f**2
                                       + (3 * here - before - 3 * there + after) * f**3)
        self.mj.mj_kinematics(self.pair, self.data)

    def camera(self, t: float, along: float):
        keys = self.shot["camera"]
        k = max(0, min(sum(key[0] <= t for key in keys) - 1, len(keys) - 2))
        a, b = np.array(keys[k], float), np.array(keys[min(k + 1, len(keys) - 1)], float)
        f = (t - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 1.0
        f = min(max(f, 0.0), 1.0) if self.shot.get("even") else ease(f)
        v = a + (b - a) * f
        v[4] = a[4] * (b[4] / a[4]) ** f  # its distance, by as large a share each moment
        if not 0.5 < b[4] / a[4] < 2.0:  # what it looks at, only as fast as it draws back
            v[1:4] = a[1:4] + (b[1:4] - a[1:4]) * (v[4] - a[4]) / (b[4] - a[4])
        camera = self.mj.MjvCamera()
        camera.type = self.mj.mjtCamera.mjCAMERA_FREE
        centre = v[1:4] + [along, 0.0, 0.0]
        camera.distance, camera.azimuth, camera.elevation = v[4:7]
        camera.lookat[:] = centre
        if "headroom" in self.shot:
            eye = centre - camera.distance * ahead(camera.azimuth, camera.elevation)
            # How far down the camera may look before the heads of the last row rise over the line.
            last_row = np.degrees(np.arctan2(eye[2] - 1.85, self.far - eye[1]))
            room = np.degrees(np.arctan((0.5 - self.shot["headroom"] / self.size[1]) / 0.5 * np.tan(np.radians(FOVY / 2))))
            down, most = -camera.elevation, room + last_row
            camera.elevation = np.logaddexp(-down, -most)  # the smaller of the two, passing over smoothly within a degree
            camera.lookat[:] = eye + camera.distance * ahead(camera.azimuth, camera.elevation)
        return camera, centre

    def picture(self, n: int) -> np.ndarray:
        mj, m, d = self.mj, self.pair, self.data
        t, at = n / self.shot.get("fps", 60), self.at[n]
        camera, centre = self.camera(t, self.way[n])
        # The shadows' reach and the haze go with the camera's distance, so that near and far views are both crisp.
        # The renderer sets its haze once, as it starts, and leaves it to OpenGL from then on, where it is changed.
        self.renderer._mjr_context.shadowClip = 0.95 * camera.distance
        self.renderer._gl_context.make_current()
        self.gl.glFogf(self.gl.GL_FOG_START, 1.6 * camera.distance)
        self.gl.glFogf(self.gl.GL_FOG_END, 1.6 * camera.distance + self.shot.get("haze", 100.0))
        self.floor_data.light_xpos[0] = centre + np.array([0.45, -0.55, 1.0]) * (6.0 + 0.6 * camera.distance)
        self.renderer.update_scene(self.floor_data, camera)
        self.renderer.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
        action = min(int(at), self.actions - 1)
        for world, sides, x, y, of_the_cast in self.places:
            self.pose(world, at)
            d.geom_xpos[:, 0] += x
            d.geom_xpos[:, 1] += y
            m.geom_rgba[:, 3] = 0.0
            for k in sides:
                down = DOWN * (STAR if of_the_cast else 1.0)
                colour = (down + (GOLD - down) * self.gold[action, world, k] * self.warm) * self.shade[world, k]
                if self.over is not None:
                    pink = np.clip((at - self.over[world, k]) * COLOURS, 0.0, 1.0)
                    colour = colour + (PINK - colour) * (1.0 if self.always and of_the_cast else pink)
                m.geom_rgba[self.shapes[k]] = [*colour, 1.0]
            mj.mjv_addGeoms(m, d, self.option, mj.MjvPerturb(), mj.mjtCatBit.mjCAT_DYNAMIC, self.renderer.scene)
        return self.written(self.renderer.render(), n, action, t, camera)

    def standing(self) -> np.ndarray:
        """Which fighters are drawn standing (more gold than wood) at each action."""
        return self.gold > 0.5

    def number(self, what: str, action: int) -> int:
        """How many stand at an action, or have gone into a headstand by then."""
        return int(self.standing()[action].sum() if what == "standing" else (self.over <= action).sum())

    def label(self, what: str, many: int) -> str:
        """The words beside a count."""
        return f"of {self.down[0].size:,} standing" if what == "standing" else "headstand" + "s" * (many != 1)

    def counted(self, what: str, action: int) -> int:
        """The count a picture shows at an action: the moment's, or all along the one of `count_at`."""
        return self.number(what, min(round(self.shot["count_at"] * ACTIONS), self.actions - 1) if "count_at" in self.shot else action)

    def said(self) -> list[str]:
        """The words the shot's pictures carry, a text each, as its last one has them."""
        action = min(int(self.at[-1]), self.actions - 1)
        many = [(what, self.counted(what, action)) for what in self.counts]
        told = [f"{number:,} {self.label(what, number)}" for what, number in many]
        told += [self.shot["count_beside"]] if self.counts and "count_beside" in self.shot else []
        return told + (["+0 points" if "points" in self.shot else f"{self.shot['line'][0]}: 0 cm"] if "line" in self.shot else [])

    def height(self, part: str, n: int) -> tuple[float, float]:
        """Where the first of the cast has a part of its body at picture `n`: along x, and up from the floor."""
        world, (side,), x, *_ = self.places[0]
        self.pose(world, self.at[n])
        along, _, up = self.data.xpos[self.parts[part][side]]
        return along + x, up

    def pink_ones(self, camera, n: int, action: int) -> list[tuple]:
        """Where in picture `n` each one of the crowd is that has gone into a headstand by then, and how far it reaches."""
        found = []
        for world, sides, x, y, of_the_cast in self.places:
            for k in sides:
                if not of_the_cast and self.over[world, k] <= action:
                    self.pose(world, self.at[n])
                    along, across, up = self.data.xpos[self.hips[k]]
                    middle, top = (self.spot(camera, along + x, across + y, up + rise) for rise in (0.0, 1.15))
                    found.append((*middle, middle[1] - top[1]))
        return found

    def spot(self, camera, x: float, y: float, z: float) -> tuple[float, float]:
        """Where a point of the floor's space is in the picture."""
        width, height = self.size
        look = ahead(camera.azimuth, camera.elevation)
        right = np.cross(look, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        way = np.array([x, y, z]) - (np.array(camera.lookat) - camera.distance * look)
        scale = height / 2 / np.tan(np.radians(FOVY / 2)) / (way @ look)
        return width / 2 + way @ right * scale, height / 2 - way @ np.cross(right, look) * scale

    def written(self, picture: np.ndarray, n: int, action: int, t: float, camera) -> np.ndarray:
        """`picture` with the rings, the count, and the line on it."""
        from PIL import Image, ImageDraw, ImageFont

        scale = self.size[0] / 1080
        font = lambda px, name="segoeuib.ttf": ImageFont.truetype(f"C:/Windows/Fonts/{name}", round(px * scale))  # noqa: E731
        stroke = {"stroke_width": round(4 * scale), "stroke_fill": (16, 14, 14)}
        plain = img = Image.fromarray(picture)
        for i, (x, y, across) in enumerate(self.pink_ones(camera, n, action) if "rings" in self.shot else ()):
            clear = ease((t - self.shot["rings"] - 0.18 * i) / 0.25)
            if not clear:
                break
            img = plain.copy()
            for wide, colour in ((16, (16, 14, 14)), (9, INK["headstands"])):
                reach = across * (3.4 - 1.8 * clear) + wide * scale / 2  # it closes in on the fighter as it comes
                ImageDraw.Draw(img).ellipse([x - reach, y - reach, x + reach, y + reach], outline=colour, width=round(wide * scale))
            plain = img = Image.blend(plain, img, clear)
        since = self.shot.get("count_since", -1.0)
        clear = ease((t - since) / 0.25)
        if self.counts and clear:
            img = plain.copy()
            draw, middle = ImageDraw.Draw(img), self.size[0] / 2
            for place, what in enumerate(self.counts):
                many = self.counted(what, action)
                words = self.label(what, many)
                colour = INK[what]
                if self.shot.get("count_left"):
                    x, y = 44 * scale, self.size[1] / 2 + 30 * scale
                    draw.text((x, y), f"{many:,}", font=font(130), anchor="ls", fill=colour, **stroke)
                    draw.text((x, y + 54 * scale), words, font=font(44), anchor="ls", fill=colour, **stroke)
                elif place == 0:
                    draw.text((middle, 566 * scale), f"{many:,}", font=font(140), anchor="ms", fill=colour, **stroke)
                    draw.text((middle, 626 * scale), words, font=font(46), anchor="ms", fill=colour, **stroke)
                else:
                    draw.text((middle, (626 + 62 * place) * scale), f"{many:,} {words}", font=font(46), anchor="ms", fill=colour, **stroke)
            if "count_beside" in self.shot:
                draw.text((middle, (626 + 56 * len(self.counts)) * scale), self.shot["count_beside"], font=font(40), anchor="ms",
                          fill=(196, 190, 184), **stroke)
            img = Image.blend(plain, img, clear)
        part, since = self.shot.get("line", [None, 0.0])
        clear = ease((t - since) / 0.3)
        if part and clear:
            plain, img = img, img.copy()
            draw = ImageDraw.Draw(img)
            x, up = self.height(part, n)
            y = self.shot["cast"][0][3]
            level, floor = self.spot(camera, x, y, up)[1], self.spot(camera, x, y, 0.0)[1]
            left, right = (end * scale for end in LINE_ENDS)
            for wide, colour in ((15, (16, 14, 14)), (7, INK["line"])):
                draw.line([(left, floor), (left, level), (right, level)], fill=colour, width=round(wide * scale), joint="curve")
            words = {"font": font(66), "anchor": "ls", "fill": INK["line"], **stroke}
            if "points" in self.shot:
                most, full = self.shot["points"]
                draw.text((left, level - 20 * scale), f"+{most * min(up / full, 1.0):.0f} points", **words)
            else:
                draw.text((left, level - 20 * scale), f"{part}: {100 * up:.0f} cm", **words)
            img = Image.blend(plain, img, clear)
        return np.asarray(img)


def ahead(azimuth: float, elevation: float) -> np.ndarray:
    """Which way MuJoCo's free camera looks."""
    a, e = np.radians(azimuth), np.radians(elevation)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def sound(stage: "Stage", path: Path) -> None:
    """The shot's sound: a soft note for each fighter as it is up, from the scale of the videos' music (A minor's five
    notes), climbing as more of them stand; a chirp for each headstand; a tone as high as the line is, heard while the
    line moves; and the air, as loud as the camera is fast."""
    from scipy import signal
    from scipy.io import wavfile

    rate, fps = 48000, stage.shot.get("fps", 60)
    dice = np.random.default_rng(3)
    out = np.zeros(round(len(stage.at) / fps * rate) + rate // 2)
    drawn = np.zeros(stage.down.shape[1:], bool)  # only the fighters in the picture are heard
    for world, sides, *_ in stage.places:
        drawn[world, list(sides)] = True
    up = stage.standing() & drawn
    share = np.interp(stage.at, np.arange(stage.actions), up.sum((1, 2)) / drawn.sum())
    scale = np.array([440.0, 523.25, 587.33, 659.26, 783.99])
    notes = np.concatenate([scale * 2.0**octave for octave in (0, 1, 2)])
    for world, side in np.argwhere(up.any(0)):
        since = np.flatnonzero(np.diff(up[:, world, side].astype(int)) == 1) + 1
        for action in since:
            n = int(np.searchsorted(stage.at, action))
            if not 0 < n < len(stage.at):
                continue
            pitch = notes[min(int(share[n] * 9 + dice.integers(0, 4)), len(notes) - 1)] * 2 ** (dice.normal(0, 4) / 1200)
            at = round((n / fps + dice.uniform(0, 1 / 30)) * rate)
            t = np.arange(int(0.32 * rate)) / rate
            note = np.sin(2 * np.pi * pitch * t) * np.exp(-t / 0.07) + 0.25 * np.sin(4 * np.pi * pitch * t) * np.exp(-t / 0.03)
            part = out[at : at + len(t)]
            part += (note * np.minimum(1.0, t / 0.003) * dice.uniform(0.5, 1.0))[: len(part)]
    for action in stage.over[drawn & (stage.over <= stage.actions)] if stage.over is not None else ():
        n = int(np.searchsorted(stage.at, action))
        if 0 < n < len(stage.at):
            t = np.arange(int(0.2 * rate)) / rate
            pitch = dice.choice([330.0, 392.0, 440.0, 523.25]) * (1.0 + 1.2 * (t / t[-1]) ** 0.7)
            at = round((n / fps + dice.uniform(0, 1 / 30)) * rate)
            part = out[at : at + len(t)]
            part += (1.6 * np.sin(2 * np.pi * np.cumsum(pitch) / rate) * np.sin(np.pi * t / t[-1]) ** 0.6)[: len(part)]
    # Hundreds at once are louder than one, but not hundreds of times.
    loud = np.sqrt(signal.sosfiltfilt(signal.butter(1, 6, fs=rate, output="sos"), out**2).clip(0))
    out *= 0.13 / (0.35 + loud) ** 0.6
    distance = np.array([stage.camera(n / fps, stage.way[n])[0].distance for n in range(len(stage.at))])
    fast = np.abs(np.gradient(np.log(distance))) * fps
    air = signal.sosfilt(signal.butter(2, [180, 900], "bandpass", fs=rate, output="sos"), dice.normal(size=len(out)))
    each = np.arange(len(out)) / rate
    out += 0.10 * air * np.interp(each, np.arange(len(fast)) / fps, fast, right=0.0)
    if "line" in stage.shot:
        part, since = stage.shot["line"]
        up = np.array([stage.height(part, n)[1] for n in range(len(stage.at))])
        moves = np.convolve(np.abs(np.gradient(up)) * fps, np.ones(9) / 9, mode="same") * (np.arange(len(up)) / fps >= since)
        pitch = np.interp(each, np.arange(len(up)) / fps, 220.0 * 2.0 ** (up / 0.55))
        tone = np.sin(2 * np.pi * np.cumsum(pitch) / rate)
        out += 0.11 * tone * np.interp(each, np.arange(len(up)) / fps, np.minimum(moves / 0.5, 1.0), right=0.0)
    wavfile.write(path, rate, (np.clip(out, -0.95, 0.95) * 32767).astype(np.int16))


def draw(args) -> None:
    shot = json.loads(args.shot.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    total = round(shot["seconds"] * shot.get("fps", 60))
    numbers = [int(n) for n in args.only.split(",")] if args.only else list(range(1, total + 1))
    began = time.perf_counter()
    if args.part is None:
        for old in args.out.glob("f-*.png"):
            old.unlink()
        jobs = min(args.jobs, len(numbers))
        given = [sys.executable, "-I", str(Path(__file__).resolve()), "draw", str(args.shot), str(args.out)]
        given += ["--only", args.only] if args.only else []
        # On a laptop with two graphics chips this has the parts draw on its NVIDIA one, for them alone; and they
        # give way to the programs in use.
        there = {**os.environ, "SHIM_MCCOMPAT": "0x800000001"}
        behind = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        parts = [subprocess.Popen([*given, "--part", f"{k}/{jobs}"], env=there, creationflags=behind) for k in range(jobs)]
        if any([part.wait() for part in parts]):
            sys.exit(f"{args.shot.name}: a part of its pictures failed")
        if not args.only:
            stage = Stage(shot, draws=False)
            sound(stage, args.out / "sound.wav")
            (args.out / "words.txt").write_text("\n".join(stage.said()), encoding="utf-8")
        print(f"-> {args.out}: {len(numbers)} pictures in {time.perf_counter() - began:.0f} s")
        return
    from PIL import Image

    k, jobs = map(int, args.part.split("/"))
    stage = Stage(shot)
    # The first picture of so many shapes comes out with some colours mixed up (the laptop's AMD graphics driver,
    # 2026-12-22), and every one after it right: it is drawn once for nothing.
    stage.picture(numbers[k] - 1)
    for n in numbers[k::jobs]:
        Image.fromarray(stage.picture(n - 1)).save(args.out / f"f-{n:04d}.png", compress_level=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("record", help="play an AI in a crowd and keep it (.venv_mjwarp)")
    p.add_argument("out", type=Path)
    p.add_argument("ai", type=Path, help="a riser.pt or a policy.pt")
    p.add_argument("--folder", type=Path, help="the copy (default: the AI's own)")
    p.add_argument("--worlds", type=int, default=512)
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--down", type=float, default=1.0, help="the share that begin on the floor")
    p.add_argument("--halfway", type=float, default=0.5, help="the share of those that begin halfway up, as in practice")
    p.add_argument("--seed", type=int, default=0)
    p = commands.add_parser("practise", help="run riser.py's practice and keep the crowd at each minute (.venv_mjwarp)")
    p.add_argument("out", type=Path)
    p.add_argument("--fighter", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--minutes", type=float, default=5.0)
    p.add_argument("--hips", type=float, default=0.25, help="pair_env.RISE_HIPS (0.5 in run riser1)")
    p = commands.add_parser("draw", help="draw a shot's pictures (.venv_mujoco)")
    p.add_argument("shot", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--only", help="only these pictures, by number from 1")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--part", help=argparse.SUPPRESS)
    args, rest = parser.parse_known_args()
    if rest and args.command != "practise":
        parser.error(f"unknown: {' '.join(rest)}")
    if args.command == "practise":
        practise(args, rest)
    else:
        {"record": record, "draw": draw}[args.command](args)


if __name__ == "__main__":
    main()
