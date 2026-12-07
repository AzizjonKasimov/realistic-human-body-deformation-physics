"""Plots a stretch of a fight's step-by-step series (`print_still_shake` with
`RP_SERIES=FILE`, the left fighter, 60 steps a second) into a PNG, the steps
a foot is off the floor shaded: the pelvis's tipping and the trunk's bends;
the hips' and lower back's muscles' torques; the knees' and ankles'; the
hips' aims beside their turns; and the floor's push on each foot.

    python tools/motion/plot_series.py FILE OUT.png [START [STEPS]]

(the motion venv's Python, for matplotlib; START 0 and STEPS 180, three
seconds, if not given). Made to see what rocks a fighter's pelvis
(2026-12-07): it showed the AI's lead hip aim jumping by up to 100 degrees
within a tenth of a second, its torque slamming from one end of the hip's
strength to the other, and the floor's push on a planted foot swinging from
nothing to 600 to 1,000 N several times a second.
"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    path, out = sys.argv[1], sys.argv[2]
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 180
    with open(path, newline="") as file:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]
    rows = rows[start:start + steps]
    if not rows:
        sys.exit(f"{path} has no steps from {start}")
    t = np.arange(len(rows)) / 60.0

    def col(key):
        return np.array([row[key] for row in rows])

    panels = [
        [("pelvis", "pelvis tipping, deg (mean taken off)", True), ("back", "lower back bend", True),
         ("mid", "mid spine bend", True)],
        [("lead_hip", "lead hip torque, N m", False), ("rear_hip", "rear hip torque", False),
         ("back_torque", "lower back torque", False)],
        [("lead_knee", "lead knee torque, N m", False), ("rear_knee", "rear knee torque", False),
         ("lead_ankle", "lead ankle torque", False), ("rear_ankle", "rear ankle torque", False)],
        [("lead_hip_aim", "lead hip aim, deg", False), ("lead_hip_turn", "lead hip turn", False),
         ("rear_hip_aim", "rear hip aim", False), ("rear_hip_turn", "rear hip turn", False)],
        [("lead_push", "floor's push on the lead foot, N", False), ("rear_push", "on the rear foot", False)],
        [("lead_foot_y", "lead foot's height, cm (lowest taken off)", "low"), ("rear_foot_y", "rear foot's height", "low")],
        [("lead_knee_aim", "lead knee aim, deg", False), ("lead_knee_turn", "lead knee turn", False),
         ("rear_knee_aim", "rear knee aim", False), ("rear_knee_turn", "rear knee turn", False)],
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 2.4 * len(panels)), sharex=True)
    off = (col("lead_lifted") >= 2) | (col("rear_lifted") >= 2)
    for ax, lines in zip(axes, panels):
        for i in np.nonzero(off[:-1])[0]:
            ax.axvspan(t[i], t[i + 1], color="#f3e3c3", lw=0)
        for key, label, centred in lines:
            if key not in rows[0]:
                continue
            values = col(key)
            if centred == "low":
                values = values - values.min()
            elif centred:
                values = values - values.mean()
            ax.plot(t, values, label=label)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("seconds (shaded: a foot off the floor)")
    fig.suptitle(f"{path.replace(chr(92), '/').split('/')[-1]}, steps {start} to {start + len(rows)}")
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    print(out)


if __name__ == "__main__":
    main()
