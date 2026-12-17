"""Practice numbers of training runs set side by side, for a change run
against its control by the practice's own numbers (the user's goals in
practice first, 2026-12-17): the mean of each run's last `--last` updates of
its `log.csv`, falls, the hips' and the whole body's step speeds, punches,
landings and their speed, head turning and the weight behind the fist.

    .venv_mujoco\\Scripts\\python.exe -I tools\\motion\\mujoco\\compare_runs.py ctl17 step17 punch17 [--last 10]

Read-only.
"""
import argparse
import csv
import math
from pathlib import Path

COLUMNS = [("falls_per_min", "falls a min", 2), ("advance_speed", "hips in", 2), ("retreat_speed", "hips back", 2),
           ("advance_body_speed", "body in", 2), ("retreat_body_speed", "body back", 2),
           ("punches_per_min", "punches a min", 0), ("landed_share", "landed", 2), ("landing_speed", "landing m/s", 2),
           ("head_turn", "head turn", 1), ("landing_weight", "kg behind", 2)]

parser = argparse.ArgumentParser()
parser.add_argument("runs", nargs="+")
parser.add_argument("--last", type=int, default=10)
parser.add_argument("--root", default="output/mujoco/runs")
args = parser.parse_args()
print("run".ljust(12) + "".join(label.rjust(14) for _, label, _ in COLUMNS))
for run in args.runs:
    rows = list(csv.DictReader(open(Path(args.root) / run / "log.csv", encoding="utf-8")))[-args.last:]
    cells = []
    for name, _, places in COLUMNS:
        values = [float(r[name]) for r in rows if r.get(name) not in (None, "", "nan") and not math.isnan(float(r[name]))]
        cells.append(f"{sum(values) / len(values):.{places}f}" if values else "-")
    print(run.ljust(12) + "".join(c.rjust(14) for c in cells))
