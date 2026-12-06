"""The AI's check-up for a training run: what is wrong, what kind of problem
each thing is (the body, the scoring, the training, the distance, the
game's rules) and what to work on, kept as RUN/checkup.txt.

    python tools/motion/checkup.py RUN

It runs the engine's `print_ai_diagnosis` read-out
(`src/simulation/ai_fighters/tests/diagnosis.rs`) on RUN's AI (`RUN/ais`),
with its training log and saved minutes beside it; `train.py --one-ai`
runs it at the end of every run unless given `--no-checkup`. It needs the
engine's tests built (`cargo test --release --lib --no-run`), and takes
about a minute and a half on this PC's 8 cores.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def newest_tests() -> Path | None:
    """The engine's test program built last (`target/release/deps`)."""
    found = sorted(
        (REPO / "target" / "release" / "deps").glob("realistic_physics-*.exe"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return found[0] if found else None


def run_checkup(run: Path) -> str:
    """The check-up of `run`'s AI as text, written to `run/checkup.txt`; a
    line saying why if it could not run."""
    run = Path(run)
    ais = run / "ais"
    if not (ais / "free.bin").exists():
        return f"(no check-up: {ais} holds no one AI, free.bin)"
    tests = newest_tests()
    if tests is None:
        return "(no check-up: build the engine's tests first: cargo test --release --lib --no-run)"
    environment = dict(os.environ, RP_AIS=str(ais.resolve()))
    try:
        done = subprocess.run(
            [str(tests), "print_ai_diagnosis", "--ignored", "--nocapture"],
            capture_output=True,
            text=True,
            env=environment,
            timeout=900,
            cwd=REPO,
        )
    except subprocess.TimeoutExpired:
        return "(no check-up: it took longer than 15 minutes)"
    if "running 0 tests" in done.stdout:
        return "(no check-up: the engine's tests were built before it; cargo test --release --lib --no-run)"
    lines = [
        line
        for line in done.stdout.splitlines()
        if not line.startswith(("running ", "test ", "successes:", "failures:")) and "test result" not in line
    ]
    text = "\n".join(lines).strip() + "\n"
    if done.returncode != 0:
        text += f"\n(the check-up stopped with code {done.returncode})\n{done.stderr[-2000:]}\n"
    (run / "checkup.txt").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(run_checkup(Path(sys.argv[1])))
