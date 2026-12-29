"""Sums up the Fight game's bout trial's printouts (`print_bouts` in the game's
src/trial.rs), one side or two side by side, with how likely chance alone is to
part them that much: tools\\cloud_bouts.ps1 runs it on what GitHub's computers
played, and it reads any printout by hand.

py -3 tools\\bouts_sum.py NAME=FILE[;FILE...] [NAME=FILE[;FILE...]]

P is the scripted player, O the computer's fighter. Only reads the files.
"""

import math
import random
import re
import sys

BOUT = re.compile(
    r"^(easy|normal|hard)\s+(\w+)\s+(\d+)\s+(\d+)/(\d+)\s+(\d+)/(\d+)\s+(\d+)/(\d+)\s+([\d.]+)/([\d.]+)\s"
)
GROUP = re.compile(
    r"^(easy|normal|hard)\s+(\w+)\s+\d+/\d+/\d+\s+[\d.]+/[\d.]+\s+[\d.]+/[\d.]+\s+(\d+)/(\d+)\s+(\d+)/(\d+)\s+(\d+)/(\d+)\s"
)
BONE = re.compile(r"^(easy|normal|hard) (\w+) seed (\d+):\s+([\d.]+)s fighter \d+ bone \d+ out [\d.]+ px")
# What a game from v0.20 on tells at the end of a bout's line.
DAZED = re.compile(r"dazed (\d+)/(\d+) times, down after (\d+)/(\d+)")
# What a game from v0.28 on tells after it, whose fights go on over a fighter who
# is down: how often each was knocked down, how long he was down in all and at
# the longest, how many of the punches thrown at him there landed, and how many
# of those dazed him or put him out again.
DOWN = re.compile(
    r"knocked down (\d+)/(\d+), on the floor ([\d.]+)/([\d.]+) s, the longest ([\d.]+)/([\d.]+), hit there (\d+) of (\d+)/(\d+) of (\d+), hurt there (\d+)/(\d+)"
)
# How long the two were in reach of each other.
REACH = re.compile(r"\s(\d+)s\s+\d+/\d+\s")
LEVELS = ("easy", "normal", "hard")
# The scripted players who only stand on guard and take punches.
STILL = ("idle", "target")


def read(files):
    """The bouts in `files`, the bones shown, and each group's counts."""
    bouts, bones, groups = [], [], []
    for path in files:
        for line in open(path, encoding="utf-8", errors="replace"):
            if BONE.match(line):
                bones.append(line.strip().split("; Doing")[0])
                continue
            found = BOUT.match(line)
            if found and "pressed together" in line:
                g = found.groups()
                ended = re.search(r"(KnockedOut|Stopped) \{ down: (\d)", line)
                won = re.search(r"winner: Some\((\d)\)", line)
                loser = int(ended.group(2)) if ended else (1 - int(won.group(1)) if won else None)
                dazed = DAZED.search(line)
                down = DOWN.search(line)
                reach = REACH.search(line)
                bouts.append(
                    {
                        "bout": (g[0], g[1], int(g[2])),
                        "thrown": (int(g[3]), int(g[4])),
                        "clean": (int(g[5]), int(g[6])),
                        "counted": (int(g[7]), int(g[8])),
                        "speed": (float(g[9]), float(g[10])),
                        "early": bool(ended),
                        "winner": None if loser is None else 1 - loser,
                        "fell": "FELL" in line,
                        "dazed": tuple(map(int, dazed.groups())) if dazed else None,
                        "down": tuple(map(float, down.groups())) if down else None,
                        "reach": int(reach.group(1)) if reach else 0,
                    }
                )
                continue
            found = GROUP.match(line)
            if found:
                groups.append(tuple(int(value) for value in found.groups()[2:]))
    return bouts, bones, groups


def two_shares(a, n, b, m):
    """How often chance alone parts a of n and b of m at least this far
    (Fisher's exact test, two-sided)."""
    whole, hits = n + m, a + b
    ways = lambda k: math.comb(hits, k) * math.comb(whole - hits, n - k)
    seen = ways(a)
    low, high = max(0, n - (whole - hits)), min(n, hits)
    return sum(w for w in map(ways, range(low, high + 1)) if w <= seen) / math.comb(whole, n)


def two_means(first, second):
    """How often chance alone parts the means of two sets of bouts at least
    this far (a normal approximation, for some dozens of bouts or more)."""
    def spread(values):
        mean = sum(values) / len(values)
        return mean, sum((value - mean) ** 2 for value in values) / max(1, len(values) - 1) / len(values)

    (a, va), (b, vb) = spread(first), spread(second)
    error = math.sqrt(va + vb)
    return 1.0 if error == 0.0 else math.erfc(abs(a - b) / error / math.sqrt(2.0))


def dealt_again(first, second, told):
    """How often chance alone parts what `told` tells of two sets of bouts at
    least this far: the bouts of each level are dealt out to the two sides again
    and again. A bout's punches land or miss together, so they cannot be told from
    chance one by one."""
    dice, tries = random.Random(0), 2000
    levels = sorted({bout["bout"][0] for bout in first + second})
    apart = lambda a, b: abs(told(a) - told(b))
    seen, further = apart(first, second), 0
    for _ in range(tries):
        dealt = ([], [])
        for level in levels:
            of_level = [[bout for bout in side if bout["bout"][0] == level] for side in (first, second)]
            pool = of_level[0] + of_level[1]
            dice.shuffle(pool)
            dealt[0].extend(pool[: len(of_level[0])])
            dealt[1].extend(pool[len(of_level[0]) :])
        further += apart(*dealt) >= seen - 1e-12
    return further / tries


def counted(bouts):
    """The share of the player's punches in `bouts` that landed hard enough to
    count."""
    return sum(bout["counted"][0] for bout in bouts) / max(1, sum(bout["thrown"][0] for bout in bouts))


def in_reach(bouts):
    """How many clean punches the opponent landed for each second the two were in
    reach. By the bout, an early knockdown looks like weakness: the player put
    down is hit no more."""
    return sum(bout["clean"][1] for bout in bouts) / max(1, sum(bout["reach"] for bout in bouts))


def harder(bouts):
    """How many times as many of those the hard opponent landed as the easy one."""
    easy, hard = ([bout for bout in bouts if bout["bout"][0] == level] for level in ("easy", "hard"))
    return in_reach(hard) / max(1e-9, in_reach(easy))


def chance(p):
    return "" if p is None else f"   chance alone: {100 * p:.0f} times in 100" if p >= 0.01 else "   chance alone: under 1 time in 100"


def main(sides):
    played = []
    for side in sides:
        name, files = side.split("=", 1)
        bouts, bones, groups = read(files.split(";"))
        if not bouts:
            sys.exit(f"{name}: no bout in {files}")
        played.append((name, bouts, bones, groups))
    if len(played) == 2:
        # Only bouts both sides played, so that a lost job does not tilt it.
        both = {bout["bout"] for bout in played[0][1]} & {bout["bout"] for bout in played[1][1]}
        for index, (name, bouts, bones, groups) in enumerate(played):
            if len(bouts) != len(both):
                print(f"{name}: {len(bouts)} bouts played, {len(both)} of them on both sides and set side by side")
            played[index] = (name, [bout for bout in bouts if bout["bout"] in both], bones, groups)
        order = lambda bouts: sorted(bouts, key=lambda bout: bout["bout"])
        if order(played[0][1]) == order(played[1][1]):
            print("Both sides played every bout alike: what sets them apart did not reach the fighters.")
    names = [name for name, *_ in played]
    print(f"{'':38}" + "".join(f"{name:>22}" for name in names))
    print(f"{'bouts':38}" + "".join(f"{len(bouts):>22}" for _, bouts, *_ in played))

    def row(title, told, p=None):
        print(f"{title:38}" + "".join(f"{text:>22}" for text in told) + chance(p))

    def share(title, test):
        hits = [sum(map(test, bouts)) for _, bouts, *_ in played]
        counts = [len(bouts) for _, bouts, *_ in played]
        p = two_shares(hits[0], counts[0], hits[1], counts[1]) if len(played) == 2 else None
        row(title, [f"{hit} ({100 * hit / count:.0f}%)" for hit, count in zip(hits, counts)], p)

    for fighter, who in enumerate(["P", "O"]):
        for key, title in [("thrown", "punches thrown a bout"), ("clean", "landed clean a bout"), ("counted", "landed and counted a bout")]:
            values = [[bout[key][fighter] for bout in bouts] for _, bouts, *_ in played]
            p = two_means(*values) if len(played) == 2 else None
            row(f"{who} {title}", [f"{sum(v) / len(v):.1f}" for v in values], p)
        hits = [
            100 * sum(bout["clean"][fighter] for bout in bouts) / max(1, sum(bout["thrown"][fighter] for bout in bouts))
            for _, bouts, *_ in played
        ]
        row(f"{who} landed of those thrown", [f"{hit:.1f}%" for hit in hits])
        speeds = [[bout["speed"][fighter] for bout in bouts if bout["clean"][fighter]] for _, bouts, *_ in played]
        p = two_means(*speeds) if len(played) == 2 and all(speeds) else None
        row(f"{who} speed of a clean punch, m/s", [f"{sum(v) / max(1, len(v)):.2f}" for v in speeds], p)
    # What the game's test of the levels judges
    # (a_careful_player_beats_easy_and_hard_hits_harder).
    print("O's clean punches a second in reach")
    levels = [level for level in LEVELS if all(any(bout["bout"][0] == level for bout in bouts) for _, bouts, *_ in played)]
    for level in levels:
        fought = [[bout for bout in bouts if bout["bout"][0] == level] for _, bouts, *_ in played]
        p = dealt_again(*fought, in_reach) if len(fought) == 2 else None
        row(f"  {level}", [f"{in_reach(bouts):.2f}" for bouts in fought], p)
    if {"easy", "hard"} <= set(levels):
        p = dealt_again(*(bouts for _, bouts, *_ in played), harder) if len(played) == 2 else None
        row("  hard over easy", [f"{harder(bouts):.2f} times" for _, bouts, *_ in played], p)
    # By player, since each fights its own way, and by the punches that count:
    # the light touches among the clean ones score nothing and move with the
    # shape of a head (2026-12-25: a face took the jabbing player's clean punches
    # from 86 to 80 of 100, and those that count stayed as they were).
    print("P's punches that counted, of those thrown")
    for player in sorted({bout["bout"][1] for bout in played[0][1]}):
        fought = [[bout for bout in bouts if bout["bout"][1] == player] for _, bouts, *_ in played]
        if not any(bout["thrown"][0] for bouts in fought for bout in bouts):
            continue
        p = dealt_again(*fought, counted) if len(fought) == 2 else None
        row(f"  {player}", [f"{100 * counted(bouts):.1f}%" for bouts in fought], p)
    share("P won", lambda bout: bout["winner"] == 0)
    share("O won", lambda bout: bout["winner"] == 1)
    share("ended before the bell", lambda bout: bout["early"])
    share("somebody went down", lambda bout: bout["fell"])
    # Apart, since they tell different things: a player who only stands and takes
    # punches goes down by the punches alone, and one who boxes also by losing his
    # own balance.
    for title, still in [("  P stood still", True), ("  P boxed", False)]:
        fought = [[bout for bout in bouts if (bout["bout"][1] in STILL) == still] for _, bouts, *_ in played]
        if all(fought):
            hits = [sum(bout["fell"] for bout in bouts) for bouts in fought]
            p = two_shares(hits[0], len(fought[0]), hits[1], len(fought[1])) if len(fought) == 2 else None
            row(title, [f"{hit} of {len(bouts)} ({100 * hit / len(bouts):.0f}%)" for hit, bouts in zip(hits, fought)], p)
    # Real fighters go down with about 4 of 10 concussions (the game's
    # src/trial.rs, `Tally::dazed`).
    if all(bout["dazed"] for _, bouts, *_ in played for bout in bouts):
        row("dazed a bout, P and O together", [f"{sum(sum(bout['dazed'][:2]) for bout in bouts) / len(bouts):.1f}" for _, bouts, *_ in played])
        told, seen = [], []
        for _, bouts, *_ in played:
            dazes = sum(sum(bout["dazed"][:2]) for bout in bouts)
            downs = sum(sum(bout["dazed"][2:]) for bout in bouts)
            seen.append((downs, dazes))
            told.append(f"{downs} of {dazes} ({100 * downs / max(1, dazes):.0f}%)")
        p = two_shares(*seen[0], *seen[1]) if len(seen) == 2 and seen[0][1] and seen[1][1] else None
        row("dazes the fighter went down after", told, p)
    if any(bout["down"] for _, bouts, *_ in played for bout in bouts):
        # A game before v0.28 stopped its fights there, and tells none of this.
        def floor(name, of):
            told = [[bout["down"] for bout in bouts if bout["down"]] for _, bouts, *_ in played]
            row(name, [of(downs) if downs else "-" for downs in told], None)

        floor("knocked down a bout, P and O together", lambda downs: f"{sum(d[0] + d[1] for d in downs) / len(downs):.1f}")
        floor("seconds on the floor a bout, both", lambda downs: f"{sum(d[2] + d[3] for d in downs) / len(downs):.1f}")
        floor("the longest on the floor", lambda downs: f"{max(max(d[4:6]) for d in downs):.1f} s")
        floor("punches at one down that landed", lambda downs: f"{sum(d[6] + d[8] for d in downs):.0f} of {sum(d[7] + d[9] for d in downs):.0f}")
        floor("those that dazed him or put him out", lambda downs: f"{sum(d[10] + d[11] for d in downs):.0f}")
    counts = [[sum(group[index] for group in groups) for index in range(6)] for *_, groups in played]
    row("steps bone showed through whole skin", [f"{count[0]}/{count[1]} (P/O)" for count in counts])
    row("steps a fallen fighter's joint folded", [f"{count[2]}/{count[3]} (P/O)" for count in counts])
    row("joints left out or torn", [f"{count[4]}/{count[5]} (P/O)" for count in counts])
    for name, _, bones, _ in played:
        for line in bones:
            print(f"{name}: {line}")


if __name__ == "__main__":
    if not 2 <= len(sys.argv) <= 3 or any("=" not in side for side in sys.argv[1:]):
        sys.exit(__doc__)
    main(sys.argv[1:])
