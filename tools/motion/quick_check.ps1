<#
.SYNOPSIS
Checks one or more trained AIs on the numbers that decide whether a change
helped, in a few minutes each: punch speed and how many land, falls, reach,
shake in fights and standing still, and lunging after a key.

.DESCRIPTION
For each run's `ais` folder in -Ais (its `settings.txt` gives the body it
learned on, which the read-outs build, `RP_AIS`), runs four read-outs and
prints one line of numbers per AI:

- print_ai_fight_punches, 40 random fights of 20 s with no block, duck or
  lean back pressed (`RP_SKIP_HOLDS`, so that AIs with and without a move
  list play the same fights): how many punches landed, how fast, how hard
  those on the head turned it (as a knockout measures it) on average and all
  together a fighter-minute, the weight behind those fists, and falls.
- print_punch_reach_and_shake, 8 of those fights: each punch's furthest
  reach (median, jab and cross), and the trunk's shake against the recorded
  person's.
- print_punch_reach_and_shake with no key pressed for 40 s (`RP_NO_KEYS`):
  the trunk's shake standing still.
- print_ai_reaction, eight fixed presses of each move: how far the hips went
  toward the other fighter in the second after a jab's or a cross's key (the
  most over the presses), which shows lunging.

-SeedSet 2 plays other random fights (41 to 80, and 9 to 16 for reach and
shake) than -SeedSet 1 (the default, 1 to 40 and 1 to 8): run an AI with
both to see how much the check's own luck moves its numbers. Standing still
and the fixed presses have no luck. Writes one line per AI to -Out
(output\ai_retrain\quick\checks.tsv unless given, appended) and changes
nothing else.

-Set NAME=VALUE (several separated by commas) changes settings for every
read-out, laid over the run's own (`RP_SET`), such as
`ai_joint_stiffness=1.5` for tighter joints; the line's AI name then ends
with the settings in brackets.

.EXAMPLE
.\tools\motion\quick_check.ps1 -Ais output\movement_ai\fixed20\ais, output\movement_ai\hips150k\ais

.EXAMPLE
.\tools\motion\quick_check.ps1 -Ais output\movement_ai\fixed20\ais -Set ai_joint_stiffness=1.5
#>
param(
    [Parameter(Mandatory = $true)][string[]]$Ais,
    [ValidateSet(1, 2)][int]$SeedSet = 1,
    [string]$Out = "",
    [string]$Set = "",
    [switch]$SkipBuild
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repo
if (-not $Out) { $Out = Join-Path $repo "output\ai_retrain\quick\checks.tsv" }
New-Item -ItemType Directory -Force (Split-Path $Out -Parent) | Out-Null

$built = cargo test --release --lib --no-run 2>&1 | Out-String
$match = [regex]::Match($built, "\((target[\\/]release[\\/]deps[\\/]realistic_physics-[0-9a-f]+\.exe)\)")
if (-not $match.Success) { throw "could not find the library's test build:`n$built" }
$tests = Join-Path $repo $match.Groups[1].Value

function Invoke-ReadOut([string]$aisPath, [string]$name, [hashtable]$extra) {
    $env:RP_AIS = $aisPath
    if ($Set) { $env:RP_SET = $Set }
    foreach ($key in $extra.Keys) { Set-Item "env:$key" $extra[$key] }
    try {
        $lines = & $tests $name --ignored --nocapture --exact "simulation::ai_fighters::tests::$name" 2>&1
    } finally {
        Remove-Item env:RP_AIS -ErrorAction SilentlyContinue
        Remove-Item env:RP_SET -ErrorAction SilentlyContinue
        foreach ($key in $extra.Keys) { Remove-Item "env:$key" -ErrorAction SilentlyContinue }
    }
    $lines | ForEach-Object { "$_" }
}

$fightSeeds = if ($SeedSet -eq 1) { (1..40) -join "," } else { (41..80) -join "," }
$shakeSeeds = if ($SeedSet -eq 1) { (1..8) -join "," } else { (9..16) -join "," }
$header = "when`tai`tseeds`tlanded %`tm/s`tfalls`tjab reach`tcross reach`tshake in fights`tshake standing`tjab hips cm`tcross hips cm`tseconds`thead turn rad/s`thead turn a minute`tkg behind the fist"
if (-not (Test-Path $Out)) {
    $header | Set-Content -Encoding utf8 $Out
} else {
    # A table begun before the head turn's columns (2026-12-14) or the weight
    # behind the fist's (2026-12-16): its header gains them; its older rows
    # have none.
    $rows = Get-Content -Encoding utf8 $Out
    if ($rows.Count -gt 0 -and $rows[0] -notmatch "kg behind the fist") {
        $rows[0] = $header
        $rows | Set-Content -Encoding utf8 $Out
    }
}
foreach ($folder in $Ais) {
    $aisPath = (Resolve-Path $folder).Path
    $name = Split-Path (Split-Path $aisPath -Parent) -Leaf
    if ($name -like "minute_*") { $name = "$(Split-Path (Split-Path (Split-Path $aisPath -Parent) -Parent) -Leaf)/$name" }
    # A MuJoCo run's AI is RUN\engine\ais (`export_to_engine.py`): name it by its run.
    if ($name -eq "engine") { $name = Split-Path (Split-Path (Split-Path $aisPath -Parent) -Parent) -Leaf }
    if ($Set) { $name = "$name [$Set]" }
    $started = Get-Date
    $fights = Invoke-ReadOut $aisPath "print_ai_fight_punches" @{ RP_SKIP_HOLDS = "1"; RP_SEEDS = $fightSeeds }
    $shake = Invoke-ReadOut $aisPath "print_punch_reach_and_shake" @{ RP_SEEDS = $shakeSeeds }
    $still = Invoke-ReadOut $aisPath "print_punch_reach_and_shake" @{ RP_NO_KEYS = "1"; RP_SECONDS = "40"; RP_SEEDS = "1" }
    $reaction = Invoke-ReadOut $aisPath "print_ai_reaction" @{}

    $n = @{ landed = "?"; speed = "?"; falls = "?"; jab = "?"; cross = "?"; shake = "?"; still = "?"; jabHips = "?"; crossHips = "?"; turn = "?"; turnMinute = "?"; weight = "?" }
    foreach ($line in $fights) {
        if ($line -match "landed \d+ \((\d+)%\).*landing at ([\d.]+) m/s.*falls (\d+)") { $n.landed = $Matches[1]; $n.speed = $Matches[2]; $n.falls = $Matches[3] }
        # How hard landings on the head turned it, as a knockout measures it:
        # the damage the MuJoCo practice pays for (the user's decision, 2026-12-14).
        if ($line -match "^head turning by landings on the head.*: ([\d.]+) rad/s on average") { $n.turn = $Matches[1] }
        if ($line -match "^head turning by landings on the head.*; ([\d.]+) rad/s of head turning a fighter-minute") { $n.turnMinute = $Matches[1] }
        # The weight behind those fists (`Materials::fist_weight_from_arm`).
        if ($line -match "^head turning by landings on the head.* with ([\d.]+) kg behind them") { $n.weight = $Matches[1] }
    }
    foreach ($line in $shake) {
        if ($line -match "^AI jabs? in \d+ fights: .*furthest reach median ([\d.]+)") { $n.jab = $Matches[1] }
        if ($line -match "^AI cross(es|s)? in \d+ fights: .*furthest reach median ([\d.]+)") { $n.cross = $Matches[2] }
        if ($line -match "wobble of the trunk: .*\(([\d.]+) times\)") { $n.shake = $Matches[1] }
    }
    foreach ($line in $still) {
        if ($line -match "wobble of the trunk: .*\(([\d.]+) times\)") { $n.still = $Matches[1] }
    }
    $move = ""
    foreach ($line in $reaction) {
        if ($line -match "^(jab|cross|step in|step out) \(") { $move = $Matches[1] }
        if ($line -match "hips toward the other at most .*\(cm\): ([\d ]+)$") {
            $most = ($Matches[1].Trim() -split "\s+" | ForEach-Object { [int]$_ } | Measure-Object -Maximum).Maximum
            if ($move -eq "jab") { $n.jabHips = $most }
            if ($move -eq "cross") { $n.crossHips = $most }
        }
    }
    $seconds = [int]((Get-Date) - $started).TotalSeconds
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm')`t$name`t$SeedSet`t$($n.landed)`t$($n.speed)`t$($n.falls)`t$($n.jab)`t$($n.cross)`t$($n.shake)`t$($n.still)`t$($n.jabHips)`t$($n.crossHips)`t$seconds`t$($n.turn)`t$($n.turnMinute)`t$($n.weight)" | Add-Content -Encoding utf8 $Out
    "{0}: punches {1} m/s ({2}% landed), head turned {11} rad/s a landing on it ({13} kg behind the fist) and {12} a fighter-minute, falls {3}; reach jab {4}, cross {5}; shake {6} in fights, {7} standing still; hips forward after a key at most jab {8} cm, cross {9} cm ({10} s)" -f $name, $n.speed, $n.landed, $n.falls, $n.jab, $n.cross, $n.shake, $n.still, $n.jabHips, $n.crossHips, $seconds, $n.turn, $n.turnMinute, $n.weight
}
