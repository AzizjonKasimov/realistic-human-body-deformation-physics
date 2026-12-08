<#
.SYNOPSIS
Checks a training run's one AI as the Fighter AI plan's retrain judges it, in
one command: how soon it answers a key, how often it falls and how its
punches land in random fights, how much it shakes against the recorded
person, and a film of it under fixed presses.

.DESCRIPTION
Builds the library's tests and the app (release) unless -SkipBuild, then runs
three read-outs on the AI in -Ais (a run's `ais` folder; its `settings.txt`
gives the body it learned on, which the read-outs build, `RP_AIS`):

- print_ai_reaction: eight presses of each move between two fighters 0.55
  body heights apart, timed from the key to the first motion (the fist 5 cm
  forward of its guard, or the hips 2 cm), to the punch landing, and to the
  fist back at its guard.
- print_ai_fight_punches: 40 random fights of 20 s, each fighter pressing
  keys about four times a second: punches begun and landed, how fast they
  landed, and falls.
- print_punch_reach_and_shake: fights 1 to 8: how far the punches reach,
  and each joint group's wobble from one thirtieth of a second to the next
  against the recordings'.

With -Film it also films two AI fighters under fixed presses (the app's
capture mode with RP_AIS; -Presses names other presses, as a gesture), and
with -Before FRAMES sets that film below another filmed with the same presses
(tools/motion/compare_films.py, one MP4 at the real speed). It writes
checks.txt, summary.txt, and the film into -Out (output\ai_retrain\<run> by
default) and changes nothing else.

.EXAMPLE
.\tools\motion\check_one_ai.ps1 -Ais output\movement_ai\retrain2\ais -Film -Before output\ai_retrain\film_today -BeforeLabel "Today's AI (released)" -Label "Run 2"
#>
param(
    [Parameter(Mandatory = $true)][string]$Ais,
    [string]$Out = "",
    [switch]$SkipBuild,
    [switch]$Film,
    [string]$Before = "",
    [string]$BeforeLabel = "Before",
    [string]$Label = "This run",
    [string]$Presses = "hammer:-1.6,0.95:wait=60:step=in:wait=40:step=in:wait=40:jab:wait=20:cross:wait=45:jab:wait=10:jab:wait=45:cross:wait=15:jab:wait=50:jab2:wait=30:cross2:wait=50:step=out:wait=35:step=in:wait=35:cross:wait=12:cross:wait=60:jab:wait=20:cross:wait=20:jab:wait=60:wait=60"
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repo
$aisPath = (Resolve-Path $Ais).Path
$run = Split-Path (Split-Path $aisPath -Parent) -Leaf
if (-not $Out) { $Out = Join-Path $repo "output\ai_retrain\$run" }
New-Item -ItemType Directory -Force $Out | Out-Null

if (-not $SkipBuild) {
    cargo build --release --bin realistic_physics 2>&1 | Select-String -Pattern "^error" | ForEach-Object { throw $_ }
}
$built = cargo test --release --lib --no-run 2>&1 | Out-String
$match = [regex]::Match($built, "\((target[\\/]release[\\/]deps[\\/]realistic_physics-[0-9a-f]+\.exe)\)")
if (-not $match.Success) { throw "could not find the library's test build:`n$built" }
$tests = Join-Path $repo $match.Groups[1].Value

function Invoke-ReadOut([string]$name, [hashtable]$extra) {
    $env:RP_AIS = $aisPath
    foreach ($key in $extra.Keys) { Set-Item "env:$key" $extra[$key] }
    try {
        $lines = & $tests $name --ignored --nocapture --exact "simulation::ai_fighters::tests::$name" 2>&1
    } finally {
        Remove-Item env:RP_AIS -ErrorAction SilentlyContinue
        foreach ($key in $extra.Keys) { Remove-Item "env:$key" -ErrorAction SilentlyContinue }
    }
    $lines | Where-Object { $_ -notmatch "^(running|test |$)" -and $_ -notmatch "test result" }
}

$started = Get-Date
$reaction = Invoke-ReadOut "print_ai_reaction" @{}
$fights = Invoke-ReadOut "print_ai_fight_punches" @{}
$shake = Invoke-ReadOut "print_punch_reach_and_shake" @{ RP_SEEDS = "1,2,3,4,5,6,7,8" }
$guard = Invoke-ReadOut "print_ai_guard" @{ RP_SEEDS = "1,2,3,4,5,6,7,8" }
$checks = @("Checks of $aisPath ($(Get-Date -Format 'yyyy-MM-dd HH:mm'))", "", "Key to motion (print_ai_reaction):") + $reaction + @("", "Random fights (print_ai_fight_punches):") + $fights + @("", "Reach and shake (print_punch_reach_and_shake, fights 1-8):") + $shake + @("", "Guard (print_ai_guard, fights 1-8):") + $guard
$checks | Set-Content -Encoding utf8 (Join-Path $Out "checks.txt")

# The few numbers the plan's targets name, a line each.
$summary = New-Object System.Collections.Generic.List[string]
$move = ""
foreach ($line in $reaction) {
    if ($line -match "^(jab|cross|step in|step out) \(") { $move = $Matches[1] }
    if ($line -match "first motion:\s+(\d+) / (\d+) / (\d+) ms") { $summary.Add("$move, key to first motion: middle $($Matches[2]) ms (least $($Matches[1]), most $($Matches[3]))") }
    if ($line -match "first motion:\s+never") { $summary.Add("$move, key to first motion: never moved") }
    if ($line -match "landed:\s+(\d+) / (\d+) / (\d+) ms") { $summary.Add("$move, key to landing: middle $($Matches[2]) ms") }
    if ($line -match "landed:\s+never") { $summary.Add("$move, key to landing: never landed") }
    if ($line -match "arms straightened .*: lead ([\d ]+); rear ([\d ]+);") {
        $lead = ($Matches[1].Trim() -split "\s+" | Measure-Object -Sum).Sum
        $rear = ($Matches[2].Trim() -split "\s+" | Measure-Object -Sum).Sum
        $summary.Add("$move, arms straightened in the second after one key, over 8 presses: lead $lead, rear $rear")
    }
}
foreach ($line in $fights) {
    if ($line -match "landed (\d+) \((\d+)%\).*landing at ([\d.]+) m/s.*falls (\d+) \(([\d.]+) a fighter-minute\)") {
        $summary.Add("random fights: $($Matches[2])% of punches landed, at $($Matches[3]) m/s on average; falls $($Matches[4]), $($Matches[5]) a fighter-minute")
    }
}
foreach ($line in $guard) {
    if ($line -match "^\s+(standing|stepping|punching \(the other hand\)): +([\d.]+) / +([\d.]+) / +(\d+)%") { $summary.Add("hands off their guards, $($Matches[1]): median $($Matches[2]) cm, past 10 cm $($Matches[4])% of the time") }
}
foreach ($line in $shake) {
    if ($line -match "wobble of the (.+): the AI's .* \(([\d.]+) times\)") { $summary.Add("shake of the $($Matches[1]): $($Matches[2]) times the recorded person's") }
    if ($line -match "AI (jab|cross)s? in \d+ fights: .*furthest reach median ([\d.]+)") { $summary.Add("$($Matches[1]) reach: median $($Matches[2]) of the arm") }
}
$summary.Insert(0, "$Label ($run): $([int]((Get-Date) - $started).TotalSeconds) s of checks")
$summary | Set-Content -Encoding utf8 (Join-Path $Out "summary.txt")
$summary

if ($Film) {
    $frames = Join-Path $Out "film"
    if (Test-Path $frames) { Remove-Item -Recurse -Force $frames }
    New-Item -ItemType Directory -Force $frames | Out-Null
    $sets = @("--set", "fighters_by_ai=true")
    $settings = Join-Path $aisPath "settings.txt"
    if (Test-Path $settings) {
        foreach ($setting in Get-Content $settings) { if ($setting.Trim()) { $sets += @("--set", $setting.Trim()) } }
    }
    $env:RP_AIS = $aisPath
    try {
        & (Join-Path $repo "target\release\realistic_physics.exe") --capture (Join-Path $frames "frame.png") --side --view normal --size 1280x720 --no-ui --no-tool --no-label --every 2 @sets --gesture $Presses 2>&1 | Select-Object -Last 1
    } finally {
        Remove-Item env:RP_AIS -ErrorAction SilentlyContinue
    }
    $movie = Join-Path $Out "$run.mp4"
    $rows = @()
    if ($Before) { $rows += @("--row", "$BeforeLabel=$((Resolve-Path $Before).Path)") }
    $rows += @("--row", "$Label=$frames")
    python (Join-Path $repo "tools\motion\compare_films.py") $movie @rows --crop 330,15,820,640 --still (Join-Path $Out "$run.png") --at 3.5 --presses $Presses
}
