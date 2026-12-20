<#
.SYNOPSIS
Films the falls of the fighters the AI moves in the random fights its
check-up plays: a short clip of each fall, kind by kind, one film of them
all, and a sheet of the moment each fell.

.DESCRIPTION
Runs print_ai_falls (src/simulation/ai_fighters/tests/falls.rs) on the AI in
-Ais (a run's `ais` folder; the built-in AI if none), which plays the 40
random fights check_one_ai.ps1 counts falls in and writes falls.txt,
falls.csv and gestures.txt into -Out. Then, for up to -PerKind falls of each
kind with no knockout (every one with -All; -Kinds names the kinds), it
replays the fight in the app's capture mode with the fight's key presses
(`--side --gesture`), saving every -Every steps from -Before steps before the
fall to 45 steps after it, checks the world's fingerprint at the end against
the read-out's (so the film shows the very fight the read-out saw), and
turns the frames into a clip at the game's real speed, labelled with the fall
(tools/film.py). It joins the clips, the most common kind first, into
falls.mp4, and lays the moment each fell out in falls.png
(tools/motion/falls_sheet.py). It changes nothing else.

Each clip shows both fighters; its label names the one that fell. The fall
is at -Before steps into the clip (2 s by default), where a fighter counts as
down: its chest leans past 63 degrees or its hips have sunk. -After films
that many steps past the fall (45 by default, 0.75 s; 360 shows getting up),
and the fingerprint is checked only at the default. -GotUp films only falls
the fighter got up from (a second or more down), each until a second after
it stood, the longest first (-Typical: those nearest the middle time
down first). -Only films just the falls named, as SEED:FIGHTER (left or
right) or SEED:FIGHTER:STEP. -Set NAME=VALUE plays
the read-out and the films with a setting changed (`--set`); -SetLater
NAME=VALUE changes it only from step -SetAt on (60 by default, once the
game has handed the fighters to their AIs; `RP_SET_LATER`, and the capture
mode's `--set-at`), such as carry_strength=0, which takes away the push on
the hips that the hand-written get-up has without letting the fighters fall
in the second they first stand, their hips held.

.EXAMPLE
.\tools\motion\film_falls.ps1
.\tools\motion\film_falls.ps1 -Ais output\movement_ai\run\ais -PerKind 4
.\tools\motion\film_falls.ps1 -SkipBuild -SkipReadOut -Kinds "stepping back"
.\tools\motion\film_falls.ps1 -SetLater carry_strength=0 -After 600 -PerKind 2 -Out output\ai_falls\no_carry
#>
param(
    [string]$Ais = "",
    [string]$Out = "",
    [int]$PerKind = 3,
    [string[]]$Kinds = @(),
    [switch]$All,
    [string[]]$Only = @(),
    [int]$Before = 120,
    [int]$After = 45,
    [int]$Every = 2,
    [string[]]$Set = @(),
    [string[]]$SetLater = @(),
    [int]$SetAt = 60,
    [switch]$GotUp,
    [switch]$Typical,
    [switch]$SkipBuild,
    [switch]$SkipReadOut
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repo
# The steps past a fall where the read-out takes the world's fingerprint
# (`AFTER` in falls.rs).
$fingerprintAfter = 45
$aisPath = if ($Ais) { (Resolve-Path $Ais).Path } else { "" }
if (-not $Out) {
    $name = if ($aisPath) { Split-Path (Split-Path $aisPath -Parent) -Leaf } else { "built_in" }
    $Out = Join-Path $repo "output\ai_falls\$name"
}
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path

# Python with Pillow for the films: the launcher's, else the motion tools'
# environment beside the main checkout.
$python = @("py", "-3")
& py -3 -c "import PIL" 2>$null
if ($LASTEXITCODE -ne 0) {
    $venv = Join-Path $repo ".venv_motion\Scripts\python.exe"
    if (-not (Test-Path $venv)) { throw "no Python with Pillow found (py -3, or $venv)" }
    $python = @($venv)
}
function Invoke-Python([string[]]$arguments) {
    if ($python.Count -gt 1) { & $python[0] $python[1] @arguments } else { & $python[0] @arguments }
    if ($LASTEXITCODE -ne 0) { throw "python $($arguments[0]) failed" }
}

if (-not $SkipBuild) {
    cargo build --release --bin realistic_physics 2>&1 | Select-String -Pattern "^error" | ForEach-Object { throw $_ }
}
if (-not $SkipReadOut) {
    $built = cargo test --release --lib --no-run 2>&1 | Out-String
    $match = [regex]::Match($built, "\((target[\\/]release[\\/]deps[\\/]realistic_physics-[0-9a-f]+\.exe)\)")
    if (-not $match.Success) { throw "could not find the library's test build:`n$built" }
    $tests = Join-Path $repo $match.Groups[1].Value
    $env:RP_FALLS = $Out
    if ($aisPath) { $env:RP_AIS = $aisPath }
    if ($Set.Count -gt 0) { $env:RP_SET = $Set -join "," }
    if ($SetLater.Count -gt 0) { $env:RP_SET_LATER = $SetLater -join ","; $env:RP_SET_AT = [string]$SetAt }
    try {
        & $tests print_ai_falls --ignored --nocapture --exact "simulation::ai_fighters::tests::falls::print_ai_falls" 2>&1 |
            Where-Object { $_ -notmatch "^(running|test |$)" -and $_ -notmatch "test result" } |
            Set-Content -Encoding utf8 (Join-Path $Out "falls.txt")
    } finally {
        Remove-Item env:RP_FALLS -ErrorAction SilentlyContinue
        Remove-Item env:RP_AIS -ErrorAction SilentlyContinue
        Remove-Item env:RP_SET -ErrorAction SilentlyContinue
        Remove-Item env:RP_SET_LATER -ErrorAction SilentlyContinue
        Remove-Item env:RP_SET_AT -ErrorAction SilentlyContinue
    }
}
# Only falls whose film ends before their fight does (20 s, 1200 steps), so
# that a film of getting up has the time to show it.
$falls = Import-Csv (Join-Path $Out "falls.csv") | Where-Object { $_.knocked_out -eq "false" -and [int]$_.step + $After -le 1200 }
# -GotUp: only falls the fighter got up from, a second or more down, each
# filmed until a second after it stood.
if ($GotUp) {
    $falls = $falls | Where-Object { $_.up_after -and [double]$_.up_after -ge 1.0 } | Sort-Object { [double]$_.up_after } -Descending
    if ($Typical) {
        # The get-ups nearest the middle time down, rather than the longest.
        $times = $falls | ForEach-Object { [double]$_.up_after } | Sort-Object
        $middle = $times[[int]($times.Count / 2)]
        $falls = $falls | Sort-Object { [Math]::Abs([double]$_.up_after - $middle) }
    }
}
$gestures = @{}
foreach ($line in Get-Content (Join-Path $Out "gestures.txt")) {
    if ($line -match "^seed (\d+): (.+)$") { $gestures[$Matches[1]] = $Matches[2] }
}

# -Only: just these falls, as SEED:FIGHTER or SEED:FIGHTER:STEP.
if ($Only.Count -gt 0) {
    $falls = $falls | Where-Object { $Only -contains "$($_.seed):$($_.fighter)" -or $Only -contains "$($_.seed):$($_.fighter):$($_.step)" }
    $All = $true
}
# The kinds, the most common first, and the falls to film of each.
$groups = $falls | Group-Object kind | Sort-Object Count -Descending
if ($Kinds.Count -gt 0) { $groups = $groups | Where-Object { $Kinds -contains $_.Name } }
$chosen = foreach ($group in $groups) {
    if ($All) { $group.Group } else { $group.Group | Select-Object -First $PerKind }
}

$sets = @("--set", "fighters_by_ai=true")
if ($aisPath) {
    $settings = Join-Path $aisPath "settings.txt"
    if (Test-Path $settings) {
        foreach ($setting in Get-Content $settings) { if ($setting.Trim()) { $sets += @("--set", $setting.Trim()) } }
    }
}
foreach ($setting in $Set) { $sets += @("--set", $setting) }
# Settings given after --set-at apply from that step on, as RP_SET_LATER's do.
if ($SetLater.Count -gt 0) {
    $sets += @("--set-at", [string]$SetAt)
    foreach ($setting in $SetLater) { $sets += @("--set", $setting) }
}
$app = Join-Path $repo "target\release\realistic_physics.exe"
# Each run's clips in a folder of their own, so that nothing is deleted.
$clipsDir = Join-Path $Out ("clips_" + (Get-Date -Format "MMdd_HHmmss"))
New-Item -ItemType Directory -Force $clipsDir | Out-Null
$clips = New-Object System.Collections.Generic.List[string]
$stills = New-Object System.Collections.Generic.List[string]
$report = New-Object System.Collections.Generic.List[string]
$number = 0
foreach ($fall in $chosen) {
    $number++
    $step = [int]$fall.step
    $from = [Math]::Max($Every, $step - $Before)
    $frames = $step + $After
    if ($GotUp) { $frames = $step + [int]([double]$fall.up_after * 60) + 60 }
    $tag = "{0:D2}_seed{1}_{2}_step{3}" -f $number, $fall.seed, $fall.fighter, $step
    $dir = Join-Path $clipsDir $tag
    New-Item -ItemType Directory -Force $dir | Out-Null
    if ($aisPath) { $env:RP_AIS = $aisPath }
    try {
        $printed = & $app --capture (Join-Path $dir "frame.png") --side --view normal --size 1280x720 --no-ui --no-tool --no-label --every $Every --from $from --frames $frames @sets --gesture $gestures[$fall.seed] 2>&1 | Out-String
    } finally {
        Remove-Item env:RP_AIS -ErrorAction SilentlyContinue
    }
    $digest = [regex]::Match($printed, "world digest ([0-9a-f]+) after (\d+) steps")
    $same = $digest.Success -and $fall.digest -and $digest.Groups[1].Value -eq $fall.digest
    $check = if ($After -ne $fingerprintAfter -or $GotUp) { "not checked (-After $After)" } elseif (-not $fall.digest) { "no fingerprint (the fight ended first)" } elseif ($same) { "same fight" } else { "NOT THE SAME FIGHT (film $($digest.Groups[1].Value), read-out $($fall.digest))" }
    $label = "$number. $($fall.kind): seed $($fall.seed), $($fall.fighter) fighter falls $($fall.fell) at $([Math]::Round(($step - $from) / 60.0, 1)) s"
    $clip = Join-Path $clipsDir "$tag.mp4"
    $pattern = Join-Path $dir "frame-*.png"
    Invoke-Python @((Join-Path $repo "tools\film.py"), $clip, $pattern, "--fps", [string](60 / $Every), "--label", $label, "--font", "22")
    $clips.Add($clip)
    # The moment it was first down, or the frame before it.
    $at = $step - ($step % $Every)
    $still = Join-Path $dir ("frame-{0:D4}.png" -f $at)
    if (Test-Path $still) { $stills.Add("$number. $($fall.kind), seed $($fall.seed) $($fall.fighter)=$still") }
    $line = "$number. $($fall.kind), seed $($fall.seed), $($fall.fighter) fighter, step $step ($($fall.seconds) s), fell $($fall.fell): $check"
    $report.Add($line)
    $line
}

# One film, the clips one after another.
$list = Join-Path $clipsDir "list.txt"
$clips | ForEach-Object { "file '$($_ -replace '\\', '/')'" } | Set-Content -Encoding ascii $list
$movie = Join-Path $Out "falls.mp4"
ffmpeg -y -loglevel error -f concat -safe 0 -i $list -c copy $movie
if ($LASTEXITCODE -ne 0) { throw "ffmpeg could not join the clips" }
if ($stills.Count -gt 0) {
    Invoke-Python (@((Join-Path $repo "tools\motion\falls_sheet.py"), (Join-Path $Out "falls.png")) + $stills)
}
$report | Set-Content -Encoding utf8 (Join-Path $Out "films.txt")
"films: $movie (clips in $clipsDir), sheet: $(Join-Path $Out 'falls.png')"
