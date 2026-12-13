<#
.SYNOPSIS
Films one trained AI under several settings with the same presses, stacked one
above the other in one MP4 at the real speed, to see by eye what a setting
changes.

.DESCRIPTION
For each of -Row's "LABEL=SETTINGS" (given as one list, commas between
them; each split at its first `=`; SETTINGS as
NAME=VALUE, several separated by commas, or nothing for the run's own), films
two fighters moved by the AI in -Ais (a run's `ais` folder, whose
`settings.txt` gives the body it learned on) under -Presses (a gesture;
check_one_ai.ps1's fixed presses unless given), in the app's capture mode,
then stacks the films with compare_films.py, the first row on top, each key
shown over the fighter it was pressed for. Writes each row's frames into a
folder beside -Out, -Out itself, and a still at -At seconds (-Out with .png),
and changes nothing else. Needs the app built (`cargo build --release`) and
ffmpeg on the PATH.

.EXAMPLE
.\tools\motion\film_settings.ps1 -Ais output\movement_ai\fixed20\ais -Out output\ai_retrain\stiffness\film.mp4 -Row "Today=", "Tighter (1.5x)=ai_joint_stiffness=1.5"
#>
param(
    [Parameter(Mandatory = $true)][string]$Ais,
    [Parameter(Mandatory = $true)][string]$Out,
    [Parameter(Mandatory = $true)][string[]]$Row,
    [string]$Presses = "hammer:-1.6,0.95:wait=60:step=in:wait=40:step=in:wait=40:jab:wait=20:cross:wait=45:jab:wait=10:jab:wait=45:cross:wait=15:jab:wait=50:jab2:wait=30:cross2:wait=50:step=out:wait=35:step=in:wait=35:cross:wait=12:cross:wait=60:jab:wait=20:cross:wait=20:jab:wait=60:wait=60",
    [double]$At = 3.5
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$aisPath = (Resolve-Path $Ais).Path
$app = Join-Path $repo "target\release\realistic_physics.exe"
if (-not (Test-Path $app)) { throw "build the app first: cargo build --release" }
$Out = [System.IO.Path]::GetFullPath($Out)
$folder = Split-Path $Out -Parent
New-Item -ItemType Directory -Force $folder | Out-Null

# The motion tools' Python (Pillow for compare_films.py): this checkout's
# .venv_motion, or the main checkout's for a worktree, else the PATH's.
$main = Split-Path (git -C $repo rev-parse --path-format=absolute --git-common-dir).Trim() -Parent
$python = @((Join-Path $repo ".venv_motion\Scripts\python.exe"), (Join-Path $main ".venv_motion\Scripts\python.exe")) |
    Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $python) { $python = "python" }

$own = @("--set", "fighters_by_ai=true")
$settingsFile = Join-Path $aisPath "settings.txt"
if (Test-Path $settingsFile) {
    foreach ($setting in Get-Content $settingsFile) { if ($setting.Trim()) { $own += @("--set", $setting.Trim()) } }
}
$stem = [System.IO.Path]::GetFileNameWithoutExtension($Out)
$rows = @()
$index = 0
foreach ($spec in $Row) {
    $index += 1
    $label, $changes = $spec.Split("=", 2)
    $sets = $own
    if ($changes) { foreach ($change in $changes.Split(",")) { if ($change.Trim()) { $sets += @("--set", $change.Trim()) } } }
    $frames = Join-Path $folder "$stem-frames-$index"
    if (Test-Path $frames) { Remove-Item -Recurse -Force $frames }
    New-Item -ItemType Directory -Force $frames | Out-Null
    $env:RP_AIS = $aisPath
    try {
        & $app --capture (Join-Path $frames "frame.png") --side --view normal --size 1280x720 --no-ui --no-tool --no-label --every 2 @sets --gesture $Presses 2>&1 | Select-Object -Last 1
    } finally {
        Remove-Item env:RP_AIS -ErrorAction SilentlyContinue
    }
    $rows += @("--row", "$label=$frames")
}
$still = Join-Path $folder "$stem.png"
& $python (Join-Path $repo "tools\motion\compare_films.py") $Out @rows --crop 330,15,820,640 --still $still --at $At --presses $Presses
