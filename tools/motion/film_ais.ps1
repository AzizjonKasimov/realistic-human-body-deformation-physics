<#
.SYNOPSIS
Films several trained AIs with the same presses, stacked one above the other
in one MP4 at the real speed, to compare AIs by eye.

.DESCRIPTION
For each of -Row's "LABEL=AIS" (AIS a run's `ais` folder, whose
`settings.txt` gives the body it learned on), films two fighters moved by
that AI under -Presses (a gesture; by default standing and single steps out
and in, the MuJoCo practice gym's test, `tools\motion\mujoco\`), in the app's
capture mode, then stacks the films with compare_films.py, the first row on
top, each key shown over the fighter it was pressed for. Writes each row's
frames into a folder beside -Out, -Out itself, and a still at -At seconds
(-Out with .png), and changes nothing else. -Crop is the part of the
1280x720 frame kept (X,Y,W,H; the whole world by default, since the steps
carry a fighter far across it); -Scale shrinks each row (0.5 for four rows
on a phone). Needs the app built (`cargo build
--release`) and ffmpeg on the PATH. film_settings.ps1 films one AI under
several settings instead.

.EXAMPLE
.\tools\motion\film_ais.ps1 -Out output\mujoco\stand_step.mp4 -Row "Best AI so far=output\movement_ai\fixed20\ais", "MuJoCo AI=output\mujoco\runs\ppo20\engine\ais"
#>
param(
    [Parameter(Mandatory = $true)][string]$Out,
    [Parameter(Mandatory = $true)][string[]]$Row,
    [string]$Presses = "hammer:-1.6,0.95:wait=120:step=out:wait=90:step=in:wait=90:step=out:wait=90:step=in:wait=90:step=out:wait=40:step=out:wait=90:step=in:wait=40:step=in:wait=120",
    [double]$At = 2.0,
    [string]$Crop = "0,40,1280,620",
    [double]$Scale = 1.0
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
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

$stem = [System.IO.Path]::GetFileNameWithoutExtension($Out)
$rows = @()
$index = 0
foreach ($spec in $Row) {
    $index += 1
    $label, $ais = $spec.Split("=", 2)
    $aisPath = (Resolve-Path $ais).Path
    $sets = @("--set", "fighters_by_ai=true")
    $settingsFile = Join-Path $aisPath "settings.txt"
    if (Test-Path $settingsFile) {
        foreach ($setting in Get-Content $settingsFile) { if ($setting.Trim()) { $sets += @("--set", $setting.Trim()) } }
    }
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
& $python (Join-Path $repo "tools\motion\compare_films.py") $Out @rows --crop $Crop --scale $Scale --still $still --at $At --presses $Presses
