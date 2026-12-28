<#
.SYNOPSIS
Measures the fighter's skeleton anew from today's body and puts it into the
engine's own skeleton solver (src\skeleton), after any change to the fighters'
body: its shape, flesh, bones, joints or muscles.

.DESCRIPTION
The skeleton solved whole (src\simulation\one_skeleton.rs) moves bones that
weigh what src\trained\skeleton.txt says, while their flesh is the engine's: an
older body's file has it move a head that is lighter than the one on screen
(2026-12-25: measured before the boxers had faces, its head turned 7% too
easily, and more of them were knocked down). In turn:

  1  writes the body as the game builds it (print_skeleton);
  2  makes the MuJoCo copy of it (build_model.py), the one its AI's next
     practice should use as well;
  3  has the real MuJoCo compile that and play moments of it
     (export_skeleton.py), into src\trained\skeleton.txt and
     src\skeleton\moments.bin;
  4  does all that again: the flesh is weighed as it lies at rest on the skeleton in
     src\trained\skeleton.txt, the first time the one of the body before;
  5  tests that the engine's solver moves it as MuJoCo does
     (steps_as_mujoco_does) and that it weighs what the engine moves
     (the_skeleton_weighs_what_the_engine_moves).

Changes those two files and -Out, nothing else. About two minutes, most of it for
building the engine's tests anew with each file.

.PARAMETER Out
Where the copy goes: skeleton.json, fighter.xml, pair.xml and the rest.

.EXAMPLE
.\tools\motion\mujoco\refresh_skeleton.ps1
#>
param([string]$Out = "output\body_now")

$ErrorActionPreference = "Stop"
. "$PSScriptRoot\..\..\common.ps1"

$repoRoot = Get-RepoRoot
$python = @($repoRoot, (Get-MainCheckout)) | ForEach-Object { Join-Path $_ ".venv_mujoco\Scripts\python.exe" } |
    Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $python) {
    throw "no .venv_mujoco here or in the main checkout (README, MuJoCo as a practice gym)"
}
$Out = [IO.Path]::GetFullPath((Join-Path $repoRoot $Out))
New-Item -ItemType Directory -Force $Out | Out-Null
$cargo = Get-CargoPath

$saved = @{ RP_SET = $env:RP_SET; RP_SKELETON = $env:RP_SKELETON }
Push-Location $repoRoot
try {
    foreach ($weighed in "first on the skeleton before", "then on its own") {
        $env:RP_SET = $null
        $env:RP_SKELETON = Join-Path $Out "skeleton.json"
        Invoke-Checked -Label "The body as the game builds it, $weighed" -Command {
            & $cargo test --profile quick --lib print_skeleton -- --ignored --nocapture
        }
        $env:RP_SET = $saved.RP_SET
        $env:RP_SKELETON = $saved.RP_SKELETON
        Invoke-Checked -Label "Its copy in MuJoCo" -Command {
            & $python -I tools\motion\mujoco\build_model.py --skeleton (Join-Path $Out "skeleton.json") --out $Out
        }
        Invoke-Checked -Label "MuJoCo compiles and plays it" -Command {
            & $python -I tools\motion\mujoco\export_skeleton.py --pair (Join-Path $Out "pair.xml") --out $Out --keep src\skeleton\moments.bin
        }
        Copy-Item -LiteralPath (Join-Path $Out "skeleton.txt") -Destination src\trained\skeleton.txt
    }
    # The ways its fighters lie on the floor as a try of practice begins, of the body
    # before (lying.py): made anew by the next practice that needs them.
    Remove-Item -LiteralPath (Join-Path $Out "lying.npz") -ErrorAction Ignore
    Invoke-Checked -Label "The engine's solver against it" -Command {
        & $cargo test --profile quick --lib -- steps_as_mujoco_does the_skeleton_weighs_what_the_engine_moves
    }
} finally {
    $env:RP_SET = $saved.RP_SET
    $env:RP_SKELETON = $saved.RP_SKELETON
    Pop-Location
}
& git -C $repoRoot diff --stat -- src/trained/skeleton.txt src/skeleton/moments.bin | Out-Host
