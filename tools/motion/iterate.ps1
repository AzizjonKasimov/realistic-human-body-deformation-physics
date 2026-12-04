<#
.SYNOPSIS
One iteration of the movement AI in one command: build, train every move at once, score, export, check the
playground, and with -Install put the new AIs in the game's Moves page.

.DESCRIPTION
1. Builds the training engine and the playground check (`cargo build --release --bin train_env --bin play_check`;
   a second or less when nothing changed).
2. Trains every move at once with `tools\motion\train.py` (XQC, each move its own AI): it scores every move on all
   cores as it goes (`--score-every`, one try from each start moment of each move, nothing changing its move), can
   stop once that score stops rising (`--patience`), writes each move's AI as the engine reads it (`<Out>\ais`),
   and plays them in random playground sessions (`play_check`: falls a minute, the one number for "plays well").
3. With -Install, copies the AIs into `src\trained` and builds the Moves page for the browser
   (`tools\build_moves_web.ps1`, into `target\moves_web`); publishing that page is a separate step.

Everything after `--` (or in -TrainArgs) goes to train.py as it is, for example `--loops --switch-every 1.5`.
`<Out>\summary.txt` says the scores, the check, and where the time went.

.EXAMPLE
.\tools\motion\iterate.ps1 -Out output\movement_ai\run7
.EXAMPLE
.\tools\motion\iterate.ps1 -Out output\movement_ai\run8 -Install -TrainArgs --loops,--switch-every,1.5,--init,output\movement_ai\run7
#>
param(
    [Parameter(Mandatory = $true)][string]$Out,
    [switch]$Install,
    [string[]]$TrainArgs = @()
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/../common.ps1"

$repoRoot = Get-RepoRoot
$common = (git -C $PSScriptRoot rev-parse --path-format=absolute --git-common-dir).Trim()
$python = Join-Path (Split-Path $common -Parent) '.venv_motion\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "No motion environment at ${python}: run tools\motion\setup.ps1 first."
}
$started = Get-Date

Invoke-Cargo -Arguments @("build", "--release", "--bin", "train_env", "--bin", "play_check") -Label "Build the training engine and the playground check"

$outPath = if ([System.IO.Path]::IsPathRooted($Out)) { $Out } else { Join-Path $repoRoot $Out }
Push-Location $repoRoot
try {
    # -I: the standard library's Python only, nothing from the current folder or the user's site.
    & $python -I (Join-Path $repoRoot 'tools\motion\train.py') --out $outPath @TrainArgs
    if ($LASTEXITCODE -ne 0) {
        throw "train.py failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

if ($Install) {
    foreach ($move in @('advance', 'retreat', 'stand', 'jab', 'cross')) {
        $trained = Join-Path $outPath "ais\$move.bin"
        # A run that trained no punches leaves the built-in ones as they are.
        if (Test-Path -LiteralPath $trained) {
            Copy-Item -LiteralPath $trained -Destination (Join-Path $repoRoot "src\trained\$move.bin")
        }
    }
    & (Join-Path $repoRoot 'tools\build_moves_web.ps1')
}

Write-Host ""
Write-Host ("One iteration took {0:N1} minutes; {1}" -f ((Get-Date) - $started).TotalMinutes, (Join-Path $outPath 'summary.txt'))
