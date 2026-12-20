<#
.SYNOPSIS
Plays, or films, a trained movement AI in the Fight game, in one command.

.DESCRIPTION
Builds the Fight game (its own repository, -Fight) natively on an engine tree
(-Engine; this checkout by default) and opens it in AI mode
(realistic_physics_fight.exe --ai-moves), both fighters moved by the AI of a
training run (-Ais: its ais folder, with free.bin and settings.txt). You play
the left fighter: A and D step, J jabs, K crosses. The computer plays the
right one until a friend takes it with the arrow keys (steps), comma (jab)
and full stop (cross). The script returns once the game's window is open.
Run by an AI agent's session, the game opens behind the other windows, and
the fight waits there, still and silent, until you pick it in the taskbar.

With -Film OUT.mp4 it films a round instead, through the game's own
tools\film.ps1 (-SkipBuild -Set fighters_by_ai=true): -Script plays the left
fighter (by default it steps in twice and throws four punches) against the
computer opponent at -Level; -Script "wait=1800" -Level hard films the hard
computer attacking a fighter that does nothing.

How the AI gets in: the game starts with RP_AIS naming the folder, and the
engine moves the fighters by that AI, built on the body it learned on, the
folder's settings.txt (rp::use_ais_from, since 2026-12-17). So the game is
built once for an engine tree, and every AI after that opens in seconds. On
an engine tree from before that fix, or with -BuildIn, the AI is built in
instead, as a release builds it: into a copy of the engine tree under
target\play_ai\engine, the run's free.bin as src\trained\free.bin and its
settings.txt as free_settings.txt; each new AI then rebuilds the engine,
about a minute.

The game is built in a copy of its checkout under target\play_ai\game (its
tracked files and the new ones git does not ignore, uncommitted changes
included), through a cargo --config file that patches the engine's
repository to the engine tree (fight_build.ps1, as fight_check.ps1 builds
it), so neither the game's checkout nor the engine tree changes. The first
build takes a few minutes; later ones rebuild only what changed. Run one at
a time per checkout, since runs share the copy; games opened by earlier runs
can stay open beside a new one while nothing needs rebuilding.

.PARAMETER Ais
A training run's ais folder (free.bin, settings.txt), such as
output\mujoco\runs\muscles_gpu\engine\ais; a run's own folder holding
engine\ais or ais is taken too.

.PARAMETER Engine
The engine tree to build the game on: any checkout or worktree of the
engine, as it is (this checkout by default).

.PARAMETER Fight
The game's checkout (realistic_physics_fight beside the engine's main
checkout by default).

.PARAMETER Film
An MP4 to film a round into instead of playing; its frames go in a folder of
the same name beside it.

.PARAMETER Script
The film's moves for the left fighter, as the game's capture takes them:
wait=N (steps, 60 a second), in1, out1, jab1, cross1 (the game's
src/capture.rs lists them all).

.PARAMETER Level
The computer opponent's level in the film: easy, normal, or hard. The game
opened to play is always normal.

.PARAMETER BuildIn
Build the AI into a copy of the engine, as a release does, even where
RP_AIS would play it.

.EXAMPLE
.\tools\motion\play_ai.ps1 -Ais output\mujoco\runs\muscles_gpu\engine\ais
Opens the game with that run's AI moving both fighters.

.EXAMPLE
.\tools\motion\play_ai.ps1 -Ais output\mujoco\runs\muscles_gpu\engine\ais -Film output\play_ai\muscles_gpu.mp4
Films the left fighter stepping in and punching against the computer.

.EXAMPLE
.\tools\motion\play_ai.ps1 -Ais output\mujoco\runs\muscles_gpu\engine\ais -Film output\play_ai\attacked.mp4 -Script "wait=1800" -Level hard
Films the hard computer attacking a fighter that does nothing, for 30 s.
#>
param(
    [Parameter(Mandatory = $true)][string]$Ais,
    [string]$Engine = "",
    [string]$Fight = "",
    [string]$Film = "",
    [string]$Script = "wait=60:in1:wait=45:in1:wait=45:jab1:wait=45:cross1:wait=60:jab1:wait=30:cross1:wait=60:out1:wait=120",
    [ValidateSet("easy", "normal", "hard")][string]$Level = "normal",
    [int]$Seed = 1,
    [int]$Every = 2,
    [double]$Slow = 1.0,
    [switch]$BuildIn
)

. "$PSScriptRoot\..\common.ps1"
. "$PSScriptRoot\..\fight_build.ps1"

# A settings file's NAME=VALUE lines, line endings and blank lines aside.
function Read-SettingLines([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) {
        return @()
    }
    return @(Get-Content -LiteralPath $Path | ForEach-Object { $_.Trim() } | Where-Object { $_ })
}

# Writes $Bytes to $Path unless it holds them already: cargo goes by files'
# times, so a file written now has what reads it rebuilt, and one left alone
# keeps its time and has nothing rebuilt.
function Set-FileBytes([string]$Path, [byte[]]$Bytes) {
    if ((Test-Path -LiteralPath $Path) -and
        [Linq.Enumerable]::SequenceEqual([byte[]][IO.File]::ReadAllBytes($Path), $Bytes)) {
        return
    }
    New-Item -ItemType Directory -Force (Split-Path -Parent $Path) | Out-Null
    [IO.File]::WriteAllBytes($Path, $Bytes)
}

$clock = [Diagnostics.Stopwatch]::StartNew()
$repoRoot = Get-RepoRoot

# The AI: a run's ais folder, or the run's own folder holding one.
$Ais = (Resolve-Path -LiteralPath $Ais).Path
if (-not (Test-Path -LiteralPath (Join-Path $Ais "free.bin"))) {
    $inside = @("engine\ais", "ais") | ForEach-Object { Join-Path $Ais $_ } |
        Where-Object { Test-Path -LiteralPath (Join-Path $_ "free.bin") } | Select-Object -First 1
    if (-not $inside) {
        throw "$Ais holds no free.bin, nor an engine\ais or ais folder with one: -Ais takes a training run's ais folder."
    }
    $Ais = $inside
}
$Engine = if ($Engine) { (Resolve-Path -LiteralPath $Engine).Path } else { $repoRoot }
$builtInSettings = Join-Path $Engine "src\trained\free_settings.txt"
if (-not (Test-Path -LiteralPath $builtInSettings)) {
    throw "$Engine has no src\trained\free_settings.txt; -Engine takes an engine tree whose game has an AI built in."
}
if (-not $Fight) {
    # Beside the engine's main checkout, whose .git folder its worktrees share.
    $main = Split-Path (& git -C $repoRoot rev-parse --path-format=absolute --git-common-dir).Trim() -Parent
    $Fight = Join-Path (Split-Path $main -Parent) "realistic_physics_fight"
}
$Fight = (Resolve-Path -LiteralPath $Fight).Path
if (-not (Test-Path -LiteralPath (Join-Path $Fight "tools\film.ps1"))) {
    throw "$Fight has no tools\film.ps1; -Fight takes a checkout of the game's repository."
}

# The run's body beside the built-in AI's, and the way in: an engine tree
# from before rp::use_ais_from kept a run's settings.txt would play a chosen
# AI on the built-in AI's body, so there the AI is built in.
$runBody = Read-SettingLines (Join-Path $Ais "settings.txt")
$builtInBody = Read-SettingLines $builtInSettings
$sameBody = ($runBody -join "`n") -ceq ($builtInBody -join "`n")
$keepsBody = Select-String -LiteralPath (Join-Path $Engine "src\simulation\ai_fighters.rs") -SimpleMatch "fn run_body(" -Quiet
$buildIn = $BuildIn -or -not $keepsBody
Write-Host "AI:     $Ais"
if ($sameBody) {
    Write-Host "Body:   as the built-in AI's (its settings.txt, line endings aside)"
} else {
    Write-Host "Body:   $(if ($runBody) { $runBody -join ', ' } else { 'no settings.txt' }), where the built-in AI's is $($builtInBody -join ', ')"
}
Write-Host "Engine: $Engine ($(Get-CheckoutLabel $Engine))"
Write-Host "Game:   $Fight ($(Get-CheckoutLabel $Fight))"
if ($buildIn) {
    $why = if ($BuildIn) { "-BuildIn" } else { "this engine tree is from before RP_AIS gave a run's AI its own body" }
    Write-Host "Way in: built into a copy of the engine ($why)"
} else {
    Write-Host "Way in: RP_AIS, the AI read as the game starts"
}

$work = Join-Path $repoRoot "target\play_ai"
$buildOn = $Engine
if ($buildIn) {
    $engineCopy = Join-Path $work "engine"
    Write-Host ""
    Write-Host "==> Copy the engine to $engineCopy, with the AI built in"
    Sync-CheckoutCopy $Engine $engineCopy -Except "src/trained/free.bin", "src/trained/free_settings.txt"
    Set-FileBytes (Join-Path $engineCopy "src\trained\free.bin") ([IO.File]::ReadAllBytes((Join-Path $Ais "free.bin")))
    $settings = if ($sameBody) {
        [IO.File]::ReadAllBytes($builtInSettings)
    } else {
        [Text.Encoding]::UTF8.GetBytes((($runBody | ForEach-Object { "$_`n" }) -join ""))
    }
    Set-FileBytes (Join-Path $engineCopy "src\trained\free_settings.txt") $settings
    $buildOn = $engineCopy
}

$gameCopy = Join-Path $work "game"
$patch = Join-Path $work "patch.toml"
$exe = Join-Path $gameCopy "target\release\realistic_physics_fight.exe"
Write-Host ""
Write-Host "==> Copy the game to $gameCopy"
Sync-CheckoutCopy $Fight $gameCopy -Keep "target"
Write-EnginePatch $gameCopy $buildOn $patch
Initialize-GameBuild $gameCopy $patch $buildOn "the game"
Write-Host ""
Write-Host "==> Build the game (release)"
$cargo = Get-CargoPath
Push-Location $gameCopy
try {
    & $cargo build --release --config $patch 2>&1 | ForEach-Object { "$_" } | Out-Host
    $exit = $LASTEXITCODE
} finally {
    Pop-Location
}
if ($exit -ne 0) {
    $open = @(Get-Process realistic_physics_fight -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe })
    $hint = if ($open) { " The game from an earlier run is still open (process $($open.Id -join ', ')), and Windows keeps its program from being replaced: close it and run this again." } else { "" }
    throw "Building the game failed with exit code $exit.$hint"
}

# RP_AIS as the way in needs it, put back afterwards.
$savedAis = $env:RP_AIS
if ($buildIn) {
    Remove-Item env:RP_AIS -ErrorAction SilentlyContinue
} else {
    $env:RP_AIS = $Ais
}
try {
    if ($Film) {
        $filmPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Film)
        New-Item -ItemType Directory -Force (Split-Path -Parent $filmPath) | Out-Null
        Write-Host ""
        Write-Host "==> Film a round: $Script, against the $Level computer"
        & (Join-Path $gameCopy "tools\film.ps1") -Out $filmPath -Script $Script -Level $Level -Seed $Seed -Every $Every -Slow $Slow -Set "fighters_by_ai=true" -SkipBuild
    } else {
        # Each game's printout in a file of its own, which it holds while open.
        $logs = Join-Path $work "logs"
        New-Item -ItemType Directory -Force $logs | Out-Null
        Get-ChildItem -LiteralPath $logs -File | Remove-Item -ErrorAction SilentlyContinue
        $stamp = (Get-Date).ToString("yyyyMMdd-HHmmss")
        $errors = Join-Path $logs "game-$stamp.err.txt"
        $game = Start-Process -FilePath $exe -ArgumentList "--ai-moves" -WorkingDirectory $gameCopy -PassThru `
            -RedirectStandardOutput (Join-Path $logs "game-$stamp.out.txt") -RedirectStandardError $errors
        # A game that cannot play the AI (one whose inputs the engine refuses,
        # a setting it does not know) stops within moments of the fight starting.
        if ($game.WaitForExit(6000)) {
            throw "The game stopped at once, exit code $($game.ExitCode): $(Get-Content -LiteralPath $errors -Raw)"
        }
        Write-Host ""
        $where = if ($env:AI_AGENT -or $env:CLAUDECODE -or $env:CODEX_THREAD_ID) {
            "The game is open behind the other windows (process $($game.Id)): pick it in the taskbar, and the fight starts."
        } else {
            "The game is open (process $($game.Id))."
        }
        Write-Host "$where You play the left fighter: A and D step, J jabs, K crosses. The computer plays the right one until a friend takes it: the arrow keys step, comma jabs, full stop crosses."
    }
} finally {
    if ($null -eq $savedAis) {
        Remove-Item env:RP_AIS -ErrorAction SilentlyContinue
    } else {
        $env:RP_AIS = $savedAis
    }
}
Write-Host ("Done in {0:N0} s." -f $clock.Elapsed.TotalSeconds)
