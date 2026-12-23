<#
.SYNOPSIS
Runs the engine's tests, the game's tests on that engine, and the check that a
fist is seen to touch, on GitHub's computers, and prints only what failed.

.DESCRIPTION
For the time between a change and its merge check: the tests alone, in about
four minutes, with nothing run on this PC (README, "Checks On GitHub's
Computers"). merge_check.ps1 -Cloud runs these too, with everything else a
release needs, some of it on this PC.

The engine's commit, and the game's, must be on GitHub: commit and push their
branches first. Only starts a run on GitHub and writes what it printed; needs
gh, signed in. Exits 1 when a test failed.

.PARAMETER Engine
The engine's commit, by any name git knows here (HEAD).

.PARAMETER Game
The game's checkout, whose commit's tests are run on that engine; without it
the engine's alone.

.PARAMETER Landings
Plays print_landings_seen too (landings_seen.ps1).

.PARAMETER WorkflowRef
The branch whose cloud-check.yml GitHub runs: the one that holds this
checkout's file, unless given.

.EXAMPLE
.\tools\cloud_tests.ps1 -Game E:\PersonalProjects\realistic_physics_fight -Landings
#>
param(
    [string]$Engine = "HEAD",
    [string]$Game = "",
    [switch]$Landings,
    [string]$WorkflowRef = "",
    [string]$Out = ""
)

$ErrorActionPreference = "Stop"
. "$PSScriptRoot\common.ps1"
. "$PSScriptRoot\cloud_check.ps1"
. "$PSScriptRoot\landings_seen.ps1"

if (-not $Out) {
    $Out = Join-Path (Get-RepoRoot) "output\cloud_tests"
}
$why = Test-CloudReady
if ($why) {
    throw $why
}
$sha = Get-CommitOnGitHub $Engine
$jobs = @(New-CloudJob "tests" "tests" $sha)
if ($Game) {
    $gameSha = Get-CloudGameCommit $Game
    if (-not $gameSha) {
        throw "the game's checkout $Game holds changes, or a commit that is not on GitHub: commit and push its branch first"
    }
    $jobs += New-CloudJob "gametests" "gametests" $sha @{ game = $gameSha }
}
if ($Landings) {
    $jobs += New-CloudJob "landings" "landings" $sha
}

$run = Start-CloudRun $jobs $WorkflowRef
Write-Host "==> $($jobs.Count) jobs on GitHub: $($run.Url)"
$folder = Join-Path $Out $run.Id
$failed = 0
foreach ($job in $jobs) {
    $to = Join-Path $folder $job.name
    if (-not (Receive-CloudJob $run $job.name $to)) {
        Write-Warning "$($job.name): GitHub brought nothing back"
        $failed++
        continue
    }
    if ($job.kind -eq "landings") {
        $seen = Read-LandingsSeen (Join-Path $to "landings.txt")
        Write-Host "==> landings: $(if ($seen.Wrong) { 'FAILED' } else { 'passed' })"
        @($seen.Wrong) + @($seen.Counts) | Where-Object { $_ } | ForEach-Object { Write-Host "    $_" }
        $failed += [int][bool]$seen.Wrong
        continue
    }
    $file = Join-Path $to "tests.txt"
    $printed = @(Get-Content -LiteralPath $file)
    $passed = (Read-CloudExit $to) -eq 0
    Write-Host "==> $($job.name): $(if ($passed) { 'passed' } else { 'FAILED' }) ($file)"
    $printed -match '^test result: .*[1-9]\d* (passed|failed)' | ForEach-Object { Write-Host "    $_" }
    if ($passed) {
        continue
    }
    $failed++
    # What each failing test printed, then their names: cargo lists both under
    # "failures:", up to the program's result.
    $telling = $false
    $told = @(foreach ($line in $printed) {
            if ($line -eq "failures:") { $telling = $true }
            if ($line -like "test result: *") { $telling = $false }
            if ($telling -and $line -and $line -notlike "note: *") { "    $line" }
        })
    # None: it did not build.
    if (-not $told) {
        $told = @($printed | Select-Object -Last 30)
    }
    $told | Out-Host
}
exit $(if ($failed) { 1 } else { 0 })
