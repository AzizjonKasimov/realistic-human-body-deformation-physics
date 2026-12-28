<#
.SYNOPSIS
Runs one of the engine's read-outs (its ignored print_* tests), or any other
test of its library, on GitHub's computers, as often as wanted side by side,
each time with other settings.

.DESCRIPTION
For the measurements that would hold this PC for minutes: how a number comes
out on a dozen slightly different bodies, with a setting on and off, or over
hundreds of tries. Each -With is a computer of its own, free and bit for bit
as this PC plays (README, "Checks On GitHub's Computers"): about a minute and a
half to build, then four cores to play on.

The engine commit must be on GitHub: commit and push its branch first. Prints
what each run printed, one after another, and keeps it in -Out. Only starts a
run on GitHub and writes what it printed; needs gh, signed in.

.PARAMETER Test
The read-out, by its name or a part of it, as cargo test takes it.

.PARAMETER With
What each run is given: RP_ settings, NAME=VALUE with spaces between, such as
"RP_SET=gravity=2.8 RP_ONLY=alone". One run a value; one run with
nothing, unless given.

.PARAMETER Engine
The engine's commit, by any name git knows here (HEAD). Several with commas
between play every -With on each of them, side by side: in which version a
fault began. A version from before the read-out needs it added on a branch of
its own.

.PARAMETER WorkflowRef
The branch whose cloud-check.yml GitHub runs: the one that holds this
checkout's file, unless given.

.PARAMETER Quiet
Prints only how each run ended and where its text is.

.EXAMPLE
.\tools\cloud_readout.ps1 print_self_harm -With "RP_ONLY=alone RP_TRIES=96", "RP_ONLY=alone RP_TRIES=96 RP_SET=back_flesh_give=1"
How often a fighter alone hurts itself in 96 tries, on the game's body and with
the flesh round its back as stiff as the rest.

.EXAMPLE
.\tools\cloud_readout.ps1 print_head_impulse -Engine v0.36.0, v0.37.0, HEAD
How a struck head moves in two old versions and on the last commit.
#>
param(
    [Parameter(Mandatory, Position = 0)][string]$Test,
    [string[]]$With = @(""),
    [string[]]$Engine = @("HEAD"),
    [string]$WorkflowRef = "",
    [switch]$Quiet,
    [string]$Out = ""
)

$ErrorActionPreference = "Stop"
. "$PSScriptRoot\common.ps1"
. "$PSScriptRoot\cloud_check.ps1"

$repoRoot = Get-RepoRoot
if (-not $Out) {
    $Out = Join-Path $repoRoot "output\cloud_readout"
}
if ($Test -notmatch '^[\w:]+$') {
    throw "-Test takes a test's name, not '$Test'"
}
foreach ($given in $With) {
    $items = @($given -split "\s+" | Where-Object { $_ })
    foreach ($item in $items) {
        if ($item -cnotmatch '^RP_[A-Z_]+=') {
            throw "-With takes RP_ settings, NAME=VALUE with spaces between, not '$item'"
        }
    }
    # Two runs' settings run together would play as one, by the last of each.
    $twice = @($items | ForEach-Object { ($_ -split "=", 2)[0] } | Group-Object | Where-Object Count -gt 1)
    if ($twice) {
        throw "$($twice[0].Name) stands twice in one run's settings: '$given'. Give each run a value of its own, with commas between"
    }
}
$why = Test-CloudReady
if ($why) {
    throw $why
}
# Every -With on every engine, and what each is called in what is printed.
$called = @{}
$jobs = foreach ($name in $Engine) {
    $sha = Get-CommitOnGitHub $name
    foreach ($given in $With) {
        $job = "readout-{0:00}" -f ($called.Count + 1)
        $settings = if ($given.Trim()) { $given.Trim() } else { "as it is" }
        $called[$job] = if ($Engine.Count -gt 1) { "$name, $settings" } else { $settings }
        New-CloudJob $job "readout" $sha @{ test = $Test; with = $given.Trim() }
    }
}
$run = Start-CloudRun @($jobs) $WorkflowRef
Write-Host "==> $(@($jobs).Count) jobs on GitHub: $($run.Url)"
Wait-CloudRun $run
Write-Host ("    ended {0:N0} s after it started" -f ((Get-Date) - $run.Started).TotalSeconds)
$folder = Join-Path $Out $run.Id
New-Item -ItemType Directory -Force $folder | Out-Null
& gh run download $run.Run --repo $CloudRepo --dir $folder 2>&1 | Out-Host
# One job's upload comes without a folder of its own.
if (Test-Path -LiteralPath (Join-Path $folder "readout.txt")) {
    $only = Join-Path $folder $jobs[0].name
    New-Item -ItemType Directory -Force $only | Out-Null
    Get-ChildItem -LiteralPath $folder -File | Move-Item -Destination $only
}
$failed = 0
foreach ($job in $jobs) {
    $file = Join-Path $folder "$($job.name)\readout.txt"
    $named = $called[$job.name]
    if (-not (Test-Path -LiteralPath $file)) {
        Write-Warning "${named}: GitHub brought nothing back"
        $failed++
        continue
    }
    $ended = Read-CloudExit (Split-Path -Parent $file)
    if ($ended -ne 0) {
        $failed++
    }
    Write-Host "==> ${named}: $(if ($ended -eq 0) { 'ran to its end' } else { 'FAILED' }) ($file)"
    if (-not $Quiet) {
        # What the test printed, without the build's lines.
        $printed = @(Get-Content -LiteralPath $file)
        $from = [Array]::FindIndex([string[]]$printed, [Predicate[string]] { param($line) $line -match '^running \d+ tests?' })
        $printed[([Math]::Max(0, $from))..($printed.Count - 1)] | Out-Host
    }
}
exit $(if ($failed) { 1 } else { 0 })
