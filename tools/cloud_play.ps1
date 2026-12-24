<#
.SYNOPSIS
Plays any sets of runs of strike_scenarios on GitHub's computers, each on a
computer of its own, and brings back what they wrote.

.DESCRIPTION
For trying a change several ways at once, or many more plays than this PC
should: each set plays the last commit (or another) with the options given, free
and bit for bit as this PC plays it, about three minutes after it is asked for
the build, and leaves this PC free (README, "Checks On GitHub's Computers"). An
experiment behind trying("name") is switched on with --try NAME among the
options. The commit must be on GitHub: commit and push the branch first. Only
starts a run on GitHub and writes what it played to -Out; needs gh, signed in.

.PARAMETER Sets
Each set as "NAME: OPTIONS", such as "wild: --wild 24 --seed 5" or
"fights: --side-fights 100".

.PARAMETER Engine
The engine commit to play, by any name git knows here (HEAD).

.PARAMETER Parts
How many computers share out each set (--part K/N), for a long one; the parts
are joined here with strike_scenarios --join (1).

.PARAMETER Show
Prints the end of what each set printed, this many lines (12).

.PARAMETER WorkflowRef
The branch whose cloud-check.yml GitHub runs: the one that holds this
checkout's file, unless given.

.EXAMPLE
.\tools\cloud_play.ps1 -Sets "now: --wild 24", "tried: --wild 24 --try new_way"
The same wild plays on the last commit as it is and with an experiment on.
#>
param(
    [Parameter(Mandatory)][string[]]$Sets,
    [string]$Engine = "HEAD",
    [int]$Parts = 1,
    [int]$Show = 12,
    [string]$WorkflowRef = "",
    [string]$Out = ""
)

$ErrorActionPreference = "Stop"
. "$PSScriptRoot\common.ps1"
. "$PSScriptRoot\cloud_check.ps1"

$repoRoot = Get-RepoRoot
if (-not $Out) {
    $Out = Join-Path $repoRoot "output\cloud_play"
}
$why = Test-CloudReady
if ($why) {
    throw $why
}
$sha = "$(& git -C $repoRoot rev-parse --verify --quiet "$Engine^{commit}")".Trim()
if (-not $sha) {
    throw "git knows no engine commit $Engine here"
}
if (-not (Test-OnGitHub $repoRoot $sha)) {
    throw "the engine's commit $Engine ($($sha.Substring(0, 10))) is not on GitHub: push its branch first"
}

$named = foreach ($set in $Sets) {
    if ($set -notmatch "^\s*([\w-]+)\s*:\s*(\S.*)$") {
        throw "a set is 'NAME: OPTIONS', not '$set'"
    }
    [pscustomobject]@{ Name = $Matches[1]; Options = $Matches[2].Trim() }
}
$jobs = foreach ($set in $named) {
    for ($part = 1; $part -le $Parts; $part++) {
        $share = if ($Parts -gt 1) { "$part/$Parts" } else { "" }
        New-CloudJob "$($set.Name)-$part" "play" $sha @{ sets = "$($set.Name)`t$($set.Options)"; part = $share }
    }
}
$run = Start-CloudRun @($jobs) $WorkflowRef
Write-Host "==> $(@($jobs).Count) jobs on GitHub: $($run.Url)"
Wait-CloudRun $run
Write-Host ("    ended {0:N0} s after it started" -f ((Get-Date) - $run.Started).TotalSeconds)
foreach ($job in @($run.State.Values | Where-Object { $_.conclusion -ne "success" })) {
    Write-Warning "the job $($job.name) ended with $($job.conclusion)"
}
$folder = Join-Path $Out $run.Id
New-Item -ItemType Directory -Force $folder | Out-Null
& gh run download $run.Run --repo $CloudRepo --dir $folder 2>&1 | Out-Host
foreach ($set in $named) {
    $played = @(1..$Parts | ForEach-Object { Join-Path $folder "$($set.Name)-$_\$($set.Name)" } |
            Where-Object { Test-Path -LiteralPath $_ })
    if ($Parts -eq 1) {
        # The set's own folder, straight under the run's.
        if ($played) {
            Move-Item -LiteralPath $played[0] -Destination (Join-Path $folder $set.Name)
            Remove-Item -LiteralPath (Join-Path $folder "$($set.Name)-1")
        }
        $report = Get-ChildItem -LiteralPath (Join-Path $folder $set.Name) -Filter "*report.txt" -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($report) {
            Write-Host "== $($set.Name): $($set.Options)"
            Get-Content -LiteralPath $report.FullName -TotalCount $Show | Write-Host
        }
        continue
    }
    # The parts are joined by the tool built here, whichever commit it is of.
    # It refuses parts that a build that keeps other things of a run wrote, or
    # options it does not know: the commit's own tool joins those.
    $tool = Join-Path $repoRoot "target\release\strike_scenarios.exe"
    $joins = @($played | ForEach-Object { "--join"; $_ })
    if (-not (Test-Path -LiteralPath $tool) -or @($played).Count -lt $Parts) {
        Write-Host "== $($set.Name): $(@($played).Count) of $Parts parts came; join them with strike_scenarios $($set.Options) $($joins -join ' ')"
        continue
    }
    $to = New-Item -ItemType Directory -Force (Join-Path $folder $set.Name)
    Write-Host "== $($set.Name): $($set.Options)"
    $arguments = @((Join-Path $to "strike.csv")) + @($set.Options -split "\s+") + $joins
    $said = & $tool @arguments 2>&1
    if ($LASTEXITCODE -ne 0) {
        $said = & (Get-CommitBinary $sha "$Engine's" "strike_scenarios") @arguments 2>&1
    }
    $said | Select-Object -First $Show | Write-Host
}
Write-Host "==> $folder"
