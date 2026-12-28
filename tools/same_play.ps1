<#
.SYNOPSIS
Says in about a minute whether a change alters any play, to the last digit: it
plays the same plays on the working tree as a commit (origin/main unless given)
played, and names those that come out otherwise.

.DESCRIPTION
For a change that must not alter play at all: code taken out, renamed, or made
faster. compare.ps1 and merge_check.ps1 tell how often blows and fights end in an
injury and take minutes to hours; they cannot say "the same".

The plays are every scenario, eleven hard blows that bring about what the others
never do, 300 random blows with all four tools, and 12 random fights
(strike_scenarios --fingerprints): of each, how everything stood and moved on every
step is kept in a few letters. The working tree plays them again from that list,
each only as far as it comes out the same, so a change that alters much says so
within seconds.

The commit's list is kept by the code that played it, where the other checks keep
their results (README, "Results Kept Between Checks"), so only the first run
against a commit has to build it. A working tree that plays the same leaves its
own list there too, for the next change to be set beside. Reports go to
output\same_play.

With -Settings it asks another question: which of the engine's settings (Materials)
still do anything. Each is changed by itself, a flag turned over and a number
raised by a third, then taken to nought and ten times as high, and the hard blows
are played until one comes out otherwise. What it names is read by nothing in play
any more, or is for something that none of those plays brings about. It takes a
minute and a half.

It exits 1 when a play comes out otherwise or a setting has another value than the
commit's, and with -Settings when a setting changes no play that is not known to.

.PARAMETER Ref
The commit to play as. One from before this check has it laid on top for the
build, as git cherry-pick would.

.PARAMETER Only
Only these plays, by the names the report gives them ("blow 17,fight 3"), as when
a fault was put right; with -Settings, only these settings.

.PARAMETER Set
Settings the working tree is played with, NAME=VALUE with commas between, the
commit without: whether a setting alters play.

.PARAMETER Try
Experiments switched on in the working tree alone (trying("name") in the code):
whether the new way plays as the old.

.EXAMPLE
.\tools\same_play.ps1
The working tree against origin/main.

.EXAMPLE
.\tools\same_play.ps1 -Ref HEAD
Only what is not committed yet: after every cut of a long clearing out.

.EXAMPLE
.\tools\same_play.ps1 -Settings
Which settings change no play.
#>
param(
    [string]$Ref = "origin/main",
    # Comma separated, as a script run with pwsh -File takes a list.
    [string]$Only = "",
    [string]$Set = "",
    [string]$Try = "",
    [switch]$Settings,
    [string]$Out = ""
)

. "$PSScriptRoot\common.ps1"

$repoRoot = Get-RepoRoot
if (-not $Out) {
    $Out = Join-Path $repoRoot "output\same_play"
}
$inForce = @(Get-ChildItem env: | Where-Object { $_.Name -like "RP_*" -and $_.Name -ne "RP_THREADS" })
if ($inForce) {
    throw "$($inForce.Name -join ', ') would change what both sides play. Take it out of the environment; -Set and -Try change the working tree's side alone."
}
New-Item -ItemType Directory -Force $Out | Out-Null

# The commit that brought this check in, and the file it came with.
$printsSource = "src/bin/strike_scenarios/fingerprints.rs"

# The commit whose scenario tool plays as $Sha does: $Sha itself, or for one from
# before this check a commit made of it with the check laid on top. The check only
# reads what is played, so the two play alike.
function Get-PlayingCommit([string]$Sha) {
    & git -C $repoRoot cat-file -e "${Sha}:$printsSource" 2>$null
    if ($LASTEXITCODE -eq 0) {
        return $Sha
    }
    $check = "$(& git -C $repoRoot log -1 --diff-filter=A --format=%H HEAD -- $printsSource)".Trim()
    if (-not $check) {
        throw "$Ref has no strike_scenarios --fingerprints, and no commit here brings it: commit $printsSource first."
    }
    $tree = @(& git -C $repoRoot merge-tree --write-tree --merge-base="$check^" $Sha $check)
    if ($LASTEXITCODE -ne 0) {
        throw "$Ref is from before this check, which does not fit on top of it: compare with a later commit."
    }
    # The same names and dates give the same commit again, whose program is kept.
    $before = @{}
    foreach ($who in "AUTHOR", "COMMITTER") {
        foreach ($what in @{ NAME = "same_play"; EMAIL = "same_play"; DATE = "2000-01-01T00:00:00Z" }.GetEnumerator()) {
            $name = "GIT_${who}_$($what.Key)"
            $before[$name] = [Environment]::GetEnvironmentVariable($name)
            [Environment]::SetEnvironmentVariable($name, $what.Value)
        }
    }
    try {
        $commit = "$(& git -C $repoRoot commit-tree "$($tree[0])" -p $Sha -m "$Sha with same_play.ps1's check on top")".Trim()
    } finally {
        foreach ($name in $before.Keys) {
            [Environment]::SetEnvironmentVariable($name, $before[$name])
        }
    }
    if (-not $commit) {
        throw "git commit-tree failed for $Ref"
    }
    return $commit
}

# Runs the working tree's scenario tool, its files going to $To and its words
# shown as they come, and returns how it exited.
function Invoke-Tool([string]$To, [string[]]$Arguments) {
    & (Join-Path $repoRoot "target\quick\strike_scenarios.exe") (Join-Path $To "strike_scenarios.csv") @Arguments 2>&1 |
        ForEach-Object { Write-Host "$_" }
    return $LASTEXITCODE
}

# A build in a fraction of the time of a release build, which plays the same
# (Cargo.toml, [profile.quick]).
Invoke-Cargo -Arguments @("build", "--profile", "quick", "--bin", "strike_scenarios") -Label "Build the working tree's scenario tool"
$currentKey = Get-EngineKey
$onlyThese = @(if ($Only) { "--only"; $Only })

if ($Settings) {
    Write-Host ""
    if ($Only) {
        exit (Invoke-Tool $Out (@("--each-setting") + $onlyThese))
    }
    $each = Join-Path $Out "settings"
    $how = Get-Results $currentKey "each-setting" $each {
        # 1 when it names one: a result like any other.
        if ((Invoke-Tool $each @("--each-setting")) -gt 1) {
            throw "strike_scenarios --each-setting failed"
        }
    } -WorkingTree
    $report = @(Get-Content -LiteralPath (Join-Path $each "each_setting_report.txt"))
    if ($how -eq "kept") {
        # As it was shown when it was played, without the long list at its end.
        foreach ($line in $report) {
            if ($line -match "^\d+ show only when pushed far") {
                break
            }
            Write-Host $line
        }
    }
    # Its case tells it from those that "are known to change no play".
    exit $(if ($report -cmatch "change NO PLAY") { 1 } else { 0 })
}

$sha = Resolve-Commit $Ref
$short = $sha.Substring(0, 10)
$baseKey = Get-EngineKey $sha
$base = Join-Path $Out "base"
$null = Get-Results $baseKey "fingerprints" $base {
    $tool = Get-CommitBinary (Get-PlayingCommit $sha) "$Ref ($short)" "strike_scenarios"
    Invoke-Checked -Label "The plays' fingerprints ($Ref, $short)" -Command {
        & $tool (Join-Path $base "strike_scenarios.csv") --fingerprints
    }
}

Write-Host ""
Write-Host "==> The working tree beside $Ref ($short)"
if ($currentKey -eq $baseKey) {
    Write-Host "Its engine code is the commit's, file for file: this shows only that the plays repeat."
}
$ownList = Join-Path $Out "fingerprints.txt"
if (Test-Path -LiteralPath $ownList) {
    Remove-Item -LiteralPath $ownList
}
$changed = @(if ($Set) { "--set"; $Set }) + @(if ($Try) { "--try"; $Try })
$exit = Invoke-Tool $Out (@("--against", (Join-Path $base "fingerprints.txt")) + $onlyThese + $changed)

# The working tree's own list is the commit's when every play came out the same:
# kept for its code, it spares the next change that is set beside it the playing.
if ((Test-Path -LiteralPath $ownList) -and -not $changed -and $currentKey -ne $baseKey -and (Get-EngineKey) -eq $currentKey) {
    $own = Join-Path $Out "own"
    if (Test-Path -LiteralPath $own) {
        Remove-Item -LiteralPath $own -Recurse -Force
    }
    New-Item -ItemType Directory -Force $own | Out-Null
    Copy-Item -LiteralPath $ownList -Destination $own
    "the same as $sha, on $(Get-Date -Format 'yyyy-MM-dd HH:mm') in $repoRoot" | Set-Content -LiteralPath (Join-Path $own "done.txt")
    Save-Results $own (Join-Path (Get-ResultsCache $currentKey) "fingerprints")
}
exit $exit
