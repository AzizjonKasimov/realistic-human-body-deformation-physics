<#
.SYNOPSIS
Plays many of the Fight game's bouts on GitHub's computers, on two engine
commits or with a setting on and off, and sets the two sides side by side.

.DESCRIPTION
For what a release check's 63 bouts are too few to tell: whether a change made
the fights end sooner or land fewer punches or only chance did (18 fights of
63 ended early without a fix and 10 with it, 2026-12-22), and what shows once
in a hundred bouts, such as a bone through whole skin. Each side's bouts, two
seeds of one level at a time, play on a computer of their own, free and bit
for bit as this PC plays them (README, "Checks On GitHub's Computers"), and
leave this PC free: six more seeds on both sides, 252 one-minute bouts, took
about 10 minutes.

Both engine commits, and the game's, must be on GitHub: commit and push the
engine's branch first. Prints each side's punches, how many of each scripted
player's landed hard enough to count, winners, early ends, falls, and bone
shown (each with its bout and second, to replay here with RP_LEVEL,
RP_PLAYER and RP_SEED), with how often chance alone would part the two that
far (tools\bouts_sum.py). Only starts a run on GitHub and writes what it played
to -Out; needs gh, signed in, and Python (py -3).

.PARAMETER Engine
The first side's engine commit, by any name git knows here (HEAD).

.PARAMETER Set
The engine's settings on the first side, NAME=VALUE with commas between. A
game before v0.14 lays the AI's own settings over them: set those apart by
commit instead, or name a later game.

.PARAMETER AgainstEngine
The second side's engine commit (the first side's).

.PARAMETER AgainstSet
The second side's settings. Without this and -AgainstEngine, one side plays.

.PARAMETER Seeds
Which seeds to play, such as 4-9 or 4,7,12. A release check plays 1 to 3.

.PARAMETER Game
The game's commit, branch or tag on its GitHub repository (the tag
web\fight.version names, the live one).

.PARAMETER Round
Seconds a bout lasts.

.PARAMETER Levels
The opponent's levels to play (easy, normal, hard).

.PARAMETER Players
The scripted players to play against (all). With some named, each plays all the
seeds of a level on a computer of its own.

.PARAMETER Style
Which of the game's opponents is fought (each in its turn): opponent is the
plain one, which the game's tests play.

.PARAMETER WorkflowRef
The branch whose cloud-check.yml GitHub runs: the one that holds this
checkout's file, unless given.

.EXAMPLE
.\tools\cloud_bouts.ps1 -AgainstEngine origin/main -Seeds 4-12
The last commit against what is live, on nine more seeds.

.EXAMPLE
.\tools\cloud_bouts.ps1 -AgainstSet muscle_rise=0.05
The last commit as it is against the same commit with muscles that build their
pull up more slowly.

.EXAMPLE
.\tools\cloud_bouts.ps1 -AgainstEngine origin/main -Levels easy, hard -Players idle, jabber -Style opponent -Round 15 -Seeds 1-48
How much harder the hard opponent hits than the easy one, on eight times the
bouts of the game's test a_careful_player_beats_easy_and_hard_hits_harder.
#>
param(
    [string]$Engine = "HEAD",
    [string]$Set = "",
    [string]$AgainstEngine = "",
    [string]$AgainstSet = "",
    [string]$Seeds = "4-9",
    [string]$Game = "",
    [int]$Round = 60,
    [string[]]$Levels = @(),
    [string[]]$Players = @(),
    [string]$Style = "",
    [string]$WorkflowRef = "",
    [string]$Out = ""
)

$ErrorActionPreference = "Stop"
. "$PSScriptRoot\common.ps1"
. "$PSScriptRoot\cloud_check.ps1"

$repoRoot = Get-RepoRoot
if (-not $Out) {
    $Out = Join-Path $repoRoot "output\cloud_bouts"
}
$why = Test-CloudReady
if ($why) {
    throw $why
}

# The seeds named, in order.
$numbers = @(foreach ($part in $Seeds -split ",") {
        if ($part -match "^\s*(\d+)\s*-\s*(\d+)\s*$") {
            [int]$Matches[1]..[int]$Matches[2]
        } elseif ($part -match "^\s*(\d+)\s*$") {
            [int]$Matches[1]
        } else {
            throw "-Seeds takes numbers and ranges such as 4-9 or 4,7,12, not '$part'"
        }
    })

if (-not $Game) {
    $Game = (Get-Content -LiteralPath (Join-Path $repoRoot "web\fight.version") | Select-Object -First 1).Trim()
}
$Game = Get-GameCommitOnGitHub $Game
$first = Get-CommitOnGitHub $Engine
$sides = @([pscustomobject]@{ Letter = "a"; Engine = $first; Set = $Set })
if ($AgainstEngine -or $AgainstSet) {
    $second = if ($AgainstEngine) { Get-CommitOnGitHub $AgainstEngine } else { $first }
    $sides += [pscustomobject]@{ Letter = "b"; Engine = $second; Set = $AgainstSet }
}
# What sets the sides apart names them.
foreach ($side in $sides) {
    $name = @()
    if ($sides.Count -eq 1 -or $sides[0].Engine -ne $sides[1].Engine) {
        $name += $side.Engine.Substring(0, 10)
    }
    if ($side.Set) {
        $name += $side.Set
    }
    $side | Add-Member Name $(if ($name) { $name -join " " } else { "as it is" })
}

# What one computer plays of a level: two seeds with every player, one seed
# after another, or one player on all of them, at once where they start at 1.
$parts = if ($Players) {
    $whole = ($numbers -join " ") -eq ((1..$numbers[-1]) -join " ")
    foreach ($player in $Players) {
        [pscustomobject]@{ Name = $player; Player = "RP_PLAYER=$player"; Last = $numbers[-1]; Seeds = $(if ($whole) { "" } else { $numbers -join " " }) }
    }
} else {
    for ($at = 0; $at -lt $numbers.Count; $at += 2) {
        $these = @($numbers[$at..([Math]::Min($at + 1, $numbers.Count - 1))])
        [pscustomobject]@{ Name = $these -join "-"; Player = ""; Last = $these[-1]; Seeds = $these -join " " }
    }
}
if (-not $Levels) {
    $Levels = $CloudLevels
}
if ($Style) {
    $Style = "RP_STYLE=$Style"
}
$jobs = foreach ($side in $sides) {
    $settings = @((Get-AiSetting $side.Engine), $side.Set | Where-Object { $_ }) -join ","
    foreach ($level in $Levels) {
        foreach ($part in $parts) {
            $with = @($part.Player, $Style | Where-Object { $_ }) -join " "
            New-CloudJob "$($side.Letter)-$level-$($part.Name)" "bouts" $side.Engine @{
                game = $Game; level = $level; bouts = "$($part.Last)"; round = "$Round"; seeds = $part.Seeds; set = $settings; with = $with
            }
        }
    }
}
$run = Start-CloudRun @($jobs) $WorkflowRef
Write-Host "==> $(@($jobs).Count) jobs on GitHub: $($run.Url)"
Wait-CloudRun $run
Write-Host ("    ended {0:N0} s after it started" -f ((Get-Date) - $run.Started).TotalSeconds)
$lost = @($run.State.Values | Where-Object { $_.conclusion -ne "success" })
foreach ($job in $lost) {
    Write-Warning "the job $($job.name) ended with $($job.conclusion): its bouts are missing below"
}
$folder = Join-Path $Out $run.Id
New-Item -ItemType Directory -Force $folder | Out-Null
& gh run download $run.Run --repo $CloudRepo --dir $folder 2>&1 | Out-Host
$told = @(foreach ($side in $sides) {
    $files = @(Get-ChildItem -LiteralPath $folder -Directory -Filter "$($side.Letter)-*" |
            ForEach-Object { Join-Path $_.FullName "bouts.txt" } | Where-Object { Test-Path -LiteralPath $_ })
    if (-not $files) {
        throw "GitHub played no bouts of $($side.Name)"
    }
    # The name's own = signs would end it early for bouts_sum.py.
    "$($side.Name -replace '=', ' ')=$($files -join ';')"
})
& py -3 (Join-Path $PSScriptRoot "bouts_sum.py") @told | Tee-Object -FilePath (Join-Path $folder "report.txt")
Write-Host "==> $(Join-Path $folder 'report.txt')"
