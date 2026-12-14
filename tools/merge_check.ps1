<#
.SYNOPSIS
Runs every check a change must pass before it merges, on the working tree and
on a commit (main unless -Ref), and prints one verdict: for each check the
good-enough rule holds, whether the change kept it, made it better, or made it
clearly worse.

.DESCRIPTION
The good-enough rule (README, "Check A Change Before Merging") holds a change
to this: the tests and verify.ps1 pass, the browser build simulates as the
native one and still runs smoothly, and nothing else that must hold is worse
beyond chance: the scenarios' bands and real-life checks across the sweep,
the rules every play follows, and the watchdogs for a body that breaks, in
the sweep and in random blows over three seeds; and in random fights between
the side-view fighters, their torn and slipped joints, broken bones, and
falls with no knockout. The rest may drift; it is reported, not held.

No bone may show through a fighter's unbroken skin, with no allowance for
chance (AGENTS.md, "When a change is good enough"): in Classic, the game's
own fighters, 0 in the random side-view fights and, with the game's checkout
(-Fight), 0 steps in the game's 63 one-minute bouts, whose tests must pass
on the working tree's engine too. In AI mode (the Fight page's Moves: AI)
the same two counts must read 0 before the next release that touches the
fighters: they are a group of their own, which says whether such a release
is ready without blocking a merge.

The round runs these steps, each logged in -Out (output\merge_check):

  verify   verify.ps1 -SkipSweep (compare plays the sweep)
  compare  compare.ps1 -Sweep -Fights -SideFights -Random against the
           commit: the sweep, random fights, random side-view fights, and
           random blows on both sides, each set side by side with how likely
           chance is to make each difference
  moved    the moved-body tests on the working tree (strike_scenarios --moved)
  parity   parity.ps1: the browser build simulates as the native one
  bench    bench.ps1: the step time against the commit
  web      the phone checks (touch_check.ps1) upright and sideways, and with
           -Fight the Fight page's too, then its game controllers and the
           phones' page, which an iPhone must not be able to zoom
           (pad_check.ps1, which needs the internet)
  game     with -Fight, the game's tests, built on the working tree's engine
           (fight_check.ps1)
  bouts    with -Fight, the game's bout trial in Classic and in AI mode on
           the working tree's engine, and the ref's game (the version its
           web/fight.version names) on the commit's engine (fight_check.ps1)
  aifights the random side-view fights in AI mode on both sides
           (strike_scenarios --side-fights --set fighters_by_ai=true), set
           fight against fight

A step that passed before on the same working tree, commit, and options is
not run again, so a round stopped partway, or run again after a fix to a
failed step's cause outside the code, picks up where it stopped; -Fresh runs
every step. A first round against a commit takes about an hour, and about 20
minutes more with the game's steps (80 minutes in all on 2026-12-08: compare
31, the bouts 16), the commit's results cached for the next round against it.
The verdict goes to report.txt, and the script exits 1 when a check that
must hold failed or got clearly worse.

.PARAMETER Ref
The commit to compare against; main by default.

.PARAMETER Blows
Random blows a seed (2000).

.PARAMETER Seeds
The random blows' seeds (1, 2, 3).

.PARAMETER Fights
Random fights, the same fights on both sides (300).

.PARAMETER SideFights
Random fights between the side-view fighters, the same fights on both sides
(100, 20 s each), in Classic and in AI mode. A commit without
strike_scenarios --side-fights (before v0.18), or without AI mode (before
v0.22), is not compared on them: the row says so and does not block.

.PARAMETER Fight
A checkout of the game's repository, as it is: also run the game's tests and
its bouts in Classic and in AI mode on the working tree's engine, beside the
commit's game on the commit's engine, build the site with the Fight page, and
play its buttons on a phone. Without it those checks are left out, which
blocks nothing; a change that touches the fighters needs them before it goes
live.

.PARAMETER Skip
Steps to leave out, such as bench or web; a check they hold is listed as not
run.

.PARAMETER Fresh
Run every step, even those that passed before on this tree.

.PARAMETER Report
Run nothing, and print the last round's verdict again from its results.

.EXAMPLE
.\tools\merge_check.ps1
The working tree against main.

.EXAMPLE
.\tools\merge_check.ps1 -Ref origin/main -Fight E:\PersonalProjects\realistic_physics_fight
Against what is live, with the game's side of a release: its tests, its
bouts in Classic and in AI mode, the Fight page's phone checks, and its
controllers and phone page (pad_check.ps1).
#>
param(
    [string]$Ref = "main",
    [int]$Blows = 2000,
    # Lists, or comma separated text, as a script run with pwsh -File takes them.
    [string[]]$Seeds = @("1", "2", "3"),
    [int]$Fights = 300,
    [int]$SideFights = 100,
    [string]$Fight = "",
    [string[]]$Skip = @(),
    [switch]$Fresh,
    [switch]$Report,
    [string]$Out = ""
)

. "$PSScriptRoot\common.ps1"

$Seeds = @($Seeds -split "," | ForEach-Object { [int]$_.Trim() })
$Skip = @($Skip -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$steps = "verify", "compare", "moved", "parity", "bench", "web", "game", "bouts", "aifights"
foreach ($name in $Skip) {
    if ($steps -notcontains $name) {
        throw "-Skip takes $($steps -join ', '); got $name"
    }
}

$repoRoot = Get-RepoRoot
if (-not $Out) {
    $Out = Join-Path $repoRoot "output\merge_check"
}
New-Item -ItemType Directory -Force $Out | Out-Null
$refSha = Resolve-Commit $Ref
$refShort = $refSha.Substring(0, 10)
$pwsh = (Get-Process -Id $PID).Path
if ($Fight) {
    $Fight = (Resolve-Path -LiteralPath $Fight).Path
}

# The working tree as it is: its commit, its changes, and files git does not
# track yet, hashed, so a step that passed on this very tree is not run again.
# This script is left out: how it reads the results changes none of them.
function Get-TreeState([string]$Root) {
    $self = ":(exclude)tools/merge_check.ps1"
    $head = (& git -C $Root rev-parse HEAD).Trim()
    $changes = (& git -C $Root diff HEAD --binary -- . $self) -join "`n"
    $untracked = @(& git -C $Root ls-files --others --exclude-standard -- . $self)
    $hashes = if ($untracked) { (& git -C $Root hash-object -- @untracked) -join "," } else { "" }
    $bytes = [Text.Encoding]::UTF8.GetBytes("$head`n$($untracked -join ',')`n$hashes`n$changes")
    return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).Substring(0, 16)
}

$tree = Get-TreeState $repoRoot
$fightState = if ($Fight) { Get-TreeState $Fight } else { "" }
$progressFile = Join-Path $Out "progress.csv"
$progress = @(if (Test-Path -LiteralPath $progressFile) { Import-Csv -LiteralPath $progressFile })
$exits = @{}
# With -Report, the steps whose last run was on another tree or commit.
$stale = @()

# Runs one step's commands into its log, unless it passed before on the same
# tree, commit, and options ($Key).
function Invoke-Step([string]$Name, [string]$Key, [scriptblock]$Commands) {
    if ($Skip -contains $Name) {
        Write-Host "==> ${Name}: left out (-Skip)"
        return
    }
    $state = "$tree $Key"
    $before = $progress | Where-Object { $_.step -eq $Name } | Select-Object -Last 1
    if ($Report) {
        # The last round's result as it stands, on whatever tree it ran.
        if ($before) {
            $exits[$Name] = [int]$before.exit
            if ($before.state -ne $state) {
                $script:stale += $Name
            }
        }
        return
    }
    if (-not $Fresh -and $before -and $before.state -eq $state -and $before.exit -eq "0") {
        Write-Host "==> ${Name}: passed on this tree at $($before.when), not run again"
        $exits[$Name] = 0
        return
    }
    $log = Join-Path $Out "$Name.log"
    Write-Host "==> ${Name} (log: $log)"
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $exit = 0
    try {
        & $Commands *> $log
    } catch {
        "$_" | Add-Content -LiteralPath $log
        $exit = 1
    }
    $exits[$Name] = $exit
    Write-Host ("    {0} in {1:N0} s" -f $(if ($exit -eq 0) { "passed" } else { "FAILED" }), $watch.Elapsed.TotalSeconds)
    $script:progress = @($progress | Where-Object { $_.step -ne $Name }) + [pscustomobject]@{
        step  = $Name
        state = $state
        exit  = $exit
        when  = (Get-Date).ToString("yyyy-MM-dd HH:mm")
    }
    $progress | Export-Csv -LiteralPath $progressFile -NoTypeInformation
}

# One of the project's scripts in its own PowerShell, failing the step when it
# fails.
function Invoke-Tool([string]$Script, [string[]]$Arguments) {
    & $pwsh -NoProfile -File (Join-Path $PSScriptRoot $Script) @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Script $($Arguments -join ' ') failed with exit code $LASTEXITCODE"
    }
}

$compareOut = Join-Path $Out "compare"
$movedOut = Join-Path $Out "moved"
$benchOut = Join-Path $Out "bench"
$seedList = $Seeds -join ","

Invoke-Step "verify" "" { Invoke-Tool "verify.ps1" @("-SkipSweep") }
Invoke-Step "compare" "$refSha $Blows $seedList $Fights $SideFights" {
    Invoke-Tool "compare.ps1" @("-Ref", $refSha, "-Sweep", "-Fights", $Fights, "-SideFights", $SideFights, "-Random", $Blows, "-RandomSeeds", $seedList, "-Out", $compareOut)
}
Invoke-Step "moved" "" {
    Invoke-Cargo -Arguments @("build", "--release", "--bin", "strike_scenarios") -Label "Build the scenario tool (Release)"
    New-Item -ItemType Directory -Force $movedOut | Out-Null
    & (Join-Path $repoRoot "target\release\strike_scenarios.exe") (Join-Path $movedOut "strike_scenarios.csv") --moved
    if ($LASTEXITCODE -ne 0) {
        throw "the moved-body tests failed with exit code $LASTEXITCODE"
    }
}
Invoke-Step "parity" "" { Invoke-Tool "parity.ps1" @() }
Invoke-Step "bench" $refSha { Invoke-Tool "bench.ps1" @("-Ref", $refSha, "-Out", $benchOut) }
Invoke-Step "web" "$fightState" {
    if ($Fight) {
        Invoke-Tool "build_web.ps1" @("-Fight", $Fight)
    } else {
        Invoke-Tool "build_web.ps1" @()
    }
    foreach ($size in "390x844", "844x390") {
        Invoke-Tool "touch_check.ps1" @("-SkipBuild", "-Size", $size)
        if ($Fight) {
            Invoke-Tool "touch_check.ps1" @("-Fight", "-Size", $size)
        }
    }
    if ($Fight) {
        # The Fight page's game controllers, and the phones' page, which an
        # iPhone must not be able to zoom (needs the internet).
        Invoke-Tool "pad_check.ps1" @()
    }
}

# The game's side: its tests and its bouts on the working tree's engine,
# fight_check.ps1 building it through a patch in a copy of its checkout. They
# need the game's checkout; without -Fight they are left out.
$fightOut = Join-Path $Out "fight"
function Invoke-GameStep([string]$Name, [string]$Key, [scriptblock]$Commands) {
    if (-not $Fight -and -not $Report) {
        Write-Host "==> ${Name}: left out (no -Fight)"
        return
    }
    Invoke-Step $Name $Key $Commands
}
Invoke-GameStep "game" "$fightState" {
    Invoke-Tool "fight_check.ps1" @("-Fight", $Fight, "-Skip", "classic,ai", "-Out", $fightOut)
}
Invoke-GameStep "bouts" "$fightState $refSha" {
    Invoke-Tool "fight_check.ps1" @("-Fight", $Fight, "-Ref", $refSha, "-Skip", "tests", "-Out", $fightOut)
}

# The random side-view fights in AI mode on both sides, the commit's kept with
# compare.ps1's results; a commit that cannot play them is noted, not failed.
$aiOut = Join-Path $Out "ai_fights"
$sideName = "side-fights-$SideFights-1"
$refAi = Join-Path $repoRoot "target\compare\results\$refShort\$sideName-ai"
$aiMissing = Join-Path $aiOut "ref_missing.txt"
Invoke-Step "aifights" "$refSha $SideFights" {
    Invoke-Cargo -Arguments @("build", "--release", "--bin", "strike_scenarios") -Label "Build the scenario tool (Release)"
    $scenarios = Join-Path $repoRoot "target\release\strike_scenarios.exe"
    $current = Join-Path $aiOut "current"
    New-Item -ItemType Directory -Force $current | Out-Null
    & $scenarios (Join-Path $current "strike_scenarios.csv") --side-fights $SideFights --seed 1 --set fighters_by_ai=true
    if ($LASTEXITCODE -ne 0) {
        throw "the working tree's random fights in AI mode failed with exit code $LASTEXITCODE"
    }
    Remove-Item -LiteralPath $aiMissing -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath (Join-Path $aiOut "side_fights_diff.csv") -ErrorAction SilentlyContinue
    try {
        if (-not (Test-Path -LiteralPath (Join-Path $refAi "side_fights.csv")) -and (Test-SameEngineCode $refSha)) {
            # The commit's own code: its fights are the working tree's, bit for
            # bit, and are not played twice.
            Write-Host "$Ref ($refShort) has the working tree's engine code: its random fights in AI mode are the working tree's"
            New-Item -ItemType Directory -Force $refAi | Out-Null
            Copy-Item -Path (Join-Path $current "*") -Destination $refAi -Force
            "the commit's fights in AI mode were played by a working tree with its engine code, not twice" |
                Set-Content -LiteralPath (Join-Path $refAi "note.txt")
        }
        if (-not (Test-Path -LiteralPath (Join-Path $refAi "side_fights.csv"))) {
            $refScenarios = Get-CommitBinary $refSha "$Ref ($refShort)" "strike_scenarios"
            $partial = "$refAi.partial"
            New-Item -ItemType Directory -Force $partial | Out-Null
            & $refScenarios (Join-Path $partial "strike_scenarios.csv") --side-fights $SideFights --seed 1 --set fighters_by_ai=true
            if ($LASTEXITCODE -ne 0) {
                throw "its strike_scenarios --side-fights --set fighters_by_ai=true exited with $LASTEXITCODE"
            }
            if (Test-Path -LiteralPath $refAi) {
                Remove-Item -LiteralPath $refAi -Recurse -Force
            }
            Move-Item -LiteralPath $partial -Destination $refAi
        }
        & $scenarios (Join-Path $aiOut "strike_scenarios.csv") --diff $refAi $current
        if ($LASTEXITCODE -ne 0) {
            throw "strike_scenarios --diff exited with $LASTEXITCODE"
        }
    } catch {
        "$Ref ($refShort) played no random fights in AI mode to compare with: $_" | Set-Content -LiteralPath $aiMissing
        Get-Content -LiteralPath $aiMissing
    }
}

# The verdict. Each check is ok (passed, the same, or better), LOOK (for a
# person to judge, not blocking), WORSE or FAILED (blocking), or not run.
$rows = [System.Collections.Generic.List[object]]::new()
function Add-Row([string]$Group, [string]$Check, [string]$Verdict, [string[]]$Details) {
    $rows.Add([pscustomobject]@{ Group = $Group; Check = $Check; Verdict = $Verdict; Details = @($Details | Where-Object { $_ }) })
}
function Get-Stars([double]$P) {
    if ($P -lt 0.01) { return "**" }
    if ($P -lt 0.05) { return "*" }
    return ""
}
# A comparison's findings, or nothing when the compare step did not finish;
# the comma keeps the rows one array however many there are.
function Read-Findings([string]$Name) {
    $path = Join-Path $compareOut "${Name}_diff.csv"
    if ($exits["compare"] -ne 0 -or -not (Test-Path -LiteralPath $path)) {
        return $null
    }
    return , @(Import-Csv -LiteralPath $path)
}
# A finding in words: "a whole bone outside the skin: 55 -> 86 of 6000 **",
# with the tool by tool line random_diff.txt gives it.
function Show-Finding($Finding, [string]$ReportFile = "") {
    $counts = if ($Finding.a_of -eq $Finding.b_of) {
        "$($Finding.a) -> $($Finding.b) of $($Finding.a_of)"
    } else {
        "$($Finding.a)/$($Finding.a_of) -> $($Finding.b)/$($Finding.b_of)"
    }
    $text = "$($Finding.item): $counts $(Get-Stars ([double]$Finding.p))".TrimEnd()
    if ($ReportFile -and (Test-Path -LiteralPath $ReportFile)) {
        $lines = @(Get-Content -LiteralPath $ReportFile)
        $heading = "\b" + [regex]::Escape($Finding.item) + ": in "
        for ($at = 0; $at + 1 -lt $lines.Count; $at++) {
            if ($lines[$at] -match $heading) {
                if ($lines[$at + 1] -match "^      \S") {
                    $text += " ($($lines[$at + 1].Trim()))"
                }
                break
            }
        }
    }
    return $text
}
# A check from the findings $Where picks out of $All: WORSE when any got worse
# beyond chance, else the same or better, with the borderline real-life checks
# listed.
function Add-Findings([string]$Group, [string]$Check, $All, [scriptblock]$Where, [string]$ReportFile = "", [string]$Compared = "") {
    if ($null -eq $All) {
        Add-Row $Group $Check "not run" @("the compare step did not finish")
        return
    }
    $Findings = @($All | Where-Object $Where)
    $worse = @($Findings | Where-Object { $_.change -eq "worse" })
    $better = @($Findings | Where-Object { $_.change -eq "better" })
    $edge = @($Findings | Where-Object { $_.change -eq "borderline" })
    $moved = @($Findings | Where-Object { $_.change -eq "moved" })
    $details = @(
        $worse | ForEach-Object { "worse:  $(Show-Finding $_ $ReportFile)" }
        $better | ForEach-Object { "better: $(Show-Finding $_ $ReportFile)" }
        $edge | ForEach-Object { "borderline, reported: $(Show-Finding $_)" }
        $moved | Select-Object -First 5 | ForEach-Object { "moved:  $(Show-Finding $_ $ReportFile)" }
        if ($moved.Count -gt 5) { "and $($moved.Count - 5) more moved" }
    )
    $verdict = if ($worse) { "WORSE" } elseif ($better) { "better" } else { "same" }
    if ($Compared) {
        $count = if ($Findings.Count) { "$Compared compared: $($Findings.Count)" } else { "no $Compared on either side" }
        $details = @($count) + $details
    }
    Add-Row $Group $Check $verdict $details
}
# The bands across the sweep: a line a scenario whose runs in band moved
# beyond chance, the bands that moved under it in brackets, and a band that
# got worse in a scenario whose runs in band did not move.
function Add-Bands([string]$Check, $All) {
    if ($null -eq $All) {
        Add-Row $must $Check "not run" @("the compare step did not finish")
        return
    }
    $scenarios = @($All | Where-Object { $_.holds -eq "must" -and $_.section -eq "in band" })
    $bands = @($All | Where-Object { $_.holds -eq "must" -and $_.section -eq "out of band" })
    $moved = @($scenarios | Where-Object { $_.change -in "worse", "better" })
    $details = @("scenarios compared: $($scenarios.Count)")
    foreach ($row in $moved) {
        $under = @($bands | Where-Object { $_.item.StartsWith("$($row.item): ") } | ForEach-Object {
                "$($_.item.Substring($row.item.Length + 2)) $($_.a) -> $($_.b) $(Get-Stars ([double]$_.p))".TrimEnd()
            })
        $line = "$($row.change): $($row.item) in band $($row.a) -> $($row.b) of $($row.a_of) $(Get-Stars ([double]$row.p))".TrimEnd()
        if ($under) {
            $line += " (out of band on $($under -join ', '))"
        }
        $details += $line
    }
    $alone = @($bands | Where-Object {
            $scenario = $_.item.Split(": ")[0]
            $_.change -eq "worse" -and -not ($moved | Where-Object { $_.item -eq $scenario })
        })
    $details += @($alone | ForEach-Object { "worse:  $(Show-Finding $_)" })
    $verdict = if (@($moved | Where-Object { $_.change -eq "worse" }) -or $alone) {
        "WORSE"
    } elseif ($moved) {
        "better"
    } else {
        "same"
    }
    Add-Row $must $Check $verdict $details
}
# A check a step's exit decides; a step that may drift only reports, so its
# finishing is "reported", not "passed".
function Add-Step([string]$Group, [string]$Check, [string]$Step, [string[]]$Details) {
    $ran = if ($Group -eq $must) { "passed" } else { "reported" }
    $verdict = if (-not $exits.ContainsKey($Step)) { "not run" } elseif ($exits[$Step] -eq 0) { $ran } else { "FAILED" }
    if ($verdict -eq "FAILED") {
        $Details = @("see $(Join-Path $Out "$Step.log")") + $Details
    }
    Add-Row $Group $Check $verdict $Details
}
function Get-Lines([string]$Path, [string]$Pattern) {
    if (Test-Path -LiteralPath $Path) {
        return @(Get-Content -LiteralPath $Path | Where-Object { $_ -match $Pattern } | ForEach-Object { $_.Trim() })
    }
    return @()
}
# A check whose results are not there: left out when a game step had no
# -Fight, FAILED when its step failed, else not run.
function Add-Missing([string]$Group, [string]$Check, [string]$Step, [string]$Why = "") {
    if ($Step -in "game", "bouts" -and -not $Fight -and -not $exits.ContainsKey($Step)) {
        Add-Row $Group $Check "left out" @("no -Fight: give the game's checkout to play it")
    } elseif ($exits.ContainsKey($Step) -and $exits[$Step] -ne 0) {
        Add-Row $Group $Check "FAILED" @("see $(Join-Path $Out "$Step.log")")
    } else {
        Add-Row $Group $Check "not run" @($Why)
    }
}
# How likely chance is to make $Up pairs go one way and $Down the other (the
# two-sided sign test, as strike_scenarios --diff judges paired fights).
function Get-SignTestP([int]$Up, [int]$Down) {
    $n = $Up + $Down
    if ($n -eq 0) {
        return 1.0
    }
    $least = [Math]::Min($Up, $Down)
    $tail = 0.0
    $ways = 1.0
    for ($k = 0; $k -le $least; $k++) {
        $tail += $ways
        $ways = $ways * ($n - $k) / ($k + 1)
    }
    return [Math]::Min(1.0, 2 * $tail / [Math]::Pow(2, $n))
}
# The numbers of a side-view fights report's "In all:" line: the fights in
# which a joint was torn or put out and in which a fighter fell with no
# knockout, and the fights and steps on which bone showed through whole skin
# away from the window's sides; a count the build did not print is missing.
function Read-SideFightTotals([string]$Folder) {
    $path = Join-Path $Folder "side_fights_report.txt"
    if (-not (Test-Path -LiteralPath $path)) {
        return $null
    }
    $line = @(Get-Content -LiteralPath $path | Where-Object { $_.StartsWith("In all: ") }) | Select-Object -Last 1
    if (-not $line) {
        return $null
    }
    $totals = @{}
    if ($line -match "In all: (\d+) fights tore or put out a joint") {
        $totals.joints = [int]$Matches[1]
    }
    if ($line -match "(\d+) had a fighter fall with no knockout") {
        $totals.fell = [int]$Matches[1]
    }
    if ($line -match "bone showed ([\d.]+) px or more through whole skin in (\d+) fights, on (\d+) steps") {
        $totals.px = $Matches[1]
        $totals.boneFights = [int]$Matches[2]
        $totals.boneSteps = [int]$Matches[3]
    }
    return $totals
}
function Format-BoneInFights($Totals) {
    if ($null -eq $Totals -or -not $Totals.ContainsKey("boneFights")) {
        return "not counted"
    }
    return "$($Totals.boneFights) fights, on $($Totals.boneSteps) steps"
}
# One total of two runs of fights, the commit's first: "6 -> 91", or the
# working tree's alone when the commit's did not count it.
function Format-Totals($Ref, $Now, [string]$Key) {
    if ($null -ne $Ref -and $Ref.ContainsKey($Key)) {
        return "$($Ref[$Key]) -> $($Now[$Key])"
    }
    return "$($Now[$Key])"
}
# A side's trial of a mode in the bouts step (fight_check.ps1's trials.csv
# and bouts.csv): whether it was played, on what, and its groups' rows.
function Get-Trial([string]$Side, [string]$Mode) {
    $trial = $trialRows | Where-Object { $_.side -eq $Side -and $_.mode -eq $Mode } | Select-Object -First 1
    if (-not $trial) {
        return $null
    }
    return [pscustomobject]@{
        Played = $trial.played -eq "yes"
        Game   = $trial.game
        Engine = $trial.engine
        Note   = $trial.note
        Seeds  = $trial.bouts
        Round  = $trial.round
        Groups = @($boutRows | Where-Object { $_.side -eq $Side -and $_.mode -eq $Mode })
    }
}
# A count of a trial's groups (bone, folded, out) for both fighters, by group,
# or nothing when its game did not count it.
function Get-GroupCounts($Trial, [string]$Count) {
    $counted = @($Trial.Groups | Where-Object { $_."${Count}_p" -ne "" })
    if (-not $counted) {
        return $null
    }
    $byGroup = @{}
    foreach ($group in $counted) {
        $byGroup["$($group.level) $($group.player)"] = [int]$group."${Count}_p" + [int]$group."${Count}_o"
    }
    return $byGroup
}
# A trial's bouts in which a fighter went down, each by its level, player,
# and seed.
function Get-Falls($Trial) {
    $falls = @{}
    foreach ($group in $Trial.Groups) {
        foreach ($seed in @($group.fell_seeds -split " " | Where-Object { $_ })) {
            $falls["$($group.level) $($group.player) $seed"] = 1
        }
    }
    return $falls
}
function Get-Sum($ByUnit) {
    return [int](($ByUnit.Values | Measure-Object -Sum).Sum)
}
# Bone through unbroken skin in a trial's bouts, in words.
function Format-BoneInBouts($Trial) {
    if ($null -eq $Trial) {
        return "not played"
    }
    if (-not $Trial.Played) {
        return "not played: $($Trial.Note)"
    }
    $bone = Get-GroupCounts $Trial "bone"
    if ($null -eq $bone) {
        return "not counted by its game"
    }
    return "$(Get-Sum $bone) steps, in $(@($bone.Values | Where-Object { $_ -gt 0 }).Count) of $($Trial.Groups.Count) groups"
}
# The groups of a trial whose bouts showed bone through unbroken skin, the
# most first.
function Get-BoneGroups($Trial, [int]$Most = 6) {
    $shown = @($Trial.Groups | Where-Object { $_.bone_p -ne "" -and [int]$_.bone_p + [int]$_.bone_o -gt 0 } |
            Sort-Object { [int]$_.bone_p + [int]$_.bone_o } -Descending)
    $lines = @($shown | Select-Object -First $Most | ForEach-Object { "$($_.level) $($_.player): P $($_.bone_p), O $($_.bone_o) steps" })
    if ($shown.Count -gt $Most) {
        $lines += "and $($shown.Count - $Most) more groups"
    }
    return $lines
}
# Bone through unbroken skin in a mode's bouts: Classic must read 0 (must
# hold), AI mode before the next release that touches the fighters.
function Add-BoutBone([string]$Group, [string]$Check, [string]$Mode, [string]$Zero, [string]$NotZero) {
    $now = Get-Trial "current" $Mode
    $bone = if ($null -ne $now -and $now.Played) { Get-GroupCounts $now "bone" }
    if ($null -eq $bone) {
        Add-Missing $Group $Check "bouts" "the bouts step played no $Mode trial that counts bone through skin"
        return
    }
    $steps = Get-Sum $bone
    $groups = @($bone.Values | Where-Object { $_ -gt 0 }).Count
    $details = @("$(Format-BoneInBouts $now) (the commit's game: $(Format-BoneInBouts (Get-Trial 'ref' $Mode)))") + (Get-BoneGroups $now)
    if ($steps -gt 0) {
        $details += $boneFix
    }
    Add-Row $Group $Check $(if ($steps -eq 0) { $Zero } else { $NotZero }) $details
    $rows[$rows.Count - 1] | Add-Member Summary "bone showed through unbroken skin on $steps steps of the game's bouts, in $groups of $($now.Groups.Count) groups"
}
# A mode's falls, folded joints, and joints left out or torn in the bouts,
# beside the commit's game's: bout against bout for falls, group against
# group for the rest, by the sign test.
function Add-BoutDrift([string]$Check, [string]$Mode) {
    $now = Get-Trial "current" $Mode
    if ($null -eq $now -or -not $now.Played) {
        Add-Missing $drift $Check "bouts" "the bouts step played no $Mode trial"
        return
    }
    $ref = Get-Trial "ref" $Mode
    $compared = $null -ne $ref -and $ref.Played
    $bouts = ($now.Groups | ForEach-Object { [int]$_.bouts } | Measure-Object -Sum).Sum
    $measures = @(
        @{ Name = "bouts in which a fighter went down"; Of = " of $bouts"; Now = Get-Falls $now; Ref = $(if ($compared) { Get-Falls $ref }) }
        @{ Name = "joints left out of place or torn"; Of = ""; Now = Get-GroupCounts $now "out"; Ref = $(if ($compared) { Get-GroupCounts $ref "out" }) }
        @{ Name = "steps a fallen fighter's joint stood folded past its range"; Of = ""; Now = Get-GroupCounts $now "folded"; Ref = $(if ($compared) { Get-GroupCounts $ref "folded" }) }
    )
    # Pairs only of the groups both sides played.
    $bothGroups =[System.Collections.Generic.HashSet[string]]::new([string[]]@($now.Groups | ForEach-Object { "$($_.level) $($_.player)" }))
    if ($compared) {
        $bothGroups.IntersectWith([string[]]@($ref.Groups | ForEach-Object { "$($_.level) $($_.player)" }))
    }
    $details = @()
    $worse = $false
    $better = $false
    foreach ($measure in $measures) {
        if ($null -eq $measure.Now) {
            continue
        }
        if ($null -eq $measure.Ref) {
            $details += "$($measure.Name): $(Get-Sum $measure.Now)$($measure.Of)"
            continue
        }
        $up = 0
        $down = 0
        foreach ($unit in @($measure.Now.Keys) + @($measure.Ref.Keys) | Sort-Object -Unique) {
            $group = ($unit -split " ")[0..1] -join " "
            if (-not $bothGroups.Contains($group)) {
                continue
            }
            $a = [int]$measure.Ref[$unit]
            $b = [int]$measure.Now[$unit]
            if ($b -gt $a) { $up++ } elseif ($b -lt $a) { $down++ }
        }
        $p = Get-SignTestP $up $down
        $change = if ($p -ge 0.05) { "" } elseif ($up -gt $down) { "worse:  " } else { "better: " }
        $worse = $worse -or $change -eq "worse:  "
        $better = $better -or $change -eq "better: "
        $details += "$change$($measure.Name): $(Get-Sum $measure.Ref) -> $(Get-Sum $measure.Now)$($measure.Of) $(Get-Stars $p)".TrimEnd()
    }
    if (-not $compared) {
        $details += "the commit's game: $(Format-BoneInBouts $ref)"
    }
    $judged = if (-not $compared) { "reported" } elseif ($worse) { "WORSE" } elseif ($better) { "better" } else { "same" }
    Add-Row $drift $Check $judged $details
}

$must = "Must hold"
$release = "Must read 0 before the next release that touches the fighters"
$drift = "May drift, reported"
$boneFix = "find and fix its cause (print_bare_bones, the bout trial's RP_BARE_BONE with RP_BARE_TRACE, notes/bones-and-fractures.md); never retarget it or call it chance"
# The game's bouts as fight_check.ps1 left them, when the bouts step finished.
$boutsFile = Join-Path $fightOut "bouts.csv"
$trialsFile = Join-Path $fightOut "trials.csv"
$haveBouts = $exits["bouts"] -eq 0 -and (Test-Path -LiteralPath $boutsFile) -and (Test-Path -LiteralPath $trialsFile)
$boutRows = if ($haveBouts) { @(Import-Csv -LiteralPath $boutsFile) } else { @() }
$trialRows = if ($haveBouts) { @(Import-Csv -LiteralPath $trialsFile) } else { @() }
$sweep = Read-Findings "sweep"
$blowFindings = Read-Findings "random"
$fightRows = Read-Findings "fights"
$sideRows = Read-Findings "side_fights"
$randomReport = Join-Path $compareOut "random_diff.txt"

Add-Step $must "The tests and verify.ps1" "verify"
Add-Step $must "The browser build simulates as the native one" "parity" (Get-Lines (Join-Path $repoRoot "output\parity\report.txt") "scenarios match exactly")
$webLog = Join-Path $Out "web.log"
$phones = Get-Lines $webLog "^Touch on a "
# With -Fight, pad_check.ps1's lines too: how much of the phones' page an
# iPhone could zoom, held each way, and anything a check found wrong.
$padLines = Get-Lines $webLog "^\s*(held (sideways|upright) |FAIL: )"
$webCheck = if ($Fight) { "The browser still runs smoothly (phone checks), and the Fight page's controllers and phone page" } else { "The browser still runs smoothly (phone checks)" }
Add-Step $must $webCheck "web" (@($phones | ForEach-Object { $_.TrimEnd(":") }) + $padLines)
$slow = @($phones | Where-Object { $_ -match ", (\d+) fps" -and [int]$Matches[1] -lt 60 })
if ($slow -and $exits["web"] -eq 0) {
    $rows[$rows.Count - 1].Verdict = "LOOK"
    $rows[$rows.Count - 1].Details += "under 60 frames a second: is the machine busy, or did the change slow a frame past 16.7 ms?"
}
Add-Bands "The scenarios' bands across the sweep" $sweep
Add-Findings $must "The real-life checks across the sweep" $sweep { $_.holds -eq "must" -and $_.section -eq "real-life check" } "" "checks"
Add-Findings $must "The watchdogs for a body that breaks, in the sweep" $sweep { $_.holds -eq "must" -and $_.section -eq "watchdog" } "" "watchdogs"
Add-Findings $must "The watchdogs for a body that breaks, in random blows" $blowFindings { $_.holds -eq "must" -and $_.section -like "Watchdogs*" } $randomReport "watchdogs"
Add-Findings $must "The rules every play follows, in random blows" $blowFindings { $_.holds -eq "must" -and $_.section -like "The rules*" } $randomReport "rules"
$sideCheck = "Side-view fights: joints, bones, and falls"
if ($exits["compare"] -eq 0 -and $null -eq $sideRows) {
    Add-Row $must $sideCheck "not compared" @("$Ref has no strike_scenarios --side-fights; compare against a commit that has it (v0.18 on)")
} else {
    Add-Findings $must $sideCheck $sideRows { $_.holds -eq "must" } (Join-Path $compareOut "side_fights_diff.txt") "counts"
}
# No bone through a fighter's unbroken skin in Classic, with no allowance for
# chance: the compare step's random side-view fights, and the game's bouts.
$classicNow = if ($exits["compare"] -eq 0) { Read-SideFightTotals (Join-Path $compareOut "current\$sideName") }
$classicRef = Read-SideFightTotals (Join-Path $repoRoot "target\compare\results\$refShort\$sideName")
$classicCheck = "Classic: no bone through unbroken skin, random fights"
if ($null -eq $classicNow -or -not $classicNow.ContainsKey("boneFights")) {
    Add-Missing $must $classicCheck "compare" $(if ($exits["compare"] -eq 0) { "the compare step left no count of bone through whole skin in the side-view fights" } else { "the compare step did not finish" })
} else {
    Add-Row $must $classicCheck $(if ($classicNow.boneFights -eq 0) { "passed" } else { "FAILED" }) @(
        "bone showed $($classicNow.px) px or more through whole skin in $(Format-BoneInFights $classicNow) of $SideFights (the commit: $(Format-BoneInFights $classicRef))"
        if ($classicNow.boneFights -gt 0) { $boneFix }
    )
}
$testsCheck = "The game's tests"
if ($exits.ContainsKey("game")) {
    $results = @(Get-Lines (Join-Path $fightOut "tests.log") "^test result: ")
    $sum = { param($Word) [int](($results | ForEach-Object { if ($_ -match "(\d+) $Word") { [int]$Matches[1] } } | Measure-Object -Sum).Sum) }
    Add-Step $must $testsCheck "game" @(if ($results) { "$(& $sum 'passed') passed, $(& $sum 'failed') failed, $(& $sum 'ignored') ignored, on the working tree's engine" })
} else {
    Add-Missing $must $testsCheck "game"
}
Add-BoutBone $must "Classic: no bone through unbroken skin, the game's bouts" "classic" "passed" "FAILED"

# In AI mode the same counts must read 0 before the next release that touches
# the fighters (the user's rule): listed apart, blocking no merge.
Add-BoutBone $release "AI mode: bone through unbroken skin, the game's bouts" "ai" "reads 0" "NOT 0"
$aiNow = if ($exits["aifights"] -eq 0) { Read-SideFightTotals (Join-Path $aiOut "current") }
$aiRef = Read-SideFightTotals $refAi
$aiBoneCheck = "AI mode: bone through unbroken skin, random fights"
if ($null -eq $aiNow -or -not $aiNow.ContainsKey("boneFights")) {
    Add-Missing $release $aiBoneCheck "aifights"
} else {
    Add-Row $release $aiBoneCheck $(if ($aiNow.boneFights -eq 0) { "reads 0" } else { "NOT 0" }) @(
        "bone showed $($aiNow.px) px or more through whole skin in $(Format-BoneInFights $aiNow) of $SideFights (the commit: $(Format-BoneInFights $aiRef))"
        if ($aiNow.boneFights -gt 0) { $boneFix }
    )
    $rows[$rows.Count - 1] | Add-Member Summary "bone showed through whole skin in $($aiNow.boneFights) of $SideFights random fights, on $($aiNow.boneSteps) steps"
}

Add-Findings $drift "The other watchdogs, in the sweep" $sweep { $_.holds -eq "drift" -and $_.section -eq "watchdog" } "" "watchdogs"
Add-Findings $drift "The other watchdogs and flung flesh, in random blows" $blowFindings { $_.holds -eq "drift" -and $_.section -ne "Injuries" } $randomReport "watchdogs and rules"
Add-Findings $drift "The injuries random blows did" $blowFindings { $_.section -eq "Injuries" } $randomReport "kinds of injury"
if ($null -ne $sweep) {
    $medians = @($sweep | Where-Object { $_.section -eq "median number" })
    Add-Row $drift "The sweep's median numbers" $(if ($medians) { "moved" } else { "same" }) @(
        $medians | Select-Object -First 5 | ForEach-Object { "$($_.item) $(Get-Stars ([double]$_.p))" }
        if ($medians.Count -gt 5) { "and $($medians.Count - 5) more; see $(Join-Path $compareOut 'sweep_diff.txt')" }
    )
} else {
    Add-Row $drift "The sweep's median numbers" "not run" @()
}
Add-Findings $drift "Random fights, fight against fight" $fightRows { $_.holds -eq "drift" } "" "counts"
if ($null -ne $sideRows) {
    Add-Findings $drift "Side-view fights: torn fibres, knockouts, and poses" $sideRows { $_.holds -eq "drift" } (Join-Path $compareOut "side_fights_diff.txt") "counts"
}
Add-BoutDrift "The game's bouts, Classic: falls and joints" "classic"
Add-BoutDrift "The game's bouts, AI mode: falls and joints" "ai"
$aiFightsCheck = "Random fights in AI mode: joints, bones, and falls"
if ($null -eq $aiNow) {
    Add-Missing $drift $aiFightsCheck "aifights"
} else {
    $headline = @(
        "a fighter fell with no knockout in $(Format-Totals $aiRef $aiNow 'fell') of $SideFights fights"
        "a joint was torn or put out in $(Format-Totals $aiRef $aiNow 'joints') of $SideFights fights"
    )
    $aiDiff = Join-Path $aiOut "side_fights_diff.csv"
    if (Test-Path -LiteralPath $aiMissing) {
        Add-Row $drift $aiFightsCheck "not compared" ($headline + @(Get-Content -LiteralPath $aiMissing))
    } elseif (-not (Test-Path -LiteralPath $aiDiff)) {
        Add-Row $drift $aiFightsCheck "not compared" ($headline + "no comparison in $aiOut")
    } else {
        Add-Findings $drift $aiFightsCheck @(Import-Csv -LiteralPath $aiDiff) { $_.holds -eq "must" } (Join-Path $aiOut "side_fights_diff.txt") "counts"
        $rows[$rows.Count - 1].Details = $headline + @($rows[$rows.Count - 1].Details) + @(Get-Lines (Join-Path $refAi "note.txt") ".")
    }
}
Add-Step $drift "The moved-body tests" "moved" (Get-Lines (Join-Path $movedOut "strike_moved_report.txt") "scenarios differ under 1%")
Add-Step $drift "Speed" "bench" @(
    Get-Lines (Join-Path $benchOut "report.txt") "^Speedup"
    Get-Lines (Join-Path $repoRoot "output\parity\report.txt") "^Step time"
)

$verdict = [System.Collections.Generic.List[string]]::new()
if ($stale) {
    $verdict.Add("The last round's verdict, read again: $($stale -join ', ') ran on another tree, commit, or options than now.")
}
$verdict.Add("Merge check: the working tree ($((& git -C $repoRoot rev-parse --short HEAD).Trim())$(if ((& git -C $repoRoot status --porcelain) -ne $null) { ' with changes' })) against $Ref ($refShort), $(Get-Date -Format 'yyyy-MM-dd HH:mm')")
$verdict.Add("Random blows: $Blows from each of seeds $($Seeds -join ', '); random fights: $Fights; random side-view fights: $SideFights, in Classic and in AI mode. * a difference chance gives under 5% of the time, ** under 1%.")
$gameNow = Get-Trial "current" "classic"
if ($null -eq $gameNow) {
    $gameNow = Get-Trial "current" "ai"
}
if ($null -ne $gameNow) {
    $gameRef = @($trialRows | Where-Object { $_.side -eq "ref" }) | Select-Object -First 1
    $against = if ($gameRef) { "$($gameRef.game) on $($gameRef.engine)$(if ($gameRef.note) { " ($($gameRef.note))" })" } else { "nothing (no -Ref side)" }
    $bouts = ($gameNow.Groups | ForEach-Object { [int]$_.bouts } | Measure-Object -Sum).Sum
    $verdict.Add("The game: $($gameNow.Game)$(if ($Fight) { " in $Fight" }), on $($gameNow.Engine), set against $against; its bouts: each level of the opponent against each scripted player, $($gameNow.Seeds) seed(s) each of one $($gameNow.Round) s round ($bouts bouts), in Classic and in AI mode; P the scripted player, O the opponent.")
} elseif (-not $Fight) {
    $verdict.Add("The game: not checked (no -Fight).")
}
foreach ($group in $must, $release, $drift) {
    if (-not ($rows | Where-Object { $_.Group -eq $group })) {
        continue
    }
    $verdict.Add("")
    $verdict.Add("${group}:")
    foreach ($row in $rows | Where-Object { $_.Group -eq $group }) {
        $verdict.Add(("  {0,-58} {1}" -f $row.Check, $row.Verdict))
        foreach ($detail in $row.Details) {
            $verdict.Add("      $detail")
        }
    }
}
$blocking = @($rows | Where-Object { $_.Group -eq $must -and $_.Verdict -in "WORSE", "FAILED", "not run" })
$looks = @($rows | Where-Object { $_.Group -eq $must -and $_.Verdict -eq "LOOK" })
$verdict.Add("")
if ($blocking) {
    $verdict.Add("Not ready by the good-enough rule: $(($blocking | ForEach-Object { $_.Check.ToLower() + ' ' + $_.Verdict.ToLower() }) -join '; '). Fix what got worse before asking to merge, or check in if no fix is in sight; with many things compared, a lone * may be chance, so play it again with other seeds before chasing it.")
} elseif ($looks) {
    $verdict.Add("Ready by the good-enough rule, with $($looks.Count) thing(s) to look at above.")
} else {
    $verdict.Add("Ready by the good-enough rule: every check that must hold passed or is no worse beyond chance.")
}
# Whether AI mode lets a release that touches the fighters go out.
$gate = @($rows | Where-Object { $_.Group -eq $release })
$notZero = @($gate | Where-Object { $_.Verdict -eq "NOT 0" })
$unread = @($gate | Where-Object { $_.Verdict -notin "reads 0", "NOT 0" })
if ($notZero) {
    $line = "Not ready to release a change that touches the fighters: in AI mode $(($notZero | ForEach-Object { $_.Summary }) -join ', and ')"
    if ($unread) {
        $line += "; not read: $(($unread | ForEach-Object { "$($_.Check) ($($_.Verdict))" }) -join ', ')"
    }
    $verdict.Add("$line. In AI mode the game's bouts and the random fights must both read 0 before the next such release (AGENTS.md, When a change is good enough).")
} elseif ($unread) {
    $verdict.Add("AI mode is not read for a release that touches the fighters: $(($unread | ForEach-Object { "$($_.Check) $($_.Verdict)" }) -join '; ').")
} elseif ($gate) {
    $verdict.Add("AI mode reads 0 in the game's bouts and in the random fights, as a release that touches the fighters needs.")
}
$reportPath = Join-Path $Out "report.txt"
$verdict | Set-Content -LiteralPath $reportPath
Write-Host ""
$verdict | ForEach-Object { Write-Host $_ }
Write-Host ""
Write-Host "Report: $reportPath"
if ($blocking) {
    exit 1
}
