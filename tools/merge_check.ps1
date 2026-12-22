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

In that group stands the other rule with no allowance for chance (AGENTS.md,
Working Style, 2026-12-15): in AI mode a punch counts only where the fist is
seen to touch. In 40 random fights, every counted punch touches the head or
the body it struck, on a frame that draws the puncher on top; no blow goes to
another bone than the one touched; and no fist touches at 2 m/s or faster
without counting. Anything else, or a count the test did not print, fails the
round (tools\landings_seen.ps1).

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
  landings whether the fist is seen to touch in every punch that counts, in 40
           random fights in AI mode on the working tree (the engine's test
           print_landings_seen)

A step that passed before on the same working tree, commit, and options is
not run again, so a round stopped partway, or run again after a fix to a
failed step's cause outside the code, picks up where it stopped; -Fresh runs
every step. What compare, moved, bouts, aifights, and landings play is kept by
the code that played it, for every checkout (README, "Results Kept Between Checks"):
a round plays only what no code alike played before, so the commit's side is
usually kept already, from an earlier round or from the release check that
put it on main. Played here on both sides, a round takes about an hour, and
with the game's steps 102 minutes (2026-12-14); with -Cloud, GitHub's
computers run nearly all of it side by side, in about 7 minutes (2026-12-22).
The verdict goes to report.txt, and the script exits 1 when a check that
must hold failed or got clearly worse, or when a punch counted without the
fist seen to touch.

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

.PARAMETER Cloud
Have GitHub's computers run what needs no screen of this PC, up to 20 jobs at
once (tools\cloud_check.ps1, README "Checks On GitHub's Computers"): the sets
the compare, moved, bouts, aifights, and landings steps would play that their
code has not kept, the engine's and the game's tests, the web build, the browser build
beside the native one, and the step's time against the commit. This PC
meanwhile runs what only it can (verify.ps1 -ThisPC), then plays the web build
GitHub made as a phone, and at the end collects the rest. Commit and push the
engine's branch, and the game's for its part, first: what is not a commit on
GitHub with no changes runs here, as without -Cloud, and so does what GitHub
does not deliver when asked twice. Needs gh, signed in.

.PARAMETER CloudRef
The branch whose cloud-check.yml GitHub runs: the one that holds this
checkout's file, unless given.

.EXAMPLE
.\tools\merge_check.ps1
The working tree against main.

.EXAMPLE
.\tools\merge_check.ps1 -Ref origin/main -Fight E:\PersonalProjects\realistic_physics_fight
Against what is live, with the game's side of a release: its tests, its
bouts in Classic and in AI mode, the Fight page's phone checks, and its
controllers and phone page (pad_check.ps1).

.EXAMPLE
.\tools\merge_check.ps1 -Ref origin/main -Fight E:\PersonalProjects\realistic_physics_fight -Cloud
The same, most of it on GitHub's computers: commit and push the engine's
branch and the game's first.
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
    [switch]$Cloud,
    [string]$CloudRef = "",
    [string]$Out = ""
)

. "$PSScriptRoot\common.ps1"
. "$PSScriptRoot\cloud_check.ps1"
. "$PSScriptRoot\landings_seen.ps1"

$roundClock = [Diagnostics.Stopwatch]::StartNew()
$Seeds = @($Seeds -split "," | ForEach-Object { [int]$_.Trim() })
$Skip = @($Skip -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$steps = "verify", "compare", "moved", "parity", "bench", "web", "game", "bouts", "aifights", "landings"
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

# Whether step $Name passed before on the same tree, commit, and options
# ($Key), so that it is not run again.
function Test-StepPassed([string]$Name, [string]$Key) {
    $before = $progress | Where-Object { $_.step -eq $Name } | Select-Object -Last 1
    return -not $Fresh -and $before -and $before.state -eq "$tree $Key" -and $before.exit -eq "0"
}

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
    if (Test-StepPassed $Name $Key) {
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
$landingsOut = Join-Path $Out "landings"
$landingsSet = "landings-$LandingsFights-ai"

# With -Cloud, what needs no screen of this PC starts on GitHub's computers
# now (tools\cloud_check.ps1), while this PC runs what only it can: the tests
# of the app's windows, and the web build played as a phone. The rest is
# collected after that, each step's as soon as it is there.
$cloudRun = $null
$cloudSides = @()
$cloudLines = [System.Collections.Generic.List[string]]::new()
# Whether GitHub was asked to run job $Name.
function Test-Cloud([string]$Name) {
    return $null -ne $cloudRun -and $cloudRun.Names -contains $Name
}
if ($Cloud -and -not $Report) {
    try {
        $why = Test-CloudReady
        $workKey = Get-EngineKey
        if ($why) {
            $cloudLines.Add("not played on GitHub: $why")
        } elseif (-not $workKey) {
            $cloudLines.Add("not played on GitHub: RP_ settings are in force, so every set plays here and none is kept")
        } else {
            $running = @($steps | Where-Object { $Skip -notcontains $_ -and ($Fight -or $_ -notin "game", "bouts") })
            $head = "$(& git -C $repoRoot rev-parse HEAD)".Trim()
            $onGitHub = Test-OnGitHub $repoRoot $head
            $gameHead = if ($Fight) { Get-CloudGameCommit $Fight } else { "" }
            if ($Fight -and -not $gameHead) {
                $cloudLines.Add("the game's checkout has changes, or its commit is not on GitHub: its tests, its page, and the working tree's bouts run here")
            }
            $jobs = @()
            # What reads more of the checkout than the engine's code, such as
            # the change log or the web page, needs all of it as committed.
            if ($onGitHub -and (Test-SameFiles $repoRoot $head @("."))) {
                if ($running -contains "verify" -and -not (Test-StepPassed "verify" "")) {
                    $jobs += New-CloudJob "tests" "tests" $head
                }
                if ($running -contains "game" -and $gameHead -and -not (Test-StepPassed "game" "$fightState")) {
                    $jobs += New-CloudJob "gametests" "gametests" $head @{ game = $gameHead }
                }
                if (($gameHead -or -not $Fight) -and
                    (($running -contains "web" -and -not (Test-StepPassed "web" "$fightState")) -or
                    ($running -contains "parity" -and -not (Test-StepPassed "parity" "")))) {
                    $jobs += New-CloudJob "site" "site" $head @{ game = $gameHead }
                }
                if ($running -contains "bench" -and -not (Test-StepPassed "bench" $refSha)) {
                    $jobs += New-CloudJob "bench" "bench" $head @{ base = $refSha }
                }
            } else {
                $cloudLines.Add("the working tree is not a commit on GitHub: its tests, web build, and speed check run here (commit and push the branch)")
            }
            $cloudSides = @(
                if ($onGitHub -and (Test-SameFiles $repoRoot $head $EngineCodePaths)) {
                    @{ Letter = "w"; Engine = $head; Key = $workKey; Game = $gameHead; Steps = $running }
                } else {
                    $cloudLines.Add("the working tree's engine code is not a commit on GitHub: its sets play here")
                }
                @{
                    Letter = "r"; Engine = $refSha; Key = (Get-EngineKey $refSha)
                    Game = $(if ($Fight) { Get-CloudRefGame $refSha $Fight } else { "" })
                    Steps = @($running | Where-Object { $_ -ne "moved" })
                }
            )
            if (($cloudSides | Where-Object { $_.Letter -eq "w" }) -and $running -contains "landings" -and -not (Test-Kept $workKey $landingsSet)) {
                $jobs += New-CloudJob "landings" "landings" $head
            }
            foreach ($side in $cloudSides) {
                $side.Wanted = Get-CloudSets $side.Engine $side.Key $side.Steps
                $side.Sets = @($side.Wanted.Sets)
                if ($side.Steps -contains "bouts" -and $side.Game) {
                    $jobs += Get-CloudBoutJobs $side.Letter $side.Engine $side.Key $side.Game
                }
            }
            # The sets share the computers that are left, each side by how
            # much it has to play.
            $free = [Math]::Max(4, $CloudAtOnce - $jobs.Count)
            $seconds = @{}
            foreach ($side in $cloudSides) {
                $seconds[$side.Letter] = [double]($side.Sets | Measure-Object -Property Seconds -Sum).Sum
            }
            $all = ($seconds.Values | Measure-Object -Sum).Sum
            foreach ($side in $cloudSides | Where-Object { $_.Sets }) {
                $most = [Math]::Max(1, [int][Math]::Round($free * $seconds[$side.Letter] / $all))
                $jobs += Get-CloudPlays $side.Letter $side.Engine $side.Key $side.Wanted $most
            }
            if ($jobs) {
                $cloudRun = Start-CloudRun $jobs $CloudRef
                $cloudLines.Add("$($jobs.Count) jobs on GitHub: $($cloudRun.Url)")
            } else {
                $cloudLines.Add("nothing to run on GitHub: all of it passed or was kept before")
            }
        }
    } catch {
        $cloudLines.Add("not played on GitHub: $_")
        $cloudRun = $null
    }
    $cloudLines | ForEach-Object { Write-Host "==> cloud: $_" }
}

$verifyStep = { Invoke-Step "verify" "" { Invoke-Tool "verify.ps1" @("-SkipSweep") } }
if (Test-Cloud "tests") {
    # What only this PC can check; it also builds the programs that join and
    # compare what GitHub's computers play.
    Invoke-Step "this_pc" "" { Invoke-Tool "verify.ps1" @("-ThisPC") }
} else {
    & $verifyStep
}
$compareStep = {
    Invoke-Step "compare" "$refSha $Blows $seedList $Fights $SideFights" {
        Invoke-Tool "compare.ps1" @("-Ref", $refSha, "-Sweep", "-Fights", $Fights, "-SideFights", $SideFights, "-Random", $Blows, "-RandomSeeds", $seedList, "-Out", $compareOut)
    }
}
# The moved-body tests, kept by the engine code they played (Get-Results).
$movedStep = {
    Invoke-Step "moved" "" {
        Invoke-Cargo -Arguments @("build", "--release", "--bin", "strike_scenarios") -Label "Build the scenario tool (Release)"
        $null = Get-Results (Get-EngineKey) "moved" $movedOut {
            & (Join-Path $repoRoot "target\release\strike_scenarios.exe") (Join-Path $movedOut "strike_scenarios.csv") --moved
            if ($LASTEXITCODE -ne 0) {
                throw "the moved-body tests failed with exit code $LASTEXITCODE"
            }
        } -WorkingTree
    }
}
if (-not $cloudRun) {
    & $compareStep
    & $movedStep
}
$parityStep = { Invoke-Step "parity" "" { Invoke-Tool "parity.ps1" @() } }
$benchStep = { Invoke-Step "bench" $refSha { Invoke-Tool "bench.ps1" @("-Ref", $refSha, "-Out", $benchOut) } }
if (-not (Test-Cloud "site")) {
    & $parityStep
}
if (-not (Test-Cloud "bench")) {
    & $benchStep
}
# The web build GitHub makes, as soon as it is there.
$siteCame = $false
if ((Test-Cloud "site") -and $Skip -notcontains "web" -and -not (Test-StepPassed "web" "$fightState")) {
    Write-Host "==> cloud: waiting for the web build ($($cloudRun.Url))"
    $siteCame = Receive-CloudJob $cloudRun "site" (Join-Path $repoRoot "target\web")
}
Invoke-Step "web" "$fightState" {
    if ($siteCame) {
        Write-Host "The web build GitHub's computer made is in target\web."
    } elseif ($Fight) {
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
$gameStep = {
    Invoke-GameStep "game" "$fightState" {
        Invoke-Tool "fight_check.ps1" @("-Fight", $Fight, "-Skip", "classic,ai", "-Out", $fightOut)
    }
}
if (-not (Test-Cloud "gametests")) {
    & $gameStep
}

# What GitHub's computers ran, each as soon as it is there: the tests and the
# comparisons, which say how they ended, then the sets, which are kept for the
# steps that play them. What did not come runs here after all.
if ($cloudRun) {
    $fromCloud = Join-Path $Out "cloud"
    Write-Host "==> cloud: waiting for GitHub's computers ($($cloudRun.Url))"
    # A step GitHub's job $Job ran: what it uploaded as $Artifact, handed to
    # $Use, which throws when it did not pass; or $Here, when none came.
    function Invoke-CloudStep([string]$Name, [string]$Key, [string]$Job, [string]$Artifact, [scriptblock]$Use, [scriptblock]$Here) {
        if (-not (Test-Cloud $Job) -or (Test-StepPassed $Name $Key)) {
            return
        }
        $folder = Join-Path $fromCloud $Artifact
        if (Receive-CloudJob $cloudRun $Job $folder $Artifact) {
            Invoke-Step $Name $Key { & $Use $folder }
        } else {
            $script:cloudLines.Add("not delivered, run here instead: $Name")
            & $Here
        }
    }
    if ($Skip -notcontains "bench") {
        Invoke-CloudStep "bench" $refSha "bench" "bench" {
            param($Folder)
            New-Item -ItemType Directory -Force $benchOut | Out-Null
            Get-Content -LiteralPath (Join-Path $Folder "report.txt") | Tee-Object -FilePath (Join-Path $benchOut "report.txt")
            if (Read-CloudExit $Folder) { throw "bench.ps1 failed on GitHub's computer ($($cloudRun.Url))" }
        } $benchStep
    }
    Invoke-CloudStep "game" "$fightState" "gametests" "gametests" {
        param($Folder)
        New-Item -ItemType Directory -Force $fightOut | Out-Null
        Get-Content -LiteralPath (Join-Path $Folder "tests.txt") | Tee-Object -FilePath (Join-Path $fightOut "tests.log")
        if (Read-CloudExit $Folder) { throw "the game's tests failed on GitHub's computer ($($cloudRun.Url))" }
    } $gameStep
    if ($Skip -notcontains "parity") {
        Invoke-CloudStep "parity" "" "site" "site-parity" {
            param($Folder)
            $parityOut = Join-Path $repoRoot "output\parity"
            New-Item -ItemType Directory -Force $parityOut | Out-Null
            Copy-Item -Path (Join-Path $Folder "*") -Destination $parityOut -Force
            Get-Content -LiteralPath (Join-Path $Folder "report.txt")
            if (Read-CloudExit $Folder) { throw "the browser build does not simulate as the native one ($($cloudRun.Url))" }
        } $parityStep
    }
    $sidesWanted = @($cloudSides | Where-Object { $_.Sets -or ($_.Steps -contains "bouts" -and $_.Game) })
    if ($sidesWanted) {
        try {
            Wait-CloudRun $cloudRun
            Invoke-Cargo -Arguments @("build", "--release", "--bin", "strike_scenarios") -Label "Build the scenario tool (Release)"
            $received = Receive-CloudSets $cloudRun $sidesWanted (Join-Path $repoRoot "target\release\strike_scenarios.exe") (Join-Path $fromCloud "sets")
            foreach ($line in $received) {
                $cloudLines.Add($line)
                Write-Host "    $line"
            }
            Write-Host ("    collected {0:N0} s after the run started" -f ((Get-Date) - $cloudRun.Started).TotalSeconds)
        } catch {
            $cloudLines.Add("the run on GitHub failed, so its sets play here: $_")
            Write-Host "    the run on GitHub failed, so its sets play here: $_"
        }
    }
    # Kept by the code that played them, for the landings step to find.
    if (Test-Cloud "landings") {
        $folder = Join-Path $fromCloud "landings"
        if (Receive-CloudJob $cloudRun "landings" $folder) {
            Save-CloudSet $workKey $landingsSet $folder (Get-CloudNote $cloudRun)
            $cloudLines.Add("kept: the working tree's $landingsSet")
        } else {
            $cloudLines.Add("not delivered, played here instead: the working tree's $landingsSet")
        }
    }
    & $compareStep
    & $movedStep
    # The tests last, as they take in what the diagnostics said, which the
    # compare step's sets hold.
    Invoke-CloudStep "verify" "" "tests" "tests" {
        param($Folder)
        Get-Content -LiteralPath (Join-Path $Folder "tests.txt")
        $wrong = @()
        if ($exits["this_pc"] -ne 0) {
            $wrong += "this PC's own part failed (see $(Join-Path $Out 'this_pc.log'))"
        }
        if (Read-CloudExit $Folder) {
            $wrong += "tests failed on GitHub's computer ($($cloudRun.Url))"
        }
        $diagnostics = Join-Path (Get-ResultsCache (Get-EngineKey)) "scenarios"
        if (-not (Test-Path -LiteralPath (Join-Path $diagnostics "done.txt"))) {
            Invoke-Tool "verify.ps1" @("-Diagnostics")
        } else {
            if (-not (Select-String -LiteralPath (Join-Path $diagnostics "visual.txt") -Pattern "^PASS: visual damage" -Quiet)) {
                $wrong += "the visual damage diagnostics found something wrong (see $(Join-Path $diagnostics 'visual.txt'))"
            }
            if (-not (Select-String -LiteralPath (Join-Path $diagnostics "anatomy.txt") -Pattern " bone_samples_outside_skin=0 " -Quiet)) {
                $wrong += "the anatomy diagnostics found bone outside the skin (see $(Join-Path $diagnostics 'anatomy.txt'))"
            }
        }
        if ($wrong) { throw ($wrong -join "; ") }
    } $verifyStep
}
if ($Cloud -and -not $Report) {
    $cloudLines | Set-Content -LiteralPath (Join-Path $Out "cloud.log")
}
Invoke-GameStep "bouts" "$fightState $refSha" {
    Invoke-Tool "fight_check.ps1" @("-Fight", $Fight, "-Ref", $refSha, "-Skip", "tests", "-Out", $fightOut)
}

# The random side-view fights in AI mode on both sides, each kept by the engine
# code that played it (Get-Results), so the commit's are played once for every
# session, and not at all when the working tree's engine code is the commit's;
# a commit that cannot play them is noted, not failed.
$aiOut = Join-Path $Out "ai_fights"
$sideName = "side-fights-$SideFights-1"
$aiSet = "$sideName-ai"
$refAi = Join-Path $aiOut "ref"
$aiMissing = Join-Path $aiOut "ref_missing.txt"
Invoke-Step "aifights" "$refSha $SideFights" {
    Invoke-Cargo -Arguments @("build", "--release", "--bin", "strike_scenarios") -Label "Build the scenario tool (Release)"
    $scenarios = Join-Path $repoRoot "target\release\strike_scenarios.exe"
    $current = Join-Path $aiOut "current"
    $null = Get-Results (Get-EngineKey) $aiSet $current {
        & $scenarios (Join-Path $current "strike_scenarios.csv") --side-fights $SideFights --seed 1 --set fighters_by_ai=true
        if ($LASTEXITCODE -ne 0) {
            throw "the working tree's random fights in AI mode failed with exit code $LASTEXITCODE"
        }
    } -WorkingTree
    Remove-Item -LiteralPath $aiMissing -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath (Join-Path $aiOut "side_fights_diff.csv") -ErrorAction SilentlyContinue
    try {
        $null = Get-Results (Get-EngineKey $refSha) $aiSet $refAi {
            $refScenarios = Get-CommitBinary $refSha "$Ref ($refShort)" "strike_scenarios"
            & $refScenarios (Join-Path $refAi "strike_scenarios.csv") --side-fights $SideFights --seed 1 --set fighters_by_ai=true
            if ($LASTEXITCODE -ne 0) {
                throw "its strike_scenarios --side-fights --set fighters_by_ai=true exited with $LASTEXITCODE"
            }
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

# Whether the fist is seen to touch in every punch that counts, on the working
# tree in AI mode, kept by the engine code that played it (Get-Results).
Invoke-Step "landings" "" {
    $null = Get-Results (Get-EngineKey) $landingsSet $landingsOut {
        Invoke-LandingsSeen (Join-Path $landingsOut "landings.txt")
    } -WorkingTree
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
# For how many seconds the two fighters stood pressed together in a trial's
# bouts, chest to chest (the game's trial.rs, PRESSED), by group, or nothing
# when its game did not count it: the AI's fighters did for 42% of the time
# before 2026-12-21, which no check had shown.
function Get-Pressed($Trial) {
    $counted = @($Trial.Groups | Where-Object { "$($_.pressed_s)" -ne "" })
    if (-not $counted) {
        return $null
    }
    $byGroup = @{}
    foreach ($group in $counted) {
        $byGroup["$($group.level) $($group.player)"] = [int]$group.pressed_s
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
        @{ Name = "seconds the two stood pressed together"; Of = " of $([int]($bouts * $now.Round))"; Now = Get-Pressed $now; Ref = $(if ($compared) { Get-Pressed $ref }) }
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
$release = "Must hold before the next release that touches the fighters"
$drift = "May drift, reported"
$boneFix = "find and fix its cause (print_bare_bones, the bout trial's RP_BARE_BONE with RP_BARE_TRACE, notes/bones-and-fractures.md); never retarget it or call it chance"
$landingsFix = "find and fix its cause: RP_LANDING=SEED:STEP (the fight and step above, several with commas) with cargo test --release --lib print_landings_seen -- --ignored --nocapture tells what a punch met; never retarget it or call it chance"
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

$verifyLog = Join-Path $Out "verify.log"
$testResults = @(Get-Lines $verifyLog "^test result: ")
$countOf = { param($Lines, $Word) [int](($Lines | ForEach-Object { if ($_ -match "(\d+) $Word") { [int]$Matches[1] } } | Measure-Object -Sum).Sum) }
Add-Step $must "The tests and verify.ps1" "verify" @(
    if ($testResults) { "$(& $countOf $testResults 'passed') passed, $(& $countOf $testResults 'failed') failed, $(& $countOf $testResults 'ignored') ignored" }
    if ($exits["verify"] -ne 0) { @(Get-Lines $verifyLog "^test \S+ \.\.\. FAILED") | Select-Object -First 10 }
)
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
$classicRef = if ($exits["compare"] -eq 0) { Read-SideFightTotals (Join-Path $compareOut "base\$sideName") }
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
    $gameLog = Join-Path $fightOut "tests.log"
    $results = @(Get-Lines $gameLog "^test result: ")
    Add-Step $must $testsCheck "game" @(
        if ($results) { "$(& $countOf $results 'passed') passed, $(& $countOf $results 'failed') failed, $(& $countOf $results 'ignored') ignored, on the working tree's engine" }
        if ($exits["game"] -ne 0) { @(Get-Lines $gameLog "^test \S+ \.\.\. FAILED") | Select-Object -First 10 }
    )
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

# A punch counts only where the fist is seen to touch, with no allowance for
# chance (the user's rule of 2026-12-15).
$landingsCheck = "AI mode: a punch counts only where the fist is seen to touch"
if ($exits["landings"] -ne 0) {
    Add-Missing $release $landingsCheck "landings"
} else {
    $landings = Read-LandingsSeen (Join-Path $landingsOut "landings.txt")
    Add-Row $release $landingsCheck $(if ($landings.Wrong) { "FAILED" } else { "holds" }) @(
        $landings.Counts
        $landings.Wrong
        if ($landings.Wrong) { $landingsFix }
    )
    $rows[$rows.Count - 1] | Add-Member Summary "the rule that a punch counts only where the fist is seen to touch does not hold ($(@($landings.Wrong)[0]))"
}
$landingsRow = $rows[$rows.Count - 1]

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
        $rows[$rows.Count - 1].Details = $headline + @($rows[$rows.Count - 1].Details)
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
if ($Cloud -and -not $Report) {
    $kept = @($cloudLines | Where-Object { $_ -like "kept: *" }).Count
    $started = @($cloudLines | Where-Object { $_ -match "^(\d+) jobs on GitHub: (\S+)$" }) | Select-Object -First 1
    if ($started -and $started -match "^(\d+) jobs on GitHub: (\S+)$") {
        $verdict.Add("GitHub's computers ran $($Matches[1]) jobs ($($Matches[2])) and played $kept sets; this PC ran the rest.")
    }
    foreach ($line in $cloudLines | Where-Object { $_ -notlike "kept: *" -and $_ -notmatch "^\d+ jobs on GitHub: " }) {
        $verdict.Add("  GitHub: $line")
    }
}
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
# A row with counts that break its rule says so in its Summary; a FAILED one
# without was not played to its end.
$broken = @($gate | Where-Object { $_.Verdict -in "NOT 0", "FAILED" -and $_.Summary })
$unread = @($gate | Where-Object { $_.Verdict -notin "reads 0", "holds" -and $_ -notin $broken })
if ($broken) {
    $line = "Not ready to release a change that touches the fighters: in AI mode $(($broken | ForEach-Object { $_.Summary }) -join ', and ')"
    if ($unread) {
        $line += "; not read: $(($unread | ForEach-Object { "$($_.Check) ($($_.Verdict))" }) -join ', ')"
    }
    $verdict.Add("$line. All of these must hold before the next such release (AGENTS.md, Working Style).")
} elseif ($unread) {
    $verdict.Add("AI mode is not read for a release that touches the fighters: $(($unread | ForEach-Object { "$($_.Check) $($_.Verdict)" }) -join '; ').")
} elseif ($gate) {
    $verdict.Add("AI mode shows no bone in the game's bouts or the random fights, and every punch that counts is seen to touch, as a release that touches the fighters needs.")
}
if (-not $Report) {
    $verdict.Add(("The check took {0:N1} minutes." -f $roundClock.Elapsed.TotalMinutes))
}
$reportPath = Join-Path $Out "report.txt"
$verdict | Set-Content -LiteralPath $reportPath
Write-Host ""
$verdict | ForEach-Object { Write-Host $_ }
Write-Host ""
Write-Host "Report: $reportPath"
if ($blocking -or $landingsRow.Verdict -eq "FAILED") {
    exit 1
}
