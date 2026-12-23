<#
.SYNOPSIS
Checks the live site once a push to main has deployed, in one command: the
deploy run, the versions both pages show, the live build against the native
self-test, and both pages played in a headless browser, without counting a
visit.

.DESCRIPTION
Every push to main publishes the browser build at
https://azizjonkasimov.github.io/realistic-human-body-deformation-physics/
(.github/workflows/deploy-web.yml), with the Fight page built from the game's
repository at the tag web/fight.version names. Run this after such a push,
from the checkout that was pushed. It checks that:

- the newest deploy run for main is of the commit main is at on GitHub, and
  succeeded (gh run list); -Wait waits for a run that has not finished;
- the sandbox page shows Cargo.toml's version and the Fight page the version
  web/fight.version names, read from the pages' HTML;
- the live build, which GitHub builds on Linux, simulates exactly like this
  checkout's native app, in every scenario of the self-test
  (parity.ps1 -Live);
- the sandbox page starts and plays under a finger's touches, with a clean
  console (touch_check.ps1 -Live);
- the Fight page starts, its buttons play, and its console stays clean
  (touch_check.ps1 -Fight -Live), with the frame and step times the page
  measured;
- the page installs as an app, and its start screen tells each kind of
  browser how (install_check.ps1 -Live);
- none of it counted a visit: the headless browser can look up no address
  but the live site's own, DevTools blocks GoatCounter's besides, and each
  of those four says what its page asked for.

When the deploy has not succeeded, or a page shows another version, it says
so and plays nothing: the site is then not the one this checkout describes.

It only reads the site, GitHub, and git (it fetches nothing), builds the
native app for the self-test, and writes its report. Each step's output is in
-Out (output\live_check) with the screenshots; report.txt has the verdict,
and history.csv a line of timings for each check that passed, which the next
check sets its own beside. It exits 1 when a check did not pass.

.PARAMETER Wait
Wait for the deploy of the newest commit on main to start and finish (at most
-WaitMinutes), and after it for the pages to show the new versions, instead
of stopping when it has not finished.

.PARAMETER WaitMinutes
How long -Wait waits for the deploy (20).

.PARAMETER Version
The version the sandbox page should show, such as v0.21, instead of
Cargo.toml's.

.PARAMETER FightVersion
The version the Fight page should show, such as v0.8, instead of the one
web/fight.version names.

.PARAMETER SkipBuild
Use the existing target\release app for the native self-test.

.PARAMETER Skip
Plays to leave out: parity, sandbox, fight, install.

.PARAMETER Browser
Path to a Chromium browser; Edge or Chrome is found by default.

.EXAMPLE
.\tools\live_check.ps1 -Wait
After a push to main: waits for its deploy, then checks the live site.

.EXAMPLE
.\tools\live_check.ps1
Checks the live site as it is now.
#>
param(
    [switch]$Wait,
    [double]$WaitMinutes = 20,
    [string]$Version = "",
    [string]$FightVersion = "",
    [switch]$SkipBuild,
    # A list, or comma separated text, as a script run with pwsh -File takes it.
    [string[]]$Skip = @(),
    [string]$Browser = "",
    [string]$Out = ""
)

. "$PSScriptRoot\common.ps1"
. "$PSScriptRoot\headless.ps1"
. "$PSScriptRoot\live_site.ps1"

$Skip = @($Skip -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$plays = "parity", "sandbox", "fight", "install"
foreach ($name in $Skip) {
    if ($plays -notcontains $name) {
        throw "-Skip takes $($plays -join ', '); got $name"
    }
}

$repoRoot = Get-RepoRoot
if (-not $Out) {
    $Out = Join-Path $repoRoot "output\live_check"
}
New-Item -ItemType Directory -Force $Out | Out-Null
$pwsh = (Get-Process -Id $PID).Path
$site = Get-LiveSiteUrl
$expected = if ($Version) { ConvertTo-VersionLabel $Version } else { Get-VersionLabel }
$from = if ($Version) { "-Version" } else { "Cargo.toml" }
$expectedFight = if ($FightVersion) { ConvertTo-VersionLabel $FightVersion } else { Get-FightVersionLabel }
$fromFight = if ($FightVersion) { "-FightVersion" } else { "web/fight.version" }
$head = Get-HeadCommit

# The verdict: each check passed, FAILED, NOT YET (the deploy has not
# finished), not run (an earlier check stopped it), or left out (-Skip).
$rows = [System.Collections.Generic.List[object]]::new()
function Add-Row([string]$Check, [string]$Verdict, [string[]]$Details) {
    $rows.Add([pscustomobject]@{ Check = $Check; Verdict = $Verdict; Details = @($Details | Where-Object { $_ }) })
}
# The verdict of the check added last, for the progress lines.
function Get-LastVerdict {
    return $rows[$rows.Count - 1].Verdict
}
# A reason as a sentence of its own.
function Format-Sentence([string]$Text) {
    $Text = $Text.Trim()
    return $Text.Substring(0, 1).ToUpper() + $Text.Substring(1) + $(if ($Text -notmatch "[.?!]$") { "." })
}
# The versions the live pages show now.
function Read-ShownVersions {
    $sandbox = Read-LivePage $site
    $fight = Read-LivePage ($site + "fight/")
    return [pscustomobject]@{
        Sandbox = Get-ShownVersion $sandbox
        Fight   = Get-ShownVersion $fight
        Engine  = Get-ShownVersion $fight "engine-version"
    }
}

Write-Host "Live check of $site"
Write-Host "==> The deploy run"
# The newest deploy run, and the commit main is at on GitHub: with -Wait,
# once that commit's run has finished.
$run = $null
$unread = ""
$main = ""
$deadline = (Get-Date).AddMinutes($WaitMinutes)
$said = ""
while ($true) {
    try {
        $run = Get-DeployRun
        $main = Get-RemoteMainCommit
    } catch {
        $run = $null
        $unread = $_.Exception.Message
        break
    }
    $started = $run.Sha -eq $main
    if (-not $Wait -or ($started -and $run.Status -eq "completed") -or (Get-Date) -gt $deadline) {
        break
    }
    $now = "$started $($run.Status)"
    if ($now -ne $said) {
        $said = $now
        Write-Host $(if ($started) { "    waiting: $(Get-DeployText $run)" } else { "    waiting for the deploy of $($main.Substring(0, 7)), the newest commit on main, to start" })
    }
    Start-Sleep -Seconds 10
}

# Whether the site is the one to check: not while its deploy runs or after it
# failed. A deploy whose state could not be read fails its own check, and the
# rest goes on.
$ready = $true
if (-not $run) {
    Add-Row "The deploy run" "FAILED" @("Its state could not be read: $unread.")
} elseif ($run.Sha -ne $main -or $run.Status -ne "completed") {
    $ready = $false
    Add-Row "The deploy run" "NOT YET" @(
        if ($run.Sha -ne $main) {
            "No deploy run yet for $($main.Substring(0, 7)), the newest commit on main. The newest run: $(Get-DeployText $run)."
        } else {
            Format-Sentence (Get-DeployText $run)
        }
        if ($Wait) {
            "-Wait waited $WaitMinutes min for it (-WaitMinutes sets how long)."
        }
    )
} elseif ($run.Conclusion -ne "success") {
    $ready = $false
    Add-Row "The deploy run" "FAILED" @((Format-Sentence (Get-DeployText $run)), "The site keeps what the last good deploy left.")
} else {
    Add-Row "The deploy run" "passed" @(
        (Format-Sentence (Get-DeployText $run))
        if ($head -ne $run.Sha) {
            "Note: this checkout is at $($head.Substring(0, 7)), not the commit deployed; the versions and the native self-test are this checkout's."
        }
    )
}
Write-Host "    $(Get-LastVerdict)"

Write-Host "==> The versions the pages show"
$versions = "The versions the pages show"
$shown = $null
if (-not $ready) {
    # What the site shows meanwhile, for the report.
    try {
        $shown = Read-ShownVersions
        Add-Row $versions "not run" @("For now the sandbox page shows $($shown.Sandbox) and the Fight page $($shown.Fight).")
    } catch {
        Add-Row $versions "not run" @((Format-Sentence $_.Exception.Message))
    }
} else {
    # A page may show the last version for some minutes after its deploy:
    # with -Wait, look again for a while when the deploy is that fresh.
    $deadline = (Get-Date).AddMinutes(3)
    $fresh = $run -and ((Get-Date).ToUniversalTime() - $run.Changed).TotalMinutes -lt 15
    $said = $false
    while ($true) {
        try {
            $shown = Read-ShownVersions
            $wrong = @(
                Get-VersionProblem "sandbox page" $shown.Sandbox $expected $from $run $unread
                Get-VersionProblem "Fight page" $shown.Fight $expectedFight $fromFight $run $unread
            ) | Where-Object { $_ }
        } catch {
            $wrong = @((Format-Sentence $_.Exception.Message))
        }
        if (-not $wrong -or -not $Wait -or -not $fresh -or (Get-Date) -gt $deadline) {
            break
        }
        if (-not $said) {
            $said = $true
            Write-Host "    waiting for the pages to show $expected and $expectedFight"
        }
        Start-Sleep -Seconds 15
    }
    if ($wrong) {
        $ready = $false
        Add-Row $versions "FAILED" $wrong
    } else {
        Add-Row $versions "passed" @(
            "The sandbox page shows $($shown.Sandbox) ($from), and the Fight page $($shown.Fight) ($fromFight), built on engine $($shown.Engine)."
            if ($shown.Engine -ne $shown.Sandbox) {
                "Note: the Fight page's engine is $($shown.Engine), the sandbox's $($shown.Sandbox): the game's pin is on another engine version."
            }
        )
    }
}
Write-Host "    $(Get-LastVerdict)"

# One of the project's checks of the live site, in its own PowerShell, with
# its output in its log. Its exit code lands in $exits.
$exits = @{}
function Invoke-Play([string]$Name, [string]$Script, [string[]]$Arguments) {
    $log = Join-Path $Out "$Name.log"
    Write-Host "==> $Script $($Arguments -join ' ') (log: $log)"
    $watch = [Diagnostics.Stopwatch]::StartNew()
    & $pwsh -NoProfile -File (Join-Path $PSScriptRoot $Script) @Arguments *> $log
    $exits[$Name] = $LASTEXITCODE
    Write-Host ("    {0} in {1:N0} s" -f $(if ($LASTEXITCODE -eq 0) { "passed" } else { "FAILED" }), $watch.Elapsed.TotalSeconds)
}
function Get-LogLines([string]$Name, [string]$Pattern) {
    $log = Join-Path $Out "$Name.log"
    if (Test-Path -LiteralPath $log) {
        return @(Get-Content -LiteralPath $log | Where-Object { $_ -match $Pattern } | ForEach-Object { $_.Trim() })
    }
    return @()
}
# A play's row: its verdict from its exit code, the lines of its log that
# say what it found, and for one that failed, where to read the rest.
function Add-Play([string]$Name, [string]$Check, [string]$Script, [string[]]$Arguments, [string]$Found, [string]$Wrong) {
    if ($Skip -contains $Name) {
        Add-Row $Check "left out" @("-Skip $Name")
        return
    }
    if (-not $ready) {
        Add-Row $Check "not run" @()
        return
    }
    if ($Browser) {
        $Arguments += @("-Browser", $Browser)
    }
    Invoke-Play $Name $Script $Arguments
    if ($exits[$Name] -eq 0) {
        Add-Row $Check "passed" (Get-LogLines $Name $Found)
        return
    }
    # What the log says went wrong: its lines like $Wrong, and what a report
    # lists under its count of problems.
    $said = [System.Collections.Generic.List[string]]::new()
    $listing = $false
    foreach ($line in Get-LogLines $Name "\S") {
        if ($listing -or $line -match $Wrong) {
            $said.Add($line)
        }
        $listing = $listing -or $line -match "problem\(s\):$"
    }
    if ($said.Count -eq 0) {
        # A check that broke rather than failed: its last words.
        $said.AddRange([string[]]@(Get-LogLines $Name "\S" | Select-Object -Last 4))
    }
    Add-Row $Check "FAILED" (@($said | Select-Object -First 8) + @("See $(Join-Path $Out "$Name.log")"))
}

$parityOut = Join-Path $Out "parity"
$parityArguments = @("-Live", "-Out", $parityOut)
if ($SkipBuild) {
    $parityArguments += "-SkipBuild"
}
if ($Version) {
    $parityArguments += @("-Version", $expected)
}
Add-Play "parity" "The live build simulates as the native one" "parity.ps1" $parityArguments `
    "scenarios match exactly|^Step time" "DIFFERS|\bonly (native|live)$|^FAIL|scenarios match exactly"
$touched = "^Touch on a |^\s+(the first touch|STEP IN) "
Add-Play "sandbox" "The sandbox page starts and plays" "touch_check.ps1" @("-Live", "-Out", $Out) $touched "FAIL: |^Touch on a "
Add-Play "fight" "The Fight page starts and its buttons play" "touch_check.ps1" @("-Fight", "-Live", "-Out", $Out) $touched "FAIL: |^Touch on a "
Add-Play "install" "The page installs as an app" "install_check.ps1" @("-Live", "-Out", (Join-Path $Out "install")) `
    "^The page installs as an app|^\s*The browser (offered|did not offer) to install" "problem\(s\):$"

# What each play's page asked of GoatCounter. A play that says nothing of it
# stopped before its browser opened the page.
$counts = "No visit was counted"
$ran = @($plays | Where-Object { $exits.ContainsKey($_) })
if (-not $ran) {
    # No page was opened: nothing ran, or every play was left out.
    Add-Row $counts $(if ($ready) { "left out" } else { "not run" }) @()
} else {
    $told = @(foreach ($name in $ran) {
            $line = Get-LogLines $name "^Visit counts:" | Select-Object -Last 1
            if ($line) {
                "${name}: $($line -replace '^Visit counts: ', '')"
            } else {
                "${name}: it did not open the page."
            }
        })
    Add-Row $counts $(if ($told -match "FAIL") { "FAILED" } else { "passed" }) $told
}

# The timings the plays measured, kept from check to check.
function Format-Number($Value) {
    return [string]::Format([cultureinfo]::InvariantCulture, "{0:0.##}", $Value)
}
function Read-Number([string]$Text) {
    return [double]::Parse($Text, [cultureinfo]::CurrentCulture)
}
$timing = [ordered]@{
    when = (Get-Date).ToString("yyyy-MM-dd HH:mm"); commit = $(if ($run) { $run.Sha.Substring(0, 7) }); engine = $expected; fight = $expectedFight
    native_step_ms = ""; live_step_ms = ""; sandbox_fps = ""; fight_fps = ""; fight_frame_ms = ""; fight_step_ms = ""; fight_draw_ms = ""
}
if ($exits["parity"] -eq 0) {
    $timing.native_step_ms = Format-Number (Get-Content -Raw -LiteralPath (Join-Path $parityOut "native.json") | ConvertFrom-Json -Depth 16).avg_step_ms
    $timing.live_step_ms = Format-Number (Get-Content -Raw -LiteralPath (Join-Path $parityOut "live.json") | ConvertFrom-Json -Depth 16).avg_step_ms
}
# The last play's line of each: one that failed beside a busy program is
# played again (touch_check.ps1).
if ($exits["sandbox"] -eq 0 -and "$(Get-LogLines 'sandbox' '^Touch on a ' | Select-Object -Last 1)" -match ", (\d+) fps") {
    $timing.sandbox_fps = $Matches[1]
}
$fightLine = "$(Get-LogLines 'fight' '^Touch on a ' | Select-Object -Last 1)"
if ($exits["fight"] -eq 0 -and $fightLine -match ", (\d+) fps.* frame ([\d.,]+) ms on average") {
    $timing.fight_fps = $Matches[1]
    $timing.fight_frame_ms = Format-Number (Read-Number $Matches[2])
    if ($fightLine -match "; a step ([\d.,]+) ms, drawing ([\d.,]+) ms") {
        $timing.fight_step_ms = Format-Number (Read-Number $Matches[1])
        $timing.fight_draw_ms = Format-Number (Read-Number $Matches[2])
    }
}
function Show-Timing($Row) {
    $parts = @(
        if ($Row.live_step_ms) { "self-test step $($Row.live_step_ms) ms live, $($Row.native_step_ms) native" }
        if ($Row.sandbox_fps) { "sandbox $($Row.sandbox_fps) fps" }
        if ($Row.fight_fps) { "Fight page $($Row.fight_fps) fps, frame $($Row.fight_frame_ms) ms$(if ($Row.fight_step_ms) { ", step $($Row.fight_step_ms) ms, drawing $($Row.fight_draw_ms) ms" })" }
    )
    return $parts -join "; "
}
$historyFile = Join-Path $Out "history.csv"
$before = @(if (Test-Path -LiteralPath $historyFile) { Import-Csv -LiteralPath $historyFile }) | Select-Object -Last 1

$report = [System.Collections.Generic.List[string]]::new()
$branch = "$(& git -C $repoRoot rev-parse --abbrev-ref HEAD)".Trim()
$changed = if ($null -ne (& git -C $repoRoot status --porcelain)) { " with changes" } else { "" }
$report.Add("Live check of $site, $(Get-Date -Format 'yyyy-MM-dd HH:mm')")
$report.Add("This checkout ($branch at $($head.Substring(0, 7))$changed) expects engine $expected ($from) and Fight $expectedFight ($fromFight).")
$report.Add("")
foreach ($row in $rows) {
    $report.Add(("  {0,-44} {1}" -f $row.Check, $row.Verdict))
    foreach ($detail in $row.Details) {
        $report.Add("      $detail")
    }
}
$report.Add("")
$measured = Show-Timing ([pscustomobject]$timing)
if ($measured) {
    $report.Add("Timings in headless Edge on this PC, reported and not judged (a busy PC reads slower):")
    $report.Add("  now: $measured")
    if ($before) {
        $report.Add("  the check before ($($before.when), engine $($before.engine), Fight $($before.fight)): $(Show-Timing $before)")
    }
    $report.Add("")
}
$failed = @($rows | Where-Object { $_.Verdict -notin "passed", "left out" })
if ($failed) {
    $named = @($failed | Where-Object { $_.Verdict -ne "not run" } | ForEach-Object {
            "$($_.Check.Substring(0, 1).ToLower())$($_.Check.Substring(1)) ($($_.Verdict.ToLower()))"
        })
    $report.Add("Not passed: $($named -join '; ').$(if (-not $ready) { ' The other checks were not run: the site is not the one this checkout describes.' })")
    if ($rows[0].Verdict -eq "NOT YET" -and -not $Wait) {
        $report.Add("Run it again when the deploy has finished, or with -Wait, which waits for it.")
    }
} else {
    $left = if ($Skip) { ", except those left out ($($Skip -join ', '))" } else { "" }
    $report.Add("The live site is engine $expected with Fight $expectedFight, and every check passed$left.")
    # A whole check's timings are kept for the next one to set its own beside.
    if (-not $Skip) {
        [pscustomobject]$timing | Export-Csv -LiteralPath $historyFile -NoTypeInformation -Append
    }
}
$reportPath = Join-Path $Out "report.txt"
$report | Set-Content -LiteralPath $reportPath
Write-Host ""
$report | ForEach-Object { Write-Host $_ }
Write-Host ""
Write-Host "Report: $reportPath"
if ($failed) {
    exit 1
}
