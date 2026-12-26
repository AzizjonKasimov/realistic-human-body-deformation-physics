<#
.SYNOPSIS
Checks that the browser build simulates exactly like the native one: plays the
self-test natively and in a headless browser and compares every scenario's
numbers. With -Live the browser build is the live site's.

.DESCRIPTION
Builds the native app and the web version (unless -SkipBuild), runs
`realistic_physics.exe --selftest`, serves target\web and opens it with
?selftest in headless Edge (or Chrome), reads window.__selftest over the
DevTools protocol, and lists every scenario whose injuries, blood, tool turn,
or tissue speed differ. Exits 1 on any mismatch. The headless browser keeps
animation frames running, which the app's browser pane stops while it is
hidden. Reports go to output\parity (native.json, web.json, report.txt). The
two self-tests play at once, so each one's step time is a little longer than
alone. It runs on Linux too, where GitHub's computers check the build that goes
live (.github/workflows/cloud-check.yml).

The self-test plays the sandbox's boxer. The game's two fighters have an AI and
skeletons of their own, so it then plays some of their random fights too,
natively and built for the browser (src\bin\fight_digest.rs, in Node, whose
engine is Edge's and Chrome's), and each must end the same to the last bit.

With -Live it plays ?selftest on the live site instead, which GitHub builds
on Linux, and compares it with this checkout's native self-test: run it once
a push to main has deployed (live_check.ps1 runs it with its other checks).
It first reads the version the live page shows, which must be Cargo.toml's,
and says so when the deploy is still running or the page shows another
version. The page counts no visit with ?selftest, and the check's browser
reaches no site but the live one besides. It builds only the native app, and
its reports go to output\parity\live (native.json, live.json, report.txt).

.PARAMETER SkipBuild
Use the existing target\release app and target\web build.

.PARAMETER Live
Compare the live site's self-test with this checkout's native one.

.PARAMETER Version
With -Live, the version the live page should show, such as v0.21, instead of
Cargo.toml's.

.PARAMETER Port
Port to serve the web build on while the check runs.

.PARAMETER Browser
Path to a Chromium browser; Edge or Chrome is found by default.

.PARAMETER TimeoutSeconds
How long to wait for the browser self-test.

.PARAMETER Out
Where the reports go, instead of output\parity (output\parity\live with
-Live).

.EXAMPLE
.\tools\parity.ps1
Builds both, plays both self-tests, and compares them.

.EXAMPLE
.\tools\parity.ps1 -Live
Plays the live site's self-test and compares it with the native one.
#>
param(
    [switch]$SkipBuild,
    [switch]$Live,
    [string]$Version = "",
    [int]$Port = 8090,
    [string]$Browser = "",
    [int]$TimeoutSeconds = 300,
    [string]$Out = ""
)

. "$PSScriptRoot\common.ps1"
. "$PSScriptRoot\headless.ps1"
. "$PSScriptRoot\live_site.ps1"

if ($Version -and -not $Live) {
    throw "-Version says what the live page should show: add -Live."
}
$repoRoot = Get-RepoRoot
if (-not $Out) {
    $Out = Join-Path $repoRoot $(if ($Live) { "output/parity/live" } else { "output/parity" })
}
New-Item -ItemType Directory -Force $Out | Out-Null
$nativeReport = Join-Path $Out "native.json"
$webReport = Join-Path $Out $(if ($Live) { "live.json" } else { "web.json" })
$reportPath = Join-Path $Out "report.txt"
# What the browser's side is called in the report.
$side = if ($Live) { "live" } else { "browser" }

# Waits for the self-test the page is playing and returns window.__selftest
# as JSON.
function Wait-SelfTest($Page) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ($true) {
        Start-Sleep -Seconds 1
        $result = Invoke-Cdp $Page "Runtime.evaluate" @{
            expression    = "window.__selftest ? JSON.stringify(window.__selftest) : ''"
            returnByValue = $true
        }
        if ($result.result.value) {
            return $result.result.value
        }
        if ((Get-Date) -gt $deadline) {
            $status = Invoke-Cdp $Page "Runtime.evaluate" @{
                expression    = "document.getElementById('status').textContent"
                returnByValue = $true
            }
            throw "The browser self-test did not finish in $TimeoutSeconds s (status: $($status.result.value))."
        }
    }
}

# Plays ?selftest on the local web build in a headless browser and returns
# window.__selftest as JSON.
function Invoke-WebSelfTest {
    $siteDir = Join-Path $repoRoot "target/web"
    if (-not (Test-Path -LiteralPath (Join-Path $siteDir "index.html"))) {
        throw "No web build in $siteDir; run without -SkipBuild."
    }
    $server = $null
    $page = $null
    try {
        # Only Windows gives a program started so a window, to be hidden.
        $hidden = if ($IsWindows) { @{ WindowStyle = "Hidden" } } else { @{} }
        $server = Start-Process pwsh -PassThru @hidden -ArgumentList @(
            "-NoProfile", "-File", (Join-Path $PSScriptRoot "serve_web.ps1"), "-Port", $Port, "-Root", $siteDir
        )
        $url = "http://localhost:$Port/"
        $deadline = (Get-Date).AddSeconds(20)
        while ($true) {
            try {
                Invoke-WebRequest -Uri $url -Method Head -TimeoutSec 2 | Out-Null
                break
            } catch {
                if ($server.HasExited -or (Get-Date) -gt $deadline) {
                    throw "The web server did not start on port $Port (is the port taken? try -Port)."
                }
                Start-Sleep -Milliseconds 200
            }
        }

        $page = Start-HeadlessBrowser $Browser "parity"
        Invoke-Cdp $page "Page.navigate" @{ url = "$($url)?selftest" } | Out-Null
        return Wait-SelfTest $page
    } finally {
        Stop-HeadlessBrowser $page
        if ($server -and -not $server.HasExited) {
            Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue
        }
    }
}

# Plays ?selftest on the live site in a headless browser that reaches no
# other site. Returns the version the page showed there, window.__selftest
# as JSON (nothing when that version is not `$Expected`: another version's
# self-test says nothing of this checkout), and what the page asked of
# GoatCounter.
function Invoke-LiveSelfTest([string]$Expected) {
    $played = [pscustomobject]@{ Shown = ""; Json = ""; Visits = $null }
    $page = $null
    try {
        $page = Start-HeadlessBrowser $Browser "parity" (Get-LiveSiteOnlyArguments)
        Block-VisitCounts $page
        Invoke-Cdp $page "Page.navigate" @{ url = "$(Get-LiveSiteUrl)?selftest" } | Out-Null
        $deadline = (Get-Date).AddSeconds(60)
        while (-not $played.Shown) {
            Start-Sleep -Milliseconds 250
            try {
                $played.Shown = Invoke-PageScript $page "const shown = document.querySelector('.version'); return shown && document.readyState !== 'loading' ? shown.textContent.trim() : '';"
            } catch {
                # The page was still being replaced.
            }
            if (-not $played.Shown -and (Get-Date) -gt $deadline) {
                throw "The live page did not load within 60 s."
            }
        }
        if ($played.Shown -eq $Expected) {
            $played.Json = Wait-SelfTest $page
        }
        return $played
    } finally {
        if ($page -and $page.PSObject.Properties["VisitCounts"]) {
            $played.Visits = Get-VisitCountReport $page
            # A check that ends here says it now; one that goes on, in its report.
            if (-not $played.Json) {
                Write-Host $played.Visits.Line
            }
        }
        Stop-HeadlessBrowser $page
    }
}

# Ends a live check that cannot go on, with why in the report.
function Stop-LiveCheck([string]$Why) {
    [IO.File]::WriteAllLines($reportPath, @("FAIL: $Why"))
    Write-Host ""
    Write-Host "FAIL: $Why"
    Write-Host "Report in $Out"
    exit 1
}

if ($Live) {
    # The live page must show this checkout's version before anything is
    # built or compared: a deploy still running, or a page that shows another
    # version, is said in a line instead of in a list of differing scenarios.
    $expected = if ($Version) { ConvertTo-VersionLabel $Version } else { Get-VersionLabel }
    $from = if ($Version) { "-Version" } else { "Cargo.toml" }
    # Why the live page shows another version than expected, or "".
    function Get-LiveVersionProblem([string]$Shown) {
        if ($Shown -eq $expected) {
            return ""
        }
        $run = $null
        $unread = ""
        try {
            $run = Get-DeployRun
        } catch {
            $unread = $_.Exception.Message
        }
        return Get-VersionProblem "sandbox page" $Shown $expected $from $run $unread
    }
    Write-Host "==> The live site, $(Get-LiveSiteUrl)"
    $shown = Get-ShownVersion (Read-LivePage (Get-LiveSiteUrl))
    $problem = Get-LiveVersionProblem $shown
    if ($problem) {
        Stop-LiveCheck $problem
    }
    Write-Host "It shows $shown, as $from says."
}

if (-not $SkipBuild) {
    Invoke-Cargo -Arguments @("build", "--release", "--bin", "realistic_physics") -Label "Build native app (Release)"
    if (-not $Live) {
        & (Join-Path $PSScriptRoot "build_web.ps1")
    }
}

# Plays the game's random fights 1 to `$GameFights`, natively and built for the
# browser, all at once, and returns each with both fingerprints and step times.
$GameFights = 4
$GameFightSteps = 900
function Invoke-GameFights {
    $native = Join-Path $repoRoot "target/release/fight_digest$(if ($IsWindows) { '.exe' })"
    $built = Join-Path $repoRoot "target/wasm32-unknown-unknown/release/fight_digest.wasm"
    if (-not $SkipBuild -or -not (Test-Path -LiteralPath $native) -or -not (Test-Path -LiteralPath $built)) {
        Invoke-Cargo -Arguments @("build", "--release", "--bin", "fight_digest") -Label "Build the game's fights natively (Release)"
        Invoke-Cargo -Arguments @("build", "--release", "--target", "wasm32-unknown-unknown", "--bin", "fight_digest") `
            -Label "Build the game's fights for the browser (wasm32, Release)"
    }
    if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
        throw "The game's fights play in Node, which is not here (https://nodejs.org)."
    }
    $player = Join-Path $PSScriptRoot "fight_digest.mjs"
    $jobs = foreach ($seed in 1..$GameFights) {
        Start-ThreadJob -ThrottleLimit (2 * $GameFights) {
            $here = "$(& $using:native $using:seed $using:GameFightSteps)" -split " "
            if ($LASTEXITCODE -ne 0) { throw "The game's fight $using:seed failed natively." }
            [pscustomobject]@{ Seed = $using:seed; In = "native"; Digest = $here[0]; Ms = [double]$here[1] }
        }
        Start-ThreadJob -ThrottleLimit (2 * $GameFights) {
            $there = "$(& node $using:player $using:built $using:seed $using:GameFightSteps)" -split " "
            if ($LASTEXITCODE -ne 0) { throw "The game's fight $using:seed failed built for the browser." }
            [pscustomobject]@{ Seed = $using:seed; In = "browser"; Digest = $there[0]; Ms = [double]$there[1] }
        }
    }
    return $jobs | Receive-Job -Wait -AutoRemoveJob
}

$app = Join-Path $repoRoot "target/release/realistic_physics$(if ($IsWindows) { '.exe' })"
if (-not (Test-Path -LiteralPath $app)) {
    throw "No native build at $app; run without -SkipBuild."
}
Write-Host ""
Write-Host "==> Native self-test, while the browser plays its own"
$nativeTest = Start-ThreadJob {
    # Without what a computer with no sound card says of it, which would come
    # back from the job as errors.
    $printed = (& $using:app --selftest 2>$null | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $printed.StartsWith("{")) {
        throw "The native self-test failed: $printed"
    }
    $printed
}

Write-Host ""
$visits = $null
if ($Live) {
    Write-Host "==> Live self-test (headless, $(Get-LiveSiteUrl)?selftest)"
    $played = Invoke-LiveSelfTest $expected
    if (-not $played.Json) {
        # The browser was handed another page than the one read above.
        Stop-LiveCheck (Get-LiveVersionProblem $played.Shown)
    }
    $webJson = $played.Json
    $visits = $played.Visits
} else {
    Write-Host "==> Browser self-test (headless, http://localhost:$Port/?selftest)"
    $webJson = Invoke-WebSelfTest
}
[IO.File]::WriteAllText($webReport, $webJson)
$nativeJson = Receive-Job $nativeTest -Wait -AutoRemoveJob
[IO.File]::WriteAllText($nativeReport, $nativeJson)

$native = $nativeJson | ConvertFrom-Json -Depth 16
$web = $webJson | ConvertFrom-Json -Depth 16
$fields = @("in_band", "bones", "ribs", "skin", "muscle", "bruises", "fluid", "blood_loss", "max_tool_turn", "fastest_tissue")
$lines = [System.Collections.Generic.List[string]]::new()
if ($Live) {
    $lines.Add("The live site, $(Get-LiveSiteUrl) ($expected), against the native self-test of this checkout ($((Get-HeadCommit).Substring(0, 7))):")
}
$mismatched = 0
$names = @($native.scenarios.name) + @($web.scenarios.name) | Select-Object -Unique
foreach ($name in $names) {
    $a = $native.scenarios | Where-Object { $_.name -eq $name }
    $b = $web.scenarios | Where-Object { $_.name -eq $name }
    if (-not $a -or -not $b) {
        $mismatched++
        $lines.Add(("{0,-28} only {1}" -f $name, $(if ($a) { "native" } else { $side })))
        continue
    }
    $differences = foreach ($field in $fields) {
        if ("$($a.$field)" -ne "$($b.$field)") {
            "$field $($a.$field) native, $($b.$field) $side"
        }
    }
    if ($differences) {
        $mismatched++
        $lines.Add(("{0,-28} DIFFERS: {1}" -f $name, ($differences -join "; ")))
    } else {
        $lines.Add(("{0,-28} same" -f $name))
    }
}
$lines.Add("")
$lines.Add(("{0} of {1} scenarios match exactly." -f ($names.Count - $mismatched), $names.Count))
$lines.Add(("Step time: native {0:N2} ms on average ({1:N2} max), {4} {2:N2} ms ({3:N2} max)." -f `
    $native.avg_step_ms, $native.max_step_ms, $web.avg_step_ms, $web.max_step_ms, $side))
$lines.Add(("Self-test in band: native {0}, {2} {1}." -f $native.passed, $web.passed, $side))
if (-not $Live) {
    Write-Host ""
    Write-Host "==> $GameFights of the game's random fights, natively and built for the browser"
    $fights = Invoke-GameFights | Group-Object Seed | Sort-Object { [int]$_.Name }
    $apart = 0
    foreach ($fight in $fights) {
        $here, $there = "native", "browser" | ForEach-Object { $in = $_; $fight.Group | Where-Object In -eq $in }
        if ($here.Digest -ne $there.Digest) {
            $apart++
            $lines.Add("the game's fight $($fight.Name)       DIFFERS: ends $($here.Digest) native, $($there.Digest) browser")
        }
    }
    $mismatched += $apart
    $times = $fights.Group | Group-Object In -AsHashTable
    $lines.Add("$($GameFights - $apart) of $GameFights of the game's fights match exactly, $GameFightSteps steps each.")
    $lines.Add(("The game's step time, all at once: native {0:N2} ms on average, browser {1:N2} ms." -f `
        ($times.native.Ms | Measure-Object -Average).Average, ($times.browser.Ms | Measure-Object -Average).Average))
}
if ($visits) {
    $lines.Add($visits.Line)
}
[IO.File]::WriteAllLines($reportPath, $lines)
Write-Host ""
$lines | ForEach-Object { Write-Host $_ }
Write-Host "Reports in $Out"
if ($mismatched -gt 0 -or ($visits -and $visits.Problems.Count -gt 0)) {
    exit 1
}
