<#
.SYNOPSIS
Plays the browser build on a phone-sized screen with real touch input, in a
headless browser: a first touch on the chest, then a swipe through the body.

.DESCRIPTION
Serves target\web (building it first unless -SkipBuild) and opens it in
headless Edge (or Chrome) emulating a phone with a touch screen, taps Start,
and plays touches over the DevTools protocol, which reach the page as a
finger's do. It checks that the first touch on the chest takes the hammer up
without striking the body (as the app's first touch, which grows the buttons
to finger size, once blew the chest apart), that a swipe into the belly
then strikes it (the page counts the sledgehammer's first blow), and that the
page logs no errors. A screenshot after each goes to output\touch_check, to
see where the hammer is and what the swipe did. Exits 1 on a failure.

It also says how much of the processor other programs used meanwhile. A play
that failed beside a film render or a build says little of the page, so it
does not count: the check waits until the PC is quiet, 10 minutes at most, and
plays once more (tools\quiet_pc.ps1).

The headless browser keeps animation frames running at full rate, which the
app's browser pane does not while it is hidden, so this works whether or not
the pane shows.

.PARAMETER Size
The phone's screen in CSS pixels, WIDTHxHEIGHT.

.PARAMETER SkipBuild
Use the existing target\web build.

.PARAMETER Port
Port to serve the web build on while the check runs.

.PARAMETER Browser
Path to a Chromium browser; Edge or Chrome is found by default.

.EXAMPLE
.\tools\touch_check.ps1
Builds the web version and plays the touches on a 390x844 phone.

.PARAMETER Fight
Play the site's Fight page (fight/) instead, as built with build_web.ps1 -Fight
(so it implies -SkipBuild): tap Start, tap LEFT with a real finger, then
hold D on the keyboard, and then LEFT under a finger, each of which must
carry the fighter farther than one step does (a friend's right arrow first
takes the right fighter and steps it back to its edge of the ring, where it
then stands still, so the computer opponent's steps cannot take the room; the
page must count fight-two-players for it); then hold RIGHT and tap PUNCH with
a second finger while it is held, tap KICK, and hold BLOCK. It checks the steps,
that the page counted each kind of move (fight-step, fight-punch, fight-kick,
fight-block), and that it logged no
errors, and prints the frame cost the page measured (?stats). Last it starts
three new fights with R, as FIGHT AGAIN and another opponent do, and prints the
longest the page stood still between two frames at each, beside the longest
while fighting: over 0.2 s at all three (more with -Slowdown) fails, since a
new fight's fighters are copied, not built again (before 2026-12-22 they were,
and the page stood still for 0.6 s on this PC and 3 to 5 s with -Slowdown 4).
The game tells the page where its buttons are (window.__fightButtons) and
where each fighter stands (window.__fightStands, since Fight v0.8.2).

.PARAMETER Minutes
With -Fight, keep playing the left fighter for this many minutes after the
moves above, as a busy player does (steps in and out, punches, kicks and
blocks, a punch thrown while stepping in), and print what the page measured over each
10 s: the frame rate, the frame cost on average and at most in 19 of 20
frames, the share of frames slower than a 60 Hz screen's 16.7 ms, and the
page's memory; then the first minute against the last, to see whether a long
fight gets slower. A bout of three rounds of 30 seconds and its rests lasts about
two minutes; once it is over the player presses KEEP FIGHTING, and the fight goes
on. Each second's numbers go to output\touch_check\long_play.csv.

.PARAMETER Slowdown
Runs the page's main thread this many times slower (the DevTools CPU
throttling), as a slower phone, or one heat has slowed down, would.

.PARAMETER Phone
With -Fight, play on a real Android phone instead of headless Edge: Chrome on
the phone opens the Fight page this PC serves (adb reverse), and the touches
and timings go over Chrome's DevTools, which adb forwards to this PC. adb must
reach the phone (its cable, or Wireless debugging), and the phone must stay
unlocked with its screen on. With -Minutes it also reads, every 10 s, the
phone's thermal status (0 none, 1 light, 2 moderate, 3 severe), its chip's
and skin's temperatures, and its fastest cores' clock and the most they may
run at, which drops as the phone slows itself down to cool.

.PARAMETER Serial
The phone, as `adb devices` lists it, when adb reaches more than one.

.PARAMETER ProfileFor
With -Minutes, run the browser's own sampling profiler over this many
seconds of the play, from -ProfileFrom seconds in (30 by default), and print
the functions it found running most often, the game's own by name; the
whole profile goes to output\touch_check\long_play.cpuprofile, which Chrome's
DevTools opens (Performance, Load profile). Works on a phone too.

.PARAMETER Watch
With -Phone, touch nothing: the person holding the phone taps Start and
plays, and the tool only measures for -Minutes once the fight has started.

.PARAMETER Live
Play the live site instead of a local build, once a push to main has deployed
(live_check.ps1 runs it with its other checks): the sandbox's touches, or with
-Fight the Fight page's buttons. The live site counts its visits, so the
headless browser can look up no address but the live site's own, and DevTools
blocks GoatCounter's besides (two locks, each tried before the page opens);
the check fails if a request got through or the page asked another site for
anything. It ends with a line that starts "Visit counts:".

.PARAMETER Out
Where the screenshots and tables go, instead of output\touch_check.

.EXAMPLE
.\tools\touch_check.ps1 -Size 844x390 -SkipBuild
The same on a phone held sideways.

.EXAMPLE
.\tools\touch_check.ps1 -Fight -Live
The live Fight page's buttons under real fingers, without counting a visit.

.EXAMPLE
.\tools\build_web.ps1 -Fight ..\realistic_physics_fight; .\tools\touch_check.ps1 -Fight
The Fight page's buttons under real fingers on a 390x844 phone.

.EXAMPLE
.\tools\touch_check.ps1 -Fight -Minutes 4 -Slowdown 2
A whole bout on a phone twice as slow as this PC, its frame cost every 10 s.

.EXAMPLE
.\tools\touch_check.ps1 -Fight -Phone -Minutes 5
A whole bout on the real phone adb reaches, with its heat every 10 s.
#>
param(
    [string]$Size = "390x844",
    [switch]$SkipBuild,
    [int]$Port = 8093,
    [string]$Browser = "",
    [switch]$Fight,
    [double]$Minutes = 0,
    [double]$Slowdown = 1,
    [switch]$Phone,
    [string]$Serial = "",
    [switch]$Watch,
    # More of the Fight page's address after its ?stats, such as "level=2".
    [string]$Query = "",
    [double]$ProfileFor = 0,
    [double]$ProfileFrom = 30,
    [switch]$Live,
    [string]$Out = "",
    # Set by the script itself: the play after one beside busy programs.
    [switch]$Again
)

. "$PSScriptRoot\common.ps1"
. "$PSScriptRoot\headless.ps1"
. "$PSScriptRoot\live_site.ps1"
. "$PSScriptRoot\quiet_pc.ps1"

$repoRoot = Get-RepoRoot
if (-not $Out) {
    $Out = Join-Path $repoRoot "output\touch_check"
}
New-Item -ItemType Directory -Force $Out | Out-Null
$width, $height = $Size -split "[xX]" | ForEach-Object { [int]$_ }
if (-not $width -or -not $height) {
    throw "-Size should look like 390x844."
}
if ($Phone -and -not $Fight) {
    throw "-Phone plays the Fight page: add -Fight."
}
if ($Watch -and -not ($Phone -and $Minutes -gt 0)) {
    throw "-Watch measures a person's play on a phone: add -Phone and -Minutes."
}
if ($Live -and $Phone) {
    throw "-Live plays in the headless browser, where the check keeps itself out of the site's visit counts: leave -Phone out."
}
$siteDir = Join-Path $repoRoot "target\web"
if (-not $Live) {
    if (-not $SkipBuild -and -not $Fight) {
        & (Join-Path $PSScriptRoot "build_web.ps1")
    }
    if (-not (Test-Path -LiteralPath (Join-Path $siteDir "index.html"))) {
        throw "No web build in $siteDir; run without -SkipBuild."
    }
}

$problems = [System.Collections.Generic.List[string]]::new()
$errors = [System.Collections.Generic.List[string]]::new()
# The Fight page's frame cost, as its ?stats measured it.
$frameCost = $null

# Fingers on the screen after a change: each @{ x; y; id }, in CSS pixels.
# A touchStart with one more finger than before puts it down, and a touchEnd
# lists the fingers still down.
function Send-Fingers([string]$Type, [object[]]$Fingers) {
    $points = @($Fingers | ForEach-Object { @{ x = $_.x; y = $_.y; id = $_.id; radiusX = 6; radiusY = 6; force = 1 } })
    Invoke-Cdp $page "Input.dispatchTouchEvent" @{ type = $Type; touchPoints = $points } | Out-Null
}

# One finger, put down, moved, or lifted at (X, Y) in CSS pixels.
function Send-Touch([string]$Type, [double]$X, [double]$Y) {
    # @() keeps a list of one finger, or of none once it lifts, a list.
    $points = @(if ($Type -ne "touchEnd") { @{ x = $X; y = $Y; id = 1; radiusX = 6; radiusY = 6; force = 1 } })
    Invoke-Cdp $page "Input.dispatchTouchEvent" @{ type = $Type; touchPoints = $points } | Out-Null
}

# Waits while the page keeps drawing frames.
function Wait-Page([double]$Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Milliseconds 100
        Invoke-PageScript $page "return true;" | Out-Null
    }
}

# What the page counted so far (web/analytics.js), by name.
function Get-Counted {
    return @(Invoke-PageScript $page "return (window.__analytics || []).map(event => event.name);")
}

# Starts three new fights with R, and returns the longest the page stood still
# between two frames at each (Starts) and in the second before them (Fighting),
# in milliseconds.
function Measure-NewFights {
    Invoke-PageScript $page @"
let last = performance.now();
window.__gaps = [];
const frame = () => {
  if (!window.__gaps) { return; }
  const now = performance.now();
  window.__gaps.push(now - last);
  last = now;
  requestAnimationFrame(frame);
};
requestAnimationFrame(frame);
return true;
"@ | Out-Null
    # Read two frames on, so that the frame that ended a freeze is counted.
    $longest = "await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))); return Math.max(...window.__gaps.splice(0));"
    Wait-Page 1
    $fighting = [double](Invoke-PageScript $page $longest)
    $starts = foreach ($fight in 1..3) {
        Send-Key "keyDown" "r" "KeyR" 82
        Send-Key "keyUp" "r" "KeyR" 82
        Wait-Page 0.8
        [double](Invoke-PageScript $page $longest)
    }
    Invoke-PageScript $page "window.__gaps = null; return true;" | Out-Null
    return @{ Fighting = $fighting; Starts = @($starts) }
}

# -Minutes: plays the Fight page's left fighter as a busy player does for that
# long, and every 10 s takes what the page measured of its frames since: how
# many it drew, how long the game took over each (input, simulation steps,
# and drawing), and the page's memory. Prints a line for each 10 s and
# returns the lines' numbers.
function Invoke-LongPlay {
    # Each frame's start and how long the game took over it, from here on,
    # with what the game said of it where it says (the Fight page's
    # fight_frame since Fight v0.7.5): the fight's steps it ran, and the
    # milliseconds stepping and drawing.
    Invoke-PageScript $page @"
const raf = window.requestAnimationFrame.bind(window);
window.__frames = [];
window.requestAnimationFrame = function (callback) {
  return raf(function (time) {
    window.__fightLastFrame = null;
    const begin = performance.now();
    callback(time);
    const spent = window.__fightLastFrame || [null, null, null];
    window.__frames.push([begin, performance.now() - begin, spent[0], spent[1], spent[2]]);
  });
};
return true;
"@ | Out-Null
    $take = @"
const frames = window.__frames;
window.__frames = [];
let wasm = null, heap = null, sounds = null;
try { wasm = wasm_memory.buffer.byteLength; } catch (error) {}
try { heap = performance.memory.usedJSHeapSize; } catch (error) {}
try { sounds = playbacks.length; } catch (error) {}
return { frames: frames, wasm: wasm, heap: heap, sounds: sounds };
"@
    Invoke-PageScript $page $take | Out-Null
    $rows = [System.Collections.Generic.List[object]]::new()
    # Every frame: when it began and how long the game took over it, in
    # milliseconds, and what the game said of it.
    $everyFrame = [System.Collections.Generic.List[string]]::new()
    $everyFrame.Add("began_ms,work_ms,steps,stepping_ms,drawing_ms")
    $started = Get-Date
    # When the next 10 s are up; in a table, since the blocks below run in
    # scopes of their own.
    $clock = @{ next = 10 }
    Write-Host ""
    Write-Host ("Playing for {0} min on a {1} phone{2}; every 10 s: frames a second, the game's time over a frame on average and in 19 of 20, frames over 16.7 ms, memory:" -f $Minutes, $Size, $(if ($Slowdown -gt 1) { ", the page $Slowdown times slower" }))
    # Takes the frames since the last call, once 10 s are up.
    $measure = {
        $seconds = ((Get-Date) - $started).TotalSeconds
        if ($seconds -lt $clock.next) {
            return
        }
        $clock.next = [Math]::Floor($seconds / 10) * 10 + 10
        $taken = Invoke-PageScript $page $take
        $frames = @($taken.frames)
        if ($frames.Count -lt 2) {
            return
        }
        foreach ($frame in $frames) {
            $everyFrame.Add(("{0:F2},{1:F2},{2},{3},{4}" -f $frame[0], $frame[1], $frame[2], $frame[3], $frame[4]))
        }
        $span = ($frames[-1][0] - $frames[0][0]) / 1000
        $costs = @($frames | ForEach-Object { [double]$_[1] } | Sort-Object)
        $row = [pscustomobject]@{
            Seconds   = [Math]::Round($seconds)
            Fps       = [Math]::Round(($frames.Count - 1) / [Math]::Max($span, 0.001), 1)
            AvgMs     = [Math]::Round(($costs | Measure-Object -Average).Average, 2)
            P95Ms     = [Math]::Round($costs[[Math]::Min($costs.Count - 1, [Math]::Floor($costs.Count * 0.95))], 2)
            MaxMs     = [Math]::Round($costs[-1], 2)
            Over16Pct = [Math]::Round(100 * @($costs | Where-Object { $_ -gt 16.7 }).Count / $costs.Count, 1)
            # How much of the time the game kept the page's main thread busy:
            # near 100% the screen can show no more frames.
            BusyPct   = [Math]::Round(100 * (($costs | Measure-Object -Sum).Sum / 1000) / [Math]::Max($span, 0.001), 1)
            # What the game said of its frames: steps a frame, a step's time,
            # and drawing's time a frame; and how fast the fight went, as a
            # share of its own speed of 60 steps a second (under 100% a
            # slow phone's frames let time go, `pacing.rs` in the game).
            StepsPerFrame = $null
            StepMs    = $null
            DrawMs    = $null
            SpeedPct  = $null
            WasmMb    = if ($taken.wasm) { [Math]::Round($taken.wasm / 1MB, 1) } else { $null }
            HeapMb    = if ($taken.heap) { [Math]::Round($taken.heap / 1MB, 1) } else { $null }
            Sounds    = $taken.sounds
            # On a phone: how hot it is, and its fastest cores' clock and the
            # most they may run at now.
            Heat      = $null
            ChipC     = $null
            SkinC     = $null
            FastGhz   = $null
            FastMaxGhz = $null
        }
        $said = @($frames | Where-Object { $null -ne $_[2] })
        $split = ""
        if ($said.Count -gt 0) {
            $stepCount = ($said | ForEach-Object { [double]$_[2] } | Measure-Object -Sum).Sum
            $row.StepsPerFrame = [Math]::Round($stepCount / $said.Count, 2)
            if ($stepCount -gt 0) {
                $row.StepMs = [Math]::Round((($said | ForEach-Object { [double]$_[3] } | Measure-Object -Sum).Sum) / $stepCount, 2)
            }
            $row.DrawMs = [Math]::Round((($said | ForEach-Object { [double]$_[4] } | Measure-Object -Average).Average), 2)
            $row.SpeedPct = [Math]::Round(100 * $stepCount / 60 / [Math]::Max($span, 0.001))
            $split = "; a step {0:N1} ms x {1:N2} a frame, drawing {2:N1} ms; fight at {3}% speed" -f $row.StepMs, $row.StepsPerFrame, $row.DrawMs, $row.SpeedPct
        }
        $heat = ""
        if ($Phone) {
            $now = Get-PhoneHeat $page
            # The last group of cores is a phone's fastest.
            $fastest = $now.Cores | Select-Object -Last 1
            $row.Heat, $row.ChipC, $row.SkinC = $now.Status, $now.Chip, $now.Skin
            if ($fastest) {
                $row.FastGhz, $row.FastMaxGhz = $fastest.Ghz, $fastest.MaxGhz
            }
            $heat = "; heat {0}, chip {1} C, skin {2} C, fast cores {3} GHz of {4}" -f $row.Heat, $row.ChipC, $row.SkinC, $row.FastGhz, $row.FastMaxGhz
        }
        $rows.Add($row)
        & $sampleCpu
        Write-Host ("  {0,4} s  {1,5:N1} fps  frame {2,5:N1} ms, {3,5:N1} in 19 of 20, {4,5:N1} at most; {5,4:N0}% over 16.7 ms; busy {6,3:N0}%{7}; wasm {8} MB, JS {9} MB, sound players {10}{11}" -f `
                $row.Seconds, $row.Fps, $row.AvgMs, $row.P95Ms, $row.MaxMs, $row.Over16Pct, $row.BusyPct, $split, $row.WasmMb, $row.HeapMb, $row.Sounds, $heat)
    }
    # A tap on a button, or a button held while a second finger taps
    # another; then the fight goes on for a while.
    $tap = {
        param([string]$Name, [double]$Then)
        Send-Fingers "touchStart" @(Get-Finger $Name 1)
        Wait-Page 0.12
        Send-Fingers "touchEnd" @()
        Wait-Page $Then
        & $measure
    }
    $holdAndTap = {
        param([string]$Hold, [double]$For, [string]$Tap)
        $held = Get-Finger $Hold 1
        Send-Fingers "touchStart" @($held)
        Wait-Page ($For * 0.5)
        if ($Tap) {
            Send-Fingers "touchStart" @($held, (Get-Finger $Tap 2))
            Wait-Page 0.12
            Send-Fingers "touchStart" @($held)
        }
        Wait-Page ($For * 0.5)
        Send-Fingers "touchEnd" @()
        Wait-Page 0.3
        & $measure
    }
    # -ProfileFor: Chrome's own sampling profiler over that many seconds of the
    # play, from -ProfileFrom seconds in.
    $profiling = @{ started = $false; done = $false }
    $sampleCpu = {
        $seconds = ((Get-Date) - $started).TotalSeconds
        if ($ProfileFor -le 0 -or $profiling.done) {
            return
        }
        if (-not $profiling.started -and $seconds -ge $ProfileFrom) {
            Invoke-Cdp $page "Profiler.enable" | Out-Null
            Invoke-Cdp $page "Profiler.setSamplingInterval" @{ interval = 250 } | Out-Null
            Invoke-Cdp $page "Profiler.start" | Out-Null
            $profiling.started = $true
            Write-Host ("  profiling {0} s from {1:N0} s in" -f $ProfileFor, $seconds)
        } elseif ($profiling.started -and $seconds -ge $ProfileFrom + $ProfileFor) {
            $taken = Invoke-Cdp $page "Profiler.stop"
            $profiling.done = $true
            $file = Join-Path $out "long_play.cpuprofile"
            [IO.File]::WriteAllText($file, ($taken.profile | ConvertTo-Json -Depth 100 -Compress))
            Show-Profile $taken.profile $file
        }
    }
    $round = 0
    while ($Watch -and ((Get-Date) - $started).TotalMinutes -lt $Minutes) {
        Start-Sleep -Milliseconds 500
        & $measure
    }
    while (-not $Watch -and ((Get-Date) - $started).TotalMinutes -lt $Minutes) {
        & $tap "right1" 0.6
        & $tap "punch1" 0.5
        & $tap "punch1" 0.6
        & $holdAndTap "right1" 0.6 "punch1"
        & $tap "kick1" 0.8
        & $tap "block1" 0.3
        if ($round % 3 -eq 2) {
            & $tap "left1" 0.6
        }
        # The bout is over, and its card stands there with the button.
        $keep = Invoke-PageScript $page "return (window.__fightButtons || []).find(button => button.name === 'keep') || null;"
        if ($keep) {
            $buttons["keep"] = @{ x = $keep.x + $keep.w / 2; y = $keep.y + $keep.h / 2 }
            & $tap "keep" 0.6
        }
        $round++
    }
    & $measure
    $csv = Join-Path $out "long_play.csv"
    $rows | Export-Csv -LiteralPath $csv -NoTypeInformation
    $framesCsv = Join-Path $out "long_play_frames.csv"
    [IO.File]::WriteAllLines($framesCsv, $everyFrame)
    Write-Host "wrote $csv and $framesCsv"
    return $rows
}

# Prints the functions a CPU profile (DevTools' Profiler.stop) found running
# most often, by their own time without what they called, with their share
# of all samples; the whole profile, in `$File`, opens in Chrome's DevTools
# (Performance, Load profile).
function Show-Profile($Taken, [string]$File) {
    $total = ($Taken.nodes | Measure-Object -Property hitCount -Sum).Sum
    $spanMs = ($Taken.endTime - $Taken.startTime) / 1000
    $byName = @{}
    foreach ($node in $Taken.nodes) {
        if (-not $node.hitCount) {
            continue
        }
        $name = $node.callFrame.functionName
        if (-not $name) {
            $name = "(" + ($node.callFrame.url -replace '^.*/', '') + ")"
        }
        $byName[$name] = ($byName[$name] ?? 0) + $node.hitCount
    }
    Write-Host ("  the {0:N0} samples over {1:N1} s, by the function each found running (wrote {2}):" -f $total, ($spanMs / 1000), $File)
    $byName.GetEnumerator() | Sort-Object Value -Descending | Select-Object -First 30 | ForEach-Object {
        Write-Host ("    {0,5:N1}%  {1}" -f (100 * $_.Value / [Math]::Max($total, 1)), $_.Key)
    }
}

function Save-Screenshot([string]$Name) {
    $shot = Invoke-Cdp $page "Page.captureScreenshot" @{ format = "png" }
    $path = Join-Path $out $Name
    [IO.File]::WriteAllBytes($path, [Convert]::FromBase64String($shot.data))
    Write-Host "wrote $path"
}

$server = $null
$page = $null
# -Live: what the page asked of GoatCounter (Get-VisitCountReport).
$visits = $null
try {
    if ($Live) {
        $url = Get-LiveSiteUrl
    } else {
        $server = Start-Process pwsh -PassThru -WindowStyle Hidden -ArgumentList @(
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
    }

    # The Fight page measures its own frames with ?stats (window.__perf).
    $pageUrl = if ($Fight) { $url + "fight/?stats" + $(if ($Query) { "&$Query" }) } else { $url }
    if ($Fight -and -not $Live -and -not (Test-Path -LiteralPath (Join-Path $siteDir "fight\index.html"))) {
        throw "No Fight page in $siteDir; build it with .\tools\build_web.ps1 -Fight <the game's checkout>."
    }
    # A phone plays on its own processor.
    $before = if ($IsWindows -and -not $Phone) { Get-ProcessorTime }
    $page = if ($Phone) {
        Start-PhoneBrowser $Serial $pageUrl $Port
    } else {
        Start-HeadlessBrowser $Browser "touch" $(if ($Live) { Get-LiveSiteOnlyArguments })
    }
    $page.OnEvent = {
        param($message)
        $params = $message.params
        if ($message.method -eq "Runtime.exceptionThrown") {
            $errors.Add("exception: $($params.exceptionDetails.text) $($params.exceptionDetails.exception.description)")
        } elseif ($message.method -eq "Runtime.consoleAPICalled" -and $params.type -in @("error", "warning", "assert")) {
            $errors.Add("console $($params.type): $(($params.args | ForEach-Object { $_.value ?? $_.description }) -join ' ')")
        } elseif ($message.method -eq "Log.entryAdded" -and $params.entry.level -eq "error" -and -not (Test-VisitCounterUrl $params.entry.url)) {
            # What the browser itself logs: a file the page asks for that is
            # missing, a script it refuses. Not GoatCounter's script, which
            # -Live keeps the page from loading.
            $errors.Add("browser error: $($params.entry.text) $($params.entry.url)".TrimEnd())
        }
    }
    Invoke-Cdp $page "Runtime.enable" | Out-Null
    # The browser's own log, in the headless browser, whose page is new: a
    # phone's tab would hand over what its earlier pages logged.
    if (-not $Phone) {
        Invoke-Cdp $page "Log.enable" | Out-Null
    }
    if ($Live) {
        Block-VisitCounts $page
    }
    # A real phone has its own screen and fingers.
    if (-not $Phone) {
        Invoke-Cdp $page "Emulation.setDeviceMetricsOverride" @{
            width = $width; height = $height; deviceScaleFactor = 3; mobile = $true
        } | Out-Null
        Invoke-Cdp $page "Emulation.setTouchEmulationEnabled" @{ enabled = $true; maxTouchPoints = 5 } | Out-Null
    }
    if ($Slowdown -gt 1) {
        Invoke-Cdp $page "Emulation.setCPUThrottlingRate" @{ rate = $Slowdown } | Out-Null
    }
    # Loaded afresh, on a phone too, where Chrome may show the tab as a
    # run before left it.
    Invoke-Cdp $page "Page.navigate" @{ url = $pageUrl } | Out-Null
    # Waits until the page answers `$Script` with true.
    function Wait-Until([string]$Script, [string]$What) {
        $deadline = (Get-Date).AddSeconds(30)
        while ($true) {
            $ready = $false
            try {
                $ready = Invoke-PageScript $page $Script
            } catch {
                # The page was still being replaced.
            }
            if ($ready) {
                return
            }
            if ((Get-Date) -gt $deadline) {
                throw "$What within 30 s."
            }
            Start-Sleep -Milliseconds 250
        }
    }
    Wait-Until "return document.readyState === 'complete' && !!document.getElementById('start');" "The page did not load"
    if ($Phone) {
        # The phone's own screen, in CSS pixels.
        $screen = Invoke-PageScript $page "return { w: window.innerWidth, h: window.innerHeight, ratio: window.devicePixelRatio };"
        $width, $height = [int]$screen.w, [int]$screen.h
        $Size = "{0}x{1} (x{2:N2})" -f $width, $height, $screen.ratio
        # The page keeps the screen on while it shows (the Screen Wake Lock
        # API), as Android counts the fingers sent here as nobody using the
        # phone: its screen timeout locked it 20 s into a run on 2026-11-29.
        # Leaving the page lets the screen go off again.
        $lock = Invoke-Cdp $page "Runtime.evaluate" @{
            expression    = "navigator.wakeLock ? navigator.wakeLock.request('screen').then(() => 'kept on', error => 'not kept on: ' + error.message) : 'not kept on: no wake lock here'"
            awaitPromise  = $true
            returnByValue = $true
            userGesture   = $true
        }
        Write-Host "The phone's screen: $($lock.result.value)."
    }
    if ($Watch) {
        Write-Host "Tap Start on the phone and play; the measuring starts once the fight has."
        $deadline = (Get-Date).AddMinutes(5)
        while (-not (Invoke-PageScript $page "return !!window.wasm_exports;")) {
            if ((Get-Date) -gt $deadline) {
                throw "Nobody tapped Start on the phone within 5 minutes."
            }
            Start-Sleep -Milliseconds 500
        }
    } else {
        # Start as a finger does: a tap on the button.
        $box = Invoke-PageScript $page "const r = document.getElementById('start').getBoundingClientRect(); return { x: r.x + r.width / 2, y: r.y + r.height / 2 };"
        Send-Touch "touchStart" $box.x $box.y
        Send-Touch "touchEnd" $box.x $box.y
    }
    Wait-Until "return !!window.wasm_exports;" "The simulation did not start"
    # The body settles; then the frames drawn in a second, since a swing
    # needs the page's frames running to be one.
    Wait-Page 1
    $fps = Invoke-PageScript $page @"
return await new Promise(done => {
  const start = performance.now();
  let frames = 0;
  const frame = () => { frames++; if (performance.now() - start < 1000) { requestAnimationFrame(frame); } else { done(frames); } };
  requestAnimationFrame(frame);
});
"@
    if ($fps -lt 30 -and $Slowdown -le 1) {
        $problems.Add("The page drew only $fps frames a second, too few for a swipe to be a swing.")
    }

    if ($Fight -and $Watch) {
        # A person plays; the tool only measures.
        $longPlay = Invoke-LongPlay
    } elseif ($Fight) {
        # A first touch away from the buttons turns the game to finger-sized
        # buttons; then it says where they are.
        Send-Touch "touchStart" ($width * 0.5) ($height * 0.3)
        Wait-Page 0.2
        Send-Touch "touchEnd" ($width * 0.5) ($height * 0.3)
        Wait-Page 0.5
        $buttons = @{}
        foreach ($button in @(Invoke-PageScript $page "return window.__fightButtons || [];")) {
            $buttons[$button.name] = @{ x = $button.x + $button.w / 2; y = $button.y + $button.h / 2 }
        }
        foreach ($name in @("left1", "right1", "punch1", "kick1", "block1")) {
            if (-not $buttons.ContainsKey($name)) {
                throw "The game told the page of no $name button (window.__fightButtons)."
            }
        }
        # A finger on one of the player's buttons, as a finger has it.
        function Get-Finger([string]$Name, [int]$Id) {
            return @{ x = $buttons[$Name].x; y = $buttons[$Name].y; id = $Id }
        }
        # A tap on a button, then the fight goes on for a while.
        function Send-Tap([string]$Name, [double]$Then) {
            Send-Fingers "touchStart" @(Get-Finger $Name 1)
            Wait-Page 0.15
            Send-Fingers "touchEnd" @()
            Wait-Page $Then
        }
        # A key going down or coming back up, as a keyboard sends it.
        function Send-Key([string]$Type, [string]$Key, [string]$Code, [int]$KeyCode) {
            Invoke-Cdp $page "Input.dispatchKeyEvent" @{
                type = $Type; key = $Key; code = $Code; windowsVirtualKeyCode = $KeyCode; nativeVirtualKeyCode = $KeyCode
            } | Out-Null
        }
        # Where the fighters stand, in body heights from the ring's middle,
        # the left fighter's below 0, as the game tells the page (since Fight
        # v0.8.2); $null from a game that does not.
        function Get-Stands {
            $stands = Invoke-PageScript $page "return window.__fightStands || null;"
            if ($null -eq $stands) {
                return $null
            }
            return @([double]$stands[0], [double]$stands[1])
        }
        # Waits until the left fighter has gone $Enough body heights from where
        # it stood, $From, toward the other fighter (above 0) or away from it
        # (below 0), or $Seconds have passed, and says how far it went.
        function Measure-Walk([double]$From, [double]$Enough, [double]$Seconds) {
            $deadline = (Get-Date).AddSeconds($Seconds)
            do {
                Start-Sleep -Milliseconds 100
                $went = (Get-Stands)[0] - $From
            } while ($went * [Math]::Sign($Enough) -lt [Math]::Abs($Enough) -and (Get-Date) -lt $deadline)
            return $went
        }
        # A friend's key, the right arrow, takes the right fighter for 10 s
        # and steps it back to its edge of the ring, where it stands still:
        # the computer opponent would follow the left fighter in and out and
        # take its room. The page counts fight-two-players the first time.
        $friendEarly = (Get-Counted) -contains "fight-two-players"
        # (Held until he is there: from close to the left fighter it takes a few steps.)
        Send-Key "keyDown" "ArrowRight" "ArrowRight" 39
        $there = (Get-Date).AddSeconds(6)
        do {
            Wait-Page 0.5
            $stands = Get-Stands
            if ($null -ne $stands) { Write-Verbose ("the friend's fighter at {0:N2}, the left one at {1:N2}" -f $stands[1], $stands[0]) }
        } while ($null -ne $stands -and $stands[1] -lt 0.55 -and (Get-Date) -lt $there)
        Send-Key "keyUp" "ArrowRight" "ArrowRight" 39
        $friend = $null
        if ($friendEarly) {
            $problems.Add("A friend took the right fighter before the right arrow was pressed (the page had counted fight-two-players), so the friend's key went unchecked.")
        } elseif ((Get-Counted) -notcontains "fight-two-players") {
            $problems.Add("The right arrow, the friend's step back, did not hand the right fighter to a friend (the page did not count fight-two-players).")
        } else {
            $friend = "the right arrow handed the right fighter to a friend"
        }
        # Holding a step keeps stepping, a step at a time, under a finger or
        # on a key alike (since Fight v0.8.2; before, a press took one step
        # however long it was held): it carries the fighter farther than the
        # longest single step, 0.35 body heights back and 0.29 in. From where
        # the fighter starts there is room for no more than that behind it,
        # so it first steps back to the ring's edge, then in, then back.
        $walked = $null
        if ($null -eq (Get-Stands)) {
            $problems.Add("The game does not tell the page where the fighters stand (window.__fightStands), so holding a step was not checked.")
        } else {
            Send-Tap "left1" 1.0
            $edge = (Get-Stands)[0]
            Send-Key "keyDown" "d" "KeyD" 68
            $in = Measure-Walk $edge 0.5 5
            Send-Key "keyUp" "d" "KeyD" 68
            Wait-Page 0.8
            Write-Verbose ("D held took him from {0:N2} by {1:N2}, the friend's fighter at {2:N2}" -f $edge, $in, (Get-Stands)[1])
            if ($in -lt 0.42) {
                $problems.Add(("D held for 5 s carried the fighter {0:N2} body heights in, no farther than one step does (from {1:N2} body heights from the middle, the other fighter at {2:N2})." -f $in, $edge, (Get-Stands)[1]))
            }
            $near = (Get-Stands)[0]
            Send-Fingers "touchStart" @(Get-Finger "left1" 1)
            $back = Measure-Walk $near -0.42 5
            Save-Screenshot "fight-step-back-held.png"
            Send-Fingers "touchEnd" @()
            Wait-Page 0.8
            if ($back -gt -0.42) {
                $problems.Add(("LEFT held for 5 s carried the fighter {0:N2} body heights back, no farther than one step does (from {1:N2} body heights from the middle)." -f (-$back), $near))
            }
            $walked = "D held carried the fighter {0:N2} body heights in, LEFT held {1:N2} back" -f $in, (-$back)
        }
        # RIGHT held, and while it is, a second finger taps PUNCH: the first
        # punch, so its count says the second finger was read while the
        # first held its button. Both fingers lift together: which finger a
        # touchEnd lifts differs between browsers' DevTools.
        $stepIn = Get-Finger "right1" 1
        Send-Fingers "touchStart" @($stepIn)
        Wait-Page 0.8
        Send-Fingers "touchStart" @($stepIn, (Get-Finger "punch1" 2))
        Wait-Page 0.15
        Save-Screenshot "fight-punch.png"
        Send-Fingers "touchEnd" @()
        Wait-Page 0.6
        Send-Tap "kick1" 0.25
        Save-Screenshot "fight-kick.png"
        Wait-Page 0.8
        # BLOCK held for most of a second, and a picture of it.
        Send-Fingers "touchStart" @(Get-Finger "block1" 1)
        Wait-Page 0.7
        Save-Screenshot "fight-block.png"
        Send-Fingers "touchEnd" @()
        Wait-Page 0.4
        $counted = Get-Counted
        foreach ($name in @("fight-start", "fight-loaded", "fight-step", "fight-punch", "fight-kick", "fight-block")) {
            if ($counted -notcontains $name) {
                $problems.Add("The page did not count $name (it counted: $($counted -join ', ')).")
            }
        }
        # What the page measured each second (?stats): the frame rate, and
        # how long the game took over a frame, a simulation step and drawing.
        $perf = @(Invoke-PageScript $page "return (window.__perfHistory || []).slice(1);")
        if ($perf.Count -gt 0) {
            $frameMs = ($perf | Measure-Object -Property avgMs -Average).Average
            $p95Ms = ($perf | Measure-Object -Property p95Ms -Maximum).Maximum
            $frameCost = "frame {0:N1} ms on average, at most {1:N1} ms in 19 of 20" -f $frameMs, $p95Ms
            # The page splits a frame into its steps and its drawing (since
            # Fight v0.7.5), over the seconds in which the fight stepped.
            $stepped = @($perf | Where-Object { $_.stepMs -gt 0 })
            if ($stepped.Count -gt 0) {
                $frameCost += "; a step {0:N1} ms, drawing {1:N1} ms" -f `
                    ($stepped | Measure-Object -Property stepMs -Average).Average, ($stepped | Measure-Object -Property drawMs -Average).Average
            }
        }
        $new = Measure-NewFights
        $stood = "a new fight stands still for {0} ms at most, against {1:N0} while fighting" -f `
            (($new.Starts | ForEach-Object { "{0:N0}" -f $_ }) -join ", "), $new.Fighting
        $frameCost = @($frameCost, $stood | Where-Object { $_ }) -join "; "
        if ((Get-Counted) -notcontains "fight-restart") {
            $problems.Add("R did not start a new fight (the page did not count fight-restart).")
        } elseif (($new.Starts | Measure-Object -Minimum).Minimum -gt 200 * [Math]::Max(1, $Slowdown)) {
            $problems.Add("The page froze at every new fight: $stood. Its fighters are copied from the one kept since the first fight (kept_side_fighter in src/simulation/fighter.rs), which takes about a millisecond; built again they take over half a second.")
        }
        if ($Minutes -gt 0) {
            $longPlay = Invoke-LongPlay
        }
    }

    if (-not $Fight) {
    # The chest lies about here in a phone's window, the body drawn about
    # 0.62 of its height tall between the HUD and the buttons.
    $bodyHeight = $height * 0.62
    $chest = @{ x = $width * 0.52; y = $height * 0.31 }
    Send-Touch "touchStart" $chest.x $chest.y
    Wait-Page 0.6
    Send-Touch "touchEnd" $chest.x $chest.y
    Wait-Page 0.8
    Save-Screenshot "first-touch.png"
    if ((Get-Counted) -contains "hit") {
        $problems.Add("The first touch on the chest struck the body; it should take the hammer up and pass through.")
    }

    # A firm swing into the belly, below the arms raised in the guard, so
    # the hammer is taken up clear of the body: from up to 0.6 of the
    # body's height beside it to its middle in about 0.2 s (about 5 m/s),
    # whatever size the body is drawn at. On a narrow screen it starts at
    # the screen's edge, which a finger cannot go past.
    $belly = $height * 0.39
    $from = @{ x = [Math]::Max(4, $chest.x - 0.6 * $bodyHeight); y = $belly }
    $to = @{ x = $chest.x + 0.05 * $bodyHeight; y = $belly }
    Send-Touch "touchStart" $from.x $from.y
    Wait-Page 0.5
    # Each move also waits for the browser's reply, about 10 ms.
    for ($i = 1; $i -le 10; $i++) {
        Send-Touch "touchMove" ($from.x + ($to.x - $from.x) * $i / 10) $from.y
        Start-Sleep -Milliseconds 8
    }
    Wait-Page 0.5
    Send-Touch "touchEnd" $to.x $to.y
    Wait-Page 1.5
    Save-Screenshot "swipe.png"
    $counted = Get-Counted
    if ($counted -notcontains "tool-sledgehammer") {
        $problems.Add("The swipe across the body did not strike it (the page counted: $($counted -join ', ')).")
    }
    }
} finally {
    # On a phone the tab stays open: leave it blank, so the game stops and
    # the phone can cool.
    if ($Phone -and $page -and $page.Socket) {
        try {
            Invoke-Cdp $page "Page.navigate" @{ url = "about:blank" } | Out-Null
        } catch {
            # The tab is gone already.
        }
    }
    # Said here, so that a check that stops on an error says it too.
    if ($page -and $page.PSObject.Properties["VisitCounts"]) {
        $visits = Get-VisitCountReport $page
        Write-Host $visits.Line
    }
    # What other programs took of the processor, read while the browser still
    # runs, since its share is the check's own.
    if ($before) {
        $others = Get-OtherThreads $before
    }
    Stop-HeadlessBrowser $page
    if ($server -and -not $server.HasExited) {
        Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue
    }
}

foreach ($line in $errors | Select-Object -Unique) {
    $problems.Add("The page logged $line")
}
if ($visits) {
    $visits.Problems | ForEach-Object { $problems.Add($_) }
}
if ($longPlay -and $longPlay.Count -gt 0) {
    # The first minute of the long play against its last.
    $last = $longPlay[-1].Seconds
    foreach ($part in @(@{ Name = "first minute"; Rows = @($longPlay | Where-Object { $_.Seconds -le 60 }) },
            @{ Name = "last minute"; Rows = @($longPlay | Where-Object { $_.Seconds -gt $last - 60 }) })) {
        if ($part.Rows.Count -eq 0) {
            continue
        }
        $speed = @($part.Rows | Where-Object { $null -ne $_.SpeedPct })
        Write-Host ("Long play, {0}: {1:N1} fps, frame {2:N1} ms on average, {3:N1} in 19 of 20, {4:N0}% of frames over 16.7 ms, busy {5:N0}%{6}" -f $part.Name,
            ($part.Rows | Measure-Object -Property Fps -Average).Average,
            ($part.Rows | Measure-Object -Property AvgMs -Average).Average,
            ($part.Rows | Measure-Object -Property P95Ms -Average).Average,
            ($part.Rows | Measure-Object -Property Over16Pct -Average).Average,
            ($part.Rows | Measure-Object -Property BusyPct -Average).Average,
            $(if ($speed.Count -gt 0) { ", fight at {0:N0}% speed" -f ($speed | Measure-Object -Property SpeedPct -Average).Average }))
    }
}
Write-Host ""
Write-Host "Touch on a $Size phone, $fps fps$(if ($Live) { ", the live site" })$(if ($Fight) { ", the Fight page$(if ($frameCost) { ", $frameCost" })" })$(if ($null -ne $others) { "; other programs used {0:N1} of the PC's {1} threads" -f $others, [Environment]::ProcessorCount }):"
if ($problems.Count -eq 0 -and $Fight) {
    Write-Host "  $(if ($friend) { "$friend, " })$(if ($walked) { "$walked, " })PUNCH punched with RIGHT held by another finger, KICK kicked, BLOCK blocked, and the console stayed clean."
} elseif ($problems.Count -eq 0) {
    Write-Host "  the first touch took the hammer up without striking, the swipe struck the body, and the console stayed clean."
} elseif ($others -gt $QuietThreads -and -not $Again) {
    $problems | ForEach-Object { Write-Host "  Not counted, beside other programs: $_" }
    Wait-QuietPc
    $same = @(
        foreach ($given in $PSBoundParameters.GetEnumerator()) {
            if ($given.Value -isnot [switch]) { "-$($given.Key)", "$($given.Value)" } elseif ($given.Value) { "-$($given.Key)" }
        }
        if (-not $SkipBuild) { "-SkipBuild" }
    )
    & (Get-Process -Id $PID).Path -NoProfile -File $PSCommandPath @same -Again
    exit $LASTEXITCODE
} else {
    $problems | ForEach-Object { Write-Host "  FAIL: $_" }
    exit 1
}
exit 0
