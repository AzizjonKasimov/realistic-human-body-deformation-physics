<#
.SYNOPSIS
Plays the Moves page, the movement AI's playground, in a headless browser or
on a real phone, with real keys and fingers, and reports how it runs.

.DESCRIPTION
Serves target\moves_web (building it with build_moves_web.ps1 first, unless
-SkipBuild) and opens it with ?stats in headless Edge (or Chrome) emulating a
phone with a touch screen. Then it steers the fighter as a player does, each
move held -Hold seconds: the right arrow held, then the left arrow, then no
key; then a finger on the forward button, then on the back button, then no
finger. It reports:

- whether the page logged an error;
- how far the fighter went in each hold, and how often it fell;
- every 10 s, what the page measured of its frames (?stats,
  window.__movesFrames): the frame rate and the frames the browser began
  late, the page's time over a frame, the AI's time for an action and the
  engine's for a step of the world, drawing's time, how many steps the
  frames played, the play's speed against real time, how far the frame
  time the game moves by is off the real gap between frames, and how the
  fighter moved on the screen from frame to frame while it stepped.

Every frame's numbers go to output\moves_check\frames.csv, each 10 s to
periods.csv, and each hold to holds.csv. Exits 1 on an error the page
logged, on a move the page did not read, or on a fighter that never stepped
forward or never stepped back.

Headless Edge draws frames as fast as it can, not in step with a screen;
judge how frames meet a real screen's refresh on the phone (-Phone).

.PARAMETER Size
The emulated phone's screen in CSS pixels, WIDTHxHEIGHT.

.PARAMETER SkipBuild
Use the existing target\moves_web build.

.PARAMETER Port
Port to serve the build on while the check runs.

.PARAMETER Browser
Path to a Chromium browser; Edge or Chrome is found by default.

.PARAMETER Hold
Seconds each move is held, by a key or a finger.

.PARAMETER Minutes
After the holds above, keep steering for this many minutes as a player
does: D and A held, a finger on the buttons, the arrows held long, and
standing between; a line every 10 s as above.

.PARAMETER Slowdown
Runs the page's main thread this many times slower (DevTools' CPU
throttling), as a slower phone, or one heat has slowed down, would.

.PARAMETER Phone
Play on a real Android phone instead of headless Edge: Chrome on the phone
opens the page this PC serves (adb reverse), and the keys, touches, and
timings go over Chrome's DevTools, which adb forwards to this PC. adb must
reach the phone (its cable, or Wireless debugging), and the phone must stay
unlocked with its screen on; ask its owner first. Every 10 s it also reads
the phone's thermal status, its chip's temperature, and its fastest cores'
clock and the most they may run at now.

.PARAMETER Serial
The phone, as `adb devices` lists it, when adb reaches more than one.

.PARAMETER Film
With -Phone, record the phone's screen while the check plays (adb's
screenrecord, at most 3 minutes) into phone.mp4 beside the tables. The
recording itself costs the phone some work.

.PARAMETER Out
Where the tables and the film go, instead of output\moves_check.

.EXAMPLE
.\tools\moves_check.ps1
Builds the Moves page and plays it on a 390x844 phone in headless Edge.

.EXAMPLE
.\tools\moves_check.ps1 -SkipBuild -Slowdown 4 -Minutes 2
Two minutes more on a page four times slower than this PC.

.EXAMPLE
.\tools\moves_check.ps1 -SkipBuild -Phone -Film
The same holds on the phone adb reaches, filmed from its screen.
#>
param(
    [string]$Size = "390x844",
    [switch]$SkipBuild,
    [int]$Port = 8095,
    [string]$Browser = "",
    [double]$Hold = 4,
    [double]$Minutes = 0,
    [double]$Slowdown = 1,
    [switch]$Phone,
    [string]$Serial = "",
    [switch]$Film,
    [string]$Out = ""
)

. "$PSScriptRoot\common.ps1"
. "$PSScriptRoot\headless.ps1"

# Numbers in the tables and lines with a dot, whatever the PC's language.
[Threading.Thread]::CurrentThread.CurrentCulture = [Globalization.CultureInfo]::InvariantCulture
$repoRoot = Get-RepoRoot
if (-not $Out) {
    $Out = Join-Path $repoRoot "output\moves_check"
}
New-Item -ItemType Directory -Force $Out | Out-Null
$width, $height = $Size -split "[xX]" | ForEach-Object { [int]$_ }
if (-not $width -or -not $height) {
    throw "-Size should look like 390x844."
}
if ($Film -and -not $Phone) {
    throw "-Film records a phone's screen: add -Phone."
}
$siteDir = Join-Path $repoRoot "target\moves_web"
if (-not $SkipBuild) {
    & (Join-Path $PSScriptRoot "build_moves_web.ps1")
}
if (-not (Test-Path -LiteralPath (Join-Path $siteDir "index.html"))) {
    throw "No Moves build in $siteDir; run without -SkipBuild."
}

$problems = [System.Collections.Generic.List[string]]::new()
$errors = [System.Collections.Generic.List[string]]::new()
# Every frame the game told of, each a double[] of the numbers the page's
# window.__movesFrameNames names, in order; and where each name sits.
$frames = [System.Collections.Generic.List[double[]]]::new()
$at = @{}
$names = @()
$periods = [System.Collections.Generic.List[object]]::new()
$holds = [System.Collections.Generic.List[object]]::new()
$moveNames = @("standing", "forward", "back", "bouncing", "down", "jab", "cross")

# The keys a player steers with, as a keyboard sends them.
$keys = @{
    Right = @{ key = "ArrowRight"; code = "ArrowRight"; keyCode = 39 }
    Left  = @{ key = "ArrowLeft"; code = "ArrowLeft"; keyCode = 37 }
    D     = @{ key = "d"; code = "KeyD"; keyCode = 68 }
    A     = @{ key = "a"; code = "KeyA"; keyCode = 65 }
}

function Send-Key([string]$Type, [string]$Name) {
    $key = $keys[$Name]
    Invoke-Cdp $page "Input.dispatchKeyEvent" @{
        type = $Type; key = $key.key; code = $key.code; windowsVirtualKeyCode = $key.keyCode; nativeVirtualKeyCode = $key.keyCode
    } | Out-Null
}

# Fingers on the screen after a change: each @{ x; y; id }, in CSS pixels.
function Send-Fingers([string]$Type, [object[]]$Fingers) {
    $points = @($Fingers | ForEach-Object { @{ x = $_.x; y = $_.y; id = $_.id; radiusX = 6; radiusY = 6; force = 1 } })
    Invoke-Cdp $page "Input.dispatchTouchEvent" @{ type = $Type; touchPoints = $points } | Out-Null
}

# The page's clock, performance.now(), the clock its frames are timed by.
function Get-PageTime {
    return [double](Invoke-PageScript $page "return performance.now();")
}

# Waits until the page answers `$Script` with true.
function Wait-Until([string]$Script, [string]$What, [double]$Seconds = 60) {
    $deadline = (Get-Date).AddSeconds($Seconds)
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
            throw "$What within $Seconds s."
        }
        Start-Sleep -Milliseconds 250
    }
}

# The value a share of the way through sorted numbers.
function Get-Share([double[]]$Sorted, [double]$Share) {
    if ($Sorted.Count -eq 0) {
        return [double]::NaN
    }
    return $Sorted[[Math]::Min($Sorted.Count - 1, [Math]::Floor($Sorted.Count * $Share))]
}

# How far moves in a list stray from their average over the moves around
# them (up to three each side, within the same run: NaN ends a run), as a
# root mean square; moves with fewer than four others around them are left
# out.
function Get-Unevenness([System.Collections.Generic.List[double]]$Moves) {
    $squares = 0.0
    $counted = 0
    for ($k = 0; $k -lt $Moves.Count; $k++) {
        if ([double]::IsNaN($Moves[$k])) {
            continue
        }
        $sum = $Moves[$k]
        $count = 1
        for ($j = $k - 1; $j -ge [Math]::Max(0, $k - 3) -and -not [double]::IsNaN($Moves[$j]); $j--) {
            $sum += $Moves[$j]
            $count++
        }
        for ($j = $k + 1; $j -le [Math]::Min($Moves.Count - 1, $k + 3) -and -not [double]::IsNaN($Moves[$j]); $j++) {
            $sum += $Moves[$j]
            $count++
        }
        if ($count -ge 5) {
            $off = $Moves[$k] - $sum / $count
            $squares += $off * $off
            $counted++
        }
    }
    if ($counted -eq 0) {
        return 0
    }
    return [Math]::Round([Math]::Sqrt($squares / $counted), 2)
}

# How the fighter moved on the screen while it stepped, over frames `$From`
# to `$To` (inclusive) of $frames: for each stepping frame after a stepping
# frame, how far its hips moved across the screen since that frame (CSS
# pixels), against their average move over the frames around it. Smooth
# motion keeps the two alike; a body drawn where it was in every other
# frame, while the view follows it in every frame, goes back and forth. The
# move on the screen is the body's own move in the world, drawn, less the
# view's (the floor's 0 m mark moves with the view alone), and each is
# measured alike, to tell which makes the back and forth. Gives the frames
# counted, the share of them that drew the body where the frame before had
# it against the floor, the back and forth on the screen, of the body
# alone, and of the view alone (root mean square, px), the turns of
# direction on the screen a second, and how far the floor moved with the
# view in a frame on average; $null with under 8 such frames.
function Measure-Screen([int]$From, [int]$To) {
    $onScreen = [System.Collections.Generic.List[double]]::new()
    $body = [System.Collections.Generic.List[double]]::new()
    $view = [System.Collections.Generic.List[double]]::new()
    $times = [System.Collections.Generic.List[double]]::new()
    $still = 0
    $floor = 0.0
    $counted = 0
    for ($k = [Math]::Max(1, $From + 1); $k -le $To; $k++) {
        $now = $frames[$k]
        $before = $frames[$k - 1]
        if (($now[$at.doing] -ne 1 -and $now[$at.doing] -ne 2) -or ($before[$at.doing] -ne 1 -and $before[$at.doing] -ne 2)) {
            # Not stepping: a gap, and the next run starts afresh.
            if ($onScreen.Count -gt 0 -and -not [double]::IsNaN($onScreen[$onScreen.Count - 1])) {
                foreach ($list in @($onScreen, $body, $view, $times)) {
                    $list.Add([double]::NaN)
                }
            }
            continue
        }
        $counted++
        $hips = $now[$at.hipsX] - $before[$at.hipsX]
        $mark = $now[$at.floorX] - $before[$at.floorX]
        # The body drawn where the frame before had it, against the floor.
        if ([Math]::Abs($hips - $mark) -lt 0.05) {
            $still++
        }
        $floor += [Math]::Abs($mark)
        $onScreen.Add($hips)
        $body.Add($hips - $mark)
        $view.Add(-$mark)
        $times.Add($now[$at.time])
    }
    if ($counted -lt 8) {
        return $null
    }
    $turns = 0
    $seconds = 0.0
    for ($k = 1; $k -lt $onScreen.Count; $k++) {
        $move, $previous = $onScreen[$k], $onScreen[$k - 1]
        if ([double]::IsNaN($move) -or [double]::IsNaN($previous)) {
            continue
        }
        $seconds += ($times[$k] - $times[$k - 1]) / 1000
        if ([Math]::Abs($move) -ge 0.3 -and [Math]::Abs($previous) -ge 0.3 -and [Math]::Sign($move) -ne [Math]::Sign($previous)) {
            $turns++
        }
    }
    return [pscustomobject]@{
        Frames      = $counted
        StillPct    = [Math]::Round(100 * $still / $counted, 1)
        ShakePx     = Get-Unevenness $onScreen
        BodyShakePx = Get-Unevenness $body
        ViewShakePx = Get-Unevenness $view
        TurnsPerS   = if ($seconds -gt 0) { [Math]::Round($turns / $seconds, 1) } else { 0 }
        FloorPx     = [Math]::Round($floor / $counted, 2)
    }
}

# Sums up frames `$From` to `$To` (inclusive) of $frames, each counted
# against the frame before it: the frame rate, the frames begun late, the
# page's time over a frame, the AI's and the engine's parts, drawing, how
# many steps of the world the frames played, the play's speed, and how the
# fighter moved on the screen while it stepped.
function Measure-Frames([int]$From, [int]$To, [double]$Seconds) {
    $first = [Math]::Max(1, $From + 1)
    $count = $To - $first + 1
    $gaps = [double[]]::new($count)
    $pageMs = [double[]]::new($count)
    $sums = @{ actions = 0.0; steps = 0.0; aiMs = 0.0; switchingMs = 0.0; physicsMs = 0.0; drawingMs = 0.0; lostMs = 0.0; pageMs = 0.0 }
    $bySteps = [int[]]::new(4)
    # How far the frame time the game read (which the play and the view
    # move by) was from the real gap since the frame before.
    $clockSquares = 0.0
    for ($k = $first; $k -le $To; $k++) {
        $frame = $frames[$k]
        $gaps[$k - $first] = $frame[$at.time] - $frames[$k - 1][$at.time]
        $clockSquares += [Math]::Pow($frame[$at.frameMs] - $gaps[$k - $first], 2)
        $pageMs[$k - $first] = $frame[$at.pageMs]
        foreach ($name in @("actions", "steps", "aiMs", "switchingMs", "physicsMs", "drawingMs", "lostMs", "pageMs")) {
            $sums[$name] += $frame[$at[$name]]
        }
        $bySteps[[Math]::Min(3, [int]$frame[$at.steps])]++
    }
    $span = ($frames[$To][$at.time] - $frames[$first - 1][$at.time]) / 1000
    $usual = Get-Share ([double[]]($gaps | Sort-Object)) 0.5
    $late = 0
    foreach ($gap in $gaps) {
        if ($gap -gt 1.5 * $usual) {
            $late++
        }
    }
    [Array]::Sort($pageMs)
    $last = $frames[$To]
    $actions = $sums.actions
    $steps = $sums.steps
    $stepsPerAction = $last[$at.actionLengthMs] / $last[$at.stepLengthMs]
    $parts = $sums.aiMs + $sums.switchingMs + $sums.physicsMs + $sums.drawingMs
    $screen = Measure-Screen $From $To
    return [pscustomobject]@{
        Seconds         = [Math]::Round($Seconds)
        Fps             = [Math]::Round($count / [Math]::Max($span, 0.001), 1)
        RefreshMs       = [Math]::Round($usual, 2)
        LatePct         = [Math]::Round(100 * $late / $count, 1)
        FrameMs         = [Math]::Round($sums.pageMs / $count, 2)
        P95Ms           = [Math]::Round((Get-Share $pageMs 0.95), 2)
        MaxMs           = [Math]::Round($pageMs[$count - 1], 2)
        BusyPct         = [Math]::Round(100 * ($sums.pageMs / 1000) / [Math]::Max($span, 0.001), 1)
        AiMs            = if ($actions -gt 0) { [Math]::Round($sums.aiMs / $actions, 2) } else { $null }
        SwitchMs        = if ($actions -gt 0) { [Math]::Round($sums.switchingMs / $actions, 2) } else { $null }
        # The engine's time for a step of the world, and for an action's.
        StepMs          = if ($steps -gt 0) { [Math]::Round($sums.physicsMs / $steps, 2) } else { $null }
        ActionMs        = if ($steps -gt 0) { [Math]::Round($sums.physicsMs / $steps * $stepsPerAction, 2) } else { $null }
        DrawMs          = [Math]::Round($sums.drawingMs / $count, 2)
        # The page's time over a frame beyond the game's parts: handing the
        # drawing to the browser, reading input, and gl.js.
        RestMs          = [Math]::Round(($sums.pageMs - $parts) / $count, 2)
        StepsPerFrame   = [Math]::Round($steps / $count, 2)
        NonePct         = [Math]::Round(100 * $bySteps[0] / $count, 1)
        OnePct          = [Math]::Round(100 * $bySteps[1] / $count, 1)
        SeveralPct      = [Math]::Round(100 * ($bySteps[2] + $bySteps[3]) / $count, 1)
        SpeedPct        = [Math]::Round(100 * $steps * $last[$at.stepLengthMs] / 1000 / [Math]::Max($span, 0.001))
        LostMs          = [Math]::Round($sums.lostMs, 1)
        ClockOffMs      = [Math]::Round([Math]::Sqrt($clockSquares / $count), 1)
        Metres          = [Math]::Round($last[$at.metres], 2)
        Falls           = [int]$last[$at.falls]
        SteppingFrames  = if ($screen) { $screen.Frames } else { 0 }
        StillPct        = if ($screen) { $screen.StillPct } else { $null }
        ShakePx         = if ($screen) { $screen.ShakePx } else { $null }
        BodyShakePx     = if ($screen) { $screen.BodyShakePx } else { $null }
        ViewShakePx     = if ($screen) { $screen.ViewShakePx } else { $null }
        TurnsPerS       = if ($screen) { $screen.TurnsPerS } else { $null }
        FloorPx         = if ($screen) { $screen.FloorPx } else { $null }
        Heat            = $null
        ChipC           = $null
        FastGhz         = $null
        FastMaxGhz      = $null
    }
}

# Takes the frames the page kept since the last call, and once 10 s have
# passed since the last line, prints one for them.
$clock = @{ started = $null; next = 10; from = 0 }
function Update-Frames([switch]$Final) {
    $taken = @(Invoke-PageScript $page "const taken = window.__movesFrames || []; window.__movesFrames = []; return taken;")
    foreach ($frame in $taken) {
        # Frames the game did not tell of (the first, which builds the
        # fighter) hold only the browser's two numbers.
        if ($frame.Count -eq $names.Count) {
            $frames.Add([double[]]$frame)
        }
    }
    $seconds = ((Get-Date) - $clock.started).TotalSeconds
    if (-not $Final -and $seconds -lt $clock.next) {
        return
    }
    $clock.next = [Math]::Floor($seconds / 10) * 10 + 10
    # The frame before the 10 s starts them, for the first frame's gap.
    $from = [Math]::Max(0, $clock.from - 1)
    $to = $frames.Count - 1
    if ($to - $from -lt 2) {
        return
    }
    $clock.from = $frames.Count
    $row = Measure-Frames $from $to $seconds
    $heat = ""
    if ($Phone) {
        $now = Get-PhoneHeat $page
        $fastest = $now.Cores | Select-Object -Last 1
        $row.Heat, $row.ChipC = $now.Status, $now.Chip
        if ($fastest) {
            $row.FastGhz, $row.FastMaxGhz = $fastest.Ghz, $fastest.MaxGhz
        }
        $heat = "; heat {0}, chip {1} C, fast cores {2} GHz of {3}" -f $row.Heat, $row.ChipC, $row.FastGhz, $row.FastMaxGhz
    }
    $periods.Add($row)
    $screen = if ($row.SteppingFrames -gt 0) {
        "; stepping on screen: body unmoved in {0:N0}% of frames, back and forth {1:N1} px (the body's own {2:N1}, the view's {3:N1}), {4:N0} turns a second" -f $row.StillPct, $row.ShakePx, $row.BodyShakePx, $row.ViewShakePx, $row.TurnsPerS
    } else {
        ""
    }
    Write-Host ("  {0,4} s  {1,5:N1} fps, {2:N1}% late (refresh {3:N1} ms); frame {4:N1} ms, {5:N1} in 19 of 20, {6:N1} at most, busy {7:N0}%; the AI {8:N2} ms an action, the engine {9:N1} ms a step ({10:N1} an action); drawing {11:N1} ms, the rest {12:N1} ms; steps a frame: none {13:N0}%, one {14:N0}%, several {15:N0}%; play at {16}% of real time, its frame time off by {17:N1} ms; {18:+0.00;-0.00} m, {19} falls{20}{21}" -f `
            $row.Seconds, $row.Fps, $row.LatePct, $row.RefreshMs, $row.FrameMs, $row.P95Ms, $row.MaxMs, $row.BusyPct, $row.AiMs, $row.StepMs, $row.ActionMs,
        $row.DrawMs, $row.RestMs, $row.NonePct, $row.OnePct, $row.SeveralPct, $row.SpeedPct, $row.ClockOffMs, $row.Metres, $row.Falls, $screen, $heat)
}

# Waits while the page draws, taking its frames as they come.
function Wait-Page([double]$Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Milliseconds 150
        Update-Frames
    }
}

# Holds a move for `$Seconds` with a key or a finger on a button (or
# nothing, for standing), and notes when it began and ended on the page's
# clock.
function Invoke-Hold([string]$Label, [int]$Move, [double]$Seconds, [string]$Key = "", [string]$Button = "") {
    if ($Key) {
        Send-Key "keyDown" $Key
    } elseif ($Button) {
        # Where the game says the button is, in CSS pixels.
        $last = @(Invoke-PageScript $page "return window.__movesLastFrame;")
        $finger = @{
            x  = $last[$at["${Button}X"]] + $last[$at["${Button}W"]] / 2
            y  = $last[$at["${Button}Y"]] + $last[$at["${Button}H"]] / 2
            id = 1
        }
        Send-Fingers "touchStart" @($finger)
    }
    $began = Get-PageTime
    Wait-Page $Seconds
    if ($Key) {
        Send-Key "keyUp" $Key
    } elseif ($Button) {
        Send-Fingers "touchEnd" @()
    }
    $holds.Add([pscustomobject]@{ Label = $Label; Move = $Move; From = $began; To = (Get-PageTime) })
}

# What each hold did, from the frames within it: how soon the page read
# the move, in what share of the hold's frames, the seconds of play it
# gave, how far the fighter went, and how often it fell.
function Measure-Holds {
    $k = 0
    foreach ($done in $holds) {
        while ($k -lt $frames.Count -and $frames[$k][$at.time] -lt $done.From) {
            $k++
        }
        $end = $k
        while ($end -lt $frames.Count -and $frames[$end][$at.time] -le $done.To) {
            $end++
        }
        $read = -1
        $readFrames = 0
        for ($j = $k; $j -lt $end; $j++) {
            if ($frames[$j][$at.wanted] -eq $done.Move) {
                $readFrames++
                if ($read -lt 0) {
                    $read = $j
                }
            }
        }
        $result = [pscustomobject]@{
            Input       = $done.Label
            Move        = $moveNames[$done.Move]
            HeldS       = [Math]::Round(($done.To - $done.From) / 1000, 1)
            ReadAfterMs = $null
            ReadPct     = if ($end -gt $k) { [Math]::Round(100 * $readFrames / ($end - $k)) } else { 0 }
            PlayedS     = $null
            WentM       = $null
            Falls       = 0
        }
        if ($read -ge 0) {
            $before = $frames[[Math]::Max(0, $read - 1)]
            $after = $frames[$end - 1]
            $played = 0.0
            for ($j = $read; $j -lt $end; $j++) {
                $played += $frames[$j][$at.steps] * $frames[$j][$at.stepLengthMs]
            }
            $result.ReadAfterMs = [Math]::Round($frames[$read][$at.time] - $done.From)
            $result.PlayedS = [Math]::Round($played / 1000, 1)
            $result.WentM = [Math]::Round($after[$at.metres] - $before[$at.metres], 2)
            $result.Falls = [int]($after[$at.falls] - $before[$at.falls])
        }
        $k = $end
        $result
    }
}

$server = $null
$page = $null
$recording = $null
try {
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
    $pageUrl = $url + "?stats"
    $page = if ($Phone) {
        Start-PhoneBrowser $Serial $pageUrl $Port
    } else {
        Start-HeadlessBrowser $Browser "moves"
    }
    $page.OnEvent = {
        param($message)
        $params = $message.params
        if ($message.method -eq "Runtime.exceptionThrown") {
            $errors.Add("exception: $($params.exceptionDetails.text) $($params.exceptionDetails.exception.description)")
        } elseif ($message.method -eq "Runtime.consoleAPICalled" -and $params.type -in @("error", "warning", "assert")) {
            $errors.Add("console $($params.type): $(($params.args | ForEach-Object { $_.value ?? $_.description }) -join ' ')")
        } elseif ($message.method -eq "Log.entryAdded" -and $params.entry.level -eq "error" -and $params.entry.url -notmatch "/favicon\.ico$") {
            # What the browser itself logs, such as a file the page asks for
            # that is missing; not the icon the browser asks for by itself,
            # as Moves names none.
            $errors.Add("browser error: $($params.entry.text) $($params.entry.url)".TrimEnd())
        }
    }
    Invoke-Cdp $page "Runtime.enable" | Out-Null
    # The browser's own log, in the headless browser, whose page is new: a
    # phone's tab would hand over what its earlier pages logged. A real
    # phone has its own screen and fingers.
    if (-not $Phone) {
        Invoke-Cdp $page "Log.enable" | Out-Null
        Invoke-Cdp $page "Emulation.setDeviceMetricsOverride" @{
            width = $width; height = $height; deviceScaleFactor = 3; mobile = $true
        } | Out-Null
        Invoke-Cdp $page "Emulation.setTouchEmulationEnabled" @{ enabled = $true; maxTouchPoints = 5 } | Out-Null
    }
    if ($Slowdown -gt 1) {
        Invoke-Cdp $page "Emulation.setCPUThrottlingRate" @{ rate = $Slowdown } | Out-Null
    }
    # Loaded afresh, on a phone too, where Chrome may show the tab as a run
    # before left it.
    Invoke-Cdp $page "Page.navigate" @{ url = $pageUrl } | Out-Null
    Wait-Until "return document.readyState === 'complete' && Array.isArray(window.__movesFrameNames);" "The page did not load"
    $names = @(Invoke-PageScript $page "return window.__movesFrameNames;")
    for ($k = 0; $k -lt $names.Count; $k++) {
        $at[[string]$names[$k]] = $k
    }
    foreach ($name in @("time", "pageMs", "actions", "steps", "aiMs", "switchingMs", "physicsMs", "drawingMs", "frameMs", "lostMs", "actionLengthMs", "stepLengthMs", "metres", "falls", "wanted", "doing", "hipsX", "floorX", "forwardX", "backX")) {
        if (-not $at.ContainsKey($name)) {
            throw "The page does not name $name among a frame's numbers (window.__movesFrameNames)."
        }
    }
    Wait-Until "const frame = window.__movesLastFrame; return !!frame && frame.length === window.__movesFrameNames.length;" "The fighter was not built and drawn" 90
    if ($Phone) {
        $screen = Invoke-PageScript $page "return { w: window.innerWidth, h: window.innerHeight, ratio: window.devicePixelRatio };"
        $Size = "{0}x{1} (x{2:N2})" -f $screen.w, $screen.h, $screen.ratio
        # The page keeps the screen on while it shows, as Android counts the
        # keys and fingers sent here as nobody using the phone
        # (touch_check.ps1 does the same).
        $lock = Invoke-Cdp $page "Runtime.evaluate" @{
            expression    = "navigator.wakeLock ? navigator.wakeLock.request('screen').then(() => 'kept on', error => 'not kept on: ' + error.message) : 'not kept on: no wake lock here'"
            awaitPromise  = $true
            returnByValue = $true
            userGesture   = $true
        }
        Write-Host "The phone's screen: $($lock.result.value)."
    }
    if ($Film) {
        # adb's screenrecord stops by itself after its time limit, at most
        # three minutes; the check stops it sooner when the play ends.
        $filmSeconds = [Math]::Min(180, [Math]::Ceiling(4 * $Hold + 10 + 60 * $Minutes))
        $recording = Start-Process $page.Adb -PassThru -WindowStyle Hidden -ArgumentList @(
            "-s", $page.Phone, "shell", "screenrecord", "--bit-rate", "16000000", "--time-limit", $filmSeconds, "/sdcard/rp-moves-check.mp4"
        )
    }

    # Every frame from here on, kept by the page until taken.
    Invoke-PageScript $page "window.__movesFrames = []; return true;" | Out-Null
    $clock.started = Get-Date
    Write-Host ""
    Write-Host ("Steering the Moves page on a {0} phone{1}{2}; every 10 s: frames a second and the share begun late, the page's time over a frame, the AI's and the engine's parts, drawing, steps of the world a frame, the play's speed, and how the fighter moved on the screen while it stepped:" -f $Size,
        $(if ($Phone) { " (Chrome on the phone)" } else { " (headless)" }), $(if ($Slowdown -gt 1) { ", the page $Slowdown times slower" }))
    # It stands a moment first.
    Wait-Page 1
    Invoke-Hold "right arrow" 1 $Hold -Key "Right"
    Invoke-Hold "left arrow" 2 $Hold -Key "Left"
    Invoke-Hold "no key" 0 2
    Invoke-Hold "finger on forward" 1 $Hold -Button "forward"
    Invoke-Hold "finger on back" 2 $Hold -Button "back"
    Invoke-Hold "no finger" 0 2
    # -Minutes: on as a player steers, with a long hold now and then.
    $longFrom = Get-Date
    while (((Get-Date) - $longFrom).TotalMinutes -lt $Minutes) {
        Invoke-Hold "D" 1 3 -Key "D"
        Invoke-Hold "no key" 0 1
        Invoke-Hold "A" 2 3 -Key "A"
        Invoke-Hold "no key" 0 1
        Invoke-Hold "finger on forward" 1 2 -Button "forward"
        Invoke-Hold "finger on back" 2 2 -Button "back"
        Invoke-Hold "no finger" 0 1
        Invoke-Hold "right arrow" 1 6 -Key "Right"
        Invoke-Hold "left arrow" 2 6 -Key "Left"
        Invoke-Hold "no key" 0 2
    }
    Update-Frames -Final
    $shot = Invoke-Cdp $page "Page.captureScreenshot" @{ format = "png" }
    [IO.File]::WriteAllBytes((Join-Path $Out "moves.png"), [Convert]::FromBase64String($shot.data))
} finally {
    if ($recording) {
        # Ends the recording, which writes the film out as it stops.
        & $page.Adb -s $page.Phone shell pkill -INT screenrecord 2>$null | Out-Null
        $recording.WaitForExit(10000) | Out-Null
        Start-Sleep -Seconds 1
        $filmPath = Join-Path $Out "phone.mp4"
        & $page.Adb -s $page.Phone pull /sdcard/rp-moves-check.mp4 $filmPath 2>$null | Out-Null
        & $page.Adb -s $page.Phone shell rm -f /sdcard/rp-moves-check.mp4 2>$null | Out-Null
        if (Test-Path -LiteralPath $filmPath) {
            Write-Host "wrote $filmPath"
        } else {
            $problems.Add("The phone's screen recording did not come back.")
        }
    }
    # On a phone the tab stays open: leave it blank, so the page stops and
    # the phone can cool.
    if ($Phone -and $page -and $page.Socket) {
        try {
            Invoke-Cdp $page "Page.navigate" @{ url = "about:blank" } | Out-Null
        } catch {
            # The tab is gone already.
        }
    }
    Stop-HeadlessBrowser $page
    if ($server -and -not $server.HasExited) {
        Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue
    }
}

# The tables.
$framesCsv = Join-Path $Out "frames.csv"
$lines = [System.Collections.Generic.List[string]]::new()
$lines.Add(($names -join ","))
foreach ($frame in $frames) {
    $lines.Add([string]::Join(",", $frame))
}
[IO.File]::WriteAllLines($framesCsv, $lines)
$periods | Export-Csv -LiteralPath (Join-Path $Out "periods.csv") -NoTypeInformation
$measured = @(Measure-Holds)
$measured | Export-Csv -LiteralPath (Join-Path $Out "holds.csv") -NoTypeInformation
Write-Host "wrote $framesCsv, periods.csv, holds.csv, and moves.png in $Out"

# Each hold, and whether the page read it and the fighter went its way.
Write-Host ""
Write-Host "Each hold: what was held and for how long, how soon the page read it, the seconds of play it gave, how far the fighter went, and its falls:"
foreach ($done in $measured) {
    Write-Host ("  {0,-18} {1,-8} {2,4:N1} s, read after {3,4} ms in {4,3}% of its frames, {5,4:N1} s played: {6,6:+0.00;-0.00} m{7}" -f $done.Input, $done.Move, $done.HeldS,
        $(if ($null -ne $done.ReadAfterMs) { $done.ReadAfterMs } else { "-" }), $done.ReadPct, $done.PlayedS, $done.WentM, $(if ($done.Falls -gt 0) { ", fell $($done.Falls)" }))
    if ($null -eq $done.ReadAfterMs) {
        $problems.Add("The page never read the $($done.Input) as $($done.Move) in its $($done.HeldS) s.")
    }
}
# A fighter that steps: at least 0.15 m a second of play forward and 0.1
# back, in some hold of each that played a second or more without a fall
# (the AIs walk about 0.6 m a second forward and 0.4 back).
foreach ($way in @(@{ Move = "forward"; Sign = 1; Least = 0.15 }, @{ Move = "back"; Sign = -1; Least = 0.1 })) {
    $judged = @($measured | Where-Object { $_.Move -eq $way.Move -and $_.Falls -eq 0 -and $_.PlayedS -ge 1 })
    $went = @($judged | Where-Object { $way.Sign * $_.WentM / $_.PlayedS -ge $way.Least })
    if ($judged.Count -eq 0) {
        $problems.Add("No hold $($way.Move) played a second or more without a fall, so whether the fighter steps $($way.Move) went unchecked.")
    } elseif ($went.Count -eq 0) {
        $problems.Add(("The fighter did not step {0}: in {1} hold(s) it went {2} m." -f $way.Move, $judged.Count, (($judged | ForEach-Object { $_.WentM.ToString("+0.00;-0.00") }) -join ", ")))
    }
}

# The whole play, and the fighter on the screen as it stepped.
if ($frames.Count -gt 2) {
    $all = Measure-Frames 0 ($frames.Count - 1) ((Get-Date) - $clock.started).TotalSeconds
    Write-Host ""
    Write-Host ("The whole play: {0:N1} fps, {1:N1}% of frames begun late against a {2:N1} ms refresh; frame {3:N1} ms on average, {4:N1} in 19 of 20, {5:N1} at most; the AI {6:N2} ms an action and changing moves {7:N2} ms; the engine {8:N1} ms a step ({9:N1} an action); drawing {10:N1} ms and the rest {11:N1} ms a frame; {12:N2} steps a frame (none in {13:N0}% of frames, one in {14:N0}%, several in {15:N0}%), the play at {16}% of real time, {17:N0} ms let go; {18} falls." -f `
            $all.Fps, $all.LatePct, $all.RefreshMs, $all.FrameMs, $all.P95Ms, $all.MaxMs, $all.AiMs, $all.SwitchMs, $all.StepMs, $all.ActionMs, $all.DrawMs, $all.RestMs,
        $all.StepsPerFrame, $all.NonePct, $all.OnePct, $all.SeveralPct, $all.SpeedPct, $all.LostMs, $all.Falls)
    Write-Host ("The frame time the game read, which the play and the view move by, was off the real gap between frames by {0:N1} ms (root mean square)." -f $all.ClockOffMs)
    if ($all.SteppingFrames -gt 0) {
        Write-Host ("While it stepped ({0} frames): its body was drawn where the frame before had it in {1:N0}% of frames; across the screen it went back and forth by {2:N1} px against its own average motion, turning {3:N0} times a second. Of that, the body's own moving, drawn, went back and forth {4:N1} px and the view following it {5:N1} px; the floor moved {6:N1} px a frame with the view." -f `
                $all.SteppingFrames, $all.StillPct, $all.ShakePx, $all.TurnsPerS, $all.BodyShakePx, $all.ViewShakePx, $all.FloorPx)
    }
}
foreach ($line in $errors | Select-Object -Unique) {
    $problems.Add("The page logged $line")
}
Write-Host ""
Write-Host "Moves on a $Size phone$(if ($Phone) { ', Chrome on the phone' } else { ', headless' })$(if ($Slowdown -gt 1) { ", $Slowdown times slower" }):"
if ($problems.Count -eq 0) {
    Write-Host "  the keys and the fingers steered the fighter forward and back, and the console stayed clean."
} else {
    $problems | ForEach-Object { Write-Host "  FAIL: $_" }
    exit 1
}
