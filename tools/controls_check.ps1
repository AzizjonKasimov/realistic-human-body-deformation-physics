<#
.SYNOPSIS
Plays every move of both fighters on the site's Fight page with every control
in headless browsers: the keyboard, two game controllers, and two phones.

.DESCRIPTION
Serves target\web, as built with build_web.ps1 -Fight, and opens the Fight
page in headless Edge (or Chrome) against the dummy, which only stands there,
so nothing but this check's presses moves a fighter. On the keyboard, then on
two fake controllers (a DualSense and an Xbox one), then on two phones, the
left fighter's player and then the right's steps in, punches, kicks, steps back,
and blocks. A step works when the game says that fighter went that way
(window.__fightStands), a punch or a kick when it lands clean, which the
game tells the player who made it by a light tick, in the controllers, which
stay connected while the keys play, or in the phone; and the block when its
fighter stands still behind it while his player holds a step too, and goes on
once it is let go.

Each phone is a browser of its own at a phone's size, held sideways. It opens
the link of the start card's QR code, types a name, taps Join, and presses its
buttons with a finger, so its presses go to the game as a real phone's do.
Both phones join through PeerJS's public server, so this needs the internet.

It prints a line for each control and takes about a minute. It exits 1 when a
move does not work, a phone cannot join, or a page logs an error. Screenshots
go to output\controls_check. pad_check.ps1 checks the rest of the controllers
(the start card, rumble, switching fighters) and that an iPhone cannot zoom
the phones' page; touch_check.ps1 -Fight the buttons on a touch screen.

.PARAMETER Port
Port to serve the web build on while the check runs.

.PARAMETER Browser
Path to a Chromium browser; Edge or Chrome is found by default.

.EXAMPLE
.\tools\build_web.ps1 -Fight ..\realistic_physics_fight; .\tools\controls_check.ps1
Builds the site with the Fight page and plays every control on it.
#>
param(
    [int]$Port = 8096,
    [string]$Browser = ""
)

. "$PSScriptRoot\common.ps1"
. "$PSScriptRoot\headless.ps1"

$repoRoot = Get-RepoRoot
$out = Join-Path $repoRoot "output\controls_check"
New-Item -ItemType Directory -Force $out | Out-Null
$siteDir = Join-Path $repoRoot "target\web"
if (-not (Test-Path -LiteralPath (Join-Path $siteDir "fight\index.html"))) {
    throw "No Fight page in $siteDir; build it with .\tools\build_web.ps1 -Fight <the game's checkout>."
}

$problems = [System.Collections.Generic.List[string]]::new()
$played = [System.Collections.Generic.List[string]]::new()
$sides = "left", "right"

# The least a step carries a fighter, in body heights: one step takes it 0.21
# to 0.35.
$aStep = 0.15
# How long a control may take to move the fighter or land a punch, in seconds:
# both take one or two, but a fighter knocked down gets up first.
$patience = 15

# Each fighter's keys, as the browser names them: the key, its code, and its
# number.
$keys = @(
    @{ right = @("d", "KeyD", 68); left = @("a", "KeyA", 65); punch = @("j", "KeyJ", 74); kick = @("k", "KeyK", 75); block = @("l", "KeyL", 76) },
    @{ left = @("ArrowLeft", "ArrowLeft", 37); right = @("ArrowRight", "ArrowRight", 39); punch = @(",", "Comma", 188); kick = @(".", "Period", 190); block = @("/", "Slash", 191) }
)
# Each controller's buttons, by their place in the standard layout, or its
# stick to the left (-1) or the right (1): the left fighter's steps to the right
# with the stick and to the left with the D-pad, punches with L2, and kicks with
# R1; the right one's the other way about, punches with X, and kicks with Y; and
# both block with the button over the left trigger.
$pads = @(
    @{ right = @{ stick = 1 }; left = @{ button = 14 }; punch = @{ button = 6 }; kick = @{ button = 5 }; block = @{ button = 4 } },
    @{ left = @{ stick = -1 }; right = @{ button = 15 }; punch = @{ button = 2 }; kick = @{ button = 3 }; block = @{ button = 4 } }
)
# The button that takes `$Fighter` in toward the other now, or back: a kick that put one
# down may have had them pass each other since they began.
function Get-Way([int]$Fighter, [string]$Move) {
    $stands = Invoke-PageScript $page "return window.__fightStands;"
    $right = [double]$stands[1 - $Fighter] -gt [double]$stands[$Fighter]
    if ($Move -eq "back") { $right = -not $right }
    return $(if ($right) { "right" } else { "left" })
}

# Notes what a page throws, or logs as an error or a warning.
function Watch-Console($Session, [string]$Whose) {
    $found = $problems
    $Session.OnEvent = {
        param($message)
        $params = $message.params
        if ($message.method -eq "Runtime.exceptionThrown") {
            $found.Add("$Whose logged an exception: $($params.exceptionDetails.text) $($params.exceptionDetails.exception.description)")
        } elseif ($message.method -eq "Runtime.consoleAPICalled" -and $params.type -in @("error", "warning", "assert")) {
            $found.Add("$Whose logged ($($params.type)): $(($params.args | ForEach-Object { $_.value ?? $_.description }) -join ' ')")
        }
    }.GetNewClosure()
    Invoke-Cdp $Session "Runtime.enable" | Out-Null
    Invoke-Cdp $Session "Page.enable" | Out-Null
}

# Waits until a page answers `$Script` with true.
function Wait-Until($Session, [string]$Script, [string]$What) {
    $deadline = (Get-Date).AddSeconds(30)
    while ($true) {
        $ready = $false
        try {
            $ready = Invoke-PageScript $Session $Script
        } catch {
            # The page was still being replaced.
        }
        if ($ready) {
            return
        }
        if ((Get-Date) -gt $deadline) {
            throw "$What within 30 s."
        }
        Start-Sleep -Milliseconds 100
    }
}

function Save-Screenshot($Session, [string]$Name) {
    $shot = Invoke-Cdp $Session "Page.captureScreenshot" @{ format = "png" }
    $path = Join-Path $out $Name
    [IO.File]::WriteAllBytes($path, [Convert]::FromBase64String($shot.data))
    Write-Host "wrote $path"
}

# A finger coming down in the middle of what each of `$Selectors` finds on a phone, and
# lifting again.
function Send-Finger($Phone, [string[]]$Selectors) {
    $id = 0
    $points = @(foreach ($selector in $Selectors) {
        $at = Invoke-PageScript $Phone "const r = document.querySelector('$selector').getBoundingClientRect(); return { x: r.x + r.width / 2, y: r.y + r.height / 2 };"
        $id++
        @{ x = $at.x; y = $at.y; id = $id; radiusX = 6; radiusY = 6; force = 1 }
    })
    Invoke-Cdp $Phone "Input.dispatchTouchEvent" @{ type = "touchStart"; touchPoints = $points } | Out-Null
}
function Send-FingerUp($Phone) {
    Invoke-Cdp $Phone "Input.dispatchTouchEvent" @{ type = "touchEnd"; touchPoints = @() } | Out-Null
}

# A fighter's move held down on one of the controls, or let go.
function Set-Move([string]$Control, [int]$Fighter, [string]$Move, [bool]$Down) {
    switch ($Control) {
        "keys" {
            $key, $code, $number = $keys[$Fighter][$Move]
            Invoke-Cdp $page "Input.dispatchKeyEvent" @{
                type = $(if ($Down) { "keyDown" } else { "keyUp" })
                key = $key; code = $code; windowsVirtualKeyCode = $number; nativeVirtualKeyCode = $number
            } | Out-Null
        }
        "controllers" {
            $on = $pads[$Fighter][$Move]
            $press = if ($on.ContainsKey("stick")) {
                "stick($Fighter, $(if ($Down) { $on.stick } else { 0 }), 0)"
            } else {
                "press($Fighter, $($on.button), $("$Down".ToLower()))"
            }
            Invoke-PageScript $page "window.__fakePads.$press; return true;" | Out-Null
        }
        "phones" {
            if ($Down) {
                Send-Finger $phones[$Fighter] ".key[data-button=$Move]"
            } else {
                Send-FingerUp $phones[$Fighter]
            }
        }
    }
}

# The punches and kicks of `$Fighter` that landed clean so far, by the light tick
# the game sends whoever made one (src/pads.rs, rumble_for: 90 ms on a phone).
function Get-Landed([string]$Control, [int]$Fighter) {
    if ($Control -eq "phones") {
        return [int](Invoke-PageScript $phones[$Fighter] "return window.__buzzes.filter(ms => ms === 90).length;")
    }
    return [int](Invoke-PageScript $page "return window.__rumbles.filter(rumble => rumble.index === $Fighter && rumble.strongMagnitude === 0 && rumble.weakMagnitude > 0).length;")
}

# Holds a step until it has carried the fighter `$Far` body heights its way,
# or, stepping in, to where its punches reach. Says how far it went.
function Test-Step([string]$Control, [int]$Fighter, [string]$Move, [double]$Far) {
    $button = Get-Way $Fighter $Move
    $way = if ($button -eq "right") { 1 } else { -1 }
    $from = [double](Invoke-PageScript $page "return window.__fightStands[$Fighter];")
    $deadline = (Get-Date).AddSeconds($patience)
    Set-Move $Control $Fighter $button $true
    do {
        Start-Sleep -Milliseconds 50
        $left, $right = Invoke-PageScript $page "return window.__fightStands;"
        $went = (@($left, $right)[$Fighter] - $from) * $way
        $there = $went -ge $Far -or ($Move -eq "in" -and $went -ge $aStep -and [Math]::Abs($right - $left) -lt 0.5)
    } while (-not $there -and (Get-Date) -lt $deadline)
    Set-Move $Control $Fighter $button $false
    # The step ends before the next move.
    Start-Sleep -Milliseconds 400
    if ($went -lt $aStep) {
        $problems.Add(("{0}, {1} fighter: {2} held for {3} s carried it {4:N2} body heights its way, less than a step (from {5:N2} from the middle; now they stand at {6:N2} and {7:N2})." -f $Control, $sides[$Fighter], $Move, $patience, $went, $from, $left, $right))
    }
    return $went
}

# Presses a punch or a kick, again when it misses, until one lands clean.
function Test-Strike([string]$Control, [int]$Fighter, [string]$Move) {
    $before = Get-Landed $Control $Fighter
    $deadline = (Get-Date).AddSeconds($patience)
    do {
        Set-Move $Control $Fighter $Move $true
        Start-Sleep -Milliseconds 100
        Set-Move $Control $Fighter $Move $false
        for ($wait = 0; $wait -lt 12 -and (Get-Landed $Control $Fighter) -eq $before; $wait++) {
            Start-Sleep -Milliseconds 50
        }
        $landed = (Get-Landed $Control $Fighter) -gt $before
    } while (-not $landed -and (Get-Date) -lt $deadline)
    if (-not $landed) {
        $problems.Add("$Control, $($sides[$Fighter]) fighter: no $Move landed clean in $patience s of presses.")
    }
}

# Holds the block and, behind it, a step back, which does not go while it is held.
function Test-Block([string]$Control, [int]$Fighter) {
    $button = Get-Way $Fighter "back"
    if ($Control -eq "phones") {
        Send-Finger $phones[$Fighter] ".key[data-button=block]", ".key[data-button=$button]"
    } else {
        Set-Move $Control $Fighter "block" $true
        Start-Sleep -Milliseconds 100
        Set-Move $Control $Fighter $button $true
    }
    Start-Sleep -Milliseconds 300
    $from = [double](Invoke-PageScript $page "return window.__fightStands[$Fighter];")
    Start-Sleep -Milliseconds 1200
    $went = [Math]::Abs([double](Invoke-PageScript $page "return window.__fightStands[$Fighter];") - $from)
    if ($Control -eq "phones") {
        Send-FingerUp $phones[$Fighter]
    } else {
        Set-Move $Control $Fighter $button $false
        Set-Move $Control $Fighter "block" $false
    }
    Start-Sleep -Milliseconds 400
    if ($went -gt 0.5 * $aStep) {
        $problems.Add(("{0}, {1} fighter: with the block held a step held too carried it {2:N2} body heights." -f $Control, $sides[$Fighter], $went))
    }
}

# Every move of both fighters on one of the controls.
function Test-Control([string]$Control, [string]$Named) {
    $before = $problems.Count
    # Each begins with the two where a fight begins: after the control before it they may stand at
    # the ropes, or as near as two stand, where a step has nowhere to go.
    foreach ($type in "keyDown", "keyUp") {
        Invoke-Cdp $page "Input.dispatchKeyEvent" @{ type = $type; key = "r"; code = "KeyR"; windowsVirtualKeyCode = 82; nativeVirtualKeyCode = 82 } | Out-Null
        Start-Sleep -Milliseconds 50
    }
    Start-Sleep -Milliseconds 1800
    $went = foreach ($fighter in 0, 1) {
        $in = Test-Step $Control $fighter "in" 0.9
        foreach ($strike in "punch", "kick") {
            Test-Strike $Control $fighter $strike
        }
        Test-Block $Control $fighter
        $back = Test-Step $Control $fighter "back" 0.35
        "the {0} fighter {1:N2} body heights in and {2:N2} back" -f $sides[$fighter], $in, $back
    }
    Save-Screenshot $page "$Control.png"
    if ($problems.Count -eq $before) {
        $played.Add("  $Named played every move of both fighters: $($went -join ', '), each punch and kick landed, and each block held him where he stood")
    }
}

# A phone's browser, ready to open the QR code's link.
function Start-Phone([int]$Fighter) {
    $phone = Start-HeadlessBrowser $Browser "controls-phone$Fighter"
    $phones[$Fighter] = $phone
    Watch-Console $phone "The $($sides[$Fighter]) fighter's phone"
    # The phone keeps what it buzzed for, and stays as it is held: Join would
    # turn it sideways in full screen.
    Invoke-Cdp $phone "Page.addScriptToEvaluateOnNewDocument" @{
        source = "delete Element.prototype.requestFullscreen; window.__buzzes = []; Object.defineProperty(Navigator.prototype, 'vibrate', { configurable: true, value: ms => { window.__buzzes.push(ms); return true; } });"
    } | Out-Null
    Invoke-Cdp $phone "Emulation.setTouchEmulationEnabled" @{ enabled = $true; maxTouchPoints = 5 } | Out-Null
    Invoke-Cdp $phone "Emulation.setDeviceMetricsOverride" @{
        width = 844; height = 390; deviceScaleFactor = 2; mobile = $true; screenOrientation = @{ type = "landscapePrimary"; angle = 90 }
    } | Out-Null
}

# The QR code's link opened on a phone, a name typed, and Join tapped.
function Join-Phone([int]$Fighter, [string]$Link) {
    $phone = $phones[$Fighter]
    $whose = "The $($sides[$Fighter]) fighter's phone"
    Invoke-Cdp $phone "Page.navigate" @{ url = $Link } | Out-Null
    Wait-Until $phone "return document.readyState === 'complete' && document.getElementById('join').classList.contains('shown');" "$whose showed no join screen"
    Invoke-PageScript $phone "document.getElementById('name').focus(); return true;" | Out-Null
    Invoke-Cdp $phone "Input.insertText" @{ text = "PHONE $($Fighter + 1)" } | Out-Null
    Send-Finger $phone "#join-button"
    Send-FingerUp $phone
    Wait-Until $phone "return ['pad', 'note'].some(id => document.getElementById(id).classList.contains('shown'));" "$whose did not join"
    $joined = Invoke-PageScript $phone "return { pad: document.getElementById('pad').classList.contains('shown'), who: document.getElementById('who').textContent, note: document.getElementById('note-title').textContent + ': ' + document.getElementById('note-text').textContent };"
    if (-not $joined.pad) {
        throw "$whose did not join: it said '$($joined.note)'."
    }
    if ($joined.who -notmatch "^$($sides[$Fighter]) fighter") {
        $problems.Add("The phone that joined as number $($Fighter + 1) says '$($joined.who)', not the $($sides[$Fighter]) fighter.")
    }
    Save-Screenshot $phone "phone-$($sides[$Fighter]).png"
}

$server = $null
$page = $null
$phones = @($null, $null)
try {
    $server = Start-Process pwsh -PassThru -WindowStyle Hidden -ArgumentList @(
        "-NoProfile", "-File", (Join-Path $PSScriptRoot "serve_web.ps1"), "-Port", $Port, "-Root", $siteDir
    )
    # A fake press is no gesture, so without this rule the page's sound would
    # log the browser's warning.
    $page = Start-HeadlessBrowser $Browser "controls" @("--autoplay-policy=no-user-gesture-required")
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

    # The Fight page against the dummy (src/opponent.rs, Level::Dummy, the
    # start card's fourth choice), its QR code shown before the fight starts.
    # Each phone's browser starts while the page does something of its own.
    Watch-Console $page "The Fight page"
    Invoke-Cdp $page "Page.addScriptToEvaluateOnNewDocument" @{
        source = (Get-FakePadsScript) + "`ntry { localStorage.setItem('fight-level', '3'); } catch (error) { /* about:blank keeps nothing. */ }"
    } | Out-Null
    Invoke-Cdp $page "Emulation.setDeviceMetricsOverride" @{ width = 1280; height = 720; deviceScaleFactor = 1; mobile = $false } | Out-Null
    Invoke-Cdp $page "Page.navigate" @{ url = $url + "fight/" } | Out-Null
    Wait-Until $page "return document.readyState === 'complete' && !!window.fightPhones;" "The Fight page did not load"
    Invoke-PageScript $page "document.getElementById('phones-button').click(); return true;" | Out-Null
    Start-Phone 0
    Wait-Until $page "return /^https?:/.test(document.getElementById('phones-link').textContent) || !document.getElementById('phones-problem').hidden;" "The start card showed no QR code"
    $card = Invoke-PageScript $page "const problem = document.getElementById('phones-problem'); return { link: document.getElementById('phones-link').textContent, problem: problem.hidden ? '' : problem.textContent };"
    Invoke-PageScript $page "window.__fakePads.connect(0, 'DualSense Wireless Controller (STANDARD GAMEPAD Vendor: 054c Product: 0ce6)'); window.__fakePads.connect(1, 'Xbox 360 Controller (XInput STANDARD GAMEPAD)'); document.getElementById('start').click(); return true;" | Out-Null
    Wait-Until $page "return !!window.__fightStands;" "The fight did not start"
    # The AI takes the fighters after their first second.
    $ready = (Get-Date).AddSeconds(1.5)
    Start-Phone 1
    while ((Get-Date) -lt $ready) {
        Start-Sleep -Milliseconds 50
    }

    Test-Control "keys" "The keyboard"
    Test-Control "controllers" "Two controllers"
    Invoke-PageScript $page "window.__fakePads.disconnect(0); window.__fakePads.disconnect(1); return true;" | Out-Null
    if (-not $card.link) {
        throw "The start card gave the phones no link: '$($card.problem)' (they need the internet: PeerJS's public server introduces them)."
    }
    # The first phone to join plays the left fighter, the next the right.
    Join-Phone 0 $card.link
    Join-Phone 1 $card.link
    Test-Control "phones" "Two phones"
} catch {
    $problems.Add("The check stopped: $($_.Exception.Message)")
} finally {
    if ($server -and -not $server.HasExited) {
        Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue
    }
    # All at once: each takes a few seconds to go.
    @($page) + $phones | Where-Object { $_ } | ForEach-Object -Parallel {
        . "$using:PSScriptRoot\headless.ps1"
        Stop-HeadlessBrowser $_
    }
}

Write-Host ""
Write-Host "Every move by every control on the Fight page:"
$played | ForEach-Object { Write-Host $_ }
$problems | ForEach-Object { Write-Host "  FAIL: $_" }
if ($problems.Count -gt 0) {
    exit 1
}
