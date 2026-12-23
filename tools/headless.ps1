# Drives a headless Edge or Chrome over the DevTools protocol, for the checks
# that need a real browser page: parity.ps1 (the self-test), touch_check.ps1
# (a phone's touches), moves_check.ps1 (the Moves page), analytics_check.ps1
# (visit counts), install_check.ps1, pad_check.ps1, and controls_check.ps1
# (the Fight page's controls). Dot-source it after common.ps1.

function Find-Browser([string]$Path) {
    if ($Path) {
        if (-not (Test-Path -LiteralPath $Path)) {
            throw "No browser at $Path"
        }
        return $Path
    }
    $candidates = @(
        "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
        "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe",
        "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
        "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
    )
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            return $candidate
        }
    }
    throw "Found neither Edge nor Chrome; pass -Browser with a Chromium browser's path."
}

# A script for Page.addScriptToEvaluateOnNewDocument that makes the page see
# itself running as an installed app opened from the home screen
# (display-mode: standalone), which a headless browser cannot open it as.
function Get-InstalledAppScript {
    return "const matchMedia = window.matchMedia.bind(window); window.matchMedia = query => /display-mode:\s*standalone/.test(query) ? { matches: true, media: query, onchange: null, addListener() {}, removeListener() {}, addEventListener() {}, removeEventListener() {}, dispatchEvent() { return false; } } : matchMedia(query);"
}

# A script for Page.addScriptToEvaluateOnNewDocument that puts fake game
# controllers in place of the browser's own: window.__fakePads connects one,
# presses its buttons (by their place in the standard layout: 0 cross or A, 2
# square or X, 3 triangle or Y, 6 and 7 the left and right triggers, 8 CREATE
# or VIEW, 9 OPTIONS or MENU, 14 and 15 the D-pad's left and right) and moves
# its left stick, and every rumble the page asks of one lands in
# window.__rumbles.
function Get-FakePadsScript {
    return @'
(() => {
  const slots = [null, null, null, null];
  window.__rumbles = [];
  const button = () => ({ pressed: false, touched: false, value: 0 });
  window.__fakePads = {
    // A controller the browser can rumble, unless rumble is false: Chrome
    // and Edge on Windows cannot rumble a DualSense.
    connect(index, id, rumble = true) {
      const pad = {
        id, index, connected: true, mapping: "standard", timestamp: performance.now(),
        axes: [0, 0, 0, 0], buttons: Array.from({ length: 17 }, button),
        vibrationActuator: rumble ? {
          type: "dual-rumble",
          playEffect(type, params) {
            window.__rumbles.push(Object.assign({ index, type }, params));
            return Promise.resolve("complete");
          },
          reset() { return Promise.resolve("complete"); }
        } : null
      };
      slots[index] = pad;
      const event = new Event("gamepadconnected");
      event.gamepad = pad;
      window.dispatchEvent(event);
    },
    disconnect(index) {
      slots[index] = null;
      window.dispatchEvent(new Event("gamepaddisconnected"));
    },
    press(index, which, down) {
      const pressed = slots[index].buttons[which];
      pressed.pressed = down;
      pressed.touched = down;
      pressed.value = down ? 1 : 0;
      slots[index].timestamp = performance.now();
    },
    stick(index, x, y) {
      slots[index].axes[0] = x;
      slots[index].axes[1] = y;
      slots[index].timestamp = performance.now();
    }
  };
  Object.defineProperty(Navigator.prototype, "getGamepads", {
    configurable: true, writable: true, value: function () { return slots.slice(); }
  });
})();
'@
}

# Starts a headless browser on a fresh profile and connects to its page. Pass
# the result to the other functions here, and to Stop-HeadlessBrowser in a
# finally block. A script block in its OnEvent receives each DevTools event
# that arrives while a command waits for its reply; one in its Watch receives
# the session and the event first, for a helper that keeps notes of its own
# beside the check's OnEvent (Block-VisitCounts in live_site.ps1).
function Start-HeadlessBrowser([string]$Path, [string]$Name, [string[]]$Arguments = @()) {
    $browserPath = Find-Browser $Path
    $profileDir = Join-Path ([IO.Path]::GetTempPath()) "rp-$Name-$PID"
    if (Test-Path -LiteralPath $profileDir) {
        Remove-Item -LiteralPath $profileDir -Recurse -Force
    }
    $session = [pscustomobject]@{
        Process    = $null
        ProfileDir = $profileDir
        Socket     = $null
        NextId     = 1
        OnEvent    = $null
        Watch      = $null
    }
    try {
        # Port 0 lets the browser pick a free DevTools port, which it writes
        # to DevToolsActivePort in its profile.
        $session.Process = Start-Process $browserPath -PassThru -ArgumentList (@(
                "--headless=new", "--remote-debugging-port=0", "--user-data-dir=`"$profileDir`"",
                "--no-first-run", "--no-default-browser-check", "--disable-extensions",
                "--enable-unsafe-swiftshader", "--window-size=1280,720"
            ) + @($Arguments | Where-Object { $_ }) + @("about:blank"))
        $portFile = Join-Path $profileDir "DevToolsActivePort"
        $deadline = (Get-Date).AddSeconds(30)
        while (-not (Test-Path -LiteralPath $portFile) -or -not (Get-Content -LiteralPath $portFile -ErrorAction SilentlyContinue)) {
            if ((Get-Date) -gt $deadline) {
                throw "The headless browser did not open its DevTools port."
            }
            Start-Sleep -Milliseconds 200
        }
        $devtoolsPort = (Get-Content -LiteralPath $portFile | Select-Object -First 1).Trim()
        $targets = Invoke-RestMethod "http://127.0.0.1:$devtoolsPort/json/list"
        $page = @($targets) | Where-Object { $_.type -eq "page" } | Select-Object -First 1
        if (-not $page) {
            throw "The headless browser has no page to drive."
        }
        $session.Socket = [System.Net.WebSockets.ClientWebSocket]::new()
        $session.Socket.Options.KeepAliveInterval = [TimeSpan]::Zero
        $session.Socket.ConnectAsync([Uri]$page.webSocketDebuggerUrl, [Threading.CancellationToken]::None).GetAwaiter().GetResult() | Out-Null
        return $session
    } catch {
        Stop-HeadlessBrowser $session
        throw
    }
}

# Opens another tab in the browser of `$Session` (from Start-HeadlessBrowser)
# and connects to it, for a check that needs two pages open at once, such as
# the Fight page and a phone's page joining it (pad_check.ps1). The tab takes
# the same functions; Stop-HeadlessBrowser on it closes the tab alone.
function Open-HeadlessTab($Session) {
    $portFile = Join-Path $Session.ProfileDir "DevToolsActivePort"
    $devtoolsPort = (Get-Content -LiteralPath $portFile | Select-Object -First 1).Trim()
    # The browser opens a tab only for a PUT.
    $target = Invoke-RestMethod -Method Put "http://127.0.0.1:$devtoolsPort/json/new?about:blank"
    $tab = [pscustomobject]@{
        Process      = $null
        ProfileDir   = $null
        Socket       = $null
        NextId       = 1
        OnEvent      = $null
        Watch        = $null
        TabId        = $target.id
        DevToolsPort = $devtoolsPort
    }
    try {
        $tab.Socket = [System.Net.WebSockets.ClientWebSocket]::new()
        $tab.Socket.Options.KeepAliveInterval = [TimeSpan]::Zero
        $tab.Socket.ConnectAsync([Uri]$target.webSocketDebuggerUrl, [Threading.CancellationToken]::None).GetAwaiter().GetResult() | Out-Null
        return $tab
    } catch {
        Stop-HeadlessBrowser $tab
        throw
    }
}

# Finds adb, from the PATH or the Android SDK's usual place.
function Find-Adb {
    $command = Get-Command adb -ErrorAction SilentlyContinue
    if ($command) {
        return $command.Source
    }
    $sdk = Join-Path $env:LOCALAPPDATA "Android\Sdk\platform-tools\adb.exe"
    if (Test-Path -LiteralPath $sdk) {
        return $sdk
    }
    throw "Found no adb; install Android's platform tools, or put adb on the PATH."
}

# The phone adb reaches: `$Serial` if given, else the only one connected.
function Find-Phone([string]$Adb, [string]$Serial) {
    $phones = @(& $Adb devices | Select-Object -Skip 1 | Where-Object { $_ -match "\tdevice$" } | ForEach-Object { ($_ -split "\t")[0] })
    if ($Serial) {
        if ($phones -notcontains $Serial) {
            throw "adb does not reach $Serial (it reaches: $($phones -join ', '))."
        }
        return $Serial
    }
    if ($phones.Count -eq 0) {
        throw "adb reaches no phone: plug it in, or turn on Wireless debugging on it."
    }
    if ($phones.Count -gt 1) {
        throw "adb reaches several phones ($($phones -join ', ')); pass -Serial."
    }
    return $phones[0]
}

# Opens `$Url` in Chrome on an Android phone and connects to that tab over
# Chrome's DevTools, which adb forwards to this PC: the same kind of session
# Start-HeadlessBrowser gives, for the same functions. `$Port` on the phone
# reaches the same port on this PC (adb reverse), so the phone loads a build
# this PC serves at http://localhost:<port>/. The phone must be unlocked, its
# screen on. Stop-HeadlessBrowser closes the link again.
function Start-PhoneBrowser([string]$Serial, [string]$Url, [int]$Port) {
    $adb = Find-Adb
    $phone = Find-Phone $adb $Serial
    $session = [pscustomobject]@{
        Process    = $null
        ProfileDir = $null
        Socket     = $null
        NextId     = 1
        OnEvent    = $null
        Watch      = $null
        Adb        = $adb
        Phone      = $phone
        Forwarded  = $null
        Reversed   = $Port
    }
    try {
        & $adb -s $phone reverse "tcp:$Port" "tcp:$Port" | Out-Null
        # One tab for every run: Chrome opens a link from the same app id in
        # the tab it opened before.
        & $adb -s $phone shell am start -a android.intent.action.VIEW -d "'$Url'" -p com.android.chrome --es com.android.browser.application_id rp-touch-check | Out-Null
        $devtoolsPort = 9300 + ($PID % 600)
        & $adb -s $phone forward "tcp:$devtoolsPort" localabstract:chrome_devtools_remote | Out-Null
        $session.Forwarded = $devtoolsPort
        $deadline = (Get-Date).AddSeconds(30)
        $tab = $null
        while (-not $tab) {
            try {
                $tabs = Invoke-RestMethod "http://127.0.0.1:$devtoolsPort/json/list" -TimeoutSec 3
                $tab = @($tabs) | Where-Object { $_.type -eq "page" -and $_.url.StartsWith($Url.Split("?")[0]) } | Select-Object -First 1
            } catch {
                # Chrome is still starting.
            }
            if (-not $tab) {
                if ((Get-Date) -gt $deadline) {
                    throw "Chrome on the phone showed no tab at $Url within 30 s (is the phone unlocked?)."
                }
                Start-Sleep -Milliseconds 500
            }
        }
        $socketUrl = "ws://127.0.0.1:$devtoolsPort/devtools/page/$($tab.id)"
        $session.Socket = [System.Net.WebSockets.ClientWebSocket]::new()
        $session.Socket.Options.KeepAliveInterval = [TimeSpan]::Zero
        $session.Socket.ConnectAsync([Uri]$socketUrl, [Threading.CancellationToken]::None).GetAwaiter().GetResult() | Out-Null
        return $session
    } catch {
        Stop-HeadlessBrowser $session
        throw
    }
}

# What the phone reports of its heat and its processor's clocks now: the
# thermal status (0 none, then light, moderate, severe, critical), the
# chip's and the skin's temperatures, and each group of cores' clock and the
# most it may run at now, in GHz.
function Get-PhoneHeat($Session) {
    $adb = $Session.Adb
    $thermal = @(& $adb -s $Session.Phone shell dumpsys thermalservice)
    $status = $null
    $temperatures = @{}
    $fromHal = $false
    foreach ($line in $thermal) {
        if ($null -eq $status -and $line -match "^Thermal Status: (\d+)") {
            $status = [int]$Matches[1]
        }
        if ($line -match "^Current temperatures from HAL") {
            $fromHal = $true
            continue
        }
        if ($fromHal -and $line -match "mValue=([-\d.]+), mType=\d+, mName=(\w+)") {
            $temperatures[$Matches[2]] = [double]$Matches[1]
        } elseif ($fromHal -and $line -notmatch "^\s") {
            $fromHal = $false
        }
    }
    $clocks = @(& $adb -s $Session.Phone shell 'for p in /sys/devices/system/cpu/cpufreq/policy*; do echo "$(cat $p/related_cpus) $(cat $p/scaling_cur_freq) $(cat $p/scaling_max_freq)"; done' 2>$null)
    $cores = @($clocks | ForEach-Object {
            $parts = $_.Trim() -split "\s+"
            if ($parts.Count -ge 3) {
                [pscustomobject]@{
                    Cpus  = "cpu$($parts[0])-$($parts[$parts.Count - 3])"
                    Ghz   = [Math]::Round([double]$parts[-2] / 1e6, 2)
                    MaxGhz = [Math]::Round([double]$parts[-1] / 1e6, 2)
                }
            }
        })
    return [pscustomobject]@{
        Status = $status
        Chip   = $temperatures["AP"]
        Skin   = $temperatures["SKIN"]
        Cores  = $cores
    }
}

function Stop-HeadlessBrowser($Session) {
    if (-not $Session) {
        return
    }
    if ($Session.Socket) {
        $Session.Socket.Dispose()
    }
    if ($Session.PSObject.Properties["TabId"]) {
        try {
            Invoke-RestMethod -Method Put "http://127.0.0.1:$($Session.DevToolsPort)/json/close/$($Session.TabId)" -TimeoutSec 3 | Out-Null
        } catch {
            # The browser has gone already.
        }
        return
    }
    if ($Session.PSObject.Properties["Phone"]) {
        if ($Session.Forwarded) {
            & $Session.Adb -s $Session.Phone forward --remove "tcp:$($Session.Forwarded)" 2>$null | Out-Null
        }
        if ($Session.Reversed) {
            & $Session.Adb -s $Session.Phone reverse --remove "tcp:$($Session.Reversed)" 2>$null | Out-Null
        }
        return
    }
    # Every process of this browser, found by its profile, which is this
    # check's alone. The one Start-Process gave has often ended by now: Edge
    # hands over to another, and stopping only that one left the browser
    # playing its page for hours, four of them taking a third of the PC
    # (2026-12-22: parity.ps1 took 8 minutes instead of 2). On Linux, where
    # these checks run on GitHub's computers, the one started is the browser.
    for ($attempt = 0; $IsWindows -and $attempt -lt 10; $attempt++) {
        $left = @(Get-CimInstance Win32_Process -Filter "Name='msedge.exe' OR Name='chrome.exe'" |
                Where-Object { $_.CommandLine -and $_.CommandLine.Contains($Session.ProfileDir) })
        if (-not $left) {
            break
        }
        $left | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Start-Sleep -Milliseconds 200
    }
    if ($Session.Process -and -not $Session.Process.HasExited) {
        Stop-Process -Id $Session.Process.Id -Force -ErrorAction SilentlyContinue
    }
    # The browser's helper processes hold the profile for a moment.
    for ($attempt = 0; $attempt -lt 20 -and (Test-Path -LiteralPath $Session.ProfileDir); $attempt++) {
        Start-Sleep -Milliseconds 250
        Remove-Item -LiteralPath $Session.ProfileDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Receive-CdpMessage([System.Net.WebSockets.ClientWebSocket]$Socket) {
    $buffer = [byte[]]::new(1MB)
    $message = [IO.MemoryStream]::new()
    do {
        $segment = [ArraySegment[byte]]::new($buffer)
        $result = $Socket.ReceiveAsync($segment, [Threading.CancellationToken]::None).GetAwaiter().GetResult()
        if ($result.MessageType -eq [System.Net.WebSockets.WebSocketMessageType]::Close) {
            throw "The browser closed the DevTools connection."
        }
        $message.Write($buffer, 0, $result.Count)
    } while (-not $result.EndOfMessage)
    return [Text.Encoding]::UTF8.GetString($message.ToArray())
}

# Sends one DevTools command without waiting for its reply and returns its id.
function Send-Cdp($Session, [string]$Method, [hashtable]$Params = @{}) {
    $id = $Session.NextId
    $Session.NextId = $id + 1
    $request = @{ id = $id; method = $Method; params = $Params } | ConvertTo-Json -Depth 8 -Compress
    $bytes = [Text.Encoding]::UTF8.GetBytes($request)
    $segment = [ArraySegment[byte]]::new($bytes)
    $Session.Socket.SendAsync($segment, [System.Net.WebSockets.WebSocketMessageType]::Text, $true, [Threading.CancellationToken]::None).GetAwaiter().GetResult() | Out-Null
    return $id
}

# Sends one DevTools command and returns its result. Events that arrive in
# the meantime go to the session's Watch and OnEvent; replies to commands
# sent with Send-Cdp are dropped, with a warning when the command failed.
function Invoke-Cdp($Session, [string]$Method, [hashtable]$Params = @{}) {
    $id = Send-Cdp $Session $Method $Params
    while ($true) {
        $message = Receive-CdpMessage $Session.Socket | ConvertFrom-Json -Depth 64
        if ($message.id -eq $id) {
            if ($message.error) {
                throw "$Method failed: $($message.error.message)"
            }
            return $message.result
        }
        if ($message.method) {
            if ($Session.Watch) {
                & $Session.Watch $Session $message
            }
            if ($Session.OnEvent) {
                & $Session.OnEvent $message
            }
        } elseif ($message.error) {
            Write-Warning "DevTools command $($message.id) failed: $($message.error.message)"
        }
    }
}

# Runs JavaScript in the page as the body of an async function and returns
# what it returns, passed through JSON.
function Invoke-PageScript($Session, [string]$Body) {
    $result = Invoke-Cdp $Session "Runtime.evaluate" @{
        expression    = "(async () => { $Body })().then(value => JSON.stringify(value === undefined ? null : value))"
        awaitPromise  = $true
        returnByValue = $true
    }
    if ($result.exceptionDetails) {
        $details = $result.exceptionDetails
        $reason = if ($details.exception.description) { $details.exception.description } else { $details.text }
        throw "Page script failed: $reason"
    }
    return $result.result.value | ConvertFrom-Json -Depth 32
}
