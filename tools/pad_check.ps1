<#
.SYNOPSIS
Plays the site's Fight page with fake game controllers in a headless browser:
a DualSense for the player, then an Xbox controller for a friend.

.DESCRIPTION
Serves target\web, as built with build_web.ps1 -Fight, and opens the Fight
page in headless Edge (or Chrome) with the browser's Gamepad API replaced,
before the page loads, by fake controllers that this script presses. It
checks that:

- the start card asks for a controller, then names the DualSense once it is
  connected and shows its buttons beside the keys, and says so of a
  controller the browser cannot rumble;
- cross on it starts the fight;
- the game gives it the left fighter (window.__fightPads), and the stick held
  right walks in, L2 and square jab, L1 blocks, the stick down ducks and up
  leans back (the page counts fight-step, fight-punch, fight-block,
  fight-duck, fight-lean, and fight-controller), and the buttons show its
  symbols;
- a second controller, an Xbox one, gets the right fighter, and its RT
  crosses as player 2 (fight-two-players);
- clean punches rumble the controllers of both players, the one whose punch
  landed and the one hit (each fake controller records its rumbles);
- a key of the left fighter's turns the buttons back to keys, CREATE moves a
  controller to the other fighter;
- a DualSense the browser cannot rumble (as Chrome and Edge on Windows
  cannot) opens the browser's window for picking it on its first press, once
  a visit, and the start card and a button during the fight offer it too;
  once picked, the page drives it over a fake WebHID on Bluetooth: its
  effects reports, their CRC-32s, rumble started and stopped, and its own
  input reports playing the fighter;
- a phone cannot zoom its page on an iPhone (since Fight v0.11.3): Show the
  QR code gives a link, which a second tab opens at an iPhone's sizes,
  sideways (844x390) and upright (390x844), with an iPhone's safe areas put
  in (desktop browsers report them as 0); on its join screen and, once it
  has joined, on its controller, the check reads where iPhone Safari would
  let a touch pinch-zoom or double-tap-zoom the page, by WebKit's own
  touch-action rules, every 2 px. Safari ignores the viewport's
  user-scalable=no, and once anything zooms the page, double taps zoom it
  too, so the controller must allow neither anywhere and the join screen no
  pinch anywhere. It prints the shares, and its screenshots mark the places
  (red pinch, orange double tap). The phone joins through PeerJS's public
  server, so this needs the internet;
- and neither page logs errors.

Screenshots go to output\pad_check. No agent can press a real controller's
buttons: this checks the page's and the game's side, not the browser's
reading of a real controller, its rumble motors, or whether a real press
starts the sound (Chrome and Edge treat one as a gesture; a fake press is not
one, so the browser runs here without its autoplay rule). Nor is the phone
an iPhone: the zoom is judged by WebKit's rules read from its source, not by
Safari itself.

.PARAMETER Size
The window in CSS pixels, WIDTHxHEIGHT.

.PARAMETER Port
Port to serve the web build on while the check runs.

.PARAMETER Browser
Path to a Chromium browser; Edge or Chrome is found by default.

.EXAMPLE
.\tools\build_web.ps1 -Fight ..\realistic_physics_fight; .\tools\pad_check.ps1
The Fight page with a fake DualSense and Xbox controller at 1280x720.
#>
param(
    [string]$Size = "1280x720",
    [int]$Port = 8094,
    [string]$Browser = ""
)

. "$PSScriptRoot\common.ps1"
. "$PSScriptRoot\headless.ps1"

$repoRoot = Get-RepoRoot
$out = Join-Path $repoRoot "output\pad_check"
New-Item -ItemType Directory -Force $out | Out-Null
$width, $height = $Size -split "[xX]" | ForEach-Object { [int]$_ }
if (-not $width -or -not $height) {
    throw "-Size should look like 1280x720."
}
$siteDir = Join-Path $repoRoot "target\web"
if (-not (Test-Path -LiteralPath (Join-Path $siteDir "fight\index.html"))) {
    throw "No Fight page in $siteDir; build it with .\tools\build_web.ps1 -Fight <the game's checkout>."
}

$problems = [System.Collections.Generic.List[string]]::new()
$errors = [System.Collections.Generic.List[string]]::new()
$phoneErrors = [System.Collections.Generic.List[string]]::new()
$phoneLines = [System.Collections.Generic.List[string]]::new()

# Fake controllers in place of the browser's own, before the page's scripts
# run: window.__fakePads connects one, presses its buttons (by their place in
# the standard layout: 0 cross or A, 2 square or X, 3 triangle or Y, 5 R1 or
# RB, 8 CREATE or VIEW, 9 OPTIONS or MENU) and moves its left stick, and every
# rumble the page asks of one lands in window.__rumbles.
$fakeGamepads = @"
(() => {
  const slots = [null, null, null, null];
  window.__rumbles = [];
  const button = () => ({ pressed: false, touched: false, value: 0 });
  window.__fakePads = {
    // A controller the browser can rumble, unless rumble is false: Chrome
    // and Edge on Windows cannot rumble a DualSense. (No backticks in this
    // script: PowerShell reads them as escapes inside the here-string.)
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
"@

# A fake DualSense on Bluetooth behind a fake WebHID, which the page drives
# itself for its rumble (the game's web/dualsense.js): the browser's window
# for picking it counts each opening in window.__fakeHid.requests and picks
# it while window.__fakeHid.grant is true (else closes with none), its
# firmware reads as 3.16, every report the page sends it lands in
# window.__hidReports, and window.__fakeHid.input sends a full
# Bluetooth input report (id 0x31) of sticks and triggers from 0 to 255 and
# button bytes: face (0x10 square, 0x20 cross; the D-pad hat in the low half,
# 8 for none), shoulders (0x01 L1, 0x02 R1), middle (0x01 PS).
$fakeHid = @"
(() => {
  window.__hidReports = [];
  let granted = [];
  const listeners = [];
  const device = {
    vendorId: 0x054c, productId: 0x0ce6, productName: "DualSense Wireless Controller", opened: false,
    collections: [{ usagePage: 1, usage: 5, outputReports: [{ reportId: 0x31 }], inputReports: [{ reportId: 0x01 }, { reportId: 0x31 }] }],
    open() { this.opened = true; return Promise.resolve(); },
    close() { this.opened = false; return Promise.resolve(); },
    receiveFeatureReport(id) {
      const bytes = new Uint8Array(64);
      bytes[0] = id;
      bytes[44] = 0x10;
      bytes[45] = 0x03;
      return Promise.resolve(new DataView(bytes.buffer));
    },
    sendReport(id, data) {
      const view = data instanceof DataView ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data.buffer || data, data.byteOffset || 0, data.byteLength);
      window.__hidReports.push({ id, bytes: Array.from(view), at: performance.now() });
      return Promise.resolve();
    },
    addEventListener(type, listener) { if (type === "inputreport") { listeners.push(listener); } }
  };
  window.__fakeHid = {
    requests: 0,
    grant: true,
    input(state) {
      const data = new Uint8Array(77);
      data[1] = state.lx ?? 128;
      data[2] = state.ly ?? 128;
      data[3] = state.rx ?? 128;
      data[4] = state.ry ?? 128;
      data[5] = state.l2 ?? 0;
      data[6] = state.r2 ?? 0;
      data[8] = (state.hat ?? 8) | (state.face ?? 0);
      data[9] = state.shoulders ?? 0;
      data[10] = state.middle ?? 0;
      const event = { reportId: 0x31, data: new DataView(data.buffer), device };
      listeners.forEach(listener => listener(event));
    }
  };
  const hid = {
    getDevices() { return Promise.resolve(granted.slice()); },
    requestDevice() {
      window.__fakeHid.requests += 1;
      if (!window.__fakeHid.grant) { return Promise.resolve([]); }
      granted = [device];
      return Promise.resolve([device]);
    },
    addEventListener() {}
  };
  Object.defineProperty(Navigator.prototype, "hid", { configurable: true, get() { return hid; } });
})();
"@

# The standard CRC-32, written apart from the page's (bit by bit, no table),
# and whether every Bluetooth report the page sent the fake DualSense ends
# in the CRC-32 of 0xA2, its id, and its bytes.
$checkHidReports = @"
const crc = bytes => { let c = 0xffffffff; for (const b of bytes) { c ^= b; for (let k = 0; k < 8; k++) { c = (c >>> 1) ^ (0xedb88320 & -(c & 1)); } } return (c ^ 0xffffffff) >>> 0; };
const known = crc(Array.from("123456789", ch => ch.charCodeAt(0)));
const pageKnown = window.fightDualSense.crc32(new TextEncoder().encode("123456789"));
return {
  known, pageKnown, now: performance.now(),
  reports: window.__hidReports.map(report => {
    const stored = (report.bytes[73] | (report.bytes[74] << 8) | (report.bytes[75] << 16) | (report.bytes[76] << 24)) >>> 0;
    return {
      id: report.id, length: report.bytes.length, at: report.at,
      crcGood: report.bytes.length === 77 && crc([0xa2, report.id].concat(report.bytes.slice(0, 73))) === stored,
      magic: report.bytes[1], flags: report.bytes[2], improved: report.bytes[40], weak: report.bytes[4], strong: report.bytes[5]
    };
  })
};
"@

# An iPhone's screen in CSS pixels, held sideways and upright, with its safe
# areas (top, right, bottom, left): the strips beside its notch and its home
# bar, which the phone's page keeps its buttons out of
# (env(safe-area-inset-*)) and which desktop browsers report as 0.
$iphones = @(
    @{ Name = "sideways"; Width = 844; Height = 390; Insets = @(0, 59, 0, 59); Orientation = @{ type = "landscapePrimary"; angle = 90 } },
    @{ Name = "upright"; Width = 390; Height = 844; Insets = @(59, 0, 34, 0); Orientation = @{ type = "portraitPrimary"; angle = 0 } }
)

# Where iPhone Safari would let a touch zoom the page, by WebKit's own rules
# (WebKit main at 469afa6c46be, 2026-12-14): the used touch-action of the
# element under each point (StyleAdjuster.cpp, computeUsedTouchAction; a box
# whose overflow is auto or scroll starts again from auto, and Chrome reports
# overlay as auto too), pinch zoom allowed by auto, manipulation, or
# pinch-zoom in it (TouchAction.h, touchActionsAllowPinchZoom), and double-tap
# zoom, which Safari turns on once the page is off its start size
# (WKWebViewIOS.mm, _allowsDoubleTapGestures), allowed unless it is none or
# manipulation (TouchAction.h, touchActionAllowsDoubleTapToZoom, checked for
# each touch by WKTouchActionGestureRecognizer.mm). WebKit also turns double
# taps off for a tap on a button or link under any touch-action but auto
# (Element::allowsDoubleTapGesture), which this leaves out: it can count a
# double tap that Safari would refuse, never miss one it would allow.
# zoomCoverage("pinch" or "both") counts every 2 px of the window and returns
# the shares in percent and the places allowing what it judges, which it also
# marks on the page (#zoom-overlay: red pinch, orange double tap alone) for a
# screenshot.
$zoomCoverage = @'
const zoomCoverage = judge => {
  const step = 2;
  const usedOf = new Map();
  const used = element => {
    if (!element) {
      return "auto";
    }
    if (usedOf.has(element)) {
      return usedOf.get(element);
    }
    const style = getComputedStyle(element);
    // A box that scrolls starts again from auto; then a value of its own
    // narrows what it inherits from its parent.
    const scrolls = ["auto", "scroll"].includes(style.overflowX) || ["auto", "scroll"].includes(style.overflowY);
    let value = scrolls ? "auto" : used(element.parentElement);
    const own = style.touchAction;
    if (own === "auto") {
      // Inherited as it is.
    } else if (value === "none" || own === "none") {
      value = "none";
    } else if (value === "auto" || value === "manipulation") {
      value = own;
    } else if (own !== "manipulation") {
      const have = value.split(" ");
      const shared = own.split(" ").filter(part => have.includes(part));
      value = shared.length ? shared.join(" ") : "none";
    }
    usedOf.set(element, value);
    return value;
  };
  const describe = element => element
    ? element.tagName.toLowerCase() + (element.id ? "#" + element.id : "") + Array.from(element.classList, name => "." + name).join("")
    : "(nothing)";
  const width = innerWidth;
  const height = innerHeight;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const marks = canvas.getContext("2d");
  const places = new Map();
  let total = 0;
  let pinch = 0;
  let doubleTap = 0;
  for (let y = step / 2; y < height; y += step) {
    for (let x = step / 2; x < width; x += step) {
      const element = document.elementFromPoint(x, y);
      const value = used(element);
      const pinches = value === "auto" || value === "manipulation" || value.split(" ").includes("pinch-zoom");
      const taps = value !== "none" && value !== "manipulation";
      total += 1;
      pinch += pinches ? 1 : 0;
      doubleTap += taps ? 1 : 0;
      if (pinches || (taps && judge === "both")) {
        const place = describe(element) + " [" + value + "]";
        places.set(place, (places.get(place) || 0) + 1);
        marks.fillStyle = pinches ? "rgba(255, 0, 0, 0.55)" : "rgba(255, 150, 0, 0.55)";
        marks.fillRect(x - step / 2, y - step / 2, step, step);
      }
    }
  }
  canvas.id = "zoom-overlay";
  canvas.style.cssText = "position: fixed; left: 0; top: 0; width: " + width + "px; height: " + height + "px; pointer-events: none; z-index: 99999;";
  document.body.appendChild(canvas);
  const share = count => 100 * count / total;
  return {
    viewport: width + "x" + height,
    pinch: share(pinch),
    doubleTap: share(doubleTap),
    where: Array.from(places.entries()).sort((a, b) => b[1] - a[1]).slice(0, 6)
      .map(entry => entry[0] + " " + share(entry[1]).toFixed(1) + "%")
  };
};
'@

# The safe areas and window the phone's page sees, to make sure the browser
# put them in.
$phoneScreen = @'
const probe = document.createElement("div");
probe.style.cssText = "position: fixed; visibility: hidden; padding: env(safe-area-inset-top) env(safe-area-inset-right) env(safe-area-inset-bottom) env(safe-area-inset-left);";
document.body.appendChild(probe);
const style = getComputedStyle(probe);
const insets = [style.paddingTop, style.paddingRight, style.paddingBottom, style.paddingLeft].map(parseFloat);
probe.remove();
return { insets: insets, width: innerWidth, height: innerHeight, upright: matchMedia("(orientation: portrait)").matches };
'@

# A share of the screen as the check prints it.
function Format-Share([double]$Share) {
    if ($Share -gt 0 -and $Share -lt 0.05) {
        return "under 0.1%"
    }
    return "{0:0.0}%" -f $Share
}

# Waits while the page keeps drawing frames.
function Wait-Page([double]$Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Milliseconds 100
        Invoke-PageScript $page "return true;" | Out-Null
    }
}

# Waits until the page (or the tab `$Session`) answers `$Script` with true.
function Wait-Until([string]$Script, [string]$What, $Session = $page) {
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
        Start-Sleep -Milliseconds 250
    }
}

function Save-Screenshot([string]$Name, $Session = $page) {
    $shot = Invoke-Cdp $Session "Page.captureScreenshot" @{ format = "png" }
    $path = Join-Path $out $Name
    [IO.File]::WriteAllBytes($path, [Convert]::FromBase64String($shot.data))
    Write-Host "wrote $path"
}

# The start card's line about the controllers, once it matches `$Pattern`
# or after 10 s. The card changes on the page's next frame, which a busy PC
# can hold back for longer than a fixed wait.
function Wait-PadsLine([string]$Pattern) {
    $deadline = (Get-Date).AddSeconds(10)
    while ($true) {
        $line = Invoke-PageScript $page "return document.getElementById('pads').textContent;"
        if ($line -match $Pattern -or (Get-Date) -gt $deadline) {
            return $line
        }
        Start-Sleep -Milliseconds 100
    }
}

# What the page counted so far (web/analytics.js), by name.
function Get-Counted {
    return @(Invoke-PageScript $page "return (window.__analytics || []).map(event => event.name);")
}

# A fake controller's button, pressed and let go, or held for a while.
function Send-Press([int]$Pad, [int]$Button, [double]$Hold = 0.15, [double]$Then = 0.3) {
    Invoke-PageScript $page "window.__fakePads.press($Pad, $Button, true); return true;" | Out-Null
    Wait-Page $Hold
    Invoke-PageScript $page "window.__fakePads.press($Pad, $Button, false); return true;" | Out-Null
    Wait-Page $Then
}

# A fake controller's left stick held at (X, Y) for a while, then let go.
function Send-Stick([int]$Pad, [double]$X, [double]$Y, [double]$Hold, [double]$Then = 0.3) {
    Invoke-PageScript $page "window.__fakePads.stick($Pad, $X, $Y); return true;" | Out-Null
    Wait-Page $Hold
    Invoke-PageScript $page "window.__fakePads.stick($Pad, 0, 0); return true;" | Out-Null
    Wait-Page $Then
}

# Which fighter each controller plays, and whose buttons the screen shows, as
# the game told the page.
function Get-Pads {
    return Invoke-PageScript $page "return window.__fightPads || null;"
}

$server = $null
$page = $null
$phone = $null
$fps = 0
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

    # A fake press is no gesture, so without this rule the page's sound,
    # started by a press of cross, would log the browser's warning.
    $page = Start-HeadlessBrowser $Browser "pads" @("--autoplay-policy=no-user-gesture-required")
    $page.OnEvent = {
        param($message)
        $params = $message.params
        if ($message.method -eq "Runtime.exceptionThrown") {
            $errors.Add("exception: $($params.exceptionDetails.text) $($params.exceptionDetails.exception.description)")
        } elseif ($message.method -eq "Runtime.consoleAPICalled" -and $params.type -in @("error", "warning", "assert")) {
            $errors.Add("console $($params.type): $(($params.args | ForEach-Object { $_.value ?? $_.description }) -join ' ')")
        }
    }
    Invoke-Cdp $page "Runtime.enable" | Out-Null
    Invoke-Cdp $page "Page.enable" | Out-Null
    Invoke-Cdp $page "Page.addScriptToEvaluateOnNewDocument" @{ source = $fakeGamepads } | Out-Null
    Invoke-Cdp $page "Page.addScriptToEvaluateOnNewDocument" @{ source = $fakeHid } | Out-Null
    Invoke-Cdp $page "Emulation.setDeviceMetricsOverride" @{
        width = $width; height = $height; deviceScaleFactor = 1; mobile = $false
    } | Out-Null
    Invoke-Cdp $page "Page.navigate" @{ url = $url + "fight/?stats" } | Out-Null
    Wait-Until "return document.readyState === 'complete' && !!document.getElementById('pads');" "The Fight page did not load"

    # The start card before and after a controller connects.
    $before = Invoke-PageScript $page "return document.getElementById('pads').textContent;"
    if ($before -notmatch "press any button") {
        $problems.Add("Before any controller, the start card said '$before'.")
    }
    Invoke-PageScript $page "window.__fakePads.connect(0, 'DualSense Wireless Controller (STANDARD GAMEPAD Vendor: 054c Product: 0ce6)'); return true;" | Out-Null
    Wait-PadsLine "DualSense connected" | Out-Null
    $card = Invoke-PageScript $page @"
const card = document.querySelector('#gate .card');
return {
  line: document.getElementById('pads').textContent,
  shown: card.classList.contains('has-pad'),
  pictures: card.querySelectorAll('.controls .pad svg').length,
  labels: Array.from(card.querySelectorAll('.controls .pad svg')).map(svg => svg.getAttribute('aria-label'))
};
"@
    if ($card.line -notmatch "DualSense connected" -or $card.line -match "rumble" -or -not $card.shown) {
        $problems.Add("With a DualSense connected, the start card said '$($card.line)' (its buttons shown: $($card.shown)).")
    }
    foreach ($label in @("L2", "R2", "R1", "L1", "OPTIONS", "CREATE", "cross")) {
        if ($card.labels -notcontains $label) {
            $problems.Add("The start card shows no $label button (it shows: $($card.labels -join ', ')).")
        }
    }
    # A controller the browser cannot rumble is named as one.
    Invoke-PageScript $page "window.__fakePads.connect(3, 'Wireless Controller (STANDARD GAMEPAD Vendor: 054c Product: 09cc)', false); return true;" | Out-Null
    $silent = Wait-PadsLine "cannot make the DualShock 4 rumble"
    if ($silent -notmatch "cannot make the DualShock 4 rumble") {
        $problems.Add("With a controller the browser cannot rumble, the start card said '$silent'.")
    }
    Invoke-PageScript $page "window.__fakePads.disconnect(3); return true;" | Out-Null
    Wait-Page 0.4
    Invoke-Cdp $page "Emulation.setDeviceMetricsOverride" @{
        width = $width; height = [Math]::Max($height, 1100); deviceScaleFactor = 1; mobile = $false
    } | Out-Null
    Save-Screenshot "card-dualsense.png"
    Invoke-Cdp $page "Emulation.setDeviceMetricsOverride" @{
        width = $width; height = $height; deviceScaleFactor = 1; mobile = $false
    } | Out-Null

    # Cross starts the fight, as the Start button does.
    Send-Press 0 0 0.15 0.2
    Wait-Until "return !!window.wasm_exports;" "Cross on the DualSense did not start the fight"
    Wait-Page 1.5
    $fps = Invoke-PageScript $page @"
return await new Promise(done => {
  const start = performance.now();
  let frames = 0;
  const frame = () => { frames++; if (performance.now() - start < 1000) { requestAnimationFrame(frame); } else { done(frames); } };
  requestAnimationFrame(frame);
});
"@

    # The DualSense plays the left fighter: walk in, jab with L2 and with
    # square, block with L1, duck, lean.
    Send-Stick 0 0.9 0 1.6
    Send-Press 0 6 0.12 0.6
    Send-Press 0 2 0.12 0.6
    Send-Press 0 4 0.6 0.3
    Send-Stick 0 0 0.9 0.6
    Save-Screenshot "fight-dualsense-duck.png"
    Send-Stick 0 0 -0.9 0.6
    $pads = Get-Pads
    $left = @($pads.pads | Where-Object { $_.slot -eq 0 })
    if (-not $left -or $left[0].kind -ne "playstation" -or $left[0].fighter -ne 0) {
        $problems.Add("The game does not have the DualSense playing the left fighter: $($pads | ConvertTo-Json -Compress -Depth 4).")
    }
    if ($pads.prompts -ne "playstation") {
        $problems.Add("The buttons show $($pads.prompts), not the DualSense's.")
    }
    Save-Screenshot "fight-dualsense.png"

    # A friend's Xbox controller takes the right fighter, and its RT crosses.
    Invoke-PageScript $page "window.__fakePads.connect(1, 'Xbox 360 Controller (XInput STANDARD GAMEPAD)'); return true;" | Out-Null
    Wait-Page 0.3
    Send-Press 1 7 0.12 0.8
    $pads = Get-Pads
    $right = @($pads.pads | Where-Object { $_.slot -eq 1 })
    if (-not $right -or $right[0].kind -ne "xbox" -or $right[0].fighter -ne 1) {
        $problems.Add("The game does not have the Xbox controller playing the right fighter: $($pads | ConvertTo-Json -Compress -Depth 4).")
    }

    # The DualSense steps in and jabs the friend, who throws nothing more,
    # until a punch lands clean: the DualSense ticks with its light motor
    # alone, and the friend's controller thumps with its heavy one too.
    Send-Stick 0 0.9 0 1.2
    Invoke-PageScript $page "window.__rumbles.length = 0; return true;" | Out-Null
    for ($jab = 0; $jab -lt 8; $jab++) {
        Send-Press 0 6 0.1 0.45
        $rumbled = Invoke-PageScript $page "return [0, 1].map(index => window.__rumbles.some(rumble => rumble.index === index));"
        if ($rumbled[0] -and $rumbled[1]) {
            break
        }
    }
    Save-Screenshot "fight-two-controllers.png"
    $rumbles = @(Invoke-PageScript $page "return window.__rumbles;")
    $tick = @($rumbles | Where-Object { $_.index -eq 0 -and $_.type -eq "dual-rumble" -and $_.strongMagnitude -eq 0 -and $_.weakMagnitude -gt 0 })
    $thump = @($rumbles | Where-Object { $_.index -eq 1 -and $_.type -eq "dual-rumble" -and $_.strongMagnitude -ge 0.5 })
    if ($tick.Count -eq 0 -or $thump.Count -eq 0) {
        $problems.Add("A clean jab did not tick the DualSense and thump the Xbox controller (rumbles: $($rumbles | ConvertTo-Json -Compress -Depth 3)).")
    }

    # A key of the left fighter's turns its buttons back to keys.
    foreach ($type in @("keyDown", "keyUp")) {
        Invoke-Cdp $page "Input.dispatchKeyEvent" @{
            type = $type; key = "j"; code = "KeyJ"; windowsVirtualKeyCode = 74; nativeVirtualKeyCode = 74
        } | Out-Null
        Wait-Page 0.1
    }
    Wait-Page 0.4
    if ((Get-Pads).prompts -ne "keys") {
        $problems.Add("After a press of J the buttons still show $((Get-Pads).prompts).")
    }
    Save-Screenshot "fight-keys-again.png"

    # CREATE moves the DualSense to the right fighter.
    Send-Press 0 8 0.12 0.4
    $moved = @((Get-Pads).pads | Where-Object { $_.slot -eq 0 })
    if (-not $moved -or $moved[0].fighter -ne 1) {
        $problems.Add("CREATE did not move the DualSense to the right fighter: $((Get-Pads) | ConvertTo-Json -Compress -Depth 4).")
    }

    # OPTIONS pauses.
    Send-Press 1 9 0.12 0.4
    Save-Screenshot "fight-paused.png"

    $counted = Get-Counted
    foreach ($name in @("fight-start", "fight-loaded", "fight-controller", "fight-step", "fight-punch", "fight-block", "fight-duck", "fight-lean", "fight-two-players")) {
        if ($counted -notcontains $name) {
            $problems.Add("The page did not count $name (it counted: $($counted -join ', ')).")
        }
    }

    # A DualSense the browser cannot rumble, as Chrome and Edge on Windows
    # cannot. Its first press opens the browser's window for picking it,
    # which the fake closes with none picked, once a visit: the start card
    # then offers it. Cross on the Gamepad API's copy starts the fight; the
    # offer shows under the game's title, and a click on it picks the fake
    # Bluetooth DualSense, which the page then drives itself.
    Invoke-Cdp $page "Page.navigate" @{ url = $url + "fight/?stats" } | Out-Null
    Wait-Until "return document.readyState === 'complete' && !!document.getElementById('pads') && !!window.fightDualSense;" "The Fight page did not load again"
    Invoke-PageScript $page "window.__fakeHid.grant = false; window.__fakePads.connect(0, 'DualSense Wireless Controller (STANDARD GAMEPAD Vendor: 054c Product: 0ce6)', false); return true;" | Out-Null
    Wait-Page 0.3
    Send-Press 0 2 0.15 0.4
    $asked = Invoke-PageScript $page "return { requests: window.__fakeHid.requests, card: !document.getElementById('rumble-card').hidden, remembered: localStorage.getItem('fight-rumble-asked') };"
    if ($asked.requests -ne 1) {
        $problems.Add("The first press of a DualSense the browser cannot rumble opened the window for picking it $($asked.requests) times, not once.")
    }
    if (-not $asked.card) {
        $problems.Add("With that window closed and nothing picked, the start card did not offer to turn on rumble.")
    }
    if ($asked.remembered -ne "1") {
        $problems.Add("The page did not remember that the window opened, so it would open by itself again on the next visit.")
    }
    Invoke-Cdp $page "Emulation.setDeviceMetricsOverride" @{ width = $width; height = [Math]::Max($height, 1100); deviceScaleFactor = 1; mobile = $false } | Out-Null
    Save-Screenshot "card-rumble-offer.png"
    Invoke-Cdp $page "Emulation.setDeviceMetricsOverride" @{ width = $width; height = $height; deviceScaleFactor = 1; mobile = $false } | Out-Null
    Send-Press 0 2 0.15 0.4
    if ((Invoke-PageScript $page "return window.__fakeHid.requests;") -ne 1) {
        $problems.Add("A second press opened the window for picking the DualSense again in the same visit.")
    }
    Send-Press 0 0 0.15 0.2
    Wait-Until "return !!window.wasm_exports;" "Cross on the DualSense did not start the fight"
    Wait-Page 1.5
    $offer = Invoke-PageScript $page "if (document.getElementById('rumble-offer').hidden) { return null; } const r = document.getElementById('rumble-offer-button').getBoundingClientRect(); return { x: r.x + r.width / 2, y: r.y + r.height / 2 };"
    if (-not $offer) {
        $problems.Add("During the fight no Turn on DualSense rumble button showed for a DualSense that does not rumble.")
    } else {
        Save-Screenshot "fight-rumble-offer.png"
        Invoke-PageScript $page "window.__fakeHid.grant = true; return true;" | Out-Null
        foreach ($type in @("mousePressed", "mouseReleased")) {
            Invoke-Cdp $page "Input.dispatchMouseEvent" @{ type = $type; x = $offer.x; y = $offer.y; button = "left"; clickCount = 1 } | Out-Null
        }
        Wait-Page 0.4
        Invoke-PageScript $page "window.__fakeHid.input({}); return true;" | Out-Null
        Wait-Page 0.6
        $after = Invoke-PageScript $page "return { requests: window.__fakeHid.requests, shown: !document.getElementById('rumble-offer').hidden };"
        if ($after.requests -ne 2 -or $after.shown) {
            $problems.Add("A click on Turn on DualSense rumble should open the window once more and the button then go: opened $($after.requests) times in all, button still shown: $($after.shown).")
        }
        $sent = Invoke-PageScript $page $checkHidReports
        # CRC-32's check value, 0xCBF43926, in decimal: PowerShell reads that
        # hex literal as a negative 32-bit number.
        if ($sent.known -ne 3421780262 -or $sent.pageKnown -ne 3421780262) {
            $problems.Add("A CRC-32 of '123456789' came out $($sent.known) here and $($sent.pageKnown) in the page, not 3421780262.")
        }
        $first = @($sent.reports)[0]
        if (-not $first -or $first.id -ne 0x31 -or $first.length -ne 77 -or -not $first.crcGood -or $first.magic -ne 0x10 -or $first.flags -ne 2 -or $first.improved -ne 4 -or $first.weak -ne 0 -or $first.strong -ne 0) {
            $problems.Add("The page's first report to the DualSense was not a Bluetooth report with the motors off, the improved rumble flag, and a good CRC: $($sent.reports | ConvertTo-Json -Compress -Depth 3).")
        }

        # The DualSense's own reports now play the fighter: the stick walks
        # in, L2 jabs until a punch lands clean or the fighter is hit, and
        # each rumble report is followed by one that stops it.
        Invoke-PageScript $page "window.__fakeHid.input({ lx: 255 }); return true;" | Out-Null
        Wait-Page 1.6
        Invoke-PageScript $page "window.__fakeHid.input({}); return true;" | Out-Null
        Wait-Page 0.3
        for ($jab = 0; $jab -lt 10; $jab++) {
            Invoke-PageScript $page "window.__fakeHid.input({ l2: 255 }); return true;" | Out-Null
            Wait-Page 0.1
            Invoke-PageScript $page "window.__fakeHid.input({}); return true;" | Out-Null
            Wait-Page 0.5
            $rumbled = Invoke-PageScript $page "return window.__hidReports.some(report => report.bytes[4] > 0 || report.bytes[5] > 0);"
            if ($rumbled) {
                break
            }
        }
        Wait-Page 1.0
        Save-Screenshot "fight-dualsense-direct.png"
        $sentAll = Invoke-PageScript $page $checkHidReports
        $sent = @($sentAll.reports)
        $strong = @($sent | Where-Object { $_.weak -gt 0 -or $_.strong -gt 0 })
        # The opponent fights on while the check looks, so a rumble begun in
        # the last second may still be playing; any older must have been
        # stopped by a later report with the motors off.
        $unstopped = @($strong | Where-Object {
                $began = $_.at
                $began -lt $sentAll.now - 1000 -and -not ($sent | Where-Object { $_.at -gt $began -and $_.weak -eq 0 -and $_.strong -eq 0 })
            })
        if ($strong.Count -eq 0) {
            $problems.Add("No punch landed or was taken in ten jabs, or it sent the DualSense no rumble: $($sent | ConvertTo-Json -Compress -Depth 3).")
        } elseif ($unstopped.Count -gt 0) {
            $problems.Add("A rumble on the DualSense was never stopped: $($sent | ConvertTo-Json -Compress -Depth 3).")
        }
        if (@($sent | Where-Object { -not $_.crcGood }).Count -gt 0) {
            $problems.Add("A report to the DualSense had a bad CRC: $($sent | ConvertTo-Json -Compress -Depth 3).")
        }
        $pads = Get-Pads
        $slots = @($pads.pads | ForEach-Object { $_.slot })
        if ($slots -notcontains 16 -or $slots -contains 0) {
            $problems.Add("The game should read the DualSense the page drives (slot 16) and not the Gamepad API's copy (slot 0): $($pads | ConvertTo-Json -Compress -Depth 4).")
        }
        $counted = Get-Counted
        foreach ($name in @("fight-controller", "fight-step", "fight-punch")) {
            if ($counted -notcontains $name) {
                $problems.Add("With the DualSense driven directly the page did not count $name (it counted: $($counted -join ', ')).")
            }
        }
    }

    # A phone on an iPhone's screen. Show the QR code gives the link a
    # phone's camera opens; a second tab opens it as an iPhone held sideways,
    # then upright, and reads where a touch could zoom its join screen and,
    # once it has joined, its controller. A step of this part that fails
    # stops this part alone.
    try {
        Invoke-Cdp $page "Page.navigate" @{ url = $url + "fight/" } | Out-Null
        Wait-Until "return document.readyState === 'complete' && !!window.fightPhones && !!document.getElementById('phones-button');" "The Fight page did not load again for the phones"
        $button = Invoke-PageScript $page "const button = document.getElementById('phones-button'); button.scrollIntoView({ block: 'center' }); const r = button.getBoundingClientRect(); return { x: r.x + r.width / 2, y: r.y + r.height / 2 };"
        foreach ($type in @("mousePressed", "mouseReleased")) {
            Invoke-Cdp $page "Input.dispatchMouseEvent" @{ type = $type; x = $button.x; y = $button.y; button = "left"; clickCount = 1 } | Out-Null
        }
        Wait-Until "return /^https?:/.test(document.getElementById('phones-link').textContent) || !document.getElementById('phones-problem').hidden;" "Show the QR code showed no code"
        $card = Invoke-PageScript $page "const problem = document.getElementById('phones-problem'); return { link: document.getElementById('phones-link').textContent, problem: problem.hidden ? '' : problem.textContent };"
        if (-not $card.link) {
            throw "Show the QR code gave no link, and the start card said '$($card.problem)' (phones need the internet: PeerJS's public server introduces them)."
        }

        $phone = Open-HeadlessTab $page
        $phone.OnEvent = {
            param($message)
            $params = $message.params
            if ($message.method -eq "Runtime.exceptionThrown") {
                $phoneErrors.Add("exception: $($params.exceptionDetails.text) $($params.exceptionDetails.exception.description)")
            } elseif ($message.method -eq "Runtime.consoleAPICalled" -and $params.type -in @("error", "warning", "assert")) {
                $phoneErrors.Add("console $($params.type): $(($params.args | ForEach-Object { $_.value ?? $_.description }) -join ' ')")
            }
        }
        Invoke-Cdp $phone "Runtime.enable" | Out-Null
        Invoke-Cdp $phone "Page.enable" | Out-Null
        # iPhone Safari has no fullscreen for a page, so there Join neither
        # goes fullscreen nor locks the screen sideways; here locking it
        # would turn the emulated screen.
        Invoke-Cdp $phone "Page.addScriptToEvaluateOnNewDocument" @{ source = "delete Element.prototype.requestFullscreen;" } | Out-Null
        Invoke-Cdp $phone "Emulation.setTouchEmulationEnabled" @{ enabled = $true; maxTouchPoints = 5 } | Out-Null
        foreach ($iphone in $iphones) {
            $held = "$($iphone.Name) ($($iphone.Width)x$($iphone.Height))"
            Invoke-Cdp $phone "Emulation.setDeviceMetricsOverride" @{
                width = $iphone.Width; height = $iphone.Height; deviceScaleFactor = 3; mobile = $true; screenOrientation = $iphone.Orientation
            } | Out-Null
            $insets = $iphone.Insets
            Invoke-Cdp $phone "Emulation.setSafeAreaInsetsOverride" @{ insets = @{ top = $insets[0]; right = $insets[1]; bottom = $insets[2]; left = $insets[3] } } | Out-Null
            Invoke-Cdp $phone "Page.navigate" @{ url = $card.link } | Out-Null
            Wait-Until "return document.readyState === 'complete' && location.href === $(ConvertTo-Json $card.link) && document.getElementById('join').classList.contains('shown');" "The phone's page did not show its join screen held $held" $phone
            $screen = Invoke-PageScript $phone $phoneScreen
            if (($screen.insets -join ",") -ne ($iphone.Insets -join ",") -or $screen.width -ne $iphone.Width -or $screen.height -ne $iphone.Height -or $screen.upright -ne ($iphone.Name -eq "upright")) {
                throw "The phone's page saw a $($screen.width)x$($screen.height) window with safe areas of $($screen.insets -join '/') px, not an iPhone held $held with $($iphone.Insets -join '/') px (does this browser lack Emulation.setSafeAreaInsetsOverride?)."
            }
            $joinZoom = Invoke-PageScript $phone ($zoomCoverage + "return zoomCoverage('pinch');")
            Save-Screenshot "phone-$($iphone.Name)-join.png" $phone
            Invoke-PageScript $phone "document.getElementById('zoom-overlay').remove(); return true;" | Out-Null

            # A name, in place of the one the page remembered, then Join,
            # tapped as a finger does.
            Invoke-PageScript $phone "const name = document.getElementById('name'); name.value = ''; name.focus(); return true;" | Out-Null
            Invoke-Cdp $phone "Input.insertText" @{ text = "IPHONE" } | Out-Null
            $join = Invoke-PageScript $phone "const r = document.getElementById('join-button').getBoundingClientRect(); return { x: r.x + r.width / 2, y: r.y + r.height / 2 };"
            Invoke-Cdp $phone "Input.dispatchTouchEvent" @{ type = "touchStart"; touchPoints = @(@{ x = $join.x; y = $join.y; id = 1; radiusX = 6; radiusY = 6; force = 1 }) } | Out-Null
            Invoke-Cdp $phone "Input.dispatchTouchEvent" @{ type = "touchEnd"; touchPoints = @() } | Out-Null
            Wait-Until "return ['pad', 'note'].some(id => document.getElementById(id).classList.contains('shown'));" "The phone held $held did not join" $phone
            $joined = Invoke-PageScript $phone "return { pad: document.getElementById('pad').classList.contains('shown'), who: document.getElementById('who').textContent, note: document.getElementById('note-title').textContent + ': ' + document.getElementById('note-text').textContent };"
            if (-not $joined.pad) {
                throw "The phone held $held did not join: it said '$($joined.note)'."
            }
            Start-Sleep -Milliseconds 300
            $padZoom = Invoke-PageScript $phone ($zoomCoverage + "return zoomCoverage('both');")
            Save-Screenshot "phone-$($iphone.Name)-controller.png" $phone

            # The phone's name for its fighter, without its middle dot, which
            # a log read through another code page would garble.
            $who = $joined.who -replace "\s*·\s*", ", "
            $phoneLines.Add("  held $held, safe areas $($iphone.Insets -join '/') px: the join screen lets a pinch zoom it on $(Format-Share $joinZoom.pinch); the controller ($who) on $(Format-Share $padZoom.pinch), and a double tap on $(Format-Share $padZoom.doubleTap)")
            if ($joinZoom.pinch -gt 0) {
                $problems.Add("On an iPhone held $held, a pinch could zoom the phone's join screen on $(Format-Share $joinZoom.pinch) of it: $($joinZoom.where -join ', ').")
            }
            if ($padZoom.pinch -gt 0 -or $padZoom.doubleTap -gt 0) {
                $problems.Add("On an iPhone held $held, a pinch could zoom the controller on $(Format-Share $padZoom.pinch) of it and a double tap on $(Format-Share $padZoom.doubleTap): $($padZoom.where -join ', ').")
            }
        }
        # Hears what the phone's page logged last.
        Invoke-PageScript $phone "return true;" | Out-Null
    } catch {
        $problems.Add("The phone's part stopped: $($_.Exception.Message)")
    } finally {
        Stop-HeadlessBrowser $phone
    }
} finally {
    Stop-HeadlessBrowser $page
    if ($server -and -not $server.HasExited) {
        Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue
    }
}

foreach ($line in $errors) {
    $problems.Add("The page logged $line")
}
foreach ($line in $phoneErrors) {
    $problems.Add("The phone's page logged $line")
}
if ($phoneLines.Count -gt 0) {
    Write-Host ""
    Write-Host "The phone's page on an iPhone, by WebKit's touch-action rules:"
    $phoneLines | ForEach-Object { Write-Host $_ }
}
Write-Host ""
Write-Host "Fake controllers on the Fight page at $Size, $fps fps:"
if ($problems.Count -eq 0) {
    Write-Host "  the start card named the DualSense, showed its buttons, and named a controller it cannot rumble; cross started the fight; the DualSense walked, jabbed (L2 and square), blocked, ducked and leaned back as the left fighter; the Xbox controller crossed (RT) as the right; a clean punch rumbled both (the one hit harder); J brought the keys back, CREATE switched fighters, OPTIONS paused; a DualSense the browser cannot rumble opened the window for picking it on its first press, once a visit, then the start card and a button during the fight offered it, and once picked the page drove it over WebHID (Bluetooth reports with good CRCs, the improved rumble flag, rumble on a punch and stopped after it, its own reports walking and jabbing); a phone opened the QR code's link as an iPhone, sideways and upright, and joined, with no pinch zoom anywhere on its join screen and no pinch or double-tap zoom anywhere on its controller; and both consoles stayed clean."
} else {
    $problems | ForEach-Object { Write-Host "  FAIL: $_" }
    exit 1
}
