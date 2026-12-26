param(
    [switch]$Serve,
    [int]$Port = 8080,
    # A checkout of the game's repository (realistic-physics-fight): its
    # browser build is served as the site's Fight page, at fight/, and the
    # start screen shows its Fight button. The deploy checks out the version
    # web/fight.version names.
    [string]$Fight = "",
    # Writes only the pages and their own files into the last build's
    # target/web, in seconds, keeping its wasm, gl.js, and audio.js (and the
    # game's, with -Fight): for work on the pages alone.
    [switch]$PageOnly
)

. "$PSScriptRoot/common.ps1"

$repoRoot = Get-RepoRoot
$wasmTarget = "wasm32-unknown-unknown"
$siteDir = Join-Path $repoRoot "target/web"

# The page loads two scripts that ship inside crates, copied from the crates Cargo
# builds so they always match the wasm: miniquad's loader, gl.js, which has to match
# the miniquad version in Cargo.lock (macroquad pins it exactly) and gets two key
# codes corrected (Repair-MiniquadKeys, below), and the sound
# plugin, audio.js, from quad-snd, which Cargo.toml points at the patched copy in
# vendor/quad-snd. (macroquad's js/mq_js_bundle.js bundles both with a networking
# plugin this app does not use and that throws on load.)
function Get-CrateScripts {
    $cargo = Get-CargoPath
    Push-Location $repoRoot
    try {
        $json = & $cargo metadata --format-version 1 --filter-platform $wasmTarget
        if ($LASTEXITCODE -ne 0) {
            throw "cargo metadata failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }

    $metadata = ($json -join "`n") | ConvertFrom-Json
    $scripts = @()
    foreach ($script in @(@{ Package = "miniquad"; File = "js/gl.js" }, @{ Package = "quad-snd"; File = "js/audio.js" })) {
        $package = $metadata.packages | Where-Object { $_.name -eq $script.Package } | Select-Object -First 1
        if (-not $package) {
            throw "cargo metadata did not list the $($script.Package) package."
        }
        $path = Join-Path (Split-Path -Parent $package.manifest_path) $script.File
        if (-not (Test-Path -LiteralPath $path)) {
            throw "$($script.Package) $($package.version) does not ship $($script.File) (looked in $path)."
        }
        $scripts += [pscustomobject]@{
            Package = $script.Package; Version = $package.version; Crate = (Split-Path -Parent $package.manifest_path); Path = $path
        }
    }
    return $scripts
}

# miniquad's gl.js (MIT or Apache-2.0, https://github.com/not-fl3/miniquad)
# turns each key's browser code into a number that miniquad's Rust side turns
# back into a key (src/native/wasm/keycodes.rs). It sends the slash key as 189
# and the quote key as 222, numbers the Rust side does not know. The Rust
# side, and gl.js's own key handler, which stops Firefox's Quick Find on these
# two keys, both expect 47 and 39: sent the others, Firefox opens its search
# bar over the game, and the keys go there. So the copy the page loads gets 47
# and 39, with a line saying so at its top. Then every number the copy sends
# must be one the Rust side knows. miniquad 0.4.11, the newest in December
# 2026, still sends 189 and 222; the build stops if a version no longer has
# these lines, or sends any key its Rust side does not know, to check its key
# codes and update or drop this fix. The game's own tools/build_web.ps1 does
# the same for the Fight page.
function Repair-MiniquadKeys([string]$Path, [string]$Crate, [string]$Version) {
    $fixes = @(
        @{ From = 'case "Slash": return 189;'; To = 'case "Slash": return 47;' },
        @{ From = 'case "Quote": return 222;'; To = 'case "Quote": return 39;' }
    )
    $text = [IO.File]::ReadAllText($Path)
    foreach ($fix in $fixes) {
        $count = ([regex]::Matches($text, [regex]::Escape($fix.From))).Count
        if ($count -ne 1) {
            throw "miniquad $Version's gl.js should contain '$($fix.From)' exactly once, found $count. Check its key codes against its src/native/wasm/keycodes.rs, then update or drop Repair-MiniquadKeys in tools/build_web.ps1."
        }
        $text = $text.Replace($fix.From, $fix.To)
    }
    $table = [regex]::Match($text, '(?s)function into_sapp_keycode\(.*?\n}').Value
    $sent = @([regex]::Matches($table, 'case "(\w+)": return (\d+);'))
    $known = @{}
    foreach ($arm in [regex]::Matches([IO.File]::ReadAllText((Join-Path $Crate "src/native/wasm/keycodes.rs")), '(\d+) => KeyCode::')) {
        $known[[int]$arm.Groups[1].Value] = $true
    }
    if ($sent.Count -lt 100 -or $known.Count -lt 100) {
        throw "Could not read miniquad $Version's key tables (gl.js's into_sapp_keycode gave $($sent.Count) keys, src/native/wasm/keycodes.rs $($known.Count)). Check them by hand, then update Repair-MiniquadKeys in tools/build_web.ps1."
    }
    $unknown = @($sent | Where-Object { -not $known.ContainsKey([int]$_.Groups[2].Value) } | ForEach-Object { "$($_.Groups[1].Value) as $($_.Groups[2].Value)" })
    if ($unknown.Count -gt 0) {
        throw "miniquad $Version's gl.js sends keys its Rust side does not know: $($unknown -join ', '). Add each to Repair-MiniquadKeys in tools/build_web.ps1 with the number src/native/wasm/keycodes.rs gives it."
    }
    $note = "// miniquad $Version's gl.js, with the slash and quote keys sent as 47 and 39 instead of 189 and 222 (tools/build_web.ps1).`n"
    [IO.File]::WriteAllText($Path, $note + $text, [Text.UTF8Encoding]::new($false))
}

# The changes listed under the newest entry of CHANGELOG.md, which must be the
# entry for this version, so the start screen never shows another version's.
function Get-NewestChanges([string]$Label) {
    $lines = [IO.File]::ReadAllLines((Join-Path $repoRoot "CHANGELOG.md"))
    $first = 0
    while ($first -lt $lines.Count -and -not $lines[$first].StartsWith("## ")) {
        $first++
    }
    $heading = if ($first -lt $lines.Count) { $lines[$first] } else { "" }
    if ($heading -notmatch "^## $([regex]::Escape($Label)) \(\d{4}-\d{2}-\d{2}\)\s*$") {
        throw "CHANGELOG.md should start with an entry for $Label, headed '## $Label (YYYY-MM-DD)', not '$heading'. Bump Cargo.toml and CHANGELOG.md together."
    }
    $changes = @()
    for ($i = $first + 1; $i -lt $lines.Count -and -not $lines[$i].StartsWith("## "); $i++) {
        if ($lines[$i].StartsWith("- ")) {
            $changes += $lines[$i].Substring(2).Trim()
        }
    }
    if ($changes.Count -eq 0) {
        throw "CHANGELOG.md's entry for $Label lists no changes ('- ' lines)."
    }
    return $changes
}

# The version as the start screen shows it, v0.7 for 0.7.0 (common.ps1).
$versionLabel = Get-VersionLabel
$newestChanges = Get-NewestChanges $versionLabel

if ($PageOnly) {
    # The last build's wasm and crates' scripts stay; only the page and its
    # own files below are written again.
    foreach ($name in @("realistic_physics.wasm", "gl.js", "audio.js")) {
        if (-not (Test-Path -LiteralPath (Join-Path $siteDir $name))) {
            throw "-PageOnly needs an earlier full build in $siteDir; $name is missing."
        }
    }
    foreach ($folder in @("fight", "icons")) {
        $path = Join-Path $siteDir $folder
        if (Test-Path -LiteralPath $path) {
            Remove-Item -LiteralPath $path -Recurse -Force
        }
    }
} else {
    Invoke-Cargo -Arguments @("build", "--release", "--target", $wasmTarget, "--bin", "realistic_physics") -Label "Build Rust app for the web (wasm32, Release)"

    $wasm = Join-Path $repoRoot "target/$wasmTarget/release/realistic_physics.wasm"
    if (-not (Test-Path -LiteralPath $wasm)) {
        throw "Expected web build was not produced: $wasm"
    }

    if (Test-Path -LiteralPath $siteDir) {
        Remove-Item -LiteralPath $siteDir -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $siteDir | Out-Null
    Copy-Item -LiteralPath $wasm -Destination $siteDir
    $crateScripts = Get-CrateScripts
    Copy-Item -LiteralPath ($crateScripts | ForEach-Object { $_.Path }) -Destination $siteDir
    $miniquad = $crateScripts | Where-Object { $_.Package -eq "miniquad" }
    Repair-MiniquadKeys (Join-Path $siteDir "gl.js") $miniquad.Crate $miniquad.Version
}
# The license of MuJoCo, from whose source src/skeleton is rebuilt: it asks to
# go wherever that code goes, the built program included.
Copy-Item -LiteralPath (Join-Path $repoRoot "LICENSES/MuJoCo-Apache-2.0.txt") -Destination $siteDir
# The page's own visit counting (web/analytics.js), which sends only from the
# published site.
Copy-Item -LiteralPath (Join-Path $repoRoot "web/analytics.js") -Destination $siteDir
# The app manifest and the icons it names, which let visitors install the page
# as an app (src/bin/make_icons.rs draws the icons).
Copy-Item -LiteralPath (Join-Path $repoRoot "web/manifest.webmanifest") -Destination $siteDir
Copy-Item -LiteralPath (Join-Path $repoRoot "web/icons") -Destination $siteDir -Recurse

# GitHub Pages lets browsers cache every file for ten minutes, so a returning
# visitor could get a new page with the previous simulation. Stamping the wasm
# and script URLs with their content hashes makes each page load its own build.
function Get-ContentStamp([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.Substring(0, 12).ToLowerInvariant()
}

$wasmStamp = Get-ContentStamp (Join-Path $siteDir "realistic_physics.wasm")
$loaderStamp = Get-ContentStamp (Join-Path $siteDir "gl.js")
$audioStamp = Get-ContentStamp (Join-Path $siteDir "audio.js")
$analyticsStamp = Get-ContentStamp (Join-Path $siteDir "analytics.js")
$page = [IO.File]::ReadAllText((Join-Path $repoRoot "web/index.html"))
# The start screen's version, by the title and over what is new in it.
$versionSpan = '<span class="version"></span>'
if (-not $page.Contains($versionSpan)) {
    throw "web/index.html should contain $versionSpan."
}
$page = $page.Replace($versionSpan, "<span class=`"version`">$versionLabel</span>")
$newsItems = ($newestChanges | ForEach-Object { "<li>$([Net.WebUtility]::HtmlEncode($_))</li>" }) -join ""
$references = @(
    @{ From = '<ul class="news"></ul>'; To = "<ul class=`"news`">$newsItems</ul>" },
    @{ From = 'src="gl.js"'; To = "src=`"gl.js?v=$loaderStamp`"" },
    @{ From = 'src="audio.js"'; To = "src=`"audio.js?v=$audioStamp`"" },
    @{ From = 'src="analytics.js"'; To = "src=`"analytics.js?v=$analyticsStamp`"" },
    @{ From = 'load("realistic_physics.wasm")'; To = "load(`"realistic_physics.wasm?v=$wasmStamp`")" }
)
if ($Fight) {
    # The game builds itself, with its own version and the engine its
    # Cargo.toml pins, and lands at fight/ beside the sandbox.
    $fightRoot = (Resolve-Path -LiteralPath $Fight).Path
    $fightBuild = Join-Path $fightRoot "tools/build_web.ps1"
    if (-not (Test-Path -LiteralPath $fightBuild)) {
        throw "$fightRoot has no tools/build_web.ps1; -Fight takes a checkout of the game's repository."
    }
    Invoke-Checked -Label "Build the Fight page from $fightRoot" -Command { & $fightBuild -PageOnly:$PageOnly }
    $fightSite = Join-Path $siteDir "fight"
    New-Item -ItemType Directory -Force -Path $fightSite | Out-Null
    Copy-Item -Path (Join-Path $fightRoot "target/web/*") -Destination $fightSite -Recurse
    $references += @{ From = '<a id="fight" href="fight/" hidden>'; To = '<a id="fight" href="fight/">' }
}
foreach ($reference in $references) {
    $count = ([regex]::Matches($page, [regex]::Escape($reference.From))).Count
    if ($count -ne 1) {
        throw "web/index.html should contain $($reference.From) exactly once, found $count."
    }
    $page = $page.Replace($reference.From, $reference.To)
}
[IO.File]::WriteAllText((Join-Path $siteDir "index.html"), $page, [Text.UTF8Encoding]::new($false))

$wasmKb = (Get-Item -LiteralPath (Join-Path $siteDir "realistic_physics.wasm")).Length / 1KB
Write-Host ""
Write-Host ("Built web version {0} in {1} (wasm {2:N0} KB){3}" -f $versionLabel, $siteDir, $wasmKb, $(if ($Fight) { ", with the Fight page at fight/" } else { "" }))

if ($Serve) {
    & (Join-Path $PSScriptRoot "serve_web.ps1") -Port $Port -Root $siteDir
} else {
    Write-Host "Try it locally with: .\tools\serve_web.ps1"
}
