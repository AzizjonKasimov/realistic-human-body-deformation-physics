# Builds Moves, the playground where you steer the moves the movement AI
# learned (src/bin/moves.rs), for the browser, into target/moves_web:
# moves.wasm; miniquad's loader, gl.js, and quad-snd's sound plugin,
# audio.js, copied from the crates Cargo built, as tools/build_web.ps1 copies
# them (Moves reads only the arrow keys and A and D, so gl.js needs none of
# that script's key fixes); and web/moves.html as index.html. Serve the
# folder to try it, or publish its files as a page.

. "$PSScriptRoot/common.ps1"

$repoRoot = Get-RepoRoot
$wasmTarget = "wasm32-unknown-unknown"
$siteDir = Join-Path $repoRoot "target/moves_web"

Invoke-Cargo -Arguments @("build", "--release", "--target", $wasmTarget, "--bin", "moves") -Label "Build Moves for the web (wasm32, Release)"

$wasm = Join-Path $repoRoot "target/$wasmTarget/release/moves.wasm"
if (-not (Test-Path -LiteralPath $wasm)) {
    throw "Expected web build was not produced: $wasm"
}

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

if (Test-Path -LiteralPath $siteDir) {
    Remove-Item -LiteralPath $siteDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $siteDir | Out-Null
Copy-Item -LiteralPath $wasm -Destination $siteDir
foreach ($script in @(@{ Package = "miniquad"; File = "js/gl.js" }, @{ Package = "quad-snd"; File = "js/audio.js" })) {
    $package = $metadata.packages | Where-Object { $_.name -eq $script.Package } | Select-Object -First 1
    if (-not $package) {
        throw "cargo metadata did not list the $($script.Package) package."
    }
    $path = Join-Path (Split-Path -Parent $package.manifest_path) $script.File
    if (-not (Test-Path -LiteralPath $path)) {
        throw "$($script.Package) $($package.version) does not ship $($script.File) (looked in $path)."
    }
    Copy-Item -LiteralPath $path -Destination $siteDir
}
Copy-Item -LiteralPath (Join-Path $repoRoot "web/moves.html") -Destination (Join-Path $siteDir "index.html")

$size = (Get-Item -LiteralPath (Join-Path $siteDir "moves.wasm")).Length / 1MB
Write-Host ""
Write-Host ("Moves for the browser: {0} (moves.wasm {1:N1} MB)" -f $siteDir, $size)
