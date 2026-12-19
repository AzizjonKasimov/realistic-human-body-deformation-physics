# Building the Fight game, its own repository, on an engine tree other than
# the commit the game pins, without touching the game's checkout: the game is
# built in a copy of its checkout, through a cargo --config file that patches
# the engine's repository, as the game's Cargo.toml names it, to the tree.
# Dot-sourced, after common.ps1, by fight_check.ps1 (the game's tests and
# bouts on the working tree) and motion\play_ai.ps1 (a trained AI played or
# filmed in the game).

# A commit and whether the checkout has changes on top, for the report.
function Get-CheckoutLabel([string]$Root) {
    $head = (& git -C $Root rev-parse --short=10 HEAD).Trim()
    $changes = @(& git -C $Root status --porcelain)
    if ($changes) {
        return "$head with changes"
    }
    return $head
}

# The checkout $From as it is, its tracked files and the new ones git does not
# ignore, mirrored into $To, each file with its own time, so that cargo
# rebuilds only what changed; files gone from the checkout leave the copy too.
# Left alone: the copy's top folders named in $Keep (such as its own target)
# and its files named in $Except (paths as git lists them, which the caller
# puts in the copy itself).
function Sync-CheckoutCopy([string]$From, [string]$To, [string[]]$Keep = @(), [string[]]$Except = @()) {
    $listed = @(& git -C $From -c core.quotepath=off ls-files --cached --others --exclude-standard)
    if ($LASTEXITCODE -ne 0) {
        throw "git ls-files failed in $From"
    }
    New-Item -ItemType Directory -Force $To | Out-Null
    $kept = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($file in $Except) {
        [void]$kept.Add([IO.Path]::GetFullPath((Join-Path $To $file)))
    }
    foreach ($file in $listed) {
        $source = Join-Path $From $file
        # A tracked file deleted in the working tree is gone from the copy too.
        if ($Except -contains $file -or -not (Test-Path -LiteralPath $source -PathType Leaf)) {
            continue
        }
        $copy = [IO.Path]::GetFullPath((Join-Path $To $file))
        [void]$kept.Add($copy)
        New-Item -ItemType Directory -Force (Split-Path -Parent $copy) | Out-Null
        Copy-Item -LiteralPath $source -Destination $copy -Force
    }
    Get-ChildItem -LiteralPath $To |
        Where-Object { $Keep -notcontains $_.Name } |
        ForEach-Object { if ($_.PSIsContainer) { Get-ChildItem -LiteralPath $_.FullName -Recurse -File } else { $_ } } |
        Where-Object { -not $kept.Contains($_.FullName) } |
        Remove-Item -Force
}

# A cargo --config file that builds the game in $Game on the engine in
# $Engine: the engine's repository, as the game's Cargo.toml names it, patched
# to the folder, and quad-snd, which the game patches to the pinned commit's
# vendored copy, to the folder's.
function Write-EnginePatch([string]$Game, [string]$Engine, [string]$Path) {
    $manifest = [IO.File]::ReadAllText((Join-Path $Game "Cargo.toml"))
    $source = [regex]::Match($manifest, '(?m)^realistic_physics\s*=\s*\{[^}\r\n]*\bgit\s*=\s*"([^"]+)"')
    if (-not $source.Success) {
        throw "$Game\Cargo.toml names no git source for realistic_physics, so it cannot be patched."
    }
    $folder = $Engine -replace "\\", "/"
    $lines = @(
        "# Written by tools\fight_build.ps1: the game built on the engine in $folder."
        "[patch.""$($source.Groups[1].Value)""]"
        "realistic_physics = { path = ""$folder"" }"
    )
    if ($manifest -match '(?m)^quad-snd\s*=' -and (Test-Path -LiteralPath (Join-Path $Engine "vendor\quad-snd\Cargo.toml"))) {
        $lines += @("", "[patch.crates-io]", "quad-snd = { path = ""$folder/vendor/quad-snd"" }")
    }
    New-Item -ItemType Directory -Force (Split-Path -Parent $Path) | Out-Null
    $lines | Set-Content -LiteralPath $Path
}

# Moves the lock of the game in $Game to the engine $Patch patches in, and
# checks that cargo builds the game on that engine, as cargo tree shows it: a
# lock that names an older engine version than the folder's leaves the patch
# unused ("not used in the crate graph") and the game built on the pinned
# engine.
function Initialize-GameBuild([string]$Game, [string]$Patch, [string]$Engine, [string]$Label) {
    $cargo = Get-CargoPath
    Push-Location $Game
    try {
        # From what cargo has fetched already, all the patch needs once the
        # game has been built on this machine (about a second, and no
        # internet), and from the internet only when something is missing.
        Write-Host ""
        Write-Host "==> Lock $Label to the engine in $Engine"
        $global:LASTEXITCODE = 0
        & $cargo update -p realistic_physics --config $Patch --offline 2>&1 | ForEach-Object { "$_" } | Out-Host
        if ($LASTEXITCODE -ne 0) {
            Invoke-Checked -Label "Lock $Label to the engine in $Engine, from the internet" -Command {
                & $cargo update -p realistic_physics --config $Patch
            }
        }
        $tree = @(& $cargo tree --config $Patch -p realistic_physics --depth 0 --prefix none --offline 2>&1 | ForEach-Object { "$_" })
    } finally {
        Pop-Location
    }
    $engineLine = $tree | Where-Object { $_ -like "realistic_physics v*" } | Select-Object -First 1
    if (-not $engineLine -or $engineLine.IndexOf("($Engine)", [StringComparison]::OrdinalIgnoreCase) -lt 0) {
        throw "$Label is not built on the engine in $Engine; cargo tree says: $($tree -join ' | ')"
    }
    Write-Host "$Label builds on $engineLine"
}
