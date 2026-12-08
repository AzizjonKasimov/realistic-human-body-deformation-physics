$ErrorActionPreference = "Stop"

function Get-RepoRoot {
    return (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}

function Get-CargoPath {
    $fromPath = Get-Command cargo -ErrorAction SilentlyContinue
    if ($fromPath) {
        return $fromPath.Source
    }

    $candidates = @(
        (Join-Path $env:USERPROFILE ".cargo\bin\cargo.exe"),
        (Join-Path $env:USERPROFILE ".rustup\toolchains\stable-x86_64-pc-windows-msvc\bin\cargo.exe")
    )

    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) {
            return $candidate
        }
    }

    throw "Could not find cargo.exe. Install Rust with: winget install Rustlang.Rustup; then restart PowerShell."
}

# A version as the game shows it: v0.7 for 0.7.0 and v0.7.1 for 0.7.1, as
# `version_label` in src/version.rs writes it. A tag's leading v (v0.8.0, as
# web/fight.version names the game's) is taken too.
function ConvertTo-VersionLabel([string]$Version) {
    $number = $Version.Trim() -replace "^v", ""
    $parts = $number.Split(".")
    if ($parts.Count -eq 3 -and $parts[2] -eq "0") {
        return "v$($parts[0]).$($parts[1])"
    }
    return "v$number"
}

# The version in Cargo.toml, as the game shows it.
function Get-VersionLabel {
    $manifest = [IO.File]::ReadAllText((Join-Path (Get-RepoRoot) "Cargo.toml"))
    $match = [regex]::Match($manifest, '(?m)^version\s*=\s*"([^"]+)"')
    if (-not $match.Success) {
        throw "Cargo.toml has no package version."
    }
    return ConvertTo-VersionLabel $match.Groups[1].Value
}

# The full hash of the commit $Ref names.
function Resolve-Commit([string]$Ref) {
    $sha = (& git -C (Get-RepoRoot) rev-parse --verify --quiet "$Ref^{commit}")
    if ($LASTEXITCODE -ne 0 -or -not $sha) {
        throw "Unknown commit: $Ref"
    }
    return $sha.Trim()
}

# Whether the checkout $Root holds commit $Sha's files in $Paths as they are:
# no tracked file there changed and no new one.
function Test-SameFiles([string]$Root, [string]$Sha, [string[]]$Paths) {
    & git -C $Root diff --quiet $Sha -- @Paths
    if ($LASTEXITCODE -ne 0) {
        return $false
    }
    return -not @(& git -C $Root ls-files --others --exclude-standard -- @Paths)
}

# Whether this checkout's code the simulation is built from (src, which holds
# the trained AIs and recordings too, Cargo.toml, Cargo.lock, vendor) is commit
# $Sha's: its runs then play as that commit's do, bit for bit, and need not be
# played twice.
function Test-SameEngineCode([string]$Sha) {
    return Test-SameFiles (Get-RepoRoot) $Sha @("src", "Cargo.toml", "Cargo.lock", "vendor")
}

# A checkout of commit $Sha in a git worktree under target\compare, made once
# and kept for later runs; compare.ps1 and bench.ps1 build commits there.
function Get-CommitWorktree([string]$Sha) {
    $repoRoot = Get-RepoRoot
    $short = $Sha.Substring(0, 10)
    $tree = Join-Path $repoRoot "target\compare\$short"
    if (-not (Test-Path -LiteralPath (Join-Path $tree "Cargo.toml"))) {
        & git -C $repoRoot worktree prune
        & git -C $repoRoot worktree add --detach $tree $Sha | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "git worktree add failed for $short"
        }
    }
    return $tree
}

# Binary $Bin (such as strike_scenarios) built from commit $Sha
# (`Resolve-Commit`), built once in the cached worktree that compare.ps1 uses,
# with that commit's own Cargo.toml, and kept in target\compare\apps\<commit>.
function Get-CommitBinary([string]$Sha, [string]$Label, [string]$Bin) {
    $repoRoot = Get-RepoRoot
    $short = $Sha.Substring(0, 10)
    $exe = Join-Path $repoRoot "target\compare\apps\$short\$Bin.exe"
    if (Test-Path -LiteralPath $exe) {
        return $exe
    }
    $tree = Get-CommitWorktree $Sha
    $targetDir = Join-Path $repoRoot "target\compare\target"
    $cargo = Get-CargoPath
    Invoke-Checked -Label "Build $Label $Bin (Release)" -Command {
        Push-Location $tree
        try {
            & $cargo build --release --bin $Bin --target-dir $targetDir
        } finally {
            Pop-Location
        }
    }
    New-Item -ItemType Directory -Force (Split-Path -Parent $exe) | Out-Null
    Copy-Item -LiteralPath (Join-Path $targetDir "release\$Bin.exe") -Destination $exe
    return $exe
}

# The app built from commit $Sha (`Get-CommitBinary`).
function Get-CommitApp([string]$Sha, [string]$Label) {
    return Get-CommitBinary $Sha $Label "realistic_physics"
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)]
        [scriptblock]$Command,
        [Parameter(Mandatory = $true)]
        [string]$Label
    )

    Write-Host ""
    Write-Host "==> $Label"
    $global:LASTEXITCODE = 0
    $output = & $Command 2>&1
    foreach ($line in $output) {
        Write-Host $line
    }
    $exitCode = if ($null -eq $LASTEXITCODE) { 0 } else { $LASTEXITCODE }
    if ($exitCode -ne 0) {
        throw "$Label failed with exit code $exitCode"
    }
}

function Invoke-Cargo {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments,
        [Parameter(Mandatory = $true)]
        [string]$Label
    )

    $repoRoot = Get-RepoRoot
    $cargo = Get-CargoPath
    Invoke-Checked `
        -Label $Label `
        -Command {
            Push-Location $repoRoot
            try {
                & $cargo @Arguments
            } finally {
                Pop-Location
            }
        }
}

function Copy-RustAppToRepoRoot {
    $repoRoot = Get-RepoRoot
    $builtExe = Join-Path $repoRoot "target\release\realistic_physics.exe"
    if (-not (Test-Path $builtExe)) {
        throw "Expected Rust app executable was not produced: $builtExe"
    }
    Copy-Item -LiteralPath $builtExe -Destination (Join-Path $repoRoot "realistic_physics.exe") -Force
}

function Stop-RunningAppIfRequested {
    param(
        [switch]$StopRunningApp
    )

    $running = Get-Process realistic_physics -ErrorAction SilentlyContinue
    if (-not $running) {
        return
    }

    if (-not $StopRunningApp) {
        $ids = ($running | Select-Object -ExpandProperty Id) -join ", "
        throw "realistic_physics.exe is running (PID $ids). Close it or rerun with -StopRunningApp so the linker can replace the root executable."
    }

    $running | Stop-Process -Force
    Write-Host "Stopped running realistic_physics.exe before rebuild."
}

# The content type for each file the web build serves, by extension, for the
# local servers (serve_web.ps1, analytics_check.ps1, install_check.ps1).
# Browsers only stream-compile WebAssembly served as application/wasm, which a
# plain file:// page or many quick servers do not provide.
function Get-WebContentTypes {
    return @{
        ".html"        = "text/html; charset=utf-8"
        ".js"          = "text/javascript; charset=utf-8"
        ".wasm"        = "application/wasm"
        ".webmanifest" = "application/manifest+json"
        ".png"         = "image/png"
    }
}
