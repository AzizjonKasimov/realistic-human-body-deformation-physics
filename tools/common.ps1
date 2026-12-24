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

# The code the simulation is built from: src (which holds the trained AIs and
# recordings too), the tests, Cargo.toml, Cargo.lock, vendor, and cargo's
# settings.
$EngineCodePaths = @("src", "tests", "Cargo.toml", "Cargo.lock", "vendor", ".cargo")

# The repository's main checkout, whose .git every worktree of it shares.
function Get-MainCheckout {
    $common = & git -C (Get-RepoRoot) rev-parse --path-format=absolute --git-common-dir
    if ($LASTEXITCODE -ne 0 -or -not $common) {
        throw "git rev-parse --git-common-dir failed in $(Get-RepoRoot)"
    }
    return Split-Path -Parent ([IO.Path]::GetFullPath("$common".Trim()))
}

# Where the commits that compare.ps1, bench.ps1, fight_check.ps1, and
# merge_check.ps1 check against are checked out and built, and where what the
# checks played is kept: the main checkout's target\compare, which the main
# checkout and every worktree share, so each is built and played once for all
# sessions.
function Get-CompareRoot {
    return Join-Path (Get-MainCheckout) "target\compare"
}

# The Rust compiler's version, which a key holds: another compiler may build
# the same code into a program that plays differently.
function Get-RustcVersion {
    if (-not $script:rustcVersion) {
        $rustc = Join-Path (Split-Path -Parent (Get-CargoPath)) "rustc.exe"
        if (-not (Test-Path -LiteralPath $rustc)) {
            $rustc = "rustc"
        }
        Push-Location (Get-RepoRoot)
        try {
            $script:rustcVersion = (& $rustc -vV) -join "`n"
        } finally {
            Pop-Location
        }
        if ($LASTEXITCODE -ne 0 -or -not $script:rustcVersion) {
            throw "rustc -vV failed"
        }
    }
    return $script:rustcVersion
}

# A key for what a run of the simulation is built from: each file of
# $EngineCodePaths with its content, and the Rust compiler. Two trees with the
# same key build the same program, whose runs play alike, bit for bit, so
# their results are kept once under it (Get-Results), as Bazel keeps a test's
# result under a hash of everything the test reads. With $Sha, the commit's
# files; without, the working tree's as they are, its changes and the files
# git does not track yet included. Without -CodeOnly, also the RP_ settings in
# force, which change what a run plays (RP_AIS, RP_TRY, RP_SET; RP_THREADS
# only how many play at once): while any is set the key is empty, and runs
# are played and not kept, since RP_AIS names a folder whose files may change.
function Get-EngineKey([string]$Sha = "", [switch]$CodeOnly) {
    if (-not $CodeOnly -and @(Get-ChildItem env: | Where-Object { $_.Name -like "RP_*" -and $_.Name -ne "RP_THREADS" })) {
        return ""
    }
    $root = Get-RepoRoot
    $lines = [System.Collections.Generic.List[string]]::new()
    if ($Sha) {
        $listed = @(& git -C $root -c core.quotepath=off ls-tree -r $Sha -- @EngineCodePaths)
        if ($LASTEXITCODE -ne 0) {
            throw "git ls-tree failed for $Sha"
        }
        foreach ($line in $listed) {
            # <mode> blob <hash><tab><path>
            $at = $line.IndexOf("`t")
            $lines.Add("$($line.Substring($at + 1)) $(($line.Substring(0, $at) -split ' ')[2])")
        }
    } else {
        $files = @(& git -C $root -c core.quotepath=off ls-files --cached --others --exclude-standard -- @EngineCodePaths |
                Select-Object -Unique | Where-Object { Test-Path -LiteralPath (Join-Path $root $_) -PathType Leaf })
        # Hashed as git add would store them, line endings and all.
        $hashes = @(if ($files) { $files | & git -C $root hash-object --stdin-paths })
        if ($LASTEXITCODE -ne 0 -or $hashes.Count -ne $files.Count) {
            throw "git hash-object failed in $root"
        }
        for ($at = 0; $at -lt $files.Count; $at++) {
            $lines.Add("$($files[$at]) $($hashes[$at])")
        }
    }
    $sorted = $lines.ToArray()
    [Array]::Sort($sorted, [StringComparer]::Ordinal)
    $text = ($sorted -join "`n") + "`n" + (Get-RustcVersion)
    $hash = [Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($text))
    return [Convert]::ToHexString($hash).Substring(0, 16).ToLowerInvariant()
}

# The engine setting that has the movement AI move commit $Sha's side-view
# fighters, for setting them beside the working tree's: until engine v0.28
# hand-written moves moved them unless it was given. Empty for a later commit,
# whose fighters nothing else moves.
function Get-AiSetting([string]$Sha) {
    $settings = @(& git -C (Get-RepoRoot) show "${Sha}:src/simulation/tuning.rs" 2>$null) -join "`n"
    return $(if ($settings.Contains("fighters_by_ai")) { "fighters_by_ai=true" } else { "" })
}

# The name the random side-view fights are kept under (Get-Results): a commit's
# asked for with Get-AiSetting's setting apart from its hand-written ones.
function Get-SideFightsSet([int]$Count, [int]$Seed, [string]$AiSetting = "") {
    return "side-fights-$Count-$Seed$(if ($AiSetting) { "-ai" })"
}

# The option that has commit $Sha's random blows and wild plays land on the
# boxer: until engine v0.30 they landed on the front-view figure he replaced
# unless it was given. Empty for a later commit, which has no other body.
function Get-BoxerOption([string]$Sha) {
    $tool = @(& git -C (Get-RepoRoot) show "${Sha}:src/bin/strike_scenarios/main.rs" 2>$null) -join "`n"
    return $(if ($tool.Contains('"--boxer"')) { "--boxer" } else { "" })
}

# The name random blows are kept under (Get-Results): a commit's asked for with
# Get-BoxerOption's option apart from its blows on the front-view figure.
function Get-BlowsSet([int]$Count, [int]$Seed, [string]$BoxerOption = "") {
    return "random-$Count$(if ($BoxerOption) { "-boxer" })\seed-$Seed"
}

# Runs $LockedScript while holding the lock $LockName, which every session's
# tools on this PC share, so that two never build, play, or keep the same
# thing at once: the second waits for the first, then finds it done. The
# script block reads its caller's variables, and PowerShell's names ignore
# case, so this function's and Get-Results' own names are ones no caller uses.
function Invoke-Locked([string]$LockName, [scriptblock]$LockedScript) {
    $lockMutex = [Threading.Mutex]::new($false, "realistic_physics-$($LockName -replace '[\\/]', '-')")
    $lockHeld = $false
    try {
        try {
            $lockHeld = $lockMutex.WaitOne(0)
            if (-not $lockHeld) {
                Write-Host "Waiting for another session that is building or playing the same ($LockName) ..."
                $lockHeld = $lockMutex.WaitOne()
            }
        } catch [Threading.AbandonedMutexException] {
            # Its holder ended without letting go: the lock is this one's now.
            $lockHeld = $true
        }
        & $LockedScript
    } finally {
        if ($lockHeld) {
            $lockMutex.ReleaseMutex()
        }
        $lockMutex.Dispose()
    }
}

# The folder where what the code with key $Key (Get-EngineKey) played is kept.
function Get-ResultsCache([string]$Key) {
    return Join-Path (Get-CompareRoot) "results\$Key"
}

# Keeps a copy of the finished results in $From as $To, unless they are kept
# already: copied beside it first and then renamed, so that no one finds half
# of them.
function Save-Results([string]$From, [string]$To) {
    if (Test-Path -LiteralPath (Join-Path $To "done.txt")) {
        return
    }
    $parent = Split-Path -Parent $To
    $name = Split-Path -Leaf $To
    New-Item -ItemType Directory -Force $parent | Out-Null
    # What a stopped run left behind.
    Get-ChildItem -LiteralPath $parent -Directory -Filter "$name.partial-*" | Remove-Item -Recurse -Force
    if (Test-Path -LiteralPath $To) {
        Remove-Item -LiteralPath $To -Recurse -Force
    }
    $partial = Join-Path $parent "$name.partial-$PID"
    Copy-Item -LiteralPath $From -Destination $partial -Recurse
    Rename-Item -LiteralPath $partial -NewName $name
}

# The results $ResultsSet (a folder name, such as side-fights-100-1 or
# random-2000\seed-1) of the code with key $ResultsKey (Get-EngineKey), into
# the folder $ResultsDir, which is made anew: copied from what is kept when
# that code played them before, in any checkout or worktree, else played by
# $ResultsPlay into $ResultsDir and kept for every later run. One session at a
# time plays a set: another asking for it meanwhile waits, then copies it.
# With an empty key (RP_ settings in force) they are played and not kept.
# -WorkingTree: the key is the working tree's, and the results are kept only
# if its code still has that key once they are played, as another session may
# have changed it meanwhile. Returns "kept" when they were copied, "played"
# when played.
function Get-Results([string]$ResultsKey, [string]$ResultsSet, [string]$ResultsDir, [scriptblock]$ResultsPlay, [switch]$WorkingTree) {
    $resultsHow = @{ How = "played" }
    $resultsFill = {
        if (Test-Path -LiteralPath $ResultsDir) {
            Remove-Item -LiteralPath $ResultsDir -Recurse -Force
        }
        $resultsKept = if ($ResultsKey) { Join-Path (Get-ResultsCache $ResultsKey) $ResultsSet }
        if ($resultsKept -and (Test-Path -LiteralPath (Join-Path $resultsKept "done.txt"))) {
            New-Item -ItemType Directory -Force (Split-Path -Parent $ResultsDir) | Out-Null
            Copy-Item -LiteralPath $resultsKept -Destination $ResultsDir -Recurse
            $resultsHow.How = "kept"
            Write-Host ""
            Write-Host "==> $ResultsSet, played before by the same code: copied from $resultsKept"
            return
        }
        New-Item -ItemType Directory -Force $ResultsDir | Out-Null
        & $ResultsPlay | Out-Host
        "played on $(Get-Date -Format 'yyyy-MM-dd HH:mm') in $(Get-RepoRoot)" | Set-Content -LiteralPath (Join-Path $ResultsDir "done.txt")
        if (-not $resultsKept) {
            return
        }
        if ($WorkingTree -and (Get-EngineKey) -ne $ResultsKey) {
            Write-Host "The working tree's code changed while $ResultsSet played: not kept for later runs."
            return
        }
        Save-Results $ResultsDir $resultsKept
    }
    if ($ResultsKey) {
        Invoke-Locked "results-$ResultsKey-$ResultsSet" $resultsFill
    } else {
        & $resultsFill
    }
    return $resultsHow.How
}

# A checkout of commit $Sha in a git worktree under Get-CompareRoot, made once
# and kept for later runs; compare.ps1 and bench.ps1 build commits there.
function Get-CommitWorktree([string]$Sha) {
    $repoRoot = Get-RepoRoot
    $short = $Sha.Substring(0, 10)
    $tree = Join-Path (Get-CompareRoot) $short
    Invoke-Locked "worktree-$short" {
        if (-not (Test-Path -LiteralPath (Join-Path $tree "Cargo.toml"))) {
            & git -C $repoRoot worktree prune
            & git -C $repoRoot worktree add --detach $tree $Sha 2>&1 | Out-Null
            if ($LASTEXITCODE -ne 0) {
                throw "git worktree add failed for $short"
            }
        }
    } | Out-Null
    return $tree
}

# Binary $Bin (such as strike_scenarios) built from commit $Sha
# (`Resolve-Commit`), built once in the cached worktree that compare.ps1 uses,
# with that commit's own Cargo.toml, and kept in Get-CompareRoot's
# apps\<commit>.
function Get-CommitBinary([string]$Sha, [string]$Label, [string]$Bin) {
    $short = $Sha.Substring(0, 10)
    $exe = Join-Path (Get-CompareRoot) "apps\$short\$Bin.exe"
    Invoke-Locked "app-$short-$Bin" {
        if (Test-Path -LiteralPath $exe) {
            return
        }
        $tree = Get-CommitWorktree $Sha
        $targetDir = Join-Path (Get-CompareRoot) "target"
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
        Copy-Item -LiteralPath (Join-Path $targetDir "release\$Bin.exe") -Destination "$exe.partial-$PID"
        Move-Item -LiteralPath "$exe.partial-$PID" -Destination $exe -Force
    } | Out-Null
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
