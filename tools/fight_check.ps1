<#
.SYNOPSIS
Plays the Fight game's side of a release on this engine checkout: the game's
tests and its bout trial, in Classic and in AI mode, with the game built on
the engine's working tree instead of the commit the game pins; with -Ref,
also the ref's game on the ref's engine, to set the bouts side by side.

.DESCRIPTION
The game (its own repository, -Fight) pins the engine by commit. To play it
on an engine that is not pushed yet, it is built through a cargo --config
file that patches the engine's repository, as the game's Cargo.toml names it,
to a folder: realistic_physics to this checkout, and quad-snd to the
checkout's vendor\quad-snd, as the game's own [patch.crates-io] points it at
the pinned commit's copy. The game is built in a copy of its checkout under
target\fight_check (its tracked files and the new ones git does not ignore),
so its own Cargo.lock and target are never touched and another session's
build there is not disturbed. In the copy, cargo update -p realistic_physics
first moves the lock to the patched engine: a lock that names an older engine
version than the folder's leaves the patch unused ("not used in the crate
graph") and the game built on the pinned engine. Then cargo tree must show
the engine from the folder, or the check stops.

It runs, in the copy:

  tests    cargo test --release: the game's tests
  classic  the bout trial (the game's src/trial.rs) as the release rule plays
           it: RP_BARE=1 RP_BOUTS=3 RP_ROUND=60 cargo test --release
           print_bouts -- --ignored --nocapture, each level of the computer
           opponent against each scripted player, three seeds each: 63
           one-minute bouts
  ai       the same trial in AI mode (RP_SET=fighters_by_ai=true), both
           fighters moved by the engine's movement AI

With -Ref COMMIT it also plays both trials with the ref's game: the tag
web/fight.version names at that commit, which that commit's site serves as
the Fight page, built the same way on the engine at that commit (the cached
worktree under target\compare that compare.ps1 uses). Those results are kept
by commit in target\compare\results for later runs. When the ref has no Fight
page, the game's checkout lacks the tag, or the ref's game does not build or
play a mode on that engine, the report says so, and those bouts are not set
side by side.

Everything goes to -Out (output\fight_check): tests.log; current\ and ref\
classic.txt and ai.txt, each trial as it printed; bouts.csv, a row for each
level and player of each trial (the player's bouts won, lost, and drawn; the
steps bone showed through unbroken skin, the steps a fallen fighter's joint
stood folded, and the joints left out of place or torn, each for the player
P and the opponent O; and the bouts in which a fighter went down, with their
seeds); trials.csv, what each side played and on what; and report.txt.
merge_check.ps1 reads them for its verdict.

The rule the counts answer to (AGENTS.md, "When a change is good enough"): no
step of bone through unbroken skin in any bout, in Classic before any change
that touches the fighters goes live, and in AI mode before the next release
that touches them. The script exits 1 when the game's tests fail or the
working tree's side cannot be built or played; it judges no count, which is
left to the reader or merge_check.ps1.

.PARAMETER Fight
A checkout of the game's repository, as it is, uncommitted changes included.

.PARAMETER Ref
An engine commit whose game to play the trials with as well, on that commit.

.PARAMETER Bouts
Seeds of each level against each player (3, as the release rule plays).

.PARAMETER Round
Seconds in each bout's one round (60, as the release rule plays).

.PARAMETER Skip
Parts to leave out: tests, classic, ai.

.EXAMPLE
.\tools\fight_check.ps1 -Fight E:\PersonalProjects\realistic_physics_fight
The game's tests and its 63 bouts in Classic and in AI mode, on the working
tree's engine.

.EXAMPLE
.\tools\fight_check.ps1 -Fight ..\realistic_physics_fight -Ref origin/main -Skip tests
The bouts on the working tree beside the live Fight page's game on
origin/main's engine.

.EXAMPLE
.\tools\fight_check.ps1 -Fight ..\realistic_physics_fight -Skip tests,classic -Bouts 1 -Round 20
A quick look at AI mode: 21 bouts of 20 s.
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Fight,
    [string]$Ref = "",
    [int]$Bouts = 3,
    [double]$Round = 60,
    # A list, or comma separated text, as a script run with pwsh -File takes it.
    [string[]]$Skip = @(),
    [string]$Out = ""
)

. "$PSScriptRoot\common.ps1"

$Skip = @($Skip -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$parts = "tests", "classic", "ai"
foreach ($name in $Skip) {
    if ($parts -notcontains $name) {
        throw "-Skip takes $($parts -join ', '); got $name"
    }
}
$modes = @("classic", "ai" | Where-Object { $Skip -notcontains $_ })
$repoRoot = Get-RepoRoot
if (-not $Out) {
    $Out = Join-Path $repoRoot "output\fight_check"
}
# Absolute, since the builds run from inside the game's copy.
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
New-Item -ItemType Directory -Force $Out | Out-Null
$Fight = (Resolve-Path -LiteralPath $Fight).Path
if (-not (Test-Path -LiteralPath (Join-Path $Fight "src\trial.rs"))) {
    throw "$Fight has no src\trial.rs; -Fight takes a checkout of the game's repository."
}
$cargo = Get-CargoPath
$work = Join-Path $repoRoot "target\fight_check"
# One target folder for both sides: cargo keeps the engine and the game built
# from each folder apart, and shares the crates both lock alike.
$targetDir = Join-Path $work "target"
$summaryHeader = "level   player   player won/lost/drew"

# A commit and whether the checkout has changes on top, for the report.
function Get-CheckoutLabel([string]$Root) {
    $head = (& git -C $Root rev-parse --short=10 HEAD).Trim()
    $changes = @(& git -C $Root status --porcelain)
    if ($changes) {
        return "$head with changes"
    }
    return $head
}

# The game's checkout as it is, its tracked files and the new ones git does not
# ignore, mirrored into $To, each file with its own time, so that cargo
# rebuilds only what changed; files gone from the checkout leave the copy too.
function Sync-GameCopy([string]$From, [string]$To) {
    $listed = @(& git -C $From -c core.quotepath=off ls-files --cached --others --exclude-standard)
    if ($LASTEXITCODE -ne 0) {
        throw "git ls-files failed in $From"
    }
    New-Item -ItemType Directory -Force $To | Out-Null
    $keep = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($file in $listed) {
        $source = Join-Path $From $file
        # A tracked file deleted in the working tree is gone from the copy too.
        if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
            continue
        }
        $copy = [IO.Path]::GetFullPath((Join-Path $To $file))
        [void]$keep.Add($copy)
        New-Item -ItemType Directory -Force (Split-Path -Parent $copy) | Out-Null
        Copy-Item -LiteralPath $source -Destination $copy -Force
    }
    Get-ChildItem -LiteralPath $To -Recurse -File |
        Where-Object { -not $keep.Contains($_.FullName) } |
        Remove-Item -Force
}

# Commit $Sha of the game in a folder of its own, made once, its Cargo.lock
# put back as the commit has it before each use.
function Export-GameCommit([string]$Sha, [string]$To) {
    if (-not (Test-Path -LiteralPath (Join-Path $To "Cargo.toml"))) {
        $zip = "$To.zip"
        & git -C $Fight archive --format=zip -o $zip $Sha
        if ($LASTEXITCODE -ne 0) {
            throw "git archive of the game's $Sha failed"
        }
        Expand-Archive -LiteralPath $zip -DestinationPath $To -Force
        Remove-Item -LiteralPath $zip
    }
    $lock = @(& git -C $Fight show "${Sha}:Cargo.lock")
    if ($LASTEXITCODE -ne 0) {
        throw "the game's $Sha has no Cargo.lock"
    }
    $lock | Set-Content -LiteralPath (Join-Path $To "Cargo.lock")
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
        "# Written by tools\fight_check.ps1: the game built on the engine in $folder."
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
# checks that cargo builds the game on that engine, as cargo tree shows it.
function Initialize-GameBuild([string]$Game, [string]$Patch, [string]$Engine, [string]$Label) {
    Push-Location $Game
    try {
        Invoke-Checked -Label "Lock $Label to the engine in $Engine" -Command {
            & $cargo update -p realistic_physics --config $Patch
        }
        $tree = @(& $cargo tree --config $Patch -p realistic_physics --depth 0 --prefix none 2>&1 | ForEach-Object { "$_" })
    } finally {
        Pop-Location
    }
    $engineLine = $tree | Where-Object { $_ -like "realistic_physics v*" } | Select-Object -First 1
    if (-not $engineLine -or $engineLine.IndexOf("($Engine)", [StringComparison]::OrdinalIgnoreCase) -lt 0) {
        throw "$Label is not built on the engine in $Engine; cargo tree says: $($tree -join ' | ')"
    }
    Write-Host "$Label builds on $engineLine"
}

# The game's tests in $Game, into tests.log; their exit code.
function Invoke-GameTests([string]$Game, [string]$Patch, [string]$Log) {
    Write-Host ""
    Write-Host "==> The game's tests (log: $Log)"
    Push-Location $Game
    try {
        & $cargo test --release --config $Patch --target-dir $targetDir 2>&1 |
            ForEach-Object { "$_" } | Tee-Object -FilePath $Log | Out-Host
        return $LASTEXITCODE
    } finally {
        Pop-Location
    }
}

# The bout trial in $Game in $Mode (classic or ai), as it printed, into $File;
# throws when it fails or prints no summary.
function Invoke-Trial([string]$Game, [string]$Patch, [string]$Mode, [string]$File, [string]$Label) {
    $settings = [ordered]@{ RP_BARE = "1"; RP_BOUTS = "$Bouts"; RP_ROUND = "$Round" }
    if ($Mode -eq "ai") {
        $settings.RP_SET = "fighters_by_ai=true"
    }
    Write-Host ""
    Write-Host "==> $Label's bouts, $Mode ($(($settings.Keys | ForEach-Object { "$_=$($settings[$_])" }) -join ' '); output: $File)"
    New-Item -ItemType Directory -Force (Split-Path -Parent $File) | Out-Null
    # The trial's settings alone: an RP_ variable left in this shell (RP_SEED,
    # RP_LEVEL, RP_SET) would play other bouts.
    $saved = @(Get-ChildItem env: | Where-Object { $_.Name -like "RP_*" })
    $saved | ForEach-Object { Remove-Item -LiteralPath "env:$($_.Name)" }
    $watch = [Diagnostics.Stopwatch]::StartNew()
    try {
        foreach ($name in $settings.Keys) {
            Set-Item -LiteralPath "env:$name" -Value $settings[$name]
        }
        Push-Location $Game
        try {
            & $cargo test --release --config $Patch --target-dir $targetDir print_bouts -- --ignored --nocapture 2>&1 |
                ForEach-Object { "$_" } | Tee-Object -FilePath $File | Out-Host
            $exit = $LASTEXITCODE
        } finally {
            Pop-Location
        }
    } finally {
        Get-ChildItem env: | Where-Object { $_.Name -like "RP_*" } | ForEach-Object { Remove-Item -LiteralPath "env:$($_.Name)" }
        $saved | ForEach-Object { Set-Item -LiteralPath "env:$($_.Name)" -Value $_.Value }
    }
    if ($exit -ne 0) {
        throw "$Label's $Mode bouts failed with exit code $exit (see $File)"
    }
    if (-not (Select-String -LiteralPath $File -SimpleMatch $summaryHeader -Quiet)) {
        throw "$Label's $Mode bouts printed no summary (see $File)"
    }
    Write-Host ("    {0:N0} s" -f $watch.Elapsed.TotalSeconds)
}

# A trial's printout as rows, one for each level and player of its summary,
# with the seeds of its bouts in which a fighter went down (FELL). A column an
# older game did not print is left empty.
function Read-Trial([string]$File, [string]$Side, [string]$Mode) {
    $fell = @{}
    # The summary's columns past the player's tiredness, once its header is read.
    $columns = $null
    $rows = @()
    foreach ($line in Get-Content -LiteralPath $File) {
        if ($line.StartsWith($summaryHeader)) {
            $columns = @(
                if ($line -match "bone through skin") { "bone" }
                if ($line -match "joints folded") { "folded" }
                if ($line -match "joints out or torn") { "out" }
            )
            continue
        }
        if ($null -eq $columns) {
            # A bout's own line, before the summary: FELL when a fighter went down.
            if ($line -cmatch "\sFELL(\s|$)" -and $line -match "^(easy|normal|hard)\s+(\w+)\s+(\d+)\s") {
                $key = "$($Matches[1]) $($Matches[2])"
                if (-not $fell.ContainsKey($key)) {
                    $fell[$key] = [System.Collections.Generic.List[int]]::new()
                }
                $fell[$key].Add([int]$Matches[3])
            }
            continue
        }
        $fields = @($line.Trim() -split "\s+")
        if ($fields.Count -lt 5 -or $fields[0] -notin "easy", "normal", "hard") {
            continue
        }
        $outcomes = $fields[2].Split("/")
        $row = [ordered]@{
            side = $Side; mode = $Mode; level = $fields[0]; player = $fields[1]
            bouts = [int]$outcomes[0] + [int]$outcomes[1] + [int]$outcomes[2]
            won = $outcomes[0]; lost = $outcomes[1]; drew = $outcomes[2]
            bone_p = ""; bone_o = ""; folded_p = ""; folded_o = ""; out_p = ""; out_o = ""
        }
        for ($at = 0; $at -lt $columns.Count -and 5 + $at -lt $fields.Count; $at++) {
            $pair = $fields[5 + $at].Split("/")
            $row["$($columns[$at])_p"] = $pair[0]
            $row["$($columns[$at])_o"] = $pair[1]
        }
        $seeds = $fell["$($fields[0]) $($fields[1])"]
        $row.fell = if ($seeds) { $seeds.Count } else { 0 }
        $row.fell_seeds = if ($seeds) { ($seeds | Sort-Object) -join " " } else { "" }
        $rows += [pscustomobject]$row
    }
    return , $rows
}

# A trial's totals in words.
function Format-Trial($Rows) {
    if (-not $Rows) {
        return "not played"
    }
    $sum = { param($Column) ($Rows | ForEach-Object { if ($_.$Column -ne "") { [int]$_.$Column } else { 0 } } | Measure-Object -Sum).Sum }
    $counted = { param($Column) [bool]($Rows | Where-Object { $_.$Column -ne "" }) }
    $bouts = ($Rows | Measure-Object -Property bouts -Sum).Sum
    $parts = @()
    if (& $counted "bone_p") {
        $groups = @($Rows | Where-Object { [int]$_.bone_p + [int]$_.bone_o -gt 0 })
        $parts += "bone through unbroken skin on $((& $sum 'bone_p') + (& $sum 'bone_o')) steps, in $($groups.Count) of $($Rows.Count) groups"
    } else {
        $parts += "bone through skin not counted"
    }
    if (& $counted "folded_p") {
        $groups = @($Rows | Where-Object { [int]$_.folded_p + [int]$_.folded_o -gt 0 })
        $parts += "a fallen fighter's joint folded on $((& $sum 'folded_p') + (& $sum 'folded_o')) steps, in $($groups.Count) groups"
    }
    if (& $counted "out_p") {
        $parts += "$((& $sum 'out_p') + (& $sum 'out_o')) joints left out or torn (P $(& $sum 'out_p'), O $(& $sum 'out_o'))"
    }
    $parts += "a fighter went down in $(& $sum 'fell') of $bouts bouts"
    return $parts -join "; "
}

# The groups whose bouts showed bone through unbroken skin, the most first.
function Format-BoneGroups($Rows) {
    $shown = @($Rows | Where-Object { $_.bone_p -ne "" -and [int]$_.bone_p + [int]$_.bone_o -gt 0 } |
            Sort-Object { [int]$_.bone_p + [int]$_.bone_o } -Descending)
    return @($shown | ForEach-Object { "$($_.level) $($_.player): P $($_.bone_p), O $($_.bone_o) steps" })
}

$started = Get-Date
$failures = @()
$trials = @()
$boutRows = @()

# The working tree's side: the game's checkout, copied, on this checkout.
$current = Join-Path $work "current"
$currentPatch = Join-Path $work "patch-current.toml"
$gameLabel = "the game ($(Get-CheckoutLabel $Fight))"
$engineLabel = "the engine's working tree ($(Get-CheckoutLabel $repoRoot))"
$testsLog = Join-Path $Out "tests.log"
$testsLine = ""
if ($Skip -notcontains "tests" -or $modes) {
    Write-Host "==> Copy $Fight to $current"
    Sync-GameCopy $Fight $current
    Write-EnginePatch $current $repoRoot $currentPatch
    Initialize-GameBuild $current $currentPatch $repoRoot $gameLabel
}
if ($Skip -notcontains "tests") {
    $testsExit = Invoke-GameTests $current $currentPatch $testsLog
    $results = @(Get-Content -LiteralPath $testsLog | Where-Object { $_ -match "^test result: " })
    $passed = ($results | ForEach-Object { if ($_ -match "(\d+) passed") { [int]$Matches[1] } } | Measure-Object -Sum).Sum
    $failed = ($results | ForEach-Object { if ($_ -match "(\d+) failed") { [int]$Matches[1] } } | Measure-Object -Sum).Sum
    $ignored = ($results | ForEach-Object { if ($_ -match "(\d+) ignored") { [int]$Matches[1] } } | Measure-Object -Sum).Sum
    $counts = "$passed passed, $failed failed, $ignored ignored"
    if ($testsExit -ne 0) {
        $testsLine = "The game's tests: FAILED ($(if ($results) { $counts } else { "exit code $testsExit" }); $testsLog)"
        $failures += "the game's tests failed"
    } else {
        $testsLine = "The game's tests: passed ($counts; $testsLog)"
    }
}
foreach ($mode in $modes) {
    $file = Join-Path $Out "current\$mode.txt"
    Invoke-Trial $current $currentPatch $mode $file $gameLabel
    $trials += [pscustomobject]@{
        side = "current"; mode = $mode; played = "yes"; game = $gameLabel; engine = $engineLabel; note = ""
        bouts = $Bouts; round = $Round
    }
    $boutRows += Read-Trial $file "current" $mode
}

# The ref's side: the game its site serves as the Fight page, on its engine.
$refLabel = ""
if ($Ref -and $modes) {
    $refSha = Resolve-Commit $Ref
    $refShort = $refSha.Substring(0, 10)
    # A full hash, as merge_check.ps1 passes it, by its short form alone.
    $refEngine = if ($Ref -eq $refSha) { $refShort } else { "$Ref ($refShort)" }
    $note = ""
    $tag = @(& git -C $repoRoot show "${refSha}:web/fight.version" 2>$null) | Select-Object -First 1
    $gameSha = ""
    if ($LASTEXITCODE -ne 0 -or -not "$tag".Trim()) {
        $note = "$Ref has no web/fight.version: its site has no Fight page"
    } else {
        $tag = "$tag".Trim()
        $gameSha = @(& git -C $Fight rev-parse --verify --quiet "$tag^{commit}") | Select-Object -First 1
        if ($LASTEXITCODE -ne 0 -or -not $gameSha) {
            $note = "the game's checkout has no tag $tag (git -C $Fight fetch --tags)"
            $gameSha = ""
        }
    }
    $refGame = if ($gameSha) { "the game $tag ($($gameSha.Substring(0, 10)))" } else { "the game $Ref serves" }
    $refLabel = "$refGame on $refEngine"
    $cache = if ($gameSha) { Join-Path $repoRoot ("target\compare\results\$refShort\bouts-{0}-{1}x{2}" -f $gameSha.Substring(0, 10), $Bouts, $Round) }
    # The working tree's side played the ref's own code when the engine's code
    # is the ref's and the game's checkout its tag's, untouched: its bouts are
    # the ref's, bit for bit, and are not played twice.
    $sameCode = $gameSha -and (Test-SameEngineCode $refSha) -and (Test-SameFiles $Fight $gameSha @("."))
    $ready = $false
    foreach ($mode in $modes) {
        $modeNote = $note
        $sameNote = ""
        if (-not $modeNote) {
            $file = Join-Path $cache "$mode.txt"
            $noteFile = Join-Path $cache "$mode.note.txt"
            if (Test-Path -LiteralPath $file) {
                Write-Host "==> $refLabel, $mode bouts: played before ($file)"
                if (Test-Path -LiteralPath $noteFile) {
                    $sameNote = (Get-Content -LiteralPath $noteFile -Raw).Trim()
                }
            } elseif ($sameCode) {
                $sameNote = "played by a working tree with the ref's own engine code and game, not twice"
                Write-Host "==> $refLabel, $mode bouts: $sameNote"
                New-Item -ItemType Directory -Force $cache | Out-Null
                Copy-Item -LiteralPath (Join-Path $Out "current\$mode.txt") -Destination $file
                $sameNote | Set-Content -LiteralPath $noteFile
            } else {
                try {
                    if (-not $ready) {
                        $refTree = Get-CommitWorktree $refSha
                        $refCopy = Join-Path $work ("game-{0}" -f $gameSha.Substring(0, 10))
                        $refPatch = Join-Path $work "patch-ref.toml"
                        Write-Host "==> Export $refGame to $refCopy"
                        Export-GameCommit $gameSha $refCopy
                        Write-EnginePatch $refCopy $refTree $refPatch
                        Initialize-GameBuild $refCopy $refPatch $refTree $refGame
                        $ready = $true
                    }
                    $played = Join-Path $cache "$mode.partial.txt"
                    Invoke-Trial $refCopy $refPatch $mode $played $refGame
                    Move-Item -LiteralPath $played -Destination $file -Force
                } catch {
                    $modeNote = "could not be played: $_"
                    Write-Host "    $refLabel, $mode bouts $modeNote"
                }
            }
            if (-not $modeNote) {
                $copy = Join-Path $Out "ref\$mode.txt"
                New-Item -ItemType Directory -Force (Split-Path -Parent $copy) | Out-Null
                Copy-Item -LiteralPath $file -Destination $copy -Force
                $boutRows += Read-Trial $file "ref" $mode
            }
        }
        $trials += [pscustomobject]@{
            side   = "ref"; mode = $mode; played = $(if ($modeNote) { "no" } else { "yes" })
            game   = $refGame; engine = $refEngine; note = $(if ($modeNote) { $modeNote } else { $sameNote })
            bouts  = $Bouts; round = $Round
        }
    }
}

if ($modes) {
    $boutRows | Export-Csv -LiteralPath (Join-Path $Out "bouts.csv") -NoTypeInformation
    $trials | Export-Csv -LiteralPath (Join-Path $Out "trials.csv") -NoTypeInformation
}

$report = [System.Collections.Generic.List[string]]::new()
$report.Add("Fight check, $($started.ToString('yyyy-MM-dd HH:mm')): $gameLabel in $Fight on $engineLabel")
if ($testsLine) {
    $report.Add($testsLine)
}
if ($modes) {
    $report.Add("The bouts: each level against each player, $Bouts seed(s) each, one round of $Round s; P the scripted player, O the computer opponent.")
    foreach ($mode in $modes) {
        $name = if ($mode -eq "ai") { "AI mode" } else { "Classic" }
        $report.Add("")
        $report.Add("${name}:")
        foreach ($side in "current", "ref") {
            $trial = $trials | Where-Object { $_.side -eq $side -and $_.mode -eq $mode }
            if (-not $trial) {
                continue
            }
            $label = if ($side -eq "current") { "working tree" } else { "ref, $refLabel" }
            if ($trial.played -ne "yes") {
                $report.Add("  ${label}: not played: $($trial.note)")
                continue
            }
            $rows = @($boutRows | Where-Object { $_.side -eq $side -and $_.mode -eq $mode })
            $report.Add("  ${label}: $(Format-Trial $rows)$(if ($trial.note) { " ($($trial.note))" })")
            foreach ($group in Format-BoneGroups $rows) {
                $report.Add("      bone through unbroken skin: $group")
            }
        }
    }
    $report.Add("")
    $report.Add("The rule (AGENTS.md, When a change is good enough): no step of bone through unbroken skin in any bout, in Classic before any change that touches the fighters goes live, and in AI mode before the next release that touches them.")
}
if ($failures) {
    $report.Add("")
    $report.Add("Failed: $($failures -join '; ').")
}
$reportPath = Join-Path $Out "report.txt"
$report | Set-Content -LiteralPath $reportPath
Write-Host ""
$report | ForEach-Object { Write-Host $_ }
Write-Host ""
Write-Host "Report: $reportPath"
if ($failures) {
    exit 1
}
