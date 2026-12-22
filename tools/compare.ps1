<#
.SYNOPSIS
Shows how a change moves the simulation: plays the strike scenarios and the
visual damage and anatomy diagnostics on the working tree and on a commit
(default HEAD, so it shows what uncommitted changes do) and lists what changed.

.DESCRIPTION
The commit is built in a git worktree under the main checkout's
target\compare, which the main checkout and every worktree share. What each
side plays is kept there by the code it was built from (common.ps1,
Get-EngineKey: the files of src, tests, Cargo.toml, Cargo.lock, vendor, and
.cargo, and the Rust compiler), so code that played a set before, as a
commit or as a working tree, in any checkout, is not played again: its
results are copied. A later run against main then plays only the working
tree, a working tree whose engine code is the commit's plays nothing, and
a release check's own results serve as main's once it is merged. Results and
report.txt go to output\compare.

.EXAMPLE
.\tools\compare.ps1
Working tree against HEAD.

.EXAMPLE
.\tools\compare.ps1 -Ref HEAD~1 -Sweep
Also compare how often each scenario stays in band when its swing moves a
little (both sides need strike_scenarios --sweep).

.EXAMPLE
.\tools\compare.ps1 -Ref main -Fights 100
Also play 100 random fights on both sides, the same presses on each, and set
them fight against fight: each fighter's torn and slipped joints, joint by
joint, broken bones, torn skin, and watchdogs, with how likely chance is to
make each difference (fights_diff.txt; both sides need strike_scenarios
--fights). -Seed picks other fights, and -Mix spam or spam-lean leaves the
leans or the partner's punches out.

.EXAMPLE
.\tools\compare.ps1 -Ref main -SideFights 100
Also play 100 random fights between the side-view fighters on both sides,
the same moves on each (seeds -Seed onward, 20 s each, as the engine's
print_random_fights plays them), and set them fight against fight: each
fighter's torn and slipped joints, broken bones, falls with no knockout
(these must hold), torn skin, knockouts, and heads far off their poses,
with how likely chance is to make each difference (side_fights_diff.txt;
both sides need strike_scenarios --side-fights).

.EXAMPLE
.\tools\compare.ps1 -Ref main -Random 2000
Also play 2000 random blows from each of seeds 1, 2, and 3 on both sides and
set them blow against blow: the plays each watchdog tripped in and each rule
every play follows was broken in, tool by tool, and the injuries, with how
likely chance is to make each difference (random_diff.txt; both sides need
strike_scenarios --random). -RandomSeeds picks other seeds.

.EXAMPLE
.\tools\compare.ps1 -Capture torso_heavy_high
Also save app screenshots of that scenario from both sides in one contact
sheet (both sides need the app's --capture mode).

.EXAMPLE
.\tools\compare.ps1 -Clean
Remove the cached commit worktrees and the results kept, which every
checkout shares: run it only while no other session is checking.
#>
param(
    [string]$Ref = "HEAD",
    [switch]$Sweep,
    [int]$Fights = 0,
    [int]$SideFights = 0,
    [int]$Seed = 1,
    [ValidateSet("game", "spam", "spam-lean")]
    [string]$Mix = "game",
    [int]$Random = 0,
    # Comma separated, as a script run with pwsh -File takes a list.
    [string]$RandomSeeds = "1,2,3",
    [string]$Capture = "",
    [string]$Out = "",
    [switch]$Clean
)

. "$PSScriptRoot\common.ps1"

$repoRoot = Get-RepoRoot
$compareRoot = Get-CompareRoot
if ($Clean) {
    if (Test-Path -LiteralPath $compareRoot) {
        Get-ChildItem -LiteralPath $compareRoot -Directory |
            Where-Object { $_.Name -match "^[0-9a-f]{10}$" } |
            ForEach-Object { & git -C $repoRoot worktree remove --force $_.FullName }
        $results = Join-Path $compareRoot "results"
        if (Test-Path -LiteralPath $results) {
            Remove-Item -LiteralPath $results -Recurse -Force
        }
    }
    & git -C $repoRoot worktree prune
    Write-Host "Removed the compare worktrees and cached results; the shared build cache in target\compare\target stays."
    return
}
$sha = Resolve-Commit $Ref
$short = $sha.Substring(0, 10)
$currentTarget = Join-Path $repoRoot "target"
if (-not $Out) {
    $Out = Join-Path $repoRoot "output\compare"
}
# Each side's results as this run uses them, made anew: the commit's in base,
# the working tree's in current, each set of them copied from what was kept
# when the same code played it before (Get-Results), else played and kept.
$baseResults = Join-Path $Out "base"
$currentResults = Join-Path $Out "current"
foreach ($side in $baseResults, $currentResults) {
    if (Test-Path -LiteralPath $side) {
        Remove-Item -LiteralPath $side -Recurse -Force
    }
}
New-Item -ItemType Directory -Force $Out, $baseResults, $currentResults | Out-Null
$baseKey = Get-EngineKey $sha
$currentKey = Get-EngineKey
if (-not $currentKey) {
    Write-Host "RP_ settings are in force: both sides are played, and nothing is kept for later runs."
} elseif ($currentKey -eq $baseKey) {
    Write-Host "The working tree's engine code is $short's: each set is played once, for both sides."
}

# Whether the commit's file $RelativePath holds $Text, read from git, so that
# a commit whose results were all kept needs no checkout.
function Test-SourceHas([string]$RelativePath, [string]$Text) {
    $content = @(& git -C $repoRoot show "${sha}:$RelativePath" 2>$null)
    return $LASTEXITCODE -eq 0 -and ($content -join "`n").Contains($Text)
}

# One of the commit's programs, built from its checkout and kept apart
# (Get-CommitBinary) the first time a set of its results has to be played: the
# shared target\compare\target may hold another commit's build a moment later.
function Get-BaseBinary([string]$Bin) {
    return Get-CommitBinary $sha "$Ref ($short)" $Bin
}

# Every program of the tree $Tree, built into $TargetDir.
function Build-Tree([string]$Tree, [string]$TargetDir, [string]$Label) {
    $cargo = Get-CargoPath
    Invoke-Checked -Label "Build $Label (Release)" -Command {
        Push-Location $Tree
        try {
            & $cargo build --release --bins --target-dir $TargetDir
        } finally {
            Pop-Location
        }
    }
}

# The strike scenarios and the visual damage and anatomy diagnostics, by the
# programs $Scenarios, $Visual, and $Anatomy, into $Results.
function Invoke-Diagnostics([string]$Scenarios, [string]$Visual, [string]$Anatomy, [string]$Results, [string]$Label) {
    Invoke-Checked -Label "Strike scenarios ($Label)" -Command {
        & $Scenarios (Join-Path $Results "strike_scenarios.csv")
    }
    # The visual diagnostic exits nonzero when its gates fail; that is a result too.
    $visualText = & $Visual (Join-Path $Results "damage_visual_debug.svg") 2>&1
    $visualText | Set-Content -LiteralPath (Join-Path $Results "visual.txt")
    $anatomyText = & $Anatomy (Join-Path $Results "anatomy_debug.svg") 2>&1
    $anatomyText | Set-Content -LiteralPath (Join-Path $Results "anatomy.txt")
}

# The sweep, by the scenario tool $Scenarios, into $Results.
function Invoke-Sweep([string]$Scenarios, [string]$Results, [string]$Label) {
    Invoke-Checked -Label "Strike sweep ($Label)" -Command {
        & $Scenarios (Join-Path $Results "strike_scenarios.csv") --sweep
    }
}

# A set kept in a folder of its own (scenarios, sweep) laid out beside the
# side's other results, as each side's folder has always held them.
function Copy-Flat([string]$From, [string]$To) {
    Get-ChildItem -LiteralPath $From -File | Where-Object { $_.Name -ne "done.txt" } |
        Copy-Item -Destination $To -Force
}

# The working tree's programs: the comparisons below run its scenario tool,
# even when every set of its results was kept.
Build-Tree $repoRoot $currentTarget "working tree"
$currentBin = Join-Path $currentTarget "release"
$currentScenarios = Join-Path $currentBin "strike_scenarios.exe"

# The scenario tool was one file until it became a folder (d6bddae).
$baseSweeps = $Sweep -and ((Test-SourceHas "src/bin/strike_scenarios.rs" "--sweep") -or
    (Test-SourceHas "src/bin/strike_scenarios/main.rs" "--sweep"))
$set = Join-Path $baseResults "scenarios"
$null = Get-Results $baseKey "scenarios" $set {
    Invoke-Diagnostics (Get-BaseBinary "strike_scenarios") (Get-BaseBinary "visual_damage_diagnostics") (Get-BaseBinary "anatomy_diagnostics") $set "$Ref ($short)"
}
Copy-Flat $set $baseResults
$set = Join-Path $currentResults "scenarios"
$null = Get-Results $currentKey "scenarios" $set {
    Invoke-Diagnostics $currentScenarios (Join-Path $currentBin "visual_damage_diagnostics.exe") (Join-Path $currentBin "anatomy_diagnostics.exe") $set "working tree"
} -WorkingTree
Copy-Flat $set $currentResults
if ($baseSweeps) {
    $set = Join-Path $baseResults "sweep"
    $null = Get-Results $baseKey "sweep" $set {
        Invoke-Sweep (Get-BaseBinary "strike_scenarios") $set "$Ref ($short)"
    }
    Copy-Flat $set $baseResults
}
if ($Sweep) {
    $set = Join-Path $currentResults "sweep"
    $null = Get-Results $currentKey "sweep" $set {
        Invoke-Sweep $currentScenarios $set "working tree"
    } -WorkingTree
    Copy-Flat $set $currentResults
}

# Random fights, the same presses on both sides.
$fightsName = "fights-$Fights-$Seed-$Mix"
$baseFights = Join-Path $baseResults $fightsName
$currentFights = Join-Path $currentResults $fightsName
$baseHasFights = (Test-SourceHas "src/bin/strike_scenarios/main.rs" "--fights") -and
    (($Mix -eq "game") -or (Test-SourceHas "src/bin/strike_scenarios/main.rs" "--mix"))
function Invoke-Fights([string]$Scenarios, [string]$Dir, [string]$Label) {
    $arguments = @((Join-Path $Dir "strike_scenarios.csv"), "--fights", $Fights, "--seed", $Seed)
    if ($Mix -ne "game") {
        $arguments += @("--mix", $Mix)
    }
    Invoke-Checked -Label "$Fights random fights ($Label)" -Command {
        & $Scenarios @arguments
    }
}
if ($Fights -gt 0) {
    if ($baseHasFights) {
        $null = Get-Results $baseKey $fightsName $baseFights {
            Invoke-Fights (Get-BaseBinary "strike_scenarios") $baseFights "$Ref ($short)"
        }
    }
    $null = Get-Results $currentKey $fightsName $currentFights {
        Invoke-Fights $currentScenarios $currentFights "working tree"
    } -WorkingTree
}

# Random side-view fights, the same moves on both sides.
$sideName = Get-SideFightsSet $SideFights $Seed
$baseSide = Join-Path $baseResults $sideName
$currentSide = Join-Path $currentResults $sideName
$baseHasSide = Test-SourceHas "src/bin/strike_scenarios/main.rs" "--side-fights"
$baseAi = Get-AiSetting $sha
function Invoke-SideFights([string]$Scenarios, [string]$Dir, [string]$Label, [string]$AiSetting = "") {
    $arguments = @((Join-Path $Dir "strike_scenarios.csv"), "--side-fights", $SideFights, "--seed", $Seed)
    if ($AiSetting) {
        $arguments += @("--set", $AiSetting)
    }
    Invoke-Checked -Label "$SideFights random side-view fights ($Label)" -Command {
        & $Scenarios @arguments
    }
}
if ($SideFights -gt 0) {
    if ($baseHasSide) {
        $null = Get-Results $baseKey (Get-SideFightsSet $SideFights $Seed $baseAi) $baseSide {
            Invoke-SideFights (Get-BaseBinary "strike_scenarios") $baseSide "$Ref ($short)" $baseAi
        }
    }
    $null = Get-Results $currentKey $sideName $currentSide {
        Invoke-SideFights $currentScenarios $currentSide "working tree"
    } -WorkingTree
}

# Random blows, a folder for each seed, the same blows on both sides while the
# body's skin is built alike. Each side's folder holds the seeds asked for now
# alone. (The loop's variable is not $seed: names ignore case, and $Seed is the
# fights' seed.)
$seeds = @($RandomSeeds -split "," | ForEach-Object { [int]$_.Trim() })
$blowsName = "random-$Random"
$baseBlows = Join-Path $baseResults $blowsName
$currentBlows = Join-Path $currentResults $blowsName
$baseHasBlows = Test-SourceHas "src/bin/strike_scenarios/main.rs" "--random"
function Invoke-Blows([string]$Scenarios, [string]$Dir, [int]$BlowSeed, [string]$Label) {
    Invoke-Checked -Label "$Random random blows from seed $BlowSeed ($Label)" -Command {
        & $Scenarios (Join-Path $Dir "strike_scenarios.csv") --random $Random --seed $BlowSeed
    }
}
if ($Random -gt 0) {
    foreach ($blowSeed in $seeds) {
        $seedSet = "$blowsName\seed-$blowSeed"
        $baseSeed = Join-Path $baseBlows "seed-$blowSeed"
        $currentSeed = Join-Path $currentBlows "seed-$blowSeed"
        if ($baseHasBlows) {
            $null = Get-Results $baseKey $seedSet $baseSeed {
                Invoke-Blows (Get-BaseBinary "strike_scenarios") $baseSeed $blowSeed "$Ref ($short)"
            }
        }
        $null = Get-Results $currentKey $seedSet $currentSeed {
            Invoke-Blows $currentScenarios $currentSeed $blowSeed "working tree"
        } -WorkingTree
    }
}

$report = [System.Collections.Generic.List[string]]::new()
$console = [System.Collections.Generic.List[string]]::new()
function Add-Line([string]$Text, [switch]$Headline) {
    $report.Add($Text)
    if ($Headline) {
        $console.Add($Text)
    }
}

# Changed values in two CSVs with one row per key; $Headline columns also go to the console.
function Compare-Rows([string]$Title, [string]$BasePath, [string]$CurrentPath, [string]$Key, [string[]]$Skip, [string[]]$Headline) {
    $base = @(Import-Csv -LiteralPath $BasePath)
    $current = @(Import-Csv -LiteralPath $CurrentPath)
    $keys = @($base.$Key) + @($current.$Key) | Select-Object -Unique
    $changed = 0
    $lines = [System.Collections.Generic.List[object]]::new()
    foreach ($name in $keys) {
        $b = $base | Where-Object { $_.$Key -eq $name } | Select-Object -First 1
        $c = $current | Where-Object { $_.$Key -eq $name } | Select-Object -First 1
        if (-not $b -or -not $c) {
            $lines.Add(@("  ${name}: only in $(if ($b) { 'base' } else { 'working tree' })", $true))
            $changed++
            continue
        }
        $differences = foreach ($column in $c.PSObject.Properties.Name) {
            if ($Skip -contains $column -or $b.$column -eq $c.$column) {
                continue
            }
            [pscustomobject]@{ Column = $column; Base = $b.$column; Current = $c.$column }
        }
        if (-not $differences) {
            continue
        }
        $changed++
        $lines.Add(@("  $name", $true))
        foreach ($difference in $differences) {
            $lines.Add(@(("    {0,-34} {1,12} -> {2}" -f $difference.Column, $difference.Base, $difference.Current), ($Headline -contains $difference.Column)))
        }
    }
    Add-Line "$Title`: $changed of $($keys.Count) changed" -Headline
    foreach ($line in $lines) {
        Add-Line $line[0] -Headline:$line[1]
    }
}

Add-Line "Comparing the working tree with $Ref ($short)" -Headline
Add-Line "" -Headline

$strikeHeadline = @(
    "bone_fractures", "rib_fractures", "skin_tears", "muscle_tears", "muscle_fiber_tears",
    "contusion_events", "skin_flap_detachments", "vessel_lacerations", "organ_penetrations",
    "max_organ_damage", "cavity_pressure_events", "wound_reopens", "blood_loss", "final_free_fragments"
)
Compare-Rows -Title "Strike scenarios" -BasePath (Join-Path $baseResults "strike_summary.csv") -CurrentPath (Join-Path $currentResults "strike_summary.csv") -Key "scenario" -Skip @("scenario", "region", "intent", "tool") -Headline $strikeHeadline

$baseWarnings = @(Get-Content -LiteralPath (Join-Path $baseResults "strike_tuning_report.txt") | Where-Object { $_ -notmatch "^All strike" })
$currentWarnings = @(Get-Content -LiteralPath (Join-Path $currentResults "strike_tuning_report.txt") | Where-Object { $_ -notmatch "^All strike" })
Add-Line "" -Headline
Add-Line "Tuning warnings: $($baseWarnings.Count) -> $($currentWarnings.Count)" -Headline
foreach ($warning in $currentWarnings | Where-Object { $baseWarnings -notcontains $_ }) {
    Add-Line "  new:  $warning" -Headline
}
foreach ($warning in $baseWarnings | Where-Object { $currentWarnings -notcontains $_ }) {
    Add-Line "  gone: $warning" -Headline
}

Add-Line "" -Headline
$visualHeadline = @(
    "skin_wound_edges", "incision_segments", "exposed_muscle_triangles", "visible_contusions",
    "visible_fluid_particles", "lacerated_vessels", "fractured_bones", "rib_fractures",
    "fracture_caps", "stats_organ_penetrations", "damage_primitives"
)
Compare-Rows -Title "Visual damage captures" -BasePath (Join-Path $baseResults "damage_visual_summary.csv") -CurrentPath (Join-Path $currentResults "damage_visual_summary.csv") -Key "scenario" -Skip @("scenario", "intent", "tool") -Headline $visualHeadline
foreach ($side in @(@("base", $baseResults), @("working tree", $currentResults))) {
    $failures = @(Get-Content -LiteralPath (Join-Path $side[1] "visual.txt") | Where-Object { $_ -match "WARN:" })
    if ($failures) {
        Add-Line "  visual gates failing on $($side[0]):" -Headline
        foreach ($failure in $failures) {
            Add-Line "    $($failure.Trim())" -Headline
        }
    }
}

# "name=value" pairs from the anatomy diagnostic's output.
function Read-Pairs([string]$Path) {
    $pairs = [ordered]@{}
    foreach ($match in (Get-Content -LiteralPath $Path | Select-String -Pattern "(\w+)=(\S+)" -AllMatches).Matches) {
        $pairs[$match.Groups[1].Value] = $match.Groups[2].Value
    }
    return $pairs
}
$baseAnatomy = Read-Pairs (Join-Path $baseResults "anatomy.txt")
$currentAnatomy = Read-Pairs (Join-Path $currentResults "anatomy.txt")
$anatomyChanges = foreach ($name in $currentAnatomy.Keys) {
    if ($baseAnatomy[$name] -ne $currentAnatomy[$name]) {
        "$name $($baseAnatomy[$name]) -> $($currentAnatomy[$name])"
    }
}
Add-Line "" -Headline
Add-Line ("Anatomy: " + $(if ($anatomyChanges) { $anatomyChanges -join ", " } else { "unchanged" })) -Headline

if ($Sweep) {
    Add-Line "" -Headline
    if (-not $baseSweeps) {
        Add-Line "Sweep: $short has no strike_scenarios --sweep; only the working tree's report is in $currentResults" -Headline
    } else {
        Add-Line "Sweep (runs in band, then medians base -> working tree):" -Headline
        $baseRuns = @(Import-Csv -LiteralPath (Join-Path $baseResults "strike_sweep.csv"))
        $currentRuns = @(Import-Csv -LiteralPath (Join-Path $currentResults "strike_sweep.csv"))
        $sweepMetrics = @("bone_fractures", "rib_fractures", "skin_tears", "contusion_events", "vessel_lacerations", "wound_reopens")
        function Get-Median($Rows, [string]$Column) {
            $values = @($Rows | ForEach-Object { [double]$_.$Column } | Sort-Object)
            if (-not $values) { return "-" }
            return $values[[int][Math]::Floor($values.Count / 2)]
        }
        # With both sides' runs written one to a line, the scenario tool sets
        # them side by side with how likely chance is to move each as far.
        $baseRunsFile = Join-Path $baseResults "strike_sweep_runs.csv"
        $currentRunsFile = Join-Path $currentResults "strike_sweep_runs.csv"
        if ((Test-Path -LiteralPath $baseRunsFile) -and (Test-Path -LiteralPath $currentRunsFile)) {
            $diff = & (Join-Path $repoRoot "target\release\strike_scenarios.exe") (Join-Path $Out "strike_scenarios.csv") --diff $baseResults $currentResults 2>&1
            Add-Line "Sweep, every change with how sure it is (sweep_diff.txt):" -Headline
            foreach ($line in $diff | Where-Object { $_ -notmatch "^wrote " }) {
                Add-Line "  $line" -Headline
            }
            Add-Line "" -Headline
            Add-Line "Sweep, runs in band and medians:" -Headline
        } else {
            Add-Line "Sweep: $short writes no strike_sweep_runs.csv, so only bands and medians compare:" -Headline
        }
        foreach ($name in (@($baseRuns.scenario) + @($currentRuns.scenario) | Select-Object -Unique)) {
            $b = @($baseRuns | Where-Object { $_.scenario -eq $name })
            $c = @($currentRuns | Where-Object { $_.scenario -eq $name })
            $bIn = @($b | Where-Object { $_.in_band -eq "1" }).Count
            $cIn = @($c | Where-Object { $_.in_band -eq "1" }).Count
            $medians = foreach ($metric in $sweepMetrics) {
                $bm = Get-Median $b $metric
                $cm = Get-Median $c $metric
                if ($bm -ne $cm) { "$metric $bm -> $cm" }
            }
            Add-Line ("  {0,-30} {1}/{2} -> {3}/{4}  {5}" -f $name, $bIn, $b.Count, $cIn, $c.Count, ($medians -join ", ")) -Headline
        }
    }
}

if ($Fights -gt 0) {
    Add-Line "" -Headline
    if (-not $baseHasFights) {
        $missing = if ($Mix -eq "game") { "--fights" } else { "--fights --mix" }
        Add-Line "Fights: $short has no strike_scenarios $missing; only the working tree's fights are in $currentFights" -Headline
    } else {
        $diff = & (Join-Path $repoRoot "target\release\strike_scenarios.exe") (Join-Path $Out "strike_scenarios.csv") --diff $baseFights $currentFights 2>&1
        Add-Line "Random fights, fight against fight with how sure each difference is (fights_diff.txt):" -Headline
        foreach ($line in $diff | Where-Object { $_ -notmatch "^wrote " }) {
            Add-Line "  $line" -Headline
        }
    }
}

if ($SideFights -gt 0) {
    Add-Line "" -Headline
    if (-not $baseHasSide) {
        Add-Line "Side-view fights: $short has no strike_scenarios --side-fights; only the working tree's fights are in $currentSide" -Headline
    } else {
        $diff = & (Join-Path $repoRoot "target\release\strike_scenarios.exe") (Join-Path $Out "strike_scenarios.csv") --diff $baseSide $currentSide 2>&1
        Add-Line "Random side-view fights, fight against fight with how sure each difference is (side_fights_diff.txt):" -Headline
        foreach ($line in $diff | Where-Object { $_ -notmatch "^wrote " }) {
            Add-Line "  $line" -Headline
        }
    }
}

if ($Random -gt 0) {
    Add-Line "" -Headline
    if (-not $baseHasBlows) {
        Add-Line "Random blows: $short has no strike_scenarios --random; only the working tree's blows are in $currentBlows" -Headline
    } else {
        $diff = & $currentScenarios (Join-Path $Out "strike_scenarios.csv") --diff $baseBlows $currentBlows 2>&1
        Add-Line "Random blows over seeds $($seeds -join ', '), blow against blow with how sure each difference is (random_diff.txt):" -Headline
        foreach ($line in $diff | Where-Object { $_ -notmatch "^wrote " }) {
            Add-Line "  $line" -Headline
        }
    }
}

if ($Capture) {
    Add-Line "" -Headline
    $baseCaptures = Test-SourceHas "src/bin/realistic_physics/capture.rs" "--capture"
    if (-not $baseCaptures) {
        Add-Line "Capture: $short has no capture mode; only the working tree can be captured" -Headline
    } else {
        $captureDir = Join-Path $Out "captures"
        & "$PSScriptRoot\capture.ps1" -Scenario $Capture -Name "base-$Capture" -Out $captureDir -Exe (Get-CommitApp $sha "$Ref ($short)") | Out-Null
        & "$PSScriptRoot\capture.ps1" -Scenario $Capture -Name "current-$Capture" -Out $captureDir -NoBuild | Out-Null
        $images = @("base-$Capture-1280x720-normal", "current-$Capture-1280x720-normal", "base-$Capture-1280x720-anatomy", "current-$Capture-1280x720-anatomy") |
            ForEach-Object { Join-Path $captureDir "$_.png" }
        $sheet = Join-Path $Out "$Capture-base-vs-current.png"
        Invoke-Checked -Label "Contact sheet" -Command { & (Join-Path $repoRoot "target\release\contact_sheet.exe") $sheet --height 480 --columns 2 @images }
        Add-Line "Capture: $sheet (left: $short, right: working tree)" -Headline
    }
}

$reportPath = Join-Path $Out "report.txt"
$report | Set-Content -LiteralPath $reportPath
Write-Host ""
$console | ForEach-Object { Write-Host $_ }
Write-Host ""
Write-Host "Full report: $reportPath"
