<#
.SYNOPSIS
Times the simulation against a commit: plays the app's self-test (every tuned
scenario at fixed steps) with the working tree's release build and with the
commit's, taking turns, and compares their step times and injuries.

.DESCRIPTION
The commit is built in the cached worktree under the main checkout's
target\compare that compare.ps1 also uses, with that commit's own Cargo.toml
and so its own release profile, and its app is kept in
target\compare\apps\<commit> there, for every worktree. The two
builds take turns for -Runs rounds, so a change in the machine's load hits both
alike. The report gives each build's best and median average step and slowest
step, and the speedup on the best of each, and checks that every scenario's
injuries are the same in every run of both, as they must be when a change only
makes the simulation faster. It goes to output\bench\report.txt.

The self-tests play off the screen (src\window.rs); only an app from before
2026-12-20 shows its window, for a few seconds a run. Other heavy work on the
machine, such as builds, shows up as noise: compare best runs, and add
runs when the two sides are close.

With -SideFights N it times the side-view fighters instead, as the Fight page
and the movement AI's training play them: each run plays -OneThread fights on
one thread (strike_scenarios --side-fights --phases), timed by the processor
time the run used as well as by the clock, and N fights on all cores, as the
long checks and the training run them, timed by the clock. A one-thread run's
processor time leaves out the time it waited while other work had the
processors, so it holds up on a busy machine better than its wall time. The
all-cores fights of every run of both builds must come out the same, to the
last digit of side_fights.csv, as they must when a change only makes the
simulation faster; the report says where they do not. -Set NAME=VALUE plays
both builds with a setting changed: reuse_soft_work=true as the game and the
training play.

With -AtOnce N both builds' self-tests play at the same moment, N of each,
instead of taking turns: whatever else the machine does hits both alike at
every moment, and the rounds take half the time or less. Each test is one
thread, so give 2N cores that are free; -Seconds S starts no new round after
that long, once two are played. GitHub's computers time a change so
(.github/workflows/cloud-check.yml, merge_check.ps1 -Cloud).

.EXAMPLE
.\tools\bench.ps1 -Ref main
The working tree against main, five runs each.

.EXAMPLE
.\tools\bench.ps1 -BaseExe C:\builds\before.exe -Exe C:\builds\after.exe -Runs 9
Two prebuilt apps, without building anything.

.EXAMPLE
.\tools\bench.ps1 -Ref main -AtOnce 2 -Runs 3
Six runs of each build, two and two at the same moment.

.EXAMPLE
.\tools\bench.ps1 -Ref main -SideFights 16 -Set reuse_soft_work=true -Runs 3
The side-view fighters as the game plays them: two fights on one thread and
16 on all cores a run, three runs each.
#>
param(
    [string]$Ref = "HEAD",
    [int]$Runs = 5,
    [string]$BaseExe = "",
    [string]$Exe = "",
    # What the report calls the two prebuilt apps, instead of their paths.
    [string]$BaseName = "",
    [string]$ExeName = "",
    [int]$AtOnce = 0,
    [int]$Seconds = 0,
    [string]$Out = "",
    [int]$SideFights = 0,
    [int]$OneThread = 2,
    [int]$Seed = 1,
    [string[]]$Set = @()
)

. "$PSScriptRoot\common.ps1"

$repoRoot = Get-RepoRoot
if (-not $Out) {
    $Out = Join-Path $repoRoot "output/bench"
}
New-Item -ItemType Directory -Force $Out | Out-Null

# A prebuilt app is named by its path, relative to the repository when inside it.
function Get-ExeLabel([string]$Path) {
    $full = (Resolve-Path -LiteralPath $Path).Path
    if ($full.StartsWith($repoRoot, [StringComparison]::OrdinalIgnoreCase)) {
        return $full.Substring($repoRoot.Length).TrimStart([char]'\', [char]'/')
    }
    return $full
}

function Get-Median([double[]]$Values) {
    $sorted = @($Values | Sort-Object)
    $middle = [int][Math]::Floor($sorted.Count / 2)
    if ($sorted.Count % 2) {
        return $sorted[$middle]
    }
    return ($sorted[$middle - 1] + $sorted[$middle]) / 2
}

# "best / median" of $Values, with $Format.
function Format-BestMedian([double[]]$Values, [string]$Format) {
    $best = ($Values | Measure-Object -Minimum).Minimum
    return ("{0:$Format} / {1:$Format}" -f $best, (Get-Median $Values))
}

# Runs $Path with $Arguments to its end and returns what it printed, how long
# it took by the clock, and the processor time it used.
function Invoke-Measured([string]$Path, [string[]]$Arguments) {
    $info = [System.Diagnostics.ProcessStartInfo]::new($Path)
    foreach ($argument in $Arguments) {
        $info.ArgumentList.Add($argument)
    }
    $info.UseShellExecute = $false
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    $process = [System.Diagnostics.Process]::Start($info)
    $errors = $process.StandardError.ReadToEndAsync()
    $output = $process.StandardOutput.ReadToEnd()
    $process.WaitForExit()
    $clock.Stop()
    if ($process.ExitCode -ne 0) {
        throw "$Path $($Arguments -join ' ') failed with exit code $($process.ExitCode): $($errors.Result)"
    }
    return [pscustomobject]@{
        Output = $output
        Seconds = $clock.Elapsed.TotalSeconds
        CpuSeconds = $process.TotalProcessorTime.TotalSeconds
    }
}

# Times the side-view fighters with both builds' strike_scenarios, taking
# turns, and checks that their fights come out the same (-SideFights).
function Invoke-SideFightBench {
    $sha = Resolve-Commit $Ref
    $baseLabel = "$Ref ($($sha.Substring(0, 10)))"
    $baseTool = Get-CommitBinary $sha $baseLabel "strike_scenarios"
    Invoke-Cargo -Arguments @("build", "--release", "--bin", "strike_scenarios") -Label "Build working tree strike_scenarios (Release)"
    $sides = @(
        [pscustomobject]@{ Label = $baseLabel; Name = "base"; Tool = $baseTool },
        [pscustomobject]@{ Label = "working tree"; Name = "tree"; Tool = (Join-Path $repoRoot "target\release\strike_scenarios.exe") }
    )
    foreach ($side in $sides) {
        $side | Add-Member One ([System.Collections.Generic.List[object]]::new())
        $side | Add-Member All ([System.Collections.Generic.List[object]]::new())
    }
    $settings = @($Set | ForEach-Object { "--set"; $_ })
    $threads = [Environment]::ProcessorCount
    $last = $Seed + $SideFights - 1
    Write-Host ""
    Write-Host "==> Side-view fights, $Runs runs each, taking turns"
    for ($run = 1; $run -le $Runs; $run++) {
        foreach ($side in $sides) {
            $dir = Join-Path $Out "$($side.Name)-$run"
            New-Item -ItemType Directory -Force $dir | Out-Null
            if ($OneThread -gt 0) {
                $arguments = @((Join-Path $dir "one.csv"), "--side-fights", "$OneThread", "--seed", "$Seed", "--phases") + $settings
                $result = Invoke-Measured $side.Tool $arguments
                $match = [regex]::Match($result.Output, '(\d+) steps of .*?: ([\d.]+) ms a step on average')
                if (-not $match.Success) {
                    throw "$($side.Label) printed no step time: $($result.Output)"
                }
                $steps = [double]$match.Groups[1].Value
                $one = [pscustomobject]@{ CpuMs = 1000.0 * $result.CpuSeconds / $steps; WallMs = [double]$match.Groups[2].Value }
                $side.One.Add($one)
                Write-Host ("  run {0}/{1}  {2,-30} one thread: {3,7:N3} ms a step of processor time, {4,7:N3} by the clock" -f $run, $Runs, $side.Label, $one.CpuMs, $one.WallMs)
            }
            $arguments = @((Join-Path $dir "all.csv"), "--side-fights", "$SideFights", "--seed", "$Seed") + $settings
            $result = Invoke-Measured $side.Tool $arguments
            $fights = [IO.File]::ReadAllText((Join-Path $dir "side_fights.csv"))
            $side.All.Add([pscustomobject]@{ Seconds = $result.Seconds; CpuSeconds = $result.CpuSeconds; Fights = $fights })
            Write-Host ("  run {0}/{1}  {2,-30} all cores:  {3,7:N1} s by the clock, {4,7:N1} s of processor time" -f $run, $Runs, $side.Label, $result.Seconds, $result.CpuSeconds)
        }
    }

    $report = [System.Collections.Generic.List[string]]::new()
    $setting = if ($Set.Count) { "settings $($Set -join ', ')" } else { "default settings" }
    $report.Add("Side-view fights, seeds $Seed to $last, $setting, $Runs runs each, taking turns")
    $best = @{}
    if ($OneThread -gt 0) {
        $report.Add("")
        $report.Add(("  One thread, {0} fights a run          {1,24} {2,24}" -f $OneThread, "processor ms a step", "clock ms a step"))
        $report.Add(("  {0,-36} {1,24} {2,24}" -f "", "best / median", "best / median"))
        foreach ($side in $sides) {
            $cpu = [double[]]@($side.One | ForEach-Object { $_.CpuMs })
            $wall = [double[]]@($side.One | ForEach-Object { $_.WallMs })
            $best["one $($side.Name)"] = ($cpu | Measure-Object -Minimum).Minimum
            $report.Add(("  {0,-36} {1,24} {2,24}" -f $side.Label, (Format-BestMedian $cpu "N3"), (Format-BestMedian $wall "N3")))
        }
    }
    $report.Add("")
    $report.Add(("  All cores ({0} threads), {1} fights a run {2,16} {3,24}" -f $threads, $SideFights, "clock s", "processor s"))
    $report.Add(("  {0,-36} {1,24} {2,24}" -f "", "best / median", "best / median"))
    foreach ($side in $sides) {
        $wall = [double[]]@($side.All | ForEach-Object { $_.Seconds })
        $cpu = [double[]]@($side.All | ForEach-Object { $_.CpuSeconds })
        $best["all $($side.Name)"] = ($wall | Measure-Object -Minimum).Minimum
        $report.Add(("  {0,-36} {1,24} {2,24}" -f $side.Label, (Format-BestMedian $wall "N1"), (Format-BestMedian $cpu "N1")))
    }
    $report.Add("")
    $speedups = @()
    if ($OneThread -gt 0) {
        $speedups += ("{0:N2}x on one thread (best processor time a step)" -f ($best["one base"] / $best["one tree"]))
    }
    $speedups += ("{0:N2}x on all cores (best time by the clock)" -f ($best["all base"] / $best["all tree"]))
    $report.Add("Speedup: $($speedups -join ', ')")

    $reference = $sides[0].All[0].Fights
    $differing = [System.Collections.Generic.List[string]]::new()
    foreach ($side in $sides) {
        for ($run = 0; $run -lt $side.All.Count; $run++) {
            if ($side.All[$run].Fights -cne $reference) {
                $differing.Add("$($side.Label) run $($run + 1) ($(Join-Path $Out "$($side.Name)-$($run + 1)\side_fights.csv"))")
            }
        }
    }
    if ($differing.Count -eq 0) {
        $report.Add("Fights: the same in every run of both builds (side_fights.csv)")
    } else {
        $report.Add("Fights differ from $($sides[0].Label)'s first run in: $($differing -join '; ')")
    }
    $reportPath = Join-Path $Out "report.txt"
    $report | Set-Content -LiteralPath $reportPath
    Write-Host ""
    $report | ForEach-Object { Write-Host $_ }
    Write-Host ""
    Write-Host "Report: $reportPath"
    if ($differing.Count) {
        exit 1
    }
}

if ($SideFights -gt 0) {
    if ($BaseExe -or $Exe) {
        throw "-SideFights builds strike_scenarios for both sides; leave out -BaseExe and -Exe"
    }
    Invoke-SideFightBench
    return
}

if ($BaseExe) {
    $BaseExe = (Resolve-Path -LiteralPath $BaseExe).Path
    $baseLabel = if ($BaseName) { $BaseName } else { Get-ExeLabel $BaseExe }
} else {
    $sha = Resolve-Commit $Ref
    $baseLabel = "$Ref ($($sha.Substring(0, 10)))"
    $BaseExe = Get-CommitApp $sha $baseLabel
}
if ($Exe) {
    $Exe = (Resolve-Path -LiteralPath $Exe).Path
    $label = if ($ExeName) { $ExeName } else { Get-ExeLabel $Exe }
} else {
    $label = "working tree"
    Invoke-Cargo -Arguments @("build", "--release", "--bin", "realistic_physics") -Label "Build working tree app (Release)"
    $Exe = Join-Path $repoRoot "target\release\realistic_physics.exe"
}

# The self-tests of the apps $Paths, all played at the same moment, each its
# own process: their reports, in order.
function Invoke-SelfTests([string[]]$Paths) {
    $running = foreach ($path in $Paths) {
        $info = [System.Diagnostics.ProcessStartInfo]::new($path)
        $info.ArgumentList.Add("--selftest")
        $info.UseShellExecute = $false
        $info.RedirectStandardOutput = $true
        $info.RedirectStandardError = $true
        $process = [System.Diagnostics.Process]::Start($info)
        [pscustomobject]@{
            Path = $path; Process = $process
            Output = $process.StandardOutput.ReadToEndAsync(); Errors = $process.StandardError.ReadToEndAsync()
        }
    }
    foreach ($test in $running) {
        $test.Process.WaitForExit()
        if ($test.Process.ExitCode -ne 0) {
            throw "$($test.Path) --selftest failed with exit code $($test.Process.ExitCode): $($test.Errors.Result)"
        }
        $json = $test.Output.Result -split "`n" | Where-Object { $_ -like "{*" } | Select-Object -Last 1
        if (-not $json) {
            throw "$($test.Path) --selftest printed no report"
        }
        $json | ConvertFrom-Json
    }
}

# One line per scenario with everything the self-test reports about it.
function Get-Injuries($Report) {
    foreach ($s in $Report.scenarios) {
        "{0}: in band {1}, bones {2}, ribs {3}, skin {4}, muscle {5}, bruises {6}, fluid {7}, blood loss {8}, tool turn {9}, fastest tissue {10}" -f `
            $s.name, $s.in_band, $s.bones, $s.ribs, $s.skin, $s.muscle, $s.bruises, $s.fluid, $s.blood_loss, $s.max_tool_turn, $s.fastest_tissue
    }
}

$sides = @(
    [pscustomobject]@{ Label = $baseLabel; Exe = $BaseExe; Runs = [System.Collections.Generic.List[object]]::new() },
    [pscustomobject]@{ Label = $label; Exe = $Exe; Runs = [System.Collections.Generic.List[object]]::new() }
)
# Each round's tests that play at the same moment: one side after the other,
# or with -AtOnce so many of both together.
$together = [System.Collections.Generic.List[object[]]]::new()
if ($AtOnce -gt 0) {
    $together.Add(@(1..$AtOnce | ForEach-Object { $sides }))
} else {
    $sides | ForEach-Object { $together.Add(@($_)) }
}
$way = if ($AtOnce -gt 0) { "$AtOnce of each at the same moment" } else { "taking turns" }
Write-Host ""
Write-Host "==> Self-test, $Runs rounds, $way"
$clock = [System.Diagnostics.Stopwatch]::StartNew()
for ($run = 1; $run -le $Runs; $run++) {
    if ($Seconds -gt 0 -and $run -gt 2 -and $clock.Elapsed.TotalSeconds -gt $Seconds) {
        Write-Host "  $Seconds s are over: no more rounds"
        break
    }
    foreach ($group in $together) {
        $results = @(Invoke-SelfTests @($group | ForEach-Object { $_.Exe }))
        for ($at = 0; $at -lt $group.Count; $at++) {
            $side, $result = $group[$at], $results[$at]
            $side.Runs.Add($result)
            Write-Host ("  round {0}/{1}  {2,-44} average {3,6:N3} ms, slowest {4,6:N3} ms" -f $run, $Runs, $side.Label, $result.avg_step_ms, $result.max_step_ms)
        }
    }
}
$played = $sides[0].Runs.Count

$report = [System.Collections.Generic.List[string]]::new()
$first = $sides[0].Runs[0]
$report.Add("Self-test of $(@($first.scenarios).Count) scenarios, $($first.steps) steps, $played runs each, $way")
$report.Add("")
$report.Add(("  {0,-44} {1,22} {2,22}" -f "", "average step, ms", "slowest step, ms"))
$report.Add(("  {0,-44} {1,22} {2,22}" -f "", "best / median", "best / median"))
$best = @{}
foreach ($side in $sides) {
    $averages = [double[]]@($side.Runs | ForEach-Object { $_.avg_step_ms })
    $slowest = [double[]]@($side.Runs | ForEach-Object { $_.max_step_ms })
    $best[$side.Label] = @(($averages | Measure-Object -Minimum).Minimum, ($slowest | Measure-Object -Minimum).Minimum)
    $report.Add(("  {0,-44} {1,22} {2,22}" -f $side.Label,
            ("{0:N3} / {1:N3}" -f $best[$side.Label][0], (Get-Median $averages)),
            ("{0:N3} / {1:N3}" -f $best[$side.Label][1], (Get-Median $slowest))))
}
$before = $best[$sides[0].Label]
$after = $best[$sides[1].Label]
$report.Add("")
$report.Add(("Speedup: {0:N2}x on the best average step, {1:N2}x on the best slowest step" -f ($before[0] / $after[0]), ($before[1] / $after[1])))

$reference = @(Get-Injuries $first)
$differences = [System.Collections.Generic.List[string]]::new()
foreach ($side in $sides) {
    for ($run = 0; $run -lt $side.Runs.Count; $run++) {
        $lines = @(Get-Injuries $side.Runs[$run])
        for ($index = 0; $index -lt [Math]::Max($lines.Count, $reference.Count); $index++) {
            if ($lines[$index] -ne $reference[$index]) {
                $differences.Add("  $($side.Label), run $($run + 1): $($lines[$index])")
                $differences.Add("    instead of $($reference[$index])")
            }
        }
    }
}
if ($differences.Count -eq 0) {
    $report.Add("Injuries: the same in every scenario of every run")
} else {
    $report.Add("Injuries differ from the first run of $($sides[0].Label):")
    $report.AddRange($differences)
}
$failed = @($sides | ForEach-Object { $_.Runs } | Where-Object { -not $_.passed }).Count
if ($failed) {
    $report.Add("Self-test failed (scenarios out of band) in $failed runs")
}

$reportPath = Join-Path $Out "report.txt"
$report | Set-Content -LiteralPath $reportPath
Write-Host ""
$report | ForEach-Object { Write-Host $_ }
Write-Host ""
Write-Host "Report: $reportPath"
