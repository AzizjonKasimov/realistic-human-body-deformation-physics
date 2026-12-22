<#
.SYNOPSIS
Checks formatting and tests, plays the strike scenarios and their offset
sweep, and runs the anatomy and visual damage diagnostics. It first gives
every text file Unix line endings (line_endings.ps1), as a checkout made
before .gitattributes kept them may lack.

.PARAMETER SkipDiagnostics
Skip the anatomy and visual damage diagnostics.

.PARAMETER SkipSweep
Skip replaying each scenario with its swing moved slightly.

.PARAMETER Capture
Also save real app screenshots of the body at rest in a desktop, a small, and
a phone-sized window (output\captures\rest-sheet.png).

.PARAMETER BuildApp
Also rebuild the root realistic_physics.exe.

.PARAMETER StopRunningApp
Close a running realistic_physics.exe that would block -BuildApp.

.PARAMETER SoundCheck
Also check that the root realistic_physics.exe's sound reaches the speakers
(tools\sound_check.ps1; it opens the app for a few seconds). Runs after -BuildApp.

.PARAMETER ThisPC
Only what GitHub's computers cannot check for this PC, when they run the rest
(merge_check.ps1 -Cloud): the line endings and the formatting, the patched
quad-snd's tests on Windows' own sound, and the tests of the app's windows
(tests\window_tests.rs), which build the release programs the comparisons use.

.PARAMETER Diagnostics
Only the strike scenarios and the anatomy and visual damage diagnostics.

.PARAMETER Deep
Also play 2000 random blows, 100 random fights, and the moved-body tests
(strike_scenarios --random, --fights, and --moved), which find what the
tuned scenarios do not try, and six random fights between the side-view
fighters (the test random_fights_leave_the_fighters_whole).
#>
param(
    [switch]$SkipDiagnostics,
    [switch]$SkipSweep,
    [switch]$Capture,
    [switch]$BuildApp,
    [switch]$StopRunningApp,
    [switch]$SoundCheck,
    [switch]$ThisPC,
    [switch]$Diagnostics,
    [switch]$Deep
)

. "$PSScriptRoot\common.ps1"

$repoRoot = Get-RepoRoot
$timings = [System.Collections.Generic.List[string]]::new()
function Measure-Step([string]$Name, [scriptblock]$Step) {
    $watch = [System.Diagnostics.Stopwatch]::StartNew()
    & $Step
    $timings.Add(("{0,-30} {1,6:N1} s" -f $Name, $watch.Elapsed.TotalSeconds))
}

if (-not $Diagnostics) {
    # A checkout made before .gitattributes kept LF still holds CRLF files, which
    # rustfmt.toml's Unix line endings would fail the format check on.
    Measure-Step "Line endings" { & "$PSScriptRoot\line_endings.ps1" }
    Measure-Step "Formatting" { Invoke-Cargo -Arguments @("fmt", "--check") -Label "Check Rust formatting" }
    if (-not $ThisPC) {
        Measure-Step "Tests" { Invoke-Cargo -Arguments @("test") -Label "Run Rust simulation tests" }
    }
    # The patched sound backend is a separate crate, so its mixer tests run on their own.
    Measure-Step "quad-snd tests" { Invoke-Cargo -Arguments @("test", "--manifest-path", "vendor\quad-snd\Cargo.toml", "--target-dir", "target\vendor") -Label "Run the patched quad-snd's tests" }
}
if ($ThisPC) {
    Measure-Step "Window tests" { Invoke-Cargo -Arguments @("test", "--release", "--test", "window_tests") -Label "Run the tests of the app's windows (Release)" }
    Write-Host ""
    Write-Host "This PC's part of the verification complete."
    $timings | ForEach-Object { Write-Host "  $_" }
    return
}
# The scenario and diagnostic binaries run in release: the same results as a
# debug build, several times faster.
Measure-Step "Strike scenarios" { Invoke-Cargo -Arguments @("run", "--release", "--bin", "strike_scenarios", "--", "output\strike_scenarios.csv") -Label "Run Rust strike scenarios" }
if (-not $SkipSweep) {
    Measure-Step "Strike sweep" { Invoke-Cargo -Arguments @("run", "--release", "--bin", "strike_scenarios", "--", "output\strike_scenarios.csv", "--sweep") -Label "Sweep strike scenarios (swing moved slightly)" }
}

if ($Deep) {
    Measure-Step "Random blows" { Invoke-Cargo -Arguments @("run", "--release", "--bin", "strike_scenarios", "--", "output\strike_scenarios.csv", "--random", "2000") -Label "Play 2000 random blows" }
    Measure-Step "Random fights" { Invoke-Cargo -Arguments @("run", "--release", "--bin", "strike_scenarios", "--", "output\strike_scenarios.csv", "--fights", "100") -Label "Play 100 random fights" }
    Measure-Step "Moved-body tests" { Invoke-Cargo -Arguments @("run", "--release", "--bin", "strike_scenarios", "--", "output\strike_scenarios.csv", "--moved") -Label "Replay the sweeps with the body moved" }
    Measure-Step "Random side-on fights" { Invoke-Cargo -Arguments @("test", "--release", "--lib", "random_fights_leave_the_fighters_whole", "--", "--ignored") -Label "Play six random fights between the side-view fighters" }
}

if (-not $SkipDiagnostics) {
    Measure-Step "Anatomy diagnostics" { Invoke-Cargo -Arguments @("run", "--release", "--bin", "anatomy_diagnostics", "--", "output\anatomy_debug.svg") -Label "Run Rust anatomy diagnostics" }
    Measure-Step "Visual damage diagnostics" { Invoke-Cargo -Arguments @("run", "--release", "--bin", "visual_damage_diagnostics", "--", "output\damage_visual_debug.svg") -Label "Run Rust visual damage diagnostics" }
}

if ($Capture) {
    Measure-Step "Captures" { & "$PSScriptRoot\capture.ps1" -Sizes "1280x720,800x600,390x844" }
}

if ($BuildApp) {
    Stop-RunningAppIfRequested -StopRunningApp:$StopRunningApp
    Measure-Step "Build app" { Invoke-Cargo -Arguments @("build", "--release", "--bin", "realistic_physics") -Label "Build Rust app (Release)" }
    Copy-RustAppToRepoRoot
}

if ($SoundCheck) {
    Measure-Step "Sound check" {
        Invoke-Checked -Label "Check the app's sound reaches the speakers" -Command { & pwsh -NoProfile -File "$PSScriptRoot\sound_check.ps1" }
    }
}

Write-Host ""
Write-Host "Verification complete."
$timings | ForEach-Object { Write-Host "  $_" }
Write-Host "Strike tuning report: $repoRoot\output\strike_tuning_report.txt"
if (-not $SkipSweep) {
    Write-Host "Strike sweep report: $repoRoot\output\strike_sweep_report.txt"
}
if ($Deep) {
    Write-Host "Random blows report: $repoRoot\output\random_blows_report.txt"
    Write-Host "Random fights report: $repoRoot\output\random_fights_report.txt"
    Write-Host "Moved-body report: $repoRoot\output\strike_moved_report.txt"
}
if (-not $SkipDiagnostics) {
    Write-Host "Anatomy snapshot: $repoRoot\output\anatomy_debug.svg"
    Write-Host "Damage visual snapshot: $repoRoot\output\damage_visual_debug.svg"
    Write-Host "Damage visual metrics: $repoRoot\output\damage_visual_summary.csv"
}
if ($Capture) {
    Write-Host "Rest captures: $repoRoot\output\captures\rest-sheet.png"
}
if ($BuildApp) {
    Write-Host "App executable: $repoRoot\realistic_physics.exe"
}
