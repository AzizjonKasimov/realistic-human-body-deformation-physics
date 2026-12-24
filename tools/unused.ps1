<#
.SYNOPSIS
Lists the code nothing uses any more: in the engine and, with -Fight, in the
Fight game.

.DESCRIPTION
Rust names unused code only inside one crate, and takes everything a library
makes public as used. So when the last program that used a part of the engine
goes, that part stays without a word. This lays the library, its programs
(src\bin), and the game out as one program in target\unused, where nothing is
public to anyone, and has the compiler name what that program never reaches:
functions, types, fields, and constants. It plays nothing and changes no file
of either checkout.

It lists, each with its file and line (output\unused\report.txt too):
  - what nothing uses, not even a test: it can go;
  - what only tests use: a test's own helpers belong there, but a test may
    also be all that keeps an old part of the engine alive;
  - what this PC's programs do not use and the web pages do, or that the
    pages' build leaves out: look before removing it;
  - the engine's settings (Materials) that no code reads, which the compiler
    takes as used, since each can be set by its name (src\simulation\tuning.rs).

It sees Rust alone. What the Python and PowerShell tools call is found by
their own means (for Python: uvx vulture tools\motion).

.PARAMETER Fight
The game's checkout, whose code counts as using the engine and is searched
too. Without it, what only the game uses is listed as unused.

.EXAMPLE
.\tools\unused.ps1 -Fight E:\PersonalProjects\realistic_physics_fight
#>
param(
    [string]$Fight = ""
)

. "$PSScriptRoot\common.ps1"

$repoRoot = Get-RepoRoot
$cargo = Get-CargoPath
$tree = Join-Path $repoRoot "target\unused\tree"
$out = Join-Path $repoRoot "output\unused"
New-Item -ItemType Directory -Force $out | Out-Null

# The programs that also run on the web, whose build leaves out what only this
# PC's tools use.
$webPrograms = @("realistic_physics")

# Copies the files git knows of in $Paths, changes and new files included, from
# the checkout $From to $To. A file as it was is left alone, so that cargo
# builds only what changed since the last time.
function Copy-Sources([string]$From, [string]$To, [string[]]$Paths, [scriptblock]$Change) {
    $files = @(& git -C $From -c core.quotepath=off ls-files --cached --others --exclude-standard -- @Paths |
            Select-Object -Unique | Where-Object { Test-Path -LiteralPath (Join-Path $From $_) -PathType Leaf })
    if ($LASTEXITCODE -ne 0 -or -not $files) {
        throw "git ls-files found nothing to copy in $From"
    }
    $kept = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($file in $files) {
        $source = Join-Path $From $file
        $target = [IO.Path]::GetFullPath((Join-Path $To $file))
        $null = $kept.Add($target)
        $null = New-Item -ItemType Directory -Force (Split-Path -Parent $target)
        if ($file -like "*.rs") {
            $text = & $Change $file ([IO.File]::ReadAllText($source))
            if (-not (Test-Path -LiteralPath $target) -or [IO.File]::ReadAllText($target) -cne $text) {
                [IO.File]::WriteAllText($target, $text)
            }
        } elseif (-not (Test-Path -LiteralPath $target) -or
            (Get-FileHash -LiteralPath $source).Hash -ne (Get-FileHash -LiteralPath $target).Hash) {
            Copy-Item -LiteralPath $source -Destination $target
        }
    }
    # A file that has gone since the last time goes here too.
    foreach ($path in $Paths) {
        $folder = Join-Path $To $path
        if (Test-Path -LiteralPath $folder -PathType Container) {
            Get-ChildItem -LiteralPath $folder -Recurse -File |
                Where-Object { -not $kept.Contains($_.FullName) } | Remove-Item
        }
    }
}

# Each program becomes a module, `program_<name>`, so what it calls `crate` is
# that module; and code marked as allowed to be unused is asked about as well.
$heard = '#!?\[(?:cfg_attr\((?:[^()\]]|\([^()]*\))*,\s*)?allow\(dead_code\)\)?\]'
function ConvertTo-Module([string]$Text, [string]$Module) {
    $Text = $Text -replace $heard, ""
    if ($Module) {
        $Text = $Text -creplace '\bcrate::', "crate::${Module}::"
        $Text = $Text -creplace '(?m)^fn main\(', "pub fn main("
    }
    return $Text
}

$manifest = [IO.File]::ReadAllText((Join-Path $repoRoot "Cargo.toml"))
$programs = [System.Collections.Generic.List[object]]::new()
foreach ($entry in Get-ChildItem (Join-Path $repoRoot "src\bin")) {
    $file = if ($entry.PSIsContainer) { "$($entry.Name)/main.rs" } else { $entry.Name }
    $programs.Add(@{ Name = $entry.BaseName; Path = "bin/$file" })
}

Copy-Sources $repoRoot $tree @("src", "tests", "vendor", "Cargo.lock", "CHANGELOG.md") {
    param($file, $text)
    $module = if ($file -match '^src/bin/([^/.]+)') { "program_$($Matches[1])" } else { "" }
    ConvertTo-Module $text $module
}
if ($Fight) {
    $Fight = (Resolve-Path $Fight).Path
    Copy-Sources $Fight (Join-Path $tree "fight") @("src", "CHANGELOG.md") {
        param($file, $text)
        ConvertTo-Module $text "program_fight"
    }
    $programs.Add(@{ Name = "fight"; Path = "../fight/src/main.rs" })
    $webPrograms += "fight"
}

# The library's own root, and after it every program and every test file. What
# the root makes public would count as used even in a program, so here it is
# only the crate's own.
$root = [System.Text.StringBuilder]::new()
$library = ConvertTo-Module ([IO.File]::ReadAllText((Join-Path $repoRoot "src\lib.rs"))) ""
$library = $library -creplace '(?m)^pub (?=mod |use )', "pub(crate) "
$null = $root.AppendLine($library.TrimEnd())
$null = $root.AppendLine("extern crate self as realistic_physics;")
foreach ($program in $programs) {
    if ($webPrograms -notcontains $program.Name) {
        $null = $root.AppendLine("#[cfg(not(target_arch = `"wasm32`"))]")
    }
    $null = $root.AppendLine("#[path = `"$($program.Path)`"] mod program_$($program.Name);")
}
foreach ($test in Get-ChildItem (Join-Path $repoRoot "tests") -Filter *.rs) {
    $null = $root.AppendLine("#[cfg(test)] #[path = `"../tests/$($test.Name)`"] mod $($test.BaseName);")
}
$null = $root.AppendLine("fn main() {")
foreach ($program in $programs) {
    if ($webPrograms -notcontains $program.Name) {
        $null = $root.AppendLine("    #[cfg(not(target_arch = `"wasm32`"))]")
    }
    $null = $root.AppendLine("    { let _ = program_$($program.Name)::main(); }")
}
$null = $root.AppendLine("}")
$rootFile = Join-Path $tree "src\everything.rs"
if (-not (Test-Path -LiteralPath $rootFile) -or [IO.File]::ReadAllText($rootFile) -cne $root.ToString()) {
    [IO.File]::WriteAllText($rootFile, $root.ToString())
}

# The engine's own manifest, its library and programs replaced by that one
# program, in a workspace of its own.
$sections = [regex]::Split($manifest, '(?m)^(?=\[)')
$one = ($sections | Where-Object { $_ -notmatch '^\[lib\]|^\[\[bin\]\]' }) -join ""
$one += "`n[[bin]]`nname = `"everything`"`npath = `"src/everything.rs`"`n`n[workspace]`n"
$one = $one -replace '(?m)^edition = ', "autolib = false`nautobins = false`nautotests = false`nedition = "
[IO.File]::WriteAllText((Join-Path $tree "Cargo.toml"), $one)

# What the compiler finds unused in one build: file, line, what it says, and
# the line itself.
$check = {
    param($cargo, $tree, $target, $arguments)
    $ErrorActionPreference = "Continue"
    # What a test of the app's windows asks cargo for.
    $env:CARGO_BIN_EXE_realistic_physics = "realistic_physics.exe"
    $lines = & $cargo check --manifest-path (Join-Path $tree "Cargo.toml") --target-dir $target --message-format=json @arguments 2>&1
    $failed = $LASTEXITCODE -ne 0
    $found = [System.Collections.Generic.List[object]]::new()
    $errors = [System.Collections.Generic.List[string]]::new()
    foreach ($line in $lines) {
        $text = "$line"
        if (-not $text.StartsWith("{")) {
            if ($failed) { $errors.Add($text) }
            continue
        }
        $message = ($text | ConvertFrom-Json)
        if ($message.reason -ne "compiler-message") { continue }
        $message = $message.message
        if ($message.level -eq "error") { $errors.Add($message.rendered) }
        if ($message.code.code -ne "dead_code") { continue }
        foreach ($span in $message.spans | Where-Object { $_.is_primary }) {
            $name = $span.text[0].text.Substring($span.column_start - 1, [Math]::Max(1, $span.column_end - $span.column_start))
            $found.Add([pscustomobject]@{
                    File = ($span.file_name -replace '\\', '/')
                    Line = $span.line_start
                    Name = $name
                    Says = $message.message
                })
        }
    }
    return @{ Failed = $failed; Found = $found; Errors = $errors }
}
$builds = [ordered]@{
    pc    = @("--bins")
    tests = @("--tests")
    web   = @("--bins", "--target", "wasm32-unknown-unknown")
}
$jobs = [ordered]@{}
foreach ($name in $builds.Keys) {
    # Each in a folder of its own, so that they run at once.
    $target = Join-Path $repoRoot "target\unused\$name"
    $jobs[$name] = Start-ThreadJob -ScriptBlock $check -ArgumentList $cargo, $tree, $target, $builds[$name]
}
$results = @{}
foreach ($name in $jobs.Keys) {
    $results[$name] = Receive-Job $jobs[$name] -Wait -AutoRemoveJob
    if ($results[$name].Failed) {
        $results[$name].Errors | Select-Object -First 40 | ForEach-Object { Write-Host $_ }
        throw "The one program did not build ($name)."
    }
}

function Get-Place($Item) {
    $file = $Item.File -replace '^src/everything\.rs$', "src/lib.rs"
    return "$($file):$($Item.Line) $($Item.Name)"
}
$unusedByTests = [System.Collections.Generic.HashSet[string]]::new([string[]]@($results.tests.Found | ForEach-Object { Get-Place $_ }))
$unusedOnWeb = [System.Collections.Generic.HashSet[string]]::new([string[]]@($results.web.Found | ForEach-Object { Get-Place $_ }))
$groups = [ordered]@{
    "Nothing uses"                                                                   = [System.Collections.Generic.List[string]]::new()
    "Only tests use"                                                                 = [System.Collections.Generic.List[string]]::new()
    "This PC's programs do not use, but the web pages may (look before removing)" = [System.Collections.Generic.List[string]]::new()
}
$names = @($groups.Keys)
foreach ($item in $results.pc.Found | Sort-Object File, Line) {
    $place = Get-Place $item
    $group = if (-not $unusedOnWeb.Contains($place)) { $names[2] } elseif ($unusedByTests.Contains($place)) { $names[0] } else { $names[1] }
    $groups[$group].Add($place)
}

# The settings no code reads: those whose name follows no dot in any code but
# the list they are set by, or only where it is given a value, as a test does.
$read = [System.Collections.Generic.HashSet[string]]::new()
$sources = @(Join-Path $repoRoot "src") + @(if ($Fight) { Join-Path $Fight "src" })
foreach ($file in Get-ChildItem $sources -Recurse -Filter *.rs | Where-Object Name -ne "tuning.rs") {
    $code = [IO.File]::ReadAllText($file.FullName) -replace '(?m)^\s*//.*$', ""
    foreach ($match in [regex]::Matches($code, '\.\s*([a-z][a-z0-9_]*)\b(?!\s*=[^=])')) {
        $null = $read.Add($match.Groups[1].Value)
    }
}
$materials = [regex]::Match([IO.File]::ReadAllText((Join-Path $repoRoot "src\simulation.rs")), '(?ms)^pub struct Materials \{(.*?)^\}').Groups[1].Value
$settings = "Settings no code reads"
$groups[$settings] = [System.Collections.Generic.List[string]]::new()
foreach ($match in [regex]::Matches($materials, '(?m)^    pub (\w+):')) {
    if (-not $read.Contains($match.Groups[1].Value)) {
        $groups[$settings].Add($match.Groups[1].Value)
    }
}

$report = [System.Collections.Generic.List[string]]::new()
foreach ($name in $groups.Keys) {
    $report.Add("${name}: $($groups[$name].Count)")
    $groups[$name] | ForEach-Object { $report.Add("  $_") }
}
if (-not $Fight) {
    $report.Add("The game was left out (-Fight), so what only the game uses is listed too.")
}
$report | Set-Content (Join-Path $out "report.txt")
$report | Write-Output
