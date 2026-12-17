# The long sets of a merge check played on GitHub's runners, for
# merge_check.ps1 -Cloud (README, "Checks On GitHub's Computers"). Dot-sourced
# by merge_check.ps1, after common.ps1.
#
# The sets the round's steps would play (compare.ps1's scenarios, sweep,
# random fights, side-view fights, and random blows on both sides; the
# moved-body tests; the AI-mode fights on both sides; the game's bouts on both
# sides), less those kept already (Get-Results), become the jobs of one run of
# .github/workflows/cloud-check.yml, each on a runner of its own: the
# moved-body tests in four parts of the scenarios (strike_scenarios --moved
# --part K/4), and each mode's bouts in three, a level of the opponent each
# (the game's RP_LEVEL). While they play, the laptop runs the round's other
# steps; then their uploads are downloaded, the parts joined, and each set kept
# by the code that played it, as if the laptop had played it (the runners
# play the engine bit for bit as the laptop does). The round's steps then find
# every set kept. A set the runners could not play is left to its step, which
# plays it on the laptop as before.

$CloudRepo = "AzizjonKasimov/realistic-human-body-deformation-physics"
$CloudWorkflow = "cloud-check.yml"
$CloudMovedParts = 4
$CloudLevels = @("easy", "normal", "hard")
# The bouts as the release rule plays them, as fight_check.ps1 does by default.
$CloudBouts = 3
$CloudRound = 60

# Whether the gh command is here and signed in to GitHub.
function Test-CloudReady {
    if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
        return "the gh command is not installed (winget install GitHub.cli)"
    }
    & gh auth status *> $null
    if ($LASTEXITCODE -ne 0) {
        return "gh is not signed in to GitHub (gh auth login)"
    }
    return ""
}

# Whether commit $Sha of the checkout $Root is on its GitHub repository, in a
# branch or a tag there, so that a runner can check it out.
function Test-OnGitHub([string]$Root, [string]$Sha) {
    & git -C $Root fetch -q --tags origin 2>$null
    if (@(& git -C $Root branch -r --contains $Sha 2>$null)) {
        return $true
    }
    $tags = @(& git -C $Root tag --contains $Sha 2>$null)
    foreach ($tag in $tags) {
        if (@(& git -C $Root ls-remote --tags origin "refs/tags/$tag" 2>$null)) {
            return $true
        }
    }
    return $false
}

# The Rust compiler's version number, which the runners build with.
function Get-RustcNumber {
    $version = (Get-RustcVersion) -split "`n" | Where-Object { $_ -like "release: *" } | Select-Object -First 1
    if (-not $version) {
        throw "rustc -vV gave no release line"
    }
    return $version.Substring("release: ".Length).Trim()
}

# A job of the plan, every field there, as the workflow's matrix reads it;
# with what the laptop needs to keep its upload (not sent).
function New-CloudJob([string]$Name, [string]$Key, [string]$Set, [string]$Engine, [string]$Kind, [string]$Arguments = "",
    [string]$Game = "", [string]$Level = "", [string]$Mode = "", [int]$Part = 0, [int]$Parts = 0) {
    [pscustomobject]@{
        Job   = [ordered]@{
            name = $Name; engine = $Engine; game = $Game; kind = $Kind; args = $Arguments; level = $Level; mode = $Mode
            bouts = $(if ($Kind -eq "bouts") { "$CloudBouts" } else { "" }); round = $(if ($Kind -eq "bouts") { "$CloudRound" } else { "" })
        }
        Key   = $Key
        Set   = $Set
        Part  = $Part
        Parts = $Parts
        Level = $Level
        Mode  = $Mode
    }
}

# Whether the code with key $Key kept set $Set.
function Test-Kept([string]$Key, [string]$Set) {
    return [bool]$Key -and (Test-Path -LiteralPath (Join-Path (Get-ResultsCache $Key) "$Set\done.txt"))
}

# The jobs for the sets a side's steps would play that its code has not kept:
# $Side "w" (the working tree) or "r" (the commit), its engine commit and key,
# and the game commit its bouts play ("" for none).
function Get-CloudJobs([string]$Side, [string]$Engine, [string]$Key, [string]$GameSha, [string[]]$Steps) {
    $jobs = [System.Collections.Generic.List[object]]::new()
    $tool = @(& git -C (Get-RepoRoot) show "${Engine}:src/bin/strike_scenarios/main.rs" 2>$null) -join "`n"
    $add = {
        param([string]$Set, [string]$Kind, [string]$Arguments)
        if (-not (Test-Kept $Key $Set)) {
            $jobs.Add((New-CloudJob "$Side-$($Set -replace '\\', '-')" $Key $Set $Engine $Kind $Arguments))
        }
    }
    if ($Steps -contains "compare") {
        & $add "scenarios" "scenarios" ""
        if ($tool.Contains("--sweep")) {
            & $add "sweep" "sweep" "--sweep"
        }
        if ($tool.Contains("--fights")) {
            & $add "fights-$Fights-1-game" "fights" "--fights $Fights --seed 1"
        }
        if ($tool.Contains("--side-fights")) {
            & $add "side-fights-$SideFights-1" "side" "--side-fights $SideFights --seed 1"
        }
        if ($tool.Contains("--random")) {
            foreach ($seed in $Seeds) {
                & $add "random-$Blows\seed-$seed" "blows" "--random $Blows --seed $seed"
            }
        }
    }
    if ($Steps -contains "aifights" -and $tool.Contains("--side-fights")) {
        & $add "side-fights-$SideFights-1-ai" "side" "--side-fights $SideFights --seed 1 --set fighters_by_ai=true"
    }
    if ($Side -eq "w" -and $Steps -contains "moved" -and -not (Test-Kept $Key "moved")) {
        for ($part = 1; $part -le $CloudMovedParts; $part++) {
            $jobs.Add((New-CloudJob "w-moved-$part" $Key "moved" $Engine "moved" "--moved --part $part/$CloudMovedParts" -Part $part -Parts $CloudMovedParts))
        }
    }
    if ($Steps -contains "bouts" -and $GameSha) {
        foreach ($mode in "classic", "ai") {
            $set = "bouts-{0}-{1}x{2}-{3}" -f $GameSha.Substring(0, 10), $CloudBouts, $CloudRound, $mode
            if (-not (Test-Kept $Key $set)) {
                foreach ($level in $CloudLevels) {
                    $jobs.Add((New-CloudJob "$Side-$set-$level" $Key $set $Engine "bouts" -Game $GameSha -Level $level -Mode $mode))
                }
            }
        }
    }
    return , @($jobs)
}

# Starts the run of $Jobs on GitHub, with the workflow as it is on branch
# $WorkflowRef (main, where it must be for GitHub to start it this way); its
# id, run number, and jobs.
function Start-CloudRun($Jobs, [string]$WorkflowRef = "main") {
    $id = "{0}-{1}" -f (Get-Date -Format "yyyyMMdd-HHmmss"), ([guid]::NewGuid().ToString("N").Substring(0, 6))
    $inputs = [ordered]@{
        id        = $id
        plan      = (ConvertTo-Json -InputObject @($Jobs | ForEach-Object { $_.Job }) -Compress -Depth 4)
        toolchain = Get-RustcNumber
    }
    # The inputs as JSON on its input, so that no quotes are lost on the way.
    $inputs | ConvertTo-Json -Compress | & gh workflow run $CloudWorkflow --repo $CloudRepo --ref $WorkflowRef --json
    if ($LASTEXITCODE -ne 0) {
        throw "gh workflow run $CloudWorkflow failed"
    }
    for ($try = 0; $try -lt 40; $try++) {
        Start-Sleep -Seconds 3
        $runs = @(& gh run list --repo $CloudRepo --workflow $CloudWorkflow --limit 20 --json databaseId,displayTitle | ConvertFrom-Json)
        $run = $runs | Where-Object { $_.displayTitle -eq "Cloud check $id" } | Select-Object -First 1
        if ($run) {
            return [pscustomobject]@{ Id = $id; Run = $run.databaseId; Jobs = $Jobs; Started = Get-Date }
        }
    }
    throw "the run of $CloudWorkflow named Cloud check $id did not appear on GitHub"
}

# Waits for the run to end; its jobs, each with its conclusion.
function Wait-CloudRun($Run, [int]$Minutes = 60) {
    $until = $Run.Started.AddMinutes($Minutes)
    while ($true) {
        $view = & gh run view $Run.Run --repo $CloudRepo --json status,conclusion,jobs | ConvertFrom-Json
        if ($view.status -eq "completed") {
            return $view
        }
        if ((Get-Date) -gt $until) {
            & gh run cancel $Run.Run --repo $CloudRepo *> $null
            throw "the run on GitHub took over $Minutes minutes; cancelled"
        }
        Start-Sleep -Seconds 20
    }
}

# Keeps $Folder, a set as played, by the code with key $Key, unless kept.
function Save-CloudSet([string]$Key, [string]$Set, [string]$Folder, [string]$Note) {
    "$Note" | Set-Content -LiteralPath (Join-Path $Folder "done.txt")
    Invoke-Locked "results-$Key-$Set" { Save-Results $Folder (Join-Path (Get-ResultsCache $Key) $Set) }
}

# Downloads what the run's jobs uploaded, joins the parts, and keeps each set
# by its code. The moved-body tests' parts are joined by $Scenarios, the
# working tree's scenario tool, whose code played them. Returns the sets kept
# and those the runners did not deliver, as lines.
function Receive-CloudRun($Run, $View, [string]$Scenarios, [string]$Folder) {
    if (Test-Path -LiteralPath $Folder) {
        Remove-Item -LiteralPath $Folder -Recurse -Force
    }
    New-Item -ItemType Directory -Force $Folder | Out-Null
    & gh run download $Run.Run --repo $CloudRepo --dir $Folder 2>&1 | Out-Host
    $note = "played on GitHub's runners (run $($Run.Run), Cloud check $($Run.Id)) on $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
    $ok = @{}
    foreach ($job in $View.jobs) {
        $ok[$job.name] = $job.conclusion -eq "success"
    }
    $lines = @()
    foreach ($group in $Run.Jobs | Group-Object { "$($_.Key)|$($_.Set)" }) {
        $first = $group.Group[0]
        $names = @($group.Group | ForEach-Object { $_.Job.name })
        $missing = @($names | Where-Object { -not $ok[$_] -or -not (Test-Path -LiteralPath (Join-Path $Folder $_)) })
        $side = if ($names[0].StartsWith("w-")) { "the working tree" } else { "the commit" }
        if ($missing) {
            $lines += "not delivered, played here instead: $side's $($first.Set) (jobs $($missing -join ', '))"
            continue
        }
        try {
            $set = Join-Path $Folder "set-$($names[0])"
            if ($first.Set -eq "moved") {
                $parts = @($group.Group | Sort-Object Part | ForEach-Object { Join-Path $Folder $_.Job.name })
                $arguments = @((Join-Path $set "strike_scenarios.csv")) + @($parts | ForEach-Object { "--join-moved", $_ })
                & $Scenarios @arguments | Out-Null
                if ($LASTEXITCODE -ne 0) {
                    throw "strike_scenarios --join-moved exited with $LASTEXITCODE"
                }
            } elseif ($first.Job.kind -eq "bouts") {
                # Each level's printout in turn: fight_check.ps1 reads the
                # bouts and summary of each.
                New-Item -ItemType Directory -Force $set | Out-Null
                $text = foreach ($level in $CloudLevels) {
                    $job = $group.Group | Where-Object { $_.Level -eq $level }
                    $printed = @(Get-Content -LiteralPath (Join-Path $Folder "$($job.Job.name)\bouts.txt"))
                    $others = @($printed | Where-Object { $_ -match "^(easy|normal|hard)\s" -and $_ -notmatch "^$level\s" })
                    if ($others) {
                        throw "the $level part played other levels too: this game's trial takes no RP_LEVEL"
                    }
                    $printed
                }
                $text | Set-Content -LiteralPath (Join-Path $set "$($first.Mode).txt")
            } else {
                Copy-Item -LiteralPath (Join-Path $Folder $names[0]) -Destination $set -Recurse
            }
            Save-CloudSet $first.Key $first.Set $set $note
            $lines += "kept: $side's $($first.Set)"
        } catch {
            $lines += "not kept, played here instead: $side's $($first.Set): $_"
        }
    }
    return $lines
}

# The commit the game's checkout $Root holds with no changes, when that commit
# is on GitHub; else empty, and its bouts are played here.
function Get-CloudGameCommit([string]$Root) {
    $head = "$(& git -C $Root rev-parse HEAD)".Trim()
    if ($head -and (Test-SameFiles $Root $head @(".")) -and (Test-OnGitHub $Root $head)) {
        return $head
    }
    return ""
}

# The game commit whose Fight page engine commit $Sha's site serves (the tag
# its web/fight.version names), from the game's checkout $Root, when it is on
# GitHub; else empty, and its bouts are played here.
function Get-CloudRefGame([string]$Sha, [string]$Root) {
    $tag = "$(@(& git -C (Get-RepoRoot) show "${Sha}:web/fight.version" 2>$null) | Select-Object -First 1)".Trim()
    if (-not $tag) {
        return ""
    }
    $commit = "$(@(& git -C $Root rev-parse --verify --quiet "$tag^{commit}" 2>$null) | Select-Object -First 1)".Trim()
    if ($commit -and (Test-OnGitHub $Root $commit)) {
        return $commit
    }
    return ""
}
