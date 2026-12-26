# The parts of a merge check that GitHub's computers run, for
# merge_check.ps1 -Cloud, cloud_bouts.ps1 and cloud_readout.ps1 (README,
# "Checks On GitHub's Computers"). Dot-sourced after common.ps1.
#
# A round becomes one run of .github/workflows/cloud-check.yml, up to 20 jobs
# at once, each on a computer of its own:
#
#   PREFIX-play-K   a part of every long set the round's steps would play that
#                   its code has not kept (Get-Results): the scenarios, the
#                   sweep, the random fights, side-view fights, and blows, and
#                   the moved-body tests. Each computer plays every Nth run of
#                   each (strike_scenarios --part K/N),
#                   so all take about as long, however many there are; the PC
#                   joins the parts (--join) into what one run of the whole
#                   set writes, to the last byte. PREFIX is w, the working
#                   tree, or r, the commit it is set against.
#   PREFIX-bouts-…  the game's bouts, a level of the opponent each (RP_LEVEL)
#   landings        whether the fist is seen to touch in every punch that
#                   counts (landings_seen.ps1), on the working tree's engine
#   tests           the engine's tests
#   gametests       the game's tests on this engine
#   site            the web build, which the PC plays as a phone as soon as it
#                   is there, then whether the browser plays as the native app
#   bench           the time a step takes against the commit
#
# What was played is kept by the code that played it, as if the PC had played
# it: the computers play the engine bit for bit as the PC does. What GitHub
# does not deliver is run there once more, and then left to its step, which
# runs it on the PC as without -Cloud.

$CloudRepo = "AzizjonKasimov/realistic-human-body-deformation-physics"
$CloudGameRepo = "AzizjonKasimov/realistic-physics-fight"
$CloudWorkflow = "cloud-check.yml"
# Four real cores, as fast as the best of the others, of which many are 1.7
# times slower (2026-12-22: 12 side-view fights in 36 to 37 s on each of four,
# against 35 to 62 s on x64 ones). They come in two speeds, a quarter apart
# (2026-12-26), so two builds are timed on one of them at the same moment.
$CloudComputer = "ubuntu-24.04-arm"
# The browsers come with the x64 ones alone.
$CloudBrowserComputer = "ubuntu-latest"
# As many jobs as the free plan runs at once.
$CloudAtOnce = 20
# About how long a computer should play its part of the sets, in seconds: as
# long as the longest of the other jobs, whose times no split shortens.
$CloudPlaySeconds = 200
$CloudLevels = @("easy", "normal", "hard")
# The bouts as the release rule plays them, as fight_check.ps1 does by default.
$CloudBouts = 3
$CloudRound = 60

# Why GitHub cannot be asked, or nothing when it can.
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
# branch or a tag there, so that a computer there can check it out.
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

# The full SHA of the engine commit $Name, by any name git knows here, which
# GitHub must hold.
function Get-CommitOnGitHub([string]$Name) {
    $root = Get-RepoRoot
    $sha = "$(& git -C $root rev-parse --verify --quiet "$Name^{commit}")".Trim()
    if (-not $sha) {
        throw "git knows no engine commit $Name here"
    }
    if (-not (Test-OnGitHub $root $sha)) {
        throw "the engine's commit $Name ($($sha.Substring(0, 10))) is not on GitHub: push its branch first"
    }
    return $sha
}

# The whole name of the game's commit that $Name, a commit, branch or tag, stands
# for on its GitHub repository: GitHub's checkout finds no commit by a short
# name, and every job of the run would fail at it.
function Get-GameCommitOnGitHub([string]$Name) {
    $sha = "$(& gh api "repos/$CloudGameRepo/commits/$Name" --jq .sha 2>$null)".Trim()
    if ($LASTEXITCODE -ne 0 -or $sha -notmatch "^[0-9a-f]{40}$") {
        throw "the game's repository on GitHub has no commit, branch or tag ${Name}: push its branch first"
    }
    return $sha
}

# The branch whose cloud-check.yml GitHub should run: one that holds the file
# this checkout has, whose jobs these tools plan. Main, unless the checkout
# changes the file.
function Get-CloudRef {
    $root = Get-RepoRoot
    $file = ".github/workflows/$CloudWorkflow"
    & git -C $root fetch -q origin 2>$null
    $mine = "$(& git -C $root hash-object -- $file)".Trim()
    $branches = @("main") + @(& git -C $root branch -r --contains HEAD --format "%(refname:lstrip=3)" 2>$null | Where-Object { $_ -and $_ -notin "main", "HEAD" })
    foreach ($branch in $branches) {
        $there = "$(@(& git -C $root rev-parse --verify --quiet "origin/${branch}:$file" 2>$null) | Select-Object -First 1)".Trim()
        if ($there -eq $mine) {
            return $branch
        }
    }
    throw "this checkout's $file is on no branch on GitHub: commit it and push the branch first"
}

# The Rust compiler's version number, which GitHub builds with.
function Get-RustcNumber {
    $version = (Get-RustcVersion) -split "`n" | Where-Object { $_ -like "release: *" } | Select-Object -First 1
    if (-not $version) {
        throw "rustc -vV gave no release line"
    }
    return $version.Substring("release: ".Length).Trim()
}

# A job of the plan, as the workflow reads it: its name, the kind of work, the
# engine commit it builds, and what else that kind needs ($More).
function New-CloudJob([string]$Name, [string]$Kind, [string]$Engine, [hashtable]$More = @{}) {
    $job = [ordered]@{
        name = $Name
        on = $(if ($Kind -eq "site") { $CloudBrowserComputer } else { $CloudComputer })
        kind = $Kind
        engine = $Engine
    }
    foreach ($field in $More.Keys | Sort-Object) {
        $job[$field] = $More[$field]
    }
    return $job
}

# Whether the code with key $Key kept set $Set.
function Test-Kept([string]$Key, [string]$Set) {
    return [bool]$Key -and (Test-Path -LiteralPath (Join-Path (Get-ResultsCache $Key) "$Set\done.txt"))
}

# The long sets that $Steps would play with the engine of commit $Engine and
# that its code, with key $Key, has not kept, those of the longest runs first,
# each with the scenario tool's options and about how many seconds one
# computer takes over all of it (2026-12-22), by which they are shared out.
# With whether that commit's tool plays a part of a set (it does since v0.26).
function Get-CloudSets([string]$Engine, [string]$Key, [string[]]$Steps) {
    $tool = @(& git -C (Get-RepoRoot) show "${Engine}:src/bin/strike_scenarios/main.rs" 2>$null) -join "`n"
    $sets = [System.Collections.Generic.List[object]]::new()
    $add = {
        param([string]$Set, [string]$Arguments, [double]$Seconds, [string]$Option)
        if ((-not $Option -or $tool.Contains($Option)) -and -not (Test-Kept $Key $Set)) {
            $sets.Add([pscustomobject]@{ Set = $Set; Arguments = $Arguments; Seconds = $Seconds })
        }
    }
    if ($Steps -contains "compare") {
        $ai = Get-AiSetting $Engine
        & $add (Get-SideFightsSet $SideFights 1 $ai) "--side-fights $SideFights --seed 1$(if ($ai) { " --set $ai" })" ($SideFights * 3.4) "--side-fights"
        & $add "scenarios" "" 15 ""
        & $add "sweep" "--sweep" 415 "--sweep"
        $boxer = Get-BoxerOption $Engine
        foreach ($seed in $Seeds) {
            & $add (Get-BlowsSet $Blows $seed $boxer) "--random $Blows --seed $seed$(if ($boxer) { " $boxer" })" ($Blows * 0.1) "--random"
        }
    }
    if ($Steps -contains "moved") {
        & $add "moved" "--moved --quick" 370 "--moved"
    }
    return [pscustomobject]@{ Sets = $sets; Shares = $tool.Contains("--join FOLDER") }
}

# The jobs that play $Side's sets on at most $Most computers. A tool that
# plays no parts, an older commit's, plays each set whole.
function Get-CloudPlays([string]$Side, [string]$Engine, [string]$Key, $Wanted, [int]$Most) {
    $lines = { param($Sets) ($Sets | ForEach-Object { "$($_.Set -replace '\\', '/')`t$($_.Arguments)" }) -join "`n" }
    $jobs = @()
    $sets = @($Wanted.Sets)
    if (-not $sets) {
        return , $jobs
    }
    if (-not $Wanted.Shares) {
        foreach ($set in $sets) {
            $jobs += New-CloudJob "$Side-play-$($set.Set -replace '\\', '-')" "play" $Engine @{ sets = & $lines @($set); part = "" }
        }
        return , $jobs
    }
    $seconds = ($sets | Measure-Object -Property Seconds -Sum).Sum
    $computers = [Math]::Max(1, [Math]::Min($Most, [Math]::Ceiling($seconds / $CloudPlaySeconds)))
    for ($part = 1; $part -le $computers; $part++) {
        # The scenarios are one run after another, for one computer alone.
        $mine = @($sets | Where-Object { $_.Set -ne "scenarios" -or $part -eq 1 })
        if ($mine) {
            $jobs += New-CloudJob "$Side-play-$part" "play" $Engine @{ sets = & $lines $mine; part = "$part/$computers" }
        }
    }
    return , $jobs
}

# The jobs that play $Side's bouts of the game's commit $GameSha that its code
# has not kept.
function Get-CloudBoutJobs([string]$Side, [string]$Engine, [string]$Key, [string]$GameSha) {
    $jobs = @()
    $set = "bouts-{0}-{1}x{2}" -f $GameSha.Substring(0, 10), $CloudBouts, $CloudRound
    if (-not (Test-Kept $Key $set)) {
        foreach ($level in $CloudLevels) {
            $jobs += New-CloudJob "$Side-$set-$level" "bouts" $Engine @{
                game = $GameSha; level = $level; bouts = "$CloudBouts"; round = "$CloudRound"; set = (Get-AiSetting $Engine)
            }
        }
    }
    return , $jobs
}

# Starts the run of $Jobs on GitHub with the workflow of branch $WorkflowRef;
# its id, run number, and jobs.
function Start-CloudRun($Jobs, [string]$WorkflowRef = "") {
    if (-not $WorkflowRef) {
        $WorkflowRef = Get-CloudRef
    }
    $id = "{0}-{1}" -f (Get-Date -Format "yyyyMMdd-HHmmss"), ([guid]::NewGuid().ToString("N").Substring(0, 6))
    $inputs = [ordered]@{
        id        = $id
        plan      = (ConvertTo-Json -InputObject @($Jobs) -Compress -Depth 4)
        toolchain = Get-RustcNumber
    }
    # The inputs as JSON on its input, so that no quotes are lost on the way.
    $inputs | ConvertTo-Json -Compress | & gh workflow run $CloudWorkflow --repo $CloudRepo --ref $WorkflowRef --json | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw "gh workflow run $CloudWorkflow failed"
    }
    for ($try = 0; $try -lt 60; $try++) {
        Start-Sleep -Seconds 2
        $runs = @(& gh run list --repo $CloudRepo --workflow $CloudWorkflow --limit 20 --json databaseId,displayTitle | ConvertFrom-Json)
        $run = $runs | Where-Object { $_.displayTitle -eq "Cloud check $id" } | Select-Object -First 1
        if ($run) {
            return [pscustomobject]@{
                Id = $id; Run = $run.databaseId; Url = "https://github.com/$CloudRepo/actions/runs/$($run.databaseId)"
                Jobs = @($Jobs); Names = @($Jobs | ForEach-Object { $_.name }); Started = Get-Date
                # What is known of it: its jobs by name, whether it has ended,
                # and whether its lost jobs were given another try.
                State = @{}; Ended = $false; Again = $false
            }
        }
    }
    throw "the run of $CloudWorkflow named Cloud check $id did not appear on GitHub"
}

# Asks GitHub how the run is, says which jobs ended since the last time, and,
# once all have, has those that did not succeed (a computer lost, a download
# refused) run once more.
function Update-CloudRun($Run) {
    $view = $null
    try {
        $view = & gh run view $Run.Run --repo $CloudRepo --json status,jobs 2>$null | ConvertFrom-Json
    } catch {
        # GitHub gave no answer this time.
    }
    if (-not $view) {
        return
    }
    foreach ($job in $view.jobs) {
        $before = $Run.State[$job.name]
        $Run.State[$job.name] = $job
        if ($job.status -eq "completed" -and -not ($before -and $before.status -eq "completed")) {
            $took = (New-TimeSpan $job.startedAt $job.completedAt).TotalSeconds
            Write-Host ("    GitHub: {0} {1} in {2:N0} s, {3:N0} s after the start" -f $job.name, $(if ($job.conclusion -eq "success") { "done" } else { $job.conclusion.ToUpper() }), $took, ((Get-Date) - $Run.Started).TotalSeconds)
        }
    }
    if ($view.status -ne "completed") {
        return
    }
    $lost = @($view.jobs | Where-Object { $_.conclusion -ne "success" })
    if ($lost -and -not $Run.Again) {
        $Run.Again = $true
        Write-Host "    GitHub: run again: $(($lost | ForEach-Object { $_.name }) -join ', ')"
        & gh run rerun $Run.Run --repo $CloudRepo --failed 2>&1 | Out-Host
        foreach ($job in $lost) {
            $Run.State.Remove($job.name)
        }
        # GitHub takes a moment to count the run as going again.
        Start-Sleep -Seconds 15
        return
    }
    $Run.Ended = $true
}

# Waits until the run has ended, at most $Minutes from its start.
function Wait-CloudRun($Run, [int]$Minutes = 60) {
    while (-not $Run.Ended) {
        Update-CloudRun $Run
        if ($Run.Ended) {
            break
        }
        if ((Get-Date) -gt $Run.Started.AddMinutes($Minutes)) {
            & gh run cancel $Run.Run --repo $CloudRepo *> $null
            throw "the run on GitHub took over $Minutes minutes; cancelled"
        }
        Start-Sleep -Seconds 8
    }
}

# Waits until job $Name of the run has uploaded $Artifact (its own name, unless
# given) and puts it in the folder $To, made anew. Whether it came.
function Receive-CloudJob($Run, [string]$Name, [string]$To, [string]$Artifact = "") {
    if (-not $Artifact) {
        $Artifact = $Name
    }
    while ($true) {
        $there = @(& gh api "repos/$CloudRepo/actions/runs/$($Run.Run)/artifacts?per_page=100" --jq ".artifacts[].name" 2>$null)
        if ($there -contains $Artifact) {
            break
        }
        # Asked only after the uploads, so that one made in between is seen.
        if ($Run.Ended) {
            return $false
        }
        Update-CloudRun $Run
        if (-not $Run.Ended) {
            Start-Sleep -Seconds 5
        }
        if ((Get-Date) -gt $Run.Started.AddMinutes(60)) {
            return $false
        }
    }
    if (Test-Path -LiteralPath $To) {
        Remove-Item -LiteralPath $To -Recurse -Force
    }
    for ($try = 0; $try -lt 3; $try++) {
        & gh run download $Run.Run --repo $CloudRepo --name $Artifact --dir $To 2>&1 | Out-Host
        if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $To)) {
            return $true
        }
        Start-Sleep -Seconds 3
    }
    return $false
}

# The exit code of what a job of tests or a comparison ran, from what it
# uploaded into $Folder.
function Read-CloudExit([string]$Folder) {
    $text = "$(Get-Content -LiteralPath (Join-Path $Folder "exit.txt") -ErrorAction SilentlyContinue | Select-Object -First 1)".Trim()
    if ($text -notmatch "^\d+$") {
        throw "GitHub said nothing of how it ended ($Folder)"
    }
    return [int]$text
}

# Where and when the run's sets were played, for their done.txt.
function Get-CloudNote($Run) {
    return "played on GitHub's computers (run $($Run.Run), Cloud check $($Run.Id)) on $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
}

# Keeps $Folder, a set as played, by the code with key $Key, unless kept.
function Save-CloudSet([string]$Key, [string]$Set, [string]$Folder, [string]$Note) {
    "$Note" | Set-Content -LiteralPath (Join-Path $Folder "done.txt")
    Invoke-Locked "results-$Key-$Set" { Save-Results $Folder (Join-Path (Get-ResultsCache $Key) $Set) }
}

# Fetches what the run's jobs of the sides $Sides played into $Folder, joins
# the parts, and keeps each set by its code. A side says its Letter, Engine
# commit, Key, the Sets asked for, and the Game's commit; the parts are joined
# by the working tree's scenario tool, $Scenarios, or, when they are an older
# build's it cannot read, by that commit's own. Returns the sets kept and
# those GitHub did not deliver, as lines.
function Receive-CloudSets($Run, $Sides, [string]$Scenarios, [string]$Folder) {
    if (Test-Path -LiteralPath $Folder) {
        Remove-Item -LiteralPath $Folder -Recurse -Force
    }
    New-Item -ItemType Directory -Force $Folder | Out-Null
    # Side by side: one after another, 16 of them took half a minute.
    $names = @($Run.Jobs | Where-Object { $_.kind -in "play", "bouts" } | ForEach-Object { $_.name })
    $names | ForEach-Object -ThrottleLimit 8 -Parallel {
        for ($try = 0; $try -lt 3; $try++) {
            & gh run download $using:Run.Run --repo $using:CloudRepo --name $_ --dir (Join-Path $using:Folder $_) *> $null
            if ($LASTEXITCODE -eq 0) {
                break
            }
            Start-Sleep -Seconds 2
        }
    }
    $note = Get-CloudNote $Run
    $lines = @()
    foreach ($side in $Sides) {
        $who = if ($side.Letter -eq "w") { "the working tree" } else { "the commit" }
        $plays = @($Run.Jobs | Where-Object { $_.kind -eq "play" -and $_.name.StartsWith("$($side.Letter)-") })
        foreach ($set in $side.Sets) {
            $under = $set.Set -replace "\\", "/"
            $parts = @($plays | Where-Object { @($_.sets -split "`n" | ForEach-Object { ($_ -split "`t")[0] }) -contains $under } |
                    ForEach-Object { [pscustomobject]@{ Name = $_.name; Folder = Join-Path $Folder "$($_.name)\$($set.Set)"; Part = $_.part } })
            $missing = @($parts | Where-Object { -not (Test-Path -LiteralPath $_.Folder) })
            if (-not $parts -or $missing) {
                $lines += "not delivered, played here instead: $who's $($set.Set) (jobs $(($missing | ForEach-Object { $_.Name }) -join ', '))"
                continue
            }
            try {
                $whole = Join-Path $Folder "set-$($side.Letter)\$($set.Set)"
                if (-not $parts[0].Part -or $set.Set -eq "scenarios") {
                    New-Item -ItemType Directory -Force (Split-Path -Parent $whole) | Out-Null
                    Copy-Item -LiteralPath $parts[0].Folder -Destination $whole -Recurse
                } else {
                    $arguments = @((Join-Path $whole "strike_scenarios.csv")) + @($set.Arguments -split " " | Where-Object { $_ }) +
                        @($parts | ForEach-Object { "--join", $_.Folder })
                    $said = & $Scenarios @arguments 2>&1
                    if ($LASTEXITCODE -ne 0 -and $side.Letter -eq "r") {
                        $said = & (Get-CommitBinary $side.Engine "the commit's" "strike_scenarios") @arguments 2>&1
                    }
                    if ($LASTEXITCODE -ne 0) {
                        throw "strike_scenarios --join: $(@($said) | Select-Object -Last 1)"
                    }
                }
                Save-CloudSet $side.Key $set.Set $whole $note
                $lines += "kept: $who's $($set.Set)"
            } catch {
                $lines += "not kept, played here instead: $who's $($set.Set): $_"
            }
        }
        # The bouts, their levels' printouts one after another, as
        # fight_check.ps1 reads them.
        $bouts = @($Run.Jobs | Where-Object { $_.kind -eq "bouts" -and $_.name.StartsWith("$($side.Letter)-") })
        if ($bouts) {
            $first = $bouts[0]
            $setName = $first.name.Substring(2, $first.name.Length - 3 - $first.level.Length)
            try {
                $text = foreach ($level in $CloudLevels) {
                    $job = $bouts | Where-Object { $_.level -eq $level }
                    $file = Join-Path $Folder "$($job.name)\bouts.txt"
                    if (-not (Test-Path -LiteralPath $file)) {
                        throw "GitHub did not deliver $($job.name)"
                    }
                    $printed = @(Get-Content -LiteralPath $file)
                    if (@($printed | Where-Object { $_ -match "^(easy|normal|hard)\s" -and $_ -notmatch "^$level\s" })) {
                        throw "the $level part played other levels too: this game's trial takes no RP_LEVEL"
                    }
                    $printed
                }
                $whole = Join-Path $Folder "set-$($side.Letter)\$setName"
                New-Item -ItemType Directory -Force $whole | Out-Null
                $text | Set-Content -LiteralPath (Join-Path $whole "bouts.txt")
                Save-CloudSet $side.Key $setName $whole $note
                $lines += "kept: $who's $setName"
            } catch {
                $lines += "not kept, played here instead: $who's ${setName}: $_"
            }
        }
    }
    return $lines
}

# The commit the game's checkout $Root holds with no changes, when that commit
# is on GitHub; else empty, and what needs it runs here.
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
