# The live site, for the checks that open it after a deploy: parity.ps1 -Live,
# touch_check.ps1 -Live, and live_check.ps1, which runs them. It says where
# the site is and which versions its pages show, reads the state of its
# deploy, and keeps a check out of the site's visit counts. Everything here
# only reads: the site, GitHub, and git. Dot-source it after common.ps1 and
# headless.ps1.

# Where .github/workflows/deploy-web.yml publishes every push to main.
function Get-LiveSiteUrl {
    return "https://azizjonkasimov.github.io/realistic-human-body-deformation-physics/"
}

# The repository on GitHub, as OWNER/NAME, from the origin remote.
function Get-GitHubRepo {
    $url = "$(& git -C (Get-RepoRoot) remote get-url origin 2>$null)".Trim()
    if ($url -match "github\.com[:/]([^/]+/[^/]+?)(\.git)?/?$") {
        return $Matches[1]
    }
    throw "the origin remote ($url) is not a GitHub repository"
}

# The commit main is at on GitHub, read without fetching anything.
function Get-RemoteMainCommit {
    $line = @(& git -C (Get-RepoRoot) ls-remote origin refs/heads/main 2>$null) | Select-Object -First 1
    if ($LASTEXITCODE -ne 0 -or -not $line) {
        throw "git could not read origin's main"
    }
    return ($line -split "\s+")[0]
}

# The commit this checkout is at.
function Get-HeadCommit {
    return "$(& git -C (Get-RepoRoot) rev-parse HEAD)".Trim()
}

# The newest run of the deploy workflow for main, as the GitHub CLI reports
# it: its Status (queued, in_progress, completed), its Conclusion once
# completed (success, failure, cancelled), the commit it deploys, and when it
# started and last changed. It throws, with the reason, when it cannot be read.
function Get-DeployRun {
    $gh = Get-Command gh -ErrorAction SilentlyContinue
    if (-not $gh) {
        throw "the GitHub CLI (gh) is not installed: winget install GitHub.cli, then gh auth login"
    }
    $repo = Get-GitHubRepo
    $output = @(& $gh.Source run list --repo $repo --workflow deploy-web.yml --branch main --limit 1 `
            --json "databaseId,status,conclusion,headSha,displayTitle,createdAt,updatedAt,url" 2>&1)
    $exit = $LASTEXITCODE
    $said = @($output | Where-Object { $_ -is [Management.Automation.ErrorRecord] } | ForEach-Object { "$_" }) -join " "
    if ($exit -ne 0) {
        throw "gh could not list the deploy runs of ${repo}: $said"
    }
    $json = @($output | Where-Object { $_ -isnot [Management.Automation.ErrorRecord] }) -join "`n"
    $run = @($json | ConvertFrom-Json) | Select-Object -First 1
    if (-not $run) {
        throw "the deploy workflow has no run for main yet"
    }
    return [pscustomobject]@{
        Id         = $run.databaseId
        Status     = $run.status
        Conclusion = $run.conclusion
        Sha        = $run.headSha
        Title      = $run.displayTitle
        Url        = $run.url
        Started    = ([datetime]$run.createdAt).ToUniversalTime()
        Changed    = ([datetime]$run.updatedAt).ToUniversalTime()
    }
}

# How long ago a moment was, in words: 40 s, 3 min, 5 h, 2 days.
function Format-Age([datetime]$When) {
    $age = (Get-Date).ToUniversalTime() - $When.ToUniversalTime()
    if ($age.TotalSeconds -lt 90) {
        return "{0:N0} s" -f [Math]::Max(0, $age.TotalSeconds)
    }
    if ($age.TotalMinutes -lt 90) {
        return "{0:N0} min" -f $age.TotalMinutes
    }
    if ($age.TotalHours -lt 36) {
        return "{0:N0} h" -f $age.TotalHours
    }
    return "{0:N0} days" -f $age.TotalDays
}

# A deploy run in words, for a report.
function Get-DeployText($Run) {
    $what = "the deploy of $($Run.Sha.Substring(0, 7)) (`"$($Run.Title)`")"
    if ($Run.Status -eq "completed") {
        if ($Run.Conclusion -eq "success") {
            return "$what succeeded $(Format-Age $Run.Changed) ago"
        }
        return "$what ended as $($Run.Conclusion) $(Format-Age $Run.Changed) ago ($($Run.Url))"
    }
    if ($Run.Status -eq "in_progress") {
        return "$what is still running, started $(Format-Age $Run.Started) ago ($($Run.Url))"
    }
    # Queued or waiting: before its first job, or between its build and its
    # deploy job.
    return "$what is not finished yet ($($Run.Status), $(Format-Age $Run.Started) after it began: $($Run.Url))"
}

# A live page's HTML. Fetching it runs none of the page's scripts, so it
# counts no visit.
function Read-LivePage([string]$Url) {
    try {
        $content = (Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 30).Content
    } catch {
        throw "the live page $Url did not answer: $($_.Exception.Message)"
    }
    if ($content -is [byte[]]) {
        $content = [Text.Encoding]::UTF8.GetString($content)
    }
    return $content
}

# The version a page shows on its start screen, as build_web.ps1 wrote it
# into the page's HTML: in its "version" spans the page's own, and in the
# Fight page's "engine-version" span the engine it is built on. "" when the
# page has no such span filled in.
function Get-ShownVersion([string]$Html, [string]$Class = "version") {
    return [regex]::Match($Html, "<span class=`"$Class`">([^<]*)</span>").Groups[1].Value.Trim()
}

# The game's version this checkout has the Fight page built from: the tag in
# web/fight.version, as the page shows it (v0.8 for v0.8.0).
function Get-FightVersionLabel {
    return ConvertTo-VersionLabel ([IO.File]::ReadAllText((Join-Path (Get-RepoRoot) "web\fight.version")))
}

# Why a live page shows another version than expected, as far as the deploy
# tells: a sentence for a report, or "" when it shows `$Expected`. `$From`
# names where the expected version comes from, `$Run` is Get-DeployRun's
# (or nothing, with why in `$RunProblem`).
function Get-VersionProblem([string]$Page, [string]$Shown, [string]$Expected, [string]$From, $Run, [string]$RunProblem = "") {
    if ($Shown -eq $Expected) {
        return ""
    }
    $shows = if ($Shown) { $Shown } else { "no version" }
    $text = "The live $Page shows $shows, not $Expected ($From)"
    if (-not $Run) {
        return "$text. The deploy's state could not be read: $RunProblem."
    }
    if ($Run.Status -ne "completed") {
        return "The live $Page still shows $shows, not $Expected ($From): $(Get-DeployText $Run). Check again when it has finished; live_check.ps1 -Wait waits for it."
    }
    if ($Run.Conclusion -ne "success") {
        return "${text}: $(Get-DeployText $Run), so the site keeps what the last good deploy left."
    }
    # 1 when the page shows a newer version than expected, -1 an older one.
    $order = 0
    try {
        $order = ([version]($Shown -replace "^v", "")).CompareTo([version]($Expected -replace "^v", ""))
    } catch {
        # Not two versions to compare.
    }
    if ($order -gt 0) {
        return "The live $Page shows $Shown, newer than the $Expected this checkout expects ($From): pull main, or check from the checkout that was pushed."
    }
    if ($order -lt 0) {
        $text = "The live $Page still shows $Shown, older than $Expected ($From)"
    }
    $text = "$text, though $(Get-DeployText $Run)."
    $head = Get-HeadCommit
    if ($head -ne $Run.Sha) {
        return "$text This checkout is at $($head.Substring(0, 7)), not the commit that was deployed: is $Expected pushed to main?"
    }
    # GitHub Pages lets its servers and browsers keep a page for ten minutes.
    if (((Get-Date).ToUniversalTime() - $Run.Changed).TotalMinutes -lt 15) {
        return "$text GitHub's servers can hand out the old page for some minutes after a deploy: check again shortly."
    }
    return $text
}

# Whether an address is one of GoatCounter's, which web/analytics.js loads
# its script from (gc.zgo.at) and sends the site's counts to (a subdomain of
# goatcounter.com).
function Test-VisitCounterUrl([string]$Url) {
    $name = ""
    try {
        $name = ([Uri]$Url).Host
    } catch {
        return $false
    }
    return $name -eq "gc.zgo.at" -or $name -eq "goatcounter.com" -or $name.EndsWith(".goatcounter.com")
}

# Browser arguments with which the browser's name lookup finds no address but
# the live site's own, so nothing the page asks of another host can leave the
# PC: GoatCounter today, or any counter the page may load one day. The first
# of two locks that keep a check of the live site, which counts its visits,
# out of those counts; Block-VisitCounts is the second, and tries both.
function Get-LiveSiteOnlyArguments {
    return @("--host-resolver-rules=`"MAP * ~NOTFOUND, EXCLUDE $(([Uri](Get-LiveSiteUrl)).Host)`"")
}

# Keeps a check of the live site out of its visit counts. Call it before
# opening the page, in a browser started with Get-LiveSiteOnlyArguments.
# DevTools then blocks every request to GoatCounter before it leaves the
# browser, and the session notes every request the page makes to another
# host than the site's own, for Get-VisitCountReport. It first tries both
# locks, each alone, and stops when a request to GoatCounter would still get
# through.
function Block-VisitCounts($Session) {
    $Session | Add-Member -Force -NotePropertyName VisitCounts -NotePropertyValue ([pscustomobject]@{
            SiteHost = ([Uri](Get-LiveSiteUrl)).Host
            Requests = [ordered]@{}
        })
    $Session.Watch = {
        param($watched, $message)
        Add-VisitCountEvent $watched $message
    }
    Invoke-Cdp $Session "Network.enable" | Out-Null
    # GoatCounter's script, and the site's counter: its front page, which
    # counts nothing even if both locks failed.
    $probes = @("https://gc.zgo.at/count.js", "https://realistic-physics.goatcounter.com/")
    $try = "const reached = []; for (const url of $($probes | ConvertTo-Json -Compress)) { try { await fetch(url, { mode: 'no-cors' }); reached.push(url); } catch (error) {} } return reached;"
    # How many of the probes each lock stopped, once the browser has said
    # what became of each.
    $stopped = {
        param([string]$By)
        $noted = @()
        $deadline = (Get-Date).AddSeconds(5)
        do {
            Invoke-PageScript $Session "return true;" | Out-Null
            $noted = @($Session.VisitCounts.Requests.Values)
            $open = $noted.Count -lt $probes.Count -or @($noted | Where-Object { -not $_.StoppedBy -and -not $_.Answer }).Count -gt 0
        } while ($open -and (Get-Date) -lt $deadline)
        $count = @($noted | Where-Object { $_.StoppedBy -eq $By }).Count
        $Session.VisitCounts.Requests.Clear()
        return $count
    }
    $reached = @(Invoke-PageScript $Session $try)
    $byLookup = & $stopped "lookup"
    if ($reached.Count -gt 0 -or $byLookup -ne $probes.Count) {
        throw "The browser's name lookup turned away only $byLookup of $($probes.Count) requests to GoatCounter's addresses, so the check could be counted as a visit. Stopped before opening the live site."
    }
    Invoke-Cdp $Session "Network.setBlockedURLs" @{ urls = @("*gc.zgo.at*", "*goatcounter.com*") } | Out-Null
    $reached = @(Invoke-PageScript $Session $try)
    $byDevTools = & $stopped "DevTools"
    if ($reached.Count -gt 0 -or $byDevTools -ne $probes.Count) {
        throw "DevTools (Network.setBlockedURLs) blocked only $byDevTools of $($probes.Count) requests to GoatCounter's addresses. Stopped before opening the live site."
    }
}

# Notes a request to another host than the site's own, and what became of
# it: stopped by one of the two locks, failed, or answered.
function Add-VisitCountEvent($Session, $Message) {
    $noted = $Session.VisitCounts
    $params = $Message.params
    if ($Message.method -eq "Network.requestWillBeSent") {
        $url = "$($params.request.url)"
        # Not data:, blob:, or about: addresses, which go nowhere.
        if ($url -notmatch "^(https?|wss?)://" -or ([Uri]$url).Host -eq $noted.SiteHost) {
            return
        }
        $noted.Requests["$($params.requestId)"] = [pscustomobject]@{
            Url       = $url
            Counter   = Test-VisitCounterUrl $url
            StoppedBy = ""
            Answer    = ""
        }
        return
    }
    if ($Message.method -notin @("Network.loadingFailed", "Network.responseReceived")) {
        return
    }
    $request = $noted.Requests["$($params.requestId)"]
    if (-not $request) {
        return
    }
    if ($Message.method -eq "Network.responseReceived") {
        $request.Answer = "$($params.response.status)"
    } elseif ($params.blockedReason -eq "inspector") {
        $request.StoppedBy = "DevTools"
    } elseif ($params.errorText -eq "net::ERR_NAME_NOT_RESOLVED") {
        $request.StoppedBy = "lookup"
    } else {
        $request.StoppedBy = "error $($params.errorText)"
    }
}

# What the page asked of other hosts since Block-VisitCounts: a line for the
# report, which starts "Visit counts:", and a problem for each request to
# GoatCounter that the locks did not stop, and for each to a host the check
# does not know, stopped or not: the page should ask the live site and
# GoatCounter only.
function Get-VisitCountReport($Session) {
    # The last requests' events arrive with the next answers.
    Start-Sleep -Milliseconds 300
    try {
        Invoke-PageScript $Session "return true;" | Out-Null
    } catch {
        # The page is gone; what was noted stands.
    }
    $requests = @($Session.VisitCounts.Requests.Values)
    $counter = @($requests | Where-Object { $_.Counter })
    $stopped = @("DevTools", "lookup")
    $became = { param($request) if ($request.Answer) { "answered $($request.Answer)" } elseif ($request.StoppedBy) { $request.StoppedBy } else { "no answer yet" } }
    $problems = @(
        $counter | Where-Object { $_.StoppedBy -notin $stopped } | ForEach-Object {
            "A request to GoatCounter was not stopped ($(& $became $_)), so this check may be counted as a visit: $($_.Url)"
        }
        $requests | Where-Object { -not $_.Counter } | ForEach-Object {
            if ($_.StoppedBy -in $stopped) {
                "The page asked another site for something, which the check kept from leaving this PC: $($_.Url). The check knows the live site and GoatCounter only (tools\live_site.ps1)."
            } else {
                "The page's request to another site was not stopped ($(& $became $_)): $($_.Url)"
            }
        }
    )
    $line = if ($problems.Count -gt 0) {
        "Visit counts: FAIL: $($problems -join ' ')"
    } elseif ($counter.Count -eq 0) {
        "Visit counts: the page asked GoatCounter for nothing, so no visit was counted."
    } else {
        $asked = @($counter | ForEach-Object { ([Uri]$_.Url).Host + ([Uri]$_.Url).AbsolutePath } | Group-Object | ForEach-Object {
                $_.Name + $(if ($_.Count -gt 1) { " x$($_.Count)" })
            }) -join ", "
        "Visit counts: the page asked GoatCounter for $asked; the check stopped $(if ($counter.Count -eq 1) { 'it' } else { 'each' }), and no visit was counted."
    }
    return [pscustomobject]@{ Line = $line; Problems = $problems }
}
