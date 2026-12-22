# Whether a punch counts only where the fist is seen to touch (AGENTS.md,
# Working Style, the rule of 2026-12-15), for merge_check.ps1's landings step.
# Dot-sourced after common.ps1. The measuring is the test print_landings_seen
# (src/simulation/ai_fighters/tests/landings.rs): random fights in AI mode, on
# the frames the game draws.

# The random fights the test plays when RP_SEEDS names none.
$LandingsFights = 40

# Plays the test on the working tree and writes what it printed to $File.
function Invoke-LandingsSeen([string]$File) {
    $cargo = Get-CargoPath
    Push-Location (Get-RepoRoot)
    try {
        & $cargo test --release --lib print_landings_seen -- --ignored --nocapture 2>&1 |
            ForEach-Object { "$_" } | Tee-Object -FilePath $File | Out-Host
    } finally {
        Pop-Location
    }
    if ($LASTEXITCODE -ne 0) {
        throw "print_landings_seen failed with exit code $LASTEXITCODE"
    }
    # A test that was renamed leaves cargo with none to run, and content.
    if (-not (Select-String -LiteralPath $File -Pattern "^\d+ fights of the " -Quiet)) {
        throw "print_landings_seen played no fights: was the test renamed?"
    }
}

# Holds what the test printed ($File) to the rule: Wrong, a line for each thing
# that breaks it or that the output does not say; Counts, the numbers in words.
# Every number has to be there: a line that is missing or worded anew counts
# as wrong, so that it can never pass as a zero.
#
# The shares are printed as whole percents, in which one punch in 217 that
# misses still reads 100%. So the punches listed one by one decide too: the
# test lists the eight widest gaps, the widest first, and every punch whose
# puncher was drawn on top on no frame.
function Read-LandingsSeen([string]$File) {
    $lines = @(if (Test-Path -LiteralPath $File) { Get-Content -LiteralPath $File })
    $wrong = [System.Collections.Generic.List[string]]::new()
    $counts = [System.Collections.Generic.List[string]]::new()
    # The numbers of the one line $Pattern matches, or nothing, which is wrong.
    $read = {
        param([string]$What, [string]$Pattern)
        $found = @($lines | Where-Object { $_ -cmatch $Pattern })
        if ($found.Count -ne 1) {
            $wrong.Add("not read: $What ($($found.Count) such lines in the test's output; if landings.rs words it anew, tools\landings_seen.ps1 must follow)")
            return
        }
        $null = $found[0] -cmatch $Pattern
        return , @(1..($Matches.Count - 1) | ForEach-Object { [int]$Matches[$_] })
    }

    $total = $null
    $fights = & $read "the punches counted" "^(\d+) fights of the AI's fighters: (\d+) punches counted on a head and (\d+) on the body$"
    if ($fights) {
        $total = $fights[1] + $fights[2]
        if ($fights[0] -ne $LandingsFights) {
            $wrong.Add("$($fights[0]) fights played, not $LandingsFights")
        }
    }
    foreach ($part in "head", "body") {
        $seen = & $read "the punches on the $part" "^  on the ${part}: the hand's skin touched it \(under 0\.5 cm\) on a frame in (\d+)%, .*; the puncher drawn on top on no frame (\d+)%$"
        if ($seen) {
            if ($seen[0] -ne 100) {
                $wrong.Add("on the ${part}: the fist touched in $($seen[0])% of the counted punches, not 100%")
            }
            if ($seen[1] -ne 0) {
                $wrong.Add("on the ${part}: the puncher was never drawn on top in $($seen[1])% of the counted punches, not 0%")
            }
        }
    }

    # The punches listed one by one.
    $listed = @($lines | ForEach-Object {
            if ($_ -cmatch "^  fight (\d+) step (\d+): the \w+ fighter's punch at .*, nearest (\S+) cm, on top on (\d) of 3 frames") {
                $gap = 0.0
                $isNumber = [double]::TryParse($Matches[3], [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$gap)
                [pscustomobject]@{ At = "$($Matches[1]):$($Matches[2])"; Gap = $Matches[3]; Touched = $isNumber -and $gap -lt 0.5; OnTop = [int]$Matches[4] }
            }
        })
    $apart = @($listed | Where-Object { -not $_.Touched })
    $under = @($listed | Where-Object { $_.OnTop -eq 0 })
    if ($null -ne $total -and ($total -eq 0 -or $listed.Count -lt [Math]::Min(8, $total))) {
        $wrong.Add("not read: the punches one by one ($($listed.Count) listed of $total counted)")
    }
    foreach ($punch in $apart | Select-Object -First 4) {
        $wrong.Add("fight and step $($punch.At): counted, the fist $($punch.Gap) cm from what it struck at the nearest")
    }
    foreach ($punch in $under | Select-Object -First 4) {
        $wrong.Add("fight and step $($punch.At): counted, the puncher drawn under the other fighter on every frame")
    }

    $blows = & $read "the blows passed on" "^  blows passed on: (\d+); from a fist that touched the skin (\d+), of which to the bone under the skin it touched (\d+), to another bone (\d+)$"
    if ($blows -and $blows[3] -ne 0) {
        $wrong.Add("$($blows[3]) blows went to another bone than the one under the skin the fist touched")
    }
    $strikes = & $read "the fists that touched and did not count" "^  strikes whose fist touched the other's skin: (\d+), .* at their fastest under 2 m/s (\d+), 2-4 m/s (\d+), 4 m/s or faster (\d+)$"
    if ($strikes -and $strikes[2] + $strikes[3] -ne 0) {
        $wrong.Add("$($strikes[2] + $strikes[3]) fists touched at 2 m/s or faster and did not count")
        $lines | Where-Object { $_ -cmatch "^    touched and not counted: " } | Select-Object -First 4 | ForEach-Object { $wrong.Add($_.Trim()) }
    }

    if ($fights -and -not $wrong.Count) {
        $counts.Add("the fist touched what it struck, drawn on top, in $total of $total counted punches of $($fights[0]) fights ($($fights[1]) on the head, $($fights[2]) on the body)")
    } elseif ($fights) {
        $counts.Add("$total counted punches in $($fights[0]) fights ($($fights[1]) on the head, $($fights[2]) on the body)")
    }
    if ($blows -and $strikes) {
        $counts.Add("blows passed on to another bone than the one touched: $($blows[3]) of $($blows[1]); fists that touched at 2 m/s or faster and did not count: $($strikes[2] + $strikes[3]) of $($strikes[0])")
    }
    return [pscustomobject]@{ Wrong = $wrong.ToArray(); Counts = $counts.ToArray() }
}
