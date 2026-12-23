# Whether other programs keep this PC's processor busy while a check times a
# page: a film render or a build beside one can halve its frames a second. That
# failed a check of three releases in two days (2026-12-22 and 12-23), and each
# time somebody had to find it out by hand.

# The most of the processor's threads other programs may use beside a page
# that is timed. About three took the Fight page from 54 frames a second to 43
# (2026-12-23).
$QuietThreads = 2

# The processor's time so far, in units of 100 ns over all its threads: in all,
# idle, and what this script and the programs it started took of it.
function Get-ProcessorTime {
    if (-not ("RealisticPhysics.Processor" -as [type])) {
        Add-Type -Namespace RealisticPhysics -Name Processor -MemberDefinition '[DllImport("kernel32.dll")] public static extern bool GetSystemTimes(out long idle, out long kernel, out long user);'
    }
    $programs = @(Get-CimInstance Win32_Process -Property ProcessId, ParentProcessId, KernelModeTime, UserModeTime)
    $own = [System.Collections.Generic.HashSet[uint32]]::new([uint32[]]@($PID))
    do {
        $known = $own.Count
        foreach ($program in $programs) {
            if ($own.Contains($program.ParentProcessId)) { $own.Add($program.ProcessId) | Out-Null }
        }
    } while ($own.Count -gt $known)
    $ownTime = 0.0
    foreach ($program in $programs) {
        if ($own.Contains($program.ProcessId)) { $ownTime += [double]$program.KernelModeTime + $program.UserModeTime }
    }
    $idle = $kernel = $user = [long]0
    [RealisticPhysics.Processor]::GetSystemTimes([ref]$idle, [ref]$kernel, [ref]$user) | Out-Null
    # The kernel's time counts the idle time too.
    return @{ All = $kernel + $user; Idle = $idle; Own = $ownTime }
}

# How many of the processor's threads other programs used since
# Get-ProcessorTime gave $Since, those that came and went in between too.
function Get-OtherThreads([hashtable]$Since) {
    $now = Get-ProcessorTime
    $passed = [Math]::Max($now.All - $Since.All, 1)
    $used = $passed - ($now.Idle - $Since.Idle) - ($now.Own - $Since.Own)
    return [Math]::Max($used / $passed, 0) * [Environment]::ProcessorCount
}

# The other programs that use the most of the processor over $Seconds, in
# threads, such as "rustc 8.2, ffmpeg 3.1".
function Get-BusiestPrograms([double]$Seconds) {
    $before = @{}
    foreach ($program in Get-Process) {
        if ($null -ne $program.CPU) { $before[$program.Id] = $program.CPU }
    }
    Start-Sleep -Seconds $Seconds
    $used = Get-Process | Where-Object { $null -ne $_.CPU -and $_.Id -ne $PID } | Group-Object Name | ForEach-Object {
        $threads = ($_.Group | ForEach-Object { ($_.CPU - [double]$before[$_.Id]) / $Seconds } | Measure-Object -Sum).Sum
        [pscustomobject]@{ Name = $_.Name; Threads = $threads }
    }
    $top = $used | Where-Object { $_.Threads -ge 0.5 } | Sort-Object Threads -Descending | Select-Object -First 3
    return ($top | ForEach-Object { "{0} {1:N1}" -f $_.Name, $_.Threads }) -join ", "
}

# Waits until other programs use at most $QuietThreads of the processor's
# threads for 3 s, $Minutes at most, and says what it waits for.
function Wait-QuietPc([double]$Minutes = 10) {
    $deadline = (Get-Date).AddMinutes($Minutes)
    $told = $false
    while ($true) {
        $since = Get-ProcessorTime
        $programs = Get-BusiestPrograms 3
        $others = Get-OtherThreads $since
        if ($others -le $QuietThreads) {
            Write-Host "  The PC is quiet now."
            return
        }
        if ((Get-Date) -gt $deadline) {
            Write-Host "  The PC is still busy after $Minutes minutes ($programs)."
            return
        }
        if (-not $told) {
            Write-Host ("  Waiting for a quiet PC: other programs use {0:N1} of its {1} threads{2}." -f $others, [Environment]::ProcessorCount, $(if ($programs) { " ($programs)" }))
            $told = $true
        }
        Start-Sleep -Seconds 2
    }
}
