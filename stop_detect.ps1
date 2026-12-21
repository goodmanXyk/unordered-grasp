$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$startScript = Join-Path $root 'start_detect.bat'
$detectScript = Join-Path $root 'detect.py'
$runScript = Join-Path $root 'Run.py'
$requestDir = Join-Path $root '.demo_stop_requests'

function Has-ScriptPath($process, [string]$path) {
    return $process.CommandLine -and
        $process.CommandLine.IndexOf($path, [StringComparison]::OrdinalIgnoreCase) -ge 0
}

function Get-DemoProcesses {
    return @(Get-CimInstance Win32_Process |
        Select-Object ProcessId, ParentProcessId, Name, CommandLine)
}

function Get-RunProcesses($snapshot) {
    return @($snapshot | Where-Object {
        $_.Name -in @('python.exe', 'pythonw.exe') -and (Has-ScriptPath $_ $runScript)
    })
}

function Get-DetectProcesses($snapshot, $launcherPids) {
    return @($snapshot | Where-Object {
        $_.Name -in @('python.exe', 'pythonw.exe') -and
        ((Has-ScriptPath $_ $detectScript) -or
         ($launcherPids -contains [int]$_.ParentProcessId -and $_.CommandLine -match '(^|[\\/\s])detect\.py(["\s]|$)'))
    })
}

function Request-RunStop {
    $runs = Get-RunProcesses (Get-DemoProcesses)
    if ($runs.Count -eq 0) { return }
    New-Item -ItemType Directory -Path $requestDir -Force | Out-Null
    $runPids = @($runs | ForEach-Object { [int]$_.ProcessId })
    foreach ($processId in $runPids) {
        Set-Content -LiteralPath (Join-Path $requestDir "$processId.request") -Value 'stop' -Encoding ASCII
    }
    Write-Host '已请求 Run.py 在本轮抓取结束后断开机械臂连接，正在等待…'
    $deadline = (Get-Date).AddSeconds(120)
    do {
        $active = @(Get-RunProcesses (Get-DemoProcesses) | Where-Object { $runPids -contains [int]$_.ProcessId })
        if ($active.Count -eq 0) {
            foreach ($processId in $runPids) {
                Remove-Item -LiteralPath (Join-Path $requestDir "$processId.request") -Force -ErrorAction SilentlyContinue
            }
            return
        }
        Start-Sleep -Seconds 1
    } while ((Get-Date) -lt $deadline)
    throw 'Run.py 仍在执行当前动作；已保留停止请求，不会强制结束机械臂进程。'
}

try {
    $snapshot = Get-DemoProcesses
    $launchers = @($snapshot | Where-Object {
        $_.Name -eq 'cmd.exe' -and (Has-ScriptPath $_ $startScript)
    })
    $launcherPids = @($launchers | ForEach-Object { [int]$_.ProcessId })

    # Close only the launcher shell first. Its Python child continues until the
    # grasp process has exited at its normal action boundary.
    foreach ($launcher in $launchers) {
        Stop-Process -Id ([int]$launcher.ProcessId) -Force -ErrorAction SilentlyContinue
    }

    Request-RunStop

    $snapshot = Get-DemoProcesses
    $detects = Get-DetectProcesses $snapshot $launcherPids
    foreach ($detect in $detects) {
        Stop-Process -Id ([int]$detect.ProcessId) -Force -ErrorAction SilentlyContinue
    }

    # A launch already in progress may create Run.py between the first scan and
    # closing detect.py. Its command line contains the absolute project path.
    Request-RunStop

    $deadline = (Get-Date).AddSeconds(10)
    do {
        $snapshot = Get-DemoProcesses
        $detects = Get-DetectProcesses $snapshot $launcherPids
        $launchers = @($snapshot | Where-Object {
            $_.Name -eq 'cmd.exe' -and (Has-ScriptPath $_ $startScript)
        })
        if ($detects.Count -eq 0 -and $launchers.Count -eq 0) { break }
        foreach ($detect in $detects) {
            Stop-Process -Id ([int]$detect.ProcessId) -Force -ErrorAction SilentlyContinue
        }
        foreach ($launcher in $launchers) {
            Stop-Process -Id ([int]$launcher.ProcessId) -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Milliseconds 500
    } while ((Get-Date) -lt $deadline)

    $snapshot = Get-DemoProcesses
    $detects = Get-DetectProcesses $snapshot $launcherPids
    $launchers = @($snapshot | Where-Object {
        $_.Name -eq 'cmd.exe' -and (Has-ScriptPath $_ $startScript)
    })
    $remaining = @(Get-RunProcesses $snapshot)
    $port = @(Get-NetTCPConnection -State Listen -LocalPort 1233 -ErrorAction SilentlyContinue)
    if ($remaining.Count -gt 0 -or $detects.Count -gt 0 -or $launchers.Count -gt 0 -or $port.Count -gt 0) {
        throw "停止尚未完成：Run.py 进程数 $($remaining.Count)，detect.py 进程数 $($detects.Count)，1233 端口监听数 $($port.Count)。"
    }
    Write-Host '无序抓取已停止，1233 端口已释放。'
    exit 0
} catch {
    Write-Error "停止失败：$($_.Exception.Message)"
    exit 1
}
