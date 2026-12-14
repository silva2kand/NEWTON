$ErrorActionPreference = 'SilentlyContinue'

Write-Output "=== GPU totals (nvidia-smi) ==="
& nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader

Write-Output ""
Write-Output "=== nvidia-smi compute apps (often N/A under WDDM) ==="
& nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader

Write-Output ""
Write-Output "=== Per-process dedicated VRAM (GPU Process Memory counters) ==="
$counters = Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue
if ($null -ne $counters) {
    $rows = foreach ($sample in $counters.CounterSamples) {
        if ($sample.CookedValue -gt 0) {
            $instance = $sample.InstanceName
            $pidText = ($instance -split '_')[1]
            $processName = 'unknown'
            $modelName = ''
            if ($pidText -match '^\d+$') {
                $proc = Get-Process -Id ([int]$pidText) -ErrorAction SilentlyContinue
                if ($proc) {
                    $processName = $proc.ProcessName
                    $modelName = $proc.MainWindowTitle
                }
            }
            [pscustomobject]@{
                MiB  = [math]::Round($sample.CookedValue / 1MB, 0)
                PID  = $pidText
                Name = $processName
            }
        }
    }
    $rows | Sort-Object MiB -Descending | Select-Object -First 15 | Format-Table -AutoSize
} else {
    Write-Output "GPU Process Memory counters unavailable"
}

Write-Output ""
Write-Output "=== Engine ports and their owning processes ==="
$ports = 8422, 18080, 7421, 11434, 18090, 8423, 1234
foreach ($port in $ports) {
    $conn = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    if ($conn) {
        foreach ($owner in ($conn.OwningProcess | Sort-Object -Unique)) {
            $proc = Get-Process -Id $owner -ErrorAction SilentlyContinue
            $ws = if ($proc) { [math]::Round($proc.WorkingSet64 / 1MB, 0) } else { 0 }
            Write-Output ("port {0}: pid {1} {2} (working set {3} MiB)" -f $port, $owner, $proc.ProcessName, $ws)
        }
    } else {
        Write-Output ("port {0}: nothing listening" -f $port)
    }
}

Write-Output ""
Write-Output "=== Engine processes with large working sets ==="
Get-Process | Where-Object { $_.WorkingSet64 -gt 2GB } |
    Sort-Object WorkingSet64 -Descending |
    Select-Object -First 10 Id, ProcessName, @{n='WS_MiB'; e={[math]::Round($_.WorkingSet64/1MB,0)}} |
    Format-Table -AutoSize
