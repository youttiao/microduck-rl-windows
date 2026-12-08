# SOMA Retargeter Web 面板 —— 启动/停止封装
#
# 用法:
#   .\soma_web.ps1 start          # 后台起服务 (默认 127.0.0.1:8770)
#   .\soma_web.ps1 start 9000     # 换端口
#   .\soma_web.ps1 stop           # 停掉
#   .\soma_web.ps1 status         # 看状态
#   .\soma_web.ps1 open           # 用默认浏览器打开
#
# 服务本体: D:\duck\setup\soma_web\server.py
# 用的解释器: soma-retargeter 自己的 venv (里面有 newton / warp-lang)

param(
    [Parameter(Position = 0)]
    [ValidateSet('start', 'stop', 'status', 'open')]
    [string]$Command = 'status',

    [int]$Port = 8770
)

$ErrorActionPreference = 'Stop'

$Server   = 'D:\duck\setup\soma_web\server.py'
$Python   = 'D:\duck\repos\soma-retargeter\.venv\Scripts\python.exe'
$Repo     = 'D:\duck\repos\soma-retargeter'
$LogFile  = "D:\duck\runs\soma_web_shots\server-$Port.log"
$Url      = "http://127.0.0.1:$Port/"

function Get-Listener {
    Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty OwningProcess
}

switch ($Command) {
    'start' {
        $pid_ = Get-Listener
        if ($pid_) { Write-Host "已经在跑了 (PID $pid_) -> $Url"; return }
        if (-not (Test-Path $Python)) { throw "找不到 venv 里的 python: $Python" }
        New-Item -ItemType Directory -Force -Path (Split-Path $LogFile) | Out-Null
        # 用 cmd /c + 新控制台启动: 这样子进程不会继承当前 shell 的 stdout 句柄,
        # 否则从管道里调用本脚本时, 终端会被后台进程一直占着不返回。
        $cmdline = "set SOMA_WEB_PORT=$Port && `"$Python`" `"$Server`" > `"$LogFile`" 2>&1"
        $p = Start-Process -FilePath $env:ComSpec -ArgumentList '/c', $cmdline `
            -WorkingDirectory $Repo -WindowStyle Minimized -PassThru
        Write-Host "启动中 (PID $($p.Id)) ..."
        $ok = $false
        for ($i = 0; $i -lt 60; $i++) {
            Start-Sleep -Milliseconds 500
            if (Get-Listener) { $ok = $true; break }
        }
        if ($ok) {
            Write-Host "OK -> $Url" -ForegroundColor Green
            Write-Host "日志: $LogFile"
        } else {
            Write-Host "启动失败, 看日志:" -ForegroundColor Red
            Get-Content $LogFile -Tail 20 -ErrorAction SilentlyContinue
        }
    }

    'stop' {
        $pid_ = Get-Listener
        if (-not $pid_) { Write-Host "没在跑"; return }
        Stop-Process -Id $pid_ -Force
        Write-Host "已停 (PID $pid_)"
    }

    'status' {
        $pid_ = Get-Listener
        if ($pid_) {
            Write-Host "在跑 (PID $pid_) -> $Url" -ForegroundColor Green
            try {
                $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 5
                Write-Host "HTTP $($r.StatusCode), $([math]::Round($r.RawContentLength/1KB,1)) KB"
            } catch { Write-Host "HTTP 探测失败: $_" }
        } else {
            Write-Host "没在跑 (端口 $Port)"
        }
    }

    'open' {
        Start-Process $Url
        Write-Host "已在浏览器打开 $Url"
    }
}
