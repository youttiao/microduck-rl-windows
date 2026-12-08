# 用无头 Chrome 给 SOMA Retargeter Web 面板截图。
#
# 用法:
#   powershell -NoProfile -ExecutionPolicy RemoteSigned -File D:\duck\setup\shot_web.ps1 `
#       -Url "http://127.0.0.1:8770/?motion=Neutral_walk_forward_002__A057&frame=300" `
#       -Out "D:\duck\runs\soma_web_shots\walk300.png" -Width 1600 -Height 900 -Wait 24000
#
# 实现说明: 走 cmd /c + 重定向, 因为 PowerShell 在 $ErrorActionPreference='Stop' 下
# 会把 Chrome 往 stderr 吐的噪音(扩展注册表之类)当成错误直接抛出来。
param(
    [string]$Url = 'http://127.0.0.1:8770/',
    [string]$Out = 'D:\duck\runs\soma_web_shots\shot.png',
    [int]$Width = 1600,
    [int]$Height = 900,
    [int]$Wait = 24000
)

$ErrorActionPreference = 'Stop'
$chrome = @(
    'C:\Program Files\Google\Chrome\Application\chrome.exe',
    'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe',
    'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
    'C:\Program Files\Microsoft\Edge\Application\msedge.exe'
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $chrome) { throw '找不到 Chrome / Edge' }
New-Item -ItemType Directory -Force -Path (Split-Path $Out) | Out-Null

$errFile = $Out + '.chrome.log'
$args = @(
    '--headless=new', '--disable-gpu', '--hide-scrollbars',
    '--window-size={0},{1}' -f $Width, $Height,
    '--virtual-time-budget={0}' -f $Wait,
    '--screenshot={0}' -f $Out,
    ('"' + $Url + '"')      # URL 里有 &, 必须加引号, 否则 cmd 会把它当命令分隔符
)
# cmd /c 整条命令重定向, 绕开 PowerShell 对原生命令 stderr 的处理
$cmdline = '"' + $chrome + '" ' + ($args -join ' ') + ' > "' + $errFile + '" 2>&1'

Write-Host ("浏览器: " + $chrome)
Write-Host ("URL   : " + $Url)
Write-Host ("输出  : " + $Out)

$p = Start-Process -FilePath $env:ComSpec -ArgumentList '/c', $cmdline -Wait -PassThru -WindowStyle Hidden

if (Test-Path $Out) {
    $kb = [math]::Round((Get-Item $Out).Length / 1KB, 1)
    Write-Host ("OK -> " + $Out + " (" + $kb + " KB)")
    exit 0
}

Write-Host ("没生成截图 (cmd 退出码 " + $p.ExitCode + ")。Chrome 输出:")
Get-Content $errFile -Tail 15 -ErrorAction SilentlyContinue
exit 1
