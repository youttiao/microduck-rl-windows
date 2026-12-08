# SOMA Retargeter 本地封装 —— NVIDIA/soma-retargeter v0.2.0
#
# 用法:
#   .\soma_retarget.ps1 verify                     # 环境自检 (python / warp cuda / 机器人清单)
#   .\soma_retarget.ps1 batch [robot] [bvh_dir]     # 无头批处理, 默认 unitree_g1
#   .\soma_retarget.ps1 gui [robot]                 # 打开交互式 GL 窗口
#   .\soma_retarget.ps1 compare <robot>             # 本地输出 vs 仓库自带参考 CSV
#   .\soma_retarget.ps1 optimize [motion_dir]       # IK 权重优化器 (交互式)
#
# 约定:
#   - 所有命令都在仓库根目录执行 (uv 需要在项目里跑)
#   - 输出统一落在 D:\duck\runs\soma-retargeter\<robot>\
#   - 配置模板在 D:\duck\repos\soma-retargeter\local-configs\

param(
    [Parameter(Position = 0)]
    [string]$Command = 'verify',

    [Parameter(Position = 1)]
    [string]$Robot = 'unitree_g1',

    [Parameter(Position = 2)]
    [string]$InputDir = ''
)

$ErrorActionPreference = 'Stop'

$Repo      = 'D:\duck\repos\soma-retargeter'
$RunRoot   = 'D:\duck\runs\soma-retargeter'
$ConfigDir = Join-Path $Repo 'local-configs'
$ComparePy = 'D:\duck\setup\compare_retarget_csv.py'

$KnownRobots = @('unitree_g1', 'unitree_h2', 'booster_t1', 'agibot_x2ultra', 'agibot-a3t3', 'microduck')

function Write-Step($msg) { Write-Host "==> $msg" -ForegroundColor Cyan }

function Test-Repo {
    if (-not (Test-Path $Repo)) {
        throw "找不到仓库: $Repo —— 先 clone 再跑"
    }
    Push-Location $Repo
}

function New-BatchConfig {
    param(
        [string]$TargetRobot,
        [string]$ImportDir,
        [string]$ExportDir,
        [int]$BatchSize = 100
    )
    $cfg = [ordered]@{
        import_folder                    = $ImportDir
        export_folder                    = $ExportDir
        batch_size                       = $BatchSize
        retargeter                       = 'Newton'
        retarget_source                  = 'soma'
        retarget_target                  = $TargetRobot
        retarget_source_facing_direction = 'Mujoco'
        # 项目级机器人目录 (assets/robotics) —— microduck / g1_regen 在这里,
        # 路径相对仓库根 (转换器的工作目录)
        extra_robot_paths                = @('assets/robotics')
    }
    $path = Join-Path $ConfigDir ("batch-$TargetRobot.json")
    $json = $cfg | ConvertTo-Json -Depth 5
    # 重要: Windows PowerShell 5.1 的 `Set-Content -Encoding UTF8` 会写 BOM,
    # 而上游 soma_retargeter 的 load_json 用纯 utf-8 读, 会报
    # "Unexpected UTF-8 BOM (decode using utf-8-sig)"。所以这里必须无 BOM 写盘。
    [System.IO.File]::WriteAllText($path, $json, (New-Object System.Text.UTF8Encoding($false)))
    return $path
}

switch ($Command.ToLower()) {

    'verify' {
        Test-Repo
        Write-Step 'Python 版本'
        uv run python --version
        Write-Step 'Warp / CUDA 设备'
        uv run python -c "import warp as wp; wp.init(); print(wp.get_devices())"
        Write-Step '已注册机器人 (含项目级 assets/robotics)'
        uv run python -c "from soma_retargeter.robotics.robot_registry import register_robots_path, list_available_targets; register_robots_path('assets/robotics'); print(', '.join(list_available_targets()))"
        Pop-Location
    }

    'batch' {
        Test-Repo
        if ($KnownRobots -notcontains $Robot) {
            throw "未知机器人 '$Robot'。可用: $($KnownRobots -join ', ')"
        }
        if (-not $InputDir) { $InputDir = 'assets/motions/bvh' }
        $export = Join-Path $RunRoot $Robot
        $cfg = New-BatchConfig -TargetRobot $Robot -ImportDir $InputDir -ExportDir $export
        Write-Step "批处理: $Robot  ($InputDir -> $export)"
        uv run python app/bvh_to_csv_converter.py --config $cfg
        Pop-Location
    }

    'gui' {
        Test-Repo
        if ($KnownRobots -notcontains $Robot) {
            throw "未知机器人 '$Robot'。可用: $($KnownRobots -join ', ')"
        }
        $cfg = New-BatchConfig -TargetRobot $Robot -ImportDir 'assets/motions/bvh' -ExportDir (Join-Path $RunRoot $Robot)
        Write-Step "交互式窗口: $Robot  (关窗口即可退出)"
        uv run python app/bvh_to_csv_converter.py --config $cfg --viewer gl
        Pop-Location
    }

    'compare' {
        Test-Repo
        $mine = Join-Path $RunRoot $Robot
        $ref  = Join-Path $Repo "assets/motions/csv/$Robot"
        if (-not (Test-Path $mine)) { throw "本地输出不存在: $mine" }
        Write-Step "对比 ${Robot}: 本地 vs 仓库参考"
        uv run python -I $ComparePy $mine $ref
        Pop-Location
    }

    'optimize' {
        Test-Repo
        if (-not $InputDir) { $InputDir = 'assets/motions/optimizer' }
        Write-Step "IK 权重优化器: $Robot  ($InputDir)"
        $cfg = Join-Path $ConfigDir "ik-optimizer-$Robot.json"
        if (-not (Test-Path $cfg)) { throw "缺少优化器配置: $cfg" }
        uv run python app/tools/ik_weight_optimizer.py --config $cfg
        Pop-Location
    }

    'genconfig' {
        # 重新生成某个机器人的 retarget 配置 (无头, 替代 GUI 配置器)
        Test-Repo
        $mapping = "D:\duck\setup\${Robot}_mapping.json"
        $out = $null
        foreach ($d in @('assets/robotics/pollen', 'assets/robotics/unitree', 'assets/robotics/booster', 'assets/robotics/agibot')) {
            $cand = Join-Path (Join-Path $Repo $d) $Robot
            if (Test-Path $cand) { $out = $cand; break }
        }
        if (-not $out) { throw "找不到 $Robot 的资源目录" }
        Write-Step "生成配置: $Robot -> $out"
        # 注意: switch 块里不要用反引号续行 (PowerShell 解析器会报错), 用参数数组展开
        $genArgs = @(
            '-I', 'D:\duck\setup\gen_soma_robot_config.py',
            '--robot', $Robot, '--out', $out, '--mapping', $mapping,
            '--xform', 'configurator', '--write'
        )
        uv run python @genArgs
        Pop-Location
    }

    'check' {
        # 输出体检: 限位饱和 / 根高度 / 速度 / NaN
        Test-Repo
        $csvDir = Join-Path $RunRoot $Robot
        if (-not (Test-Path $csvDir)) { throw "找不到输出目录: $csvDir (先跑 batch)" }
        # 在机器人资源目录里找 MJCF (取第一个 .xml)
        $mjcf = $null
        foreach ($d in @('pollen/microduck', 'unitree/g1', 'unitree/h2', 'booster/t1', 'agibot/x2', 'agibot/a3')) {
            $dir = Join-Path $Repo "assets/robotics/$d"
            if (Test-Path $dir) {
                $xml = Get-ChildItem -Path $dir -Recurse -Filter *.xml -ErrorAction SilentlyContinue |
                       Where-Object { $_.FullName -notmatch 'scene|apartment|room' } |
                       Sort-Object Length -Descending | Select-Object -First 1
                if ($xml) { $mjcf = $xml.FullName; break }
            }
        }
        if (-not $mjcf) { throw "找不到 $Robot 的 MJCF" }
        Write-Step "体检 ${Robot}: $csvDir"
        uv run python -I D:\duck\setup\check_retarget_output.py $csvDir $mjcf
        Pop-Location
    }

    default {
        throw "未知命令 '$Command'。可用: verify | batch | gui | compare | optimize"
    }
}
