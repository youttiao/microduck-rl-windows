# HY-Motion 1.0 本地封装 —— 腾讯混元文生 3D 人体骨骼动作
#
# 用法:
#   .\hymotion.ps1 verify                    # 环境自检 (torch/cuda/权重/显存)
#   .\hymotion.ps1 infer  [选项]             # 文生动作, 批量跑提示词
#   .\hymotion.ps1 serve  [选项]             # 起 gradio 网页界面
#   .\hymotion.ps1 bench  [选项]             # 显存/速度基准 + 量化精度对比
#
# 选项 (infer/serve/bench):
#   -Bits 4|8|bf16    文本编码器量化精度, 默认 4 (int4)
#   -Model lite|full  动作模型, 默认 lite (0.46B); full 是 1.0B
#   -Prompts <dir>    提示词目录 (.txt 每行一条, 格式 "文本#帧数"), 默认用自带的
#   -Out <dir>        输出目录, 默认 D:\duck\runs\hymotion\<bits>bit
#   -Seeds <n>        每条提示词生成几个种子, 默认 1
#
# 约定:
#   - 代码在 D:\duck\src\HY-Motion-1.0, 权重在 D:\duck\models\hymotion\ckpts
#     (权重单独放, 别塞进代码目录)
#   - 解释器用独立 venv D:\duck\venvs\hymotion, 不动 microduck_rl 那套环境
#   - 量化靠本仓库里自己实现的纯 torch weight-only 量化 (hymotion/network/text_encoders/
#     quant_llm.py), 不需要 bitsandbytes 的原生扩展

param(
    [Parameter(Position = 0)]
    [string]$Command = 'verify',

    [string]$Bits = '4',
    [string]$Model = 'lite',
    [string]$Prompts = '',
    [string]$Out = '',
    [int]$Seeds = 1
)

$ErrorActionPreference = 'Stop'

$Repo      = 'D:\duck\src\HY-Motion-1.0'
$Weights   = 'D:\duck\models\hymotion\ckpts'
$Python    = 'D:\duck\venvs\hymotion\Scripts\python.exe'
$RepoCopy  = 'D:\duck\repos\HY-Motion-1.0'

function Write-Step($msg) { Write-Host "==> $msg" -ForegroundColor Cyan }

function Resolve-Quant {
    switch ($Bits) {
        '4'   { return 'int4' }
        '8'   { return 'int8' }
        'bf16'{ return '' }          # 空 = 不量化, 需要 16GB 显存
        default { throw "不支持的精度: $Bits (可选 4 / 8 / bf16)" }
    }
}

function Get-ModelDir {
    if ($Model -eq 'full') { return "$Weights\tencent\HY-Motion-1.0" }
    return "$Weights\tencent\HY-Motion-1.0-Lite"
}

function Get-OutDir {
    if ($Out) { return $Out }
    $tag = if ($Bits -eq 'bf16') { 'bf16' } else { "$($Bits)bit" }
    return "D:\duck\runs\hymotion\$tag"
}

function Set-HyEnv {
    $env:HY_MOTION_LLM_QUANT    = (Resolve-Quant)
    $env:HY_MOTION_QWEN_PATH     = "$Weights\Qwen3-8B"
    $env:HY_MOTION_CLIP_PATH     = "$Weights\clip-vit-large-patch14"
    $env:HY_MOTION_BODY_MODEL    = "$Repo\scripts\gradio\static\assets\dump_wooden"
    $env:PYTHONPATH              = $Repo
}

function Test-Setup {
    if (-not (Test-Path $Python)) { throw "找不到解释器: $Python" }
    if (-not (Test-Path (Get-ModelDir))) { throw "找不到模型权重: $(Get-ModelDir)" }
    if (-not (Test-Path "$Weights\Qwen3-8B")) { throw "找不到 Qwen3-8B: $Weights\Qwen3-8B" }
}

switch ($Command.ToLower()) {

    'verify' {
        Test-Setup
        Write-Step 'Python / torch'
        & $Python -c "import torch,sys; print('python', sys.version.split()[0]); print('torch', torch.__version__, 'cuda', torch.version.cuda); print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'); print('capability', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else '-')"
        Write-Step '显存'
        & nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
        Write-Step '权重'
        Get-ChildItem $Weights -Directory | ForEach-Object {
            $sz = (Get-ChildItem $_.FullName -Recurse -File | Measure-Object Length -Sum).Sum / 1GB
            "{0,-28} {1,8:N2} GB" -f $_.Name, $sz
        }
        Write-Step '代码改动 (相对上游)'
        if (Test-Path "$RepoCopy\hymotion\network\text_encoders\quant_llm.py") {
            Write-Host '  本地多出来的: hymotion/network/text_encoders/quant_llm.py (纯 torch 量化)'
        }
        Write-Host "  代码目录: $Repo"
        Write-Host "  权重目录: $Weights"
    }

    'infer' {
        Test-Setup
        Set-HyEnv
        $args = @(
            'local_infer.py',
            '--model_path', (Get-ModelDir),
            '--num_seeds', $Seeds,
            '--output_dir', (Get-OutDir),
            '--disable_rewrite',
            '--disable_duration_est'
        )
        if ($Prompts) { $args += @('--input_text_dir', $Prompts) }
        Write-Step "生成动作 (quant=$($env:HY_MOTION_LLM_QUANT) model=$Model seeds=$Seeds)"
        Push-Location $Repo
        try { & $Python @args } finally { Pop-Location }
    }

    'serve' {
        Test-Setup
        Set-HyEnv
        Write-Step '启动 gradio (http://localhost:7860)'
        Push-Location $Repo
        try { & $Python 'gradio_app.py' } finally { Pop-Location }
    }

    'bench' {
        Test-Setup
        Set-HyEnv
        Write-Step "基准测试 (quant=$($env:HY_MOTION_LLM_QUANT))"
        & $Python "$Repo\tools\bench_quant.py" --repo $Repo --bits $Bits
    }

    default {
        throw "未知命令: $Command (可选 verify / infer / serve / bench)"
    }
}
