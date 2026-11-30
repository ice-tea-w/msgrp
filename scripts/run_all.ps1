#requires -Version 5.1
<#
.SYNOPSIS
    完整运行一次 MSGRP 流水线（从实体生成 → 方案 → 搜索 → 实验 → 消融 → 认证）。

.DESCRIPTION
    每一步都会打印标题与耗时；任何一步返回非零退出码就立即停止。
    用 -SkipSlow 跳过两个最慢的步骤（多算法实验与接缝消融）。

.EXAMPLE
    pwsh scripts/run_all.ps1
    pwsh scripts/run_all.ps1 -SkipSlow
#>
param(
    [switch]$SkipSlow
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src"
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Join-Path $PSScriptRoot "..")

New-Item -ItemType Directory -Force results/run | Out-Null

$script:StepIndex = 0
$script:Timings = @()

function Invoke-Step {
    param([string]$Title, [scriptblock]$Body)
    $script:StepIndex += 1
    Write-Host ""
    Write-Host ("===== [{0}] {1} =====" -f $script:StepIndex, $Title) -ForegroundColor Cyan
    $watch = [System.Diagnostics.Stopwatch]::StartNew()
    & $Body
    $code = $LASTEXITCODE
    $watch.Stop()
    if ($code -ne 0) {
        Write-Host ("FAILED [{0}] {1} (exit {2})" -f $script:StepIndex, $Title, $code) -ForegroundColor Red
        exit $code
    }
    $script:Timings += [pscustomobject]@{ Step = $Title; Seconds = [math]::Round($watch.Elapsed.TotalSeconds, 1) }
    Write-Host ("     耗时 {0:N1}s" -f $watch.Elapsed.TotalSeconds) -ForegroundColor DarkGray
}

Write-Host "MSGRP 完整运行" -ForegroundColor Green
Write-Host ("  仓库根目录 : {0}" -f (Get-Location))
Write-Host ("  Python     : {0}" -f (python --version 2>&1))
Write-Host ("  SkipSlow   : {0}" -f $SkipSlow)

# ---------------------------------------------------------------- 0. 环境
Invoke-Step "0. 注册表自省（11 个策略族）" {
    python -m msgrp registries
}

# ---------------------------------------------------------------- 1. 实体生成
Invoke-Step "1. 生成标准数据集套件（data/*.json + index.json）" {
    python scripts/generate_datasets.py
}

Invoke-Step "1b. 生成一次性抓取实例（60 零件 / 5 组 x 12 吸盘）" {
    python -m msgrp gen --config configs/instance_one_pass_60.json --out data/one_pass_60.json
}

Invoke-Step "1c. 查看实例（结构校验）" {
    python -m msgrp describe --instance data/one_pass_60.json
}

# ---------------------------------------------------------------- 2. 单个方案
Invoke-Step "2. 出一个基线方案 + no_home 下界 + 独立复算 + 接缝图" {
    python -m msgrp plan --instance data/one_pass_60.json `
        --regime no_home --clusterer cluster_blocks --bound no_home_mst `
        --out results/run/plan.json --plot-seams results/run/plan_seams.png --seam-u2 2
}

# ---------------------------------------------------------------- 3. 搜索
Invoke-Step "3. 单算法搜索（boundary_stitched，300 次评估）" {
    python -m msgrp search --instance data/one_pass_60.json `
        --regime no_home --clusterer cluster_blocks `
        --algorithm boundary_stitched --params '{u=4, max_sweeps=6}' `
        --evals 300 --seeds 0 1 --out results/run/search.json
}

Invoke-Step "3b. 基线搜索（同一实例/预算，nearest_neighbour）" {
    python -m msgrp search --instance data/one_pass_60.json `
        --regime no_home --clusterer cluster_blocks `
        --algorithm nearest_neighbour --evals 300 --seeds 0 1 `
        --out results/run/search_baseline.json
}

# ---------------------------------------------------------------- 4. 实验
Invoke-Step "4. 冒烟实验（含逐解校验；任一解校验失败即非零退出）" {
    python scripts/run_experiment.py configs/experiment_smoke.json --out-dir results/run/smoke
}

if (-not $SkipSlow) {
    Invoke-Step "5. 横向对比实验（4 算法 x 3 种子 x 200 评估）" {
        python -m msgrp experiment --config configs/experiment_boundary.json
    }

    Invoke-Step "6. 接缝消融（四臂 x 2 种子 x 120 评估）" {
        python scripts/study_seams.py --evals 120 --seeds 0 1 --plot results/run/seams_study.png
    }
}
else {
    Write-Host ""
    Write-Host "（-SkipSlow：跳过第 5、6 步）" -ForegroundColor Yellow
}

# ---------------------------------------------------------------- 7. 逐步改进
Invoke-Step "7. 接缝零件选择逐步改进（每步留图）" {
    python scripts/study_seam_steps.py --evals 300 --seed 0
}

Invoke-Step "8. 端点策略对照（frozen/free + 簇心空间）" {
    python scripts/compare_endpoint_policy.py --evals 300 --seed 0 --sweeps 6
}

# ---------------------------------------------------------------- 9. 图与认证
Invoke-Step "9. 重新生成流水线流程图" {
    python scripts/draw_pipeline_flow.py
}

Invoke-Step "10. 单元测试全套" {
    python -m unittest
}

Invoke-Step "11. 框架自认证（5 项）" {
    python scripts/verify_framework.py
}

# ---------------------------------------------------------------- 汇总
Write-Host ""
Write-Host "===== 完成：各步骤耗时 =====" -ForegroundColor Green
$script:Timings | Format-Table -AutoSize
Write-Host ("总耗时 {0:N1}s" -f (($script:Timings | Measure-Object -Property Seconds -Sum).Sum))
Write-Host ""
Write-Host "关键产物：" -ForegroundColor Green
@(
    "data/one_pass_60.json",
    "results/run/plan.json",
    "results/run/plan_seams.png",
    "results/run/search.json",
    "results/run/search.solution.json",
    "results/run/search_baseline.json",
    "results/run/smoke/smoke.json",
    "results/boundary/boundary_vs_baseline.json",
    "results/run/seams_study.png",
    "results/seam_steps/summary.json",
    "results/endpoint_policy/summary.json",
    "docs/pipeline_flow.png",
    "docs/boundary_search_flow.png"
) | ForEach-Object {
    if (Test-Path $_) {
        Write-Host ("  OK   {0}" -f $_)
    }
    else {
        Write-Host ("  --   {0}（本次跳过）" -f $_) -ForegroundColor DarkGray
    }
}

exit 0
