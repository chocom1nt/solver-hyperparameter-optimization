[CmdletBinding()]
param(
    [ValidateSet('Help','Install','InstallDev','Test','TestCoverage','Lint','Format',
        'DocsBuild','DocsBuildFull','DocsBuildBody','DocsClean','Download','Dataset',
        'Catalog','Baseline','Grid','Optuna','Build','Clean')]
    [string]$Task = 'Help',
    [switch]$SkipDownload,
    [switch]$IncludeGrid,
    [int]$OptunaTrials = 40,
    [int]$ExperimentTasks = 20,
    [double]$ExperimentTimeLimit = 300,
    [int]$ExperimentRepetitions = 3,
    [ValidateSet('random','smallest')][string]$TaskSelection = 'random'
)

$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $Root

$Python = if (Test-Path '.venv/Scripts/python.exe') {
    (Resolve-Path '.venv/Scripts/python.exe').Path
} else { 'python' }

function Invoke-Checked {
    param([Parameter(Mandatory)][string]$File, [string[]]$Arguments = @())
    Write-Host "`n> $File $($Arguments -join ' ')" -ForegroundColor Cyan
    & $File @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Команда завершилась с кодом $LASTEXITCODE : $File"
    }
}
function Invoke-Python { param([string[]]$Arguments) Invoke-Checked -File $Python -Arguments $Arguments }
function Invoke-Script { param([string]$Path, [string[]]$Arguments = @()) Invoke-Python -Arguments (@($Path) + $Arguments) }
function Invoke-DocsClean {
    $tex = Join-Path $Root 'docs/latex/thesis'
    if (Get-Command latexmk -ErrorAction SilentlyContinue) {
        Push-Location $tex
        try { & latexmk -C; if ($LASTEXITCODE -ne 0) { throw 'latexmk -C завершился с ошибкой' } }
        finally { Pop-Location }
    }
    if (Test-Path 'artifacts/pdf') { Remove-Item 'artifacts/pdf' -Recurse -Force }
}

switch ($Task) {
    Help {
        @'
Команды проекта (PowerShell 7):
  Install          установка основных зависимостей
  InstallDev       установка средств разработки, SCIP и HiGHS
  Test             запуск тестов
  TestCoverage     тесты с отчётом покрытия
  DocsBuild        PDF начиная с оглавления
  DocsBuildFull    PDF с титульными листами
  Download         загрузка и распаковка MIPLIB 2017
  Dataset          извлечение признаков и разбиение коллекции
  Baseline         базовые эксперименты SCIP
  Grid             ограниченный перебор параметров
  Optuna           подбор параметров Optuna

Параметры эксперимента: -ExperimentTasks 3 -ExperimentTimeLimit 20
-ExperimentRepetitions 1 -TaskSelection smallest
  Build            Download + Dataset + Baseline + Optuna

Можно вызывать напрямую: pwsh -NoProfile -File scripts/tasks.ps1 -Task Test
Для полного цикла: pwsh -NoProfile -File scripts/tasks.ps1 -Task Build -IncludeGrid
'@ | Write-Host
    }
    Install { Invoke-Python @('-m','pip','install','-e','.') }
    InstallDev { Invoke-Python @('-m','pip','install','-e','.[dev,scip,highs,notebooks]') }
    Test { Invoke-Python @('-m','pytest','-q') }
    TestCoverage { Invoke-Python @('-m','pytest','--cov=milp_tuner','--cov-report=term-missing') }
    Lint { Invoke-Python @('-m','ruff','check','src','experiments','scripts','tests') }
    Format {
        Invoke-Python @('-m','ruff','check','--fix','src','experiments','scripts','tests')
        Invoke-Python @('-m','ruff','format','src','experiments','scripts','tests')
    }
    DocsBuild { Invoke-Script 'scripts/build_latex.py' @('--from-toc','--output','artifacts/pdf/coursework-report-from-toc.pdf') }
    DocsBuildFull { Invoke-Script 'scripts/build_latex.py' @('--output','artifacts/pdf/coursework-report-full.pdf') }
    DocsBuildBody { Invoke-Script 'scripts/build_latex.py' @('--no-frontmatter','--output','artifacts/pdf/coursework-report-body.pdf') }
    DocsClean { Invoke-DocsClean }
    Download { Invoke-Script 'scripts/download_miplib.py' @('--download','--refresh-manifest') }
    Dataset { Invoke-Script 'scripts/prepare_dataset.py' @('--family-csv','data/metadata/miplib2017_groups.csv') }
    Catalog { Invoke-Script 'scripts/export_scip_parameters.py' }
    Baseline { Invoke-Script 'experiments/run_grid.py' @('--config','experiments/configs/baseline.yaml','--tasks',"$ExperimentTasks",'--task-selection',"$TaskSelection",'--time-limit',"$ExperimentTimeLimit",'--repetitions',"$ExperimentRepetitions") }
    Grid { Invoke-Script 'experiments/run_grid.py' @('--config','experiments/configs/default.yaml','--method','grid','--max-configs','12','--tasks',"$ExperimentTasks",'--task-selection',"$TaskSelection",'--time-limit',"$ExperimentTimeLimit",'--repetitions',"$ExperimentRepetitions") }
    Optuna { Invoke-Script 'experiments/run_optuna.py' @('--config','experiments/configs/optuna.yaml','--trials',"$OptunaTrials",'--tasks',"$ExperimentTasks",'--task-selection',"$TaskSelection",'--time-limit',"$ExperimentTimeLimit",'--seed','42') }
    Build {
        if (-not $SkipDownload) { Invoke-Script 'scripts/download_miplib.py' @('--download','--refresh-manifest') }
        Invoke-Script 'scripts/prepare_dataset.py' @('--family-csv','data/metadata/miplib2017_groups.csv')
        Invoke-Script 'scripts/export_scip_parameters.py'
        Invoke-Script 'experiments/run_grid.py' @('--config','experiments/configs/baseline.yaml','--tasks',"$ExperimentTasks",'--task-selection',"$TaskSelection",'--time-limit',"$ExperimentTimeLimit",'--repetitions',"$ExperimentRepetitions")
        if ($IncludeGrid) { Invoke-Script 'experiments/run_grid.py' @('--config','experiments/configs/default.yaml','--method','grid','--max-configs','12','--tasks',"$ExperimentTasks",'--task-selection',"$TaskSelection",'--time-limit',"$ExperimentTimeLimit",'--repetitions',"$ExperimentRepetitions") }
        Invoke-Script 'experiments/run_optuna.py' @('--config','experiments/configs/optuna.yaml','--trials',"$OptunaTrials",'--tasks',"$ExperimentTasks",'--task-selection',"$TaskSelection",'--time-limit',"$ExperimentTimeLimit",'--seed','42')
        Write-Host 'Полный цикл подготовки и экспериментов завершён.' -ForegroundColor Green
    }
    Clean {
        Invoke-DocsClean
        Get-ChildItem -Path $Root -Directory -Recurse -Force -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -in @('__pycache__','.pytest_cache','.ruff_cache') } |
            Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    }
}
