param(
    [int]$Seed = 42,
    [string]$RunName = "baseline"
)

$ErrorActionPreference = "Stop"
$RepoWin = (Resolve-Path $PSScriptRoot).Path
$Drive = $RepoWin.Substring(0, 1).ToLower()
$Rest = $RepoWin.Substring(2).Replace("\", "/")
$RepoWsl = "/mnt/$Drive$Rest"

$TmpWin = Join-Path $env:TEMP "run_bc_ml_wsl.sh"
$TmpDrive = $TmpWin.Substring(0, 1).ToLower()
$TmpRest = $TmpWin.Substring(2).Replace("\", "/")
$TmpWsl = "/mnt/$TmpDrive$TmpRest"

$BashScript = @"
#!/usr/bin/env bash
set -euo pipefail
export PATH="`$HOME/.local/bin:`$PATH"
rm -rf ~/breast-cancer-ml
git clone --branch task1 "$RepoWsl" ~/breast-cancer-ml
cd ~/breast-cancer-ml
uv sync --locked
uv run --locked python -m bc_lab.prepare_data
bash scripts/run.sh data/breast_cancer.csv $Seed results/$RunName
"@

$BashScript = $BashScript -replace "`r`n", "`n"
[System.IO.File]::WriteAllText($TmpWin, $BashScript, (New-Object System.Text.UTF8Encoding $false))

wsl -d Ubuntu -e bash "$TmpWsl"
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
