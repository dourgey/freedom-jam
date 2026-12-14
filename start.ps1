param([int]$Port = 8765)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$bin = Join-Path $HOME '.cache\freedom-jam\env\Scripts'
$python = Join-Path $bin 'python.exe'
if (-not (Test-Path -LiteralPath $python) -or -not (Test-Path -LiteralPath '.local\models\dit\weights.safetensors')) {
    throw 'Run .\setup.ps1 once to install the local ACE Music engine.'
}
$env:PYTHONUTF8 = '1'
$env:Path = "$bin;$env:Path"
& $python -u server.py --port $Port
