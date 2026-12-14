$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$commit = 'f2a5da7254dd8721c67af88935448150e75cb853'
$revision = '24af681c6be59f85cca8213a898de2e0b854ea04'
$uv = Join-Path $HOME '.local\bin\uv.exe'
if (-not (Test-Path -LiteralPath $uv)) { $uv = (Get-Command uv -ErrorAction Stop).Source }
$env:UV_PROJECT_ENVIRONMENT = Join-Path $HOME '.cache\freedom-jam\env'
$env:UV_HTTP_TIMEOUT = '300'
$env:PYTHONUTF8 = '1'
if (-not (Test-Path -LiteralPath '.local\ace')) {
    git init .local/ace
    if ($LASTEXITCODE) { throw 'Failed to initialize the ACE Music source directory.' }
}
if (-not (Test-Path -LiteralPath '.local\ace\.git')) {
    throw 'Expected a separate Git repository in .local/ace.'
}
# Retry an interrupted first fetch without checking out over an existing revision.
git -C .local/ace rev-parse --verify --quiet HEAD | Out-Null
if ($LASTEXITCODE -eq 1) {
    git -C .local/ace fetch --depth=1 https://github.com/ACE-Music/ACE-Music-V1-Flash.git $commit
    if ($LASTEXITCODE) { throw 'Failed to fetch the ACE Music source.' }
    git -C .local/ace checkout --detach FETCH_HEAD
    if ($LASTEXITCODE) { throw 'Failed to check out the ACE Music source.' }
}
if ((git -C .local/ace rev-parse HEAD) -ne $commit) { throw 'Unexpected ACE Music revision in .local/ace.' }
& $uv sync --project .local/ace --frozen --extra vllm --python 3.13
if ($LASTEXITCODE) { throw 'Failed to sync the inference environment.' }
$python = Join-Path $env:UV_PROJECT_ENVIRONMENT 'Scripts\python.exe'
& $python -c "from huggingface_hub import snapshot_download; snapshot_download('ACE-Music/ACE-Music-V1-Flash',revision='$revision',local_dir='.local/models',allow_patterns=['lm-int8/*','dit/*','decoder/*','LICENSE*','NOTICE*'])"
if ($LASTEXITCODE) { throw 'Failed to fetch model weights.' }
Write-Output 'Ready. Run .\start.ps1'
