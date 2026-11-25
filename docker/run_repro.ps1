[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$PackageDir,
    [Parameter(Mandatory=$true)][string]$TestZip,
    [string]$OutputDir = (Join-Path (Get-Location) 'repro-out'),
    [string]$ImageTag = 'aic-sf26-repro:torch2.6.0-cu118',
    [ValidateRange(0,64)][int]$Workers = 8,
    [ValidateRange(1,1024)][int]$Batch = 48,
    [switch]$Cpu,
    [switch]$Smoke
)
$ErrorActionPreference = 'Stop'
$packagePath = (Resolve-Path -LiteralPath $PackageDir).ProviderPath
$testPath = (Resolve-Path -LiteralPath $TestZip).ProviderPath
if (-not (Test-Path -LiteralPath $packagePath -PathType Container)) { throw 'PackageDir must be a directory' }
if (-not (Test-Path -LiteralPath $testPath -PathType Leaf)) { throw 'TestZip must be a file' }
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
$outputPath = (Resolve-Path -LiteralPath $OutputDir).ProviderPath
$verifyPath = Join-Path $PSScriptRoot 'verify_in_container.sh'
$checkerPath = Join-Path $PSScriptRoot 'check_reproduction.py'
if (-not (Test-Path -LiteralPath $verifyPath) -or -not (Test-Path -LiteralPath $checkerPath)) { throw 'Missing companion verification scripts' }
$deviceName = if ($Cpu) { 'cpu' } else { 'cuda' }
$smokeFlag = if ($Smoke) { '1' } else { '0' }
$dockerArguments = @('run','--rm','--pull=never','--network','none','--read-only',
    '--tmpfs','/tmp:rw,size=1g','--shm-size=2g',
    '-e','CUDA_CACHE_PATH=/tmp/nv-cache',
    '-e',"DEVICE=$deviceName",'-e',"WORKERS=$Workers",'-e',"BATCH=$Batch",'-e',"SMOKE=$smokeFlag",
    '--mount',"type=bind,source=$packagePath,target=/work,readonly",
    '--mount',"type=bind,source=$testPath,target=/data/test.zip,readonly",
    '--mount',"type=bind,source=$outputPath,target=/out",
    '--mount',"type=bind,source=$verifyPath,target=/opt/verify.sh,readonly",
    '--mount',"type=bind,source=$checkerPath,target=/opt/check_reproduction.py,readonly")
if (-not $Cpu) { $dockerArguments += @('--gpus','all') }
$dockerArguments += @($ImageTag,'bash','/opt/verify.sh')
& docker @dockerArguments
if ($LASTEXITCODE -ne 0) { throw "Docker reproduction failed: exit $LASTEXITCODE" }
