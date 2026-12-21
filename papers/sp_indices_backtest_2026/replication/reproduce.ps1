# Offline revision 30 replay. Use a short -Work path outside OneDrive.
[CmdletBinding()]
param(
    [ValidateSet('Sources','Verify','Core','Models','Paper','All','Reprice')]
    [string]$Mode = 'Core',
    [string]$Private = (Join-Path $PSScriptRoot 'desktop_replay'),
    [string]$Work = (Join-Path $env:LOCALAPPDATA 'SP30'),
    [ValidateRange(1,64)][int]$Workers = 4
)
$ErrorActionPreference = 'Stop'
$kit = Join-Path $PSScriptRoot 'portable'
$base = Join-Path $env:APPDATA 'uv\python\cpython-3.12-windows-x86_64-none\python.exe'
if (!(Test-Path -LiteralPath $base)) { throw 'Install uv-managed x64 CPython 3.12 with uv python install 3.12.' }
$workRoot = [IO.Path]::GetFullPath($Work)
$study = Join-Path $workRoot 'study'
$root = 'C:\Python\StochVolModelsCheck312'
function Invoke-StudyProcess {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE) { throw "$Program failed with status $LASTEXITCODE" }
}
Invoke-StudyProcess $base @('-IB','-c','import sys; assert sys.version_info[:2]==(3,12) and sys.maxsize>2**32; print(sys.version,sys.prefix)')
$prepare = @('-IBu',(Join-Path $kit 'prepare.py'))
if ($Mode -ne 'Sources') { $prepare += @('--work',$workRoot,'--private',[IO.Path]::GetFullPath($Private)) }
Invoke-StudyProcess $base $prepare
if ($Mode -in 'Sources','Verify') { return }
if ($Mode -in 'All','Paper') {
    foreach ($tool in 'pdflatex','pdftotext','pdftoppm') { $null = Get-Command $tool -ErrorAction Stop }
}
$uvCommand = Get-Command uv.exe -ErrorAction SilentlyContinue
$uv = if ($uvCommand) {$uvCommand.Source} else {'C:\Python\ArturSepp312\Scripts\uv.exe'}
if (!(Test-Path -LiteralPath $uv)) { throw 'Place uv.exe on PATH.' }
if (!(Test-Path -LiteralPath 'C:\Python')) { throw 'Create C:\Python for the temporary clean installation.' }
$dest = Join-Path $workRoot ('run-' + [guid]::NewGuid().ToString('N').Substring(0,10))
$null = New-Item -ItemType Directory -Path $dest
Write-Output "Private output directory $dest"
$roles = switch ($Mode) {
    'Core' { 'bridge'; 'report' }
    'Models' { 'fit'; 'frontier' }
    'Paper' { 'report' }
    'All' { 'bridge'; 'fit'; 'frontier'; 'report' }
    'Reprice' { 'bridge' }
}
$variables = @{
    UV_PROJECT_ENVIRONMENT=$root; UV_NO_PROGRESS='1'; UV_OFFLINE='1'
    MKL_NUM_THREADS='1'; OPENBLAS_NUM_THREADS='1'; NUMBA_NUM_THREADS='1'; OMP_NUM_THREADS='1'
    MPLBACKEND='Agg'; MPLCONFIGDIR=(Join-Path $dest 'mpl'); NUMBA_CACHE_DIR=(Join-Path $dest 'numba')
}
$prior = @{}
$before = @(Get-ChildItem -LiteralPath C:\Python -Directory | Select-Object -ExpandProperty Name)
try {
    foreach ($name in $variables.Keys) {
        $prior[$name] = [Environment]::GetEnvironmentVariable($name,'Process')
        [Environment]::SetEnvironmentVariable($name,$variables[$name],'Process')
    }
    foreach ($role in $roles) {
        if (Test-Path -LiteralPath $root) { throw "$root is occupied. Existing files were left untouched." }
        $lock = Join-Path $kit "$role.txt"
        $wh = Join-Path $study 'replication\whole_paper\wheels'
        $python = Join-Path $root 'Scripts\python.exe'
        $token = [guid]::NewGuid().ToString()
        $marker = Join-Path $root 'study-owner'
        $null = New-Item -ItemType Directory -Path $root
        Set-Content -LiteralPath $marker -Value $token
        try {
            Write-Output "Installing $role from the locked offline wheels"
            Invoke-StudyProcess $base @('-IB','-m','venv','--without-pip',$root)
            $options = @('pip','install','--offline','--no-index','--no-deps','--no-cache','--require-hashes',
                         '--link-mode','copy','--python',$python,'--find-links',$wh,'-r',$lock,'--quiet')
            if ($role -eq 'bridge') {
                $options += @('--find-links',(Join-Path $study 'editions\20261206_upper_bridge\wheels'))
            }
            Invoke-StudyProcess $uv $options
            Invoke-StudyProcess $uv @('pip','check','--offline','--python',$python)
            Invoke-StudyProcess $python @('-IBu',(Join-Path $kit 'run.py'),$role,$study,$dest,$Mode,$Workers)
        } finally {
            $item = Get-Item -LiteralPath $root
            if ($item.FullName -ne 'C:\Python\StochVolModelsCheck312' -or $item.LinkType -or
                (Get-Content -LiteralPath $marker) -ne $token) { throw "Refusing cleanup. Check $root ownership." }
            if (Get-ChildItem -LiteralPath $root -Force -Recurse -Attributes ReparsePoint) { throw "Unexpected link in $root" }
            if (Get-Process -Name python,pythonw -ErrorAction SilentlyContinue | Where-Object { $_.Path -like 'C:\Python\StochVolModelsCheck312\*' }) {
                throw "Interpreter still running in $root"
            }
            Remove-Item -LiteralPath 'C:\Python\StochVolModelsCheck312' -Recurse -Force
        }
    }
    Write-Output "Verified $Mode. Results in $dest"
} finally {
    foreach ($name in $prior.Keys) { [Environment]::SetEnvironmentVariable($name,$prior[$name],'Process') }
    $after = @(Get-ChildItem -LiteralPath C:\Python -Directory | Select-Object -ExpandProperty Name)
    if (Compare-Object $before $after) { throw 'Check the changed C:\Python directory inventory' }
}
