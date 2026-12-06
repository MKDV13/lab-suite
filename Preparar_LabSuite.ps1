param(
    [Parameter(Mandatory = $true)]
    [string]$RepoUrl,

    [Parameter(Mandatory = $true)]
    [string]$TargetDir,

    [switch]$SkipShortcuts,

    [string]$DesktopDir = "",

    [switch]$ForcePipInstall,

    [switch]$NoSystemSearch
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

function Write-Step {
    param([string]$Message)
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Invoke-Native {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,

        [string[]]$Arguments = @(),

        [int[]]$AllowedExitCodes = @(0),

        [string]$ErrorContext = $FilePath
    )
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $FilePath @Arguments
        $rc = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $prevPref
    }
    if ($AllowedExitCodes -notcontains $rc) {
        throw "Falha ao executar '$ErrorContext' (codigo de saida $rc)."
    }
    return $rc
}

function Refresh-SessionPath {
    $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $userPath    = [Environment]::GetEnvironmentVariable("Path", "User")
    $itens = @()
    foreach ($bloco in @($machinePath, $userPath, $env:Path)) {
        if ($bloco) {
            $itens += ($bloco -split ";")
        }
    }
    $vistos = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    $limpos = New-Object 'System.Collections.Generic.List[string]'
    foreach ($p in $itens) {
        $t = $p.Trim()
        if ($t -and $vistos.Add($t)) {
            $limpos.Add($t)
        }
    }
    $env:Path = ($limpos -join ";")
}

function Test-CommandExists {
    param([string]$CommandName)
    return [bool](Get-Command $CommandName -ErrorAction SilentlyContinue)
}

function Install-WithWinget {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Id,

        [Parameter(Mandatory = $true)]
        [string]$Label,

        [Parameter(Mandatory = $true)]
        [string]$ManualUrl
    )
    if (-not (Test-CommandExists "winget")) {
        throw "O gerenciador 'winget' nao esta disponivel neste Windows. Instale $Label manualmente em $ManualUrl e rode este instalador novamente."
    }

    Write-Host "Instalando $Label via winget (escopo do usuario)..." -ForegroundColor Yellow
    $installed = $false
    try {
        Invoke-Native -FilePath "winget" -Arguments @(
            "install", "--id", $Id, "-e", "--source", "winget",
            "--scope", "user", "--accept-package-agreements", "--accept-source-agreements"
        ) -AllowedExitCodes @(0, -1978335189) -ErrorContext "winget install ($Label, escopo usuario)" | Out-Null
        $installed = $true
    }
    catch {
        Write-Host "[AVISO] Instalacao em escopo de usuario nao concluiu ($($_)). Tentando modo padrao..." -ForegroundColor Yellow
    }

    if (-not $installed) {
        try {
            Invoke-Native -FilePath "winget" -Arguments @(
                "install", "--id", $Id, "-e", "--source", "winget",
                "--accept-package-agreements", "--accept-source-agreements"
            ) -AllowedExitCodes @(0, -1978335189) -ErrorContext "winget install ($Label)" | Out-Null
        }
        catch {
            throw "Nao foi possivel instalar $Label via winget. Instale manualmente em $ManualUrl e tente novamente. Detalhe: $_"
        }
    }

    Refresh-SessionPath
}

function Find-Git {
    param([bool]$AllowSystemSearch = $true)

    $cmd = Get-Command "git" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd -and $cmd.Source -and (Test-Path -LiteralPath $cmd.Source)) {
        return $cmd.Source
    }

    if ($AllowSystemSearch) {
        $caminhosGit = @(
            "$env:LocalAppData\Programs\Git\cmd\git.exe",
            "C:\Program Files\Git\cmd\git.exe",
            "C:\Program Files (x86)\Git\cmd\git.exe"
        )
        foreach ($g in $caminhosGit) {
            if ($g -and (Test-Path -LiteralPath $g)) {
                return $g
            }
        }
    }
    return $null
}

function Test-PythonExecutable {
    param(
        [Parameter(Mandatory = $true)]
        [string]$ExePath,

        [string[]]$ExtraArgs = @()
    )
    if (-not $ExePath) { return $null }
    if ($ExePath -match '\\WindowsApps\\python(\d+(\.\d+)?)?\.exe$') {
        return $null
    }

    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $rawOut = & $ExePath @ExtraArgs -c "import base64, sys; print(str(sys.version_info.major) + '.' + str(sys.version_info.minor) + '|' + base64.b64encode(sys.executable.encode('utf-8')).decode('ascii'))" 2>$null
        $rc = $LASTEXITCODE
    }
    catch {
        return $null
    }
    finally {
        $ErrorActionPreference = $prevPref
    }

    if ($rc -ne 0) { return $null }
    $linha = ($rawOut | ForEach-Object { [string]$_ } | Where-Object { $_.Trim() } | Select-Object -Last 1)
    if (-not $linha) { return $null }

    if ($linha.Trim() -match '^(\d+)\.(\d+)\|([A-Za-z0-9+/=]+)$') {
        $maj = [int]$matches[1]
        $min = [int]$matches[2]
        try {
            $realExe = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($matches[3])).Trim()
        }
        catch {
            return $null
        }
        if ($maj -lt 3 -or ($maj -eq 3 -and $min -lt 10)) {
            return $null
        }
        if ($realExe -match '\\WindowsApps\\' -or (-not (Test-Path -LiteralPath $realExe))) {
            return $null
        }
        return [PSCustomObject]@{
            Exe     = $realExe
            Version = "$maj.$min"
        }
    }
    return $null
}

function Find-RealPython {
    param([bool]$AllowSystemSearch = $true)

    foreach ($cmd in (Get-Command "python" -All -ErrorAction SilentlyContinue)) {
        if ($cmd.Source) {
            $ok = Test-PythonExecutable -ExePath $cmd.Source
            if ($ok) { return $ok }
        }
    }

    $pyLauncher = Get-Command "py" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($pyLauncher -and $pyLauncher.Source) {
        $ok = Test-PythonExecutable -ExePath $pyLauncher.Source -ExtraArgs @("-3")
        if ($ok) { return $ok }
    }

    if ($AllowSystemSearch) {
        $bases = @(
            "$env:LocalAppData\Programs\Python",
            $env:ProgramFiles,
            ${env:ProgramFiles(x86)}
        )
        $dirs = @()
        foreach ($b in $bases) {
            if ($b -and (Test-Path -LiteralPath $b)) {
                $dirs += Get-ChildItem -LiteralPath $b -Filter "Python3*" -Directory -ErrorAction SilentlyContinue
            }
        }
        $ordenados = $dirs | Sort-Object -Descending -Property @{
            Expression = {
                if ($_.Name -match '^Python3(\d+)') { [int]$matches[1] } else { 0 }
            }
        }
        foreach ($d in $ordenados) {
            $candExe = Join-Path $d.FullName "python.exe"
            if (Test-Path -LiteralPath $candExe) {
                $ok = Test-PythonExecutable -ExePath $candExe
                if ($ok) { return $ok }
            }
        }
    }
    return $null
}

function Stop-LabSuiteProcesses {
    param([Parameter(Mandatory = $true)][string]$DirPath)

    $normDir = $DirPath.TrimEnd("\")
    $pidArq  = Join-Path $normDir "suite.pid"
    $porta   = 8501
    $pidsAlvo = New-Object 'System.Collections.Generic.HashSet[int]'
    $pidDoArquivo = $null

    if (Test-Path -LiteralPath $pidArq) {
        $linhasPid = @(Get-Content -LiteralPath $pidArq -ErrorAction SilentlyContinue)
        if ($linhasPid.Count -ge 2 -and $linhasPid[1] -match '^\d+$') {
            $porta = [int]$linhasPid[1]
        }
        if ($linhasPid.Count -ge 1 -and $linhasPid[0] -match '^\d+$') {
            $pidCand = [int]$linhasPid[0]
            $infoPid = Get-CimInstance -ClassName Win32_Process -Filter ("ProcessId = " + $pidCand) -ErrorAction SilentlyContinue
            if ($infoPid) {
                $cl = [string]$infoPid.CommandLine
                $ep = [string]$infoPid.ExecutablePath
                $ehSuite = ($cl -match 'streamlit' -and $cl -match 'app\.py') -or
                           ($cl.IndexOf($normDir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) -or
                           ($ep.IndexOf($normDir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0)
                if ($ehSuite) {
                    $pidDoArquivo = $pidCand
                    $null = $pidsAlvo.Add($pidCand)
                }
            }
        }
    }

    $conns = Get-NetTCPConnection -LocalPort $porta -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        $ownId = [int]$c.OwningProcess
        $infoOwn = Get-CimInstance -ClassName Win32_Process -Filter ("ProcessId = " + $ownId) -ErrorAction SilentlyContinue
        if ($infoOwn) {
            $cl = [string]$infoOwn.CommandLine
            $ep = [string]$infoOwn.ExecutablePath
            $matchDir = ($cl.IndexOf($normDir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) -or
                        ($ep.IndexOf($normDir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) -or
                        ($null -ne $pidDoArquivo -and $ownId -eq $pidDoArquivo)
            if (($cl -match 'streamlit' -and $cl -match 'app\.py') -and $matchDir) {
                $null = $pidsAlvo.Add($ownId)
            }
        }
    }

    $procs = Get-CimInstance -ClassName Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe' OR Name = 'streamlit.exe' OR Name = 'cmd.exe'" -ErrorAction SilentlyContinue
    foreach ($pr in $procs) {
        $procId = [int]$pr.ProcessId
        if ($procId -eq $PID) { continue }
        $cl = [string]$pr.CommandLine
        $ep = [string]$pr.ExecutablePath
        if ($cl -and $cl.IndexOf("Preparar_LabSuite", [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
            continue
        }
        $inDir = ($cl.IndexOf($normDir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) -or
                 ($ep.IndexOf($normDir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0)
        if ($inDir) {
            $null = $pidsAlvo.Add($procId)
        }
    }

    $killedAny = $false
    $prevPrefKill = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        foreach ($idKill in $pidsAlvo) {
            if (Get-Process -Id $idKill -ErrorAction SilentlyContinue) {
                & taskkill.exe /PID $idKill /T /F *> $null
                $killedAny = $true
            }
        }
    }
    finally {
        $ErrorActionPreference = $prevPrefKill
    }
    if ($killedAny) {
        Start-Sleep -Milliseconds 800
    }
    if (Test-Path -LiteralPath $pidArq) {
        Remove-Item -LiteralPath $pidArq -Force -ErrorAction SilentlyContinue
    }
}

function Test-RequirementsSatisfied {
    param(
        [Parameter(Mandatory = $true)][string]$PythonExe,
        [Parameter(Mandatory = $true)][string]$ReqPath
    )
    $chkPy = Join-Path $env:TEMP ("labsuite_chk_deps_" + $PID + ".py")
    $codigo = @'
import re
import sys
from importlib import metadata as md

def como_tupla(texto):
    nums = []
    for parte in re.split(r'[.+\-]', texto):
        m = re.match(r'\d+', parte)
        if not m:
            break
        nums.append(int(m.group()))
    return tuple(nums)

def satisfaz(instalada, op, exigida):
    a = como_tupla(instalada)
    b = como_tupla(exigida)
    n = max(len(a), len(b))
    a = a + (0,) * (n - len(a))
    b = b + (0,) * (n - len(b))
    if op in ('>=', '~='):
        return a >= b
    if op == '==':
        return a == b
    return True

faltando = 0
with open(sys.argv[1], encoding='utf-8-sig') as arq:
    for bruta in arq:
        linha = bruta.split('#', 1)[0].strip()
        if not linha or linha.startswith('-'):
            continue
        m = re.match(r'([A-Za-z0-9][A-Za-z0-9._\-]*)(?:\[[^\]]*\])?\s*(?:(>=|==|~=)\s*([0-9][0-9A-Za-z.]*))?', linha)
        if not m:
            continue
        nome, op, exigida = m.groups()
        try:
            instalada = md.version(nome)
        except md.PackageNotFoundError:
            faltando += 1
            continue
        if op and not satisfaz(instalada, op, exigida):
            faltando += 1
sys.exit(1 if faltando else 0)
'@
    Set-Content -LiteralPath $chkPy -Value $codigo -Encoding ASCII
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $PythonExe $chkPy $ReqPath *> $null
        return ($LASTEXITCODE -eq 0)
    }
    finally {
        $ErrorActionPreference = $prevPref
        Remove-Item -LiteralPath $chkPy -Force -ErrorAction SilentlyContinue
    }
}

# 1. Validar URL e caminhos com -LiteralPath
if ([string]::IsNullOrWhiteSpace($RepoUrl) -or ($RepoUrl -match "SEU_USUARIO")) {
    throw "Informe a URL real do repositorio Git em 'Preparar_LabSuite.bat' antes de executar."
}

if (-not (Test-Path -LiteralPath $TargetDir)) {
    throw "A pasta alvo '$TargetDir' nao existe."
}
$TargetDir  = (Get-Item -LiteralPath $TargetDir).FullName.TrimEnd("\")
$ParentDir  = Split-Path -Parent $TargetDir
$FolderName = Split-Path -Leaf $TargetDir

if (-not $ParentDir) {
    throw "Nao execute o preparador diretamente na raiz de uma unidade ($TargetDir)."
}
if (-not (Test-Path -LiteralPath (Join-Path $TargetDir "app.py"))) {
    throw "O arquivo 'app.py' nao foi encontrado em '$TargetDir'. Execute o preparador de dentro da pasta do lab-suite."
}
if ($TargetDir -match '\\OneDrive') {
    Write-Host "[AVISO] A pasta esta dentro do OneDrive. Se ocorrer falha de bloqueio, mova para fora do OneDrive (ex.: C:\lab-suite)." -ForegroundColor Yellow
}

Set-Location -LiteralPath $ParentDir

# 2. Garantir Git
Write-Step "Verificando Git..."
$allowSys = -not [bool]$NoSystemSearch
$GitExe = Find-Git -AllowSystemSearch $allowSys
if (-not $GitExe) {
    Install-WithWinget -Id "Git.Git" -Label "Git" -ManualUrl "https://git-scm.com/download/win"
    $GitExe = Find-Git -AllowSystemSearch $true
}
if (-not $GitExe) {
    throw "Nao foi possivel localizar o 'git'. Instale manualmente em https://git-scm.com/download/win e tente de novo."
}
$gitDir = Split-Path -Parent $GitExe
if ($env:Path.IndexOf($gitDir, [System.StringComparison]::OrdinalIgnoreCase) -lt 0) {
    $env:Path = "$gitDir;$env:Path"
}
Invoke-Native -FilePath $GitExe -Arguments @("--version") -ErrorContext "git --version" | Out-Null

# 3. Garantir Python 3.10+ real (ignorando alias da Microsoft Store)
Write-Step "Verificando Python (3.10+)..."
$PyInfo = Find-RealPython -AllowSystemSearch $allowSys
if (-not $PyInfo) {
    Install-WithWinget -Id "Python.Python.3.12" -Label "Python 3.12" -ManualUrl "https://www.python.org/downloads/windows/"
    $PyInfo = Find-RealPython -AllowSystemSearch $true
}
if (-not $PyInfo) {
    throw "Nao foi possivel localizar um Python 3.10+ valido (o atalho da Microsoft Store foi ignorado). Instale em https://www.python.org/downloads/windows/ marcando 'Add python.exe to PATH'."
}
$PythonExe = $PyInfo.Exe
Write-Host "Python OK ($($PyInfo.Version)): $PythonExe" -ForegroundColor Green

# 4. Se ja for clone Git, atualiza; senao migra preservando .venv, add-ons locais e backup
$IsGitRepo = Test-Path -LiteralPath (Join-Path $TargetDir ".git")
if ($IsGitRepo) {
    Write-Step "A pasta ja e um repositorio Git clonado. Atualizando via git pull..."
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $dirty = & $GitExe -C $TargetDir status --porcelain 2>$null
    }
    finally {
        $ErrorActionPreference = $prevPref
    }
    if ($dirty) {
        Write-Host "[AVISO] Existem alteracoes locais nao commitadas no repositorio." -ForegroundColor Yellow
    }
    Invoke-Native -FilePath $GitExe -Arguments @("-C", $TargetDir, "pull", "--ff-only") -ErrorContext "git pull --ff-only" | Out-Null
    $FinalDir = $TargetDir
}
else {
    $Stamp     = Get-Date -Format "yyyyMMdd_HHmmss"
    $CloneDir  = Join-Path $ParentDir "${FolderName}_clone_$Stamp"
    $BackupDir = Join-Path $ParentDir "${FolderName}_backup_$Stamp"

    Write-Step "Clonando repositorio oficial para habilitar 'atualizar.bat'..."
    try {
        Invoke-Native -FilePath $GitExe -Arguments @("clone", $RepoUrl, $CloneDir) -ErrorContext "git clone" | Out-Null
    }
    catch {
        if (Test-Path -LiteralPath $CloneDir) {
            Remove-Item -LiteralPath $CloneDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        throw
    }

    if (-not (Test-Path -LiteralPath (Join-Path $CloneDir ".git"))) {
        if (Test-Path -LiteralPath $CloneDir) {
            Remove-Item -LiteralPath $CloneDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        throw "Falha ao clonar o repositorio '$RepoUrl'."
    }

    Write-Step "Encerrando processos abertos do Lab Suite (se houver)..."
    Stop-LabSuiteProcesses -DirPath $TargetDir

    Write-Step "Substituindo pasta extraida do .zip pelo repositorio clonado..."
    try {
        Move-Item -LiteralPath $TargetDir -Destination $BackupDir
    }
    catch {
        if (Test-Path -LiteralPath $CloneDir) {
            Remove-Item -LiteralPath $CloneDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        throw "Nao foi possivel mover '$TargetDir' (feche qualquer terminal, editor ou janela aberta dentro dessa pasta e rode novamente). Detalhe: $_"
    }

    try {
        Move-Item -LiteralPath $CloneDir -Destination $TargetDir
    }
    catch {
        Move-Item -LiteralPath $BackupDir -Destination $TargetDir -ErrorAction SilentlyContinue
        if (Test-Path -LiteralPath $CloneDir) {
            Remove-Item -LiteralPath $CloneDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        throw "Falha ao mover o clone para '$TargetDir'. Backup original restaurado. Detalhe: $_"
    }

    $FinalDir = $TargetDir

    # Reaproveita .venv apenas apos a troca ter dado certo
    $OldVenv = Join-Path $BackupDir ".venv"
    $NewVenv = Join-Path $FinalDir ".venv"
    if ((Test-Path -LiteralPath (Join-Path $OldVenv "Scripts\python.exe")) -and (-not (Test-Path -LiteralPath $NewVenv))) {
        Write-Step "Reaproveitando ambiente virtual (.venv) existente..."
        try {
            Move-Item -LiteralPath $OldVenv -Destination $NewVenv
            $venvCheck = Test-PythonExecutable -ExePath (Join-Path $NewVenv "Scripts\python.exe")
            if (-not $venvCheck) {
                Write-Host "[AVISO] O .venv antigo parece quebrado ou incompativel; sera recriado." -ForegroundColor Yellow
                Remove-Item -LiteralPath $NewVenv -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
        catch {
            Write-Host "[AVISO] Nao foi possivel mover o .venv existente ($($_)); um novo sera criado." -ForegroundColor Yellow
            if (Test-Path -LiteralPath $NewVenv) {
                Remove-Item -LiteralPath $NewVenv -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
    }

    # Preserva add-ons locais/privados instalados pelo usuario em addons/
    $OldAddons = Join-Path $BackupDir "addons"
    $NewAddons = Join-Path $FinalDir "addons"
    if ((Test-Path -LiteralPath $OldAddons) -and (Test-Path -LiteralPath $NewAddons)) {
        $preservados = @()
        foreach ($arqAddon in (Get-ChildItem -LiteralPath $OldAddons -Filter "*.py" -File -ErrorAction SilentlyContinue)) {
            $destAddon = Join-Path $NewAddons $arqAddon.Name
            if (-not (Test-Path -LiteralPath $destAddon)) {
                Copy-Item -LiteralPath $arqAddon.FullName -Destination $destAddon
                $preservados += $arqAddon.Name
            }
        }
        if ($preservados.Count -gt 0) {
            Write-Host ("Add-ons locais preservados em addons/: " + ($preservados -join ", ")) -ForegroundColor Green
        }
    }

    Write-Host ""
    Write-Host ("[BACKUP PRESERVADO] Sua pasta anterior (com eventuais dados experimentais e logs) foi mantida em:") -ForegroundColor Yellow
    Write-Host ("  " + $BackupDir) -ForegroundColor Yellow
    Write-Host "Depois de confirmar que tudo funciona, voce pode apagar essa pasta de backup manualmente." -ForegroundColor Yellow
}

# 5. Criar/validar .venv e instalar dependencias de requirements.txt
$VenvDir = Join-Path $FinalDir ".venv"
$VenvPy  = Join-Path $VenvDir "Scripts\python.exe"

if (Test-Path -LiteralPath $VenvPy) {
    if (-not (Test-PythonExecutable -ExePath $VenvPy)) {
        Write-Host "[AVISO] Ambiente .venv existente invalido; recriando..." -ForegroundColor Yellow
        Remove-Item -LiteralPath $VenvDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

if (-not (Test-Path -LiteralPath $VenvPy)) {
    Write-Step "Criando ambiente virtual (.venv)..."
    Invoke-Native -FilePath $PythonExe -Arguments @("-m", "venv", $VenvDir) -ErrorContext "criar .venv" | Out-Null
}

$ReqFile = Join-Path $FinalDir "requirements.txt"
if (-not (Test-Path -LiteralPath $ReqFile)) {
    throw "Arquivo 'requirements.txt' nao encontrado em '$FinalDir'."
}

$depsOk = $false
if (-not $ForcePipInstall) {
    $depsOk = Test-RequirementsSatisfied -PythonExe $VenvPy -ReqPath $ReqFile
}

if ($depsOk) {
    Write-Step "Dependencias de requirements.txt ja satisfeitas no .venv."
}
else {
    Write-Step "Instalando/atualizando dependencias de requirements.txt..."
    try {
        Invoke-Native -FilePath $VenvPy -Arguments @("-m", "pip", "install", "--upgrade", "pip") -ErrorContext "pip install --upgrade pip" | Out-Null
    }
    catch {
        Write-Host "[AVISO] Nao foi possivel atualizar o pip ($($_)); prosseguindo com a versao atual." -ForegroundColor Yellow
    }
    Invoke-Native -FilePath $VenvPy -Arguments @("-m", "pip", "install", "-r", $ReqFile) -ErrorContext "pip install -r requirements.txt" | Out-Null
}

# 6. Criar atalhos na Area de Trabalho (nao-fatal)
if (-not $SkipShortcuts) {
    Write-Step "Criando atalhos na Area de Trabalho..."
    try {
        $DeskTarget = if ($DesktopDir) { $DesktopDir } else { [Environment]::GetFolderPath("Desktop") }
        if (-not $DeskTarget) {
            throw "Caminho da Area de Trabalho indisponivel."
        }
        if (-not (Test-Path -LiteralPath $DeskTarget)) {
            New-Item -ItemType Directory -Path $DeskTarget -Force | Out-Null
        }
        $WshShell = New-Object -ComObject WScript.Shell

        $atalhos = @(
            @{ Nome = "Lab Suite.lnk";           Bat = "Iniciar_Suite.bat"; Desc = "Iniciar Lab Suite";            Icon = "assets\icons\lab_suite.ico" },
            @{ Nome = "Parar Lab Suite.lnk";     Bat = "Parar_Suite.bat";   Desc = "Encerrar servidor do Lab Suite"; Icon = "assets\icons\parar_suite.ico" },
            @{ Nome = "Atualizar Lab Suite.lnk"; Bat = "atualizar.bat";     Desc = "Atualizar Lab Suite via Git";   Icon = "assets\icons\atualizar_suite.ico" }
        )
        foreach ($item in $atalhos) {
            $batPath = Join-Path $FinalDir $item.Bat
            if (Test-Path -LiteralPath $batPath) {
                $sc = $WshShell.CreateShortcut((Join-Path $DeskTarget $item.Nome))
                $sc.TargetPath = $batPath
                $sc.WorkingDirectory = $FinalDir
                $sc.Description = $item.Desc
                $iconPath = Join-Path $FinalDir $item.Icon
                if (Test-Path -LiteralPath $iconPath) {
                    $sc.IconLocation = "$iconPath,0"
                }
                $sc.Save()
            }
        }
    }
    catch {
        Write-Host "[AVISO] Nao foi possivel criar os atalhos na Area de Trabalho: $_" -ForegroundColor Yellow
    }
}

# 7. Validacao final
Write-Step "Validando instalacao..."
Invoke-Native -FilePath $GitExe -Arguments @("-C", $FinalDir, "status", "-s") -ErrorContext "git status" | Out-Null
Invoke-Native -FilePath $VenvPy -Arguments @("-c", "import streamlit, numpy, pandas, matplotlib, scipy, xlrd; print('Bibliotecas principais OK!')") -ErrorContext "validacao de bibliotecas Python" | Out-Null
