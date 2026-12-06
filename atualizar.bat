@echo off
setlocal EnableExtensions
chcp 65001 >nul
title Atualizador - lab-suite
cd /d "%~dp0"

where git >nul 2>nul
if errorlevel 1 goto :sem_git

if not exist ".git" goto :sem_repo

if exist "suite.pid" call :encerrar_instancia_ativa

set "OLD_HEAD="
for /f "usebackq delims=" %%H in (`git rev-parse HEAD 2^>nul`) do set "OLD_HEAD=%%H"

echo Atualizando lab-suite via Git...
git pull --ff-only
if errorlevel 1 goto :falha_pull

set "NEW_HEAD="
for /f "usebackq delims=" %%H in (`git rev-parse HEAD 2^>nul`) do set "NEW_HEAD=%%H"

call :verificar_e_atualizar_deps

echo.
echo Atualizacao concluida com sucesso.
if not defined LABSUITE_NO_PAUSE pause
endlocal
exit /b 0

:encerrar_instancia_ativa
echo.
echo [AVISO] Instancia ativa detectada em suite.pid. Encerrando Lab Suite antes do pull...
if not exist "Parar_Suite.bat" goto :encerrar_por_pid
setlocal
set "LABSUITE_NO_PAUSE=1"
set "LABSUITE_NONINTERACTIVE=1"
call "Parar_Suite.bat" --no-pause
call :capturar_rc STOP_RC
endlocal & set "STOP_RC=%STOP_RC%"
if not "%STOP_RC%"=="0" echo [AVISO] Parar_Suite.bat retornou codigo %STOP_RC%; seguindo com a atualizacao.
exit /b 0

:encerrar_por_pid
set "SUITE_PID="
for /f "usebackq delims=" %%P in ("suite.pid") do (
    if not defined SUITE_PID set "SUITE_PID=%%P"
)
if defined SUITE_PID (
    echo "%SUITE_PID%" | findstr /r "^\"[0-9][0-9]*\"$" >nul
    if not errorlevel 1 (
        taskkill /PID %SUITE_PID% /T /F >nul 2>&1
    )
)
del /F /Q "suite.pid" >nul 2>&1
exit /b 0

:capturar_rc
set "%~1=%ERRORLEVEL%"
exit /b 0

:verificar_e_atualizar_deps
if not exist "requirements.txt" exit /b 0
if not defined OLD_HEAD (
    echo Nao foi possivel comparar commits anteriores; pulando verificacao de requirements.txt.
    exit /b 0
)
if "%OLD_HEAD%"=="%NEW_HEAD%" (
    echo Repositorio ja estava na versao mais recente; verificacao de dependencias ignorada.
    exit /b 0
)

set "REQ_MUDOU="
for /f "usebackq delims=" %%F in (`git diff --name-only "%OLD_HEAD%" HEAD -- requirements.txt 2^>nul`) do set "REQ_MUDOU=%%F"

if not defined REQ_MUDOU (
    echo requirements.txt nao mudou; instalacao de pacotes ignorada.
    exit /b 0
)

echo.
echo requirements.txt foi atualizado. Atualizando dependencias no ambiente virtual...
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m pip install -r "requirements.txt"
    if errorlevel 1 (
        echo [AVISO] O pip retornou erro ao atualizar dependencias. Verifique manualmente depois.
    ) else (
        echo Dependencias atualizadas com sucesso.
    )
) else (
    echo [AVISO] Ambiente .venv nao encontrado. Execute manualmente:
    echo   python -m pip install -r "requirements.txt"
)
exit /b 0

:sem_git
echo.
echo [ERRO] Git nao encontrado no PATH.
echo        Instale o Git ou baixe a versao mais recente como ZIP no GitHub.
echo.
if not defined LABSUITE_NO_PAUSE pause
endlocal
exit /b 1

:sem_repo
echo.
echo [ERRO] Esta pasta nao foi clonada via Git - pasta .git ausente.
echo        Use uma copia clonada com git clone para atualizar por aqui.
echo.
if not defined LABSUITE_NO_PAUSE pause
endlocal
exit /b 1

:falha_pull
echo.
echo [ERRO] Falha ao atualizar via git pull --ff-only.
echo        Pode haver alteracoes locais conflitantes ou falta de conexao.
echo.
if not defined LABSUITE_NO_PAUSE pause
endlocal
exit /b 1
