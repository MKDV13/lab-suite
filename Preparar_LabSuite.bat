@echo off
setlocal EnableExtensions
chcp 65001 >nul
title Preparador - lab-suite

if defined LABSUITE_IN_TEMP goto :executar_em_temp

set "REPO_URL=https://github.com/MKDV13/lab-suite.git"
if defined LABSUITE_REPO_URL set "REPO_URL=%LABSUITE_REPO_URL%"

set "ORIG_DIR=%~dp0"
if not "%ORIG_DIR:~-2%"==":\" if "%ORIG_DIR:~-1%"=="\" set "ORIG_DIR=%ORIG_DIR:~0,-1%"

set "PS_SRC=%ORIG_DIR%\Preparar_LabSuite.ps1"
if not exist "%PS_SRC%" (
    echo [ERRO] Arquivo "Preparar_LabSuite.ps1" nao encontrado na mesma pasta!
    if not defined LABSUITE_NO_PAUSE pause
    exit /b 1
)

set "RUN_ID=%RANDOM%_%RANDOM%"
set "PS_TMP=%TEMP%\Preparar_LabSuite_%RUN_ID%.ps1"
set "BAT_TMP=%TEMP%\Preparar_LabSuite_%RUN_ID%.bat"

copy /Y "%PS_SRC%" "%PS_TMP%" >nul
if errorlevel 1 (
    echo [ERRO] Falha ao copiar o script temporario para "%TEMP%".
    if not defined LABSUITE_NO_PAUSE pause
    exit /b 1
)

copy /Y "%~f0" "%BAT_TMP%" >nul
if errorlevel 1 (
    del /F /Q "%PS_TMP%" >nul 2>&1
    echo [ERRO] Falha ao copiar o inicializador temporario para "%TEMP%".
    if not defined LABSUITE_NO_PAUSE pause
    exit /b 1
)

set "LABSUITE_IN_TEMP=1"
cd /d "%TEMP%"
rem Transfere o controle sem CALL para liberar o .bat original antes da troca de pasta
"%BAT_TMP%" %*

:executar_em_temp
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%PS_TMP%" -RepoUrl "%REPO_URL%" -TargetDir "%ORIG_DIR%" %*
set "EXIT_CODE=%ERRORLEVEL%"

del /F /Q "%PS_TMP%" >nul 2>&1

echo.
if "%EXIT_CODE%"=="0" (
    echo [CONCLUIDO] O Lab Suite esta pronto para uso e atualizacao via Git!
) else (
    echo [FALHA] O processo encerrou com codigo %EXIT_CODE%. Verifique as mensagens acima.
)
if not defined LABSUITE_NO_PAUSE pause
(goto) 2>nul & del /F /Q "%~f0" >nul 2>&1 & exit /b %EXIT_CODE%
