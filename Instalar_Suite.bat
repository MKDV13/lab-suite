@echo off
setlocal EnableExtensions
chcp 65001 >nul

cd /d "%~dp0"
title Instalador - lab-suite

echo ========================================================
echo          INSTALADOR DO LAB-SUITE - WINDOWS
echo ========================================================
echo.

set "PYTHON_CMD="

python --version >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=python"
    goto :tem_python
)

py -3 --version >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=py -3"
    goto :tem_python
)

echo [AVISO] Python nao encontrado neste computador.
echo.

where winget >nul 2>nul
if errorlevel 1 goto :sem_winget

set "INSTALAR_PY="
set /p "INSTALAR_PY=Deseja tentar instalar o Python 3.12 agora via winget? [S/N]: "
if /i not "%INSTALAR_PY%"=="S" goto :sem_winget

echo.
echo A instalar o Python 3.12...
winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
echo.
echo [IMPORTANTE] Se o Python acabou de ser instalado, feche esta janela,
echo abra um novo terminal/CMD e execute Instalar_Suite.bat novamente
echo para o PATH do sistema atualizar.
pause
endlocal
exit /b 0

:sem_winget
echo.
echo Instale o Python 3 marcando "Add python.exe to PATH" e execute este arquivo de novo.
pause
endlocal
exit /b 1

:tem_python
echo [OK] Interpretador selecionado: %PYTHON_CMD%
echo.

if exist ".venv\Scripts\python.exe" goto :venv_existe

echo Criando ambiente virtual em .venv...
%PYTHON_CMD% -m venv ".venv"
if errorlevel 1 goto :erro_venv
goto :instalar_deps

:venv_existe
echo [OK] Ambiente virtual .venv ja existe.

:instalar_deps
echo.
echo Atualizando pip em .venv...
".venv\Scripts\python.exe" -m pip install --upgrade pip

if not exist "requirements.txt" goto :sem_requirements

echo.
echo Instalando dependencias de requirements.txt...
".venv\Scripts\python.exe" -m pip install -r "requirements.txt"
if errorlevel 1 goto :erro_deps
goto :fim

:erro_venv
echo.
echo [ERRO] Falha ao criar o ambiente virtual .venv.
pause
endlocal
exit /b 1

:erro_deps
echo.
echo [ERRO] Houve falha na instalacao de alguma dependencia.
pause
endlocal
exit /b 1

:sem_requirements
echo.
echo [AVISO] Arquivo requirements.txt nao encontrado na pasta.

:fim
echo.
echo ========================================================
echo       INSTALACAO CONCLUIDA COM SUCESSO!
echo ========================================================
echo.
set "ABRIR_AGORA="
set /p "ABRIR_AGORA=Deseja iniciar o lab-suite agora? [S/N]: "
if /i not "%ABRIR_AGORA%"=="S" goto :encerrar

if exist "Iniciar_Suite.bat" goto :chamar_iniciar
".venv\Scripts\python.exe" -m streamlit run "app.py"
goto :encerrar

:chamar_iniciar
call "Iniciar_Suite.bat"

:encerrar
endlocal
exit /b 0
