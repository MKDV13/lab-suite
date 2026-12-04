@echo off
setlocal EnableExtensions
chcp 65001 >nul
title Atualizador - lab-suite
cd /d "%~dp0"

where git >nul 2>nul
if errorlevel 1 goto :sem_git

if not exist ".git" goto :sem_repo

echo Atualizando lab-suite via Git...
git pull --ff-only
if errorlevel 1 goto :falha_pull

echo.
if exist ".venv\Scripts\python.exe" if exist "requirements.txt" (
    echo Dica: se houver alteracoes em requirements.txt, atualize os pacotes com:
    echo   ".venv\Scripts\python.exe" -m pip install -r "requirements.txt"
    echo.
)

echo Atualizacao concluida com sucesso.
pause
endlocal
exit /b 0

:sem_git
echo.
echo [ERRO] Git nao encontrado no PATH.
echo        Instale o Git ou baixe a versao mais recente como ZIP no GitHub.
echo.
pause
endlocal
exit /b 1

:sem_repo
echo.
echo [ERRO] Esta pasta nao foi clonada via Git - pasta .git ausente.
echo        Use uma copia clonada com git clone para atualizar por aqui.
echo.
pause
endlocal
exit /b 1

:falha_pull
echo.
echo [ERRO] Falha ao atualizar via git pull --ff-only.
echo        Pode haver alteracoes locais conflitantes ou falta de conexao.
echo.
pause
endlocal
exit /b 1
