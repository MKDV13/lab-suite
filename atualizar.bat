@echo off
chcp 65001 >nul
cd /d "%~dp0"

where git >nul 2>nul
if errorlevel 1 (
    echo Git nao encontrado no PATH. Instale o Git ou baixe o ZIP atualizado no GitHub.
    pause
    exit /b 1
)

if not exist ".git" (
    echo Esta pasta nao foi clonada via Git (.git ausente).
    echo Use uma copia clonada com git clone para atualizar por aqui.
    pause
    exit /b 1
)

echo Atualizando lab-suite...
git pull --ff-only
if errorlevel 1 (
    echo Falha ao atualizar (pode haver alteracoes locais conflitantes).
    pause
    exit /b 1
)

rem Opcional: se houver requirements.txt ou instalacao do pacote, descomente abaixo:
rem pip install -r requirements.txt

echo Atualizacao concluida.
pause