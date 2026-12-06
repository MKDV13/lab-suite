# -*- coding: utf-8 -*-
"""
tests/test_batch_scripts.py
Validação estática e funcional dos scripts `.bat` do `lab-suite`
(codificação ASCII sem BOM, CRLF, ausência de `)` solto em `echo` dentro de `if (...)`,
rótulos válidos e execução de `atualizar.bat` via `cmd.exe` no Windows).
"""

import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
SCRIPTS_BAT = (
    "atualizar.bat",
    "Instalar_Suite.bat",
    "Iniciar_Suite.bat",
    "Parar_Suite.bat",
    "Preparar_LabSuite.bat",
)
SCRIPTS_BAT_SEM_CD_ORIGEM = {"Preparar_LabSuite.bat"}


def _porcao_batch(caminho: Path) -> list[str]:
    linhas = caminho.read_text(encoding="ascii").splitlines()
    saida = []
    for ln in linhas:
        if ln.strip() == "#SUITEPS_BEGIN":
            break
        saida.append(ln)
    return saida


class TestScriptsBatch:
    def test_gitattributes_garante_crlf_para_bat(self):
        gitattr = RAIZ_PROJETO / ".gitattributes"
        assert gitattr.is_file(), ".gitattributes deve existir na raiz para garantir CRLF no CI Linux"
        linhas_ativas = [
            " ".join(ln.split())
            for ln in gitattr.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        assert "*.bat text eol=crlf" in linhas_ativas
        assert "*.ps1 text eol=crlf" in linhas_ativas

    def test_todos_bat_sem_bom_ascii_e_crlf(self):
        encontrados = sorted(p.name for p in RAIZ_PROJETO.glob("*.bat"))
        assert set(encontrados) == set(SCRIPTS_BAT)

        for nome in SCRIPTS_BAT:
            raw = (RAIZ_PROJETO / nome).read_bytes()
            assert not raw.startswith((b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff")), f"{nome} contém BOM"
            raw.decode("ascii")  # garante ASCII puro compatível com cmd.exe
            crlf = raw.count(b"\r\n")
            lf_total = raw.count(b"\n")
            assert crlf > 0, f"{nome} deve usar CRLF"
            assert crlf == lf_total, f"{nome} contém quebras de linha LF isoladas"

    def test_sintaxe_batch_segura_sem_parenteses_em_echo_if_e_rotulos_validos(self):
        for nome in SCRIPTS_BAT:
            caminho = RAIZ_PROJETO / nome
            linhas = _porcao_batch(caminho)
            texto_batch = "\n".join(linhas)

            if nome in SCRIPTS_BAT_SEM_CD_ORIGEM:
                assert 'cd /d "%TEMP%"' in texto_batch, f"{nome} deve fazer cd /d \"%TEMP%\" para evitar lock"
                assert 'cd /d "%~dp0"' not in texto_batch, f"{nome} nao deve travar CWD em %~dp0"
            else:
                assert 'cd /d "%~dp0"' in texto_batch, f"{nome} deve fazer cd /d \"%~dp0\""

            rotulos_definidos: set[str] = set()
            gotos: list[str] = []
            profundidade_if = 0

            for num, linha in enumerate(linhas, start=1):
                strip = linha.strip()
                if not strip:
                    continue
                low = strip.casefold()
                if low.startswith("rem ") or low == "rem" or strip.startswith("::"):
                    continue

                assert not re.match(r"^:\s+\S", strip), f"{nome}:{num} rótulo inválido com espaço após ':'"
                assert not re.search(r"\bgoto\s+:\s+\S", low), f"{nome}:{num} goto com espaço após ':'"

                if strip.startswith(":"):
                    rotulos_definidos.add(strip[1:].strip().split()[0].casefold())
                    continue

                for m in re.finditer(r"\bgoto\s+:([A-Za-z0-9_.\-]+)", strip, flags=re.IGNORECASE):
                    gotos.append(m.group(1).casefold())

                if profundidade_if > 0 and re.match(r"^echo\b", low):
                    sem_escape = strip.replace("^)", "")
                    # Se a linha fecha apenas o próprio bloco (ex. só ')') não é echo; dentro de echo, ')' quebra o if!
                    assert ")" not in sem_escape, (
                        f"{nome}:{num} possui ')' não escapado em `echo` dentro de bloco `if (...)`: {strip}"
                    )

                # Atualiza profundidade de blocos (...) na linha fora de strings/rem simples
                if re.search(r"(^|\s)\($", strip) or re.match(r"^(?:if\b|else\b).*\(\s*$", low):
                    profundidade_if += 1
                elif strip == ")" or re.match(r"^\)\s*else\s*\($", low):
                    if strip == ")":
                        profundidade_if = max(0, profundidade_if - 1)

            faltantes = [g for g in gotos if g != "eof" and g not in rotulos_definidos]
            assert faltantes == [], f"{nome} possui goto para rótulo inexistente: {faltantes}"

    def test_instalar_e_atualizar_usam_venv_python(self):
        txt_inst = (RAIZ_PROJETO / "Instalar_Suite.bat").read_text(encoding="ascii")
        txt_atu = (RAIZ_PROJETO / "atualizar.bat").read_text(encoding="ascii")

        assert r'".venv\Scripts\python.exe" -m pip' in txt_inst
        assert r'".venv\Scripts\python.exe" -m streamlit' in txt_inst
        assert r".venv\Scripts\pip.exe" not in txt_inst
        assert r".venv\Scripts\streamlit.exe" not in txt_inst
        assert r'".venv\Scripts\python.exe" -m pip' in txt_atu

    @pytest.mark.skipif(sys.platform != "win32", reason="Execução real do cmd.exe aplicável apenas ao Windows.")
    def test_atualizar_bat_executa_sem_erro_sintaxe_cmd_sem_git(self, tmp_path):
        destino = tmp_path / "copia_zip"
        destino.mkdir()
        bat = destino / "atualizar.bat"
        shutil.copy2(RAIZ_PROJETO / "atualizar.bat", bat)

        proc = subprocess.run(
            ["cmd.exe", "/c", str(bat)],
            cwd=str(destino),
            input="\r\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        assert "nao foi esperada neste momento" not in (proc.stdout + proc.stderr).casefold()
        assert "was unexpected at this time" not in (proc.stdout + proc.stderr).casefold()
        # Sem git no PATH ou sem .git na pasta: deve retornar 1 de forma controlada (ou 1 em :sem_git / :sem_repo)
        assert proc.returncode == 1
        assert ("[ERRO]" in proc.stdout)

    def test_preparar_ps1_ascii_sem_bom_crlf_e_boas_praticas(self):
        ps1 = RAIZ_PROJETO / "Preparar_LabSuite.ps1"
        raw = ps1.read_bytes()
        assert not raw.startswith((b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff")), "Preparar_LabSuite.ps1 contem BOM"
        txt = raw.decode("ascii")
        crlf = raw.count(b"\r\n")
        lf_total = raw.count(b"\n")
        assert crlf > 0 and crlf == lf_total, "Preparar_LabSuite.ps1 deve usar CRLF puro"

        assert "-LiteralPath" in txt
        assert "$LASTEXITCODE" in txt
        assert "WindowsApps" in txt
        assert "xlrd" in txt
        assert "Remove-Item -LiteralPath $BackupDir" not in txt
        assert "Remove-Item -Path $BackupDir" not in txt

    @pytest.mark.skipif(sys.platform != "win32", reason="Execucao real do cmd.exe aplicavel apenas ao Windows.")
    def test_preparar_bat_sem_ps1_falha_controlada(self, tmp_path):
        import os

        destino = tmp_path / "pasta [com espacos]"
        destino.mkdir()
        bat = destino / "Preparar_LabSuite.bat"
        shutil.copy2(RAIZ_PROJETO / "Preparar_LabSuite.bat", bat)

        env = os.environ.copy()
        env["LABSUITE_NO_PAUSE"] = "1"
        proc = subprocess.run(
            ["cmd.exe", "/c", str(bat)],
            cwd=str(destino),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=15,
        )
        assert proc.returncode == 1
        assert "[ERRO]" in proc.stdout
        assert "nao foi esperada neste momento" not in (proc.stdout + proc.stderr).casefold()
        assert "was unexpected at this time" not in (proc.stdout + proc.stderr).casefold()

    def test_icones_oficiais_multiresolucao_e_referenciados_no_ps1(self):
        ps1_txt = (RAIZ_PROJETO / "Preparar_LabSuite.ps1").read_text(encoding="ascii")
        assert 'Test-Path -LiteralPath $iconPath' in ps1_txt
        assert '$sc.IconLocation = "$iconPath,0"' in ps1_txt

        icones = (
            "lab_suite.ico",
            "parar_suite.ico",
            "atualizar_suite.ico",
        )
        resolucoes_esperadas = {(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)}
        for nome in icones:
            ico_path = RAIZ_PROJETO / "assets" / "icons" / nome
            assert ico_path.is_file(), f"Icone oficial ausente: {ico_path}"
            assert rf"assets\icons\{nome}" in ps1_txt

            raw = ico_path.read_bytes()
            assert len(raw) >= 6 + 6 * 16
            reserved, ico_type, count = struct.unpack("<HHH", raw[:6])
            assert reserved == 0
            assert ico_type == 1
            assert count == 6
            encontradas = set()
            for idx in range(count):
                w_b, h_b = raw[6 + idx * 16], raw[6 + idx * 16 + 1]
                encontradas.add((256 if w_b == 0 else w_b, 256 if h_b == 0 else h_b))
            assert encontradas == resolucoes_esperadas, f"{nome} com resolucoes {encontradas}"
