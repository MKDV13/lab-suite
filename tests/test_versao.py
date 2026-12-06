# -*- coding: utf-8 -*-
"""
tests/test_versao.py
Testes unitários para `core/versao.py` (Camada 1 pura, sem `st.*` e sem rede)
e validação de fluxo do `atualizar.bat` + `Parar_Suite.bat`.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from core import versao  # noqa: E402


def _proc(returncode: int = 0, stdout: str = "", stderr: str = ""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


class TestObterVersaoLocal:
    def test_repositorio_valido_retorna_commit_branch_e_data(self, tmp_path, monkeypatch):
        (tmp_path / ".git").mkdir()
        chamadas = []

        def fake_run(cmd, **kwargs):
            chamadas.append((cmd, kwargs))
            assert kwargs.get("env", {}).get("GIT_TERMINAL_PROMPT") == "0"
            if cmd[:2] == ["git", "log"]:
                return _proc(0, "abc1234\x1fabc1234567890abcdef1234567890abcdef1234\x1f2026-12-06\n")
            if cmd[:2] == ["git", "rev-parse"]:
                return _proc(0, "main\n")
            raise AssertionError(f"Comando inesperado: {cmd}")

        monkeypatch.setattr(versao.subprocess, "run", fake_run)
        info = versao.obter_versao_local(tmp_path)

        assert info == {
            "disponivel": True,
            "commit": "abc1234",
            "commit_completo": "abc1234567890abcdef1234567890abcdef1234",
            "branch": "main",
            "data": "2026-12-06",
        }
        assert versao.formatar_versao_curta(info) == "main@abc1234"
        assert len(chamadas) == 2

    def test_detached_head_formata_apenas_hash(self, tmp_path, monkeypatch):
        (tmp_path / ".git").mkdir()

        def fake_run(cmd, **kwargs):
            if cmd[:2] == ["git", "log"]:
                return _proc(0, "deadbee\x1fdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef\x1f2026-12-01")
            if cmd[:2] == ["git", "rev-parse"]:
                return _proc(0, "HEAD")
            raise AssertionError(f"Comando inesperado: {cmd}")

        monkeypatch.setattr(versao.subprocess, "run", fake_run)
        info = versao.obter_versao_local(tmp_path)
        assert info["disponivel"] is True
        assert info["branch"] == "HEAD"
        assert versao.formatar_versao_curta(info) == "deadbee"

    def test_sem_pasta_git_retorna_fallback_sem_chamar_subprocess(self, tmp_path, monkeypatch):
        def nao_deve_chamar(*args, **kwargs):
            raise AssertionError("subprocess.run não deve ser chamado sem .git")

        monkeypatch.setattr(versao.subprocess, "run", nao_deve_chamar)
        info = versao.obter_versao_local(tmp_path)
        assert info == {
            "disponivel": False,
            "commit": None,
            "commit_completo": None,
            "branch": None,
            "data": None,
        }
        assert versao.formatar_versao_curta(info) == "local (sem Git)"

    @pytest.mark.parametrize(
        "erro",
        [
            FileNotFoundError("git not found"),
            subprocess.TimeoutExpired(cmd=["git", "log"], timeout=2.5),
        ],
    )
    def test_git_ausente_ou_timeout_retorna_fallback_seguro(self, tmp_path, monkeypatch, erro):
        (tmp_path / ".git").mkdir()

        def fake_run(*args, **kwargs):
            raise erro

        monkeypatch.setattr(versao.subprocess, "run", fake_run)
        info = versao.obter_versao_local(tmp_path)
        assert info["disponivel"] is False
        assert info["commit"] is None


class TestVerificarAtualizacaoRemota:
    def _mock_local_ok(self, cmd, sha_local, branch="main"):
        if cmd[:2] == ["git", "log"]:
            return _proc(0, f"{sha_local[:7]}\x1f{sha_local}\x1f2026-12-06")
        if cmd[:2] == ["git", "rev-parse"]:
            return _proc(0, branch)
        return None

    def test_atualizado_por_hash_identico_sem_pull_ou_fetch(self, tmp_path, monkeypatch):
        (tmp_path / ".git").mkdir()
        sha_local = "1111111222222233333334444444555555566666"
        comandos = []

        def fake_run(cmd, **kwargs):
            comandos.append(cmd)
            assert not any(op in cmd for op in ("pull", "fetch", "checkout"))
            res_loc = self._mock_local_ok(cmd, sha_local)
            if res_loc is not None:
                return res_loc
            if cmd[:2] == ["git", "ls-remote"]:
                return _proc(0, f"{sha_local}\trefs/heads/main\n{sha_local}\tHEAD\n")
            raise AssertionError(f"Comando inesperado: {cmd}")

        monkeypatch.setattr(versao.subprocess, "run", fake_run)
        status = versao.verificar_atualizacao_remota(tmp_path)
        assert status == {
            "status": "atualizado",
            "commit_remoto": "1111111",
            "commit_local": "1111111",
            "branch": "main",
        }
        assert len(comandos) == 3

    def test_atualizado_quando_branch_local_esta_a_frente_do_remoto(self, tmp_path, monkeypatch):
        (tmp_path / ".git").mkdir()
        sha_local = "aaaaaaa222222233333334444444555555566666"
        sha_remoto = "9999999222222233333334444444555555566666"

        def fake_run(cmd, **kwargs):
            assert not any(op in cmd for op in ("pull", "fetch", "checkout"))
            res_loc = self._mock_local_ok(cmd, sha_local)
            if res_loc is not None:
                return res_loc
            if cmd[:2] == ["git", "ls-remote"]:
                return _proc(0, f"{sha_remoto}\trefs/heads/main\n")
            if cmd[:2] == ["git", "merge-base"]:
                return _proc(0, "")
            raise AssertionError(f"Comando inesperado: {cmd}")

        monkeypatch.setattr(versao.subprocess, "run", fake_run)
        status = versao.verificar_atualizacao_remota(tmp_path)
        assert status["status"] == "atualizado"
        assert status["commit_remoto"] == "9999999"

    def test_desatualizado_quando_ha_commit_novo_no_remoto(self, tmp_path, monkeypatch):
        (tmp_path / ".git").mkdir()
        sha_local = "1111111222222233333334444444555555566666"
        sha_remoto = "fedcba9876543210fedcba9876543210fedcba98"

        def fake_run(cmd, **kwargs):
            assert not any(op in cmd for op in ("pull", "fetch", "checkout"))
            res_loc = self._mock_local_ok(cmd, sha_local)
            if res_loc is not None:
                return res_loc
            if cmd[:2] == ["git", "ls-remote"]:
                return _proc(0, f"{sha_remoto}\trefs/heads/main\n")
            if cmd[:2] == ["git", "merge-base"]:
                return _proc(128, "")
            raise AssertionError(f"Comando inesperado: {cmd}")

        monkeypatch.setattr(versao.subprocess, "run", fake_run)
        status = versao.verificar_atualizacao_remota(tmp_path)
        assert status == {
            "status": "desatualizado",
            "commit_remoto": "fedcba9",
            "commit_local": "1111111",
            "branch": "main",
        }

    def test_indisponivel_em_timeout_erro_rede_ou_sem_git(self, tmp_path, monkeypatch):
        # Sem .git
        assert versao.verificar_atualizacao_remota(tmp_path)["status"] == "indisponivel"

        (tmp_path / ".git").mkdir()
        sha_local = "1111111222222233333334444444555555566666"

        # Timeout no ls-remote
        def fake_timeout(cmd, **kwargs):
            res_loc = self._mock_local_ok(cmd, sha_local)
            if res_loc is not None:
                return res_loc
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=3.0)

        monkeypatch.setattr(versao.subprocess, "run", fake_timeout)
        st_to = versao.verificar_atualizacao_remota(tmp_path, timeout_s=3.0)
        assert st_to["status"] == "indisponivel"
        assert st_to["commit_remoto"] is None
        assert st_to["commit_local"] == "1111111"

        # Offline / erro remoto (returncode=128)
        def fake_offline(cmd, **kwargs):
            res_loc = self._mock_local_ok(cmd, sha_local)
            if res_loc is not None:
                return res_loc
            return _proc(128, "", "fatal: unable to access")

        monkeypatch.setattr(versao.subprocess, "run", fake_offline)
        st_off = versao.verificar_atualizacao_remota(tmp_path)
        assert st_off["status"] == "indisponivel"


class TestFluxoAtualizarBat:
    def test_atualizar_e_parar_bat_contem_fluxos_onda3a(self):
        txt_atu = (RAIZ_PROJETO / "atualizar.bat").read_text(encoding="ascii")
        txt_parar = (RAIZ_PROJETO / "Parar_Suite.bat").read_text(encoding="ascii")

        for trecho in (
            "chcp 65001",
            'if exist "suite.pid"',
            "Parar_Suite.bat",
            "git rev-parse HEAD",
            "git pull --ff-only",
            "git diff --name-only",
            "requirements.txt",
            r'".venv\Scripts\python.exe" -m pip install -r "requirements.txt"',
            ":sem_git",
            ":sem_repo",
            ":falha_pull",
            "LABSUITE_NO_PAUSE",
        ):
            assert trecho in txt_atu

        assert "LABSUITE_NO_PAUSE" in txt_parar
        assert "LABSUITE_NONINTERACTIVE" in txt_parar
        assert "--no-pause" in txt_parar

    @pytest.mark.skipif(
        sys.platform != "win32" or shutil.which("git") is None,
        reason="Teste funcional de atualizar.bat exige Windows com git no PATH.",
    )
    def test_atualizar_bat_real_encerra_suite_pid_antes_do_pull(self, tmp_path):
        repo = tmp_path / "repo_real"
        repo.mkdir()

        def _git(*args: str) -> str:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(repo),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
                timeout=15,
            )
            return proc.stdout.strip()

        _git("init")
        (repo / "requirements.txt").write_text("numpy>=1.24\n", encoding="utf-8")
        (repo / "app.py").write_text("v = 1\n", encoding="utf-8")
        _git("add", "requirements.txt", "app.py")
        _git("-c", "user.name=Test", "-c", "user.email=t@lab.local", "commit", "-m", "init")

        shutil.copy2(RAIZ_PROJETO / "atualizar.bat", repo / "atualizar.bat")
        (repo / "Parar_Suite.bat").write_bytes(
            (
                "@echo off\r\n"
                "echo STUB_PARAR_NO_PAUSE=%LABSUITE_NO_PAUSE% NONINT=%LABSUITE_NONINTERACTIVE%\r\n"
                "del /F /Q suite.pid >nul 2>&1\r\n"
                "exit /b 0\r\n"
            ).encode("ascii")
        )
        (repo / "suite.pid").write_text("999999\n8501\n", encoding="ascii")

        env = os.environ.copy()
        env["LABSUITE_NO_PAUSE"] = "1"
        proc = subprocess.run(
            ["cmd.exe", "/c", str(repo / "atualizar.bat")],
            cwd=str(repo),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=20,
        )
        saida = proc.stdout + proc.stderr
        assert "nao foi esperada neste momento" not in saida.casefold()
        assert "was unexpected at this time" not in saida.casefold()
        assert "STUB_PARAR_NO_PAUSE=1 NONINT=1" in proc.stdout
        assert not (repo / "suite.pid").exists()
        assert proc.returncode == 1
        assert "[ERRO] Falha ao atualizar via git pull --ff-only." in proc.stdout

    @pytest.mark.skipif(
        sys.platform != "win32" or shutil.which("git") is None,
        reason="Teste funcional de atualizar.bat exige Windows com git no PATH.",
    )
    def test_atualizar_bat_fluxo_completo_diff_requirements_sem_rede(self, tmp_path):
        repo = tmp_path / "repo_diff"
        repo.mkdir()

        def _git(*args: str) -> str:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(repo),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
                timeout=15,
            )
            return proc.stdout.strip()

        _git("init")
        (repo / "requirements.txt").write_text("numpy>=1.24\n", encoding="utf-8")
        (repo / "app.py").write_text("v = 1\n", encoding="utf-8")
        _git("add", "requirements.txt", "app.py")
        _git("-c", "user.name=Test", "-c", "user.email=t@lab.local", "commit", "-m", "c1")
        h1 = _git("rev-parse", "HEAD")

        (repo / "app.py").write_text("v = 2\n", encoding="utf-8")
        _git("add", "app.py")
        _git("-c", "user.name=Test", "-c", "user.email=t@lab.local", "commit", "-m", "c2")
        h2 = _git("rev-parse", "HEAD")

        (repo / "requirements.txt").write_text("numpy>=1.24\npandas>=2.0\n", encoding="utf-8")
        _git("add", "requirements.txt")
        _git("-c", "user.name=Test", "-c", "user.email=t@lab.local", "commit", "-m", "c3")
        h3 = _git("rev-parse", "HEAD")

        _git("checkout", "-q", h1)

        # Preserva literalmente todo o atualizar.bat, trocando apenas `git pull --ff-only`
        # por `git checkout -q "%TEST_TARGET_COMMIT%"` para evitar transporte MSYS2 no sandbox.
        txt_bat = (RAIZ_PROJETO / "atualizar.bat").read_text(encoding="ascii")
        assert "git pull --ff-only" in txt_bat
        txt_test = txt_bat.replace("git pull --ff-only", 'git checkout -q "%TEST_TARGET_COMMIT%"', 1)
        bat_test = repo / "atualizar_test.bat"
        bat_test.write_bytes(txt_test.replace("\r\n", "\n").replace("\n", "\r\n").encode("ascii"))

        (repo / "Parar_Suite.bat").write_bytes(
            (
                "@echo off\r\n"
                "echo STUB_PARAR_NO_PAUSE=%LABSUITE_NO_PAUSE% NONINT=%LABSUITE_NONINTERACTIVE%\r\n"
                "del /F /Q suite.pid >nul 2>&1\r\n"
                "exit /b 0\r\n"
            ).encode("ascii")
        )

        env = os.environ.copy()
        env["LABSUITE_NO_PAUSE"] = "1"

        # 1) OLD_HEAD == NEW_HEAD (h1 -> h1) + suite.pid presente
        (repo / "suite.pid").write_text("999999\n8501\n", encoding="ascii")
        env["TEST_TARGET_COMMIT"] = h1
        p1 = subprocess.run(
            ["cmd.exe", "/c", str(bat_test)],
            cwd=str(repo),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=20,
        )
        assert p1.returncode == 0, p1.stdout + p1.stderr
        assert "STUB_PARAR_NO_PAUSE=1 NONINT=1" in p1.stdout
        assert not (repo / "suite.pid").exists()
        assert "Repositorio ja estava na versao mais recente" in p1.stdout

        # 2) h1 -> h2: app.py muda, requirements.txt nao muda -> pula pip
        env["TEST_TARGET_COMMIT"] = h2
        p2 = subprocess.run(
            ["cmd.exe", "/c", str(bat_test)],
            cwd=str(repo),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=20,
        )
        assert p2.returncode == 0, p2.stdout + p2.stderr
        assert "requirements.txt nao mudou" in p2.stdout

        # 3) h2 -> h3: requirements.txt muda -> aciona verificacao/instalacao
        env["TEST_TARGET_COMMIT"] = h3
        p3 = subprocess.run(
            ["cmd.exe", "/c", str(bat_test)],
            cwd=str(repo),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=20,
        )
        assert p3.returncode == 0, p3.stdout + p3.stderr
        assert "requirements.txt foi atualizado" in p3.stdout
