# -*- coding: utf-8 -*-
"""
core/versao.py
Consulta leve de versão local e status de atualização remota via Git (Camada 1 pura, sem `st.*`).

Regras de projeto:
  - Nunca executa `git pull`, `git fetch` ou operações de escrita no repositório.
  - Sempre usa timeouts curtos e degrada de forma segura quando offline, sem `.git` ou sem `git` no PATH.
  - Retorna apenas tipos primitivos (JSON/session_state-safe para sobreviver ao hot-reload de `core/`).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

_RE_SHA = re.compile(r"^[0-9a-fA-F]{4,40}$")
_RE_SHA_REMOTO = re.compile(r"^[0-9a-fA-F]{7,40}$")


def _tem_git_local(repo_dir: Path) -> bool:
    """Verifica rapidamente se o diretório possui `.git` (pasta ou arquivo de worktree)."""
    return (repo_dir / ".git").exists()


def _executar_git(
    args: Sequence[str],
    repo_dir: Path,
    *,
    timeout_s: float = 2.5,
) -> Tuple[bool, int, str]:
    """Executa comando `git` somente leitura com timeout curto e sem bloquear em prompts."""
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "never"

    kwargs: Dict[str, Any] = {}
    if sys.platform == "win32":
        no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if no_window:
            kwargs["creationflags"] = no_window

    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(timeout_s),
            env=env,
            **kwargs,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError, ValueError, TypeError):
        return False, -1, ""

    return proc.returncode == 0, int(proc.returncode), (proc.stdout or "").strip()


def obter_versao_local(
    repo_dir: Union[str, Path],
    *,
    timeout_s: float = 2.5,
) -> Dict[str, Any]:
    """
    Obtém commit curto, commit completo, branch atual e data do último commit no repositório local.
    Retorna fallback seguro com `disponivel=False` se não houver `.git` ou executável `git`.
    """
    fallback: Dict[str, Any] = {
        "disponivel": False,
        "commit": None,
        "commit_completo": None,
        "branch": None,
        "data": None,
    }
    caminho = Path(repo_dir)
    if not caminho.exists() or not _tem_git_local(caminho):
        return fallback

    ok_log, _rc_log, out_log = _executar_git(
        ["log", "-1", "--format=%h%x1f%H%x1f%cs"],
        caminho,
        timeout_s=float(timeout_s),
    )
    if not ok_log or not out_log:
        return fallback

    partes = out_log.splitlines()[0].split("\x1f")
    commit_curto = partes[0].strip() if len(partes) >= 1 else ""
    commit_completo = partes[1].strip() if len(partes) >= 2 else ""
    data = partes[2].strip() if len(partes) >= 3 else ""

    if not commit_curto or not _RE_SHA.fullmatch(commit_curto):
        return fallback
    if not commit_completo or not _RE_SHA.fullmatch(commit_completo):
        commit_completo = commit_curto

    ok_br, _rc_br, out_br = _executar_git(
        ["rev-parse", "--abbrev-ref", "HEAD"],
        caminho,
        timeout_s=float(timeout_s),
    )
    branch: Optional[str] = out_br.splitlines()[0].strip() if ok_br and out_br else None
    if branch == "":
        branch = None

    return {
        "disponivel": True,
        "commit": commit_curto,
        "commit_completo": commit_completo,
        "branch": branch,
        "data": data or None,
    }


def _selecionar_sha_remoto(saida_ls_remote: str, branch: Optional[str]) -> Optional[str]:
    """Seleciona o SHA remoto correspondente à branch atual (ou `HEAD` como fallback)."""
    alvo_ref = f"refs/heads/{branch}" if branch and branch != "HEAD" else None
    sha_head: Optional[str] = None
    sha_primeiro: Optional[str] = None

    for linha in saida_ls_remote.splitlines():
        pedacos = linha.strip().split()
        if len(pedacos) < 2:
            continue
        sha, ref = pedacos[0].strip(), pedacos[1].strip()
        if not _RE_SHA_REMOTO.fullmatch(sha):
            continue
        if sha_primeiro is None:
            sha_primeiro = sha
        if alvo_ref and ref == alvo_ref:
            return sha
        if ref == "HEAD" and sha_head is None:
            sha_head = sha

    return sha_head or sha_primeiro


def verificar_atualizacao_remota(
    repo_dir: Union[str, Path],
    *,
    timeout_s: float = 3.0,
) -> Dict[str, Any]:
    """
    Verifica de forma leve e somente leitura (`git ls-remote`) se existem commits novos no remoto.
    Retorna `{"status": "atualizado" | "desatualizado" | "indisponivel", "commit_remoto": str | None, ...}`.
    """
    caminho = Path(repo_dir)
    local = obter_versao_local(caminho, timeout_s=min(float(timeout_s), 2.5))
    if not local.get("disponivel"):
        return {
            "status": "indisponivel",
            "commit_remoto": None,
            "commit_local": None,
            "branch": None,
        }

    branch = local.get("branch")
    commit_local_curto = local.get("commit")
    commit_local_full = str(local.get("commit_completo") or commit_local_curto or "")

    args_ls = (
        ["ls-remote", "origin", f"refs/heads/{branch}", "HEAD"]
        if branch and branch != "HEAD"
        else ["ls-remote", "origin", "HEAD"]
    )
    ok_ls, _rc_ls, out_ls = _executar_git(args_ls, caminho, timeout_s=float(timeout_s))
    if not ok_ls or not out_ls:
        return {
            "status": "indisponivel",
            "commit_remoto": None,
            "commit_local": commit_local_curto,
            "branch": branch,
        }

    sha_remoto = _selecionar_sha_remoto(out_ls, branch)
    if not sha_remoto:
        return {
            "status": "indisponivel",
            "commit_remoto": None,
            "commit_local": commit_local_curto,
            "branch": branch,
        }

    r_low = sha_remoto.lower()
    l_low = commit_local_full.lower()
    mesmo_commit = bool(l_low) and (
        r_low == l_low or r_low.startswith(l_low) or l_low.startswith(r_low)
    )
    if mesmo_commit:
        status = "atualizado"
    else:
        ok_anc, rc_anc, _ = _executar_git(
            ["merge-base", "--is-ancestor", sha_remoto, "HEAD"],
            caminho,
            timeout_s=min(float(timeout_s), 2.5),
        )
        status = "atualizado" if (ok_anc and rc_anc == 0) else "desatualizado"

    return {
        "status": status,
        "commit_remoto": sha_remoto[:7],
        "commit_local": commit_local_curto,
        "branch": branch,
    }


def formatar_versao_curta(info_local: Mapping[str, Any]) -> str:
    """Formata a versão local de forma enxuta (`branch@hash`, `hash` ou `local (sem Git)`)."""
    if not isinstance(info_local, Mapping) or not info_local.get("disponivel"):
        return "local (sem Git)"
    commit = str(info_local.get("commit") or "").strip()
    branch = str(info_local.get("branch") or "").strip()
    if branch and branch != "HEAD" and commit:
        return f"{branch}@{commit}"
    return commit or "local (sem Git)"
