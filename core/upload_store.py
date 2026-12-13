# -*- coding: utf-8 -*-
"""
core/upload_store.py
Armazenamento puro e headless de arquivos enviados pelo usuário entre trocas de add-on.

Regras de arquitetura (AGENTS.md):
  - Zero imports do Streamlit (funciona com `sys.modules["streamlit"] = None`).
  - Nunca armazena instâncias de classes customizadas em `st.session_state`:
    grava apenas tipos primitivos (`dict`, `list`, `str`, `bytes`, `int`, `bool`).
  - `ArquivoEmMemoria` é instanciado apenas sob demanda fora do `session_state`.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from typing import Any, List, Mapping, MutableMapping, Optional, Sequence, Tuple

CHAVE_STORE_UPLOADS = "_suite_uploads_sessao"
LIMITE_BYTES_SLOT = 50 * 1024 * 1024  # 50 MB por slot/add-on
LIMITE_BYTES_SESSAO = 150 * 1024 * 1024  # 150 MB totais na sessão

__all__ = [
    "ArquivoEmMemoria",
    "CHAVE_STORE_UPLOADS",
    "LIMITE_BYTES_SESSAO",
    "LIMITE_BYTES_SLOT",
    "ResultadoResolucaoUpload",
    "chave_widget_uploader",
    "limpar_uploads_slot",
    "obter_revisao_slot",
    "obter_uploads_slot",
    "resolver_uploads_slot",
    "salvar_uploads_slot",
    "total_bytes_sessao",
]


class ArquivoEmMemoria(io.BytesIO):
    """Wrapper efêmero compatível com `UploadedFile` (`.name`, `.size`, `.file_id`, `.getvalue()`)."""

    def __init__(
        self,
        conteudo: bytes,
        nome: str,
        *,
        file_id: Optional[str] = None,
        mime_type: str = "",
    ) -> None:
        raw = bytes(conteudo)
        super().__init__(raw)
        self.name: str = str(nome)
        self.size: int = len(raw)
        self.file_id: str = str(file_id) if file_id else hashlib.sha1(raw).hexdigest()[:16]
        self.type: str = str(mime_type or "")


@dataclass
class ResultadoResolucaoUpload:
    """Resultado efêmero da resolução de uploads para um slot na execução atual."""

    arquivos: List[Any]
    restaurados: bool
    excedeu_limite: bool
    bytes_tentativa: int
    key_widget: str
    rev: int


def chave_widget_uploader(slot_id: str, rev: int) -> str:
    """Mantém `slot_id` sem sufixo na revisão 0 e usa `_r{rev}` após limpeza explícita."""
    r = max(0, int(rev))
    return str(slot_id) if r <= 0 else f"{slot_id}_r{r}"


def _obter_mapa_slots_leitura(estado: Mapping[str, Any]) -> Mapping[str, Any]:
    bruto = estado.get(CHAVE_STORE_UPLOADS)
    return bruto if isinstance(bruto, Mapping) else {}


def _garantir_mapa_slots(estado: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    bruto = estado.get(CHAVE_STORE_UPLOADS)
    if not isinstance(bruto, dict):
        bruto = {}
        estado[CHAVE_STORE_UPLOADS] = bruto
    return bruto


def obter_revisao_slot(estado: Mapping[str, Any], slot_id: str) -> int:
    """Retorna a revisão atual (`>= 0`) do slot informado."""
    slots = _obter_mapa_slots_leitura(estado)
    reg = slots.get(str(slot_id))
    if not isinstance(reg, Mapping):
        return 0
    try:
        return max(0, int(reg.get("rev", 0)))
    except (TypeError, ValueError):
        return 0


def total_bytes_sessao(
    estado: Mapping[str, Any],
    *,
    excluir_slot: Optional[str] = None,
) -> int:
    """Soma o volume total em bytes atualmente persistido na sessão."""
    slots = _obter_mapa_slots_leitura(estado)
    excluir = str(excluir_slot) if excluir_slot is not None else None
    total = 0
    for sid, reg in slots.items():
        if excluir is not None and str(sid) == excluir:
            continue
        if not isinstance(reg, Mapping):
            continue
        try:
            bt = int(reg.get("bytes_total", 0))
        except (TypeError, ValueError):
            bt = 0
        if bt > 0:
            total += bt
        else:
            itens = reg.get("itens")
            if isinstance(itens, list):
                for it in itens:
                    if isinstance(it, Mapping) and isinstance(it.get("bytes"), (bytes, bytearray)):
                        total += len(it["bytes"])
    return int(total)


def _extrair_bytes_arquivo(arq: Any) -> bytes:
    """Extrai bytes crus de um objeto compatível com UploadedFile sem mutar sua posição final."""
    gv = getattr(arq, "getvalue", None)
    if callable(gv):
        raw = gv()
        return bytes(raw) if not isinstance(raw, bytes) else raw

    rd = getattr(arq, "read", None)
    if callable(rd):
        sk = getattr(arq, "seek", None)
        if callable(sk):
            try:
                sk(0)
            except Exception:
                pass
        raw = rd()
        if callable(sk):
            try:
                sk(0)
            except Exception:
                pass
        return bytes(raw) if not isinstance(raw, bytes) else raw

    raise TypeError(f"Objeto de upload inválido: {type(arq).__name__}")


def _normalizar_enviados(enviados: Any, *, multiplos: bool) -> List[Any]:
    if enviados is None:
        return []
    if isinstance(enviados, (list, tuple)):
        lista = [x for x in enviados if x is not None]
    else:
        lista = [enviados]
    if not multiplos and len(lista) > 1:
        return [lista[0]]
    return lista


def salvar_uploads_slot(
    estado: MutableMapping[str, Any],
    slot_id: str,
    arquivos: Sequence[Any],
    *,
    widget_preenchido: bool = True,
    limite_slot_bytes: int = LIMITE_BYTES_SLOT,
    limite_sessao_bytes: int = LIMITE_BYTES_SESSAO,
) -> Tuple[bool, int]:
    """
    Salva lista de arquivos em `estado[CHAVE_STORE_UPLOADS][slot_id]` usando apenas primitivos.
    Retorna `(salvo_com_sucesso, bytes_tentativa)`. Se exceder o limite de slot ou sessão,
    limpa o slot para não ressuscitar payload antigo e retorna `(False, bytes_tentativa)`.
    """
    sid = str(slot_id)
    rev_atual = obter_revisao_slot(estado, sid)
    itens: List[dict] = []
    bytes_novo = 0

    for idx, arq in enumerate(arquivos):
        raw = _extrair_bytes_arquivo(arq)
        tam = len(raw)
        bytes_novo += tam
        nome = str(getattr(arq, "name", None) or f"arquivo_{idx + 1}")
        fid = hashlib.sha1(raw).hexdigest()[:16]
        itens.append(
            {
                "name": nome,
                "bytes": raw,
                "size": int(tam),
                "file_id": fid,
            }
        )

    slots = _garantir_mapa_slots(estado)
    bytes_outros = total_bytes_sessao(estado, excluir_slot=sid)

    if bytes_novo > int(limite_slot_bytes) or (bytes_outros + bytes_novo) > int(limite_sessao_bytes):
        slots[sid] = {
            "itens": [],
            "rev": int(rev_atual),
            "widget_preenchido": bool(widget_preenchido),
            "bytes_total": 0,
        }
        return False, int(bytes_novo)

    slots[sid] = {
        "itens": itens,
        "rev": int(rev_atual),
        "widget_preenchido": bool(widget_preenchido),
        "bytes_total": int(bytes_novo),
    }
    return True, int(bytes_novo)


def obter_uploads_slot(estado: Mapping[str, Any], slot_id: str) -> List[ArquivoEmMemoria]:
    """Reconstrói objetos `ArquivoEmMemoria` efêmeros a partir dos primitivos salvos no slot."""
    slots = _obter_mapa_slots_leitura(estado)
    reg = slots.get(str(slot_id))
    if not isinstance(reg, Mapping):
        return []
    itens = reg.get("itens")
    if not isinstance(itens, list):
        return []

    saida: List[ArquivoEmMemoria] = []
    for it in itens:
        if not isinstance(it, Mapping):
            continue
        raw = it.get("bytes")
        nome = it.get("name")
        if not isinstance(raw, (bytes, bytearray)) or not isinstance(nome, str):
            continue
        fid = it.get("file_id")
        saida.append(
            ArquivoEmMemoria(
                bytes(raw),
                nome,
                file_id=str(fid) if isinstance(fid, str) and fid else None,
            )
        )
    return saida


def limpar_uploads_slot(
    estado: MutableMapping[str, Any],
    slot_id: str,
    *,
    incrementar_rev: bool = True,
) -> int:
    """Esvazia o slot e opcionalmente incrementa `rev` para zerar o `st.file_uploader` na próxima renderização."""
    sid = str(slot_id)
    rev_atual = obter_revisao_slot(estado, sid)
    nova_rev = rev_atual + 1 if incrementar_rev else rev_atual
    slots = _garantir_mapa_slots(estado)
    slots[sid] = {
        "itens": [],
        "rev": int(nova_rev),
        "widget_preenchido": False,
        "bytes_total": 0,
    }
    return int(nova_rev)


def resolver_uploads_slot(
    estado: MutableMapping[str, Any],
    slot_id: str,
    enviados: Any,
    *,
    estava_montado: bool,
    multiplos: bool = False,
    limite_slot_bytes: int = LIMITE_BYTES_SLOT,
    limite_sessao_bytes: int = LIMITE_BYTES_SESSAO,
) -> ResultadoResolucaoUpload:
    """
    Resolve a lista efetiva de uploads para o slot na execução atual:
      1) Upload novo no widget -> salva e retorna os arquivos enviados.
      2) Retorno vazio com widget desmontado (`estava_montado=False`) ou já em modo restaurado
         -> restaura automaticamente os itens do store (`restaurados=True`).
      3) Retorno vazio com usuário removendo no `×` na mesma aba (`estava_montado=True` e `widget_preenchido=True`)
         -> limpa o store sem ressuscitar os arquivos.
    """
    sid = str(slot_id)
    lista_enviados = _normalizar_enviados(enviados, multiplos=multiplos)

    slots_leitura = _obter_mapa_slots_leitura(estado)
    reg_atual = slots_leitura.get(sid)
    rev_atual = obter_revisao_slot(estado, sid)
    key_w = chave_widget_uploader(sid, rev_atual)

    widget_preenchido_ant = bool(reg_atual.get("widget_preenchido", False)) if isinstance(reg_atual, Mapping) else False
    itens_salvos = reg_atual.get("itens") if isinstance(reg_atual, Mapping) else None
    tinha_itens = isinstance(itens_salvos, list) and len(itens_salvos) > 0

    if lista_enviados:
        salvo, n_bytes = salvar_uploads_slot(
            estado,
            sid,
            lista_enviados,
            widget_preenchido=True,
            limite_slot_bytes=limite_slot_bytes,
            limite_sessao_bytes=limite_sessao_bytes,
        )
        return ResultadoResolucaoUpload(
            arquivos=lista_enviados,
            restaurados=False,
            excedeu_limite=not salvo,
            bytes_tentativa=n_bytes,
            key_widget=key_w,
            rev=rev_atual,
        )

    if estava_montado and widget_preenchido_ant:
        limpar_uploads_slot(estado, sid, incrementar_rev=False)
        return ResultadoResolucaoUpload(
            arquivos=[],
            restaurados=False,
            excedeu_limite=False,
            bytes_tentativa=0,
            key_widget=key_w,
            rev=rev_atual,
        )

    if tinha_itens:
        slots = _garantir_mapa_slots(estado)
        reg_mut = slots.get(sid)
        if isinstance(reg_mut, dict):
            reg_mut["widget_preenchido"] = False
        rest = obter_uploads_slot(estado, sid)
        return ResultadoResolucaoUpload(
            arquivos=rest,
            restaurados=bool(rest),
            excedeu_limite=False,
            bytes_tentativa=0,
            key_widget=key_w,
            rev=rev_atual,
        )

    return ResultadoResolucaoUpload(
        arquivos=[],
        restaurados=False,
        excedeu_limite=False,
        bytes_tentativa=0,
        key_widget=key_w,
        rev=rev_atual,
    )
