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
import math
from dataclasses import dataclass
from typing import Any, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

CHAVE_STORE_UPLOADS = "_suite_uploads_sessao"
CHAVE_STORE_PARAMS = "_suite_params_sessao"
LIMITE_BYTES_SLOT = 50 * 1024 * 1024  # 50 MB por slot/add-on
LIMITE_BYTES_SESSAO = 150 * 1024 * 1024  # 150 MB totais na sessão
_AUSENTE = object()

__all__ = [
    "ArquivoEmMemoria",
    "CHAVE_STORE_PARAMS",
    "CHAVE_STORE_UPLOADS",
    "LIMITE_BYTES_SESSAO",
    "LIMITE_BYTES_SLOT",
    "ResultadoResolucaoUpload",
    "chave_widget_uploader",
    "limpar_uploads_slot",
    "obter_bool_sessao",
    "obter_indice_opcao_sessao",
    "obter_numero_sessao",
    "obter_param_sessao",
    "obter_revisao_slot",
    "obter_uploads_slot",
    "resolver_uploads_slot",
    "restaurar_widgets_sem_default_sessao",
    "salvar_param_sessao",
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


# ==============================================================================
# ESPELHO PURO DE PARÂMETROS FIXOS (SEM STREAMLIT, APENAS TIPOS PRIMITIVOS)
# ==============================================================================
def _valor_primitivo_param(valor: Any) -> Any:
    """Converte `valor` para tipo primitivo seguro (`bool`, `int`, `float` finito ou `str`)."""
    if hasattr(valor, "item") and callable(getattr(valor, "item", None)):
        try:
            valor = valor.item()
        except Exception:
            return None
    if isinstance(valor, bool):
        return bool(valor)
    if isinstance(valor, int):
        return int(valor)
    if isinstance(valor, float):
        return float(valor) if math.isfinite(valor) else None
    if isinstance(valor, str):
        return str(valor)
    return None


def obter_param_sessao(
    estado: Optional[Mapping[str, Any]],
    namespace: str,
    chave: str,
    padrao: Any = None,
) -> Any:
    """Lê um parâmetro primitivo salvo em `estado[CHAVE_STORE_PARAMS][namespace][chave]`."""
    if not isinstance(estado, Mapping):
        return padrao
    raiz = estado.get(CHAVE_STORE_PARAMS)
    if not isinstance(raiz, Mapping):
        return padrao
    ns_map = raiz.get(str(namespace))
    if not isinstance(ns_map, Mapping):
        return padrao
    ch = str(chave)
    if ch not in ns_map:
        return padrao
    return ns_map[ch]


def salvar_param_sessao(
    estado: Optional[MutableMapping[str, Any]],
    namespace: str,
    chave: str,
    valor: Any,
) -> bool:
    """Grava apenas tipos primitivos finitos no espelho não-widget `CHAVE_STORE_PARAMS`."""
    if not isinstance(estado, MutableMapping):
        return False
    prim = _valor_primitivo_param(valor)
    if prim is None:
        return False
    raiz = estado.get(CHAVE_STORE_PARAMS)
    if not isinstance(raiz, dict):
        raiz = {}
        estado[CHAVE_STORE_PARAMS] = raiz
    ns = str(namespace)
    ns_map = raiz.get(ns)
    if not isinstance(ns_map, dict):
        ns_map = {}
        raiz[ns] = ns_map
    ns_map[str(chave)] = prim
    return True


def obter_indice_opcao_sessao(
    estado: Optional[Mapping[str, Any]],
    namespace: str,
    chave: str,
    opcoes: Sequence[Any],
    padrao_index: int = 0,
) -> int:
    """Retorna o índice válido em `opcoes` para o valor salvo, com fallback seguro para `padrao_index`."""
    lista = list(opcoes)
    if not lista:
        return 0
    def_idx = max(0, min(len(lista) - 1, int(padrao_index)))
    salvo = obter_param_sessao(estado, namespace, chave, _AUSENTE)
    if salvo is _AUSENTE:
        return def_idx
    for idx, opt in enumerate(lista):
        if isinstance(salvo, bool) or isinstance(opt, bool):
            if type(salvo) is type(opt) and salvo == opt:
                return idx
        elif salvo == opt:
            return idx
    return def_idx


def obter_numero_sessao(
    estado: Optional[Mapping[str, Any]],
    namespace: str,
    chave: str,
    padrao: Union[int, float],
    *,
    min_val: Optional[Union[int, float]] = None,
    max_val: Optional[Union[int, float]] = None,
    tipo: Optional[type] = None,
) -> Union[int, float]:
    """Lê número salvo validando `math.isfinite`, `[min_val, max_val]` e tipo exato (`int` vs. `float`)."""
    if tipo in (int, float):
        alvo_tipo: type = tipo
    elif isinstance(padrao, int) and not isinstance(padrao, bool):
        alvo_tipo = int
    else:
        alvo_tipo = float

    if alvo_tipo is int:
        padrao_norm: Union[int, float] = int(round(float(padrao)))
        if min_val is not None and padrao_norm < int(min_val):
            padrao_norm = int(min_val)
        if max_val is not None and padrao_norm > int(max_val):
            padrao_norm = int(max_val)
    else:
        padrao_norm = float(padrao)
        if not math.isfinite(padrao_norm):
            padrao_norm = 0.0
        if min_val is not None and padrao_norm < float(min_val):
            padrao_norm = float(min_val)
        if max_val is not None and padrao_norm > float(max_val):
            padrao_norm = float(max_val)

    salvo = obter_param_sessao(estado, namespace, chave, _AUSENTE)
    if hasattr(salvo, "item") and callable(getattr(salvo, "item", None)):
        try:
            salvo = salvo.item()
        except Exception:
            return padrao_norm
    if salvo is _AUSENTE or salvo is None or isinstance(salvo, bool) or not isinstance(salvo, (int, float)):
        return padrao_norm

    fv = float(salvo)
    if not math.isfinite(fv):
        return padrao_norm
    if min_val is not None and fv < float(min_val):
        return padrao_norm
    if max_val is not None and fv > float(max_val):
        return padrao_norm

    if alvo_tipo is int:
        if not fv.is_integer():
            return padrao_norm
        return int(fv)
    return float(fv)


def obter_bool_sessao(
    estado: Optional[Mapping[str, Any]],
    namespace: str,
    chave: str,
    padrao: bool = False,
) -> bool:
    """Lê booleano salvo estritamente (`isinstance(..., bool)`), com fallback para `padrao`."""
    salvo = obter_param_sessao(estado, namespace, chave, _AUSENTE)
    if isinstance(salvo, bool):
        return bool(salvo)
    return bool(padrao)


def restaurar_widgets_sem_default_sessao(
    estado: Optional[MutableMapping[str, Any]],
    namespace: str,
    specs: Mapping[str, Mapping[str, Any]],
) -> int:
    """
    Padrão B: restaura `estado[widget_key]` a partir de `CHAVE_STORE_PARAMS` apenas quando
    `widget_key not in estado`, validando opções, finitude, faixa e tipo.
    """
    if not isinstance(estado, MutableMapping):
        return 0
    restauradas = 0
    for widget_key, spec in specs.items():
        wk = str(widget_key)
        if wk in estado:
            continue
        param_nome = str(spec.get("param", wk))
        salvo = obter_param_sessao(estado, namespace, param_nome, _AUSENTE)
        if salvo is _AUSENTE or salvo is None:
            continue

        tipo = str(spec.get("tipo", "")).strip().lower()
        if tipo == "opcao":
            opcoes = list(spec.get("opcoes") or ())
            for opt in opcoes:
                iguais = (
                    (type(salvo) is type(opt) and salvo == opt)
                    if (isinstance(salvo, bool) or isinstance(opt, bool))
                    else (salvo == opt)
                )
                if iguais:
                    estado[wk] = opt
                    restauradas += 1
                    break
        elif tipo == "bool":
            if isinstance(salvo, bool):
                estado[wk] = bool(salvo)
                restauradas += 1
        elif tipo in ("int", "float"):
            if hasattr(salvo, "item") and callable(getattr(salvo, "item", None)):
                try:
                    salvo = salvo.item()
                except Exception:
                    continue
            if isinstance(salvo, bool) or not isinstance(salvo, (int, float)):
                continue
            fv = float(salvo)
            if not math.isfinite(fv):
                continue
            min_v = spec.get("min_val")
            max_v = spec.get("max_val")
            if min_v is not None and fv < float(min_v):
                continue
            if max_v is not None and fv > float(max_v):
                continue
            if tipo == "int":
                if not fv.is_integer():
                    continue
                estado[wk] = int(fv)
                restauradas += 1
            else:
                estado[wk] = float(fv)
                restauradas += 1
    return restauradas
