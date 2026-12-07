# -*- coding: utf-8 -*-
"""
core/eis_share.py
Compartilhamento opcional (opt-in) de espectros/arquivos ativos entre os 4 add-ons de impedância:
  - Camada 1 pura (sem `st.*`): normalização, publicação em `dict`/primitivos/`bytes`/`DataFrame`,
    listagem excluindo a própria origem, sincronia de ordem/rótulos/cores e limpeza de vínculo.
  - Camada 2 (UI Streamlit, sem `st.sidebar` nem `st.rerun`): seletor de vínculo, indicador de origem,
    sincronização manual e botão explícito para desvincular e voltar ao upload próprio.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import pandas as pd

from core.presets_export import PALETAS_CORES

CHAVE_POOL_EIS = "_suite_eis_compartilhados"
CHAVE_VERSOES_EIS = "_suite_eis_versoes"

_SUFIXOS_VINCULO = (
    "_share_origem",
    "_share_sel",
    "_share_sync_sig",
    "_share_item_sel",
)
_RE_COR_HEX_SERIE = re.compile(r"^#[0-9a-fA-F]{6}$")


def _obter_streamlit() -> Any:
    """Importa `streamlit` sob demanda, preservando hooks de teste atribuídos em `eis_share.st`."""
    hook = globals().get("st")
    if hook is not None:
        return hook
    import streamlit as _st  # noqa: PLC0415

    return _st


def __getattr__(name: str) -> Any:
    """Fornece `eis_share.st` sob demanda (PEP 562) sem importar `streamlit` no import do módulo."""
    if name == "st":
        import streamlit as _st  # noqa: PLC0415

        return _st
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _normalizar_cor_hex_serie(cor: Any) -> Optional[str]:
    if isinstance(cor, str):
        limpo = cor.strip()
        if _RE_COR_HEX_SERIE.fullmatch(limpo):
            return limpo.upper()
    return None


def _resolver_paleta_series(
    cfg_plot: Optional[Mapping[str, Any]],
    paleta_padrao: Optional[Sequence[str]] = None,
) -> Tuple[str, ...]:
    if paleta_padrao:
        validas = tuple(
            c_norm
            for c_norm in (_normalizar_cor_hex_serie(c) for c in paleta_padrao)
            if c_norm is not None
        )
        if validas:
            return validas
    if cfg_plot:
        pal_cfg = cfg_plot.get("palette")
        if isinstance(pal_cfg, (list, tuple)):
            validas = tuple(
                c_norm
                for c_norm in (_normalizar_cor_hex_serie(c) for c in pal_cfg)
                if c_norm is not None
            )
            if validas:
                return validas
        pal_id = cfg_plot.get("palette_id")
        if isinstance(pal_id, str) and pal_id in PALETAS_CORES:
            return tuple(c.upper() for c in PALETAS_CORES[pal_id])
    return tuple(c.upper() for c in PALETAS_CORES["origin_classico"])


def _podar_chaves_revisao_series(
    st_state: MutableMapping[str, Any],
    pref: str,
    rev_antiga: int,
) -> int:
    pref_ser = f"{pref}_ser_"
    sufixo_rev = f"_{int(rev_antiga)}"
    removidas = 0
    for k in list(st_state.keys()):
        if isinstance(k, str) and k.startswith(pref_ser) and k.endswith(sufixo_rev):
            del st_state[k]
            removidas += 1
    return removidas


def _extrair_mapas_preset_series(
    nomes_ordenados: Sequence[str],
    rotulos_preset: Mapping[str, str],
    cores_preset: Mapping[str, str],
    paleta: Sequence[str],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    _ = _resolver_paleta_series(None, paleta)
    nomes_unicos: List[str] = []
    vistos: set[str] = set()
    for n in nomes_ordenados:
        s = str(n or "").strip()
        if s and s not in vistos:
            vistos.add(s)
            nomes_unicos.append(s)

    rotulos_estado: Dict[str, str] = {}
    cores_estado: Dict[str, str] = {}
    for nome in nomes_unicos:
        if nome in rotulos_preset:
            r_limpo = str(rotulos_preset[nome]).strip()
            if r_limpo and r_limpo != nome:
                rotulos_estado[nome] = r_limpo
        if nome in cores_preset:
            c_norm = _normalizar_cor_hex_serie(cores_preset[nome])
            if c_norm is not None:
                cores_estado[nome] = c_norm
    return rotulos_estado, cores_estado


# ==============================================================================
# CAMADA 1 PURA (zero chamadas `st.*`, apenas primitivos / bytes / DataFrame)
# ==============================================================================
def _digest_df_simples(df: pd.DataFrame) -> str:
    cols = "|".join(str(c) for c in df.columns)
    try:
        bruto = pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()
    except Exception:
        bruto = df.to_csv(index=False).encode("utf-8", errors="ignore")
    return hashlib.sha1(cols.encode("utf-8") + b"\x00" + bruto).hexdigest()


def normalizar_item_compartilhado(
    nome_arquivo: str,
    *,
    conteudo_bytes: Optional[bytes] = None,
    df: Optional[pd.DataFrame] = None,
    nome_canonico: str = "",
    rotulo: str = "",
    cor: str = "",
) -> Dict[str, Any]:
    """
    Normaliza um espectro/arquivo ativo em dicionário exclusivamente com tipos nativos
    (`str`, `bytes`, `pd.DataFrame` copiado ou `None`), compatível com hot-reload de `core.*`.
    """
    arq = str(nome_arquivo or "").strip()
    if not arq:
        raise ValueError("`nome_arquivo` não pode ser vazio em `normalizar_item_compartilhado`.")

    raw: Optional[bytes]
    if conteudo_bytes is not None:
        raw = bytes(conteudo_bytes)
        sha1_raw = hashlib.sha1(raw).hexdigest()
        if isinstance(df, pd.DataFrame):
            sha1_df = _digest_df_simples(df)
            sha1 = hashlib.sha1(f"{sha1_raw}|{sha1_df}".encode("utf-8")).hexdigest()
        else:
            sha1 = sha1_raw
    elif isinstance(df, pd.DataFrame):
        raw = None
        sha1 = _digest_df_simples(df)
    else:
        raw = b""
        sha1 = hashlib.sha1(arq.encode("utf-8")).hexdigest()

    can = str(nome_canonico or "").strip() or arq
    rot = str(rotulo or "").strip() or can
    cor_norm = _normalizar_cor_hex_serie(cor) or ""

    return {
        "nome_arquivo": arq,
        "conteudo_bytes": raw,
        "sha1": sha1,
        "df": df.copy() if isinstance(df, pd.DataFrame) else None,
        "nome_canonico": can,
        "rotulo": rot,
        "cor": cor_norm,
    }


def assinatura_itens_compartilhados(itens: Sequence[Mapping[str, Any]]) -> str:
    """Assinatura determinística preservando ordem, conteúdo, nome canônico, rótulo e cor."""
    partes = [
        "|".join(
            [
                str(it.get("nome_arquivo") or ""),
                str(it.get("sha1") or ""),
                str(it.get("nome_canonico") or ""),
                str(it.get("rotulo") or ""),
                str(it.get("cor") or ""),
            ]
        )
        for it in (itens or ())
    ]
    return hashlib.sha1("\n".join(partes).encode("utf-8")).hexdigest()[:16]


def publicar_espectros_eis(
    origem_id: str,
    origem_rotulo: str,
    itens_ativos: Sequence[Mapping[str, Any]],
    *,
    estado: MutableMapping[str, Any],
) -> int:
    """
    Publica os espectros/arquivos ativos de um add-on de impedância em `estado`.
    Quando `itens_ativos` está vazio, remove a entrada da origem do pool compartilhado.
    """
    oid = str(origem_id or "").strip()
    if not oid:
        raise ValueError("`origem_id` não pode ser vazio em `publicar_espectros_eis`.")
    rot_orig = str(origem_rotulo or "").strip() or oid

    pool_raw = estado.get(CHAVE_POOL_EIS)
    pool: Dict[str, Dict[str, Any]] = dict(pool_raw) if isinstance(pool_raw, Mapping) else {}
    vers_raw = estado.get(CHAVE_VERSOES_EIS)
    versoes: Dict[str, int] = (
        {str(k): int(v) for k, v in vers_raw.items()} if isinstance(vers_raw, Mapping) else {}
    )

    if not itens_ativos:
        tinha = oid in pool
        if tinha:
            del pool[oid]
            if pool:
                estado[CHAVE_POOL_EIS] = pool
            else:
                estado.pop(CHAVE_POOL_EIS, None)
            versoes[oid] = int(versoes.get(oid, 0)) + 1
            estado[CHAVE_VERSOES_EIS] = versoes
        return int(versoes.get(oid, 0))

    norm_itens = [
        normalizar_item_compartilhado(
            str(it.get("nome_arquivo") or it.get("nome_canonico") or "espectro.z"),
            conteudo_bytes=it.get("conteudo_bytes"),
            df=it.get("df") if isinstance(it.get("df"), pd.DataFrame) else None,
            nome_canonico=str(it.get("nome_canonico") or ""),
            rotulo=str(it.get("rotulo") or ""),
            cor=str(it.get("cor") or ""),
        )
        for it in itens_ativos
    ]
    assin = assinatura_itens_compartilhados(norm_itens)

    atual = pool.get(oid)
    if (
        isinstance(atual, Mapping)
        and atual.get("assinatura") == assin
        and atual.get("origem_rotulo") == rot_orig
    ):
        return int(atual.get("versao", versoes.get(oid, 1)))

    nova_ver = int(versoes.get(oid, 0)) + 1
    versoes[oid] = nova_ver
    estado[CHAVE_VERSOES_EIS] = versoes

    pool[oid] = {
        "origem_id": oid,
        "origem_rotulo": rot_orig,
        "versao": nova_ver,
        "assinatura": assin,
        "itens": norm_itens,
    }
    estado[CHAVE_POOL_EIS] = pool
    return nova_ver


def listar_origens_eis_disponiveis(
    excluir_origem_id: str,
    *,
    estado: Mapping[str, Any],
    exigir_bytes: bool = False,
) -> List[Dict[str, Any]]:
    """
    Lista origens compartilhadas com itens ativos, excluindo `excluir_origem_id`
    para impedir vínculo circular consigo mesma.
    """
    pool = estado.get(CHAVE_POOL_EIS)
    if not isinstance(pool, Mapping):
        return []

    excluir = str(excluir_origem_id or "").strip()
    saida: List[Dict[str, Any]] = []
    for oid, pac in pool.items():
        if str(oid) == excluir or not isinstance(pac, Mapping):
            continue
        itens = pac.get("itens")
        if not isinstance(itens, Sequence) or not itens:
            continue
        if exigir_bytes and not any(
            isinstance(it, Mapping) and bool(it.get("conteudo_bytes")) for it in itens
        ):
            continue
        saida.append(
            {
                "origem_id": str(pac.get("origem_id") or oid),
                "origem_rotulo": str(pac.get("origem_rotulo") or oid),
                "versao": int(pac.get("versao", 0) or 0),
                "assinatura": str(pac.get("assinatura") or ""),
                "n_itens": len(itens),
            }
        )
    saida.sort(key=lambda d: (d["origem_rotulo"].lower(), d["origem_id"]))
    return saida


def obter_espectros_compartilhados(
    origem_id: str,
    *,
    estado: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    """Retorna cópia segura (com `.copy()` dos `DataFrame`s) do pacote da origem, ou `None`."""
    pool = estado.get(CHAVE_POOL_EIS)
    if not isinstance(pool, Mapping):
        return None
    pac = pool.get(str(origem_id or "").strip())
    if not isinstance(pac, Mapping):
        return None
    itens = pac.get("itens")
    if not isinstance(itens, Sequence) or not itens:
        return None

    itens_copia: List[Dict[str, Any]] = []
    for it in itens:
        if not isinstance(it, Mapping):
            continue
        copia = dict(it)
        if isinstance(it.get("df"), pd.DataFrame):
            copia["df"] = it["df"].copy()
        itens_copia.append(copia)
    if not itens_copia:
        return None

    return {
        "origem_id": str(pac.get("origem_id") or origem_id),
        "origem_rotulo": str(pac.get("origem_rotulo") or origem_id),
        "versao": int(pac.get("versao", 0) or 0),
        "assinatura": str(pac.get("assinatura") or ""),
        "itens": itens_copia,
    }


def montar_sincronia_estilo_series(
    itens_origem: Sequence[Mapping[str, Any]],
    nomes_canonicos_destino: Sequence[str],
    paleta_destino: Sequence[str],
) -> Tuple[List[str], Dict[str, str], Dict[str, str]]:
    """
    Mapeia ordem ativa, rótulos personalizados e cores hex válidas de `itens_origem`
    para `nomes_canonicos_destino` **sem modificar os nomes canônicos do destino**.
    """
    dest_unicos: List[str] = []
    vistos_dest: set[str] = set()
    for nome in nomes_canonicos_destino or ():
        s = str(nome or "").strip()
        if s and s not in vistos_dest:
            vistos_dest.add(s)
            dest_unicos.append(s)

    if not dest_unicos:
        return [], {}, {}

    dest_set = set(dest_unicos)
    usados_dest: set[str] = set()
    pares_mapeados: List[Tuple[str, Mapping[str, Any]]] = []
    itens_nao_casados: List[Mapping[str, Any]] = []

    for it in itens_origem or ():
        can_orig = str(it.get("nome_canonico") or "").strip()
        if can_orig in dest_set and can_orig not in usados_dest:
            usados_dest.add(can_orig)
            pares_mapeados.append((can_orig, it))
        else:
            itens_nao_casados.append(it)

    dest_nao_casados = [d for d in dest_unicos if d not in usados_dest]
    if itens_nao_casados and len(itens_nao_casados) == len(dest_nao_casados):
        for nome_dest, it in zip(dest_nao_casados, itens_nao_casados):
            usados_dest.add(nome_dest)
            pares_mapeados.append((nome_dest, it))

    ordem = [nome_dest for nome_dest, _ in pares_mapeados]
    for nome_dest in dest_unicos:
        if nome_dest not in usados_dest:
            ordem.append(nome_dest)

    rotulos_brutos: Dict[str, str] = {}
    cores_brutas: Dict[str, str] = {}
    for nome_dest, it in pares_mapeados:
        can_orig = str(it.get("nome_canonico") or "").strip()
        rot_orig = str(it.get("rotulo") or "").strip()
        if rot_orig and rot_orig != can_orig and rot_orig != nome_dest:
            rotulos_brutos[nome_dest] = rot_orig
        cor_orig = _normalizar_cor_hex_serie(it.get("cor"))
        if cor_orig is not None:
            cores_brutas[nome_dest] = cor_orig

    rotulos_estado, cores_estado = _extrair_mapas_preset_series(
        ordem,
        rotulos_brutos,
        cores_brutas,
        paleta_destino,
    )
    return ordem, rotulos_estado, cores_estado


def limpar_vinculo_eis(
    share_prefix: str,
    *,
    estado: MutableMapping[str, Any],
) -> int:
    """Remove todas as chaves de vínculo compartilhado de `share_prefix` sem deixar órfãos."""
    pref = str(share_prefix or "").strip() or "eis_share"
    removidas = 0
    for suf in _SUFIXOS_VINCULO:
        k = f"{pref}{suf}"
        if k in estado:
            del estado[k]
            removidas += 1
    return removidas


def aplicar_sincronia_series_se_necessario(
    key_prefix_series: str,
    share_prefix: str,
    origem_id: str,
    versao_origem: int,
    itens_origem: Sequence[Mapping[str, Any]],
    nomes_canonicos_destino: Sequence[str],
    cfg_plot: Mapping[str, Any],
    *,
    paleta_padrao: Optional[Sequence[str]] = None,
    forcar: bool = False,
    estado: MutableMapping[str, Any],
) -> bool:
    """
    Aplica ordem, rótulos e cores da origem no estado de `render_controle_series`
    apenas quando a assinatura `(origem_id, versao_origem, nomes_destino)` muda ou `forcar=True`.
    """
    if not nomes_canonicos_destino:
        return False

    pref_link = str(share_prefix or "").strip() or "eis_share"
    k_sig = f"{pref_link}_share_sync_sig"
    sig_alvo = (str(origem_id), int(versao_origem), tuple(str(n) for n in nomes_canonicos_destino))
    if not forcar and estado.get(k_sig) == sig_alvo:
        return False

    paleta = _resolver_paleta_series(cfg_plot, paleta_padrao)
    ordem, rotulos, cores = montar_sincronia_estilo_series(
        itens_origem,
        nomes_canonicos_destino,
        paleta,
    )

    pref_ser = str(key_prefix_series or "").strip() or "series"
    k_ordem = f"{pref_ser}_series_ordem"
    k_rotulos = f"{pref_ser}_series_rotulos"
    k_cores = f"{pref_ser}_series_cores"
    k_rev = f"{pref_ser}_series_rev"

    estado[k_ordem] = list(ordem)
    estado[k_rotulos] = dict(rotulos)
    estado[k_cores] = dict(cores)
    rev_ant = int(estado.get(k_rev, 0) or 0)
    estado[k_rev] = rev_ant + 1
    _podar_chaves_revisao_series(estado, pref_ser, rev_ant)
    estado[k_sig] = sig_alvo
    return True


class ArquivoCompartilhado:
    """Adaptador efêmero com `.name` e `.getvalue()` para leitores UI (não vai para `session_state`)."""

    def __init__(self, nome: str, conteudo_bytes: bytes) -> None:
        self.name = str(nome)
        self._bytes = bytes(conteudo_bytes)

    def getvalue(self) -> bytes:
        return self._bytes


def arquivos_efemeros_do_pacote(
    pacote: Optional[Mapping[str, Any]],
) -> List[Tuple[ArquivoCompartilhado, Dict[str, Any]]]:
    """Constrói pares `(ArquivoCompartilhado, item_meta)` para itens do pacote com bytes válidos."""
    if not isinstance(pacote, Mapping):
        return []
    saida: List[Tuple[ArquivoCompartilhado, Dict[str, Any]]] = []
    for it in pacote.get("itens") or ():
        if not isinstance(it, Mapping):
            continue
        raw = it.get("conteudo_bytes")
        if raw is None or len(raw) == 0:
            continue
        nome_arq = str(it.get("nome_arquivo") or it.get("nome_canonico") or "espectro.z")
        saida.append((ArquivoCompartilhado(nome_arq, bytes(raw)), dict(it)))
    return saida


# ==============================================================================
# CAMADA 2: INTERFACE STREAMLIT (sem `st.sidebar` e sem `st.rerun`)
# ==============================================================================
def publicar_espectros_eis_ui(
    origem_id: str,
    origem_rotulo: str,
    itens_ativos: Sequence[Mapping[str, Any]],
) -> int:
    """Wrapper UI de publicação no `st.session_state` sem forçar `st.rerun`."""
    _st = _obter_streamlit()
    return publicar_espectros_eis(
        origem_id,
        origem_rotulo,
        itens_ativos,
        estado=_st.session_state,
    )


def render_seletor_vinculo_eis(
    meu_id: str,
    share_prefix: str,
    *,
    tem_upload_proprio: bool,
    exigir_bytes: bool = True,
    on_desvincular: Optional[Callable[[], None]] = None,
    estado: Optional[MutableMapping[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """
    Renderiza controle opcional de vínculo entre add-ons de impedância:
      - Quando vinculado, mostra indicador da origem e botões de sincronizar / desvincular.
      - Quando a origem esvazia ou é desativada, limpa o vínculo automaticamente sem órfãos.
      - Quando não vinculado, exibe seletor apenas se houver outra origem com itens ativos.
    Retorna `(pacote_vinculado_ou_None, forcar_sincronia)`.
    """
    _st = _obter_streamlit()
    st_state = _st.session_state if estado is None else estado
    pref = str(share_prefix or "").strip() or "eis_share"
    k_orig = f"{pref}_share_origem"
    k_sel = f"{pref}_share_sel"
    k_sig = f"{pref}_share_sync_sig"

    origem_vinc = st_state.get(k_orig)
    if origem_vinc:
        pacote = obter_espectros_compartilhados(str(origem_vinc), estado=st_state)
        sem_bytes_validos = bool(
            pacote is not None
            and exigir_bytes
            and not any(isinstance(it, Mapping) and bool(it.get("conteudo_bytes")) for it in pacote["itens"])
        )
        if pacote is None or sem_bytes_validos:
            limpar_vinculo_eis(pref, estado=st_state)
            if callable(on_desvincular):
                on_desvincular()
            if sem_bytes_validos:
                _st.info(
                    "ℹ️ A origem compartilhada não possui mais payload bruto em bytes exigido por este módulo; "
                    "o vínculo foi encerrado automaticamente."
                )
            else:
                _st.info(
                    "ℹ️ A origem compartilhada foi esvaziada ou não possui curvas ativas; "
                    "o vínculo foi encerrado automaticamente."
                )
            return None, False

        def _desvincular_cb() -> None:
            limpar_vinculo_eis(pref, estado=st_state)
            if callable(on_desvincular):
                on_desvincular()

        n_ativos = len(pacote["itens"])
        ver = int(pacote.get("versao", 1))
        suf_vinc = (
            " (upload próprio pausado enquanto vinculado)"
            if tem_upload_proprio
            else ""
        )
        _st.info(
            f"🔗 **Origem compartilhada ativa:** **{pacote['origem_rotulo']}** — "
            f"**{n_ativos}** espectro(s)/curva(s) ativo(s) (versão {ver}){suf_vinc}."
        )
        c_sync, c_desv = _st.columns([1.15, 1.35])
        clicou_sync = bool(
            c_sync.button(
                "🔄 Sincronizar ordem, rótulos e cores",
                key=f"{pref}_share_btn_sync",
                use_container_width=True,
                help="Reaplica a ordem, legendas e cores da origem neste módulo.",
            )
        )
        c_desv.button(
            "🔓 Desvincular / Usar upload próprio",
            key=f"{pref}_share_btn_desv",
            on_click=_desvincular_cb,
            use_container_width=True,
            help="Encerra o vínculo com a origem e retorna para os arquivos enviados nesta aba.",
        )
        return pacote, clicou_sync

    origens = listar_origens_eis_disponiveis(
        meu_id,
        estado=st_state,
        exigir_bytes=exigir_bytes,
    )
    if not origens:
        st_state.pop(k_sel, None)
        st_state.pop(k_sig, None)
        return None, False

    ids_origens = [o["origem_id"] for o in origens]
    rotulos_por_id = {
        o["origem_id"]: f"{o['origem_rotulo']} ({o['n_itens']} ativo(s) · v{o['versao']})"
        for o in origens
    }
    if k_sel in st_state and st_state[k_sel] not in ids_origens:
        st_state.pop(k_sel, None)

    def _vincular_cb() -> None:
        escolhida = st_state.get(k_sel)
        if escolhida in ids_origens:
            st_state[k_orig] = escolhida
            st_state.pop(k_sig, None)

    with _st.expander("🔗 Reutilizar espectros de outro módulo EIS (opcional)", expanded=not tem_upload_proprio):
        c_orig, c_vinc = _st.columns([2.2, 1.0])
        c_orig.selectbox(
            "Origem dos espectros ativos",
            options=ids_origens,
            index=0,
            format_func=lambda oid: rotulos_por_id.get(oid, oid),
            key=k_sel,
            label_visibility="collapsed",
        )
        c_vinc.button(
            "🔗 Vincular espectros",
            key=f"{pref}_share_btn_vinc",
            on_click=_vincular_cb,
            use_container_width=True,
            help="Reaproveita os espectros ativos do módulo escolhido sem precisar reenviar arquivos.",
        )
    return None, False
