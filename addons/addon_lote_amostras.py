# -*- coding: utf-8 -*-
"""
addons/addon_lote_amostras.py
Processamento em lote por AMOSTRA CANÔNICA: vários arquivos de uma vez, vínculo explícito
arquivo -> (amostra canônica, técnica, saídas, grupo de gráfico), execução com isolamento de erros
e registro em core/resultados.py (o que alimenta automaticamente o addon_relatorio_consolidado
e as report_extensions/).

Divisão de responsabilidades (para manter a lógica testável fora do Streamlit):
  core/lote.py           lógica PURA: plano, sugestões, validação, JSON, execução em lote, resumo
  core/lote_tecnicas.py  adaptadores das técnicas (parsers + funções puras dos add-ons existentes)
  este arquivo           só widgets, estado de sessão e apresentação

Estado de sessão (todos tipos simples, sobrevivem ao hot reload de core/):
  lote_linhas, lote_sel, lote_opcoes, lote_parametros, lote_saidas, lote_ultimo, lote_versao_vista,
  lote_rev (recria a grade quando o plano muda por ação rápida/importação), lote_cache_hash, lote_zip,
  lote_graficos_cfg (título e legendas personalizadas por número de gráfico conjunto).

Não usa st.sidebar nem st.rerun(); roda dentro do @st.fragment criado pelo app.py.
"""

import hashlib
import json
from dataclasses import asdict
from datetime import date
from typing import Any, Dict, List, MutableMapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from core import lote as nucleo
from core import lote_tecnicas as tec_mod
from core import resultados as registro_central
from core.i18n import DEFAULT_LOCALE, normalize_locale, t, translate_addon_title
from core.plotting import botao_download_csv
from core.presets_export import (
    PALETAS_CORES,
    PRESETS_VISUALIZACAO,
    PacoteExportacaoZip,
    ROTULOS_PALETAS,
    aplicar_preset_cfg,
)
from core.ui import (
    cabecalho_secao,
    linha_metricas,
    msg_aviso,
    msg_sem_dados,
    painel_entrada,
)

TITLE = "Processamento em Lote"
ICON = "🗂️"
ORDER = 980

KEY = "lote"
TIPOS_UPLOAD = None
OPCOES_PADRAO: Dict[str, Any] = {
    "prefixo": "",
    "modo_data": nucleo.DATA_NENHUMA,
    "data_fixa": "",
    "remover_tokens": True,
    "auto_sugerir": True,
    "politica_conflito": nucleo.CONFLITO_SUBSTITUIR,
    "somente_pendentes": False,
    "max_itens_zip": 30,
}


# ==============================================================================
# INTERNACIONALIZAÇÃO (UI)
# ==============================================================================
def _idioma_atual() -> str:
    return normalize_locale(st.session_state.get("idioma", DEFAULT_LOCALE))


def _tr(chave_tr: str, **kwargs: Any) -> str:
    idioma = st.session_state.get("idioma", DEFAULT_LOCALE)
    return t(f"addons.lote_amostras.{chave_tr}", lang=idioma, **kwargs)


def _rotulo_tecnica_ui(tec: nucleo.TecnicaLote, idioma: Optional[str] = None) -> str:
    loc = normalize_locale(_idioma_atual() if idioma is None else idioma)
    if loc == DEFAULT_LOCALE or not tec.origem_modulo:
        return tec.rotulo
    return translate_addon_title(tec.origem_modulo, tec.rotulo, lang=loc)


def _rotulos_tecnicas_ui(
    tecnicas: Dict[str, nucleo.TecnicaLote],
    idioma: Optional[str] = None,
) -> Dict[str, str]:
    loc = normalize_locale(_idioma_atual() if idioma is None else idioma)
    brutos = {tid: _rotulo_tecnica_ui(tec, loc) for tid, tec in tecnicas.items()}
    contagem: Dict[str, int] = {}
    for rot in brutos.values():
        contagem[rot] = contagem.get(rot, 0) + 1
    return {
        tid: (f"{rot} ({tid})" if contagem[rot] > 1 else rot)
        for tid, rot in brutos.items()
    }


def _rotulos_modo_data_ui() -> Dict[str, str]:
    return {
        nucleo.DATA_NENHUMA: _tr("modo_data_nenhuma"),
        nucleo.DATA_FIXA: _tr("modo_data_fixa"),
        nucleo.DATA_NOME: _tr("modo_data_nome"),
    }


def _rotulos_politica_conflito_ui() -> Dict[str, str]:
    return {
        nucleo.CONFLITO_SUBSTITUIR: _tr("conflito_substituir"),
        nucleo.CONFLITO_MANTER: _tr("conflito_manter"),
    }


def _rotulos_perfil_saida_ui() -> Dict[str, str]:
    return {
        nucleo.PERFIL_PADRAO: _tr("perfil_padrao"),
        nucleo.PERFIL_METRICAS: _tr("perfil_metricas"),
        nucleo.PERFIL_TODOS: _tr("perfil_todos"),
    }


def _rotulos_status_ui() -> Dict[str, str]:
    return {
        nucleo.PENDENTE: _tr("status_pendente"),
        nucleo.OK: _tr("status_ok"),
        nucleo.ERRO: _tr("status_erro"),
        nucleo.IGNORADO: _tr("status_ignorado"),
    }


def _rotulos_status_icone_ui() -> Dict[str, str]:
    return {
        nucleo.PENDENTE: _tr("status_icone_pendente"),
        nucleo.OK: _tr("status_icone_ok"),
        nucleo.ERRO: _tr("status_icone_erro"),
        nucleo.IGNORADO: _tr("status_icone_ignorado"),
    }


def _rotulos_presets_ui() -> Dict[str, str]:
    return {
        "sidebar_global": _tr("preset_sidebar_global"),
        "artigo_nature_okabe": _tr("preset_artigo_nature_okabe"),
        "artigo_duplo_tol": _tr("preset_artigo_duplo_tol"),
        "tese_abnt": _tr("preset_tese_abnt"),
        "apresentacao_slides": _tr("preset_apresentacao_slides"),
        "impressao_pb": _tr("preset_impressao_pb"),
    }


def _rotulos_paletas_ui() -> Dict[str, str]:
    return {
        "_preset_": _tr("paleta_auto_preset"),
        "origin_classico": _tr("paleta_origin_classico"),
        "okabe_ito": _tr("paleta_okabe_ito"),
        "tol_bright": _tr("paleta_tol_bright"),
        "tol_muted": _tr("paleta_tol_muted"),
        "grayscale_pub": _tr("paleta_grayscale_pub"),
    }


# ==============================================================================
# ESTADO DE SESSÃO
# ==============================================================================
def _linhas_da_sessao() -> List[nucleo.LinhaPlano]:
    return [nucleo.LinhaPlano.de_dict(d) for d in st.session_state.get("lote_linhas", [])]


def _salvar_linhas(linhas: List[nucleo.LinhaPlano]) -> None:
    st.session_state["lote_linhas"] = [l.para_dict() for l in linhas]


def _msg(texto: str, nivel: str = "sucesso") -> None:
    """Enfileira uma mensagem de ação; render() a exibe no TOPO da mesma execução (nada fica para a próxima interação)."""
    st.session_state.setdefault("lote_msgs_run", []).append((texto, nivel))


def _podar_revisoes_editor(store: Optional[MutableMapping[str, Any]] = None) -> int:
    """Remove chaves `lote_editor_<rev>_*` de revisões anteriores do editor."""
    alvo = st.session_state if store is None else store
    rev_atual = int(alvo.get("lote_rev", 0))
    pref_atual = f"lote_editor_{rev_atual}_"
    removidas = 0
    for k in list(alvo.keys()):
        if isinstance(k, str) and k.startswith("lote_editor_") and not k.startswith(pref_atual):
            del alvo[k]
            removidas += 1
    return removidas


def _bump_editor() -> None:
    """Recria a grade (nova key) quando o plano mudou por ação programática."""
    st.session_state["lote_rev"] = int(st.session_state.get("lote_rev", 0)) + 1
    _podar_revisoes_editor()


def _ident_upload(arq: Any) -> str:
    return f"{arq.name}|{getattr(arq, 'size', '')}|{getattr(arq, 'file_id', '')}"


def _podar_estado_lote_apos_mudanca_arquivos(
    linhas: Sequence[nucleo.LinhaPlano],
    *,
    chaves_antes: set,
    idents_ativos: set,
    store: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Invalida cache `.zip`, filtra itens órfãos de `lote_ultimo` e poda caches de hash/editor."""
    alvo = st.session_state if store is None else store
    alvo.pop("lote_zip", None)
    alvo.pop("lote_zip_assin", None)

    ultimo = alvo.get("lote_ultimo")
    if isinstance(ultimo, dict) and isinstance(ultimo.get("itens"), list):
        arqs_preservados = {l.arquivo for l in linhas if l.chave in chaves_antes}
        itens_filtrados = [
            it for it in ultimo["itens"]
            if isinstance(it, dict)
            and it.get("arquivos")
            and all(arq in arqs_preservados for arq in it["arquivos"])
        ]
        if itens_filtrados:
            ultimo["itens"] = itens_filtrados
        else:
            alvo.pop("lote_ultimo", None)

    cache_hash = alvo.get("lote_cache_hash")
    if isinstance(cache_hash, dict):
        for k in [chave for chave in cache_hash if chave not in idents_ativos]:
            del cache_hash[k]

    _podar_revisoes_editor(store=alvo)


def _impressao_digital(arq: Any) -> Tuple[str, int, str]:
    """(nome, tamanho, hash) do arquivo enviado; o hash é calculado uma vez por arquivo e guardado na sessão."""
    cache: Dict[str, Tuple[int, str]] = st.session_state.setdefault("lote_cache_hash", {})
    ident = _ident_upload(arq)
    if ident not in cache:
        dados = arq.getvalue()
        cache[ident] = (len(dados), nucleo.hash_conteudo(dados))
    tamanho, hash_ = cache[ident]
    return str(arq.name), tamanho, hash_


# ==============================================================================
# PARÂMETROS POR TÉCNICA (widgets). Defaults = os defaults dos próprios add-ons.
# ==============================================================================
def _chave_p(tid: str, nome: str) -> str:
    return f"lote_p_{tid}_{nome}"


def _val(tid: str, nome: str, padrao: Any) -> Any:
    return st.session_state.get("lote_parametros", {}).get(tid, {}).get(nome, padrao)


def _faixa(
    tid: str,
    rotulo: str,
    padrao_min: float,
    padrao_max: float,
    nome: str = "faixa_log_f",
    atual: Optional[List[float]] = None,
) -> Optional[List[float]]:
    """Checkbox 'restringir' + dois números; None = usar o intervalo inteiro. `atual` = valor já salvo (ou importado)."""
    usar = st.checkbox(_tr("chk_restringir_faixa", rotulo=rotulo), value=atual is not None, key=_chave_p(tid, nome + "_usar"))
    if not usar:
        return None
    c1, c2 = st.columns(2)
    lo = c1.number_input(_tr("input_minimo"), value=float(atual[0]) if atual else padrao_min, step=0.1, key=_chave_p(tid, nome + "_min"))
    hi = c2.number_input(_tr("input_maximo"), value=float(atual[1]) if atual else padrao_max, step=0.1, key=_chave_p(tid, nome + "_max"))
    return [float(lo), float(hi)]


def _carregar_tecnicas_ativas() -> Tuple[Dict[str, nucleo.TecnicaLote], List[str]]:
    """Descobre plug-ins de lote dos add-ons ativos ou do catálogo oficial dinâmico."""
    descritores = st.session_state.get(nucleo.CHAVE_MODULOS_ATIVOS)
    if descritores is not None:
        return nucleo.descobrir_tecnicas_lote(descritores)
    return nucleo.descobrir_tecnicas_lote(
        None,
        tecnicas_legado=tec_mod.construir_tecnicas(),
    )


def _igual_opcao(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    return a == b


def _render_parametros_schema(tid: str, tec: nucleo.TecnicaLote) -> Dict[str, Any]:
    """Renderiza widgets declarativos de `tec.parametros_schema` sem acoplar o `core/`."""
    p: Dict[str, Any] = {}
    for campo in tec.parametros_schema:
        disabled = False
        if campo.visivel_se is not None:
            dep_chave, dep_val = campo.visivel_se
            dep_atual = p[dep_chave] if dep_chave in p else _val(tid, dep_chave, None)
            disabled = not _igual_opcao(dep_atual, dep_val)

        chave_w = _chave_p(tid, campo.chave)
        ajuda = campo.ajuda or None
        atual = _val(tid, campo.chave, campo.padrao)

        if campo.tipo == "bool":
            p[campo.chave] = bool(
                st.checkbox(campo.rotulo, value=bool(atual), key=chave_w, disabled=disabled, help=ajuda)
            )
        elif campo.tipo == "int":
            val_int = int(atual if atual is not None else (campo.padrao if campo.padrao is not None else (campo.min_val if campo.min_val is not None else 0)))
            kw: Dict[str, Any] = {"step": int(campo.step) if campo.step is not None else 1}
            if campo.min_val is not None:
                kw["min_value"] = int(campo.min_val)
                val_int = max(val_int, kw["min_value"])
            if campo.max_val is not None:
                kw["max_value"] = int(campo.max_val)
                val_int = min(val_int, kw["max_value"])
            p[campo.chave] = int(
                st.number_input(campo.rotulo, value=val_int, key=chave_w, disabled=disabled, help=ajuda, **kw)
            )
        elif campo.tipo == "float":
            val_flt = float(atual if atual is not None else (campo.padrao if campo.padrao is not None else (campo.min_val if campo.min_val is not None else 0.0)))
            kw_f: Dict[str, Any] = {"step": float(campo.step) if campo.step is not None else 0.1}
            if campo.min_val is not None:
                kw_f["min_value"] = float(campo.min_val)
                val_flt = max(val_flt, kw_f["min_value"])
            if campo.max_val is not None:
                kw_f["max_value"] = float(campo.max_val)
                val_flt = min(val_flt, kw_f["max_value"])
            if campo.formato:
                kw_f["format"] = campo.formato
            p[campo.chave] = float(
                st.number_input(campo.rotulo, value=val_flt, key=chave_w, disabled=disabled, help=ajuda, **kw_f)
            )
        elif campo.tipo == "select":
            opcoes = list(campo.opcoes)
            idx = next((i for i, opt in enumerate(opcoes) if _igual_opcao(opt, atual)), 0)
            rot_map = dict(campo.rotulos_opcoes)

            def _fmt_opt(x: Any, r: Dict[Any, str] = rot_map) -> str:
                for k, v in r.items():
                    if _igual_opcao(x, k):
                        return v
                return str(x)

            kw_s: Dict[str, Any] = {"format_func": _fmt_opt} if rot_map else {}
            p[campo.chave] = st.selectbox(
                campo.rotulo, opcoes, index=idx, key=chave_w, disabled=disabled, help=ajuda, **kw_s
            )
        elif campo.tipo == "text":
            p[campo.chave] = str(
                st.text_input(campo.rotulo, value=str(atual if atual is not None else ""), key=chave_w, disabled=disabled, help=ajuda)
            )
        elif campo.tipo == "range_optional":
            if disabled:
                p[campo.chave] = None
            else:
                lo_def = float(campo.min_val) if campo.min_val is not None else 0.0
                hi_def = float(campo.max_val) if campo.max_val is not None else 1.0
                atual_rng = list(atual) if isinstance(atual, (list, tuple)) and len(atual) == 2 else None
                p[campo.chave] = _faixa(tid, campo.rotulo, lo_def, hi_def, campo.chave, atual_rng)
    return p


# ==============================================================================
# SEÇÕES DA INTERFACE
# ==============================================================================
def _banner_registro() -> None:
    """Estado do registro central e sincronia por versao() (mesma ideia do relatório consolidado)."""
    total = registro_central.total()
    do_lote = len(registro_central.listar(origem=nucleo.ORIGEM_LOTE))
    st.caption(_tr("banner_registro", total=total, do_lote=do_lote, versao=registro_central.versao()))


def _secao_opcoes(tecnicas: Dict[str, nucleo.TecnicaLote], linhas: List[nucleo.LinhaPlano]) -> Dict[str, Any]:
    atuais = {**OPCOES_PADRAO, **st.session_state.get("lote_opcoes", {})}
    rot_modo_data = _rotulos_modo_data_ui()
    rot_politica = _rotulos_politica_conflito_ui()
    with st.expander(_tr("expander_opcoes"), expanded=False):
        st.caption(_tr("caption_opcoes"))
        c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
        prefixo = c1.text_input(_tr("input_prefixo_serie"), value=str(atuais["prefixo"]), key="lote_opt_prefixo")
        modo_data = c2.selectbox(
            _tr("sel_modo_data"),
            list(nucleo.MODOS_DATA),
            index=list(nucleo.MODOS_DATA).index(atuais["modo_data"]) if atuais["modo_data"] in nucleo.MODOS_DATA else 0,
            format_func=lambda k: rot_modo_data.get(k, k),
            key="lote_opt_modo_data",
        )
        try:
            data_padrao = date.fromisoformat(atuais["data_fixa"]) if atuais["data_fixa"] else date.today()
        except ValueError:
            data_padrao = date.today()
        data_fixa = c3.date_input(_tr("input_data_fixa"), value=data_padrao, key="lote_opt_data_fixa", disabled=modo_data != nucleo.DATA_FIXA)
        c4, c5 = st.columns(2)
        remover = c4.checkbox(_tr("chk_remover_tokens"), value=bool(atuais["remover_tokens"]), key="lote_opt_remover")
        auto = c5.checkbox(_tr("chk_auto_sugerir"), value=bool(atuais["auto_sugerir"]), key="lote_opt_auto")
        politica = st.radio(
            _tr("radio_politica_conflito"),
            list(nucleo.POLITICAS_CONFLITO),
            index=list(nucleo.POLITICAS_CONFLITO).index(atuais["politica_conflito"]) if atuais["politica_conflito"] in nucleo.POLITICAS_CONFLITO else 0,
            format_func=lambda k: rot_politica.get(k, k),
            key="lote_opt_politica",
            horizontal=True,
        )
        c6, c7 = st.columns(2)
        so_pend = c6.checkbox(_tr("chk_somente_pendentes"), value=bool(atuais["somente_pendentes"]), key="lote_opt_so_pend")
        max_zip = int(c7.number_input(_tr("input_max_zip"), min_value=1, max_value=500, value=int(atuais["max_itens_zip"]), step=5, key="lote_opt_max_zip"))

        b1, b2, b3 = st.columns(3)
        kw = dict(prefixo=prefixo, modo_data=modo_data, data_fixa=data_fixa, remover_tokens_tecnica=remover)
        if b1.button(_tr("btn_sugerir_vazias"), use_container_width=True, key="lote_btn_sugerir"):
            n = nucleo.aplicar_sugestoes(linhas, tecnicas, sobrescrever=False, **kw)
            _msg(_tr("msg_sugeridos", qtd=n))
            _salvar_linhas(linhas)
            _bump_editor()
        if b2.button(_tr("btn_recalcular_sugestoes"), use_container_width=True, key="lote_btn_sugerir_sobrescrever"):
            n = nucleo.aplicar_sugestoes(linhas, tecnicas, sobrescrever=True, **kw)
            _msg(_tr("msg_recalculados", qtd=n))
            _salvar_linhas(linhas)
            _bump_editor()
        if b3.button(_tr("btn_limpar_mapeamento"), use_container_width=True, key="lote_btn_limpar"):
            nucleo.resetar_mapeamento(linhas)
            _msg(_tr("msg_mapeamento_limpo"))
            _salvar_linhas(linhas)
            _bump_editor()

    opcoes = {
        "prefixo": prefixo, "modo_data": modo_data, "data_fixa": data_fixa.isoformat() if isinstance(data_fixa, date) else "",
        "remover_tokens": bool(remover), "auto_sugerir": bool(auto), "politica_conflito": politica,
        "somente_pendentes": bool(so_pend), "max_itens_zip": max_zip,
    }
    st.session_state["lote_opcoes"] = opcoes
    return opcoes


def _secao_parametros(tecnicas: Dict[str, nucleo.TecnicaLote], linhas: List[nucleo.LinhaPlano]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[str]]]:
    """Saídas gráficas e parâmetros das técnicas presentes no plano. Técnicas fora do plano mantêm o que já estava."""
    parametros: Dict[str, Dict[str, Any]] = {k: dict(v) for k, v in st.session_state.get("lote_parametros", {}).items()}
    saidas: Dict[str, List[str]] = {k: list(v) for k, v in st.session_state.get("lote_saidas", {}).items()}
    presentes = [tid for tid in tecnicas if any(l.tecnica == tid for l in linhas)]
    with st.expander(_tr("expander_parametros"), expanded=False):
        if not presentes:
            st.caption(_tr("caption_parametros_vazio"))
        for tid in presentes:
            tec = tecnicas[tid]
            st.markdown(f"**{_rotulo_tecnica_ui(tec)}**")
            if tec.descricao:
                st.caption(tec.descricao)
            if tec.saidas:
                ids = [s.id for s in tec.saidas]
                rotulos = {s.id: s.rotulo for s in tec.saidas}
                padrao = [x for x in saidas.get(tid, list(tec.saidas_padrao)) if x in ids]
                saidas[tid] = list(
                    st.multiselect(
                        _tr("multiselect_saidas_tec"),
                        ids,
                        default=padrao,
                        format_func=lambda x, r=rotulos: r[x],
                        key=f"lote_saidas_{tid}",
                    )
                )
            else:
                saidas[tid] = []
                st.caption(_tr("caption_somente_metricas"))

            atuais_tid = {**tec.parametros_padrao, **parametros.get(tid, {})}
            if tec.render_parametros is not None:
                novos_p = tec.render_parametros(tid, atuais_tid, lambda nome, _t=tid: _chave_p(_t, nome))
            elif tec.parametros_schema:
                novos_p = _render_parametros_schema(tid, tec)
            else:
                novos_p = {}
            parametros[tid] = {**tec.parametros_padrao, **dict(novos_p or {})}
            st.divider()
    st.session_state["lote_parametros"] = parametros
    st.session_state["lote_saidas"] = saidas
    return parametros, saidas


def _secao_importar_plano(linhas: List[nucleo.LinhaPlano], tecnicas: Dict[str, nucleo.TecnicaLote]) -> None:
    """
    Importar um plano (.json). Fica ANTES dos widgets de opções/parâmetros porque reinicia as keys deles
    (o Streamlit só permite trocar o estado de um widget antes de ele ser criado na execução).
    """
    with st.expander(_tr("expander_importar_plano"), expanded=False):
        arq_json = st.file_uploader(_tr("uploader_plano_json"), type=["json"], key="lote_json_uploader")
        st.caption(_tr("caption_importar_plano"))
        if arq_json is not None and st.button(_tr("btn_aplicar_plano"), use_container_width=True, key="lote_btn_importar"):
            try:
                importado = nucleo.plano_de_json(arq_json.getvalue().decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                _msg(_tr("msg_plano_invalido", erro=exc), "erro")
            else:
                rel = nucleo.aplicar_plano_importado(linhas, importado)
                _salvar_linhas(linhas)
                _aplicar_configuracao_importada(importado, tecnicas)
                _bump_editor()
                detalhe_sem_arq = (
                    f" ({', '.join(rel.plano_sem_arquivo[:5])}{'…' if len(rel.plano_sem_arquivo) > 5 else ''})."
                    if rel.plano_sem_arquivo
                    else "."
                )
                _msg(
                    _tr(
                        "msg_plano_aplicado",
                        aplicadas=len(rel.aplicadas),
                        sem_plano=len(rel.arquivos_sem_plano),
                        sem_arquivo=len(rel.plano_sem_arquivo),
                        detalhe=detalhe_sem_arq,
                    )
                )


def _secao_exportar_plano(linhas: List[nucleo.LinhaPlano]) -> None:
    """
    Exportar o plano. Fica DEPOIS da grade e dos widgets, para refletir as edições desta mesma execução
    (se viesse antes, o arquivo baixado ficaria uma interação atrasado).
    """
    plano = nucleo.PlanoLote(
        linhas=linhas,
        saidas_por_tecnica=st.session_state.get("lote_saidas", {}),
        parametros=st.session_state.get("lote_parametros", {}),
        opcoes=st.session_state.get("lote_opcoes", {}),
    )
    st.download_button(
        _tr("btn_dl_plano_json"),
        data=nucleo.plano_para_json(plano).encode("utf-8"),
        file_name="plano_lote_amostras.json",
        mime="application/json",
        key="lote_dl_plano",
        use_container_width=True,
    )


def _aplicar_configuracao_importada(importado: nucleo.PlanoLote, tecnicas: Dict[str, nucleo.TecnicaLote]) -> None:
    """Parâmetros/saídas/opções do plano viram o novo estado; as keys dos widgets são reiniciadas para o recriarem."""
    st.session_state["lote_parametros"] = {k: v for k, v in importado.parametros.items() if k in tecnicas}
    st.session_state["lote_saidas"] = {k: v for k, v in importado.saidas_por_tecnica.items() if k in tecnicas}
    st.session_state["lote_opcoes"] = {**OPCOES_PADRAO, **{k: v for k, v in importado.opcoes.items() if k in OPCOES_PADRAO}}
    prefixos = ("lote_p_", "lote_saidas_", "lote_opt_")
    for chave_ in [k for k in st.session_state.keys() if isinstance(k, str) and k.startswith(prefixos)]:
        del st.session_state[chave_]  # os widgets reaparecem com os valores importados como padrão


def _secao_acoes_rapidas(linhas: List[nucleo.LinhaPlano], tecnicas: Dict[str, nucleo.TecnicaLote]) -> None:
    selecionadas = [i for i, marcada in enumerate(st.session_state.get("lote_sel", [])) if marcada and i < len(linhas)]
    with st.expander(_tr("expander_acoes_rapidas", qtd=len(selecionadas)), expanded=False):
        if not selecionadas:
            st.caption(_tr("caption_acoes_vazio"))
        c1, c2 = st.columns(2)
        todas = c1.button(_tr("btn_marcar_todas"), use_container_width=True, key="lote_btn_marcar_todas")
        nenhuma = c2.button(_tr("btn_desmarcar_todas"), use_container_width=True, key="lote_btn_desmarcar")
        if todas or nenhuma:
            st.session_state["lote_sel"] = [bool(todas)] * len(linhas)
            _bump_editor()

        a1, a2, a3 = st.columns([2, 1, 1])
        texto = a1.text_input(_tr("input_amostra_prefixo"), key="lote_qa_texto", placeholder=_tr("placeholder_amostra_prefixo"))
        if a2.button(_tr("btn_definir_amostra"), use_container_width=True, key="lote_qa_def_am", disabled=not selecionadas or not texto.strip()):
            n = nucleo.aplicar_campo(linhas, selecionadas, amostra=texto)
            _finalizar_acao(linhas, _tr("msg_amostra_definida", qtd=n))
        if a3.button(_tr("btn_prefixar_amostra"), use_container_width=True, key="lote_qa_prefixar", disabled=not selecionadas or not texto.strip()):
            n = nucleo.aplicar_prefixo(linhas, selecionadas, texto)
            _finalizar_acao(linhas, _tr("msg_prefixo_aplicado", qtd=n))

        b1, b2, b3 = st.columns([2, 1, 1])
        rotulos = nucleo.rotulos_tecnicas(tecnicas)
        rotulos_ui = _rotulos_tecnicas_ui(tecnicas)
        mapa_rot_ui = {rotulos[tid]: rotulos_ui[tid] for tid in rotulos}
        escolha = b1.selectbox(
            _tr("sel_tecnica_alvo"),
            list(rotulos.values()),
            format_func=lambda r: mapa_rot_ui.get(r, r),
            key="lote_qa_tec",
        )
        if b2.button(_tr("btn_definir_tecnica"), use_container_width=True, key="lote_qa_def_tec", disabled=not selecionadas):
            tid = next((k for k, v in rotulos.items() if v == escolha), "")
            n = nucleo.aplicar_campo(linhas, selecionadas, tecnica=tid)
            _finalizar_acao(linhas, _tr("msg_tecnica_definida", qtd=n))
        if b3.button(_tr("btn_sugerir_amostra_tec"), use_container_width=True, key="lote_qa_sug_tec", disabled=not selecionadas):
            n = nucleo.aplicar_sugestoes(linhas, tecnicas, indices=selecionadas, sobrescrever=True, prefixo="", remover_tokens_tecnica=True)
            _finalizar_acao(linhas, _tr("msg_sugestoes_reaplicadas", linhas=len(selecionadas), campos=n))

        g1, g2, g3 = st.columns([2, 1, 1])
        num_graf = int(g1.number_input(_tr("input_num_grafico"), min_value=1, max_value=999, value=1, step=1, key="lote_qa_grupo_graf"))
        if g2.button(_tr("btn_definir_grafico"), use_container_width=True, key="lote_qa_def_graf", disabled=not selecionadas):
            n = nucleo.aplicar_campo(linhas, selecionadas, grupo_grafico=num_graf)
            _finalizar_acao(linhas, _tr("msg_grafico_definido", num=num_graf, qtd=n))
        if g3.button(_tr("btn_limpar_grafico"), use_container_width=True, key="lote_qa_limpar_graf", disabled=not selecionadas):
            n = nucleo.aplicar_campo(linhas, selecionadas, grupo_grafico=None)
            _finalizar_acao(linhas, _tr("msg_grafico_limpo", qtd=n))

        d1, d2, d3 = st.columns([2, 1, 1])
        rot_perfil = _rotulos_perfil_saida_ui()
        perfil = d1.selectbox(
            _tr("sel_perfil_saidas"),
            list(nucleo.PERFIS_SAIDA),
            format_func=lambda k: rot_perfil.get(k, k),
            key="lote_qa_perfil",
        )
        if d2.button(_tr("btn_definir_saidas"), use_container_width=True, key="lote_qa_def_perfil", disabled=not selecionadas):
            n = nucleo.aplicar_campo(linhas, selecionadas, perfil_saidas=perfil)
            _finalizar_acao(linhas, _tr("msg_saidas_definidas", qtd=n))
        if d3.button(_tr("btn_alternar_processar"), use_container_width=True, key="lote_qa_proc", disabled=not selecionadas):
            novo = not all(linhas[i].processar for i in selecionadas)
            n = nucleo.aplicar_campo(linhas, selecionadas, processar=novo)
            _finalizar_acao(linhas, _tr("msg_processar_alternado", estado=_tr("estado_marcado") if novo else _tr("estado_desmarcado"), qtd=n))


def _finalizar_acao(linhas: List[nucleo.LinhaPlano], mensagem: str) -> None:
    _salvar_linhas(linhas)
    _bump_editor()
    _msg(mensagem)


def _secao_grade(linhas: List[nucleo.LinhaPlano], tecnicas: Dict[str, nucleo.TecnicaLote]) -> None:
    """Grade editável: uma linha por arquivo. As edições voltam para o plano (e o status vira 'pendente')."""
    sel = list(st.session_state.get("lote_sel", []))
    idioma = _idioma_atual()
    rot_core = nucleo.rotulos_tecnicas(tecnicas)
    rot_ui = _rotulos_tecnicas_ui(tecnicas, idioma)
    mapa_tec_para_ui = {rot_core[tid]: rot_ui[tid] for tid in rot_core}
    mapa_ui_para_tec = {rot_ui[tid]: rot_core[tid] for tid in rot_core}
    rot_perfil = _rotulos_perfil_saida_ui()
    mapa_ui_para_perfil = {v: k for k, v in rot_perfil.items()}
    rot_status_icone = _rotulos_status_icone_ui()
    mapa_status_para_ui = {nucleo.ICONE_STATUS[k]: rot_status_icone[k] for k in nucleo.ICONE_STATUS}

    base = nucleo.linhas_para_editor(linhas, sel, tecnicas)
    base_ui = base.copy()
    base_ui["Técnica"] = base_ui["Técnica"].map(lambda v: mapa_tec_para_ui.get(v, v) if pd.notna(v) else v)
    base_ui["Saídas"] = base_ui["Saídas"].map(lambda v: rot_perfil.get(v, v) if pd.notna(v) else v)
    base_ui["Status"] = base_ui["Status"].map(lambda v: mapa_status_para_ui.get(v, v) if pd.notna(v) else v)

    rev = int(st.session_state.get("lote_rev", 0))
    editado_ui = st.data_editor(
        base_ui,
        key=f"lote_editor_{rev}_{nucleo.assinatura_arquivos(linhas)}_{nucleo.assinatura_tecnicas(tecnicas)}_{idioma}",
        hide_index=True,
        use_container_width=True,
        num_rows="fixed",
        disabled=["Arquivo", "Status", "Mensagem"],
        column_config={
            "Sel.": st.column_config.CheckboxColumn(_tr("col_sel"), help=_tr("help_col_sel"), default=False),
            "Processar": st.column_config.CheckboxColumn(_tr("col_processar"), default=True),
            "Arquivo": st.column_config.TextColumn(_tr("col_arquivo")),
            "Amostra canônica": st.column_config.TextColumn(_tr("col_amostra_canonica"), help=_tr("help_col_amostra_canonica")),
            "Técnica": st.column_config.SelectboxColumn(_tr("col_tecnica_addon"), options=list(rot_ui.values())),
            "Gráfico": st.column_config.NumberColumn(_tr("col_grafico"), help=_tr("help_col_grafico"), min_value=1, step=1, format="%d"),
            "Saídas": st.column_config.SelectboxColumn(_tr("col_saidas"), options=list(rot_perfil.values())),
            "Status": st.column_config.TextColumn(_tr("col_status")),
            "Mensagem": st.column_config.TextColumn(_tr("col_mensagem")),
        },
    )
    editado_core = editado_ui.copy()
    editado_core["Técnica"] = editado_core["Técnica"].map(lambda v: mapa_ui_para_tec.get(v, v) if pd.notna(v) else v)
    editado_core["Saídas"] = editado_core["Saídas"].map(lambda v: mapa_ui_para_perfil.get(v, v) if pd.notna(v) else v)
    selecao, alteradas = nucleo.aplicar_edicao_editor(linhas, editado_core, tecnicas)
    st.session_state["lote_sel"] = selecao
    if alteradas:
        _salvar_linhas(linhas)


def _secao_validacao(linhas: List[nucleo.LinhaPlano], tecnicas: Dict[str, nucleo.TecnicaLote]) -> List[nucleo.Problema]:
    problemas = nucleo.validar_plano(linhas, tecnicas)
    erros = [p for p in problemas if p.nivel == nucleo.NIVEL_ERRO]
    avisos = [p for p in problemas if p.nivel == nucleo.NIVEL_AVISO]
    if erros:
        msg_aviso(_tr("aviso_erros_bloqueantes", qtd=len(erros)))
    elif avisos:
        st.info(_tr("info_avisos_conferencia", qtd=len(avisos)))
    if problemas:
        mapa_nivel = {nucleo.NIVEL_ERRO: _tr("nivel_erro"), nucleo.NIVEL_AVISO: _tr("nivel_aviso")}
        with st.expander(_tr("expander_conferencia_plano", erros=len(erros), avisos=len(avisos)), expanded=bool(erros)):
            st.dataframe(
                pd.DataFrame([{"Nível": mapa_nivel.get(p.nivel, p.nivel), "Arquivo": p.arquivo, "Código": p.codigo, "Mensagem": p.mensagem} for p in problemas]),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Nível": _tr("col_nivel"),
                    "Arquivo": _tr("col_arquivo"),
                    "Código": _tr("col_codigo"),
                    "Mensagem": _tr("col_mensagem"),
                },
            )
    return problemas


def _secao_agrupamento(linhas: List[nucleo.LinhaPlano], tecnicas: Dict[str, nucleo.TecnicaLote]) -> None:
    with st.expander(_tr("expander_agrupamento"), expanded=False):
        filtro = st.text_input(_tr("input_filtro_amostras"), key="lote_filtro_amostra")
        rot = _rotulos_tecnicas_ui(tecnicas)
        grupos = nucleo.agrupar_por_amostra(linhas)
        tecs = sorted({t for g in grupos.values() for t in g})
        linhas_df = []
        for amostra, por_tec in grupos.items():
            if filtro.strip() and filtro.strip().casefold() not in amostra.casefold():
                continue
            linha = {"Amostra canônica": amostra}
            for t_id in tecs:
                linha[rot.get(t_id, t_id)] = "; ".join(por_tec.get(t_id, []))
            linhas_df.append(linha)
        if linhas_df:
            st.dataframe(
                pd.DataFrame(linhas_df),
                use_container_width=True,
                hide_index=True,
                column_config={"Amostra canônica": _tr("col_amostra_canonica")},
            )
        else:
            st.caption(_tr("caption_filtro_vazio"))

        graficos = nucleo.agrupar_por_grafico(linhas, apenas_processaveis=False)
        if graficos:
            st.markdown(f"**{_tr('titulo_grupos_por_grafico')}**")
            sem_tec = _tr("rotulo_sem_tecnica")
            resumo_graf = [
                {
                    "Gráfico": f"#{num}",
                    "Técnica(s)": ", ".join(sorted({rot.get(l.tecnica, l.tecnica) or sem_tec for l in itens_g})),
                    "Qtd. arquivos": len(itens_g),
                    "Arquivos": "; ".join(l.arquivo for l in itens_g),
                }
                for num, itens_g in graficos.items()
            ]
            st.dataframe(
                pd.DataFrame(resumo_graf),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Gráfico": _tr("col_grafico"),
                    "Técnica(s)": _tr("col_tecnicas"),
                    "Qtd. arquivos": _tr("col_qtd_arquivos"),
                    "Arquivos": _tr("col_arquivos"),
                },
            )


# ==============================================================================
# EXECUÇÃO E RESULTADOS
# ==============================================================================
def _executar(
    linhas: List[nucleo.LinhaPlano],
    tecnicas: Dict[str, nucleo.TecnicaLote],
    arquivos_por_chave: Dict[Tuple[str, str], Any],
    parametros: Dict[str, Dict[str, Any]],
    opcoes_parser: Any,
    opcoes: Dict[str, Any],
) -> None:
    def conteudo_de(linha: nucleo.LinhaPlano) -> bytes:
        return arquivos_por_chave[linha.chave].getvalue()

    barra = st.progress(0.0, text=_tr("progresso_iniciando"))

    def progresso(i: int, total: int, texto: str) -> None:
        barra.progress(min(1.0, i / total) if total else 1.0, text=texto)

    resultado = nucleo.processar_lote(
        linhas, tecnicas, conteudo_de, parametros, opcoes_parser,
        politica_conflito=opcoes["politica_conflito"], somente_pendentes=opcoes["somente_pendentes"], progresso=progresso,
    )
    barra.empty()
    _salvar_linhas(linhas)
    st.session_state["lote_ultimo"] = {
        "itens": [asdict(i) for i in resultado.itens],
        "iniciado_em": resultado.iniciado_em,
        "concluido_em": resultado.concluido_em,
    }
    st.session_state["lote_versao_vista"] = registro_central.versao()
    st.session_state.pop("lote_zip", None)
    _bump_editor()


def _itens_do_ultimo() -> List[nucleo.ItemProcessado]:
    return [nucleo.ItemProcessado(**d) for d in st.session_state.get("lote_ultimo", {}).get("itens", [])]


def _calcular_subs_item(
    item: nucleo.ItemProcessado,
    linhas: List[nucleo.LinhaPlano],
    tecnicas: Dict[str, nucleo.TecnicaLote],
    arquivos_por_chave: Dict[Tuple[str, str], Any],
    parametros: Dict[str, Dict[str, Any]],
    opcoes_parser: Any,
    *,
    msg_tecnica_inativa: Optional[str] = None,
    msg_sem_arquivo: Optional[str] = None,
) -> List[nucleo.SubResultado]:
    tec = tecnicas.get(item.tecnica)
    if tec is None:
        raise ValueError(
            msg_tecnica_inativa
            or f"A técnica '{item.tecnica}' está inativa. Reative o add-on correspondente na barra lateral."
        )
    linhas_item = [
        l for l in linhas
        if l.arquivo in item.arquivos
        and l.status != nucleo.ERRO
        and nucleo.nome_amostra_limpo(l.amostra) == item.amostra
        and l.tecnica == item.tecnica
    ]
    if not linhas_item:
        raise ValueError(
            msg_sem_arquivo
            or f"Nenhum arquivo legível disponível para '{item.amostra}' ({tec.rotulo})."
        )
    return nucleo.calcular_grupo(
        linhas_item,
        tec,
        lambda l: arquivos_por_chave[l.chave].getvalue(),
        parametros.get(item.tecnica, {}),
        opcoes_parser,
    )


def _grupos_conjuntos_ok(
    candidatos: List[nucleo.ItemProcessado],
    linhas: List[nucleo.LinhaPlano],
    tecnicas: Dict[str, nucleo.TecnicaLote],
    saidas: Dict[str, List[str]],
) -> Dict[int, List[nucleo.ItemProcessado]]:
    """Retorna {num_grafico: [itens_ok]} para grupos numéricos que têm >= 2 itens OK e saídas ativas."""
    por_num: Dict[int, List[nucleo.ItemProcessado]] = {}
    for item in candidatos:
        if item.tecnica not in tecnicas:
            continue
        grp = nucleo.normalizar_grupo_grafico(item.grupo_grafico)
        if grp is None:
            continue
        if not _saidas_do_item(item, linhas, tecnicas, saidas):
            continue
        por_num.setdefault(grp, []).append(item)
    return {grp: its for grp, its in sorted(por_num.items()) if len(its) >= 2}


def _config_custom_grupo(num_graf: int, grupo_itens: List[nucleo.ItemProcessado]) -> Tuple[Optional[str], Dict[str, str]]:
    """Lê título e legendas personalizadas do `session_state` para um grupo de gráfico conjunto."""
    todos_cfg = st.session_state.get("lote_graficos_cfg", {})
    cfg_g = todos_cfg.get(str(num_graf), {})
    titulo = str(cfg_g.get("titulo", "")).strip() or None
    rotulos_salvos = cfg_g.get("rotulos", {})
    rotulos_custom: Dict[str, str] = {}
    for it_g in grupo_itens:
        val = str(rotulos_salvos.get(it_g.amostra, "")).strip()
        if val:
            rotulos_custom[it_g.amostra] = val
    return titulo, rotulos_custom


def _secao_personalizar_grupo(num_sel: int, grupo_itens: List[nucleo.ItemProcessado]) -> Tuple[Optional[str], Dict[str, str]]:
    """Permite editar o título e as legendas de cada série de um gráfico conjunto."""
    todos_cfg: Dict[str, Any] = st.session_state.setdefault("lote_graficos_cfg", {})
    cfg_g: Dict[str, Any] = todos_cfg.setdefault(str(num_sel), {"titulo": "", "rotulos": {}})
    rotulos_salvos: Dict[str, str] = cfg_g.setdefault("rotulos", {})

    with st.expander(_tr("expander_personalizar_grupo"), expanded=False):
        novo_titulo = st.text_input(
            _tr("input_titulo_grupo"),
            value=str(cfg_g.get("titulo", "")),
            key=f"lote_grp_titulo_{num_sel}",
            placeholder=_tr("placeholder_titulo_grupo"),
        )
        cfg_g["titulo"] = novo_titulo

        st.caption(_tr("caption_personalizar_legendas"))
        df_leg = pd.DataFrame(
            [
                {
                    "Amostra canônica": it_g.amostra,
                    "Arquivo(s)": "; ".join(it_g.arquivos),
                    "Legenda no gráfico": str(rotulos_salvos.get(it_g.amostra, "") or it_g.amostra),
                }
                for it_g in grupo_itens
            ]
        )
        edit_leg = st.data_editor(
            df_leg,
            key=f"lote_grp_legs_{num_sel}",
            hide_index=True,
            use_container_width=True,
            num_rows="fixed",
            disabled=["Amostra canônica", "Arquivo(s)"],
            column_config={
                "Amostra canônica": st.column_config.TextColumn(_tr("col_amostra_canonica")),
                "Arquivo(s)": st.column_config.TextColumn(_tr("col_arquivos_opc")),
                "Legenda no gráfico": st.column_config.TextColumn(_tr("col_legenda_grafico")),
            },
        )
        for _, row in edit_leg.iterrows():
            am = str(row["Amostra canônica"])
            leg = str(row["Legenda no gráfico"]).strip()
            rotulos_salvos[am] = leg if leg and leg != am else ""

    return _config_custom_grupo(num_sel, grupo_itens)


def _secao_resultados(
    linhas: List[nucleo.LinhaPlano],
    tecnicas: Dict[str, nucleo.TecnicaLote],
    arquivos_por_chave: Dict[Tuple[str, str], Any],
    parametros: Dict[str, Dict[str, Any]],
    saidas: Dict[str, List[str]],
    opcoes_parser: Any,
    opcoes: Dict[str, Any],
    cfg_plot: dict,
) -> None:
    ultimo = st.session_state.get("lote_ultimo")
    if not ultimo:
        return
    itens = _itens_do_ultimo()
    resultado = nucleo.ResultadoLote(itens=itens, iniciado_em=ultimo.get("iniciado_em", ""), concluido_em=ultimo.get("concluido_em", ""))
    totais = resultado.totais(linhas)

    st.markdown(f"#### {_tr('titulo_resumo_ultimo')}")
    st.caption(_tr("caption_horarios_lote", inicio=resultado.iniciado_em, fim=resultado.concluido_em))
    linha_metricas(
        [
            (_tr("metrica_arquivos"), totais["arquivos"]),
            (_tr("metrica_ok"), totais["arquivos_ok"]),
            (_tr("metrica_com_erro"), totais["arquivos_erro"]),
            (_tr("metrica_ignorados"), totais["arquivos_ignorados"]),
        ],
        usar_virgula=bool(cfg_plot.get("usar_virgula", True)),
    )
    linha_metricas(
        [
            (_tr("metrica_grupos"), totais["grupos"]),
            (_tr("metrica_grupos_ok"), totais["grupos_ok"]),
            (_tr("metrica_amostras_cons"), totais["amostras_consolidadas"]),
            (_tr("metrica_registros"), totais["registros"]),
        ],
        usar_virgula=bool(cfg_plot.get("usar_virgula", True)),
    )
    df_rel = resultado.para_dataframe()
    rot_core = nucleo.rotulos_tecnicas(tecnicas)
    rot = _rotulos_tecnicas_ui(tecnicas)
    rot_status = _rotulos_status_ui()
    df_rel_vis = df_rel.copy()
    df_rel_vis["Técnica"] = df_rel_vis["Técnica"].map(lambda t_id: rot.get(t_id, t_id))
    df_rel_vis["Status"] = df_rel_vis["Status"].map(lambda s: rot_status.get(s, s))
    df_rel["Técnica"] = df_rel["Técnica"].map(lambda t_id: rot_core.get(t_id, t_id))
    st.dataframe(
        df_rel_vis,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Amostra canônica": _tr("col_amostra_canonica"),
            "Técnica": _tr("col_tecnica"),
            "Gráfico": _tr("col_grafico"),
            "Arquivos": _tr("col_arquivos"),
            "Status": _tr("col_status"),
            "Registros gerados": _tr("col_registros_gerados"),
            "Situação no registro": _tr("col_situacao_registro"),
            "Mensagem": _tr("col_mensagem"),
            "Avisos": _tr("col_avisos"),
        },
    )
    botao_download_csv(df_rel, "Relatorio_Processamento_Lote", cfg_plot, "lote_rel", label=_tr("btn_dl_relatorio_csv"))

    candidatos = [i for i in itens if i.status == nucleo.OK]
    if not candidatos:
        return
    candidatos_ativos = [i for i in candidatos if i.tecnica in tecnicas]
    candidatos_inativos = [i for i in candidatos if i.tecnica not in tecnicas]
    if candidatos_inativos:
        tecs_inativas = ", ".join(sorted({i.tecnica for i in candidatos_inativos}))
        msg_aviso(_tr("aviso_tecnicas_inativas", qtd=len(candidatos_inativos), tecnicas=tecs_inativas))
    if not candidatos_ativos:
        return

    with st.expander(_tr("expander_previa_zip"), expanded=False):
        p_col1, p_col2 = st.columns([1.4, 1.0])
        rotulos_presets = _rotulos_presets_ui()
        preset_id = p_col1.selectbox(
            _tr("sel_preset_vis"),
            options=list(PRESETS_VISUALIZACAO.keys()),
            index=0,
            format_func=lambda k: rotulos_presets.get(k, PRESETS_VISUALIZACAO[k].nome),
            key="lote_preset_vis",
        )
        rotulos_paletas = _rotulos_paletas_ui()
        pal_sel = p_col2.selectbox(
            _tr("sel_paleta_cores"),
            options=["_preset_"] + list(PALETAS_CORES.keys()),
            index=0,
            format_func=lambda k: rotulos_paletas.get(k, ROTULOS_PALETAS.get(k, k)),
            key="lote_preset_pal",
        )
        pal_override = None if pal_sel == "_preset_" else pal_sel
        cfg_efetivo = aplicar_preset_cfg(cfg_plot, preset_id, palette_override=pal_override)

        rotulos_item = {n: f"{i.amostra} · {rot.get(i.tecnica, i.tecnica)}" for n, i in enumerate(candidatos_ativos)}
        escolhido = st.selectbox(_tr("sel_item_previa"), list(rotulos_item), format_func=lambda n: rotulos_item[n], key="lote_prev_item")
        item = candidatos_ativos[escolhido]
        tec = tecnicas[item.tecnica]
        linhas_item = [l for l in linhas if l.arquivo in item.arquivos and nucleo.nome_amostra_limpo(l.amostra) == item.amostra and l.tecnica == item.tecnica]
        ids_saida = nucleo.saidas_efetivas(linhas_item[0], tec, saidas) if linhas_item else []
        if not ids_saida:
            st.caption(_tr("caption_item_somente_metricas"))
        elif tec.gerar_saida is None:
            st.caption(_tr("caption_sem_gerador_ind", tecnica=_rotulo_tecnica_ui(tec)))
        elif st.button(_tr("btn_gerar_graficos_item"), key="lote_btn_prev", use_container_width=True):
            try:
                subs = _calcular_subs_item(
                    item,
                    linhas,
                    tecnicas,
                    arquivos_por_chave,
                    parametros,
                    opcoes_parser,
                    msg_tecnica_inativa=_tr("erro_tecnica_inativa", tecnica=item.tecnica),
                    msg_sem_arquivo=_tr("erro_sem_arquivo_legivel", amostra=item.amostra, tecnica=_rotulo_tecnica_ui(tec)),
                )
                if tec.preparar_subs_exibicao is not None:
                    pares_exib = tec.preparar_subs_exibicao(item.amostra, subs, ids_saida)
                else:
                    pares_exib = [(s, list(ids_saida)) for s in subs]
                for sub, sids_sub in pares_exib:
                    if len(pares_exib) > 1:
                        st.markdown(f"**{sub.sufixo or item.amostra}**")
                    for sid in sids_sub:
                        fig = None
                        try:
                            fig = tec.gerar_saida(sub, sid, cfg_efetivo)
                            st.pyplot(fig)
                        except Exception as exc:  # noqa: BLE001 - falha em uma saída não impede as demais
                            msg_aviso(_tr("aviso_saida_indisponivel", sid=sid, amostra=item.amostra, erro=f"{type(exc).__name__}: {exc}"))
                        finally:
                            if fig is not None:
                                plt.close(fig)
            except Exception as exc:  # noqa: BLE001 - pré-visualização nunca derruba a aba
                msg_aviso(_tr("aviso_erro_gerar_graficos", erro=f"{type(exc).__name__}: {exc}"))

        conjuntos = _grupos_conjuntos_ok(candidatos_ativos, linhas, tecnicas, saidas)
        if conjuntos:
            st.markdown("---")
            st.markdown(f"**{_tr('titulo_graficos_conjuntos')}**")
            opcoes_graf = {
                num: _tr("opcao_grupo_conjunto", num=num, tecnica=rot.get(its[0].tecnica, its[0].tecnica), qtd=len(its))
                for num, its in conjuntos.items()
            }
            num_sel = st.selectbox(_tr("sel_grupo_conjunto"), list(opcoes_graf), format_func=lambda g: opcoes_graf[g], key="lote_prev_grupo_graf")
            grupo_itens = conjuntos[num_sel]
            titulo_custom, rotulos_custom = _secao_personalizar_grupo(num_sel, grupo_itens)

            if st.button(_tr("btn_gerar_grafico_conjunto"), key="lote_btn_prev_grupo", use_container_width=True):
                try:
                    tid_g = grupo_itens[0].tecnica
                    tec_g = tecnicas[tid_g]
                    series_g: List[Tuple[str, nucleo.SubResultado]] = []
                    for it_g in grupo_itens:
                        for sub_g in _calcular_subs_item(
                            it_g,
                            linhas,
                            tecnicas,
                            arquivos_por_chave,
                            parametros,
                            opcoes_parser,
                            msg_tecnica_inativa=_tr("erro_tecnica_inativa", tecnica=it_g.tecnica),
                            msg_sem_arquivo=_tr("erro_sem_arquivo_legivel", amostra=it_g.amostra, tecnica=_rotulo_tecnica_ui(tec_g)),
                        ):
                            series_g.append((it_g.amostra, sub_g))
                    linhas_prim = [
                        l for l in linhas
                        if l.arquivo in grupo_itens[0].arquivos and nucleo.nome_amostra_limpo(l.amostra) == grupo_itens[0].amostra and l.tecnica == tid_g
                    ]
                    sids_g = nucleo.saidas_efetivas(linhas_prim[0], tec_g, saidas) if linhas_prim else list(tec_g.saidas_padrao)
                    for sid in sids_g:
                        fig = None
                        try:
                            fig = nucleo.gerar_figura_grupo_tecnica(
                                tec_g,
                                series_g,
                                sid,
                                cfg_efetivo,
                                rotulos_custom=rotulos_custom,
                                titulo_custom=titulo_custom,
                            )
                            st.pyplot(fig)
                        except Exception as exc:  # noqa: BLE001
                            msg_aviso(_tr("aviso_saida_grupo_indisponivel", sid=sid, num=num_sel, erro=f"{type(exc).__name__}: {exc}"))
                        finally:
                            if fig is not None:
                                plt.close(fig)
                except Exception as exc:  # noqa: BLE001
                    msg_aviso(_tr("aviso_erro_gerar_conjunto", erro=f"{type(exc).__name__}: {exc}"))

        st.markdown("---")
        limite = int(opcoes["max_itens_zip"])
        com_saida = [i for i in candidatos_ativos if _saidas_do_item(i, linhas, tecnicas, saidas)]
        itens_zip_extra = [i for i in candidatos_ativos if tecnicas[i.tecnica].exportar_zip_extra is not None]
        assin_zip = _calcular_assinatura_zip(
            preset_id,
            pal_sel,
            cfg_efetivo,
            resultado.concluido_em,
            tecnicas,
            saidas,
            parametros,
            limite,
            st.session_state.get("lote_graficos_cfg", {}),
            idioma=str(st.session_state.get("idioma", DEFAULT_LOCALE)),
        )
        if st.session_state.get("lote_zip_assin") != assin_zip:
            st.session_state.pop("lote_zip", None)
            st.session_state["lote_zip_assin"] = assin_zip

        extra_info = _tr("caption_pacote_extra", qtd=len(itens_zip_extra)) if itens_zip_extra else ""
        st.caption(_tr("caption_pacote_consolidado", ind=len(com_saida), grp=len(conjuntos), limite=limite, extra=extra_info))
        if (com_saida or conjuntos or itens_zip_extra) and st.button(_tr("btn_gerar_zip"), key="lote_btn_zip", use_container_width=True):
            _gerar_zip(
                com_saida[:limite],
                conjuntos,
                linhas,
                tecnicas,
                arquivos_por_chave,
                parametros,
                saidas,
                opcoes_parser,
                cfg_efetivo,
                itens_zip_extra=itens_zip_extra,
                df_relatorio=df_rel,
            )
        pacote = st.session_state.get("lote_zip")
        if pacote:
            st.download_button(_tr("btn_dl_zip"), data=pacote[0], file_name=pacote[1], mime="application/zip", key="lote_dl_zip", use_container_width=True)


def _saidas_do_item(item: nucleo.ItemProcessado, linhas: List[nucleo.LinhaPlano], tecnicas: Dict[str, nucleo.TecnicaLote], saidas: Dict[str, List[str]]) -> List[str]:
    tec = tecnicas.get(item.tecnica)
    if tec is None:
        return []
    for l in linhas:
        if l.arquivo in item.arquivos and nucleo.nome_amostra_limpo(l.amostra) == item.amostra and l.tecnica == item.tecnica:
            return nucleo.saidas_efetivas(l, tec, saidas)
    return []


def _calcular_assinatura_zip(
    preset_id: Any,
    pal_sel: Any,
    cfg_efetivo: Dict[str, Any],
    concluido_em: Any,
    tecnicas: Dict[str, nucleo.TecnicaLote],
    saidas: Dict[str, List[str]],
    parametros: Dict[str, Dict[str, Any]],
    max_itens_zip: int,
    graficos_cfg: Dict[str, Any],
    idioma: str = DEFAULT_LOCALE,
) -> str:
    """Gera hash determinístico cobrindo visual, saídas, parâmetros e limites do pacote .zip."""
    payload = {
        "preset_id": str(preset_id),
        "pal_sel": str(pal_sel),
        "cfg_efetivo": {str(k): cfg_efetivo[k] for k in sorted(cfg_efetivo)},
        "concluido_em": str(concluido_em),
        "tecnicas": nucleo.assinatura_tecnicas(tecnicas),
        "saidas": {str(k): list(v) for k, v in sorted(saidas.items())},
        "parametros": {str(k): v for k, v in sorted(parametros.items())},
        "max_itens_zip": int(max_itens_zip),
        "graficos_cfg": {str(k): v for k, v in sorted((graficos_cfg or {}).items())},
        "idioma": str(idioma),
    }
    bruto = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(bruto.encode("utf-8")).hexdigest()[:12]


def _caminho_unico_zip(base: str, usados: set) -> str:
    """Garante caminho único (case-insensitive) para evitar colisões silenciosas no .zip e no MANIFEST.json."""
    candidato = base
    sufixo = 2
    while candidato.casefold() in usados:
        candidato = f"{base}__{sufixo}"
        sufixo += 1
    usados.add(candidato.casefold())
    return candidato


def _gerar_zip(
    itens: List[nucleo.ItemProcessado],
    conjuntos: Dict[int, List[nucleo.ItemProcessado]],
    linhas: List[nucleo.LinhaPlano],
    tecnicas: Dict[str, nucleo.TecnicaLote],
    arquivos_por_chave: Dict[Tuple[str, str], Any],
    parametros: Dict[str, Dict[str, Any]],
    saidas: Dict[str, List[str]],
    opcoes_parser: Any,
    cfg_plot: dict,
    *,
    itens_zip_extra: Optional[List[nucleo.ItemProcessado]] = None,
    df_relatorio: Optional[pd.DataFrame] = None,
) -> None:
    """Empacota tabelas CSV do lote, figuras e exportações extras das técnicas via PacoteExportacaoZip."""
    itens_fig_padrao = [
        i for i in itens
        if i.tecnica in tecnicas and not tecnicas[i.tecnica].substitui_zip_figuras_padrao
    ]
    extra_por_tec: Dict[str, List[nucleo.ItemProcessado]] = {}
    for item_ex in (itens_zip_extra or []):
        tec_ex = tecnicas.get(item_ex.tecnica)
        if tec_ex is not None and tec_ex.exportar_zip_extra is not None:
            extra_por_tec.setdefault(item_ex.tecnica, []).append(item_ex)

    passos = len(itens_fig_padrao) + len(conjuntos) + len(extra_por_tec)
    barra = st.progress(0.0, text=_tr("progresso_gerando_zip"))
    caminhos_usados: set = set()
    avisos_zip: List[str] = []

    try:
        with PacoteExportacaoZip(
            cfg_plot,
            metadados={
                "origem": nucleo.ORIGEM_LOTE,
                "n_itens_individuais": len(itens_fig_padrao),
                "n_grupos_conjuntos": len(conjuntos),
                "n_itens_exportacao_extra": sum(len(v) for v in extra_por_tec.values()),
            },
        ) as pacote:
            if df_relatorio is not None and not df_relatorio.empty:
                pacote.adicionar_csv("tabelas/relatorio_processamento_lote.csv", df_relatorio)

            df_cons = registro_central.para_dataframe("consolidado", origem=nucleo.ORIGEM_LOTE)
            if df_cons is not None and not df_cons.empty:
                pacote.adicionar_csv("tabelas/metricas_consolidadas_lote.csv", df_cons)

            atual = 0
            for item in itens_fig_padrao:
                atual += 1
                tec = tecnicas[item.tecnica]
                barra.progress(min(1.0, (atual - 1) / max(1, passos)), text=f"{item.amostra} · {_rotulo_tecnica_ui(tec)}")
                if tec.gerar_saida is None:
                    continue
                linhas_item = [
                    l for l in linhas
                    if l.arquivo in item.arquivos
                    and l.status != nucleo.ERRO
                    and nucleo.nome_amostra_limpo(l.amostra) == item.amostra
                    and l.tecnica == item.tecnica
                ]
                sids_item = nucleo.saidas_efetivas(linhas_item[0], tec, saidas) if linhas_item else list(tec.saidas_padrao)
                try:
                    subs = _calcular_subs_item(
                        item,
                        linhas,
                        tecnicas,
                        arquivos_por_chave,
                        parametros,
                        opcoes_parser,
                        msg_tecnica_inativa=_tr("erro_tecnica_inativa", tecnica=item.tecnica),
                        msg_sem_arquivo=_tr("erro_sem_arquivo_legivel", amostra=item.amostra, tecnica=_rotulo_tecnica_ui(tec)),
                    )
                    pares_zip = (
                        tec.preparar_subs_exibicao(item.amostra, subs, sids_item)
                        if tec.preparar_subs_exibicao is not None
                        else [(s, list(sids_item)) for s in subs]
                    )
                    for sub, sids_sub in pares_zip:
                        for sid in sids_sub:
                            fig = None
                            try:
                                fig = tec.gerar_saida(sub, sid, cfg_plot)
                                nome = nucleo.nome_registro(item.amostra, sub.sufixo)
                                caminho_fig = _caminho_unico_zip(
                                    f"figuras/{_nome_seguro(nome)}__{item.tecnica}__{sid}",
                                    caminhos_usados,
                                )
                                pacote.adicionar_figura(caminho_fig, fig, fechar=True)
                                fig = None
                            except Exception as exc:  # noqa: BLE001
                                if fig is not None:
                                    plt.close(fig)
                                pacote.registrar_aviso(f"{item.amostra} · {tec.rotulo} ({sid}): {type(exc).__name__}: {exc}")
                except Exception as exc:  # noqa: BLE001
                    pacote.registrar_aviso(f"{item.amostra} · {tec.rotulo}: {type(exc).__name__}: {exc}")

            for tid_ex, lista_ex in extra_por_tec.items():
                atual += 1
                tec_ex = tecnicas[tid_ex]
                barra.progress(min(1.0, (atual - 1) / max(1, passos)), text=_tr("progresso_zip_extra", tecnica=_rotulo_tecnica_ui(tec_ex)))
                itens_subs: List[Tuple[str, List[nucleo.SubResultado]]] = []
                for item_ex in lista_ex:
                    try:
                        subs_ex = _calcular_subs_item(
                            item_ex,
                            linhas,
                            tecnicas,
                            arquivos_por_chave,
                            parametros,
                            opcoes_parser,
                            msg_tecnica_inativa=_tr("erro_tecnica_inativa", tecnica=item_ex.tecnica),
                            msg_sem_arquivo=_tr("erro_sem_arquivo_legivel", amostra=item_ex.amostra, tecnica=_rotulo_tecnica_ui(tec_ex)),
                        )
                        itens_subs.append((item_ex.amostra, subs_ex))
                    except Exception as exc:  # noqa: BLE001
                        pacote.registrar_aviso(f"{item_ex.amostra} · {tec_ex.rotulo}: {type(exc).__name__}: {exc}")
                if itens_subs and tec_ex.exportar_zip_extra is not None:
                    try:
                        tec_ex.exportar_zip_extra(pacote, itens_subs, cfg_plot, parametros.get(tid_ex, {}))
                    except Exception as exc:  # noqa: BLE001
                        pacote.registrar_aviso(f"{tec_ex.rotulo} (exportação extra): {type(exc).__name__}: {exc}")

            for num_graf, grupo_itens in conjuntos.items():
                atual += 1
                tid_g = grupo_itens[0].tecnica
                tec_g = tecnicas.get(tid_g)
                if tec_g is None:
                    continue
                barra.progress(min(1.0, (atual - 1) / max(1, passos)), text=_tr("progresso_zip_grupo", num=num_graf, tecnica=_rotulo_tecnica_ui(tec_g)))
                try:
                    titulo_custom, rotulos_custom = _config_custom_grupo(num_graf, grupo_itens)
                    series_g: List[Tuple[str, nucleo.SubResultado]] = []
                    for it_g in grupo_itens:
                        for sub_g in _calcular_subs_item(
                            it_g,
                            linhas,
                            tecnicas,
                            arquivos_por_chave,
                            parametros,
                            opcoes_parser,
                            msg_tecnica_inativa=_tr("erro_tecnica_inativa", tecnica=it_g.tecnica),
                            msg_sem_arquivo=_tr("erro_sem_arquivo_legivel", amostra=it_g.amostra, tecnica=_rotulo_tecnica_ui(tec_g)),
                        ):
                            series_g.append((it_g.amostra, sub_g))
                    linhas_prim = [
                        l for l in linhas
                        if l.arquivo in grupo_itens[0].arquivos and nucleo.nome_amostra_limpo(l.amostra) == grupo_itens[0].amostra and l.tecnica == tid_g
                    ]
                    sids_g = nucleo.saidas_efetivas(linhas_prim[0], tec_g, saidas) if linhas_prim else list(tec_g.saidas_padrao)
                    for sid in sids_g:
                        fig = None
                        try:
                            fig = nucleo.gerar_figura_grupo_tecnica(
                                tec_g,
                                series_g,
                                sid,
                                cfg_plot,
                                rotulos_custom=rotulos_custom,
                                titulo_custom=titulo_custom,
                            )
                            caminho_grp = _caminho_unico_zip(
                                f"figuras/grafico_{num_graf:02d}__{tid_g}__{sid}",
                                caminhos_usados,
                            )
                            pacote.adicionar_figura(caminho_grp, fig, fechar=True)
                            fig = None
                        except Exception as exc:  # noqa: BLE001
                            if fig is not None:
                                plt.close(fig)
                            pacote.registrar_aviso(f"Gráfico #{num_graf} · {tec_g.rotulo} ({sid}): {type(exc).__name__}: {exc}")
                except Exception as exc:  # noqa: BLE001
                    pacote.registrar_aviso(f"Gráfico #{num_graf} · {tec_g.rotulo}: {type(exc).__name__}: {exc}")

            zip_bytes = pacote.finalizar(incluir_manifesto=True)
            avisos_zip = pacote.avisos
    finally:
        barra.empty()

    st.session_state["lote_zip"] = (zip_bytes, "pacote_lote.zip" if extra_por_tec else "graficos_lote.zip")
    if avisos_zip:
        msg_aviso(_tr("aviso_itens_exportacao", qtd=len(avisos_zip)))


def _nome_seguro(nome: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in nome).strip("_") or "item"


# ==============================================================================
# PONTO DE ENTRADA
# ==============================================================================
def _render_corpo(cfg_plot: dict) -> None:
    tecnicas, avisos_plugins = _carregar_tecnicas_ativas()

    cabecalho_secao(
        _tr("cabecalho_titulo"),
        _tr("cabecalho_descricao"),
    )
    for av_p in avisos_plugins:
        msg_aviso(av_p)
    _banner_registro()

    # ---- 1) Upload (parser global do lote: o override vale para todos os arquivos)
    entrada = painel_entrada(
        KEY,
        _tr("uploader_label"),
        tipos=TIPOS_UPLOAD,
        multiplos=True,
        key_uploader="lote_uploader",
    )

    # ---- 2) Plano alinhado aos arquivos enviados (preserva edições; hash identifica o arquivo)
    impressoes = [_impressao_digital(a) for a in entrada.arquivos]
    arquivos_por_chave = {(nome, h): arq for (nome, _t, h), arq in zip(impressoes, entrada.arquivos)}
    anteriores = _linhas_da_sessao()
    chaves_antes = {l.chave for l in anteriores}
    linhas = nucleo.sincronizar_linhas(impressoes, anteriores)
    novas = [i for i, l in enumerate(linhas) if l.chave not in chaves_antes]
    if {l.chave for l in linhas} != chaves_antes or novas:
        st.session_state["lote_sel"] = []  # a seleção é por posição: não vale para outro conjunto de arquivos
        _bump_editor()
        _podar_estado_lote_apos_mudanca_arquivos(
            linhas,
            chaves_antes=chaves_antes,
            idents_ativos={_ident_upload(a) for a in entrada.arquivos},
        )

    opcoes_ant = {**OPCOES_PADRAO, **st.session_state.get("lote_opcoes", {})}
    if novas and opcoes_ant["auto_sugerir"]:
        try:
            data_ant = date.fromisoformat(opcoes_ant["data_fixa"]) if opcoes_ant["data_fixa"] else date.today()
        except ValueError:
            data_ant = date.today()
        nucleo.aplicar_sugestoes(
            linhas, tecnicas, prefixo=opcoes_ant["prefixo"], modo_data=opcoes_ant["modo_data"], data_fixa=data_ant,
            remover_tokens_tecnica=opcoes_ant["remover_tokens"], indices=novas, sobrescrever=False,
        )
    _salvar_linhas(linhas)

    # ---- 3) Reconciliação com o registro (versao()): reabre grupos cujo registro mudou fora do lote
    ultimo = st.session_state.get("lote_ultimo")
    if ultimo and registro_central.mudou_desde(st.session_state.get("lote_versao_vista", registro_central.versao())):
        reabertos = nucleo.reconciliar_status(linhas, _itens_do_ultimo(), tecnicas)
        st.session_state["lote_versao_vista"] = registro_central.versao()
        if reabertos:
            _salvar_linhas(linhas)
            _bump_editor()
            msg_aviso(_tr("aviso_grupos_reabertos", qtd=reabertos))

    if not linhas:
        msg_sem_dados(_tr("sem_dados_msg"))
        _secao_importar_plano(linhas, tecnicas)
        return

    # ---- 4) Importação do plano, opções, parâmetros e ações rápidas (a importação precisa vir antes dos widgets)
    _secao_importar_plano(linhas, tecnicas)
    opcoes = _secao_opcoes(tecnicas, linhas)
    parametros, saidas = _secao_parametros(tecnicas, linhas)
    _secao_acoes_rapidas(linhas, tecnicas)

    # ---- 5) Execução (antes da grade, para a grade já mostrar os novos status)
    problemas = nucleo.validar_plano(linhas, tecnicas)
    n_proc = sum(1 for l in linhas if l.processar)
    c1, c2 = st.columns([1, 2])
    if c1.button(_tr("btn_processar_lote"), type="primary", use_container_width=True, key="lote_btn_processar", disabled=n_proc == 0):
        _executar(linhas, tecnicas, arquivos_por_chave, parametros, entrada.opcoes, opcoes)
    c2.caption(
        _tr(
            "caption_resumo_execucao",
            n_proc=n_proc,
            total=len(linhas),
            erros=sum(1 for p in problemas if p.nivel == nucleo.NIVEL_ERRO),
            avisos=sum(1 for p in problemas if p.nivel == nucleo.NIVEL_AVISO),
        )
    )

    # ---- 6) Grade, conferência e agrupamento
    _secao_grade(linhas, tecnicas)
    _secao_validacao(linhas, tecnicas)
    _secao_agrupamento(linhas, tecnicas)
    _secao_exportar_plano(linhas)

    # ---- 7) Resultados do último processamento
    _secao_resultados(linhas, tecnicas, arquivos_por_chave, parametros, saidas, entrada.opcoes, opcoes, cfg_plot)


def render(cfg_plot: dict) -> None:
    """Ponto de entrada do app.py. As mensagens das ações desta execução aparecem no topo da aba."""
    st.session_state["lote_msgs_run"] = []
    topo = st.container()
    try:
        _render_corpo(cfg_plot)
    finally:
        with topo:
            for texto, nivel in st.session_state.get("lote_msgs_run", []):
                (st.error if nivel == "erro" else st.success)(texto)
