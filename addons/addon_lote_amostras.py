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
from dataclasses import asdict
from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from core import eis_core
from core import lote as nucleo
from core import lote_tecnicas as tec_mod
from core import resultados as registro_central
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
# ESTADO DE SESSÃO
# ==============================================================================
def _linhas_da_sessao() -> List[nucleo.LinhaPlano]:
    return [nucleo.LinhaPlano.de_dict(d) for d in st.session_state.get("lote_linhas", [])]


def _salvar_linhas(linhas: List[nucleo.LinhaPlano]) -> None:
    st.session_state["lote_linhas"] = [l.para_dict() for l in linhas]


def _msg(texto: str, nivel: str = "sucesso") -> None:
    """Enfileira uma mensagem de ação; render() a exibe no TOPO da mesma execução (nada fica para a próxima interação)."""
    st.session_state.setdefault("lote_msgs_run", []).append((texto, nivel))


def _bump_editor() -> None:
    """Recria a grade (nova key) quando o plano mudou por ação programática."""
    st.session_state["lote_rev"] = int(st.session_state.get("lote_rev", 0)) + 1


def _impressao_digital(arq: Any) -> Tuple[str, int, str]:
    """(nome, tamanho, hash) do arquivo enviado; o hash é calculado uma vez por arquivo e guardado na sessão."""
    cache: Dict[str, Tuple[int, str]] = st.session_state.setdefault("lote_cache_hash", {})
    ident = f"{arq.name}|{getattr(arq, 'size', '')}|{getattr(arq, 'file_id', '')}"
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
    usar = st.checkbox(f"Restringir {rotulo}", value=atual is not None, key=_chave_p(tid, nome + "_usar"))
    if not usar:
        return None
    c1, c2 = st.columns(2)
    lo = c1.number_input("Mínimo", value=float(atual[0]) if atual else padrao_min, step=0.1, key=_chave_p(tid, nome + "_min"))
    hi = c2.number_input("Máximo", value=float(atual[1]) if atual else padrao_max, step=0.1, key=_chave_p(tid, nome + "_max"))
    return [float(lo), float(hi)]


def _opcao(tid: str, nome: str, rotulo: str, opcoes: List[Any], padrao: Any, formato=None) -> Any:
    atual = _val(tid, nome, padrao)
    indice = opcoes.index(atual) if atual in opcoes else 0
    kw = {"format_func": formato} if formato else {}
    return st.selectbox(rotulo, opcoes, index=indice, key=_chave_p(tid, nome), **kw)


def _widgets_iv(tid: str) -> Dict[str, Any]:
    rotulos = {
        "consolidada": "Curva média consolidada (ida + volta)",
        "ida": "Apenas ramo de ida (ΔV > 0)",
        "volta": "Apenas ramo de volta (ΔV < 0)",
        "histerese": "Separar ida e volta (histerese)",
    }
    p: Dict[str, Any] = {}
    p["modo"] = _opcao(tid, "modo", "Modo da análise", list(tec_mod.IV_MODOS), "consolidada", lambda x: rotulos[x])
    c1, c2 = st.columns(2)
    p["fator_geom"] = float(c1.number_input("Fator geométrico k (m⁻¹): σ = k / R", min_value=1e-6, value=float(_val(tid, "fator_geom", 5.1)), step=0.1, format="%.4f", key=_chave_p(tid, "fator_geom")))
    p["n_pontos"] = int(c2.number_input("Pontos da grade de tensão", min_value=20, max_value=5000, value=int(_val(tid, "n_pontos", 100)), step=10, key=_chave_p(tid, "n_pontos")))
    v_min_salvo, v_max_salvo = _val(tid, "v_min", None), _val(tid, "v_max", None)
    faixa = _faixa(tid, "faixa de tensão (V)", -1.0, 1.0, "faixa_v", [v_min_salvo, v_max_salvo] if v_min_salvo is not None and v_max_salvo is not None else None)
    p["v_min"], p["v_max"] = (faixa[0], faixa[1]) if faixa else (None, None)
    return p


def _widgets_it(tid: str) -> Dict[str, Any]:
    p: Dict[str, Any] = {}
    c1, c2, c3 = st.columns(3)
    with c1:
        p["unid_i_bruta"] = _opcao(tid, "unid_i_bruta", "Unidade da corrente no arquivo", list(tec_mod.IT_UNIDADES_I), "A")
    with c2:
        p["unid_tempo_entrada"] = _opcao(tid, "unid_tempo_entrada", "Unidade do tempo no arquivo", list(tec_mod.IT_UNIDADES_T), "s")
    with c3:
        p["unid_tempo_plot"] = _opcao(tid, "unid_tempo_plot", "Unidade do eixo de tempo / janelas", list(tec_mod.IT_UNIDADES_T), "min")
    p["modo_drift"] = _opcao(tid, "modo_drift", "Correção de deriva (drift)", list(tec_mod.IT_DRIFTS), tec_mod.IT_DRIFTS[0])
    p["criterio_trec"] = _opcao(tid, "criterio_trec", "Critério do t_rec90", list(tec_mod.IT_CRITERIOS_TREC), tec_mod.IT_CRITERIOS_TREC[0])
    c4, c5 = st.columns(2)
    p["zerar_t0"] = bool(c4.checkbox("Zerar o tempo no 1º ponto (t₀ = 0)", value=bool(_val(tid, "zerar_t0", True)), key=_chave_p(tid, "zerar_t0")))
    p["descartar_ultimo"] = bool(c5.checkbox("Descartar o último ponto", value=bool(_val(tid, "descartar_ultimo", True)), key=_chave_p(tid, "descartar_ultimo")))
    rotulos_ciclos = {"lista": "Lista manual de janelas de gás", "periodico": "Periódico automático", "sem_faixas": "Sem faixas (só I₀)"}
    p["modo_ciclos"] = _opcao(tid, "modo_ciclos", "Janelas de exposição ao gás", list(tec_mod.IT_MODOS_CICLOS), "lista", lambda x: rotulos_ciclos[x])
    p["janelas"] = st.text_input("Janelas 'início-fim' separadas por vírgula (na unidade do eixo)", value=str(_val(tid, "janelas", tec_mod.IT_PARAMETROS["janelas"])), key=_chave_p(tid, "janelas"), disabled=p["modo_ciclos"] != "lista")
    d1, d2, d3, d4 = st.columns(4)
    disabled = p["modo_ciclos"] != "periodico"
    p["periodico_t_ini"] = float(d1.number_input("Início do 1º ciclo", value=float(_val(tid, "periodico_t_ini", 2.0)), step=0.5, key=_chave_p(tid, "periodico_t_ini"), disabled=disabled))
    p["periodico_dur_gas"] = float(d2.number_input("Duração do gás", min_value=0.01, value=float(_val(tid, "periodico_dur_gas", 1.0)), step=0.5, key=_chave_p(tid, "periodico_dur_gas"), disabled=disabled))
    p["periodico_dur_purga"] = float(d3.number_input("Duração da purga", min_value=0.01, value=float(_val(tid, "periodico_dur_purga", 2.0)), step=0.5, key=_chave_p(tid, "periodico_dur_purga"), disabled=disabled))
    p["periodico_n_ciclos"] = int(d4.number_input("Nº de ciclos", min_value=1, max_value=100, value=int(_val(tid, "periodico_n_ciclos", 5)), step=1, key=_chave_p(tid, "periodico_n_ciclos"), disabled=disabled))
    p["janela_tempo"] = _faixa(tid, "janela de tempo analisada (unidade do eixo)", 0.0, 17.0, "janela_tempo", _val(tid, "janela_tempo", None))
    return p


def _widgets_eis(tid: str) -> Dict[str, Any]:
    rotulos = {None: "Automático (detecta pela maioria dos pontos)", True: "Inverter o sinal de Z''", False: "Manter o sinal bruto"}
    p: Dict[str, Any] = {}
    p["inverter_sinal_zim"] = _opcao(tid, "inverter_sinal_zim", "Convenção do sinal de Z''", [None, True, False], None, lambda x: rotulos[x])
    p["faixa_log_f"] = _faixa(tid, "faixa de frequência (log₁₀ f)", -1.0, 6.0, "faixa_log_f", _val(tid, "faixa_log_f", None))
    return p


def _widgets_eis_eec(tid: str) -> Dict[str, Any]:
    rotulos_zim = {None: "Automático (mantém -Z'' > 0)", True: "Inverter o sinal de Z''", False: "Manter o sinal bruto"}
    p: Dict[str, Any] = {}
    c1, c2 = st.columns(2)
    with c1:
        p["modelo"] = _opcao(
            tid,
            "modelo",
            "Topologia do circuito equivalente (EEC)",
            list(eis_core.MODELOS_EEC.keys()),
            "randles_cpe",
            lambda k: eis_core.MODELOS_EEC[k]["rotulo"],
        )
    with c2:
        p["modo_peso"] = _opcao(
            tid,
            "modo_peso",
            "Ponderação do ajuste (CNLS)",
            list(eis_core.MODOS_PESO_EEC),
            "modulus",
            lambda k: eis_core.ROTULOS_PESO_EEC[k],
        )
    c3, c4 = st.columns(2)
    p["tolerancia_kk_pct"] = float(
        c3.number_input(
            "Tolerância Kramers-Kronig (%)",
            min_value=0.1,
            max_value=25.0,
            value=float(_val(tid, "tolerancia_kk_pct", 2.0)),
            step=0.5,
            format="%.1f",
            key=_chave_p(tid, "tolerancia_kk_pct"),
        )
    )
    with c4:
        p["inverter_sinal_zim"] = _opcao(
            tid,
            "inverter_sinal_zim",
            "Convenção do sinal de Z''",
            [None, True, False],
            None,
            lambda x: rotulos_zim[x],
        )
    c5, c6, c7 = st.columns(3)
    p["aspecto_1_1"] = bool(
        c5.checkbox("Nyquist aspect ratio 1:1", value=bool(_val(tid, "aspecto_1_1", True)), key=_chave_p(tid, "aspecto_1_1"))
    )
    p["incluir_indutancia_kk"] = bool(
        c6.checkbox("Termo L no KK", value=bool(_val(tid, "incluir_indutancia_kk", True)), key=_chave_p(tid, "incluir_indutancia_kk"))
    )
    p["incluir_capacitancia_kk"] = bool(
        c7.checkbox("Termo 1/(jωC) no KK", value=bool(_val(tid, "incluir_capacitancia_kk", True)), key=_chave_p(tid, "incluir_capacitancia_kk"))
    )
    p["faixa_log_f"] = _faixa(tid, "faixa de frequência (log₁₀ f)", -2.0, 6.0, "faixa_log_f", _val(tid, "faixa_log_f", None))
    return p


def _widgets_zview(tid: str) -> Dict[str, Any]:
    p: Dict[str, Any] = {}
    p["modo_peso"] = _opcao(tid, "modo_peso", "Ponderação do CNLS", list(tec_mod.ZV_PESOS), tec_mod.ZV_PESOS[0])
    p["modo_indutor"] = _opcao(tid, "modo_indutor", "Indutor L1 em série", list(tec_mod.ZV_INDUTORES), tec_mod.ZV_INDUTORES[0])
    p["faixa_log_f"] = _faixa(tid, "faixa de frequência do ajuste (log₁₀ f)", -1.0, 6.0, "faixa_log_f", _val(tid, "faixa_log_f", None))
    return p


def _widgets_uvvis(tid: str) -> Dict[str, Any]:
    p: Dict[str, Any] = {}
    c1, c2 = st.columns(2)
    p["wl_min"] = float(c1.number_input("λ mínimo (nm)", value=float(_val(tid, "wl_min", 350.0)), step=10.0, key=_chave_p(tid, "wl_min")))
    p["wl_max"] = float(c2.number_input("λ máximo (nm)", value=float(_val(tid, "wl_max", 900.0)), step=10.0, key=_chave_p(tid, "wl_max")))
    p["subtrair_offset"] = bool(st.checkbox("Zerar o espalhamento (offset em 780–880 nm)", value=bool(_val(tid, "subtrair_offset", False)), key=_chave_p(tid, "subtrair_offset")))
    c3, c4, c5 = st.columns(3)
    p["wl_00"] = float(c3.number_input("Posição A₀₋₀ (nm)", value=float(_val(tid, "wl_00", 605.0)), step=1.0, key=_chave_p(tid, "wl_00")))
    p["wl_01"] = float(c4.number_input("Posição A₀₋₁ (nm)", value=float(_val(tid, "wl_01", 555.0)), step=1.0, key=_chave_p(tid, "wl_01")))
    p["ep_ev"] = float(c5.number_input("Ep de Spano (eV)", min_value=0.01, value=float(_val(tid, "ep_ev", 0.18)), step=0.01, format="%.3f", key=_chave_p(tid, "ep_ev")))
    p["leitura_a0"] = _opcao(tid, "leitura_a0", "Leitura de A₀₋₀ e A₀₋₁", ["exato", "maximo_local"], "exato", lambda x: "Valor exato nos λ informados" if x == "exato" else "Máximo local (±6 nm)")
    p["transicao"] = _opcao(tid, "transicao", "Transição do Tauc plot", list(tec_mod.UV_ROTULO_TRANSICAO), "direta_permitida", lambda x: tec_mod.UV_ROTULO_TRANSICAO[x])
    c6, c7 = st.columns(2)
    with c6:
        p["modo_ajuste"] = _opcao(tid, "modo_ajuste", "Janela do ajuste linear", list(tec_mod.UV_ROTULO_AJUSTE), "automatico", lambda x: tec_mod.UV_ROTULO_AJUSTE[x])
    with c7:
        p["modo_base"] = _opcao(tid, "modo_base", "Extrapolação do Eg", list(tec_mod.UV_ROTULO_BASE), "classico", lambda x: tec_mod.UV_ROTULO_BASE[x])
    usar_d = st.checkbox("Informar a espessura do filme (α em cm⁻¹)", value=_val(tid, "espessura_nm", None) is not None, key=_chave_p(tid, "usar_espessura"))
    p["espessura_nm"] = float(st.number_input("Espessura (nm)", min_value=1.0, value=float(_val(tid, "espessura_nm", 100.0) or 100.0), step=5.0, key=_chave_p(tid, "espessura_nm"))) if usar_d else None
    return p


WIDGETS_TECNICA = {
    "iv": _widgets_iv,
    "it": _widgets_it,
    "eis": _widgets_eis,
    "eis_eec": _widgets_eis_eec,
    "zview": _widgets_zview,
    "uvvis": _widgets_uvvis,
}


def _carregar_tecnicas_ativas() -> Tuple[Dict[str, nucleo.TecnicaLote], List[str]]:
    """Descobre plug-ins de lote dos add-ons ativos e faz fallback para técnicas legadas."""
    descritores = st.session_state.get(nucleo.CHAVE_MODULOS_ATIVOS)
    return nucleo.descobrir_tecnicas_lote(
        descritores,
        tecnicas_legado=tec_mod.construir_tecnicas(),
    )


def _render_parametros_schema(tid: str, tec: nucleo.TecnicaLote) -> Dict[str, Any]:
    """Renderiza widgets declarativos de `tec.parametros_schema` sem acoplar o `core/`."""
    p: Dict[str, Any] = {}
    for campo in tec.parametros_schema:
        disabled = False
        if campo.visivel_se is not None:
            dep_chave, dep_val = campo.visivel_se
            dep_atual = p[dep_chave] if dep_chave in p else _val(tid, dep_chave, None)
            disabled = dep_atual != dep_val

        chave_w = _chave_p(tid, campo.chave)
        ajuda = campo.ajuda or None
        atual = _val(tid, campo.chave, campo.padrao)

        if campo.tipo == "bool":
            p[campo.chave] = bool(
                st.checkbox(campo.rotulo, value=bool(atual), key=chave_w, disabled=disabled, help=ajuda)
            )
        elif campo.tipo == "int":
            kw: Dict[str, Any] = {"step": int(campo.step) if campo.step is not None else 1}
            if campo.min_val is not None:
                kw["min_value"] = int(campo.min_val)
            if campo.max_val is not None:
                kw["max_value"] = int(campo.max_val)
            p[campo.chave] = int(
                st.number_input(campo.rotulo, value=int(atual), key=chave_w, disabled=disabled, help=ajuda, **kw)
            )
        elif campo.tipo == "float":
            kw_f: Dict[str, Any] = {"step": float(campo.step) if campo.step is not None else 0.1}
            if campo.min_val is not None:
                kw_f["min_value"] = float(campo.min_val)
            if campo.max_val is not None:
                kw_f["max_value"] = float(campo.max_val)
            if campo.formato:
                kw_f["format"] = campo.formato
            p[campo.chave] = float(
                st.number_input(campo.rotulo, value=float(atual), key=chave_w, disabled=disabled, help=ajuda, **kw_f)
            )
        elif campo.tipo == "select":
            opcoes = list(campo.opcoes)
            idx = opcoes.index(atual) if atual in opcoes else 0
            rot_map = dict(campo.rotulos_opcoes)
            kw_s: Dict[str, Any] = (
                {"format_func": lambda x, r=rot_map: r.get(x, str(x))} if rot_map else {}
            )
            p[campo.chave] = st.selectbox(
                campo.rotulo, opcoes, index=idx, key=chave_w, disabled=disabled, help=ajuda, **kw_s
            )
        elif campo.tipo == "text":
            p[campo.chave] = str(
                st.text_input(campo.rotulo, value=str(atual or ""), key=chave_w, disabled=disabled, help=ajuda)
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
    st.caption(
        f"📌 Registro central: **{total}** registro(s), **{do_lote}** gerado(s) por este lote · versão {registro_central.versao()}. "
        "Os resultados aparecem sozinhos na aba de relatório consolidado."
    )


def _secao_opcoes(tecnicas: Dict[str, nucleo.TecnicaLote], linhas: List[nucleo.LinhaPlano]) -> Dict[str, Any]:
    atuais = {**OPCOES_PADRAO, **st.session_state.get("lote_opcoes", {})}
    with st.expander("⚙️ Sugestões de amostra e opções do lote", expanded=False):
        st.caption(
            "As sugestões são ajustáveis e nunca bloqueiam: só preenchem campos vazios (o que você digitar é preservado). "
            "Inclua a data na amostra para não confundir 'S1' de dias ou séries diferentes."
        )
        c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
        prefixo = c1.text_input("Prefixo da série (ex.: 'serieA_')", value=str(atuais["prefixo"]), key="lote_opt_prefixo")
        modo_data = c2.selectbox("Data na amostra sugerida", list(nucleo.MODOS_DATA), index=list(nucleo.MODOS_DATA).index(atuais["modo_data"]) if atuais["modo_data"] in nucleo.MODOS_DATA else 0, key="lote_opt_modo_data")
        try:
            data_padrao = date.fromisoformat(atuais["data_fixa"]) if atuais["data_fixa"] else date.today()
        except ValueError:
            data_padrao = date.today()
        data_fixa = c3.date_input("Data fixa da série", value=data_padrao, key="lote_opt_data_fixa", disabled=modo_data != nucleo.DATA_FIXA)
        c4, c5 = st.columns(2)
        remover = c4.checkbox("Remover 'IV', 'EIS', 'UV'... do nome (a mesma amostra casa entre técnicas)", value=bool(atuais["remover_tokens"]), key="lote_opt_remover")
        auto = c5.checkbox("Sugerir automaticamente ao enviar novos arquivos", value=bool(atuais["auto_sugerir"]), key="lote_opt_auto")
        politica = st.radio("Se já existir registro da mesma amostra/técnica vindo de outra aba", list(nucleo.POLITICAS_CONFLITO), index=list(nucleo.POLITICAS_CONFLITO).index(atuais["politica_conflito"]) if atuais["politica_conflito"] in nucleo.POLITICAS_CONFLITO else 0, key="lote_opt_politica", horizontal=True)
        c6, c7 = st.columns(2)
        so_pend = c6.checkbox("Processar apenas itens pendentes / com erro", value=bool(atuais["somente_pendentes"]), key="lote_opt_so_pend")
        max_zip = int(c7.number_input("Máx. de itens no pacote de gráficos (.zip)", min_value=1, max_value=500, value=int(atuais["max_itens_zip"]), step=5, key="lote_opt_max_zip"))

        b1, b2, b3 = st.columns(3)
        kw = dict(prefixo=prefixo, modo_data=modo_data, data_fixa=data_fixa, remover_tokens_tecnica=remover)
        if b1.button("✨ Sugerir nas linhas vazias", use_container_width=True, key="lote_btn_sugerir"):
            n = nucleo.aplicar_sugestoes(linhas, tecnicas, sobrescrever=False, **kw)
            _msg(f"{n} campo(s) preenchido(s) pelas sugestões.")
            _salvar_linhas(linhas)
            _bump_editor()
        if b2.button("♻️ Recalcular sugestões (sobrescreve)", use_container_width=True, key="lote_btn_sugerir_sobrescrever"):
            n = nucleo.aplicar_sugestoes(linhas, tecnicas, sobrescrever=True, **kw)
            _msg(f"{n} campo(s) recalculado(s) — edições anteriores nesses campos foram substituídas.")
            _salvar_linhas(linhas)
            _bump_editor()
        if b3.button("🧹 Limpar mapeamento", use_container_width=True, key="lote_btn_limpar"):
            nucleo.resetar_mapeamento(linhas)
            _msg("Mapeamento limpo (os arquivos continuam enviados).")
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
    with st.expander("🎛️ Saídas e parâmetros por técnica", expanded=False):
        if not presentes:
            st.caption("Escolha a técnica de pelo menos uma linha da grade para configurar saídas e parâmetros.")
        for tid in presentes:
            tec = tecnicas[tid]
            st.markdown(f"**{tec.rotulo}**")
            if tec.descricao:
                st.caption(tec.descricao)
            if tec.saidas:
                ids = [s.id for s in tec.saidas]
                rotulos = {s.id: s.rotulo for s in tec.saidas}
                padrao = [x for x in saidas.get(tid, list(tec.saidas_padrao)) if x in ids]
                saidas[tid] = list(
                    st.multiselect(
                        "Gráficos / saídas desta técnica (linhas com 'Padrão da técnica')",
                        ids,
                        default=padrao,
                        format_func=lambda x, r=rotulos: r[x],
                        key=f"lote_saidas_{tid}",
                    )
                )
            else:
                saidas[tid] = []
                st.caption("Esta técnica produz apenas métricas tabulares (sem saídas gráficas).")

            atuais_tid = {**tec.parametros_padrao, **parametros.get(tid, {})}
            if tec.render_parametros is not None:
                novos_p = tec.render_parametros(tid, atuais_tid, lambda nome, _t=tid: _chave_p(_t, nome))
            elif tec.parametros_schema:
                novos_p = _render_parametros_schema(tid, tec)
            elif tid in WIDGETS_TECNICA:
                novos_p = WIDGETS_TECNICA[tid](tid)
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
    with st.expander("📤 Importar plano do lote (.json)", expanded=False):
        arq_json = st.file_uploader("Plano exportado anteriormente", type=["json"], key="lote_json_uploader")
        st.caption("Reaplica vínculos (casando por nome + impressão digital do arquivo), saídas, parâmetros e opções.")
        if arq_json is not None and st.button("Aplicar plano aos arquivos enviados", use_container_width=True, key="lote_btn_importar"):
            try:
                importado = nucleo.plano_de_json(arq_json.getvalue().decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                _msg(f"Plano inválido: {exc}", "erro")
            else:
                rel = nucleo.aplicar_plano_importado(linhas, importado)
                _salvar_linhas(linhas)
                _aplicar_configuracao_importada(importado, tecnicas)
                _bump_editor()
                _msg(
                    f"Plano aplicado a {len(rel.aplicadas)} arquivo(s). "
                    f"Arquivos sem correspondência no plano: {len(rel.arquivos_sem_plano)}. "
                    f"Linhas do plano sem arquivo enviado: {len(rel.plano_sem_arquivo)}"
                    + (f" ({', '.join(rel.plano_sem_arquivo[:5])}{'…' if len(rel.plano_sem_arquivo) > 5 else ''})." if rel.plano_sem_arquivo else ".")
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
        "💾 Baixar plano do lote (.json) — vínculos, saídas, parâmetros e opções",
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
    with st.expander(f"⚡ Ações rápidas nas linhas marcadas em 'Sel.' ({len(selecionadas)} marcada(s))", expanded=False):
        if not selecionadas:
            st.caption("Marque a coluna 'Sel.' na grade (a ação vale a partir da próxima interação).")
        c1, c2 = st.columns(2)
        todas = c1.button("☑️ Marcar todas", use_container_width=True, key="lote_btn_marcar_todas")
        nenhuma = c2.button("⬜ Desmarcar todas", use_container_width=True, key="lote_btn_desmarcar")
        if todas or nenhuma:
            st.session_state["lote_sel"] = [bool(todas)] * len(linhas)
            _bump_editor()

        a1, a2, a3 = st.columns([2, 1, 1])
        texto = a1.text_input("Amostra canônica / prefixo", key="lote_qa_texto", placeholder="ex.: 2026-11-24_S1  ou prefixo  2026-11-24_")
        if a2.button("Definir amostra", use_container_width=True, key="lote_qa_def_am", disabled=not selecionadas or not texto.strip()):
            n = nucleo.aplicar_campo(linhas, selecionadas, amostra=texto)
            _finalizar_acao(linhas, f"Amostra definida em {n} linha(s).")
        if a3.button("Prefixar amostra", use_container_width=True, key="lote_qa_prefixar", disabled=not selecionadas or not texto.strip()):
            n = nucleo.aplicar_prefixo(linhas, selecionadas, texto)
            _finalizar_acao(linhas, f"Prefixo aplicado em {n} linha(s).")

        b1, b2, b3 = st.columns([2, 1, 1])
        rotulos = nucleo.rotulos_tecnicas(tecnicas)
        escolha = b1.selectbox("Técnica / add-on alvo", list(rotulos.values()), key="lote_qa_tec")
        if b2.button("Definir técnica", use_container_width=True, key="lote_qa_def_tec", disabled=not selecionadas):
            tid = next((k for k, v in rotulos.items() if v == escolha), "")
            n = nucleo.aplicar_campo(linhas, selecionadas, tecnica=tid)
            _finalizar_acao(linhas, f"Técnica definida em {n} linha(s).")
        if b3.button("Sugerir amostra e técnica", use_container_width=True, key="lote_qa_sug_tec", disabled=not selecionadas):
            n = nucleo.aplicar_sugestoes(linhas, tecnicas, indices=selecionadas, sobrescrever=True, prefixo="", remover_tokens_tecnica=True)
            _finalizar_acao(linhas, f"Sugestões reaplicadas em {len(selecionadas)} linha(s) ({n} campo(s) alterado(s)).")

        g1, g2, g3 = st.columns([2, 1, 1])
        num_graf = int(g1.number_input("Número do gráfico conjunto (mesmo número = plotam juntos)", min_value=1, max_value=999, value=1, step=1, key="lote_qa_grupo_graf"))
        if g2.button("Definir gráfico", use_container_width=True, key="lote_qa_def_graf", disabled=not selecionadas):
            n = nucleo.aplicar_campo(linhas, selecionadas, grupo_grafico=num_graf)
            _finalizar_acao(linhas, f"Gráfico #{num_graf} definido em {n} linha(s).")
        if g3.button("Limpar gráfico", use_container_width=True, key="lote_qa_limpar_graf", disabled=not selecionadas):
            n = nucleo.aplicar_campo(linhas, selecionadas, grupo_grafico=None)
            _finalizar_acao(linhas, f"Número de gráfico removido de {n} linha(s).")

        d1, d2, d3 = st.columns([2, 1, 1])
        perfil = d1.selectbox("Saídas das linhas marcadas", list(nucleo.PERFIS_SAIDA), key="lote_qa_perfil")
        if d2.button("Definir saídas", use_container_width=True, key="lote_qa_def_perfil", disabled=not selecionadas):
            n = nucleo.aplicar_campo(linhas, selecionadas, perfil_saidas=perfil)
            _finalizar_acao(linhas, f"Saídas definidas em {n} linha(s).")
        if d3.button("Alternar 'Processar'", use_container_width=True, key="lote_qa_proc", disabled=not selecionadas):
            novo = not all(linhas[i].processar for i in selecionadas)
            n = nucleo.aplicar_campo(linhas, selecionadas, processar=novo)
            _finalizar_acao(linhas, f"'Processar' {'marcado' if novo else 'desmarcado'} em {n} linha(s).")


def _finalizar_acao(linhas: List[nucleo.LinhaPlano], mensagem: str) -> None:
    _salvar_linhas(linhas)
    _bump_editor()
    _msg(mensagem)


def _secao_grade(linhas: List[nucleo.LinhaPlano], tecnicas: Dict[str, nucleo.TecnicaLote]) -> None:
    """Grade editável: uma linha por arquivo. As edições voltam para o plano (e o status vira 'pendente')."""
    sel = list(st.session_state.get("lote_sel", []))
    base = nucleo.linhas_para_editor(linhas, sel, tecnicas)
    rev = int(st.session_state.get("lote_rev", 0))
    editado = st.data_editor(
        base,
        key=f"lote_editor_{rev}_{nucleo.assinatura_arquivos(linhas)}_{nucleo.assinatura_tecnicas(tecnicas)}",
        hide_index=True,
        use_container_width=True,
        num_rows="fixed",
        disabled=["Arquivo", "Status", "Mensagem"],
        column_config={
            "Sel.": st.column_config.CheckboxColumn("Sel.", help="Marque para usar nas ações rápidas.", default=False),
            "Processar": st.column_config.CheckboxColumn("Processar", default=True),
            "Arquivo": st.column_config.TextColumn("Arquivo"),
            "Amostra canônica": st.column_config.TextColumn("Amostra canônica", help="Nome único da amostra (ex.: 2026-11-24_S1). É a chave de junção entre técnicas."),
            "Técnica": st.column_config.SelectboxColumn("Técnica / add-on", options=list(nucleo.rotulos_tecnicas(tecnicas).values())),
            "Gráfico": st.column_config.NumberColumn("Gráfico", help="Opcional: use o mesmo número (ex.: 1) para plotar arquivos da mesma técnica juntos.", min_value=1, step=1, format="%d"),
            "Saídas": st.column_config.SelectboxColumn("Saídas", options=list(nucleo.PERFIS_SAIDA)),
            "Status": st.column_config.TextColumn("Status"),
            "Mensagem": st.column_config.TextColumn("Mensagem"),
        },
    )
    selecao, alteradas = nucleo.aplicar_edicao_editor(linhas, editado, tecnicas)
    st.session_state["lote_sel"] = selecao
    if alteradas:
        _salvar_linhas(linhas)


def _secao_validacao(linhas: List[nucleo.LinhaPlano], tecnicas: Dict[str, nucleo.TecnicaLote]) -> List[nucleo.Problema]:
    problemas = nucleo.validar_plano(linhas, tecnicas)
    erros = [p for p in problemas if p.nivel == nucleo.NIVEL_ERRO]
    avisos = [p for p in problemas if p.nivel == nucleo.NIVEL_AVISO]
    if erros:
        msg_aviso(f"{len(erros)} problema(s) bloqueante(s): essas linhas não serão processadas até serem corrigidas.")
    elif avisos:
        st.info(f"{len(avisos)} aviso(s) de conferência (não bloqueiam o processamento).")
    if problemas:
        with st.expander(f"🔎 Conferência do plano ({len(erros)} erro(s), {len(avisos)} aviso(s))", expanded=bool(erros)):
            st.dataframe(
                pd.DataFrame([{"Nível": p.nivel, "Arquivo": p.arquivo, "Código": p.codigo, "Mensagem": p.mensagem} for p in problemas]),
                use_container_width=True,
                hide_index=True,
            )
    return problemas


def _secao_agrupamento(linhas: List[nucleo.LinhaPlano], tecnicas: Dict[str, nucleo.TecnicaLote]) -> None:
    with st.expander("🧬 Conferir agrupamento por amostra canônica e por gráfico", expanded=False):
        filtro = st.text_input("Filtrar amostras (contém)", key="lote_filtro_amostra")
        rot = nucleo.rotulos_tecnicas(tecnicas)
        grupos = nucleo.agrupar_por_amostra(linhas)
        tecs = sorted({t for g in grupos.values() for t in g})
        linhas_df = []
        for amostra, por_tec in grupos.items():
            if filtro.strip() and filtro.strip().casefold() not in amostra.casefold():
                continue
            linha = {"Amostra canônica": amostra}
            for t in tecs:
                linha[rot.get(t, t)] = "; ".join(por_tec.get(t, []))
            linhas_df.append(linha)
        if linhas_df:
            st.dataframe(pd.DataFrame(linhas_df), use_container_width=True, hide_index=True)
        else:
            st.caption("Nenhuma amostra corresponde ao filtro.")

        graficos = nucleo.agrupar_por_grafico(linhas, apenas_processaveis=False)
        if graficos:
            st.markdown("**Grupos por número de gráfico**")
            resumo_graf = [
                {
                    "Gráfico": f"#{num}",
                    "Técnica(s)": ", ".join(sorted({rot.get(l.tecnica, l.tecnica) or "(sem técnica)" for l in itens_g})),
                    "Qtd. arquivos": len(itens_g),
                    "Arquivos": "; ".join(l.arquivo for l in itens_g),
                }
                for num, itens_g in graficos.items()
            ]
            st.dataframe(pd.DataFrame(resumo_graf), use_container_width=True, hide_index=True)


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

    barra = st.progress(0.0, text="Iniciando o lote…")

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
) -> List[nucleo.SubResultado]:
    tec = tecnicas.get(item.tecnica)
    if tec is None:
        raise ValueError(f"A técnica '{item.tecnica}' está inativa. Reative o add-on correspondente na barra lateral.")
    linhas_item = [
        l for l in linhas
        if l.arquivo in item.arquivos and nucleo.nome_amostra_limpo(l.amostra) == item.amostra and l.tecnica == item.tecnica
    ]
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

    with st.expander("✏️ Personalizar título e legendas deste gráfico conjunto", expanded=False):
        novo_titulo = st.text_input(
            "Título superior do gráfico conjunto (opcional)",
            value=str(cfg_g.get("titulo", "")),
            key=f"lote_grp_titulo_{num_sel}",
            placeholder="Deixe vazio para gráfico sem título superior (padrão Origin)",
        )
        cfg_g["titulo"] = novo_titulo

        st.caption("Edite o texto que aparece na legenda para cada curva deste grupo:")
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
                "Amostra canônica": st.column_config.TextColumn("Amostra canônica"),
                "Arquivo(s)": st.column_config.TextColumn("Arquivo(s)"),
                "Legenda no gráfico": st.column_config.TextColumn("Legenda no gráfico"),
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

    st.markdown("#### Resumo do último processamento")
    st.caption(f"Iniciado em {resultado.iniciado_em} · concluído em {resultado.concluido_em}")
    linha_metricas(
        [("Arquivos", totais["arquivos"]), ("OK", totais["arquivos_ok"]), ("Com erro", totais["arquivos_erro"]), ("Ignorados", totais["arquivos_ignorados"])],
        usar_virgula=bool(cfg_plot.get("usar_virgula", True)),
    )
    linha_metricas(
        [("Grupos amostra×técnica", totais["grupos"]), ("Grupos OK", totais["grupos_ok"]), ("Amostras consolidadas", totais["amostras_consolidadas"]), ("Registros no relatório", totais["registros"])],
        usar_virgula=bool(cfg_plot.get("usar_virgula", True)),
    )
    df_rel = resultado.para_dataframe()
    rot = nucleo.rotulos_tecnicas(tecnicas)
    df_rel["Técnica"] = df_rel["Técnica"].map(lambda t: rot.get(t, t))
    st.dataframe(df_rel, use_container_width=True, hide_index=True)
    botao_download_csv(df_rel, "Relatorio_Processamento_Lote", cfg_plot, "lote_rel", label="📊 Baixar relatório do processamento (.CSV)")

    candidatos = [i for i in itens if i.status == nucleo.OK]
    if not candidatos:
        return
    candidatos_ativos = [i for i in candidatos if i.tecnica in tecnicas]
    candidatos_inativos = [i for i in candidatos if i.tecnica not in tecnicas]
    if candidatos_inativos:
        tecs_inativas = ", ".join(sorted({i.tecnica for i in candidatos_inativos}))
        msg_aviso(
            f"{len(candidatos_inativos)} item(ns) do último processamento usam técnica(s) atualmente inativa(s) "
            f"({tecs_inativas}). Reative o add-on correspondente na barra lateral para visualizar ou exportar gráficos."
        )
    if not candidatos_ativos:
        return

    with st.expander("👁️ Gráficos sob demanda e Pacote Consolidado (.zip)", expanded=False):
        p_col1, p_col2 = st.columns([1.4, 1.0])
        preset_id = p_col1.selectbox(
            "Preset de Visualização e Exportação",
            options=list(PRESETS_VISUALIZACAO.keys()),
            index=0,
            format_func=lambda k: PRESETS_VISUALIZACAO[k].nome,
            key="lote_preset_vis",
        )
        pal_sel = p_col2.selectbox(
            "Paleta de Cores",
            options=["_preset_"] + list(PALETAS_CORES.keys()),
            index=0,
            format_func=lambda k: "Automática do Preset" if k == "_preset_" else ROTULOS_PALETAS[k],
            key="lote_preset_pal",
        )
        pal_override = None if pal_sel == "_preset_" else pal_sel
        cfg_efetivo = aplicar_preset_cfg(cfg_plot, preset_id, palette_override=pal_override)

        rotulos_item = {n: f"{i.amostra} · {rot.get(i.tecnica, i.tecnica)}" for n, i in enumerate(candidatos_ativos)}
        escolhido = st.selectbox("Item (amostra × técnica)", list(rotulos_item), format_func=lambda n: rotulos_item[n], key="lote_prev_item")
        item = candidatos_ativos[escolhido]
        tec = tecnicas[item.tecnica]
        linhas_item = [l for l in linhas if l.arquivo in item.arquivos and nucleo.nome_amostra_limpo(l.amostra) == item.amostra and l.tecnica == item.tecnica]
        ids_saida = nucleo.saidas_efetivas(linhas_item[0], tec, saidas) if linhas_item else []
        if not ids_saida:
            st.caption("Este item está configurado como 'Somente métricas'. Altere o perfil de saídas na grade para gerar gráficos.")
        elif tec.gerar_saida is None:
            st.caption(f"A técnica '{tec.rotulo}' não possui gerador de gráficos individuais.")
        elif st.button("Gerar gráficos deste item", key="lote_btn_prev", use_container_width=True):
            try:
                subs = _calcular_subs_item(item, linhas, tecnicas, arquivos_por_chave, parametros, opcoes_parser)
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
                            msg_aviso(f"Saída '{sid}' indisponível para '{item.amostra}': {type(exc).__name__}: {exc}")
                        finally:
                            if fig is not None:
                                plt.close(fig)
            except Exception as exc:  # noqa: BLE001 - pré-visualização nunca derruba a aba
                msg_aviso(f"Não foi possível gerar os gráficos: {type(exc).__name__}: {exc}")

        conjuntos = _grupos_conjuntos_ok(candidatos_ativos, linhas, tecnicas, saidas)
        if conjuntos:
            st.markdown("---")
            st.markdown("**Gráficos conjuntos por número (`Gráfico`)**")
            opcoes_graf = {
                num: f"Gráfico #{num} — {rot.get(its[0].tecnica, its[0].tecnica)} ({len(its)} item(ns))"
                for num, its in conjuntos.items()
            }
            num_sel = st.selectbox("Grupo conjunto", list(opcoes_graf), format_func=lambda g: opcoes_graf[g], key="lote_prev_grupo_graf")
            grupo_itens = conjuntos[num_sel]
            titulo_custom, rotulos_custom = _secao_personalizar_grupo(num_sel, grupo_itens)

            if st.button("Gerar gráfico conjunto deste grupo", key="lote_btn_prev_grupo", use_container_width=True):
                try:
                    tid_g = grupo_itens[0].tecnica
                    tec_g = tecnicas[tid_g]
                    series_g: List[Tuple[str, nucleo.SubResultado]] = []
                    for it_g in grupo_itens:
                        for sub_g in _calcular_subs_item(it_g, linhas, tecnicas, arquivos_por_chave, parametros, opcoes_parser):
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
                            msg_aviso(f"Saída '{sid}' indisponível para o grupo #{num_sel}: {type(exc).__name__}: {exc}")
                        finally:
                            if fig is not None:
                                plt.close(fig)
                except Exception as exc:  # noqa: BLE001
                    msg_aviso(f"Não foi possível gerar o gráfico conjunto: {type(exc).__name__}: {exc}")

        st.markdown("---")
        limite = int(opcoes["max_itens_zip"])
        com_saida = [i for i in candidatos_ativos if _saidas_do_item(i, linhas, tecnicas, saidas)]
        itens_zip_extra = [i for i in candidatos_ativos if tecnicas[i.tecnica].exportar_zip_extra is not None]
        assin_zip = hashlib.sha1(
            "|".join(
                [
                    str(preset_id),
                    str(pal_sel),
                    str(cfg_efetivo.get("export_fmt")),
                    str(cfg_efetivo.get("export_dpi")),
                    str(cfg_efetivo.get("csv_br")),
                    str(cfg_efetivo.get("usar_virgula")),
                    str(resultado.concluido_em),
                    nucleo.assinatura_tecnicas(tecnicas),
                ]
            ).encode("utf-8")
        ).hexdigest()[:10]
        if st.session_state.get("lote_zip_assin") != assin_zip:
            st.session_state.pop("lote_zip", None)
            st.session_state["lote_zip_assin"] = assin_zip

        st.caption(
            f"Pacote consolidado: {len(com_saida)} item(ns) individuais, {len(conjuntos)} grupo(s) conjunto(s) "
            f"e relatórios CSV do lote (máx. {limite} itens individuais)."
            + (f" ({len(itens_zip_extra)} item(ns) com pacotes/tabelas extras da técnica.)" if itens_zip_extra else "")
        )
        if (com_saida or conjuntos or itens_zip_extra) and st.button("📦 Gerar pacote consolidado (.zip)", key="lote_btn_zip", use_container_width=True):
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
            st.download_button("📥 Baixar pacote consolidado (.zip)", data=pacote[0], file_name=pacote[1], mime="application/zip", key="lote_dl_zip", use_container_width=True)


def _saidas_do_item(item: nucleo.ItemProcessado, linhas: List[nucleo.LinhaPlano], tecnicas: Dict[str, nucleo.TecnicaLote], saidas: Dict[str, List[str]]) -> List[str]:
    tec = tecnicas.get(item.tecnica)
    if tec is None:
        return []
    for l in linhas:
        if l.arquivo in item.arquivos and nucleo.nome_amostra_limpo(l.amostra) == item.amostra and l.tecnica == item.tecnica:
            return nucleo.saidas_efetivas(l, tec, saidas)
    return []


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
    barra = st.progress(0.0, text="Gerando pacote consolidado…")

    pacote = PacoteExportacaoZip(
        cfg_plot,
        metadados={
            "origem": nucleo.ORIGEM_LOTE,
            "n_itens_individuais": len(itens_fig_padrao),
            "n_grupos_conjuntos": len(conjuntos),
            "n_itens_exportacao_extra": sum(len(v) for v in extra_por_tec.values()),
        },
    )
    if df_relatorio is not None and not df_relatorio.empty:
        pacote.adicionar_csv("tabelas/relatorio_processamento_lote.csv", df_relatorio)

    df_cons = registro_central.para_dataframe("consolidado", origem=nucleo.ORIGEM_LOTE)
    if df_cons is not None and not df_cons.empty:
        pacote.adicionar_csv("tabelas/metricas_consolidadas_lote.csv", df_cons)

    atual = 0
    for item in itens_fig_padrao:
        atual += 1
        tec = tecnicas[item.tecnica]
        barra.progress(min(1.0, (atual - 1) / max(1, passos)), text=f"{item.amostra} · {tec.rotulo}")
        if tec.gerar_saida is None:
            continue
        linhas_item = [l for l in linhas if l.arquivo in item.arquivos and nucleo.nome_amostra_limpo(l.amostra) == item.amostra and l.tecnica == item.tecnica]
        sids_item = nucleo.saidas_efetivas(linhas_item[0], tec, saidas) if linhas_item else list(tec.saidas_padrao)
        try:
            subs = _calcular_subs_item(item, linhas, tecnicas, arquivos_por_chave, parametros, opcoes_parser)
            pares_zip = (
                tec.preparar_subs_exibicao(item.amostra, subs, sids_item)
                if tec.preparar_subs_exibicao is not None
                else [(s, list(sids_item)) for s in subs]
            )
            for sub, sids_sub in pares_zip:
                for sid in sids_sub:
                    try:
                        fig = tec.gerar_saida(sub, sid, cfg_plot)
                        nome = nucleo.nome_registro(item.amostra, sub.sufixo)
                        pacote.adicionar_figura(f"figuras/{_nome_seguro(nome)}__{item.tecnica}__{sid}", fig, fechar=True)
                    except Exception as exc:  # noqa: BLE001
                        pacote.registrar_aviso(f"{item.amostra} · {tec.rotulo} ({sid}): {type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            pacote.registrar_aviso(f"{item.amostra} · {tec.rotulo}: {type(exc).__name__}: {exc}")

    for tid_ex, lista_ex in extra_por_tec.items():
        atual += 1
        tec_ex = tecnicas[tid_ex]
        barra.progress(min(1.0, (atual - 1) / max(1, passos)), text=f"{tec_ex.rotulo} (tabelas, curvas e figuras)")
        itens_subs: List[Tuple[str, List[nucleo.SubResultado]]] = []
        for item_ex in lista_ex:
            try:
                subs_ex = _calcular_subs_item(item_ex, linhas, tecnicas, arquivos_por_chave, parametros, opcoes_parser)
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
        barra.progress(min(1.0, (atual - 1) / max(1, passos)), text=f"Gráfico #{num_graf} · {tec_g.rotulo}")
        try:
            titulo_custom, rotulos_custom = _config_custom_grupo(num_graf, grupo_itens)
            series_g: List[Tuple[str, nucleo.SubResultado]] = []
            for it_g in grupo_itens:
                for sub_g in _calcular_subs_item(it_g, linhas, tecnicas, arquivos_por_chave, parametros, opcoes_parser):
                    series_g.append((it_g.amostra, sub_g))
            linhas_prim = [
                l for l in linhas
                if l.arquivo in grupo_itens[0].arquivos and nucleo.nome_amostra_limpo(l.amostra) == grupo_itens[0].amostra and l.tecnica == tid_g
            ]
            sids_g = nucleo.saidas_efetivas(linhas_prim[0], tec_g, saidas) if linhas_prim else list(tec_g.saidas_padrao)
            for sid in sids_g:
                try:
                    fig = nucleo.gerar_figura_grupo_tecnica(
                        tec_g,
                        series_g,
                        sid,
                        cfg_plot,
                        rotulos_custom=rotulos_custom,
                        titulo_custom=titulo_custom,
                    )
                    pacote.adicionar_figura(f"figuras/grafico_{num_graf:02d}__{tid_g}__{sid}", fig, fechar=True)
                except Exception as exc:  # noqa: BLE001
                    pacote.registrar_aviso(f"Gráfico #{num_graf} · {tec_g.rotulo} ({sid}): {type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            pacote.registrar_aviso(f"Gráfico #{num_graf} · {tec_g.rotulo}: {type(exc).__name__}: {exc}")

    zip_bytes = pacote.finalizar(incluir_manifesto=True)
    barra.empty()
    st.session_state["lote_zip"] = (zip_bytes, "pacote_lote.zip" if extra_por_tec else "graficos_lote.zip")
    if pacote.avisos:
        msg_aviso(f"{len(pacote.avisos)} item(ns) apresentaram aviso na exportação (detalhes no LEIAME.txt do pacote).")


def _nome_seguro(nome: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in nome).strip("_") or "item"


# ==============================================================================
# PONTO DE ENTRADA
# ==============================================================================
def _render_corpo(cfg_plot: dict) -> None:
    tecnicas, avisos_plugins = _carregar_tecnicas_ativas()

    cabecalho_secao(
        "🗂️ Processamento em Lote por Amostra Canônica",
        "Envie vários arquivos, vincule cada um a uma amostra canônica e a uma técnica, escolha as saídas e processe tudo de uma vez. "
        "Os resultados vão para o registro central e aparecem no relatório consolidado.",
    )
    for av_p in avisos_plugins:
        msg_aviso(av_p)
    _banner_registro()

    # ---- 1) Upload (parser global do lote: o override vale para todos os arquivos)
    entrada = painel_entrada(
        KEY,
        "Envie os arquivos de medidas — vários de uma vez",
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
            msg_aviso(f"{reabertos} grupo(s) do lote tiveram o registro removido ou alterado fora daqui e voltaram a 'pendente'.")

    if not linhas:
        msg_sem_dados("Envie um ou mais arquivos para montar a grade de vínculo.")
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
    if c1.button("▶️ Processar lote", type="primary", use_container_width=True, key="lote_btn_processar", disabled=n_proc == 0):
        _executar(linhas, tecnicas, arquivos_por_chave, parametros, entrada.opcoes, opcoes)
    c2.caption(
        f"{n_proc} de {len(linhas)} arquivo(s) marcados para processar · "
        f"{sum(1 for p in problemas if p.nivel == nucleo.NIVEL_ERRO)} erro(s) e {sum(1 for p in problemas if p.nivel == nucleo.NIVEL_AVISO)} aviso(s) no plano."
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
