# -*- coding: utf-8 -*-
"""
addons/addon_iv_dc.py
Módulo: Caracterização Elétrica DC (I × V Universal / 2 Terminais)
  - Compatível integralmente com arquivos Keithley (`.dat`, `.csv`, `.txt`) e com o fluxo em lote
  - Leitura universal via `core/addon_utils.py` (Keithley, Keysight, Autolab, Ivium, planilhas `.tsv`/`.xlsx`)
  - Modos de análise opcionais (funções puras em `core/iv_core.py`):
      1. Regime Ôhmico / Linear (R, G, R², σ, ρ e densidade de corrente J × V)
      2. Semilog / Retificação (log|I| × V e razão |I(+V0) / I(-V0)|)
      3. Histerese / Varredura Cíclica (Ida ΔV > 0 vs. Volta ΔV < 0, área e abertura)
  - Presets visuais (`core/presets_export.py`) e exportação consolidada em `.zip` em memória
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from core import resultados as registro_central
from core.addon_utils import (
    executar_com_aviso_ui,
    extrair_stem_e_extensao,
    namespace_estado,
    render_botao_exportacao_zip,
    seletor_preset_ui,
)
from core.upload_store import (
    obter_bool_sessao,
    obter_indice_opcao_sessao,
    obter_numero_sessao,
    salvar_param_sessao,
)
from core.iv_core import (
    FATOR_ENTRADA_CORRENTE,
    FATOR_ENTRADA_TENSAO,
    UNIDADES_CORRENTE,
    UNIDADES_IV_REGISTRO,
    UNIDADES_TENSAO,
    CurvaIVCarregada,
    ajustar_regime_ohmico,
    analisar_histerese_iv,
    calcular_condutancia_diferencial,
    calcular_razao_retificacao,
    calcular_residuo_linear_iv,
    construir_pacote_zip_iv,
    converter_eixo_y,
    formatar_condutividade_iv,
    formatar_resistencia_iv,
    integrar_trapezio,
    interpolar_ramo_iv,
    ler_arquivo_iv_universal,
    plotar_iv_diferencial,
    plotar_iv_histerese,
    plotar_iv_linear,
    plotar_iv_residuo_linear,
    plotar_iv_semilog,
    IRRADIANCIA_AM15G_MW_CM2,
    UNIDADES_AREA_PV,
    UNIDADES_IRRADIANCIA_PV,
    UNIDADES_J_PV,
    converter_area_para_cm2,
    converter_irradiancia_para_mw_cm2,
    plotar_jv_opv,
    plotar_potencia_opv,
    preparar_comparacao_opv,
)
from core.i18n import DEFAULT_LOCALE, t
from core.parsers import OpcoesParser, exibir_diagnostico_leitura, extrair_keithley_iv
from core.plotting import (
    botao_download_csv,
    botao_download_figura,
    fmt_cientifico,
    fmt_num,
)
from core.presets_export import cor_da_paleta, estilo_serie_cfg, nome_seguro_arquivo
from core.ui import (
    ColetorResultados,
    cabecalho_secao,
    legenda_origin,
    linha_metricas,
    limpar_estado_controle_series,
    msg_aviso,
    msg_erro_leitura,
    msg_sem_dados,
    nova_figura_origin,
    painel_entrada,
    render_controle_series,
    sessao_resultados,
)

TITLE = "Curvas I × V DC (Universal / Keithley)"
ICON = "⚡"
ORDER = 10
TIPOS_UPLOAD = None  # Aceita arquivos com ou sem extensão (ex.: saídas diretas da Keithley)

# Registro central de resultados + símbolos reutilizados por `core/lote_tecnicas.py`
_ORIGEM_REGISTRO = "addon_iv_dc"
_KEY_SERIES_IV = "ivdc"
_MODO_SENSORES = "sensores"
_MODO_OPV = "opv"
_MODOS_TRABALHO_IV: Tuple[str, str] = (_MODO_SENSORES, _MODO_OPV)
_ROTULOS_MODO_IV: Dict[str, str] = {
    _MODO_SENSORES: "Modo 1 — Sensores (COVs, Gases & Umidade)",
    _MODO_OPV: "Modo 2 — Células Fotovoltaicas (OPVs · J–V Escuro / AM 1,5G)",
}
_UNIDADES_IV: Dict[str, str] = dict(UNIDADES_IV_REGISTRO)
_integrar_trapezio = integrar_trapezio
_interpolar_ramo = interpolar_ramo_iv


def _filtrar_metricas_finitas(metricas: Mapping[str, Any]) -> Dict[str, Any]:
    """Preserva bool/int/str e inclui escalares float apenas quando finitos."""
    limpo: Dict[str, Any] = {}
    for chave, valor in metricas.items():
        if isinstance(valor, (bool, np.bool_)):
            limpo[str(chave)] = bool(valor)
        elif isinstance(valor, (int, np.integer)):
            limpo[str(chave)] = int(valor)
        elif isinstance(valor, str):
            limpo[str(chave)] = valor
        else:
            try:
                fv = float(valor)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fv):
                limpo[str(chave)] = fv
    return limpo


def _fmt_metrica_cientifica(
    val: Any,
    casas: int = 3,
    unidade: str = "",
    usar_virgula: bool = False,
) -> str:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(fv):
        return "—"
    txt = fmt_cientifico(fv, casas, None, usar_virgula)
    return f"{txt} {unidade}".strip() if unidade else txt


def _fmt_metrica_num(
    val: Any,
    casas: int = 2,
    sufixo: str = "",
    usar_virgula: bool = False,
) -> str:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(fv):
        return "—"
    txt = fmt_num(fv, casas, usar_virgula)
    return f"{txt} {sufixo}".strip() if sufixo else txt


def _digest_dados_iv(ativas: Sequence[Mapping[str, Any]]) -> str:
    """Digest determinístico dos vetores V/I/Sweep_Sign das curvas ativas para invalidar cache .zip."""
    h = hashlib.sha1()
    for item in ativas or ():
        h.update(str(item.get("nome") or "").encode("utf-8"))
        h.update(b"|")
        h.update(str(item.get("nome_canonico") or "").encode("utf-8"))
        h.update(b"|")
        h.update(str(item.get("label") or "").encode("utf-8"))
        h.update(b"|")
        h.update(str(item.get("color") or "").encode("utf-8"))
        h.update(b"|")
        df_a = item.get("df")
        if isinstance(df_a, pd.DataFrame) and not df_a.empty:
            for col in ("Voltage", "Current", "Sweep_Sign"):
                if col in df_a.columns:
                    arr = np.ascontiguousarray(df_a[col].to_numpy(dtype=np.float64, copy=False))
                    h.update(arr.tobytes())
        h.update(b"\n")
    return h.hexdigest()[:16]


def _montar_assinatura_zip_iv(
    ativas_ord: Sequence[Mapping[str, Any]],
    opcoes_parser: Optional[OpcoesParser],
    cfg_efetivo: Mapping[str, Any],
    *extras: Any,
) -> str:
    """Monta assinatura completa do cache `.zip` incluindo dados numéricos, parser e estilo."""
    partes = [
        _digest_dados_iv(ativas_ord),
        str(opcoes_parser.to_cache_tuple()) if opcoes_parser is not None else "",
        str(cfg_efetivo.get("preset_id")),
        str(cfg_efetivo.get("palette_id")),
        str(cfg_efetivo.get("export_fmt")),
        str(cfg_efetivo.get("export_dpi")),
        str(cfg_efetivo.get("csv_br")),
        str(cfg_efetivo.get("usar_virgula")),
        str(cfg_efetivo.get("fig_w")),
        str(cfg_efetivo.get("fig_h")),
        str(cfg_efetivo.get("font_family")),
        str(cfg_efetivo.get("font_labels")),
        str(cfg_efetivo.get("font_ticks")),
        str(cfg_efetivo.get("font_legend")),
        str(cfg_efetivo.get("grid_style")),
        str(cfg_efetivo.get("tick_dir")),
        str(cfg_efetivo.get("transparent_bg")),
        str(cfg_efetivo.get("legend_mode")),
    ]
    partes.extend(str(x) for x in extras)
    return hashlib.sha1("|".join(partes).encode("utf-8")).hexdigest()[:12]


def _extrair_nomes_canonicos_iv(nomes_arquivos: Sequence[str]) -> List[str]:
    """Extrai nomes canônicos únicos sem extensão preservando os nomes originais dos arquivos."""
    bases: List[str] = []
    origs: List[str] = []
    for raw in nomes_arquivos:
        orig = str(raw or "").strip() or "Curva_IV"
        origs.append(orig)
        base = re.sub(r"\.(dat|csv|txt|tsv|xlsx|xls)$", "", orig, flags=re.IGNORECASE).strip()
        bases.append(base or orig)

    contagem_base: Dict[str, int] = {}
    for b in bases:
        contagem_base[b] = contagem_base.get(b, 0) + 1

    candidatos: List[str] = []
    for b, orig in zip(bases, origs):
        if contagem_base[b] > 1 and orig != b:
            candidatos.append(f"{b} [{orig}]")
        else:
            candidatos.append(b)

    contagem_cand: Dict[str, int] = {}
    for c in candidatos:
        contagem_cand[c] = contagem_cand.get(c, 0) + 1

    vistos: Dict[str, int] = {}
    unicos: List[str] = []
    for c in candidatos:
        if contagem_cand[c] == 1:
            unicos.append(c)
        else:
            k = vistos.get(c, 0) + 1
            vistos[c] = k
            unicos.append(f"{c} (#{k})")
    return unicos


def aplicar_config_series_iv(
    ativas: Sequence[Mapping[str, Any]],
    cfg_series: Sequence[Mapping[str, str]],
) -> List[Dict[str, Any]]:
    """
    Aplica ordem, rótulos de legenda e cores sobre as curvas I×V ativas sem mutar
    `nome` (arquivo original) nem `nome_canonico`.
    """
    por_nome: Dict[str, Mapping[str, Any]] = {}
    for item in ativas or ():
        nome_can = str(item.get("nome_canonico") or item.get("nome") or "")
        if nome_can and nome_can not in por_nome:
            por_nome[nome_can] = item

    saida: List[Dict[str, Any]] = []
    for serie_cfg in cfg_series or ():
        nome_can = str(serie_cfg.get("nome_original") or "")
        if nome_can not in por_nome:
            continue
        copia = dict(por_nome[nome_can])
        copia["nome_canonico"] = nome_can
        copia["label"] = str(serie_cfg.get("rotulo") or nome_can)
        copia["color"] = str(serie_cfg.get("cor") or "#000000")
        saida.append(copia)
    return saida


def _interpolar_ramo_com_ativos(
    amostras: Sequence[Mapping[str, Any]],
    v_grid: np.ndarray,
    v_min: float,
    v_max: float,
    sinal_ramo: Optional[int] = None,
) -> Tuple[Optional[np.ndarray], List[Mapping[str, Any]]]:
    """Interpola ramo por item preservando alinhamento exato com `amostras` ordenadas."""
    linhas: List[np.ndarray] = []
    validos: List[Mapping[str, Any]] = []
    for item in amostras:
        mat_i = _interpolar_ramo([item], v_grid, v_min, v_max, sinal_ramo=sinal_ramo)
        if mat_i is not None and len(mat_i) > 0:
            linhas.append(mat_i[0])
            validos.append(item)
    if not linhas:
        return None, []
    return np.vstack(linhas), validos


def _meta_registro_iv(
    ativas: List[dict],
    modo: str,
    fator_geom: float,
    v_min: float,
    v_max: float,
    n_pontos: int,
    *,
    rotulo_legenda: Optional[str] = None,
    rotulos_series: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "modo": modo,
        "arquivos": [a["nome"] for a in ativas],
        "k_geometrico_m-1": float(fator_geom),
        "v_min_V": float(v_min),
        "v_max_V": float(v_max),
        "pontos_interpolados": int(n_pontos),
    }
    if rotulo_legenda is not None:
        meta["rotulo_legenda"] = str(rotulo_legenda)
    if rotulos_series is not None:
        meta["rotulos_series"] = [str(r) for r in rotulos_series]
    return meta


def _ajustar_reta_ohm(v_grid: np.ndarray, i_mean: np.ndarray, fator_geom: float) -> Dict[str, float]:
    """Wrapper de compatibilidade delegando a `ajustar_regime_ohmico`."""
    return ajustar_regime_ohmico(v_grid, i_mean, fator_geom=fator_geom)


# ==============================================================================
# INTEGRAÇÃO COM PROCESSAMENTO EM LOTE (CAMADA 1 PURA — SEM CHAMADAS st.*)
# ==============================================================================
IV_MODOS = ("consolidada", "ida", "volta", "histerese")
IV_ROTULO_MODO = {
    "consolidada": "Consolidado",
    "ida": "Ida",
    "volta": "Volta",
    "histerese": "Histerese (Ida e Volta)",
}
IV_PARAMETROS: Dict[str, Any] = {
    "modo": "consolidada",
    "fator_geom": 5.1,
    "n_pontos": 100,
    "v_min": None,
    "v_max": None,
    "faixa_v": None,
}


def _iv_lote_parsear(conteudo: bytes, nome: str, opcoes: OpcoesParser, params: Dict[str, Any]) -> Any:
    del nome, params
    return extrair_keithley_iv(conteudo, opcoes=opcoes)


def _iv_lote_calcular(grupo: List[Any], params: Dict[str, Any]) -> List[Any]:
    from core.lote import SubResultado  # noqa: PLC0415

    ativas = [{"nome": a.nome, "df": a.dados[0]} for a in grupo]
    v_glob_min = float(min(a["df"]["Voltage"].min() for a in ativas))
    v_glob_max = float(max(a["df"]["Voltage"].max() for a in ativas))
    if v_glob_max <= v_glob_min:
        raise ValueError("O intervalo de tensão nos arquivos é constante (ΔV = 0).")

    faixa_v = params.get("faixa_v")
    if isinstance(faixa_v, (list, tuple)) and len(faixa_v) == 2 and faixa_v[0] is not None and faixa_v[1] is not None:
        v_min = float(min(faixa_v[0], faixa_v[1]))
        v_max = float(max(faixa_v[0], faixa_v[1]))
    else:
        v_min = float(params["v_min"]) if params.get("v_min") is not None else round(v_glob_min, 3)
        v_max = float(params["v_max"]) if params.get("v_max") is not None else round(v_glob_max, 3)
    if v_max <= v_min:
        raise ValueError("Faixa de tensão inválida: o máximo deve ser maior que o mínimo.")

    n_pontos = int(params.get("n_pontos", 100))
    k = float(params.get("fator_geom", 5.1))
    v_grid = np.linspace(v_min, v_max, n_pontos)
    modo = str(params.get("modo", "consolidada"))
    if modo not in IV_MODOS:
        raise ValueError(f"Modo I×V desconhecido: '{modo}'.")

    dados_plot: Dict[str, Any] = {"v_grid": v_grid, "modo": modo}
    if modo == "histerese":
        mat_ida = _interpolar_ramo(ativas, v_grid, v_min, v_max, sinal_ramo=1)
        mat_volta = _interpolar_ramo(ativas, v_grid, v_min, v_max, sinal_ramo=-1)
        if mat_ida is None and mat_volta is None:
            raise ValueError("Não há pontos suficientes no intervalo de tensão selecionado.")
        metricas: Dict[str, Any] = {"ciclo_fechado": bool(mat_ida is not None and mat_volta is not None)}
        i_ida = i_volta = None
        if mat_ida is not None:
            i_ida = np.mean(mat_ida, axis=0)
            fit = _ajustar_reta_ohm(v_grid, i_ida, k)
            metricas.update(
                {
                    "R_ida": fit["r_ohms"],
                    "sigma_ida": fit["sigma_sm"],
                    "slope_ida": fit["slope"],
                    "R2_ida": fit["r2"],
                    "n_curvas_ida": int(len(mat_ida)),
                }
            )
            dados_plot["ida"] = (i_ida, fit)
        if mat_volta is not None:
            i_volta = np.mean(mat_volta, axis=0)
            fit = _ajustar_reta_ohm(v_grid, i_volta, k)
            metricas.update(
                {
                    "R_volta": fit["r_ohms"],
                    "sigma_volta": fit["sigma_sm"],
                    "slope_volta": fit["slope"],
                    "R2_volta": fit["r2"],
                    "n_curvas_volta": int(len(mat_volta)),
                }
            )
            dados_plot["volta"] = (i_volta, fit)
        if i_ida is not None and i_volta is not None:
            diff_abs = np.abs(i_ida - i_volta)
            pico = max(1e-15, float(np.max(np.abs(np.concatenate([i_ida, i_volta])))))
            metricas["area_histerese"] = float(_integrar_trapezio(diff_abs, v_grid))
            metricas["desvio_max_histerese"] = float(np.max(diff_abs) / pico * 100.0)
    else:
        sinal = {"consolidada": None, "ida": 1, "volta": -1}[modo]
        mat = _interpolar_ramo(ativas, v_grid, v_min, v_max, sinal_ramo=sinal)
        if mat is None:
            raise ValueError("Não há pontos suficientes no intervalo de tensão selecionado.")
        i_mean = np.mean(mat, axis=0)
        fit = _ajustar_reta_ohm(v_grid, i_mean, k)
        metricas = {
            "R": fit["r_ohms"],
            "sigma": fit["sigma_sm"],
            "slope": fit["slope"],
            "R2": fit["r2"],
            "n_curvas": int(len(mat)),
        }
        dados_plot["media"] = (i_mean, fit)

    meta = _meta_registro_iv(ativas, IV_ROTULO_MODO[modo], k, v_min, v_max, n_pontos)
    return [
        SubResultado(
            metricas=_filtrar_metricas_finitas(metricas),
            unidades=dict(_UNIDADES_IV),
            meta=meta,
            dados=dados_plot,
        )
    ]


def _iv_lote_figura(sub: Any, id_saida: str, cfg_plot: dict) -> Figure:
    del id_saida
    v = sub.dados["v_grid"]
    fig, ax = nova_figura_origin(cfg_plot, "Voltagem, V (V)", "Corrente, I (µA)", labelpad=7)
    try:
        fig.patch.set_facecolor("white")
        ax.axhline(0, color="black", linewidth=0.85, zorder=1)
        ax.axvline(0, color="black", linewidth=0.85, zorder=1)
        cores = {"media": "#000000", "ida": "#000000", "volta": "#1F618D"}
        rotulos = {"media": "Curva média", "ida": "Ida (ΔV > 0)", "volta": "Volta (ΔV < 0)"}
        for chave in ("media", "ida", "volta"):
            if chave in sub.dados:
                i_med, fit = sub.dados[chave]
                ax.plot(v, i_med * 1e6, "o", color=cores[chave], markersize=3.5, label=rotulos[chave], zorder=3)
                lbl_fit = f"Ajuste (R = {fit['r_ohms']:.3g} Ω)" if np.isfinite(fit.get("r_ohms", np.nan)) else "Ajuste"
                ax.plot(
                    v,
                    (fit["intercept"] + fit["slope"] * v) * 1e6,
                    "--",
                    color="#E60000",
                    linewidth=1.5,
                    label=lbl_fit,
                    zorder=4,
                )
        legenda_origin(ax, cfg_plot, loc="lower right")
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def _iv_lote_figura_grupo(
    series: List[Tuple[str, Any]],
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Figure:
    del id_saida
    if not series:
        raise ValueError("Nenhuma série I×V disponível para o gráfico conjunto.")
    from core.lote import MARCADORES_CONJUNTA, aplicar_titulo_se_houver, rotulo_serie_grupo  # noqa: PLC0415

    fig, ax = nova_figura_origin(cfg_plot, "Voltagem, V (V)", "Corrente, I (µA)", labelpad=7)
    try:
        fig.patch.set_facecolor("white")
        ax.axhline(0, color="black", linewidth=0.85, zorder=1)
        ax.axvline(0, color="black", linewidth=0.85, zorder=1)
        lw, ms = estilo_serie_cfg(cfg_plot)
        for idx, (amostra, sub) in enumerate(series):
            cor = cor_da_paleta(idx, cfg_plot)
            mk = MARCADORES_CONJUNTA[idx % len(MARCADORES_CONJUNTA)]
            rot = rotulo_serie_grupo(amostra, sub, idx, rotulos_custom)
            v = sub.dados["v_grid"]
            if "media" in sub.dados:
                i_med, _ = sub.dados["media"]
                ax.plot(
                    v,
                    i_med * 1e6,
                    f"{mk}-",
                    color=cor,
                    markersize=max(3.0, ms - 0.8),
                    linewidth=max(1.0, lw * 0.9),
                    label=rot,
                    zorder=3,
                )
            else:
                for ramo_chave, ramo_tag, estilo_mk in (("ida", "Ida", f"{mk}-"), ("volta", "Volta", f"{mk}--")):
                    if ramo_chave in sub.dados:
                        i_r, _ = sub.dados[ramo_chave]
                        ax.plot(
                            v,
                            i_r * 1e6,
                            estilo_mk,
                            color=cor,
                            markersize=max(3.0, ms - 1.0),
                            linewidth=max(1.0, lw * 0.9),
                            label=f"{rot} ({ramo_tag})",
                            zorder=3,
                        )
        aplicar_titulo_se_houver(ax, titulo_custom, cfg_plot)
        legenda_origin(ax, cfg_plot, loc="lower right")
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def get_batch_spec() -> Any:
    """Especificação plug-and-play para processamento em lote de curvas I×V DC."""
    from core.lote import ParametroLote, SaidaLote, TecnicaLote  # noqa: PLC0415

    return TecnicaLote(
        id="iv",
        rotulo="I×V (Keithley)",
        tecnica_resultados=registro_central.TEC_IV,
        extensoes=(".dat", ".txt", ".csv"),
        palavras_chave=("iv", "ixv", "keithley", "ohm"),
        saidas=(SaidaLote("curva_iv", "Curva I×V + ajuste linear"),),
        saidas_padrao=("curva_iv",),
        parametros_padrao=dict(IV_PARAMETROS),
        parsear=_iv_lote_parsear,
        calcular=_iv_lote_calcular,
        gerar_saida=_iv_lote_figura,
        permite_replicas=True,
        descricao="Réplicas viram uma curva média (mesma lógica do add-on I×V).",
        gerar_figura_grupo=_iv_lote_figura_grupo,
        parametros_schema=(
            ParametroLote(
                chave="modo",
                rotulo="Modo da análise",
                tipo="select",
                padrao="consolidada",
                opcoes=IV_MODOS,
                rotulos_opcoes=IV_ROTULO_MODO,
            ),
            ParametroLote(
                chave="fator_geom",
                rotulo="Fator geométrico k (m⁻¹): σ = k / R",
                tipo="float",
                padrao=5.1,
                min_val=1e-6,
                step=0.1,
                formato="%.4f",
            ),
            ParametroLote(
                chave="n_pontos",
                rotulo="Pontos da grade de tensão",
                tipo="int",
                padrao=100,
                min_val=20,
                max_val=5000,
                step=10,
            ),
            ParametroLote(
                chave="faixa_v",
                rotulo="faixa de tensão (V)",
                tipo="range_optional",
                padrao=None,
                min_val=-1.0,
                max_val=1.0,
                step=0.05,
            ),
        ),
        ordem=float(ORDER),
    )


def _assinatura_colunas_arquivo(curvas: List[CurvaIVCarregada]) -> str:
    partes = [f"{c.nome_arquivo}:{','.join(c.colunas_numericas)}" for c in curvas]
    return hashlib.sha1("|".join(partes).encode("utf-8")).hexdigest()[:10]


def _podar_estado_iv(
    estado: Any,
    *,
    assin_cols_ativa: Optional[str] = None,
    assin_arqs_ativa: Optional[str] = None,
    modo_ativo: Optional[str] = None,
    limpar_series: bool = False,
    store: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Remove chaves órfãs de colunas/seleção/limites I×V e limpa controle de séries quando vazio."""
    st_state = st.session_state if store is None else store
    removidas = 0

    chave_col_v_at = estado.key("ovr_col_v", assin_cols_ativa) if assin_cols_ativa else None
    chave_col_i_at = estado.key("ovr_col_i", assin_cols_ativa) if assin_cols_ativa else None
    chave_sel_at = estado.key("sel_files", assin_arqs_ativa) if assin_arqs_ativa else None

    pref_col_v = estado.key("ovr_col_v") + "_"
    pref_col_i = estado.key("ovr_col_i") + "_"
    pref_sel = estado.key("sel_files") + "_"
    prefixos_lim = tuple(estado.key(p) + "_" for p in ("lim_xmin", "lim_xmax", "lim_ymin", "lim_ymax"))
    chave_sel_leg = estado.key("sel_files")
    chave_cor_leg = estado.key("cor_ida")
    tag_modo_ativo = f"_{modo_ativo}_" if modo_ativo in _MODOS_TRABALHO_IV else None

    for k in list(st_state.keys()):
        if not isinstance(k, str):
            continue
        if k.startswith(pref_col_v):
            if limpar_series or (chave_col_v_at is not None and k != chave_col_v_at):
                del st_state[k]
                removidas += 1
        elif k.startswith(pref_col_i):
            if limpar_series or (chave_col_i_at is not None and k != chave_col_i_at):
                del st_state[k]
                removidas += 1
        elif k.startswith(pref_sel):
            if limpar_series or (chave_sel_at is not None and k != chave_sel_at):
                del st_state[k]
                removidas += 1
        elif k.startswith(prefixos_lim):
            if limpar_series or (tag_modo_ativo is not None and tag_modo_ativo not in k):
                del st_state[k]
                removidas += 1
        elif k == chave_cor_leg or (k == chave_sel_leg and (limpar_series or chave_sel_at is not None)):
            del st_state[k]
            removidas += 1

    if modo_ativo == _MODO_OPV:
        for suf_sens in ("leg", "leg_auto"):
            k_sens = estado.key(suf_sens)
            if k_sens in st_state:
                del st_state[k_sens]
                removidas += 1

    if limpar_series:
        removidas += limpar_estado_controle_series(_KEY_SERIES_IV, estado=st_state)
        for suf_limpar in ("v_range", "leg", "leg_auto", "cache_zip", "zip_bytes", "zip_sig"):
            k_limpar = estado.key(suf_limpar)
            if k_limpar in st_state:
                del st_state[k_limpar]
                removidas += 1
    return removidas


def _ao_trocar_modo_iv(
    estado: Any,
    store: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Callback `on_change` ao alternar entre Sensores e OPVs sem `st.rerun()` global."""
    st_state = st.session_state if store is None else store
    est_norm = namespace_estado(estado, store=st_state) if isinstance(estado, str) else estado
    modo_bruto = st_state.get(est_norm.key("modo_trabalho"), _MODO_SENSORES)
    modo_atual = str(modo_bruto) if modo_bruto in _MODOS_TRABALHO_IV else _MODO_SENSORES
    removidas = _podar_estado_iv(
        est_norm,
        modo_ativo=modo_atual,
        limpar_series=False,
        store=st_state,
    )
    for suf_zip in ("cache_zip", "zip_bytes", "zip_sig"):
        k_zip = est_norm.key(suf_zip)
        if k_zip in st_state:
            del st_state[k_zip]
            removidas += 1
    return removidas


_TOKENS_REPLICA_SOLTOS = frozenset(
    {"s", "a", "r", "n", "rep", "replica", "réplica", "amostra", "sample", "run", "med", "medida", "curva", "scan"}
)


def _tokenizar_stem_iv(stem: str) -> List[str]:
    """Divide o nome base em fronteiras de separadores sem quebrar valores decimais."""
    limpo = str(stem or "").strip()
    if not limpo:
        return []
    return [tok for tok in re.split(r"[\s_\-]+|(?<!\d)\.(?!\d)", limpo) if tok]


def sugerir_nome_grupo_iv(nomes_arquivos: Sequence[str], *, fallback: Optional[str] = None) -> str:
    """Sugere o nome do grupo preservando fronteira de tokens entre múltiplas réplicas."""
    nomes = [str(n).strip() for n in nomes_arquivos if str(n or "").strip()]
    fallback_limpo = str(fallback).strip() if fallback and str(fallback).strip() else ""
    if not nomes:
        return fallback_limpo or "Amostra"

    stems = [extrair_stem_e_extensao(n)[0] for n in nomes]
    listas_toks = [_tokenizar_stem_iv(s) for s in stems]
    primeiro_norm = "_".join(listas_toks[0]).strip(" _-.") if listas_toks[0] else ""

    if len(nomes) == 1:
        return primeiro_norm or fallback_limpo or "Amostra"

    if any(not toks for toks in listas_toks):
        comuns: List[str] = []
    else:
        min_len = min(len(t) for t in listas_toks)
        comuns = []
        for idx in range(min_len):
            tok_ref = listas_toks[0][idx]
            tok_cf = tok_ref.casefold()
            if all(t[idx].casefold() == tok_cf for t in listas_toks[1:]):
                comuns.append(tok_ref)
            else:
                break

    if comuns and comuns[-1].casefold() in _TOKENS_REPLICA_SOLTOS:
        n_com = len(comuns)
        if all(len(t) > n_com and t[n_com][0].isdigit() for t in listas_toks):
            sem_ultimo = "_".join(comuns[:-1]).strip(" _-.")
            if sum(ch.isalnum() for ch in sem_ultimo) >= 3:
                comuns = comuns[:-1]

    candidato = "_".join(comuns).strip(" _-.")
    if sum(ch.isalnum() for ch in candidato) >= 3:
        return candidato
    return fallback_limpo or primeiro_norm or "Amostra"


def _resolver_label_auto(estado: Any, chave_val: str, chave_auto: str, novo_padrao: str) -> None:
    atual = estado.get(chave_val)
    auto_ant = estado.get(chave_auto)
    if atual is None or atual == auto_ant:
        estado.set(chave_val, novo_padrao)
    estado.set(chave_auto, novo_padrao)


def _tr(chave: str, **kwargs: Any) -> str:
    idioma = st.session_state.get("idioma", DEFAULT_LOCALE)
    return t(f"addons.iv_dc.{chave}", lang=idioma, **kwargs)


def _rotulo_modo(sufixo: str) -> str:
    """Traduz o sufixo de modo só para exibição (o valor interno não muda)."""
    rotulos = {
        "Ida": _tr("modo_ida"),
        "Volta": _tr("modo_volta"),
        "Histerese": _tr("modo_histerese"),
        "Consolidado": _tr("modo_consolidado"),
    }
    return rotulos.get(sufixo, sufixo)


def _render_aba_linear(
    *,
    estado: Any,
    cfg_efetivo: Dict[str, Any],
    coletor: ColetorResultados,
    ativas: List[Dict[str, Any]],
    v_grid: np.ndarray,
    v_min_sel: float,
    v_max_sel: float,
    n_pts_iv: int,
    legenda_iv: str,
    nome_canonico_reg: Optional[str] = None,
    unid_v: str,
    unid_i: str,
    area_cm2: Optional[float],
    rotulo_unid_y: str,
    modo_varredura: str,
    kw_geom: Dict[str, Any],
    fator_geom_meta: float,
    fmt_res_sel: str,
    fmt_cond_sel: str,
    estilo_erro_iv: str,
    xlabel_iv: str,
    ylabel_iv: str,
    cor_pts_iv: str,
    cor_volta_or_fit: str,
    eixos_zero_iv: bool,
    mostrar_indiv_iv: bool,
    mostrar_r2_iv: bool,
    limites_manuais_iv: bool,
    usar_virgula: bool,
) -> Optional[Dict[str, Any]]:
    mult_v = UNIDADES_TENSAO[unid_v]
    x_plot = v_grid * mult_v
    separar_histerese = modo_varredura.startswith("Separar Ida")
    nome_reg_alvo = nome_canonico_reg or legenda_iv
    rotulos_series_meta = [str(a.get("label") or a.get("nome_canonico") or a["nome"]) for a in ativas]

    colunas_export: Dict[str, np.ndarray] = {f"Tensao ({unid_v})": x_plot}
    resumo_linhas: List[Dict[str, Any]] = []
    series_plot: List[Dict[str, Any]] = []
    anotacoes: List[str] = []
    metricas_reg: Dict[str, Any] = {}
    y_extremos: List[np.ndarray] = []

    if separar_histerese:
        mat_ida, ativas_ida = _interpolar_ramo_com_ativos(ativas, v_grid, v_min_sel, v_max_sel, sinal_ramo=1)
        mat_volta, ativas_volta = _interpolar_ramo_com_ativos(ativas, v_grid, v_min_sel, v_max_sel, sinal_ramo=-1)
        if mat_ida is None and mat_volta is None:
            msg_aviso(_tr("aviso_poucos_pontos_tensao"))
            return None

        if mat_ida is None or mat_volta is None:
            st.info(_tr("info_uma_direcao"))

        i_mean_ida = np.mean(mat_ida, axis=0) if mat_ida is not None else None
        i_mean_volta = np.mean(mat_volta, axis=0) if mat_volta is not None else None
        fit_ida = None
        fit_volta = None

        if i_mean_ida is not None and mat_ida is not None:
            i_std_ida = np.std(mat_ida, axis=0) if len(mat_ida) > 1 else np.zeros_like(i_mean_ida)
            fit_ida = executar_com_aviso_ui(
                ajustar_regime_ohmico,
                v_grid,
                i_mean_ida,
                contexto=_tr("ctx_ajuste_ida"),
                fallback=None,
                **kw_geom,
            )
            y_ida, _ = converter_eixo_y(i_mean_ida, unidade_corrente=unid_i, area_cm2=area_cm2)
            y_err_ida, _ = converter_eixo_y(i_std_ida, unidade_corrente=unid_i, area_cm2=area_cm2)
            y_extremos.extend([y_ida - y_err_ida, y_ida + y_err_ida])

            series_plot.append(
                {
                    "rotulo": f"{legenda_iv} — {_tr('ramo_ida_dv')}",
                    "i_mean": i_mean_ida,
                    "i_std": i_std_ida,
                    "n_amostras": len(mat_ida),
                    "individuais": mat_ida,
                    "individuais_cores": [str(it.get("color") or cor_pts_iv) for it in ativas_ida],
                    "individuais_rotulos": [
                        f"{it.get('label') or it['nome']} ({_tr('modo_ida')})" for it in ativas_ida
                    ],
                    "fit": fit_ida,
                    "label_fit": _tr("ajuste_linear_ida") if fit_ida else "",
                    "cor": cor_pts_iv,
                    "cor_fit": "#E60000",
                    "marcador": "o",
                    "linestyle_fit": "-",
                }
            )
            colunas_export[f"Media_Ida ({rotulo_unid_y})"] = y_ida
            colunas_export[f"Desvio_Ida ({rotulo_unid_y})"] = y_err_ida

            if fit_ida is not None:
                y_fit_ida, _ = converter_eixo_y(
                    fit_ida["intercept"] + fit_ida["slope"] * v_grid,
                    unidade_corrente=unid_i,
                    area_cm2=area_cm2,
                )
                colunas_export[f"Ajuste_Ida ({rotulo_unid_y})"] = y_fit_ida
                anotacoes.append(formatar_resistencia_iv(fit_ida["r_ohms"], fmt_res_sel, usar_virgula).replace("R =", f"R$_{{{_tr('sub_ida')}}}$ ="))
                if np.isfinite(fit_ida["sigma_sm"]):
                    anotacoes.append(formatar_condutividade_iv(fit_ida["sigma_sm"], fmt_cond_sel, usar_virgula).replace("σ =", f"σ$_{{{_tr('sub_ida')}}}$ ="))
                if mostrar_r2_iv and np.isfinite(fit_ida.get("r2", np.nan)):
                    anotacoes.append(f"R$^2_{{{_tr('sub_ida')}}}$ = {fmt_num(fit_ida['r2'], 4, usar_virgula)}")

                metricas_reg.update(
                    {
                        "R_ida": fit_ida["r_ohms"],
                        "G_ida": fit_ida["conductance_s"],
                        "sigma_ida": fit_ida["sigma_sm"],
                        "slope_ida": fit_ida["slope"],
                        "R2_ida": fit_ida["r2"],
                        "n_curvas_ida": int(len(mat_ida)),
                    }
                )
                resumo_linhas.append(
                    {
                        "Série": f"{legenda_iv} ({_tr('modo_ida')})",
                        "R (Ω)": fit_ida["r_ohms"],
                        "G (S)": fit_ida["conductance_s"],
                        "σ (S/m)": fit_ida["sigma_sm"],
                        "ρ (Ω·m)": fit_ida["resistivity_ohm_m"],
                        "R²": fit_ida["r2"],
                    }
                )

        if i_mean_volta is not None and mat_volta is not None:
            i_std_volta = np.std(mat_volta, axis=0) if len(mat_volta) > 1 else np.zeros_like(i_mean_volta)
            fit_volta = executar_com_aviso_ui(
                ajustar_regime_ohmico,
                v_grid,
                i_mean_volta,
                contexto=_tr("ctx_ajuste_volta"),
                fallback=None,
                **kw_geom,
            )
            y_volta, _ = converter_eixo_y(i_mean_volta, unidade_corrente=unid_i, area_cm2=area_cm2)
            y_err_volta, _ = converter_eixo_y(i_std_volta, unidade_corrente=unid_i, area_cm2=area_cm2)
            y_extremos.extend([y_volta - y_err_volta, y_volta + y_err_volta])

            series_plot.append(
                {
                    "rotulo": f"{legenda_iv} — {_tr('ramo_volta_dv')}",
                    "i_mean": i_mean_volta,
                    "i_std": i_std_volta,
                    "n_amostras": len(mat_volta),
                    "individuais": mat_volta,
                    "individuais_cores": [str(it.get("color") or cor_volta_or_fit) for it in ativas_volta],
                    "individuais_rotulos": [
                        f"{it.get('label') or it['nome']} ({_tr('modo_volta')})" for it in ativas_volta
                    ],
                    "fit": fit_volta,
                    "label_fit": _tr("ajuste_linear_volta") if fit_volta else "",
                    "cor": cor_volta_or_fit,
                    "cor_fit": cor_volta_or_fit,
                    "marcador": "s",
                    "linestyle_fit": "--",
                }
            )
            colunas_export[f"Media_Volta ({rotulo_unid_y})"] = y_volta
            colunas_export[f"Desvio_Volta ({rotulo_unid_y})"] = y_err_volta

            if fit_volta is not None:
                y_fit_volta, _ = converter_eixo_y(
                    fit_volta["intercept"] + fit_volta["slope"] * v_grid,
                    unidade_corrente=unid_i,
                    area_cm2=area_cm2,
                )
                colunas_export[f"Ajuste_Volta ({rotulo_unid_y})"] = y_fit_volta
                anotacoes.append(formatar_resistencia_iv(fit_volta["r_ohms"], fmt_res_sel, usar_virgula).replace("R =", f"R$_{{{_tr('sub_volta')}}}$ ="))
                if np.isfinite(fit_volta["sigma_sm"]):
                    anotacoes.append(formatar_condutividade_iv(fit_volta["sigma_sm"], fmt_cond_sel, usar_virgula).replace("σ =", f"σ$_{{{_tr('sub_volta')}}}$ ="))
                if mostrar_r2_iv and np.isfinite(fit_volta.get("r2", np.nan)):
                    anotacoes.append(f"R$^2_{{{_tr('sub_volta')}}}$ = {fmt_num(fit_volta['r2'], 4, usar_virgula)}")

                metricas_reg.update(
                    {
                        "R_volta": fit_volta["r_ohms"],
                        "G_volta": fit_volta["conductance_s"],
                        "sigma_volta": fit_volta["sigma_sm"],
                        "slope_volta": fit_volta["slope"],
                        "R2_volta": fit_volta["r2"],
                        "n_curvas_volta": int(len(mat_volta)),
                    }
                )
                resumo_linhas.append(
                    {
                        "Série": f"{legenda_iv} ({_tr('modo_volta')})",
                        "R (Ω)": fit_volta["r_ohms"],
                        "G (S)": fit_volta["conductance_s"],
                        "σ (S/m)": fit_volta["sigma_sm"],
                        "ρ (Ω·m)": fit_volta["resistivity_ohm_m"],
                        "R²": fit_volta["r2"],
                    }
                )

        hist_res = None
        if i_mean_ida is not None and i_mean_volta is not None:
            hist_res = analisar_histerese_iv(v_grid, i_mean_ida, i_mean_volta, area_cm2=area_cm2)
            delta_y, _ = converter_eixo_y(i_mean_ida - i_mean_volta, unidade_corrente=unid_i, area_cm2=area_cm2)
            colunas_export[f"Delta_Histerese_Ida_Volta ({rotulo_unid_y})"] = delta_y
            metricas_reg["area_histerese"] = hist_res["area_histerese_w"]
            metricas_reg["abertura_histerese"] = hist_res["abertura_max_a"]
            metricas_reg["desvio_max_histerese"] = hist_res["desvio_max_histerese_pct"]

        metricas_reg["ciclo_fechado"] = bool(fit_ida is not None and fit_volta is not None)
        coletor.adicionar(
            nome_reg_alvo,
            _filtrar_metricas_finitas(metricas_reg),
            unidades=_UNIDADES_IV,
            meta=_meta_registro_iv(
                ativas,
                "Histerese (Ida e Volta)",
                fator_geom_meta,
                v_min_sel,
                v_max_sel,
                n_pts_iv,
                rotulo_legenda=legenda_iv,
                rotulos_series=rotulos_series_meta,
            ),
        )
        sufixo_modo = "Histerese"
    else:
        if modo_varredura.startswith("Apenas Ramo de Ida"):
            sinal_filtro = 1
            sufixo_modo = "Ida"
        elif modo_varredura.startswith("Apenas Ramo de Volta"):
            sinal_filtro = -1
            sufixo_modo = "Volta"
        else:
            sinal_filtro = None
            sufixo_modo = "Consolidado"

        matriz_i, ativas_ramo = _interpolar_ramo_com_ativos(ativas, v_grid, v_min_sel, v_max_sel, sinal_ramo=sinal_filtro)
        if matriz_i is None:
            msg_aviso(_tr("aviso_sem_ponto_ramo"))
            return None

        i_mean = np.mean(matriz_i, axis=0)
        i_std = np.std(matriz_i, axis=0) if len(matriz_i) > 1 else np.zeros_like(i_mean)
        fit_res = executar_com_aviso_ui(
            ajustar_regime_ohmico,
            v_grid,
            i_mean,
            contexto=_tr("ctx_ajuste_iv"),
            fallback=None,
            **kw_geom,
        )
        if fit_res is None:
            return None

        y_plot, _ = converter_eixo_y(i_mean, unidade_corrente=unid_i, area_cm2=area_cm2)
        y_err, _ = converter_eixo_y(i_std, unidade_corrente=unid_i, area_cm2=area_cm2)
        y_fit_plot, _ = converter_eixo_y(
            fit_res["intercept"] + fit_res["slope"] * v_grid,
            unidade_corrente=unid_i,
            area_cm2=area_cm2,
        )
        y_extremos.extend([y_plot - y_err, y_plot + y_err])

        series_plot.append(
            {
                "rotulo": legenda_iv,
                "i_mean": i_mean,
                "i_std": i_std,
                "n_amostras": len(matriz_i),
                "individuais": matriz_i,
                "individuais_cores": [str(it.get("color") or cor_pts_iv) for it in ativas_ramo],
                "individuais_rotulos": [str(it.get("label") or it["nome"]) for it in ativas_ramo],
                "fit": fit_res,
                "label_fit": _tr("ajuste_linear"),
                "cor": cor_pts_iv,
                "cor_fit": cor_volta_or_fit,
                "marcador": "o",
                "linestyle_fit": "-",
            }
        )
        anotacoes.append(formatar_resistencia_iv(fit_res["r_ohms"], fmt_res_sel, usar_virgula))
        if np.isfinite(fit_res["sigma_sm"]):
            anotacoes.append(formatar_condutividade_iv(fit_res["sigma_sm"], fmt_cond_sel, usar_virgula))
        if mostrar_r2_iv and np.isfinite(fit_res.get("r2", np.nan)):
            anotacoes.append(f"R$^2$ = {fmt_num(fit_res['r2'], 4, usar_virgula)}")

        colunas_export[f"Media ({rotulo_unid_y})"] = y_plot
        colunas_export[f"Desvio_Padrao ({rotulo_unid_y})"] = y_err
        colunas_export[f"Ajuste_Linear ({rotulo_unid_y})"] = y_fit_plot

        metricas_reg = {
            "R": fit_res["r_ohms"],
            "G": fit_res["conductance_s"],
            "sigma": fit_res["sigma_sm"],
            "rho": fit_res["resistivity_ohm_m"],
            "slope": fit_res["slope"],
            "R2": fit_res["r2"],
            "n_curvas": int(len(matriz_i)),
        }
        if area_cm2 is not None:
            j_vals, _ = converter_eixo_y(i_mean, unidade_corrente="A", area_cm2=area_cm2)
            metricas_reg["J_max"] = float(np.max(np.abs(j_vals)))

        coletor.adicionar(
            nome_reg_alvo,
            _filtrar_metricas_finitas(metricas_reg),
            unidades=_UNIDADES_IV,
            meta=_meta_registro_iv(
                ativas,
                sufixo_modo,
                fator_geom_meta,
                v_min_sel,
                v_max_sel,
                n_pts_iv,
                rotulo_legenda=legenda_iv,
                rotulos_series=rotulos_series_meta,
            ),
        )
        resumo_linhas.append(
            {
                "Série": f"{legenda_iv} ({_rotulo_modo(sufixo_modo)})",
                "R (Ω)": fit_res["r_ohms"],
                "G (S)": fit_res["conductance_s"],
                "σ (S/m)": fit_res["sigma_sm"],
                "ρ (Ω·m)": fit_res["resistivity_ohm_m"],
                "R²": fit_res["r2"],
            }
        )
        hist_res = None

    limites = None
    if limites_manuais_iv and y_extremos:
        y_cat = np.concatenate(y_extremos)
        lc1, lc2, lc3, lc4 = st.columns(4)
        xmin_m = lc1.number_input(_tr("x_min"), value=float((v_min_sel - 0.8) * mult_v), key=estado.key("lim_xmin", _MODO_SENSORES, sufixo_modo))
        xmax_m = lc2.number_input(_tr("x_max"), value=float((v_max_sel + 0.8) * mult_v), key=estado.key("lim_xmax", _MODO_SENSORES, sufixo_modo))
        ymin_m = lc3.number_input(_tr("y_min"), value=float(np.min(y_cat) * 1.15), key=estado.key("lim_ymin", _MODO_SENSORES, sufixo_modo))
        ymax_m = lc4.number_input(_tr("y_max"), value=float(np.max(y_cat) * 1.15), key=estado.key("lim_ymax", _MODO_SENSORES, sufixo_modo))
        limites = (float(xmin_m), float(xmax_m), float(ymin_m), float(ymax_m))

    def _gerar_fig_linear() -> Figure:
        return plotar_iv_linear(
            v_grid,
            series_plot,
            cfg_efetivo,
            xlabel=xlabel_iv,
            ylabel=ylabel_iv,
            unid_v=unid_v,
            unid_i=unid_i,
            area_cm2=area_cm2,
            estilo_erro=estilo_erro_iv,
            eixos_zero=eixos_zero_iv,
            mostrar_individuais=mostrar_indiv_iv,
            anotacoes=anotacoes,
            limites_manuais=limites,
            legenda_loc="lower right" if separar_histerese else "upper right",
        )

    fig_iv = _gerar_fig_linear()
    try:
        df_linear_csv = pd.DataFrame(colunas_export)
        col_g, col_m = st.columns([2.25, 1.0])
        with col_g:
            st.pyplot(fig_iv)
        with col_m:
            st.markdown(f"#### {_tr('metricas_modo', modo=_rotulo_modo(sufixo_modo))}")
            for item_lin in resumo_linhas:
                st.caption(f"**{item_lin['Série']}**")
                st.metric(_tr("resistencia"), formatar_resistencia_iv(item_lin["R (Ω)"], fmt_res_sel, usar_virgula).replace("R = ", ""))
                st.metric(_tr("condutancia"), _fmt_metrica_cientifica(item_lin["G (S)"], 3, "S", usar_virgula))
                if np.isfinite(item_lin["σ (S/m)"]):
                    st.metric(_tr("condutividade"), formatar_condutividade_iv(item_lin["σ (S/m)"], fmt_cond_sel, usar_virgula).replace("σ = ", ""))
                st.metric(_tr("qualidade_r2"), _fmt_metrica_num(item_lin["R²"], 5, "", usar_virgula))

            if hist_res is not None:
                area_uw = float(hist_res["area_histerese_w"]) * 1e6
                st.metric(_tr("area_laco"), _fmt_metrica_num(area_uw, 3, "µW", usar_virgula))
                st.metric(_tr("desvio_max_ida_volta"), _fmt_metrica_num(hist_res["desvio_max_histerese_pct"], 2, "%", usar_virgula))

            botao_download_figura(fig_iv, f"IxV_{legenda_iv}_{sufixo_modo}", cfg_efetivo, estado.key("fig_lin", sufixo_modo))
            botao_download_csv(df_linear_csv, f"Dados_IxV_{legenda_iv}_{sufixo_modo}", cfg_efetivo, estado.key("csv_lin", sufixo_modo))
    finally:
        plt.close(fig_iv)
    return {
        "df_curvas": df_linear_csv,
        "resumo_linhas": resumo_linhas,
        "construtor_fig": _gerar_fig_linear,
        "nome_fig": f"figuras/linear_{nome_seguro_arquivo(legenda_iv)}_{sufixo_modo.lower()}",
    }


def _render_aba_semilog(
    *,
    estado: Any,
    cfg_efetivo: Dict[str, Any],
    coletor: ColetorResultados,
    ativas: List[Dict[str, Any]],
    v_min_sel: float,
    v_max_sel: float,
    legenda_iv: str,
    nome_canonico_reg: Optional[str] = None,
    unid_v: str,
    unid_i: str,
    area_cm2: Optional[float],
    rotulo_unid_y: str,
    v0_retif: float,
    cor_volta_ef: Optional[str] = None,
    usar_virgula: bool,
) -> Optional[Dict[str, Any]]:
    curvas_semilog: List[Dict[str, Any]] = []
    v_comb: List[np.ndarray] = []
    i_comb: List[np.ndarray] = []
    frames_log: List[pd.DataFrame] = []
    nome_reg_alvo = nome_canonico_reg or legenda_iv
    mult_v_log = UNIDADES_TENSAO[unid_v]

    for idx, item in enumerate(ativas):
        df_a = item["df"]
        mask = (df_a["Voltage"] >= v_min_sel) & (df_a["Voltage"] <= v_max_sel)
        df_sub = df_a.loc[mask]
        if len(df_sub) < 2:
            continue
        v_arr = df_sub["Voltage"].to_numpy(dtype=float)
        i_arr = df_sub["Current"].to_numpy(dtype=float)
        v_comb.append(v_arr)
        i_comb.append(i_arr)

        cor_item = str(item.get("color") or cor_da_paleta(idx, cfg_efetivo))
        rot_item = str(item.get("label") or item.get("nome_canonico") or item["nome"])

        y_item_conv, _ = converter_eixo_y(i_arr, unidade_corrente=unid_i, area_cm2=area_cm2)
        frames_log.append(
            pd.DataFrame(
                {
                    "Serie": rot_item,
                    "Arquivo": item["nome"],
                    f"Tensao ({unid_v})": v_arr * mult_v_log,
                    f"Modulo_Corrente ({rotulo_unid_y})": np.abs(y_item_conv),
                }
            )
        )

        if len(ativas) == 1 and bool(df_sub["Sweep_Sign"].nunique() > 1):
            cor_volta_log = str(cor_volta_ef or cor_da_paleta(1, cfg_efetivo))
            for s_val, tag, ls, cor_r in ((1, _tr("modo_ida"), "-", cor_item), (-1, _tr("modo_volta"), "--", cor_volta_log)):
                m_s = df_sub["Sweep_Sign"].to_numpy() == s_val
                if int(m_s.sum()) >= 2:
                    curvas_semilog.append(
                        {
                            "rotulo": f"{rot_item} — {tag}",
                            "voltage": v_arr[m_s],
                            "current": i_arr[m_s],
                            "linestyle": ls,
                            "cor": cor_r,
                        }
                    )
        else:
            curvas_semilog.append(
                {
                    "rotulo": rot_item,
                    "voltage": v_arr,
                    "current": i_arr,
                    "cor": cor_item,
                }
            )

    if not curvas_semilog:
        msg_aviso(_tr("aviso_poucos_pontos_semilog"))
        return None

    v_all = np.concatenate(v_comb)
    i_all = np.concatenate(i_comb)
    retif = executar_com_aviso_ui(
        calcular_razao_retificacao,
        v_all,
        i_all,
        v0_retif,
        contexto=_tr("ctx_retificacao"),
        fallback={"disponivel": False, "v0": v0_retif, "razao_retificacao": float("nan"), "log10_rr": float("nan"), "i_pos": float("nan"), "i_neg": float("nan"), "motivo": ""},
    )

    anotacoes_log: List[str] = []
    if retif["disponivel"]:
        rr = retif["razao_retificacao"]
        if np.isfinite(rr):
            anotacoes_log.append(f"|I(+{fmt_num(v0_retif, 2, usar_virgula)} V) / I(-{fmt_num(v0_retif, 2, usar_virgula)} V)| = {fmt_cientifico(rr, 2, None, usar_virgula)}")
            coletor.adicionar(nome_reg_alvo, {"razao_retificacao": float(rr)}, unidades=_UNIDADES_IV)
        elif np.isinf(rr):
            anotacoes_log.append(f"|I(+{v0_retif:g} V) / I(-{v0_retif:g} V)| = ∞ ({_tr('corrente_reversa_zero')})")

    ylabel_log = f"|J| ({rotulo_unid_y})" if area_cm2 is not None else f"|I| ({rotulo_unid_y})"
    xlabel_log = _tr("eixo_tensao", unidade=unid_v)

    def _gerar_fig_semilog() -> Figure:
        return plotar_iv_semilog(
            curvas_semilog,
            cfg_efetivo,
            xlabel=xlabel_log,
            ylabel=ylabel_log,
            unid_v=unid_v,
            unid_i=unid_i,
            area_cm2=area_cm2,
            v0_ref=v0_retif,
            anotacoes=anotacoes_log,
        )

    fig_log = executar_com_aviso_ui(_gerar_fig_semilog, contexto=_tr("ctx_plot_semilog"), fallback=None)
    if fig_log is None:
        return None

    try:
        df_log_csv = pd.concat(frames_log, ignore_index=True)

        col_g, col_m = st.columns([2.25, 1.0])
        with col_g:
            st.pyplot(fig_log)
        with col_m:
            st.markdown(f"#### {_tr('titulo_semilog')}")
            if retif["disponivel"]:
                rr_str = "∞" if np.isinf(retif["razao_retificacao"]) else (
                    fmt_cientifico(retif["razao_retificacao"], 2, None, usar_virgula)
                    if np.isfinite(retif["razao_retificacao"])
                    else "—"
                )
                st.metric(_tr("razao_v0", v0=f"{v0_retif:g}"), rr_str)
                st.metric(f"I(+{v0_retif:g} V)", _fmt_metrica_cientifica(retif.get("i_pos"), 3, "A", usar_virgula))
                st.metric(f"I(-{v0_retif:g} V)", _fmt_metrica_cientifica(retif.get("i_neg"), 3, "A", usar_virgula))
                if np.isfinite(retif["log10_rr"]):
                    st.metric("log₁₀(RR)", _fmt_metrica_num(retif["log10_rr"], 2, "", usar_virgula))
            else:
                msg_aviso(retif["motivo"] or _tr("aviso_intervalo_assimetrico"))

            botao_download_figura(fig_log, f"Semilog_{legenda_iv}", cfg_efetivo, estado.key("fig_log"))
            botao_download_csv(df_log_csv, f"Dados_Semilog_{legenda_iv}", cfg_efetivo, estado.key("csv_log"))
    finally:
        plt.close(fig_log)
    return {
        "df_curvas": df_log_csv,
        "retificacao": retif,
        "construtor_fig": _gerar_fig_semilog,
        "nome_fig": f"figuras/semilog_{nome_seguro_arquivo(legenda_iv)}",
    }


def _render_aba_histerese(
    *,
    estado: Any,
    cfg_efetivo: Dict[str, Any],
    coletor: ColetorResultados,
    ativas: List[Dict[str, Any]],
    v_grid: np.ndarray,
    v_min_sel: float,
    v_max_sel: float,
    legenda_iv: str,
    nome_canonico_reg: Optional[str] = None,
    unid_v: str,
    unid_i: str,
    area_cm2: Optional[float],
    rotulo_unid_y: str,
    xlabel_iv: str,
    ylabel_iv: str,
    cor_ida: Optional[str] = None,
    cor_volta: Optional[str] = None,
    usar_virgula: bool,
) -> Optional[Dict[str, Any]]:
    mat_ida = _interpolar_ramo(ativas, v_grid, v_min_sel, v_max_sel, sinal_ramo=1)
    mat_volta = _interpolar_ramo(ativas, v_grid, v_min_sel, v_max_sel, sinal_ramo=-1)
    if mat_ida is None or mat_volta is None:
        msg_aviso(_tr("aviso_ciclo_incompleto"))
        return None

    i_ida = np.mean(mat_ida, axis=0)
    i_volta = np.mean(mat_volta, axis=0)
    hist = analisar_histerese_iv(v_grid, i_ida, i_volta, area_cm2=area_cm2)
    metricas_hist_reg = _filtrar_metricas_finitas(
        {
            "area_histerese": hist["area_histerese_w"],
            "abertura_histerese": hist["abertura_max_a"],
            "desvio_max_histerese": hist["desvio_max_histerese_pct"],
        }
    )
    if metricas_hist_reg:
        coletor.adicionar(
            nome_canonico_reg or legenda_iv,
            metricas_hist_reg,
            unidades=_UNIDADES_IV,
        )

    anot_hist = []
    if np.isfinite(hist["area_histerese_w"]):
        anot_hist.append(f"{_tr('area')} = {_fmt_metrica_num(hist['area_histerese_w'] * 1e6, 3, 'µW', usar_virgula)}")
    if np.isfinite(hist["desvio_max_histerese_pct"]) and np.isfinite(hist["v_abertura_max_v"]):
        anot_hist.append(
            _tr(
                "delta_i_max",
                pct=fmt_num(hist["desvio_max_histerese_pct"], 2, usar_virgula),
                tensao=fmt_num(hist["v_abertura_max_v"], 2, usar_virgula),
            )
        )

    def _gerar_fig_hist() -> Figure:
        return plotar_iv_histerese(
            v_grid,
            i_ida,
            i_volta,
            cfg_efetivo,
            rotulo_base=legenda_iv,
            xlabel=xlabel_iv,
            ylabel=ylabel_iv,
            unid_v=unid_v,
            unid_i=unid_i,
            area_cm2=area_cm2,
            anotacoes=anot_hist,
            cor_ida=cor_ida,
            cor_volta=cor_volta,
        )

    fig_h = _gerar_fig_hist()
    try:
        y_ida_u, _ = converter_eixo_y(i_ida, unidade_corrente=unid_i, area_cm2=area_cm2)
        y_vol_u, _ = converter_eixo_y(i_volta, unidade_corrente=unid_i, area_cm2=area_cm2)
        df_hist_csv = pd.DataFrame(
            {
                f"Tensao ({unid_v})": v_grid * UNIDADES_TENSAO[unid_v],
                f"Ida ({rotulo_unid_y})": y_ida_u,
                f"Volta ({rotulo_unid_y})": y_vol_u,
                f"Abertura_Ida_Volta ({rotulo_unid_y})": y_ida_u - y_vol_u,
            }
        )

        col_g, col_m = st.columns([2.25, 1.0])
        with col_g:
            st.pyplot(fig_h)
        with col_m:
            st.markdown(f"#### {_tr('titulo_histerese')}")
            st.metric(_tr("area_laco_integral"), _fmt_metrica_num(float(hist["area_histerese_w"]) * 1e6, 3, "µW", usar_virgula))
            abert_conv, _ = converter_eixo_y(np.array([hist["abertura_max_a"]]), unidade_corrente=unid_i, area_cm2=area_cm2)
            st.metric(_tr("abertura_max", unidade=rotulo_unid_y), _fmt_metrica_num(float(abert_conv[0]), 3, "", usar_virgula))
            st.metric(_tr("v_abertura_max"), _fmt_metrica_num(hist["v_abertura_max_v"], 2, "V", usar_virgula))
            st.metric(_tr("desvio_max_pct"), _fmt_metrica_num(hist["desvio_max_histerese_pct"], 2, "%", usar_virgula))
            st.metric(_tr("histerese_normalizada"), _fmt_metrica_num(hist["histerese_normalizada_pct"], 2, "%", usar_virgula))

            botao_download_figura(fig_h, f"Histerese_{legenda_iv}", cfg_efetivo, estado.key("fig_hist"))
            botao_download_csv(df_hist_csv, f"Dados_Histerese_{legenda_iv}", cfg_efetivo, estado.key("csv_hist"))
    finally:
        plt.close(fig_h)
    return {
        "df_curvas": df_hist_csv,
        "metricas": hist,
        "construtor_fig": _gerar_fig_hist,
        "nome_fig": f"figuras/histerese_{nome_seguro_arquivo(legenda_iv)}",
    }


def _render_aba_diferencial_residuo(
    *,
    estado: Any,
    cfg_efetivo: Dict[str, Any],
    ativas: List[Dict[str, Any]],
    v_grid: np.ndarray,
    v_min_sel: float,
    v_max_sel: float,
    legenda_iv: str,
    unid_v: str,
    unid_i: str,
    area_cm2: Optional[float],
    rotulo_unid_y: str,
    kw_geom: Dict[str, Any],
    separar_padrao: bool,
    cor_principal: Optional[str] = None,
    cor_volta: Optional[str] = None,
    usar_virgula: bool,
) -> Optional[Dict[str, Any]]:
    st.markdown("#### " + _tr("titulo_diferencial", formula="$\\Delta I = I - I_{\\text{linear}}$"))
    dc1, dc2, dc3, dc4 = st.columns([1.2, 1.0, 1.1, 1.0])
    grandeza_diff = dc1.selectbox(
        _tr("grandeza_diferencial"),
        ["Condutância Diferencial dI/dV (S)", "Resistência Diferencial R_diff = (dI/dV)⁻¹ (Ω)"],
        index=0,
        format_func=lambda opt: _tr("opcao_resistencia_diff") if opt.startswith("Resistência") else _tr("opcao_condutancia_diff"),
        key=estado.key("diff_grand"),
    )
    suav_janela = int(
        dc2.select_slider(
            _tr("suavizacao_sg"),
            options=[0, 5, 7, 9, 11, 15],
            value=0,
            key=estado.key("diff_sg"),
        )
    )
    separar_ciclos = dc3.checkbox(
        _tr("separar_ramos"),
        value=separar_padrao,
        key=estado.key("diff_sep"),
    )
    incluir_b = dc4.checkbox(
        _tr("incluir_intercepto"),
        value=True,
        key=estado.key("res_inc_b"),
    )

    pares_ramos: List[Tuple[str, Optional[int], str]] = []
    if separar_ciclos:
        mat_i = _interpolar_ramo(ativas, v_grid, v_min_sel, v_max_sel, sinal_ramo=1)
        mat_v = _interpolar_ramo(ativas, v_grid, v_min_sel, v_max_sel, sinal_ramo=-1)
        if mat_i is not None:
            pares_ramos.append((_tr("ramo_ida_dv"), 1, "-"))
        if mat_v is not None:
            pares_ramos.append((_tr("ramo_volta_dv"), -1, "--"))
    if not pares_ramos:
        pares_ramos.append((_tr("modo_consolidado"), None, "-"))

    series_diff: List[Dict[str, Any]] = []
    series_res: List[Dict[str, Any]] = []
    frames_diff: List[pd.DataFrame] = []
    frames_res: List[pd.DataFrame] = []
    resumo_linhas: List[Dict[str, Any]] = []

    eh_r_diff = grandeza_diff.startswith("Resistência")
    mult_v = UNIDADES_TENSAO[unid_v]

    for tag_ramo, sinal_r, ls in pares_ramos:
        mat = _interpolar_ramo(ativas, v_grid, v_min_sel, v_max_sel, sinal_ramo=sinal_r)
        if mat is None:
            continue
        i_mean = np.mean(mat, axis=0)
        rot_serie = f"{legenda_iv} — {tag_ramo}" if len(pares_ramos) > 1 else legenda_iv

        res_d = executar_com_aviso_ui(
            calcular_condutancia_diferencial,
            v_grid,
            i_mean,
            suavizar_janela=suav_janela,
            contexto=_tr("ctx_condutancia_diff", ramo=tag_ramo),
            fallback=None,
        )
        res_r = executar_com_aviso_ui(
            calcular_residuo_linear_iv,
            v_grid,
            i_mean,
            incluir_intercepto=incluir_b,
            contexto=_tr("ctx_residuo", ramo=tag_ramo),
            fallback=None,
            **kw_geom,
        )
        if res_d is None or res_r is None:
            continue

        cor_ramo = (
            str(cor_volta)
            if (sinal_r == -1 and cor_volta)
            else str(cor_principal or cor_da_paleta(0, cfg_efetivo))
        )
        series_diff.append(
            {
                "rotulo": rot_serie,
                "v": res_d["v"],
                "g_diff_s": res_d["g_diff_s"],
                "r_diff_ohm": res_d["r_diff_ohm"],
                "linestyle": ls,
                "cor": cor_ramo,
                "res": res_d,
            }
        )
        series_res.append(
            {
                "rotulo": rot_serie,
                "v": res_r["v"],
                "residuo_a": res_r["residuo_a"],
                "linestyle": ls,
                "cor": cor_ramo,
                "res": res_r,
            }
        )

        frames_diff.append(
            pd.DataFrame(
                {
                    "Serie": rot_serie,
                    f"Tensao ({unid_v})": res_d["v"] * mult_v,
                    "Corrente (A)": res_d["i"],
                    "dI_dV (S)": res_d["g_diff_s"],
                    "R_diff (Ohm)": res_d["r_diff_ohm"],
                }
            )
        )
        y_res_conv, _ = converter_eixo_y(res_r["residuo_a"], unidade_corrente=unid_i, area_cm2=area_cm2)
        frames_res.append(
            pd.DataFrame(
                {
                    "Serie": rot_serie,
                    f"Tensao ({unid_v})": res_r["v"] * mult_v,
                    "Corrente (A)": res_r["i"],
                    "Ajuste_Linear (A)": res_r["i_fit"],
                    "Residuo (A)": res_r["residuo_a"],
                    f"Residuo ({rotulo_unid_y})": y_res_conv,
                    "Residuo_Relativo (%)": res_r["residuo_rel_pct"],
                }
            )
        )
        resumo_linhas.append(
            {
                "Série": rot_serie,
                "dI/dV Médio (S)": res_d["g_diff_media_s"],
                "dI/dV Máx (S)": res_d["g_diff_max_s"],
                "R_diff Mediana (Ω)": res_d["r_diff_mediana_ohm"],
                "RMSE Linear (A)": res_r["rmse_a"],
                "Não-linearidade (%)": res_r["nao_linearidade_pct"],
            }
        )

    if not series_diff or not series_res:
        msg_aviso(_tr("aviso_falha_didv"))
        return None

    xlabel_dr = _tr("eixo_tensao", unidade=unid_v)
    ylabel_diff = _tr("eixo_resistencia_diff", simbolo="R$_{diff}$") if eh_r_diff else _tr("eixo_condutancia_diff")
    ylabel_res = _tr("eixo_residuo", grandeza="J" if area_cm2 else "I", unidade=rotulo_unid_y)

    def _gerar_fig_diff() -> Figure:
        return plotar_iv_diferencial(
            series_diff,
            cfg_efetivo,
            xlabel=xlabel_dr,
            ylabel=ylabel_diff,
            unid_v=unid_v,
            grandeza="r" if eh_r_diff else "g",
        )

    def _gerar_fig_res() -> Figure:
        return plotar_iv_residuo_linear(
            series_res,
            cfg_efetivo,
            xlabel=xlabel_dr,
            ylabel=ylabel_res,
            unid_v=unid_v,
            unid_i=unid_i,
            area_cm2=area_cm2,
        )

    fig_diff = executar_com_aviso_ui(_gerar_fig_diff, contexto=_tr("ctx_plot_didv"), fallback=None)
    fig_res = None
    try:
        fig_res = executar_com_aviso_ui(_gerar_fig_res, contexto=_tr("ctx_plot_residuo"), fallback=None)

        df_diff_csv = pd.concat(frames_diff, ignore_index=True)
        df_res_csv = pd.concat(frames_res, ignore_index=True)

        c_d, c_r = st.columns(2)
        with c_d:
            st.markdown(f"##### {_tr('titulo_painel_diff')}")
            if fig_diff is not None:
                st.pyplot(fig_diff)
                botao_download_figura(fig_diff, f"Diferencial_{legenda_iv}", cfg_efetivo, estado.key("fig_diff"))
            d0 = series_diff[0]["res"]
            st.metric(_tr("didv_medio"), _fmt_metrica_cientifica(d0.get("g_diff_media_s"), 3, "S", usar_virgula))
            st.metric(_tr("didv_maximo"), _fmt_metrica_cientifica(d0.get("g_diff_max_s"), 3, "S", usar_virgula))
            if np.isfinite(d0.get("r_diff_mediana_ohm", np.nan)):
                st.metric(_tr("rdiff_mediana"), _fmt_metrica_cientifica(d0["r_diff_mediana_ohm"], 3, "Ω", usar_virgula))
            botao_download_csv(df_diff_csv, f"Dados_dIdV_{legenda_iv}", cfg_efetivo, estado.key("csv_diff"))

        with c_r:
            st.markdown("##### " + _tr("titulo_painel_residuo", formula="$\\Delta I = I - I_{\\text{linear}}$"))
            if fig_res is not None:
                st.pyplot(fig_res)
                botao_download_figura(fig_res, f"Residuo_Linear_{legenda_iv}", cfg_efetivo, estado.key("fig_res"))
            r0 = series_res[0]["res"]
            st.metric(_tr("rmse_linear"), _fmt_metrica_cientifica(r0.get("rmse_a"), 3, "A", usar_virgula))
            st.metric(_tr("desvio_max_delta_i"), _fmt_metrica_cientifica(r0.get("residuo_max_abs_a"), 3, "A", usar_virgula))
            st.metric(_tr("nao_linearidade"), _fmt_metrica_num(r0.get("nao_linearidade_pct"), 2, "%", usar_virgula))
            botao_download_csv(df_res_csv, f"Residuo_Linear_{legenda_iv}", cfg_efetivo, estado.key("csv_res"))
    finally:
        if fig_diff is not None:
            plt.close(fig_diff)
        if fig_res is not None:
            plt.close(fig_res)

    return {
        "df_diff": df_diff_csv,
        "df_res": df_res_csv,
        "resumo_linhas": resumo_linhas,
        "construtor_fig_diff": _gerar_fig_diff if fig_diff is not None else None,
        "construtor_fig_res": _gerar_fig_res if fig_res is not None else None,
        "nome_fig_diff": f"figuras/didv_{nome_seguro_arquivo(legenda_iv)}",
        "nome_fig_res": f"figuras/residuo_linear_{nome_seguro_arquivo(legenda_iv)}",
    }


def _render_modo_opv(
    *,
    estado: Any,
    cfg_efetivo: Dict[str, Any],
    coletor: ColetorResultados,
    ativas_ord: List[Dict[str, Any]],
    df_diag_ativas: pd.DataFrame,
    v_min_sel: float,
    v_max_sel: float,
    unid_v: str,
    area_opv_cm2: float,
    area_opv_val: float,
    area_opv_unid: str,
    irr_opv_mw_cm2: float,
    irr_opv_val: float,
    irr_opv_unid: str,
    ramo_opv: str,
    inv_j_opv: bool,
    entrada_eh_j_opv: Optional[bool],
    unid_j_opv: str,
    tipo_entrada_opv: str,
    destacar_mpp: bool,
    eixos_zero_opv: bool,
    limites_manuais_opv: bool,
    xlabel_opv: str,
    ylabel_opv: str,
    mostrar_pv: bool,
    mostrar_semilog_opv: bool,
    usar_virgula: bool,
    opcoes_parser: Optional[OpcoesParser] = None,
) -> None:
    """Renderiza o Modo 2 dedicado a células fotovoltaicas orgânicas (OPVs)."""
    sinal_ramo_opv: Optional[int]
    if ramo_opv.startswith("Apenas Ida"):
        sinal_ramo_opv = 1
    elif ramo_opv.startswith("Apenas Volta"):
        sinal_ramo_opv = -1
    else:
        sinal_ramo_opv = None

    prep_opv = executar_com_aviso_ui(
        preparar_comparacao_opv,
        ativas_ord,
        area_cm2=area_opv_cm2,
        unidade_area="cm²",
        irradiancia=irr_opv_mw_cm2,
        unidade_irradiancia="mW/cm²",
        v_min=v_min_sel,
        v_max=v_max_sel,
        sinal_ramo=sinal_ramo_opv,
        inverter_corrente=inv_j_opv,
        entrada_eh_j=entrada_eh_j_opv,
        unidade_j_entrada=unid_j_opv,
        contexto=_tr("ctx_analise_opv"),
        fallback=None,
    )
    if prep_opv is None:
        return
    series_opv, df_resumo_pv = prep_opv
    if not series_opv:
        if not df_resumo_pv.empty:
            st.dataframe(df_resumo_pv, use_container_width=True, hide_index=True)
        msg_aviso(_tr("aviso_sem_curva_opv"))
        return

    invalidas_df = df_resumo_pv[df_resumo_pv["Condição"] == "Inválida / Insuficiente"]
    if not invalidas_df.empty:
        msg_aviso(_tr("aviso_curvas_ignoradas", qtd=len(invalidas_df)))

    series_validas = [s for s in series_opv if s["pv"]["valido_pv"]]
    melhor_eta = max((float(s["pv"]["eta_pct"]) for s in series_validas), default=float("nan"))

    for item_opv in series_opv:
        pv = item_opv["pv"]
        metricas_reg_pv: Dict[str, Any] = {}
        for chave_m, chave_pv in (
            ("J_sc", "j_sc_ma_cm2"),
            ("V_oc", "v_oc_v"),
            ("J_max_pv", "j_max_ma_cm2"),
            ("V_max_pv", "v_max_v"),
            ("P_max", "p_max_mw_cm2"),
            ("FF", "ff_pct"),
            ("eta", "eta_pct"),
            ("R_s_pv", "r_s_ohm_cm2"),
            ("R_sh_pv", "r_sh_ohm_cm2"),
        ):
            val_m = pv.get(chave_pv)
            if val_m is not None and np.isfinite(float(val_m)):
                metricas_reg_pv[chave_m] = float(val_m)
        if metricas_reg_pv:
            coletor.adicionar(
                item_opv["nome_canonico"],
                metricas_reg_pv,
                unidades=_UNIDADES_IV,
                meta={
                    "modo": _MODO_OPV,
                    "condicao": item_opv["condicao"],
                    "arquivo": item_opv["nome"],
                    "rotulo_legenda": item_opv["label"],
                    "area_cm2": area_opv_cm2,
                    "irradiancia_mw_cm2": irr_opv_mw_cm2,
                    "v_min_V": v_min_sel,
                    "v_max_V": v_max_sel,
                },
            )

    linha_metricas(
        [
            (_tr("curvas_ativas"), len(series_opv)),
            (_tr("area_ativa_cm2"), fmt_num(area_opv_cm2, 4, usar_virgula)),
            (_tr("irradiancia_mw"), fmt_num(irr_opv_mw_cm2, 1, usar_virgula)),
            (_tr("melhor_eta"), f"{fmt_num(melhor_eta, 2, usar_virgula)} %" if np.isfinite(melhor_eta) else "—"),
        ],
        usar_virgula=usar_virgula,
        casas=3,
    )

    st.markdown(f"#### {_tr('titulo_parametros_pv')}")
    st.dataframe(df_resumo_pv, use_container_width=True, hide_index=True)
    rotulo_base_opv = series_opv[0]["label"]
    botao_download_csv(
        df_resumo_pv,
        f"Parametros_OPV_{rotulo_base_opv}",
        cfg_efetivo,
        estado.key("csv_opv_resumo"),
        label=_tr("baixar_tabela_opv"),
    )

    mult_v = UNIDADES_TENSAO[unid_v]
    frames_jv: List[pd.DataFrame] = []
    x_ext_list: List[np.ndarray] = []
    y_ext_list: List[np.ndarray] = []
    for item_opv in series_opv:
        pv = item_opv["pv"]
        v_ord = np.asarray(pv["v_ordenado"], dtype=float)
        j_ord = np.asarray(pv["j_ma_cm2"], dtype=float)
        p_ord = np.asarray(pv["potencia_mw_cm2"], dtype=float)
        x_ext_list.append(v_ord * mult_v)
        y_ext_list.append(j_ord)
        frames_jv.append(
            pd.DataFrame(
                {
                    "Serie": item_opv["label"],
                    "Arquivo": item_opv["nome"],
                    "Condicao": item_opv["condicao"],
                    f"Tensao ({unid_v})": v_ord * mult_v,
                    "J (mA/cm²)": j_ord,
                    "P (mW/cm²)": p_ord,
                }
            )
        )
    df_curvas_jv = pd.concat(frames_jv, ignore_index=True)

    limites_jv: Optional[Tuple[float, float, float, float]] = None
    if limites_manuais_opv and x_ext_list and y_ext_list:
        x_cat = np.concatenate(x_ext_list)
        y_cat = np.concatenate(y_ext_list)
        y_span = max(1e-6, float(np.max(y_cat) - np.min(y_cat)))
        ymin_def = float(np.min(y_cat) - 0.10 * y_span)
        ymax_def = float(np.max(y_cat) + 0.10 * y_span)
        lc1, lc2, lc3, lc4 = st.columns(4)
        xmin_m = float(lc1.number_input(_tr("x_min"), value=float(np.min(x_cat)), key=estado.key("lim_xmin", _MODO_OPV, "jv")))
        xmax_m = float(lc2.number_input(_tr("x_max"), value=float(np.max(x_cat)), key=estado.key("lim_xmax", _MODO_OPV, "jv")))
        ymin_m = float(lc3.number_input(_tr("y_min"), value=ymin_def, key=estado.key("lim_ymin", _MODO_OPV, "jv")))
        ymax_m = float(lc4.number_input(_tr("y_max"), value=ymax_def, key=estado.key("lim_ymax", _MODO_OPV, "jv")))
        if xmax_m > xmin_m and ymax_m > ymin_m:
            limites_jv = (xmin_m, xmax_m, ymin_m, ymax_m)
        else:
            msg_aviso(_tr("aviso_limites_ignorados"))

    def _gerar_fig_jv() -> Figure:
        return plotar_jv_opv(
            series_opv,
            cfg_efetivo,
            xlabel=xlabel_opv,
            ylabel=ylabel_opv,
            unid_v=unid_v,
            destacar_mpp=destacar_mpp,
            destacar_quadrante_potencia=(len(series_validas) == 1),
            eixos_zero=eixos_zero_opv,
            limites_manuais=limites_jv,
        )

    fig_jv = executar_com_aviso_ui(_gerar_fig_jv, contexto=_tr("ctx_plot_jv"), fallback=None)
    st.markdown("#### " + _tr("titulo_curvas_jv", formula="$J \\times V$"))
    tem_fig_jv = fig_jv is not None
    try:
        col_g, col_m = st.columns([2.25, 1.0])
        with col_g:
            if fig_jv is not None:
                st.pyplot(fig_jv)
        with col_m:
            st.markdown(f"#### {_tr('titulo_metricas_opv')}")
            if series_validas:
                prim = max(series_validas, key=lambda it: float(it["pv"]["eta_pct"]))
                pv_p = prim["pv"]
                st.caption(f"**{_tr('destaque')}:** {prim['label']}")
                st.metric("J_sc", _fmt_metrica_num(pv_p.get("j_sc_ma_cm2"), 3, "mA/cm²", usar_virgula))
                st.metric("V_oc", _fmt_metrica_num(pv_p.get("v_oc_v"), 3, "V", usar_virgula))
                st.metric("FF", _fmt_metrica_num(pv_p.get("ff_pct"), 2, "%", usar_virgula))
                st.metric("η (PCE)", _fmt_metrica_num(pv_p.get("eta_pct"), 2, "%", usar_virgula))
                st.metric("P_max", _fmt_metrica_num(pv_p.get("p_max_mw_cm2"), 3, "mW/cm²", usar_virgula))
            else:
                st.info(_tr("info_sem_geracao"))
            if fig_jv is not None:
                botao_download_figura(fig_jv, f"OPV_JxV_{rotulo_base_opv}", cfg_efetivo, estado.key("fig_opv_jv"))
            botao_download_csv(df_curvas_jv, f"Dados_OPV_JxV_{rotulo_base_opv}", cfg_efetivo, estado.key("csv_opv_jv"))
    finally:
        if fig_jv is not None:
            plt.close(fig_jv)

    fig_pv_fn = None
    if mostrar_pv:
        st.markdown("#### " + _tr("titulo_potencia", formula="$P \\times V$"))
        if series_validas:
            def _gerar_fig_pv() -> Figure:
                return plotar_potencia_opv(
                    series_opv,
                    cfg_efetivo,
                    xlabel=xlabel_opv,
                    ylabel=_tr("eixo_potencia"),
                    unid_v=unid_v,
                    destacar_mpp=destacar_mpp,
                )

            fig_pv = executar_com_aviso_ui(_gerar_fig_pv, contexto=_tr("ctx_plot_pv"), fallback=None)
            if fig_pv is not None:
                fig_pv_fn = _gerar_fig_pv
                try:
                    st.pyplot(fig_pv)
                    botao_download_figura(fig_pv, f"OPV_PxV_{rotulo_base_opv}", cfg_efetivo, estado.key("fig_opv_pv"))
                finally:
                    plt.close(fig_pv)
        else:
            st.info(_tr("info_pv_indisponivel"))

    fig_log_fn = None
    if mostrar_semilog_opv:
        st.markdown("#### " + _tr("titulo_semilog_opv", formula="$\\log|J| \\times V$"))
        curvas_log_opv = [
            {
                "rotulo": item_opv["label"],
                "voltage": item_opv["pv"]["v_ordenado"],
                "current": np.asarray(item_opv["pv"]["j_ma_cm2"], dtype=float) * 1e-3,
                "cor": item_opv["color"],
            }
            for item_opv in series_opv
        ]

        def _gerar_fig_log_opv() -> Figure:
            return plotar_iv_semilog(
                curvas_log_opv,
                cfg_efetivo,
                xlabel=xlabel_opv,
                ylabel="|J| (mA/cm²)",
                unid_v=unid_v,
                unid_i="mA",
                area_cm2=None,
            )

        fig_log_opv = executar_com_aviso_ui(_gerar_fig_log_opv, contexto=_tr("ctx_plot_semilog_opv"), fallback=None)
        if fig_log_opv is not None:
            fig_log_fn = _gerar_fig_log_opv
            try:
                st.pyplot(fig_log_opv)
                botao_download_figura(fig_log_opv, f"OPV_Semilog_{rotulo_base_opv}", cfg_efetivo, estado.key("fig_opv_log"))
            finally:
                plt.close(fig_log_opv)

    st.divider()
    assinatura_zip_opv = _montar_assinatura_zip_iv(
        ativas_ord,
        opcoes_parser,
        cfg_efetivo,
        _MODO_OPV,
        unid_v,
        f"{area_opv_cm2:.8g}",
        f"{irr_opv_mw_cm2:.8g}",
        ramo_opv,
        inv_j_opv,
        tipo_entrada_opv,
        unid_j_opv,
        destacar_mpp,
        eixos_zero_opv,
        limites_jv,
        xlabel_opv,
        ylabel_opv,
        mostrar_pv,
        mostrar_semilog_opv,
        v_min_sel,
        v_max_sel,
        st.session_state.get("idioma", DEFAULT_LOCALE),
    )

    def _construir_zip_opv() -> bytes:
        figuras_zip: Dict[str, Figure] = {}
        try:
            if tem_fig_jv:
                figuras_zip[f"figuras/opv_jv_{nome_seguro_arquivo(rotulo_base_opv)}"] = _gerar_fig_jv()
            if fig_pv_fn is not None:
                figuras_zip[f"figuras/opv_pv_{nome_seguro_arquivo(rotulo_base_opv)}"] = fig_pv_fn()
            if fig_log_fn is not None:
                figuras_zip[f"figuras/opv_semilog_{nome_seguro_arquivo(rotulo_base_opv)}"] = fig_log_fn()

            return construir_pacote_zip_iv(
                cfg_efetivo,
                df_resumo=df_resumo_pv,
                df_curvas=df_curvas_jv,
                df_diagnostico=df_diag_ativas,
                figuras=figuras_zip,
                metadados={
                    "modulo": TITLE,
                    "modo_trabalho": _MODO_OPV,
                    "area_ativa_input": f"{area_opv_val} {area_opv_unid}",
                    "area_cm2": area_opv_cm2,
                    "irradiancia_input": f"{irr_opv_val} {irr_opv_unid}",
                    "irradiancia_mw_cm2": irr_opv_mw_cm2,
                    "ramo": ramo_opv,
                    "inverter_corrente": inv_j_opv,
                    "tipo_entrada": tipo_entrada_opv,
                    "unid_j_entrada": unid_j_opv,
                    "arquivos": [a["nome"] for a in ativas_ord],
                    "nomes_canonicos": [a["nome_canonico"] for a in ativas_ord],
                    "rotulos_series": [a["label"] for a in ativas_ord],
                    "cores_series": {a["nome_canonico"]: a["color"] for a in ativas_ord},
                    "v_min_V": v_min_sel,
                    "v_max_V": v_max_sel,
                },
            )
        except Exception:
            for fig_aberta in figuras_zip.values():
                plt.close(fig_aberta)
            raise

    render_botao_exportacao_zip(
        estado,
        cfg_efetivo,
        _construir_zip_opv,
        assinatura=assinatura_zip_opv,
        nome_arquivo=f"Pacote_OPV_JxV_{nome_seguro_arquivo(rotulo_base_opv)}.zip",
        label_gerar=_tr("gerar_zip_opv"),
        label_baixar=_tr("baixar_zip_opv"),
    )


def _render_corpo(cfg_plot: dict, coletor: ColetorResultados) -> None:
    estado = namespace_estado("iv")

    cabecalho_secao(
        _tr("cabecalho_titulo"),
        _tr("cabecalho_descricao"),
        icone=ICON,
    )

    chave_modo_iv = estado.key("modo_trabalho")
    modo_salvo_iv = estado.get("modo_salvo")
    if chave_modo_iv not in st.session_state and modo_salvo_iv in _MODOS_TRABALHO_IV:
        st.session_state[chave_modo_iv] = modo_salvo_iv
    elif chave_modo_iv in st.session_state and st.session_state[chave_modo_iv] not in _MODOS_TRABALHO_IV:
        st.session_state[chave_modo_iv] = _MODO_SENSORES

    rotulos_trabalho = {
        _MODO_SENSORES: _tr("modo_trabalho_sensores"),
        _MODO_OPV: _tr("modo_trabalho_opv"),
    }
    modo_sel = st.radio(
        _tr("modo_trabalho"),
        options=list(_MODOS_TRABALHO_IV),
        format_func=lambda m: rotulos_trabalho.get(str(m), str(m)),
        horizontal=True,
        key=chave_modo_iv,
        on_change=_ao_trocar_modo_iv,
        args=(estado.prefixo,),
    )
    modo_trabalho = str(modo_sel) if modo_sel in _MODOS_TRABALHO_IV else _MODO_SENSORES
    estado.set("modo_salvo", modo_trabalho)

    rotulo_uploader = (
        _tr("uploader_sensores")
        if modo_trabalho == _MODO_SENSORES
        else _tr("uploader_opv")
    )
    entrada = painel_entrada(
        "iv",
        rotulo_uploader,
        tipos=TIPOS_UPLOAD,
        multiplos=True,
        key_uploader=estado.key("uploader"),
    )

    if entrada.vazia:
        _podar_estado_iv(estado, modo_ativo=modo_trabalho, limpar_series=True)
        with st.expander(_tr("expander_previa"), expanded=False):
            if modo_trabalho == _MODO_SENSORES:
                st.caption(_tr("previa_sensores"))
            else:
                st.caption(_tr("previa_opv"))
        msg_sem_dados(_tr("sem_dados_inicial"))
        return

    # 1) Leitura inicial universal (com fallback automático para Keithley legado)
    curvas_lidas: List[CurvaIVCarregada] = []
    for arq in entrada.arquivos:
        try:
            curva = ler_arquivo_iv_universal(
                arq.getvalue(),
                nome_arquivo=str(arq.name),
                opcoes=entrada.opcoes,
            )
            curvas_lidas.append(curva)
        except Exception as exc:  # noqa: BLE001
            msg_erro_leitura(str(arq.name), exc, contexto=_tr("ctx_arquivo_iv"))

    if not curvas_lidas:
        _podar_estado_iv(estado, modo_ativo=modo_trabalho, limpar_series=True)
        return

    if entrada.slot_diag is not None:
        exibir_diagnostico_leitura(entrada.slot_diag, curvas_lidas[0].meta_leitura, curvas_lidas[0].nome_arquivo)

    # 2) Override opcional de colunas e unidade de entrada (útil para planilhas atípicas)
    assin_cols = _assinatura_colunas_arquivo(curvas_lidas)
    _podar_estado_iv(estado, assin_cols_ativa=assin_cols, modo_ativo=modo_trabalho)
    cols_disp_ref = list(curvas_lidas[0].colunas_numericas)
    with st.expander(_tr("expander_mapeamento"), expanded=False):
        st.caption(
            _tr(
                "detectado_automaticamente",
                col_v=curvas_lidas[0].col_v_origem,
                fator_v=f"{curvas_lidas[0].fator_v_origem:g}",
                col_i=curvas_lidas[0].col_i_origem,
                fator_i=f"{curvas_lidas[0].fator_i_origem:g}",
                parser=curvas_lidas[0].origem_parser,
            )
        )
        rotulo_auto = _tr("automatico")

        def _fmt_auto(opcao: str) -> str:
            return rotulo_auto if opcao == "Automático" else str(opcao)

        m1, m2, m3, m4 = st.columns(4)
        op_v = ["Automático"] + cols_disp_ref
        op_i = ["Automático"] + cols_disp_ref
        col_v_ovr = m1.selectbox(_tr("coluna_tensao"), op_v, index=0, format_func=_fmt_auto, key=estado.key("ovr_col_v", assin_cols))
        col_i_ovr = m2.selectbox(_tr("coluna_corrente"), op_i, index=0, format_func=_fmt_auto, key=estado.key("ovr_col_i", assin_cols))
        unid_v_in = m3.selectbox(_tr("unidade_entrada_v"), ["Automático"] + list(FATOR_ENTRADA_TENSAO.keys()), index=0, format_func=_fmt_auto, key=estado.key("ovr_uv"))
        unid_i_in = m4.selectbox(_tr("unidade_entrada_i"), ["Automático"] + list(FATOR_ENTRADA_CORRENTE.keys()), index=0, format_func=_fmt_auto, key=estado.key("ovr_ui"))

    if col_v_ovr != "Automático" or col_i_ovr != "Automático" or unid_v_in != "Automático" or unid_i_in != "Automático":
        fv_ovr = FATOR_ENTRADA_TENSAO.get(unid_v_in) if unid_v_in != "Automático" else None
        fi_ovr = FATOR_ENTRADA_CORRENTE.get(unid_i_in) if unid_i_in != "Automático" else None
        cv_arg = None if col_v_ovr == "Automático" else col_v_ovr
        ci_arg = None if col_i_ovr == "Automático" else col_i_ovr
        re_lidas: List[CurvaIVCarregada] = []
        for arq in entrada.arquivos:
            curva_re = executar_com_aviso_ui(
                ler_arquivo_iv_universal,
                arq.getvalue(),
                nome_arquivo=str(arq.name),
                opcoes=entrada.opcoes,
                col_v=cv_arg,
                col_i=ci_arg,
                fator_v_override=fv_ovr,
                fator_i_override=fi_ovr,
                contexto=_tr("ctx_remapeamento", arquivo=arq.name),
                fallback=None,
            )
            if curva_re is not None:
                re_lidas.append(curva_re)
        if not re_lidas:
            _podar_estado_iv(estado, assin_cols_ativa=assin_cols, modo_ativo=modo_trabalho, limpar_series=True)
            return
        curvas_lidas = re_lidas

    # 3) Parâmetros físicos e estilo visual por modo (sem st.sidebar)
    kw_geom: Dict[str, Any] = {"fator_geom": None, "espessura_cm": None, "area_cm2": None}
    if modo_trabalho == _MODO_SENSORES:
        with st.expander(_tr("expander_parametros"), expanded=True):
            c1, c2, c3, c4 = st.columns(4)
            legenda_grupo_iv = ""
            if len(curvas_lidas) > 1:
                legenda_padrao = sugerir_nome_grupo_iv(
                    [c.nome_arquivo for c in curvas_lidas],
                    fallback=curvas_lidas[0].metadados.amostra or "Amostra",
                )
                _resolver_label_auto(estado, "leg", "leg_auto", legenda_padrao)
                legenda_grupo_iv = c1.text_input(_tr("nome_grupo"), key=estado.key("leg"))
            else:
                c1.caption(_tr("rotulo_cor_abaixo"))
            opcoes_unid_v_sens = list(UNIDADES_TENSAO.keys())
            opcoes_unid_i_sens = ["µA", "mA", "nA", "A"]
            unid_v = c2.selectbox(
                _tr("unidade_tensao"),
                opcoes_unid_v_sens,
                index=obter_indice_opcao_sessao(st.session_state, "iv_dc", "unid_v", opcoes_unid_v_sens, 0),
                key=estado.key("unid_v"),
            )
            unid_i = c3.selectbox(
                _tr("unidade_corrente"),
                opcoes_unid_i_sens,
                index=obter_indice_opcao_sessao(st.session_state, "iv_dc", "unid_i", opcoes_unid_i_sens, 0),
                key=estado.key("unid_i"),
            )
            usar_j = c4.checkbox(
                _tr("plotar_jv"),
                value=obter_bool_sessao(st.session_state, "iv_dc", "usar_j", False),
                key=estado.key("usar_j"),
            )
            salvar_param_sessao(st.session_state, "iv_dc", "unid_v", str(unid_v))
            salvar_param_sessao(st.session_state, "iv_dc", "unid_i", str(unid_i))
            salvar_param_sessao(st.session_state, "iv_dc", "usar_j", bool(usar_j))

            area_cm2: Optional[float] = None
            if usar_j:
                area_cm2 = float(
                    st.number_input(
                        _tr("area_ativa_j"),
                        min_value=1e-9,
                        max_value=1e5,
                        value=float(
                            obter_numero_sessao(
                                st.session_state,
                                "iv_dc",
                                "area_j_cm2",
                                0.10,
                                min_val=1e-9,
                                max_val=1e5,
                                tipo=float,
                            )
                        ),
                        step=0.01,
                        format="%.5f",
                        key=estado.key("area_j_cm2"),
                    )
                )
                salvar_param_sessao(st.session_state, "iv_dc", "area_j_cm2", area_cm2)
            rotulo_unid_y = f"{unid_i}/cm²" if area_cm2 is not None else unid_i

            g1, g2, g3 = st.columns([1.2, 1.0, 1.0])
            opcoes_modo_geom = [
                "Fator Geométrico k (m⁻¹)",
                "Espessura L e Área A (cm / cm²)",
                "Sem geometria (apenas R e G)",
            ]
            rotulos_geom = {
                opcoes_modo_geom[0]: _tr("geom_fator"),
                opcoes_modo_geom[1]: _tr("geom_espessura"),
                opcoes_modo_geom[2]: _tr("geom_sem"),
            }
            modo_geom = g1.selectbox(
                _tr("geometria"),
                opcoes_modo_geom,
                format_func=lambda o: rotulos_geom.get(o, o),
                index=obter_indice_opcao_sessao(st.session_state, "iv_dc", "modo_geom", opcoes_modo_geom, 0),
                key=estado.key("modo_geom"),
            )
            salvar_param_sessao(st.session_state, "iv_dc", "modo_geom", str(modo_geom))
            fator_geom_meta = 5.1
            if modo_geom.startswith("Fator Geométrico"):
                fator_geom = float(
                    g2.number_input(
                        _tr("geom_fator"),
                        min_value=0.0001,
                        max_value=1e7,
                        value=float(
                            obter_numero_sessao(
                                st.session_state,
                                "iv_dc",
                                "k_geom",
                                5.1000,
                                min_val=0.0001,
                                max_val=1e7,
                                tipo=float,
                            )
                        ),
                        step=0.1,
                        format="%.4f",
                        help=_tr("ajuda_fator_geom"),
                        key=estado.key("k_geom"),
                    )
                )
                salvar_param_sessao(st.session_state, "iv_dc", "k_geom", fator_geom)
                kw_geom["fator_geom"] = fator_geom
                fator_geom_meta = fator_geom
            elif modo_geom.startswith("Espessura L"):
                esp_cm = float(
                    g2.number_input(
                        _tr("espessura_l"),
                        min_value=1e-7,
                        max_value=100.0,
                        value=float(
                            obter_numero_sessao(
                                st.session_state,
                                "iv_dc",
                                "esp_cm",
                                0.01,
                                min_val=1e-7,
                                max_val=100.0,
                                tipo=float,
                            )
                        ),
                        format="%.5f",
                        key=estado.key("esp_cm"),
                    )
                )
                area_geom_cm2 = float(
                    g3.number_input(
                        _tr("area_transversal"),
                        min_value=1e-7,
                        max_value=1e4,
                        value=float(
                            obter_numero_sessao(
                                st.session_state,
                                "iv_dc",
                                "area_geom_cm2",
                                0.10,
                                min_val=1e-7,
                                max_val=1e4,
                                tipo=float,
                            )
                        ),
                        format="%.5f",
                        key=estado.key("area_geom_cm2"),
                    )
                )
                salvar_param_sessao(st.session_state, "iv_dc", "esp_cm", esp_cm)
                salvar_param_sessao(st.session_state, "iv_dc", "area_geom_cm2", area_geom_cm2)
                kw_geom["espessura_cm"] = esp_cm
                kw_geom["area_cm2"] = area_geom_cm2
                fator_geom_meta = (esp_cm / area_geom_cm2) * 100.0

            st.markdown(f"**{_tr('modos_ativos')}:**")
            ma1, ma2, ma3, ma4, ma5 = st.columns([0.95, 1.05, 1.05, 1.05, 0.85])
            ativar_linear = ma1.checkbox(_tr("chk_linear"), value=True, key=estado.key("mod_lin"))
            ativar_semilog = ma2.checkbox(_tr("chk_semilog"), value=False, key=estado.key("mod_log"))
            ativar_histerese_aba = ma3.checkbox(_tr("chk_histerese"), value=False, key=estado.key("mod_hist"))
            ativar_diff_res = ma4.checkbox(_tr("didv_residuo"), value=False, key=estado.key("mod_diff_res"))
            v0_retif = float(
                ma5.number_input(
                    _tr("v0_retificacao"),
                    min_value=1e-4,
                    max_value=1000.0,
                    value=float(
                        obter_numero_sessao(
                            st.session_state,
                            "iv_dc",
                            "v0_retif",
                            1.0,
                            min_val=1e-4,
                            max_val=1000.0,
                            tipo=float,
                        )
                    ),
                    step=0.1,
                    disabled=not ativar_semilog,
                    key=estado.key("v0_retif"),
                )
            )
            salvar_param_sessao(st.session_state, "iv_dc", "v0_retif", v0_retif)

            c5, c6, c7, c8 = st.columns(4)
            opcoes_modo_hist = [
                "Curva Média Consolidada (Ida + Volta)",
                "Separar Ida (ΔV > 0) e Volta (ΔV < 0) — Histerese",
                "Apenas Ramo de Ida (ΔV > 0)",
                "Apenas Ramo de Volta (ΔV < 0)",
            ]
            rotulos_hist = {
                opcoes_modo_hist[0]: _tr("trat_media"),
                opcoes_modo_hist[1]: _tr("trat_separar"),
                opcoes_modo_hist[2]: _tr("trat_ida"),
                opcoes_modo_hist[3]: _tr("trat_volta"),
            }
            modo_varredura = c5.selectbox(
                _tr("tratamento_linear"),
                options=opcoes_modo_hist,
                format_func=lambda o: rotulos_hist.get(o, o),
                index=obter_indice_opcao_sessao(st.session_state, "iv_dc", "modo_hist", opcoes_modo_hist, 0),
                key=estado.key("modo_hist"),
            )
            salvar_param_sessao(st.session_state, "iv_dc", "modo_hist", str(modo_varredura))
            rotulos_fmt = {
                "Notação Científica (Ω)": _tr("fmt_cientifica_ohm"),
                "Notação Científica × 10⁻⁶ S/m": _tr("fmt_cientifica_micro"),
                "Notação Científica Automática (S/m)": _tr("fmt_cientifica_auto"),
            }
            fmt_res_sel = c6.selectbox(
                _tr("formato_resistencia"),
                ["Notação Científica (Ω)", "kΩ", "MΩ", "Ω", "GΩ"],
                index=0,
                format_func=lambda o: rotulos_fmt.get(o, o),
                key=estado.key("fmt_r"),
            )
            fmt_cond_sel = c7.selectbox(
                _tr("formato_condutividade"),
                [
                    "Notação Científica × 10⁻⁶ S/m",
                    "Notação Científica Automática (S/m)",
                    "S/m",
                    "S/cm",
                    "µS/m",
                    "mS/m",
                ],
                index=0,
                format_func=lambda o: rotulos_fmt.get(o, o),
                key=estado.key("fmt_sig"),
            )
            rotulos_erro = {
                "Barras de Erro (Padrão Origin)": _tr("erro_barras"),
                "Banda Sombreada": _tr("erro_banda"),
                "Apenas Pontos Médios": _tr("erro_pontos"),
            }
            estilo_erro_iv = c8.selectbox(
                _tr("representacao_erro"),
                ["Barras de Erro (Padrão Origin)", "Banda Sombreada", "Apenas Pontos Médios"],
                index=0,
                format_func=lambda o: rotulos_erro.get(o, o),
                key=estado.key("est_err"),
            )

            default_xlab = _tr("eixo_voltagem", unidade=unid_v)
            default_ylab = (
                _tr("eixo_densidade_corrente", unidade=rotulo_unid_y)
                if area_cm2 is not None
                else _tr("eixo_corrente", unidade=rotulo_unid_y)
            )
            _resolver_label_auto(estado, "xlab", "xlab_auto", default_xlab)
            _resolver_label_auto(estado, "ylab", "ylab_auto", default_ylab)

            c9, c10, c11, c13 = st.columns([1.25, 1.25, 1.0, 0.9])
            xlabel_iv = c9.text_input(_tr("rotulo_eixo_x"), key=estado.key("xlab"))
            ylabel_iv = c10.text_input(_tr("rotulo_eixo_y"), key=estado.key("ylab"))
            n_pts_iv = int(c11.slider(_tr("pontos_interpolados"), 25, 250, 100, key=estado.key("npts")))
            cor_volta_or_fit = c13.color_picker(
                _tr("cor_volta") if "Separar" in modo_varredura else _tr("cor_fit"),
                value="#1F618D" if "Separar" in modo_varredura else "#E60000",
                key=estado.key("cor_sec"),
            )

            c14, c15, c16, c17 = st.columns(4)
            eixos_zero_iv = c14.checkbox(_tr("cruzar_eixos"), value=True, key=estado.key("zero_ax"))
            mostrar_indiv_iv = c15.checkbox(_tr("mostrar_individuais"), value=False, key=estado.key("show_ind"))
            mostrar_r2_iv = c16.checkbox(_tr("exibir_r2"), value=False, key=estado.key("show_r2"))
            limites_manuais_iv = c17.checkbox(_tr("definir_limites"), value=False, key=estado.key("man_lim"))

            cfg_efetivo = seletor_preset_ui(cfg_plot, estado, mostrar_paleta=True)

        if not (ativar_linear or ativar_semilog or ativar_histerese_aba or ativar_diff_res):
            msg_aviso(_tr("aviso_ative_modo"))
            return
    else:
        with st.expander(_tr("expander_opv"), expanded=True):
            op1, op2, op3, op4, op5 = st.columns([1.0, 0.75, 1.05, 0.8, 0.9])
            opcoes_area_opv = list(UNIDADES_AREA_PV.keys())
            opcoes_irr_opv = list(UNIDADES_IRRADIANCIA_PV.keys())
            opcoes_v_opv = list(UNIDADES_TENSAO.keys())
            area_opv_val = float(
                op1.number_input(
                    _tr("area_ativa"),
                    min_value=1e-7,
                    max_value=1e5,
                    value=float(
                        obter_numero_sessao(
                            st.session_state,
                            "iv_dc",
                            "opv_area_val",
                            0.10,
                            min_val=1e-7,
                            max_val=1e5,
                            tipo=float,
                        )
                    ),
                    step=0.01,
                    format="%.5f",
                    key=estado.key("opv_area_val"),
                )
            )
            area_opv_unid = op2.selectbox(
                _tr("unid_area"),
                opcoes_area_opv,
                index=obter_indice_opcao_sessao(st.session_state, "iv_dc", "opv_area_unid", opcoes_area_opv, 0),
                key=estado.key("opv_area_unid"),
            )
            irr_opv_val = float(
                op3.number_input(
                    _tr("irradiancia_am"),
                    min_value=1e-4,
                    max_value=1e6,
                    value=float(
                        obter_numero_sessao(
                            st.session_state,
                            "iv_dc",
                            "opv_irr_val",
                            float(IRRADIANCIA_AM15G_MW_CM2),
                            min_val=1e-4,
                            max_val=1e6,
                            tipo=float,
                        )
                    ),
                    step=5.0,
                    format="%.3f",
                    key=estado.key("opv_irr_val"),
                )
            )
            irr_opv_unid = op4.selectbox(
                _tr("unid_irradiancia"),
                opcoes_irr_opv,
                index=obter_indice_opcao_sessao(st.session_state, "iv_dc", "opv_irr_unid", opcoes_irr_opv, 0),
                key=estado.key("opv_irr_unid"),
            )
            unid_v = op5.selectbox(
                _tr("unidade_tensao"),
                opcoes_v_opv,
                index=obter_indice_opcao_sessao(st.session_state, "iv_dc", "opv_unid_v", opcoes_v_opv, 0),
                key=estado.key("opv_unid_v"),
            )
            salvar_param_sessao(st.session_state, "iv_dc", "opv_area_val", area_opv_val)
            salvar_param_sessao(st.session_state, "iv_dc", "opv_area_unid", str(area_opv_unid))
            salvar_param_sessao(st.session_state, "iv_dc", "opv_irr_val", irr_opv_val)
            salvar_param_sessao(st.session_state, "iv_dc", "opv_irr_unid", str(irr_opv_unid))
            salvar_param_sessao(st.session_state, "iv_dc", "opv_unid_v", str(unid_v))

            area_opv_cm2 = executar_com_aviso_ui(
                converter_area_para_cm2,
                area_opv_val,
                area_opv_unid,
                contexto=_tr("ctx_conv_area"),
                fallback=None,
            )
            irr_opv_mw_cm2 = executar_com_aviso_ui(
                converter_irradiancia_para_mw_cm2,
                irr_opv_val,
                irr_opv_unid,
                contexto=_tr("ctx_conv_irradiancia"),
                fallback=None,
            )

            algum_j_auto = any(getattr(c, "entrada_eh_densidade_j", False) for c in curvas_lidas)
            unid_j_padrao = next(
                (getattr(c, "unidade_j_origem", None) for c in curvas_lidas if getattr(c, "unidade_j_origem", None)),
                "mA/cm²",
            )
            op_t1, op_t2 = st.columns([1.65, 1.0])
            opcoes_tipo_entrada_opv = [
                "Automático (detectar cabeçalho I vs. J)",
                "Corrente I (dividir pela área ativa)",
                "Já em Densidade de Corrente J (não dividir pela área)",
            ]
            rotulos_tipo = {
                opcoes_tipo_entrada_opv[0]: _tr("tipo_auto"),
                opcoes_tipo_entrada_opv[1]: _tr("tipo_corrente"),
                opcoes_tipo_entrada_opv[2]: _tr("tipo_densidade"),
            }
            tipo_entrada_opv = op_t1.selectbox(
                _tr("grandeza_arquivo"),
                opcoes_tipo_entrada_opv,
                format_func=lambda o: rotulos_tipo.get(o, o),
                index=obter_indice_opcao_sessao(
                    st.session_state,
                    "iv_dc",
                    "opv_tipo_entrada",
                    opcoes_tipo_entrada_opv,
                    0,
                ),
                key=estado.key("opv_tipo_entrada"),
            )
            salvar_param_sessao(st.session_state, "iv_dc", "opv_tipo_entrada", str(tipo_entrada_opv))
            if tipo_entrada_opv.startswith("Automático"):
                entrada_eh_j_opv: Optional[bool] = None
            elif tipo_entrada_opv.startswith("Corrente I"):
                entrada_eh_j_opv = False
            else:
                entrada_eh_j_opv = True

            opcoes_unid_j = list(UNIDADES_J_PV.keys())
            idx_unid_j = opcoes_unid_j.index(unid_j_padrao) if unid_j_padrao in opcoes_unid_j else 0
            unid_j_opv = op_t2.selectbox(
                _tr("unidade_j"),
                opcoes_unid_j,
                index=idx_unid_j,
                disabled=(entrada_eh_j_opv is False or (entrada_eh_j_opv is None and not algum_j_auto)),
                key=estado.key("opv_unid_j_in"),
            )

            op6, op7, op8, op9 = st.columns([1.2, 1.0, 1.0, 1.0])
            opcoes_ramo_opv = ["Consolidado (Ida + Volta)", "Apenas Ida (ΔV > 0)", "Apenas Volta (ΔV < 0)"]
            rotulos_ramo = {
                opcoes_ramo_opv[0]: _tr("ramo_consolidado"),
                opcoes_ramo_opv[1]: _tr("ramo_apenas_ida"),
                opcoes_ramo_opv[2]: _tr("ramo_apenas_volta"),
            }
            ramo_opv = op6.selectbox(
                _tr("ramo_analisado"),
                opcoes_ramo_opv,
                format_func=lambda o: rotulos_ramo.get(o, o),
                index=obter_indice_opcao_sessao(st.session_state, "iv_dc", "opv_ramo", opcoes_ramo_opv, 0),
                key=estado.key("opv_ramo"),
            )
            inv_j_opv = op7.checkbox(
                _tr("inverter_sinal"),
                value=obter_bool_sessao(st.session_state, "iv_dc", "opv_inv_j", False),
                key=estado.key("opv_inv_j"),
            )
            salvar_param_sessao(st.session_state, "iv_dc", "opv_ramo", str(ramo_opv))
            salvar_param_sessao(st.session_state, "iv_dc", "opv_inv_j", bool(inv_j_opv))
            destacar_mpp = op8.checkbox(_tr("destacar_mpp"), value=True, key=estado.key("opv_dest_mpp"))
            eixos_zero_opv = op9.checkbox(_tr("cruzar_eixos"), value=True, key=estado.key("opv_eixos_zero"))

            default_xlab_opv = _tr("eixo_tensao", unidade=unid_v)
            default_ylab_opv = _tr("eixo_densidade_corrente", unidade="mA/cm²")
            _resolver_label_auto(estado, "opv_xlab", "opv_xlab_auto", default_xlab_opv)
            _resolver_label_auto(estado, "opv_ylab", "opv_ylab_auto", default_ylab_opv)

            op10, op11, op12, op13, op14 = st.columns([1.25, 1.25, 0.9, 0.95, 0.95])
            xlabel_opv = op10.text_input(_tr("rotulo_eixo_x"), key=estado.key("opv_xlab"))
            ylabel_opv = op11.text_input(_tr("rotulo_eixo_y"), key=estado.key("opv_ylab"))
            limites_manuais_opv = op12.checkbox(_tr("limites_manuais"), value=False, key=estado.key("opv_man_lim"))
            mostrar_pv = op13.checkbox(_tr("plotar_pv"), value=True, key=estado.key("opv_show_pv"))
            mostrar_semilog_opv = op14.checkbox(_tr("plotar_logj"), value=True, key=estado.key("opv_show_semilog"))

            cfg_efetivo = seletor_preset_ui(cfg_plot, estado, mostrar_paleta=True)

    usar_virgula = bool(cfg_efetivo.get("usar_virgula", True))
    if modo_trabalho == _MODO_OPV and (area_opv_cm2 is None or irr_opv_mw_cm2 is None):
        return

    # 4) Diagnóstico individual por arquivo & filtro de amostras
    nomes_can_lidos = _extrair_nomes_canonicos_iv([c.nome_arquivo for c in curvas_lidas])
    amostras_lidas: List[Dict[str, Any]] = []
    for c, nome_can in zip(curvas_lidas, nomes_can_lidos):
        fit_ind = executar_com_aviso_ui(
            ajustar_regime_ohmico,
            c.df["Voltage"].to_numpy(dtype=float),
            c.df["Current"].to_numpy(dtype=float),
            contexto=_tr("ctx_diagnostico", arquivo=c.nome_arquivo),
            fallback=None,
            **kw_geom,
        )
        if fit_ind is None:
            continue
        amostras_lidas.append(
            {
                "nome": c.nome_arquivo,
                "nome_canonico": nome_can,
                "df": c.df,
                "curva": c,
                "slope": fit_ind["slope"],
                "R_kOhm": fit_ind["r_ohms"] / 1e3,
                "sigma_Sm": fit_ind["sigma_sm"],
                "R2": fit_ind["r2"],
                "tem_histerese": bool(c.df.attrs.get("tem_histerese", False)),
            }
        )

    if not amostras_lidas:
        _podar_estado_iv(estado, assin_cols_ativa=assin_cols, modo_ativo=modo_trabalho, limpar_series=True)
        return

    avisos_unicos_iv: List[str] = []
    for item_av in amostras_lidas:
        for txt_av in getattr(item_av["curva"], "avisos", ()):
            if txt_av not in avisos_unicos_iv:
                avisos_unicos_iv.append(txt_av)
                msg_aviso(txt_av)

    assin_arqs = hashlib.sha1(
        "|".join(f"{a['nome_canonico']}:{len(a['df'])}" for a in amostras_lidas).encode("utf-8")
    ).hexdigest()[:10]
    _podar_estado_iv(estado, assin_cols_ativa=assin_cols, assin_arqs_ativa=assin_arqs, modo_ativo=modo_trabalho)

    df_diag_iv = pd.DataFrame(
        [
            {
                "Arquivo": a["nome"],
                "Parser": a["curva"].origem_parser,
                "Colunas (V / I)": f"{a['curva'].col_v_origem} / {a['curva'].col_i_origem}",
                "Ciclo Ida/Volta": _tr("sim") if a["tem_histerese"] else _tr("rampa_unica"),
                "Condutância (S)": f"{a['slope']:.3e}" if np.isfinite(a["slope"]) else "—",
                "Resistência (kΩ)": round(a["R_kOhm"], 3) if np.isfinite(a["R_kOhm"]) else np.nan,
                "Condutividade (S/m)": f"{a['sigma_Sm']:.3e}" if np.isfinite(a["sigma_Sm"]) else "—",
                "R² Linear": round(a["R2"], 5) if np.isfinite(a["R2"]) else np.nan,
            }
            for a in amostras_lidas
        ]
    )

    colunas_diag = {
        "Série": _tr("col_serie"),
        "Arquivo": _tr("col_arquivo"),
        "Colunas (V / I)": _tr("col_colunas"),
        "Ciclo Ida/Volta": _tr("ciclo_ida_volta"),
        "Condutância (S)": _tr("col_condutancia"),
        "Resistência (kΩ)": _tr("col_resistencia"),
        "Condutividade (S/m)": _tr("col_condutividade"),
        "R² Linear": _tr("col_r2"),
    }

    with st.expander(
        _tr("expander_diagnostico"),
        expanded=len(amostras_lidas) > 1,
    ):
        st.dataframe(df_diag_iv, use_container_width=True, hide_index=True, column_config=colunas_diag)

        nomes_disp = [a["nome"] for a in amostras_lidas]
        selecionados_iv = st.multiselect(
            _tr("arquivos_incluidos"),
            options=nomes_disp,
            default=nomes_disp,
            key=estado.key("sel_files", assin_arqs),
        )

        if modo_trabalho == _MODO_SENSORES:
            res_vals = [
                a["R_kOhm"]
                for a in amostras_lidas
                if a["nome"] in selecionados_iv and np.isfinite(a["R_kOhm"]) and a["R_kOhm"] > 0
            ]
            if len(res_vals) >= 2 and (max(res_vals) / min(res_vals)) > 1.5:
                msg_aviso(
                    _tr(
                        "aviso_dispersao_r",
                        maior=f"{max(res_vals):.2f}",
                        razao=f"{max(res_vals) / min(res_vals):.2f}",
                        menor=f"{min(res_vals):.2f}",
                    )
                )

    ativas = [a for a in amostras_lidas if a["nome"] in selecionados_iv]
    if not ativas:
        _podar_estado_iv(
            estado,
            assin_cols_ativa=assin_cols,
            assin_arqs_ativa=assin_arqs,
            modo_ativo=modo_trabalho,
            limpar_series=True,
        )
        msg_sem_dados(_tr("selecione_arquivo"))
        return

    cfg_series_iv = render_controle_series(
        [a["nome_canonico"] for a in ativas],
        cfg_efetivo,
        _KEY_SERIES_IV,
        titulo=_tr("titulo_series"),
    )
    ativas_ord = aplicar_config_series_iv(ativas, cfg_series_iv)
    if not ativas_ord:
        _podar_estado_iv(
            estado,
            assin_cols_ativa=assin_cols,
            assin_arqs_ativa=assin_arqs,
            modo_ativo=modo_trabalho,
            limpar_series=True,
        )
        return

    df_diag_ativas = pd.DataFrame(
        [
            {
                "Série": a["label"],
                "Arquivo": a["nome"],
                "Parser": a["curva"].origem_parser,
                "Colunas (V / I)": f"{a['curva'].col_v_origem} / {a['curva'].col_i_origem}",
                "Ciclo Ida/Volta": _tr("sim") if a["tem_histerese"] else _tr("rampa_unica"),
                "Condutância (S)": f"{a['slope']:.3e}" if np.isfinite(a["slope"]) else "—",
                "Resistência (kΩ)": round(a["R_kOhm"], 3) if np.isfinite(a["R_kOhm"]) else np.nan,
                "Condutividade (S/m)": f"{a['sigma_Sm']:.3e}" if np.isfinite(a["sigma_Sm"]) else "—",
                "R² Linear": round(a["R2"], 5) if np.isfinite(a["R2"]) else np.nan,
            }
            for a in ativas_ord
        ]
    )

    v_global_min = float(min(a["df"]["Voltage"].min() for a in ativas_ord))
    v_global_max = float(max(a["df"]["Voltage"].max() for a in ativas_ord))
    if v_global_max <= v_global_min:
        msg_aviso(_tr("aviso_tensao_constante"))
        return

    v_min_lim = float(round(v_global_min, 4))
    v_max_lim = float(round(v_global_max, 4))
    if v_max_lim <= v_min_lim:
        v_min_lim, v_max_lim = v_global_min, v_global_max
    chave_v_range = estado.key("v_range")
    if chave_v_range in st.session_state:
        prev_v = st.session_state[chave_v_range]
        if isinstance(prev_v, (tuple, list)) and len(prev_v) == 2:
            try:
                p0, p1 = float(prev_v[0]), float(prev_v[1])
                c0 = float(min(max(p0, v_min_lim), v_max_lim))
                c1 = float(min(max(p1, v_min_lim), v_max_lim))
                st.session_state[chave_v_range] = (c0, c1) if c1 > c0 else (v_min_lim, v_max_lim)
            except (TypeError, ValueError):
                st.session_state[chave_v_range] = (v_min_lim, v_max_lim)
        else:
            st.session_state[chave_v_range] = (v_min_lim, v_max_lim)

    kwargs_sl_v: Dict[str, Any] = {
        "min_value": v_min_lim,
        "max_value": v_max_lim,
        "key": chave_v_range,
    }
    if chave_v_range not in st.session_state:
        kwargs_sl_v["value"] = (v_min_lim, v_max_lim)
    v_min_sel, v_max_sel = st.slider(
        _tr("intervalo_tensao"),
        **kwargs_sl_v,
    )
    if v_max_sel <= v_min_sel:
        msg_aviso(_tr("aviso_intervalo_v"))
        return

    if modo_trabalho == _MODO_OPV:
        _render_modo_opv(
            estado=estado,
            cfg_efetivo=cfg_efetivo,
            coletor=coletor,
            ativas_ord=ativas_ord,
            df_diag_ativas=df_diag_ativas,
            v_min_sel=v_min_sel,
            v_max_sel=v_max_sel,
            unid_v=unid_v,
            area_opv_cm2=area_opv_cm2,
            area_opv_val=area_opv_val,
            area_opv_unid=area_opv_unid,
            irr_opv_mw_cm2=irr_opv_mw_cm2,
            irr_opv_val=irr_opv_val,
            irr_opv_unid=irr_opv_unid,
            ramo_opv=ramo_opv,
            inv_j_opv=inv_j_opv,
            entrada_eh_j_opv=entrada_eh_j_opv,
            unid_j_opv=unid_j_opv,
            tipo_entrada_opv=tipo_entrada_opv,
            destacar_mpp=destacar_mpp,
            eixos_zero_opv=eixos_zero_opv,
            limites_manuais_opv=limites_manuais_opv,
            xlabel_opv=xlabel_opv,
            ylabel_opv=ylabel_opv,
            mostrar_pv=mostrar_pv,
            mostrar_semilog_opv=mostrar_semilog_opv,
            usar_virgula=usar_virgula,
            opcoes_parser=entrada.opcoes,
        )
        return

    cor_principal_iv = ativas_ord[0]["color"]
    if "Separar" in modo_varredura:
        cor_volta_ef = cor_volta_or_fit
    else:
        cor_pal_1 = cor_da_paleta(1, cfg_efetivo)
        cor_volta_ef = cor_pal_1 if str(cor_pal_1).upper() != str(cor_principal_iv).upper() else cor_da_paleta(2, cfg_efetivo)

    if len(ativas_ord) == 1:
        rotulo_principal_iv = ativas_ord[0]["label"]
        nome_canonico_reg = ativas_ord[0]["nome_canonico"]
    else:
        rotulo_principal_iv = legenda_grupo_iv.strip() or ativas_ord[0]["label"]
        nome_canonico_reg = (
            str(ativas_ord[0]["curva"].metadados.amostra or ativas_ord[0]["nome_canonico"]).strip()
            or ativas_ord[0]["nome_canonico"]
        )

    v_grid = np.linspace(v_min_sel, v_max_sel, n_pts_iv)
    correntes_ativas = np.concatenate([a["df"]["Current"].to_numpy(dtype=float) for a in ativas_ord])
    correntes_fin = correntes_ativas[np.isfinite(correntes_ativas)]
    i_pico_a = float(np.max(np.abs(correntes_fin))) if len(correntes_fin) > 0 else float("nan")
    val_pico_y = (
        float(converter_eixo_y(np.array([i_pico_a]), unidade_corrente=unid_i, area_cm2=area_cm2)[0][0])
        if np.isfinite(i_pico_a)
        else "—"
    )
    linha_metricas(
        [
            (_tr("arquivos_ativos"), len(ativas_ord)),
            (_tr("faixa_v"), _tr("intervalo_a", inicio=fmt_num(v_min_sel, 2, usar_virgula), fim=fmt_num(v_max_sel, 2, usar_virgula))),
            (_tr("pico", grandeza="J" if area_cm2 else "I", unidade=rotulo_unid_y), val_pico_y),
            (_tr("ciclo_ida_volta"), _tr("sim") if any(a["tem_histerese"] for a in ativas_ord) else _tr("rampa")),
        ],
        usar_virgula=usar_virgula,
        casas=3,
    )

    # 5) Renderização dos modos ativos em abas (ou direto se apenas 1 modo)
    aba_linear = _tr("aba_linear")
    aba_semilog = _tr("aba_semilog")
    aba_histerese = _tr("aba_histerese")
    aba_diff = _tr("aba_diff")
    modos_ativos: List[str] = []
    if ativar_linear:
        modos_ativos.append(aba_linear)
    if ativar_semilog:
        modos_ativos.append(aba_semilog)
    if ativar_histerese_aba:
        modos_ativos.append(aba_histerese)
    if ativar_diff_res:
        modos_ativos.append(aba_diff)

    res_linear: Optional[Dict[str, Any]] = None
    res_semilog: Optional[Dict[str, Any]] = None
    res_hist: Optional[Dict[str, Any]] = None
    res_diff_res: Optional[Dict[str, Any]] = None

    if len(modos_ativos) == 1:
        containers = {modos_ativos[0]: st.container()}
    else:
        abas = st.tabs(modos_ativos)
        containers = dict(zip(modos_ativos, abas))

    if ativar_linear:
        with containers[aba_linear]:
            res_linear = _render_aba_linear(
                estado=estado,
                cfg_efetivo=cfg_efetivo,
                coletor=coletor,
                ativas=ativas_ord,
                v_grid=v_grid,
                v_min_sel=v_min_sel,
                v_max_sel=v_max_sel,
                n_pts_iv=n_pts_iv,
                legenda_iv=rotulo_principal_iv,
                nome_canonico_reg=nome_canonico_reg,
                unid_v=unid_v,
                unid_i=unid_i,
                area_cm2=area_cm2,
                rotulo_unid_y=rotulo_unid_y,
                modo_varredura=modo_varredura,
                kw_geom=kw_geom,
                fator_geom_meta=fator_geom_meta,
                fmt_res_sel=fmt_res_sel,
                fmt_cond_sel=fmt_cond_sel,
                estilo_erro_iv=estilo_erro_iv,
                xlabel_iv=xlabel_iv,
                ylabel_iv=ylabel_iv,
                cor_pts_iv=cor_principal_iv,
                cor_volta_or_fit=cor_volta_or_fit,
                eixos_zero_iv=eixos_zero_iv,
                mostrar_indiv_iv=mostrar_indiv_iv,
                mostrar_r2_iv=mostrar_r2_iv,
                limites_manuais_iv=limites_manuais_iv,
                usar_virgula=usar_virgula,
            )

    if ativar_semilog:
        with containers[aba_semilog]:
            res_semilog = _render_aba_semilog(
                estado=estado,
                cfg_efetivo=cfg_efetivo,
                coletor=coletor,
                ativas=ativas_ord,
                v_min_sel=v_min_sel,
                v_max_sel=v_max_sel,
                legenda_iv=rotulo_principal_iv,
                nome_canonico_reg=nome_canonico_reg,
                unid_v=unid_v,
                unid_i=unid_i,
                area_cm2=area_cm2,
                rotulo_unid_y=rotulo_unid_y,
                v0_retif=v0_retif,
                cor_volta_ef=cor_volta_ef,
                usar_virgula=usar_virgula,
            )

    if ativar_histerese_aba:
        with containers[aba_histerese]:
            res_hist = _render_aba_histerese(
                estado=estado,
                cfg_efetivo=cfg_efetivo,
                coletor=coletor,
                ativas=ativas_ord,
                v_grid=v_grid,
                v_min_sel=v_min_sel,
                v_max_sel=v_max_sel,
                legenda_iv=rotulo_principal_iv,
                nome_canonico_reg=nome_canonico_reg,
                unid_v=unid_v,
                unid_i=unid_i,
                area_cm2=area_cm2,
                rotulo_unid_y=rotulo_unid_y,
                xlabel_iv=xlabel_iv,
                ylabel_iv=ylabel_iv,
                cor_ida=cor_principal_iv,
                cor_volta=cor_volta_ef,
                usar_virgula=usar_virgula,
            )

    if ativar_diff_res:
        with containers[aba_diff]:
            res_diff_res = _render_aba_diferencial_residuo(
                estado=estado,
                cfg_efetivo=cfg_efetivo,
                ativas=ativas_ord,
                v_grid=v_grid,
                v_min_sel=v_min_sel,
                v_max_sel=v_max_sel,
                legenda_iv=rotulo_principal_iv,
                unid_v=unid_v,
                unid_i=unid_i,
                area_cm2=area_cm2,
                rotulo_unid_y=rotulo_unid_y,
                kw_geom=kw_geom,
                separar_padrao=modo_varredura.startswith("Separar Ida"),
                cor_principal=cor_principal_iv,
                cor_volta=cor_volta_ef,
                usar_virgula=usar_virgula,
            )

    # 6) Exportação consolidada em `.zip` em memória (tabelas + curvas + todas as figuras ativas)
    st.divider()
    assinatura_zip = _montar_assinatura_zip_iv(
        ativas_ord,
        entrada.opcoes,
        cfg_efetivo,
        modo_trabalho,
        rotulo_principal_iv,
        cor_volta_or_fit,
        unid_v,
        unid_i,
        area_cm2,
        v_min_sel,
        v_max_sel,
        n_pts_iv,
        modo_varredura,
        modo_geom,
        fator_geom_meta,
        ativar_linear,
        ativar_semilog,
        ativar_histerese_aba,
        ativar_diff_res,
        v0_retif,
        xlabel_iv,
        ylabel_iv,
        estilo_erro_iv,
        fmt_res_sel,
        fmt_cond_sel,
        eixos_zero_iv,
        mostrar_indiv_iv,
        mostrar_r2_iv,
        limites_manuais_iv,
        st.session_state.get("idioma", DEFAULT_LOCALE),
    )

    def _construir_zip_iv() -> bytes:
        figuras_zip: Dict[str, Figure] = {}
        linhas_resumo: List[Dict[str, Any]] = []
        blocos_curvas: List[pd.DataFrame] = []
        tabelas_extras: Dict[str, pd.DataFrame] = {}

        try:
            if res_linear is not None:
                figuras_zip[res_linear["nome_fig"]] = res_linear["construtor_fig"]()
                linhas_resumo.extend(res_linear["resumo_linhas"])
                blocos_curvas.append(res_linear["df_curvas"])

            if res_semilog is not None:
                figuras_zip[res_semilog["nome_fig"]] = res_semilog["construtor_fig"]()
                ret = res_semilog["retificacao"]
                linhas_resumo.append(
                    {
                        "Série": f"{rotulo_principal_iv} ({_tr('serie_retificacao', v0=f'{v0_retif:g}')})",
                        "Razão_Retificação": ret.get("razao_retificacao"),
                        "log10_RR": ret.get("log10_rr"),
                        "I_+V0 (A)": ret.get("i_pos"),
                        "I_-V0 (A)": ret.get("i_neg"),
                    }
                )
                if not blocos_curvas:
                    blocos_curvas.append(res_semilog["df_curvas"])

            if res_hist is not None:
                figuras_zip[res_hist["nome_fig"]] = res_hist["construtor_fig"]()
                mh = res_hist["metricas"]
                linhas_resumo.append(
                    {
                        "Série": f"{rotulo_principal_iv} ({_tr('modo_histerese')})",
                        "Area_Histerese (W)": mh["area_histerese_w"],
                        "Abertura_Max (A)": mh["abertura_max_a"],
                        "V_Abertura_Max (V)": mh["v_abertura_max_v"],
                        "Desvio_Max (%)": mh["desvio_max_histerese_pct"],
                    }
                )
                if not blocos_curvas:
                    blocos_curvas.append(res_hist["df_curvas"])

            if res_diff_res is not None:
                if res_diff_res.get("construtor_fig_diff") is not None:
                    figuras_zip[res_diff_res["nome_fig_diff"]] = res_diff_res["construtor_fig_diff"]()
                if res_diff_res.get("construtor_fig_res") is not None:
                    figuras_zip[res_diff_res["nome_fig_res"]] = res_diff_res["construtor_fig_res"]()
                tabelas_extras["dados/condutancia_diferencial_didv.csv"] = res_diff_res["df_diff"]
                tabelas_extras["dados/residuo_linear_iv.csv"] = res_diff_res["df_res"]
                linhas_resumo.extend(res_diff_res["resumo_linhas"])
                if not blocos_curvas:
                    blocos_curvas.append(res_diff_res["df_diff"])

            df_resumo_out = pd.DataFrame(linhas_resumo) if linhas_resumo else df_diag_ativas
            df_curvas_out = blocos_curvas[0] if blocos_curvas else pd.concat([a["df"] for a in ativas_ord], ignore_index=True)

            return construir_pacote_zip_iv(
                cfg_efetivo,
                df_resumo=df_resumo_out,
                df_curvas=df_curvas_out,
                df_diagnostico=df_diag_ativas,
                figuras=figuras_zip,
                tabelas_extras=tabelas_extras,
                metadados={
                    "modulo": TITLE,
                    "modo_trabalho": modo_trabalho,
                    "amostra": rotulo_principal_iv,
                    "nome_canonico": nome_canonico_reg,
                    "arquivos": [a["nome"] for a in ativas_ord],
                    "nomes_canonicos": [a["nome_canonico"] for a in ativas_ord],
                    "rotulos_series": [a["label"] for a in ativas_ord],
                    "cores_series": {a["nome_canonico"]: a["color"] for a in ativas_ord},
                    "unid_v": unid_v,
                    "unid_i": rotulo_unid_y,
                    "area_cm2": area_cm2,
                    "v_min_V": v_min_sel,
                    "v_max_V": v_max_sel,
                },
            )
        except Exception:
            for fig_aberta in figuras_zip.values():
                plt.close(fig_aberta)
            raise

    render_botao_exportacao_zip(
        estado,
        cfg_efetivo,
        _construir_zip_iv,
        assinatura=assinatura_zip,
        nome_arquivo=f"Pacote_IxV_{nome_seguro_arquivo(rotulo_principal_iv)}.zip",
        label_gerar=_tr("gerar_zip_iv"),
        label_baixar=_tr("baixar_zip_iv"),
    )


def render(cfg_plot: dict) -> None:
    """Ponto de entrada do app.py: o corpo roda dentro da sessão de registro central de resultados."""
    with sessao_resultados(registro_central.TEC_IV, _ORIGEM_REGISTRO, cfg_plot, "iv_reg") as coletor:
        _render_corpo(cfg_plot, coletor)
