# -*- coding: utf-8 -*-
"""
addons/addon_it_transiente.py
Módulo 2: Resposta Dinâmica de Sensoriamento (I × t — Ciclos de Gás, Umidade e COVs)
  - Integrado ao extrair_keithley_it sem escalonamento oculto: seletor explícito da unidade
    de corrente bruta usando info_escala["unidade_sugerida"] exclusivamente como recomendação
  - Correção opcional de deriva de linha de base (Drift Linear / Polinomial / Âncoras Pré-Pulso)
  - Extração cinética completa por ciclo: Sensibilidade (ΔI/I₀ %), Tempo de Resposta (t90),
    Tempo de Recuperação (t_rec90) com interpolação sub-ponto e Taxa de Recuperação (%)
  - Cálculo e seleção de todos os CoVs (%) possíveis por bloco (entre ciclos e estabilidade de base/purga)
  - Descarte opcional/padrão do último ponto (bug de fim de aquisição), corte em 17 min e
    dois gráficos/análises: todos os ciclos (0–17 min) e sem o 1º ciclo.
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
    exportar_resultados_zip,
    namespace_estado,
    render_botao_exportacao_zip,
    seletor_preset_ui,
)
from core.i18n import DEFAULT_LOCALE, t
from core.it_core import (
    UNIDADES_FOTORESPOSTA_REGISTRO,
    analisar_dinamica_temporal_it,
    analisar_estabilidade_it,
    analisar_fotoresposta_it,
    converter_corrente_foto_para_eixo_y,
    detectar_transitorio_inicial_it,
    extrair_coluna_tensao_it,
    montar_tabela_comparativa_fotoresposta,
    plotar_comparacao_fotoresposta_it,
    plotar_dinamica_it,
    plotar_estabilidade_it,
    plotar_tensao_it,
)
from core.parsers import OpcoesParser, extrair_keithley_it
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
    ler_arquivos,
    limpar_estado_controle_series,
    linha_metricas,
    msg_aviso,
    msg_sem_dados,
    nova_figura_origin,
    painel_entrada,
    render_controle_series,
    sessao_resultados,
)
from core.upload_store import (
    obter_bool_sessao,
    obter_indice_opcao_sessao,
    salvar_param_sessao,
)

TITLE = "Sensoriamento I × t (Ciclos)"
ICON = "⏱️"
ORDER = 20

_ORIGEM_REGISTRO = "addon_it_transiente"
_KEY_SERIES_IT = "ittrans"
_KEY_SERIES_IT_FOTO = "itfoto"
_MODO_SENSORES_IT = "sensores"
_MODO_FOTORESPOSTA_IT = "fotoresposta"
_MODOS_TRABALHO_IT: Tuple[str, str] = (_MODO_SENSORES_IT, _MODO_FOTORESPOSTA_IT)
_ROTULOS_MODO_IT: Dict[str, str] = {
    _MODO_SENSORES_IT: "Modo 1 — Sensores (COVs, Gases & Umidade)",
    _MODO_FOTORESPOSTA_IT: "Modo 2 — Fotoresposta / Luz (AM 1,5G)",
}
_SERIE_IT_BRUTO = "Sinal Bruto (Com Drift)"
_SERIE_IT_DERIVA = "Deriva de Base Estimada"
_SERIE_IT_T90 = "Ponto t90"
_SERIE_IT_TREC90 = "Ponto t_rec90"
_UNIDADES_IT = {
    "sensibilidade": "%",
    "t90": "s",
    "t_rec90": "s",
    "recuperacao": "%",
    "I0": "A",
    "cov_i_base_pct": "%",
    "cov_i_pico_pct": "%",
    "cov_delta_i_pct": "%",
    "cov_sensibilidade_pct": "%",
    "cov_t90_pct": "%",
    "cov_t_rec90_pct": "%",
    "cov_recuperacao_pct": "%",
    "cov_estabilidade_pre_pct": "%",
    "cov_estabilidade_purga_pct": "%",
}

_MAPA_COV_COLUNAS: Dict[str, Tuple[str, str]] = {
    "CoV I_base (%)": ("I_base (µA)", "cov_i_base_pct"),
    "CoV I_pico (%)": ("I_pico (µA)", "cov_i_pico_pct"),
    "CoV ΔI (µA)": ("ΔI (µA)", "cov_delta_i_pct"),
    "CoV Sensibilidade (%)": ("Sensib. ΔI/I₀ (%)", "cov_sensibilidade_pct"),
    "CoV t90 (%)": ("t90 (s)", "cov_t90_pct"),
    "CoV t_rec90 (%)": ("t_rec90 (s)", "cov_t_rec90_pct"),
    "CoV Recuperação (%)": ("Recuperação (%)", "cov_recuperacao_pct"),
    "CoV Ruído Pré-Base (%)": ("Ruído Pré-Base (%)", "cov_estabilidade_pre_pct"),
    "CoV Ruído Purga (%)": ("Ruído Purga (%)", "cov_estabilidade_purga_pct"),
}


def _filtrar_metricas_finitas_it(metricas: Mapping[str, Any]) -> Dict[str, Any]:
    """Preserva bool/int/str e omite escalares float não finitos no registro/lote."""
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


def _fmt_metrica_cientifica_it(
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


def _fmt_metrica_num_it(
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


def _resolver_t0_referencia_it(
    t_sec: np.ndarray,
    info_escala: Optional[Mapping[str, Any]],
    fator_t_in_sec: float = 1.0,
) -> float:
    """
    Resolve `t₀` preservando o instante inicial bruto mesmo quando os primeiros pontos
    da corrente foram `OFLO`/não finitos (evita deslocar o eixo temporal).
    """
    t_arr = np.asarray(t_sec, dtype=float)
    t_fin = t_arr[np.isfinite(t_arr)]
    t_primeiro_valido = float(t_fin[0]) if len(t_fin) > 0 else 0.0
    if info_escala is not None and "t0_bruto" in info_escala:
        try:
            t0_b = float(info_escala["t0_bruto"]) * float(fator_t_in_sec)
            if np.isfinite(t0_b) and t0_b <= t_primeiro_valido:
                return t0_b
        except (TypeError, ValueError):
            pass
    return t_primeiro_valido


def _preparar_serie_temporal_it(
    df_it: pd.DataFrame,
    info_escala: Optional[Mapping[str, Any]],
    *,
    fator_t_in_sec: float = 1.0,
    fator_i_si: float = 1.0,
    v_raw: Optional[np.ndarray] = None,
    zerar_t0: bool = True,
    descartar_ultimo: bool = False,
    isolar_pico_inicial: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """
    Normaliza `(t_sec, i_si, v)` preservando o alinhamento temporal em caso de `OFLO`
    ou pico inicial de chaveamento sem deslocar os timestamps originais.
    """
    t_raw = df_it["Time_raw"].to_numpy(dtype=float) * float(fator_t_in_sec)
    i_raw = df_it["Current_raw"].to_numpy(dtype=float) * float(fator_i_si)
    v_arr = np.asarray(v_raw, dtype=float).copy() if v_raw is not None and len(v_raw) == len(t_raw) else None

    mask_fin = np.isfinite(t_raw) & np.isfinite(i_raw)
    t_sec = t_raw[mask_fin].copy()
    i_si = i_raw[mask_fin].copy()
    v_out = v_arr[mask_fin].copy() if v_arr is not None else None

    if descartar_ultimo and len(t_sec) > 3:
        t_sec = t_sec[:-1]
        i_si = i_si[:-1]
        if v_out is not None:
            v_out = v_out[:-1]

    t0_ref_s = _resolver_t0_referencia_it(t_sec, info_escala, fator_t_in_sec)
    if zerar_t0 and len(t_sec) > 0:
        t_sec = t_sec - t0_ref_s

    pico_info = detectar_transitorio_inicial_it(t_sec, i_si)
    pico_isolado = False
    if isolar_pico_inicial and pico_info["tem_pico_inicial"]:
        mask_sem = pico_info["mask_sem_pico_inicial"]
        if int(np.sum(mask_sem)) >= 3:
            t_sec = t_sec[mask_sem]
            i_si = i_si[mask_sem]
            if v_out is not None:
                v_out = v_out[mask_sem]
            pico_isolado = True

    diag = {
        "t0_ref_s": float(t0_ref_s),
        "n_oflo_descartados": int(info_escala.get("n_oflo_descartados", 0)) if info_escala else 0,
        "n_nao_finitos_descartados": int(info_escala.get("n_nao_finitos_descartados", 0)) if info_escala else 0,
        "n_oflo_iniciais": int(info_escala.get("n_oflo_iniciais", 0)) if info_escala else 0,
        "t_nao_finitos": list(info_escala.get("t_nao_finitos", [])) if info_escala else [],
        "tem_pico_inicial": bool(pico_info["tem_pico_inicial"]),
        "n_picos_iniciais": int(pico_info["n_picos_iniciais"]),
        "t_inicio_estavel_s": float(pico_info["t_inicio_estavel_s"]),
        "amplitude_pico_a": float(pico_info["amplitude_pico_a"]),
        "pico_inicial_isolado": pico_isolado,
    }
    return t_sec, i_si, v_out, diag


def _digest_dados_it(series: Sequence[Tuple[np.ndarray, np.ndarray]]) -> str:
    """Digest determinístico dos arrays (t, i) para invalidação de cache `.zip`."""
    h = hashlib.sha1()
    for t_arr, i_arr in series or ():
        ta = np.ascontiguousarray(np.asarray(t_arr, dtype=np.float64))
        ia = np.ascontiguousarray(np.asarray(i_arr, dtype=np.float64))
        h.update(ta.tobytes())
        h.update(b"|")
        h.update(ia.tobytes())
        h.update(b"\n")
    return h.hexdigest()[:16]


def _montar_assinatura_zip_it(
    series_cfg: Sequence[Mapping[str, Any]],
    dados_series: Sequence[Tuple[np.ndarray, np.ndarray]],
    opcoes_parser: Optional[OpcoesParser],
    cfg_efetivo: Mapping[str, Any],
    *extras: Any,
) -> str:
    """Assinatura completa do cache `.zip` incluindo arrays, séries, parser e `cfg_efetivo`."""
    partes = [
        f"{s.get('nome_original')}|{s.get('rotulo')}|{s.get('cor')}" for s in (series_cfg or ())
    ]
    partes.extend(
        [
            _digest_dados_it(dados_series),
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
    )
    partes.extend(str(x) for x in extras)
    return hashlib.sha1("|".join(partes).encode("utf-8")).hexdigest()[:12]


def _calc_cov_pct(valores) -> float:
    """Calcula CoV (%) = (std_amostral / |media|) * 100 com proteção para poucos pontos ou média nula."""
    arr = np.asarray(valores, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return np.nan
    media = float(np.mean(arr))
    if np.isclose(media, 0.0, atol=1e-18):
        return np.nan
    desvio = float(np.std(arr, ddof=1))
    return float((desvio / abs(media)) * 100.0)


def _calcular_covs_bloco(
    metricas_ciclos: List[dict],
    t_plot: np.ndarray,
    i_amp_si: np.ndarray,
    janelas_exibir: List[Tuple[float, float]],
    t_max_corte: float,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Retorna:
      1) covs_por_rotulo: {"CoV Sensibilidade (%)": valor, ...}
      2) covs_por_chave_reg: {"cov_sensibilidade_pct": valor, ...}
    """
    df_mc = pd.DataFrame(metricas_ciclos) if metricas_ciclos else pd.DataFrame()

    ruidos_pre: List[float] = []
    ruidos_purga: List[float] = []

    for idx_j, (j_ini, j_fim) in enumerate(janelas_exibir):
        dur_pulso = max(1e-6, j_fim - j_ini)
        prox_ini = janelas_exibir[idx_j + 1][0] if (idx_j + 1) < len(janelas_exibir) else t_max_corte

        mask_pre = (t_plot >= j_ini - 0.35 * dur_pulso) & (t_plot <= j_ini)
        pts_pre = i_amp_si[mask_pre]
        pts_pre = pts_pre[np.isfinite(pts_pre)]
        if len(pts_pre) >= 3:
            med_pre = float(np.mean(pts_pre))
            if not np.isclose(med_pre, 0.0, atol=1e-18):
                ruidos_pre.append(float((np.std(pts_pre, ddof=1) / abs(med_pre)) * 100.0))

        mask_purga = (t_plot >= j_fim) & (t_plot <= prox_ini)
        pts_pur = i_amp_si[mask_purga]
        pts_pur = pts_pur[np.isfinite(pts_pur)]
        if len(pts_pur) >= 3:
            med_pur = float(np.mean(pts_pur))
            if not np.isclose(med_pur, 0.0, atol=1e-18):
                ruidos_purga.append(float((np.std(pts_pur, ddof=1) / abs(med_pur)) * 100.0))

    covs_rotulo: Dict[str, float] = {}
    covs_chave: Dict[str, float] = {}

    for rotulo, (col_df, chave_reg) in _MAPA_COV_COLUNAS.items():
        if rotulo == "CoV Ruído Pré-Base (%)":
            val = _calc_cov_pct(ruidos_pre)
        elif rotulo == "CoV Ruído Purga (%)":
            val = _calc_cov_pct(ruidos_purga)
        elif not df_mc.empty and col_df in df_mc.columns:
            val = _calc_cov_pct(df_mc[col_df].to_numpy())
        else:
            val = np.nan

        covs_rotulo[rotulo] = val
        covs_chave[chave_reg] = val

    return covs_rotulo, covs_chave


def _interpolar_tempo_90(t_arr: np.ndarray, progresso: np.ndarray, nivel: float = 0.90) -> float:
    """
    Calcula o instante exato (em relação a t_arr[0]) em que a fração normalizada `progresso`
    atinge `nivel` (padrão 0,90), realizando interpolação linear entre os pontos adjacentes.
    """
    if len(t_arr) < 2 or len(progresso) < 2:
        return np.nan
    idxs = np.where(progresso >= nivel)[0]
    if len(idxs) == 0:
        return np.nan

    k = int(idxs[0])
    if k == 0:
        return 0.0

    p0, p1 = float(progresso[k - 1]), float(progresso[k])
    t0, t1 = float(t_arr[k - 1]), float(t_arr[k])
    if p1 > p0:
        frac = (nivel - p0) / (p1 - p0)
        t_cruz = t0 + np.clip(frac, 0.0, 1.0) * (t1 - t0)
    else:
        t_cruz = t1
    return max(0.0, float(t_cruz - t_arr[0]))


def _estimar_curva_drift(
    t_arr: np.ndarray,
    i_si: np.ndarray,
    janelas_gas: List[Tuple[float, float]],
    modo_drift: str,
) -> Optional[np.ndarray]:
    """
    Estima a linha de base lenta B(t) em Amperes para remoção opcional de deriva.
    """
    t_in = np.asarray(t_arr, dtype=float)
    i_in = np.asarray(i_si, dtype=float)
    mask_fin = np.isfinite(t_in) & np.isfinite(i_in)
    if modo_drift.startswith("Desativada") or int(np.sum(mask_fin)) < 4:
        return None

    t_arr_f = t_in[mask_fin]
    i_si_f = i_in[mask_fin]
    t_min, t_max = float(t_arr_f[0]), float(t_arr_f[-1])

    if modo_drift.startswith("Reta Simples"):
        n_borda = max(2, min(10, len(t_arr_f) // 20))
        t_a, i_a = float(np.mean(t_arr_f[:n_borda])), float(np.median(i_si_f[:n_borda]))
        t_b, i_b = float(np.mean(t_arr_f[-n_borda:])), float(np.median(i_si_f[-n_borda:]))
        if abs(t_b - t_a) < 1e-12:
            out = np.full_like(i_in, i_a)
        else:
            slope = (i_b - i_a) / (t_b - t_a)
            out = i_a + slope * (t_in - t_a)
        return out if np.all(np.isfinite(out[mask_fin])) else None

    janelas_ord = sorted([(a, b) for (a, b) in janelas_gas if b > t_min and a < t_max], key=lambda x: x[0])

    if modo_drift.startswith("Âncoras Pré-Pulso") and len(janelas_ord) >= 2:
        ts_anc = []
        is_anc = []
        for j_ini, j_fim in janelas_ord:
            larg = max(1e-6, j_fim - j_ini)
            mask_pre = (t_arr_f >= j_ini - 0.30 * larg) & (t_arr_f <= j_ini)
            if np.any(mask_pre):
                ts_anc.append(float(np.median(t_arr_f[mask_pre])))
                is_anc.append(float(np.median(i_si_f[mask_pre])))
        ult_fim = janelas_ord[-1][1]
        if t_max - ult_fim > 0.25 * (janelas_ord[-1][1] - janelas_ord[-1][0]):
            mask_fim = t_arr_f >= (t_max - 0.20 * (t_max - ult_fim))
            if np.any(mask_fim):
                ts_anc.append(float(np.median(t_arr_f[mask_fim])))
                is_anc.append(float(np.median(i_si_f[mask_fim])))

        if len(ts_anc) >= 2:
            ts_np = np.array(ts_anc, dtype=float)
            is_np = np.array(is_anc, dtype=float)
            base_interp = np.interp(t_in, ts_np, is_np)
            s_esq = (is_np[1] - is_np[0]) / max(1e-12, ts_np[1] - ts_np[0])
            mask_esq = t_in < ts_np[0]
            base_interp[mask_esq] = is_np[0] + s_esq * (t_in[mask_esq] - ts_np[0])
            s_dir = (is_np[-1] - is_np[-2]) / max(1e-12, ts_np[-1] - ts_np[-2])
            mask_dir = t_in > ts_np[-1]
            base_interp[mask_dir] = is_np[-1] + s_dir * (t_in[mask_dir] - ts_np[-1])
            return base_interp if np.all(np.isfinite(base_interp[mask_fin])) else None

    mask_estavel = np.zeros(len(t_arr_f), dtype=bool)
    if not janelas_ord:
        mask_estavel[:] = True
    else:
        mask_estavel |= t_arr_f <= janelas_ord[0][0]
        for idx_j in range(len(janelas_ord)):
            p_ini = janelas_ord[idx_j][1]
            p_fim = janelas_ord[idx_j + 1][0] if (idx_j + 1) < len(janelas_ord) else t_max
            if p_fim > p_ini:
                t_estab = p_ini + 0.60 * (p_fim - p_ini)
                mask_estavel |= (t_arr_f >= t_estab) & (t_arr_f <= p_fim)

    if np.sum(mask_estavel) < 4:
        mask_estavel[:] = True
        for j_ini, j_fim in janelas_ord:
            mask_estavel &= ~((t_arr_f >= j_ini) & (t_arr_f <= j_fim))

    if np.sum(mask_estavel) < 3 or float(np.ptp(t_arr_f[mask_estavel])) <= 1e-12:
        return None

    grau = 2 if "Grau 2" in modo_drift else 1
    t_cent_fit = t_arr_f - t_min
    coefs = np.polyfit(t_cent_fit[mask_estavel], i_si_f[mask_estavel], deg=grau)
    out = np.polyval(coefs, t_in - t_min)
    return out if np.all(np.isfinite(out[mask_fin])) else None


def _calcular_ciclos(
    t_plot: np.ndarray,
    i_amp_si: np.ndarray,
    y_it: np.ndarray,
    janelas_validas: List[Tuple[float, float]],
    t_max_corte: float,
    sigla_t_plot: str,
    fator_plot_para_seg: float,
    criterio_trec: str,
) -> Tuple[List[dict], List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Extrai métricas por ciclo e coordenadas dos pontos t90 / t_rec90."""
    metricas_ciclos = []
    pontos_t90_plot = []
    pontos_trec_plot = []

    t_in = np.asarray(t_plot, dtype=float)
    i_in = np.asarray(i_amp_si, dtype=float)
    y_in = np.asarray(y_it, dtype=float)
    mask_fin = np.isfinite(t_in) & np.isfinite(i_in) & np.isfinite(y_in)
    t_f = t_in[mask_fin]
    i_f = i_in[mask_fin]
    y_f = y_in[mask_fin]
    if len(t_f) < 2:
        return metricas_ciclos, pontos_t90_plot, pontos_trec_plot

    for idx_j, (j_ini, j_fim) in enumerate(janelas_validas):
        dur_pulso = max(1e-6, j_fim - j_ini)
        prox_ini = janelas_validas[idx_j + 1][0] if (idx_j + 1) < len(janelas_validas) else t_max_corte

        mask_pre = (t_f >= j_ini - 0.35 * dur_pulso) & (t_f <= j_ini)
        mask_pulso = (t_f >= j_ini) & (t_f <= j_fim)
        mask_purga = (t_f >= j_fim) & (t_f <= prox_ini)

        if not (np.any(mask_pre) and np.any(mask_pulso)):
            continue

        pts_pre_c = i_f[mask_pre]
        i_base_c = float(np.median(pts_pre_c[-min(len(pts_pre_c), 5):]))

        t_pulso = t_f[mask_pulso]
        i_pulso = i_f[mask_pulso]

        idx_ext = int(np.argmax(np.abs(i_pulso - i_base_c)))
        i_pico_c = float(i_pulso[idx_ext])
        delta_i_ua = (i_pico_c - i_base_c) * 1e6
        sens_pct = ((i_pico_c - i_base_c) / abs(i_base_c)) * 100.0 if (np.isfinite(i_base_c) and abs(i_base_c) > 1e-18) else np.nan

        t90_plot_unid = np.nan
        if np.isfinite(i_pico_c) and np.isfinite(i_base_c) and abs(i_pico_c - i_base_c) > 1e-18:
            progresso_resp = (i_pulso - i_base_c) / (i_pico_c - i_base_c)
            t90_plot_unid = _interpolar_tempo_90(t_pulso, progresso_resp, nivel=0.90)
            if np.isfinite(t90_plot_unid):
                t_abs_90 = float(t_pulso[0]) + t90_plot_unid
                y_abs_90 = float(np.interp(t_abs_90, t_f, y_f))
                if np.isfinite(t_abs_90) and np.isfinite(y_abs_90):
                    pontos_t90_plot.append((t_abs_90, y_abs_90))

        trec90_plot_unid = np.nan
        taxa_rec_pct = np.nan
        if np.any(mask_purga) and np.sum(mask_purga) >= 2:
            t_purga = t_f[mask_purga]
            i_purga = i_f[mask_purga]
            i_off = float(i_purga[0])
            i_fim_purga = float(np.median(i_purga[-min(len(i_purga), 4):]))

            desvio_off = i_off - i_base_c
            if np.isfinite(desvio_off) and abs(desvio_off) > 1e-18:
                taxa_rec_pct = float(((i_off - i_fim_purga) / desvio_off) * 100.0)

            if criterio_trec.startswith("90% de retorno à base"):
                denom_rec = i_base_c - i_off
            else:
                denom_rec = i_fim_purga - i_off

            if np.isfinite(denom_rec) and abs(denom_rec) > 1e-18:
                progresso_rec = (i_purga - i_off) / denom_rec
                trec90_plot_unid = _interpolar_tempo_90(t_purga, progresso_rec, nivel=0.90)
                if np.isfinite(trec90_plot_unid):
                    t_abs_rec = float(t_purga[0]) + trec90_plot_unid
                    y_abs_rec = float(np.interp(t_abs_rec, t_f, y_f))
                    if np.isfinite(t_abs_rec) and np.isfinite(y_abs_rec):
                        pontos_trec_plot.append((t_abs_rec, y_abs_rec))

        metricas_ciclos.append(
            {
                "Ciclo": idx_j + 1,
                f"Pulso ({sigla_t_plot})": f"{j_ini:g} – {j_fim:g}",
                "I_base (µA)": round(i_base_c * 1e6, 3) if np.isfinite(i_base_c) else np.nan,
                "I_pico (µA)": round(i_pico_c * 1e6, 3) if np.isfinite(i_pico_c) else np.nan,
                "ΔI (µA)": round(delta_i_ua, 3) if np.isfinite(delta_i_ua) else np.nan,
                "Sensib. ΔI/I₀ (%)": round(sens_pct, 2) if np.isfinite(sens_pct) else np.nan,
                "t90 (s)": round(t90_plot_unid * fator_plot_para_seg, 2) if np.isfinite(t90_plot_unid) else np.nan,
                "t_rec90 (s)": round(trec90_plot_unid * fator_plot_para_seg, 2) if np.isfinite(trec90_plot_unid) else np.nan,
                "Recuperação (%)": round(taxa_rec_pct, 1) if np.isfinite(taxa_rec_pct) else np.nan,
            }
        )

    return metricas_ciclos, pontos_t90_plot, pontos_trec_plot


# ==============================================================================
# INTEGRAÇÃO COM PROCESSAMENTO EM LOTE (CAMADA 1 PURA — SEM CHAMADAS st.*)
# ==============================================================================
IT_DRIFTS = (
    "Desativada (Sinal Original)",
    "Âncoras Pré-Pulso (Interpolação Linear)",
    "Regressão Linear nas Zonas de Purga",
    "Polinomial Grau 2 nas Zonas de Purga",
    "Reta Simples Início–Fim da Janela",
)
IT_CRITERIOS_TREC = (
    "90% de retorno à base pré-pulso (Padrão)",
    "90% da amplitude recuperada na purga",
)
IT_UNIDADES_I: Dict[str, float] = {"A": 1.0, "µA": 1e-6, "mA": 1e-3, "nA": 1e-9}
IT_UNIDADES_T: Dict[str, float] = {"s": 1.0, "min": 60.0, "h": 3600.0}
IT_MODOS_CICLOS = ("lista", "periodico", "sem_faixas")
IT_PARAMETROS: Dict[str, Any] = {
    "unid_i_bruta": "A",
    "unid_tempo_entrada": "s",
    "unid_tempo_plot": "min",
    "modo_drift": IT_DRIFTS[0],
    "criterio_trec": IT_CRITERIOS_TREC[0],
    "zerar_t0": True,
    "descartar_ultimo": True,
    "modo_ciclos": "lista",
    "janelas": "2-3, 5-6, 8-9, 11-12, 14-15",
    "periodico_t_ini": 2.0,
    "periodico_dur_gas": 1.0,
    "periodico_dur_purga": 2.0,
    "periodico_n_ciclos": 5,
    "janela_tempo": None,
}


def _it_lote_parsear(conteudo: bytes, nome: str, opcoes: OpcoesParser, params: Dict[str, Any]) -> Any:
    del nome, params
    return extrair_keithley_it(conteudo, opcoes=opcoes)


def _it_lote_janelas(params: Dict[str, Any]) -> List[Tuple[float, float]]:
    modo = str(params.get("modo_ciclos", "lista"))
    janelas: List[Tuple[float, float]] = []
    if modo == "lista":
        for bloco in str(params.get("janelas", "")).split(","):
            if "-" in bloco:
                partes = bloco.strip().split("-")
                if len(partes) == 2:
                    try:
                        ini, fim = float(partes[0]), float(partes[1])
                        if fim > ini:
                            janelas.append((ini, fim))
                    except ValueError:
                        pass
    elif modo == "periodico":
        t0 = float(params.get("periodico_t_ini", 2.0))
        gas = float(params.get("periodico_dur_gas", 1.0))
        purga = float(params.get("periodico_dur_purga", 2.0))
        n_ciclos = int(params.get("periodico_n_ciclos", 5))
        for k in range(n_ciclos):
            ini = t0 + k * (gas + purga)
            janelas.append((ini, ini + gas))
    return janelas


def _it_lote_calcular_arquivo(arq: Any, params: Dict[str, Any]) -> List[Any]:
    from core.lote import SubResultado  # noqa: PLC0415

    df_it, _meta, info_escala = arq.dados
    unid_i = str(params.get("unid_i_bruta", "A"))
    unid_t_in = str(params.get("unid_tempo_entrada", "s"))
    unid_t_plot = str(params.get("unid_tempo_plot", "min"))
    if unid_i not in IT_UNIDADES_I or unid_t_in not in IT_UNIDADES_T or unid_t_plot not in IT_UNIDADES_T:
        raise ValueError("Unidade de corrente ou de tempo inválida nos parâmetros de I×t.")

    t_sec, i_bruta_si, _, diag_prep = _preparar_serie_temporal_it(
        df_it,
        info_escala,
        fator_t_in_sec=IT_UNIDADES_T[unid_t_in],
        fator_i_si=IT_UNIDADES_I[unid_i],
        zerar_t0=bool(params.get("zerar_t0", True)),
        descartar_ultimo=bool(params.get("descartar_ultimo", True)),
        isolar_pico_inicial=False,
    )
    if len(t_sec) < 3:
        raise ValueError("Menos de 3 pontos finitos encontrados na série I×t.")
    fator_plot_para_seg = IT_UNIDADES_T[unid_t_plot]
    t_plot_full = t_sec / fator_plot_para_seg
    limite_padrao_x = {"min": 17.0, "h": 17.0 / 60.0, "s": 17.0 * 60.0}[unid_t_plot]
    if float(np.max(t_plot_full)) <= float(np.min(t_plot_full)):
        raise ValueError("O vetor de tempo possui valores constantes.")
    t_min_abs, t_max_abs = float(np.min(t_plot_full)), float(np.max(t_plot_full))
    t_max_padrao = min(t_max_abs, limite_padrao_x) if t_max_abs > t_min_abs else t_max_abs
    janela = params.get("janela_tempo")
    t_min_corte, t_max_corte = (float(janela[0]), float(janela[1])) if janela else (t_min_abs, t_max_padrao)
    mask_t = (t_plot_full >= t_min_corte) & (t_plot_full <= t_max_corte)
    t_plot = t_plot_full[mask_t]
    if len(t_plot) < 3:
        raise ValueError("A janela temporal selecionada tem menos de 3 pontos.")

    i_amp_orig = i_bruta_si[mask_t]
    janelas_validas = sorted(
        [(a, b) for (a, b) in _it_lote_janelas(params) if b > t_min_corte and a < t_max_corte],
        key=lambda par: par[0],
    )
    modo_drift = str(params.get("modo_drift", IT_DRIFTS[0]))
    curva_base = _estimar_curva_drift(t_plot, i_amp_orig, janelas_validas, modo_drift)
    i_amp_si = i_amp_orig - (curva_base - curva_base[0]) if curva_base is not None else i_amp_orig.copy()
    if janelas_validas and np.any(t_plot <= janelas_validas[0][0]):
        pts_pre0 = i_amp_si[t_plot <= janelas_validas[0][0]]
        i0_base = float(np.median(pts_pre0[-min(len(pts_pre0), 10):]))
    else:
        i0_base = float(np.median(i_amp_si[: max(3, min(15, len(i_amp_si)))]))
    if abs(i0_base) < 1e-18:
        i0_base = 1e-12

    y_it = i_amp_si * 1e6
    criterio = str(params.get("criterio_trec", IT_CRITERIOS_TREC[0]))
    sigla = unid_t_plot
    metricas_todos, pt90, ptrec = _calcular_ciclos(
        t_plot, i_amp_si, y_it, janelas_validas, t_max_corte, sigla, fator_plot_para_seg, criterio
    )
    janelas_sem_1o = janelas_validas[1:] if len(janelas_validas) > 1 else []
    metricas_sem_1o, _, _ = _calcular_ciclos(
        t_plot, i_amp_si, y_it, janelas_sem_1o, t_max_corte, sigla, fator_plot_para_seg, criterio
    )

    usar_sem_1o = len(metricas_sem_1o) >= 1
    metricas_reg = metricas_sem_1o if usar_sem_1o else metricas_todos
    janelas_reg = janelas_sem_1o if usar_sem_1o else janelas_validas

    if not metricas_reg:
        raise ValueError("Nenhum ciclo de exposição dentro da janela analisada: revise as janelas de gás.")

    df_ciclos = pd.DataFrame(metricas_reg)

    def _media(coluna: str) -> float:
        if coluna not in df_ciclos.columns:
            return float("nan")
        serie = df_ciclos[coluna].dropna()
        return float(serie.mean()) if len(serie) else float("nan")

    metricas: Dict[str, Any] = {
        "sensibilidade": _media("Sensib. ΔI/I₀ (%)"),
        "t90": _media("t90 (s)"),
        "t_rec90": _media("t_rec90 (s)"),
        "recuperacao": _media("Recuperação (%)"),
        "n_ciclos": int(len(df_ciclos)),
        "I0": float(i0_base),
    }

    _, covs_chave = _calcular_covs_bloco(metricas_reg, t_plot, i_amp_si, janelas_reg, t_max_corte)
    for chave_cov, val_cov in covs_chave.items():
        metricas[chave_cov] = float(val_cov) if np.isfinite(val_cov) else float("nan")

    avisos: List[str] = []
    if info_escala is not None and unid_i != str(info_escala["unidade_sugerida"]).split(" ")[0]:
        avisos.append(
            f"{arq.nome}: unidade de corrente escolhida ({unid_i}) difere da sugerida pelo arquivo "
            f"({str(info_escala['unidade_sugerida']).split(' ')[0]})."
        )
    if diag_prep["n_oflo_descartados"] > 0:
        avisos.append(
            f"{arq.nome}: {diag_prep['n_oflo_descartados']} leitura(s) de sobrecarga (OFLO/OVLD) removida(s) "
            "mantendo a âncora temporal original."
        )
    elif diag_prep["n_nao_finitos_descartados"] > 0:
        avisos.append(
            f"{arq.nome}: {diag_prep['n_nao_finitos_descartados']} ponto(s) não finito(s) ignorado(s) "
            "mantendo o eixo temporal."
        )
    if diag_prep["tem_pico_inicial"]:
        avisos.append(
            f"{arq.nome}: detectado pico inicial de chaveamento/assentamento nos primeiros "
            f"{diag_prep['n_picos_iniciais']} ponto(s)."
        )
    meta = {
        "arquivo": arq.nome,
        "unidade_corrente_bruta": unid_i,
        "correcao_drift": modo_drift,
        "criterio_trec": criterio,
        "janela_tempo": [float(t_min_corte), float(t_max_corte)],
        "unidade_tempo": sigla,
        "n_janelas_gas": int(len(janelas_validas)),
        "excluiu_primeiro_ciclo": len(janelas_validas) > 1,
    }
    dados = {
        "t": t_plot,
        "i": i_amp_si,
        "janelas": janelas_validas,
        "sigla_t": sigla,
        "t_min": t_min_corte,
        "t_max": t_max_corte,
        "pt90": pt90,
        "ptrec": ptrec,
    }
    return [
        SubResultado(
            metricas=_filtrar_metricas_finitas_it(metricas),
            unidades=dict(_UNIDADES_IT),
            meta=meta,
            dados=dados,
            avisos=avisos,
        )
    ]


def _it_lote_calcular(grupo: List[Any], params: Dict[str, Any]) -> List[Any]:
    from core.lote import por_arquivo_e_media  # noqa: PLC0415

    return por_arquivo_e_media(grupo, lambda a: _it_lote_calcular_arquivo(a, params))


def _it_lbl_x(sigla_t: str) -> str:
    if sigla_t == "min":
        return "Tempo em minutos"
    if sigla_t == "h":
        return "Tempo (h)"
    return "Tempo (s)"


def _it_lote_figura(sub: Any, id_saida: str, cfg_plot: dict) -> Figure:
    del id_saida
    d = sub.dados
    sigla = d["sigla_t"]
    fig, ax = nova_figura_origin(cfg_plot, _it_lbl_x(sigla), "Corrente, I (µA)", labelpad=7)
    try:
        fig.patch.set_facecolor("white")
        y_ua = d["i"] * 1e6
        ax.plot(d["t"], y_ua, "-", color="#000000", linewidth=1.4, label="I × t", zorder=3)
        if d["pt90"]:
            ax.plot([p[0] for p in d["pt90"]], [p[1] for p in d["pt90"]], "o", color="#D35400", markersize=5.5, label="Ponto t$_{90}$", zorder=5)
        y_fin = y_ua[np.isfinite(y_ua)]
        if len(y_fin) > 0:
            y_span = max(1e-12, float(np.max(y_fin) - np.min(y_fin)))
            ax.set_ylim(float(np.min(y_fin)) - 0.10 * y_span, float(np.max(y_fin)) + 0.16 * y_span)
        t_min_c = float(d.get("t_min", np.nanmin(d["t"])))
        t_max_c = float(d.get("t_max", np.nanmax(d["t"])))
        if np.isfinite(t_min_c) and np.isfinite(t_max_c) and t_max_c > t_min_c:
            ax.set_xlim(t_min_c, t_max_c)
        for (ini, fim) in d["janelas"]:
            if fim > t_min_c and ini < t_max_c:
                ax.axvspan(max(t_min_c, ini), min(t_max_c, fim), color="#8CA2FF", alpha=0.55, lw=0, zorder=1)
        legenda_origin(ax, cfg_plot, loc="lower left")
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def _it_lote_figura_grupo(
    series: List[Tuple[str, Any]],
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Figure:
    del id_saida
    if not series:
        raise ValueError("Nenhuma série I×t disponível para o gráfico conjunto.")
    from core.lote import aplicar_titulo_se_houver, rotulo_serie_grupo  # noqa: PLC0415

    prim = series[0][1].dados
    sigla = prim["sigla_t"]
    fig, ax = nova_figura_origin(cfg_plot, _it_lbl_x(sigla), "Corrente, I (µA)", labelpad=7)
    try:
        fig.patch.set_facecolor("white")

        todos_y = []
        t_mins = []
        t_maxs = []
        lw, _ms = estilo_serie_cfg(cfg_plot)
        for idx, (amostra, sub) in enumerate(series):
            d = sub.dados
            y_ua = d["i"] * 1e6
            y_f = y_ua[np.isfinite(y_ua)]
            if len(y_f) > 0:
                todos_y.append(y_f)
            t_mins.append(float(d.get("t_min", np.nanmin(d["t"]))))
            t_maxs.append(float(d.get("t_max", np.nanmax(d["t"]))))
            ax.plot(
                d["t"],
                y_ua,
                "-",
                color=cor_da_paleta(idx, cfg_plot),
                linewidth=max(1.0, lw * 0.95),
                label=rotulo_serie_grupo(amostra, sub, idx, rotulos_custom),
                zorder=3,
            )

        if todos_y:
            y_concat = np.concatenate(todos_y)
            y_span = max(1e-12, float(np.max(y_concat) - np.min(y_concat)))
            y_inf = float(np.min(y_concat)) - 0.10 * y_span
            y_sup = float(np.max(y_concat)) + 0.16 * y_span
            ax.set_ylim(y_inf, y_sup)
        else:
            y_inf, y_sup = -1.0, 1.0
        t_lim_min = min(t_mins)
        t_lim_max = max(t_maxs)
        if np.isfinite(t_lim_min) and np.isfinite(t_lim_max) and t_lim_max > t_lim_min:
            ax.set_xlim(t_lim_min, t_lim_max)

        janelas = prim.get("janelas", [])
        for (ini, fim) in janelas:
            if fim > t_lim_min and ini < t_lim_max:
                ax.axvspan(max(t_lim_min, ini), min(t_lim_max, fim), color="#8CA2FF", alpha=0.55, lw=0, zorder=1)

        if janelas:
            y_topo_txt = y_inf + 0.94 * (y_sup - y_inf)
            bordas_purga = [t_lim_min]
            for j_ini, j_fim in janelas:
                bordas_purga.append(j_ini)
                bordas_purga.append(j_fim)
            bordas_purga.append(t_lim_max)
            for k_b in range(0, len(bordas_purga) - 1, 2):
                p_a = max(t_lim_min, bordas_purga[k_b])
                p_b = min(t_lim_max, bordas_purga[k_b + 1])
                if (p_b - p_a) > 0.03 * (t_lim_max - t_lim_min):
                    ax.text(
                        (p_a + p_b) / 2.0,
                        y_topo_txt,
                        "N$_2$",
                        ha="center",
                        va="center",
                        fontsize=max(7, int(cfg_plot.get("font_ticks", 11)) - 1),
                    )

        aplicar_titulo_se_houver(ax, titulo_custom, cfg_plot)
        legenda_origin(ax, cfg_plot, loc="lower left")
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def get_batch_spec() -> Any:
    """Especificação plug-and-play para processamento em lote de curvas I×t."""
    from core.lote import ParametroLote, SaidaLote, TecnicaLote  # noqa: PLC0415

    return TecnicaLote(
        id="it",
        rotulo="I×t (Keithley)",
        tecnica_resultados=registro_central.TEC_IT,
        extensoes=(".dat", ".txt", ".csv"),
        palavras_chave=("it", "ixt", "sensor", "sensoriamento", "umidade"),
        saidas=(SaidaLote("curva_it", "Corrente × tempo com faixas de gás"),),
        saidas_padrao=("curva_it",),
        parametros_padrao=dict(IT_PARAMETROS),
        parsear=_it_lote_parsear,
        calcular=_it_lote_calcular,
        gerar_saida=_it_lote_figura,
        permite_replicas=True,
        descricao="Métricas por ciclo + todos os CoVs (sem o 1º ciclo) como no add-on I×t; réplicas pela média.",
        gerar_figura_grupo=_it_lote_figura_grupo,
        parametros_schema=(
            ParametroLote(
                chave="unid_i_bruta",
                rotulo="Unidade da corrente no arquivo",
                tipo="select",
                padrao="A",
                opcoes=tuple(IT_UNIDADES_I.keys()),
            ),
            ParametroLote(
                chave="unid_tempo_entrada",
                rotulo="Unidade do tempo no arquivo",
                tipo="select",
                padrao="s",
                opcoes=tuple(IT_UNIDADES_T.keys()),
            ),
            ParametroLote(
                chave="unid_tempo_plot",
                rotulo="Unidade do eixo de tempo / janelas",
                tipo="select",
                padrao="min",
                opcoes=tuple(IT_UNIDADES_T.keys()),
            ),
            ParametroLote(
                chave="modo_drift",
                rotulo="Correção de deriva (drift)",
                tipo="select",
                padrao=IT_DRIFTS[0],
                opcoes=IT_DRIFTS,
            ),
            ParametroLote(
                chave="criterio_trec",
                rotulo="Critério do t_rec90",
                tipo="select",
                padrao=IT_CRITERIOS_TREC[0],
                opcoes=IT_CRITERIOS_TREC,
            ),
            ParametroLote(
                chave="zerar_t0",
                rotulo="Zerar o tempo no 1º ponto (t₀ = 0)",
                tipo="bool",
                padrao=True,
            ),
            ParametroLote(
                chave="descartar_ultimo",
                rotulo="Descartar o último ponto",
                tipo="bool",
                padrao=True,
            ),
            ParametroLote(
                chave="modo_ciclos",
                rotulo="Janelas de exposição ao gás",
                tipo="select",
                padrao="lista",
                opcoes=IT_MODOS_CICLOS,
                rotulos_opcoes={
                    "lista": "Lista manual de janelas de gás",
                    "periodico": "Periódico automático",
                    "sem_faixas": "Sem faixas (só I₀)",
                },
            ),
            ParametroLote(
                chave="janelas",
                rotulo="Janelas 'início-fim' separadas por vírgula (na unidade do eixo)",
                tipo="text",
                padrao=str(IT_PARAMETROS["janelas"]),
                visivel_se=("modo_ciclos", "lista"),
            ),
            ParametroLote(
                chave="periodico_t_ini",
                rotulo="Início do 1º ciclo",
                tipo="float",
                padrao=2.0,
                step=0.5,
                visivel_se=("modo_ciclos", "periodico"),
            ),
            ParametroLote(
                chave="periodico_dur_gas",
                rotulo="Duração do gás",
                tipo="float",
                padrao=1.0,
                min_val=0.01,
                step=0.5,
                visivel_se=("modo_ciclos", "periodico"),
            ),
            ParametroLote(
                chave="periodico_dur_purga",
                rotulo="Duração da purga",
                tipo="float",
                padrao=2.0,
                min_val=0.01,
                step=0.5,
                visivel_se=("modo_ciclos", "periodico"),
            ),
            ParametroLote(
                chave="periodico_n_ciclos",
                rotulo="Nº de ciclos",
                tipo="int",
                padrao=5,
                min_val=1,
                max_val=100,
                step=1,
                visivel_se=("modo_ciclos", "periodico"),
            ),
            ParametroLote(
                chave="janela_tempo",
                rotulo="janela de tempo analisada (unidade do eixo)",
                tipo="range_optional",
                padrao=None,
                min_val=0.0,
                max_val=17.0,
                step=0.5,
            ),
        ),
        ordem=float(ORDER),
    )


def _nome_canonico_arquivo_it(nome_arquivo: str) -> str:
    """Remove extensão padrão preservando o nome original do arquivo para uso canônico."""
    orig = str(nome_arquivo or "").strip()
    if not orig:
        return "Curva I×t"
    base = re.sub(r"\.(dat|csv|txt|tsv|xlsx|xls)$", "", orig, flags=re.IGNORECASE).strip()
    return base or orig


def _extrair_nomes_canonicos_it(nomes_arquivos: Sequence[str]) -> List[str]:
    """Extrai nomes canônicos únicos sem extensão preservando os nomes originais dos arquivos."""
    bases: List[str] = []
    origs: List[str] = []
    for raw in nomes_arquivos:
        orig = str(raw or "").strip() or "Curva_Ixt"
        origs.append(orig)
        bases.append(_nome_canonico_arquivo_it(orig))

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


def aplicar_config_series_it(
    ativas: Sequence[Mapping[str, Any]],
    cfg_series: Sequence[Mapping[str, str]],
) -> List[Dict[str, Any]]:
    """
    Aplica ordem, rótulos de legenda e cores sobre curvas I×t ativas sem mutar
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


def _parsear_janelas_it(texto: str) -> List[Tuple[float, float]]:
    """Converte string '1-2, 3-4, ...' em lista de intervalos válidos `(ini, fim)`."""
    janelas: List[Tuple[float, float]] = []
    for bloco in str(texto or "").split(","):
        if "-" not in bloco:
            continue
        partes = bloco.strip().split("-")
        if len(partes) != 2:
            continue
        try:
            ini, fim = float(partes[0]), float(partes[1])
            if np.isfinite(ini) and np.isfinite(fim) and fim > ini:
                janelas.append((ini, fim))
        except ValueError:
            continue
    return janelas


def _gerar_janelas_periodicas_it(
    t_ini: float,
    dur_on: float,
    dur_off: float,
    n_ciclos: int,
) -> List[Tuple[float, float]]:
    """Gera janelas periódicas `(ini, ini + dur_on)` puras para ciclos ON/OFF."""
    janelas: List[Tuple[float, float]] = []
    passo = float(dur_on) + float(dur_off)
    if float(dur_on) <= 0.0 or passo <= 0.0 or int(n_ciclos) <= 0:
        return janelas
    for k_c in range(int(n_ciclos)):
        ini = float(t_ini) + k_c * passo
        janelas.append((ini, ini + float(dur_on)))
    return janelas


def listar_series_ativas_it(
    nome_canonico: str,
    *,
    exibir_drift_ref: bool = False,
    marcar_pontos_cinetica: bool = False,
) -> List[str]:
    """Lista ordenada canônica das séries exibidas nos gráficos I×t."""
    nome_base = str(nome_canonico or "").strip() or "Curva I×t"
    series: List[str] = [nome_base]
    if exibir_drift_ref:
        series.extend([_SERIE_IT_BRUTO, _SERIE_IT_DERIVA])
    if marcar_pontos_cinetica:
        series.extend([_SERIE_IT_T90, _SERIE_IT_TREC90])
    return series


def _podar_estado_it(
    estado: Any,
    *,
    modo_ativo: Optional[str] = None,
    assin_arqs_foto_ativa: Optional[str] = None,
    limpar_series: bool = False,
    store: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Remove chaves órfãs por modo em I×t e limpa somente o prefixo de séries do modo vazio."""
    pref_estado = (
        estado.strip()
        if isinstance(estado, str)
        else str(getattr(estado, "prefixo", "it") or "it").strip()
    ) or "it"
    st_state = st.session_state if store is None else store
    removidas = 0
    for chave_leg in ("it_leg", "it_cor_c"):
        if chave_leg in st_state:
            del st_state[chave_leg]
            removidas += 1

    pref_foto_sel = f"{pref_estado}_foto_sel_files_"
    chave_foto_sel_at = f"{pref_foto_sel}{assin_arqs_foto_ativa}" if assin_arqs_foto_ativa else None
    pref_foto_lim = f"{pref_estado}_foto_lim_"
    chave_slider_foto = f"{pref_estado}_slider_corte_{_MODO_FOTORESPOSTA_IT}"
    chave_escala_foto = f"{pref_estado}_foto_escala_t_prev"

    for k in list(st_state.keys()):
        if not isinstance(k, str):
            continue
        if k.startswith(pref_foto_sel):
            if (
                modo_ativo == _MODO_SENSORES_IT
                or (limpar_series and modo_ativo == _MODO_FOTORESPOSTA_IT)
                or (chave_foto_sel_at is not None and k != chave_foto_sel_at)
            ):
                del st_state[k]
                removidas += 1
        elif k.startswith(pref_foto_lim):
            if modo_ativo == _MODO_SENSORES_IT or (limpar_series and modo_ativo == _MODO_FOTORESPOSTA_IT):
                del st_state[k]
                removidas += 1

    if modo_ativo == _MODO_FOTORESPOSTA_IT:
        for k_sens in ("it_slider_corte", "it_cov_sel_todos", "it_cov_sel_sem_1o", f"{pref_estado}_isolar_pico_ini"):
            if k_sens in st_state:
                del st_state[k_sens]
                removidas += 1
    elif modo_ativo == _MODO_SENSORES_IT:
        for k_foto_in in (chave_slider_foto, chave_escala_foto):
            if k_foto_in in st_state:
                del st_state[k_foto_in]
                removidas += 1

    if limpar_series:
        if modo_ativo == _MODO_FOTORESPOSTA_IT:
            removidas += limpar_estado_controle_series(_KEY_SERIES_IT_FOTO, estado=st_state)
            for k_foto_l in (chave_slider_foto, chave_escala_foto):
                if k_foto_l in st_state:
                    del st_state[k_foto_l]
                    removidas += 1
        else:
            removidas += limpar_estado_controle_series(_KEY_SERIES_IT, estado=st_state)
            for chave_limpar in ("it_slider_corte", "it_cov_sel_todos", "it_cov_sel_sem_1o", f"{pref_estado}_isolar_pico_ini"):
                if chave_limpar in st_state:
                    del st_state[chave_limpar]
                    removidas += 1
        for suf_zip in ("cache_zip", "zip_bytes", "zip_sig"):
            k_zip = f"{pref_estado}_{suf_zip}"
            if k_zip in st_state:
                del st_state[k_zip]
                removidas += 1
    return removidas


def _ao_trocar_modo_it(
    estado: Any,
    store: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Callback `on_change` ao alternar entre Sensores e Fotoresposta sem `st.rerun()` global."""
    st_state = st.session_state if store is None else store
    pref_estado = (
        estado.strip()
        if isinstance(estado, str)
        else str(getattr(estado, "prefixo", "it") or "it").strip()
    ) or "it"
    chave_modo = f"{pref_estado}_modo_trabalho"
    modo_bruto = st_state.get(chave_modo, _MODO_SENSORES_IT)
    modo_atual = str(modo_bruto) if modo_bruto in _MODOS_TRABALHO_IT else _MODO_SENSORES_IT
    removidas = _podar_estado_it(
        pref_estado,
        modo_ativo=modo_atual,
        limpar_series=False,
        store=st_state,
    )
    for suf_zip in ("cache_zip", "zip_bytes", "zip_sig"):
        k_zip = f"{pref_estado}_{suf_zip}"
        if k_zip in st_state:
            del st_state[k_zip]
            removidas += 1
    return removidas


def _tr(chave: str, **kwargs: Any) -> str:
    idioma = st.session_state.get("idioma", DEFAULT_LOCALE)
    return t(f"addons.it_transiente.{chave}", lang=idioma, **kwargs)


def _rotulos_unid_bruta_it() -> Dict[str, str]:
    return {
        "A (Ampere — Padrão Keithley)": _tr("unid_bruta_a"),
        "µA (Microampere)": _tr("unid_bruta_ua"),
        "mA (Miliampere)": _tr("unid_bruta_ma"),
        "nA (Nanoampere)": _tr("unid_bruta_na"),
    }


def _rotulos_modo_y_it() -> Dict[str, str]:
    return {
        "Corrente Absoluta (µA)": _tr("modo_y_ua"),
        "Corrente Absoluta (nA)": _tr("modo_y_na"),
        "Corrente Absoluta (mA)": _tr("modo_y_ma"),
        "Corrente Absoluta (A)": _tr("modo_y_a"),
        "Resposta Relativa ΔI/I₀ (%)": _tr("modo_y_rel"),
        "Corrente Normalizada (I/I₀)": _tr("modo_y_norm"),
    }


def _rotulos_unid_tempo_it() -> Dict[str, str]:
    return {
        "Segundos (s)": _tr("unid_t_s"),
        "Minutos (min)": _tr("unid_t_min"),
        "Horas (h)": _tr("unid_t_h"),
    }


def _rotulo_eixo_y_it(modo_y: str, *, fotoresposta: bool = False) -> str:
    if modo_y == "Corrente Absoluta (µA)":
        return _tr("eixo_corrente_ua")
    if modo_y == "Corrente Absoluta (nA)":
        return _tr("eixo_corrente_na")
    if modo_y == "Corrente Absoluta (mA)":
        return _tr("eixo_corrente_ma")
    if modo_y == "Corrente Absoluta (A)":
        return _tr("eixo_corrente_a")
    if modo_y == "Resposta Relativa ΔI/I₀ (%)":
        return _tr("eixo_fotoresposta_rel") if fotoresposta else _tr("eixo_resposta_rel")
    return _tr("eixo_corrente_norm")


def _render_bloco_covs(
    *,
    sufixo_key: str,
    legenda_it: str,
    covs_rotulo: Dict[str, float],
    usar_virgula: bool,
    cfg_plot: dict,
) -> None:
    """Exibe seletor e métricas de CoV (%) para o bloco atual."""
    st.markdown(f"#### {_tr('titulo_covs')}")
    todos_rotulos = list(covs_rotulo.keys())
    validos_padrao = [k for k, v in covs_rotulo.items() if np.isfinite(v)]
    if not validos_padrao:
        validos_padrao = todos_rotulos

    rotulos_cov = {
        "CoV I_pico (%)": _tr("cov_i_pico"),
        "CoV Sensibilidade (%)": _tr("cov_sensibilidade"),
        "CoV Recuperação (%)": _tr("cov_recuperacao"),
        "CoV Ruído Pré-Base (%)": _tr("cov_ruido_pre"),
        "CoV Ruído Purga (%)": _tr("cov_ruido_purga"),
    }

    selecionados = st.multiselect(
        _tr("selecionar_covs"),
        options=todos_rotulos,
        default=validos_padrao,
        format_func=lambda opt: rotulos_cov.get(opt, opt),
        key=f"it_cov_sel_{sufixo_key}",
    )

    if not selecionados:
        st.caption(_tr("nenhum_cov_selecionado"))
        return

    cols = st.columns(min(len(selecionados), 3))
    linhas_export = []
    for idx_c, nome_cov in enumerate(selecionados):
        val = covs_rotulo.get(nome_cov, np.nan)
        if np.isfinite(val):
            texto_metrica = f"{fmt_num(float(val), 2, usar_virgula)} %"
            val_export = round(float(val), 4)
        else:
            texto_metrica = "—"
            val_export = np.nan

        cols[idx_c % len(cols)].metric(rotulos_cov.get(nome_cov, nome_cov), texto_metrica)
        linhas_export.append({"Indicador": nome_cov, "Valor (%)": val_export})

    botao_download_csv(
        pd.DataFrame(linhas_export),
        f"CoVs_Ixt_{legenda_it}_{sufixo_key}",
        cfg_plot,
        f"it_cov_csv_{sufixo_key}",
        label=_tr("baixar_covs_csv"),
    )


def _montar_fig_bloco_it(
    *,
    titulo_base: str,
    legenda_it: str,
    lbl_x_it: str,
    lbl_y_it: str,
    t_plot_b: np.ndarray,
    y_it_b: np.ndarray,
    i_amp_orig_b: np.ndarray,
    curva_base_b: Optional[np.ndarray],
    mostrar_base_no_grafico: bool,
    converter_si_fn,
    janelas_exibir: List[Tuple[float, float]],
    pontos_t90_plot: List[Tuple[float, float]],
    pontos_trec_plot: List[Tuple[float, float]],
    t_ini_plot: float,
    t_max_corte: float,
    cor_curva_it: str,
    cor_faixa_it: str,
    rotulo_purga: str,
    marcar_pontos_cinetica: bool,
    cfg_plot: dict,
    nome_canonico_it: Optional[str] = None,
    series_cfg: Optional[Sequence[Mapping[str, str]]] = None,
) -> Figure:
    fig_it, ax_it = nova_figura_origin(cfg_plot, lbl_x_it, lbl_y_it, labelpad=7)
    try:
        y_todos_lim = [y_it_b]
        y_orig_plot: Optional[np.ndarray] = None
        y_base_plot: Optional[np.ndarray] = None
        if curva_base_b is not None and mostrar_base_no_grafico:
            y_orig_plot, _ = converter_si_fn(i_amp_orig_b)
            y_base_plot, _ = converter_si_fn(curva_base_b)
            y_todos_lim.extend([y_orig_plot, y_base_plot])

        if series_cfg:
            nome_ref = str(nome_canonico_it or "").strip() or legenda_it
            pts90_filt = [(tx, ty) for (tx, ty) in pontos_t90_plot if t_ini_plot <= tx <= t_max_corte]
            ptsrec_filt = [(tx, ty) for (tx, ty) in pontos_trec_plot if t_ini_plot <= tx <= t_max_corte]
            plotou_principal = False

            for pos_s, s_cfg in enumerate(series_cfg):
                orig_s = str(s_cfg.get("nome_original") or "")
                rot_s = str(s_cfg.get("rotulo") or orig_s)
                cor_s = str(s_cfg.get("cor") or cor_curva_it)
                if orig_s == nome_ref:
                    ax_it.plot(t_plot_b, y_it_b, color=cor_s, linewidth=1.4, label=rot_s, zorder=3 + pos_s)
                    plotou_principal = True
                elif orig_s == _SERIE_IT_BRUTO and y_orig_plot is not None:
                    ax_it.plot(t_plot_b, y_orig_plot, color=cor_s, alpha=0.55, lw=1.0, label=rot_s, zorder=2 + pos_s)
                elif orig_s == _SERIE_IT_DERIVA and y_base_plot is not None:
                    ax_it.plot(t_plot_b, y_base_plot, "--", color=cor_s, lw=1.2, label=rot_s, zorder=2 + pos_s)
                elif orig_s == _SERIE_IT_T90 and marcar_pontos_cinetica and pts90_filt:
                    tx90, ty90 = zip(*pts90_filt)
                    ax_it.plot(tx90, ty90, "o", color=cor_s, markersize=5.5, label=rot_s, zorder=4 + pos_s)
                elif orig_s == _SERIE_IT_TREC90 and marcar_pontos_cinetica and ptsrec_filt:
                    txr, tyr = zip(*ptsrec_filt)
                    ax_it.plot(txr, tyr, "s", color=cor_s, markersize=5.2, label=rot_s, zorder=4 + pos_s)

            if not plotou_principal:
                ax_it.plot(t_plot_b, y_it_b, color=cor_curva_it, linewidth=1.4, label=legenda_it, zorder=3)
        else:
            if y_orig_plot is not None and y_base_plot is not None:
                ax_it.plot(t_plot_b, y_orig_plot, color="#888888", alpha=0.55, lw=1.0, label=_SERIE_IT_BRUTO, zorder=2)
                ax_it.plot(t_plot_b, y_base_plot, "--", color="#C0392B", lw=1.2, label=_SERIE_IT_DERIVA, zorder=2)

            lbl_curva_prin = f"{legenda_it} (Drift Corrigido)" if curva_base_b is not None else legenda_it
            ax_it.plot(t_plot_b, y_it_b, color=cor_curva_it, linewidth=1.4, label=lbl_curva_prin, zorder=3)

            if marcar_pontos_cinetica:
                if pontos_t90_plot:
                    pts90_filt = [(tx, ty) for (tx, ty) in pontos_t90_plot if t_ini_plot <= tx <= t_max_corte]
                    if pts90_filt:
                        tx90, ty90 = zip(*pts90_filt)
                        ax_it.plot(tx90, ty90, "o", color="#D35400", markersize=5.5, label="Ponto t$_{90}$", zorder=5)
                if pontos_trec_plot:
                    ptsrec_filt = [(tx, ty) for (tx, ty) in pontos_trec_plot if t_ini_plot <= tx <= t_max_corte]
                    if ptsrec_filt:
                        txr, tyr = zip(*ptsrec_filt)
                        ax_it.plot(txr, tyr, "s", color="#1E8449", markersize=5.2, label="Ponto t$_{rec90}$", zorder=5)

        y_concat = np.concatenate(y_todos_lim)
        y_concat_fin = y_concat[np.isfinite(y_concat)]
        if len(y_concat_fin) > 0:
            y_span_it = max(1e-12, float(np.max(y_concat_fin) - np.min(y_concat_fin)))
            y_lim_inf = float(np.min(y_concat_fin)) - 0.10 * y_span_it
            y_lim_sup = float(np.max(y_concat_fin)) + 0.16 * y_span_it
            ax_it.set_ylim(y_lim_inf, y_lim_sup)
        else:
            y_lim_inf, y_lim_sup = -1.0, 1.0
        ax_it.set_xlim(t_ini_plot, t_max_corte)

        for j_ini, j_fim in janelas_exibir:
            if j_fim > t_ini_plot and j_ini < t_max_corte:
                ax_it.axvspan(max(t_ini_plot, j_ini), min(t_max_corte, j_fim), color=cor_faixa_it, alpha=0.55, lw=0, zorder=1)

        y_topo_txt = y_lim_inf + 0.94 * (y_lim_sup - y_lim_inf)
        if rotulo_purga.strip() and janelas_exibir:
            bordas_purga = [t_ini_plot]
            for j_ini, j_fim in janelas_exibir:
                bordas_purga.append(j_ini)
                bordas_purga.append(j_fim)
            bordas_purga.append(t_max_corte)
            for k_b in range(0, len(bordas_purga) - 1, 2):
                p_a = max(t_ini_plot, bordas_purga[k_b])
                p_b = min(t_max_corte, bordas_purga[k_b + 1])
                if (p_b - p_a) > 0.03 * (t_max_corte - t_ini_plot):
                    ax_it.text(
                        (p_a + p_b) / 2.0,
                        y_topo_txt,
                        rotulo_purga,
                        ha="center",
                        va="center",
                        fontsize=max(7, cfg_plot["font_ticks"] - 1),
                    )

        if titulo_base.strip():
            ax_it.set_title(titulo_base, fontsize=cfg_plot["font_labels"], pad=8)
        legenda_origin(ax_it, cfg_plot, loc="lower left")
        fig_it.tight_layout()
        return fig_it
    except Exception:
        plt.close(fig_it)
        raise


def _render_bloco_grafico(
    *,
    subtitulo: str,
    sufixo_key: str,
    titulo_base: str,
    legenda_it: str,
    lbl_x_it: str,
    lbl_y_it: str,
    sigla_t_plot: str,
    t_plot: np.ndarray,
    y_it: np.ndarray,
    i_amp_orig: np.ndarray,
    i_amp_si: np.ndarray,
    curva_base_si: Optional[np.ndarray],
    mostrar_base_no_grafico: bool,
    converter_si_fn,
    janelas_exibir: List[Tuple[float, float]],
    metricas_ciclos: List[dict],
    covs_rotulo: Dict[str, float],
    pontos_t90_plot: List[Tuple[float, float]],
    pontos_trec_plot: List[Tuple[float, float]],
    t_min_corte: float,
    t_max_corte: float,
    t_min_exibir: Optional[float] = None,
    cor_curva_it: str,
    cor_faixa_it: str,
    rotulo_purga: str,
    marcar_pontos_cinetica: bool,
    usar_virgula: bool,
    cfg_plot: dict,
    nome_canonico_it: Optional[str] = None,
    nome_arquivo_it: str = "",
    series_cfg: Optional[Sequence[Mapping[str, str]]] = None,
    col_y_export: Optional[str] = None,
) -> Dict[str, Any]:
    """Renderiza um gráfico Origin + tabela/métricas/CoVs/exportação para um recorte de ciclos."""
    st.markdown(f"### {subtitulo}")

    t_ini_plot = t_min_corte if t_min_exibir is None else max(t_min_corte, float(t_min_exibir))
    mask_bloco = (t_plot >= t_ini_plot) & (t_plot <= t_max_corte)
    if np.sum(mask_bloco) >= 2:
        t_plot_b = t_plot[mask_bloco]
        y_it_b = y_it[mask_bloco]
        i_amp_orig_b = i_amp_orig[mask_bloco]
        i_amp_si_b = i_amp_si[mask_bloco]
        curva_base_b = curva_base_si[mask_bloco] if curva_base_si is not None else None
    else:
        t_plot_b, y_it_b = t_plot, y_it
        i_amp_orig_b, i_amp_si_b = i_amp_orig, i_amp_si
        curva_base_b = curva_base_si

    def _gerar_fig_bloco() -> Figure:
        return _montar_fig_bloco_it(
            titulo_base=titulo_base,
            legenda_it=legenda_it,
            lbl_x_it=lbl_x_it,
            lbl_y_it=lbl_y_it,
            t_plot_b=t_plot_b,
            y_it_b=y_it_b,
            i_amp_orig_b=i_amp_orig_b,
            curva_base_b=curva_base_b,
            mostrar_base_no_grafico=mostrar_base_no_grafico,
            converter_si_fn=converter_si_fn,
            janelas_exibir=janelas_exibir,
            pontos_t90_plot=pontos_t90_plot,
            pontos_trec_plot=pontos_trec_plot,
            t_ini_plot=t_ini_plot,
            t_max_corte=t_max_corte,
            cor_curva_it=cor_curva_it,
            cor_faixa_it=cor_faixa_it,
            rotulo_purga=rotulo_purga,
            marcar_pontos_cinetica=marcar_pontos_cinetica,
            cfg_plot=cfg_plot,
            nome_canonico_it=nome_canonico_it,
            series_cfg=series_cfg,
        )

    fig_it = _gerar_fig_bloco()
    df_mc: Optional[pd.DataFrame] = None
    try:
        df_serie_export = pd.DataFrame(
            {
                "Amostra": legenda_it,
                "Arquivo": nome_arquivo_it,
                f"Tempo ({sigla_t_plot})": t_plot_b,
                "Corrente_Original (uA)": i_amp_orig_b * 1e6,
                "Corrente_Processada (uA)": i_amp_si_b * 1e6,
                col_y_export or lbl_y_it: y_it_b,
            }
        )
        if curva_base_b is not None:
            df_serie_export["Linha_Base_Estimada (uA)"] = curva_base_b * 1e6

        cg_it, cm_it = st.columns([2.15, 1.15])
        with cg_it:
            st.pyplot(fig_it)
        with cm_it:
            botao_download_figura(fig_it, f"Ixt_{legenda_it}_{sufixo_key}", cfg_plot, f"it_fig_{sufixo_key}")

            botao_download_csv(
                df_serie_export,
                f"Serie_Temporal_Ixt_{legenda_it}_{sufixo_key}",
                cfg_plot,
                f"it_serie_{sufixo_key}",
                label=_tr("baixar_serie_csv"),
            )

            if metricas_ciclos:
                st.markdown(f"#### {_tr('titulo_cinetica_ciclo')}")
                df_mc = pd.DataFrame(metricas_ciclos)
                df_mc.insert(0, "Amostra", legenda_it)
                if nome_arquivo_it:
                    df_mc.insert(1, "Arquivo", nome_arquivo_it)
                colunas_mc = {
                    "Amostra": _tr("col_amostra"),
                    "Arquivo": _tr("col_arquivo"),
                    "Ciclo": _tr("col_ciclo"),
                    f"Pulso ({sigla_t_plot})": _tr("col_pulso", unidade=sigla_t_plot),
                    "I_pico (µA)": _tr("col_i_pico"),
                    "Sensib. ΔI/I₀ (%)": _tr("col_sensibilidade"),
                    "Recuperação (%)": _tr("col_recuperacao"),
                }
                st.dataframe(df_mc, use_container_width=True, hide_index=True, column_config=colunas_mc)

                mc1, mc2 = st.columns(2)
                if df_mc["Sensib. ΔI/I₀ (%)"].notna().any():
                    mc1.metric(_tr("sensibilidade_media"), _fmt_metrica_num_it(float(df_mc["Sensib. ΔI/I₀ (%)"].mean()), 2, "%", usar_virgula))
                if df_mc["Recuperação (%)"].notna().any():
                    mc2.metric(_tr("recuperacao_media"), _fmt_metrica_num_it(float(df_mc["Recuperação (%)"].mean()), 1, "%", usar_virgula))

                mc3, mc4 = st.columns(2)
                if df_mc["t90 (s)"].notna().any():
                    mc3.metric(_tr("t90_medio"), _fmt_metrica_num_it(float(df_mc["t90 (s)"].mean()), 1, "s", usar_virgula))
                if df_mc["t_rec90 (s)"].notna().any():
                    mc4.metric(_tr("trec90_medio"), _fmt_metrica_num_it(float(df_mc["t_rec90 (s)"].mean()), 1, "s", usar_virgula))
                else:
                    mc4.metric(_tr("trec90_medio"), "< 90%")

                botao_download_csv(
                    df_mc,
                    f"Metricas_Ciclos_Ixt_{legenda_it}_{sufixo_key}",
                    cfg_plot,
                    f"it_ciclos_{sufixo_key}",
                    label=_tr("baixar_metricas_ciclos_csv"),
                )

            _render_bloco_covs(
                sufixo_key=sufixo_key,
                legenda_it=legenda_it,
                covs_rotulo=covs_rotulo,
                usar_virgula=usar_virgula,
                cfg_plot=cfg_plot,
            )
    finally:
        plt.close(fig_it)
    return {
        "construtor_fig": _gerar_fig_bloco,
        "df_serie": df_serie_export,
        "df_ciclos": df_mc,
    }


def _render_bloco_estabilidade_it(
    *,
    estado: Any,
    cfg_efetivo: Dict[str, Any],
    legenda_it: str,
    lbl_x_it: str,
    sigla_t_plot: str,
    fator_plot_para_seg: float,
    t_sec_raw: np.ndarray,
    i_si_raw: np.ndarray,
    v_raw: Optional[np.ndarray],
    cor_curva_it: Optional[str] = None,
    usar_virgula: bool,
) -> Optional[Dict[str, Any]]:
    st.markdown("#### " + _tr("titulo_estabilidade", formula="$I(t)/I(t_0)$"))
    ec1, ec2 = st.columns([1.4, 1.0])
    excluir_zero_v = ec1.checkbox(
        _tr("chk_excluir_0v"),
        value=True,
        key=estado.key("estab_excluir_0v"),
    )
    n_pts_t0 = int(
        ec2.number_input(
            _tr("pontos_iniciais_it0"),
            min_value=1,
            max_value=20,
            value=1,
            step=1,
            key=estado.key("estab_nt0"),
        )
    )

    res_est = executar_com_aviso_ui(
        analisar_estabilidade_it,
        t_sec_raw,
        i_si_raw,
        v_raw,
        excluir_zero_v_patamar=excluir_zero_v,
        n_pontos_t0=n_pts_t0,
        contexto=_tr("ctx_estabilidade"),
        fallback=None,
    )
    if res_est is None:
        return None

    if res_est["ponto_final_zero_v"]:
        if res_est["n_pontos_excluidos"] > 0:
            st.info(_tr("info_pontos_finais_0v_excluidos", qtd=res_est["n_finais_zero_v"]))
        else:
            msg_aviso(_tr("aviso_pontos_finais_0v_incluidos", qtd=res_est["n_finais_zero_v"]))

    def _gerar_fig_estab() -> Figure:
        return plotar_estabilidade_it(
            res_est,
            cfg_efetivo,
            xlabel=lbl_x_it,
            fator_tempo_para_plot=fator_plot_para_seg,
            exibir_bruto_zero_v=True,
            cor_patamar=cor_curva_it,
            rotulo_patamar=f"{legenda_it} — I(t)/I(t₀)",
        )

    fig_est = _gerar_fig_estab()
    try:
        df_est_csv = pd.DataFrame(
            {
                f"Tempo ({sigla_t_plot})": res_est["t_full"] / fator_plot_para_seg,
                "Tempo (s)": res_est["t_full"],
                "Corrente_Bruta (A)": res_est["i_full"],
                "I_sobre_I_t0": res_est["i_norm_full"],
                "Variacao_Acumulada (%)": res_est["variacao_acumulada_pct_full"],
                "No_Patamar_Calculo": res_est["mask_calc"],
            }
        )

        cg, cm = st.columns([2.0, 1.2])
        with cg:
            st.pyplot(fig_est)
        with cm:
            st.metric(_tr("metrica_it0_ref"), _fmt_metrica_cientifica_it(res_est.get("i_t0_a"), 3, "A", usar_virgula))
            st.metric(_tr("metrica_razao_final"), _fmt_metrica_num_it(res_est.get("razao_final_i_i0"), 4, "", usar_virgula))
            st.metric(_tr("metrica_var_acum_final"), _fmt_metrica_num_it(res_est.get("variacao_acumulada_final_pct"), 2, "%", usar_virgula))
            st.metric(_tr("metrica_var_max_abs"), _fmt_metrica_num_it(res_est.get("variacao_max_abs_pct"), 2, "%", usar_virgula))
            if np.isfinite(res_est.get("cov_patamar_pct", np.nan)):
                st.metric(_tr("metrica_cov_patamar"), _fmt_metrica_num_it(res_est["cov_patamar_pct"], 2, "%", usar_virgula))
            st.caption(
                _tr(
                    "pontos_analisados_patamar",
                    patamar=res_est["n_pontos_patamar"],
                    brutos=res_est["n_pontos_brutos"],
                )
            )
            botao_download_figura(fig_est, f"Estabilidade_Ixt_{legenda_it}", cfg_efetivo, estado.key("est_fig"))
            botao_download_csv(
                df_est_csv,
                f"Estabilidade_Ixt_{legenda_it}",
                cfg_efetivo,
                estado.key("est_csv"),
                label=_tr("baixar_estabilidade_csv"),
            )
    finally:
        plt.close(fig_est)

    return {
        "construtor_fig": _gerar_fig_estab,
        "df_csv": df_est_csv,
        "mask_patamar": res_est["mask_patamar"],
    }


def _render_bloco_dinamica_it(
    *,
    estado: Any,
    cfg_efetivo: Dict[str, Any],
    legenda_it: str,
    lbl_x_it: str,
    sigla_t_plot: str,
    fator_plot_para_seg: float,
    t_sec_raw: np.ndarray,
    i_si_raw: np.ndarray,
    mask_patamar: Optional[np.ndarray],
    cor_curva_it: Optional[str] = None,
    usar_virgula: bool,
) -> Optional[Dict[str, Any]]:
    st.markdown("#### " + _tr("titulo_dinamica", formula="$dI/dt$"))
    dc1, dc2, dc3 = st.columns([1.2, 1.0, 0.9])
    apenas_patamar = dc1.checkbox(
        _tr("chk_restringir_patamar"),
        value=True,
        key=estado.key("din_pat"),
    )
    prom_rel = float(
        dc2.slider(
            _tr("prominencia_picos_vales"),
            min_value=1,
            max_value=50,
            value=5,
            step=1,
            key=estado.key("din_prom"),
        )
    ) / 100.0
    unid_din = dc3.selectbox(
        _tr("escala_corrente"),
        ["µA", "mA", "nA", "A"],
        index=0,
        key=estado.key("din_unid"),
    )

    res_din = executar_com_aviso_ui(
        analisar_dinamica_temporal_it,
        t_sec_raw,
        i_si_raw,
        mask_ativo=mask_patamar if (apenas_patamar and mask_patamar is not None) else None,
        prominencia_rel=prom_rel,
        contexto=_tr("ctx_dinamica"),
        fallback=None,
    )
    if res_din is None:
        return None

    def _gerar_fig_din() -> Figure:
        return plotar_dinamica_it(
            res_din,
            cfg_efetivo,
            fator_tempo_para_plot=fator_plot_para_seg,
            xlabel=lbl_x_it,
            unidade_corrente=unid_din,
            mostrar_extremos=True,
            cor_corrente=cor_curva_it,
            rotulo_corrente=f"{legenda_it} — I(t)",
        )

    fig_din = _gerar_fig_din()
    try:
        df_din_csv = pd.DataFrame(
            {
                f"Tempo ({sigla_t_plot})": res_din["t_sec"] / fator_plot_para_seg,
                "Tempo (s)": res_din["t_sec"],
                "Corrente (A)": res_din["i_si"],
                "dI_dt (A/s)": res_din["di_dt_a_s"],
            }
        )

        cg, cm = st.columns([2.0, 1.2])
        with cg:
            st.pyplot(fig_din)
        with cm:
            st.metric(_tr("metrica_taxa_deriva"), _fmt_metrica_num_it(res_din.get("taxa_deriva_pct_min"), 3, "%/min", usar_virgula))
            st.metric(_tr("metrica_didt_medio"), _fmt_metrica_cientifica_it(res_din.get("di_dt_media_a_s"), 2, "A/s", usar_virgula))
            st.metric(_tr("metrica_picos_vales"), f"{res_din['n_picos']} / {res_din['n_vales']}")
            if res_din["n_picos"] > 0 and res_din["n_vales"] > 0:
                st.metric(_tr("metrica_modulacao"), _fmt_metrica_num_it(res_din.get("modulacao_pct"), 2, "%", usar_virgula))
            if np.isfinite(res_din.get("periodo_medio_s", np.nan)):
                st.metric(_tr("metrica_periodo_medio"), _fmt_metrica_num_it(res_din["periodo_medio_s"], 1, "s", usar_virgula))

            botao_download_figura(fig_din, f"Dinamica_Ixt_{legenda_it}", cfg_efetivo, estado.key("din_fig"))
            botao_download_csv(
                df_din_csv,
                f"Dinamica_dIdt_Ixt_{legenda_it}",
                cfg_efetivo,
                estado.key("din_csv"),
                label=_tr("baixar_dinamica_csv"),
            )
    finally:
        plt.close(fig_din)

    return {
        "construtor_fig": _gerar_fig_din,
        "df_csv": df_din_csv,
        "res_din": res_din,
    }


def _render_modo_fotoresposta_it(
    *,
    estado: Any,
    entrada: Any,
    cfg_plot: dict,
    coletor: ColetorResultados,
) -> None:
    """Renderiza o Modo 2 dedicado a fotoresposta sob iluminação AM 1,5G e comparação multi-amostra."""
    if entrada.vazia:
        _podar_estado_it(estado, modo_ativo=_MODO_FOTORESPOSTA_IT, limpar_series=True)
        with st.expander(_tr("expander_previa_foto"), expanded=False):
            st.caption(_tr("previa_foto"))
        msg_sem_dados(_tr("sem_dados_foto"))
        return

    lidos = ler_arquivos(entrada, extrair_keithley_it, contexto_erro=_tr("ctx_arquivo_foto"))
    if not lidos:
        _podar_estado_it(estado, modo_ativo=_MODO_FOTORESPOSTA_IT, limpar_series=True)
        return

    df_0, meta_0, info_escala_0 = lidos[0].resultado
    _, col_v_0 = extrair_coluna_tensao_it(meta_0, df_0, info_escala_0)

    rotulos_unid_bruta = _rotulos_unid_bruta_it()
    rotulos_modo_y = _rotulos_modo_y_it()
    rotulos_unid_t = _rotulos_unid_tempo_it()

    with st.expander(_tr("expander_params_foto"), expanded=True):
        info_v_txt = _tr("info_col_tensao", col_v=col_v_0) if col_v_0 else ""
        med_f0_txt = f"{info_escala_0['mediana_abs_bruta']:.4g}" if np.isfinite(info_escala_0.get("mediana_abs_bruta", np.nan)) else "—"
        unid_sug_foto = rotulos_unid_bruta.get(info_escala_0["unidade_sugerida"], info_escala_0["unidade_sugerida"])
        st.caption(
            _tr(
                "inspecao_arquivo_foto",
                nome=lidos[0].nome,
                col_i=info_escala_0["col_i"],
                mediana=med_f0_txt,
                unid_sugerida=unid_sug_foto,
                info_v=info_v_txt,
            )
        )

        p1, p2, p3 = st.columns([1.35, 1.0, 1.0])
        titulo_foto = p1.text_input(
            _tr("titulo_grafico_opcional"),
            value="",
            key=estado.key("foto_titulo"),
        )
        opcoes_unid_bruta_foto = [
            "A (Ampere — Padrão Keithley)",
            "µA (Microampere)",
            "mA (Miliampere)",
            "nA (Nanoampere)",
        ]
        opcoes_modo_y_foto = [
            "Corrente Absoluta (µA)",
            "Corrente Absoluta (nA)",
            "Corrente Absoluta (mA)",
            "Corrente Absoluta (A)",
            "Resposta Relativa ΔI/I₀ (%)",
            "Corrente Normalizada (I/I₀)",
        ]
        unid_i_bruta = p2.selectbox(
            _tr("unidade_corrente_bruta"),
            options=opcoes_unid_bruta_foto,
            format_func=lambda o: rotulos_unid_bruta.get(o, o),
            index=obter_indice_opcao_sessao(st.session_state, "it_trans", "foto_unid_bruta", opcoes_unid_bruta_foto, 0),
            key=estado.key("foto_unid_bruta"),
        )
        modo_y_foto = p3.selectbox(
            _tr("grandeza_eixo_y"),
            options=opcoes_modo_y_foto,
            format_func=lambda o: rotulos_modo_y.get(o, o),
            index=obter_indice_opcao_sessao(st.session_state, "it_trans", "foto_modo_y", opcoes_modo_y_foto, 0),
            key=estado.key("foto_modo_y"),
        )

        p4, p5, p6, p7 = st.columns(4)
        opcoes_t_in_foto = ["Segundos (s)", "Minutos (min)", "Horas (h)"]
        opcoes_t_out_foto = ["Minutos (min)", "Segundos (s)", "Horas (h)"]
        unid_tempo_entrada = p4.selectbox(
            _tr("unidade_tempo_arquivo"),
            opcoes_t_in_foto,
            format_func=lambda o: rotulos_unid_t.get(o, o),
            index=obter_indice_opcao_sessao(st.session_state, "it_trans", "foto_t_in", opcoes_t_in_foto, 0),
            key=estado.key("foto_t_in"),
        )
        unid_tempo_plot = p5.selectbox(
            _tr("unidade_tempo_eixo_x"),
            opcoes_t_out_foto,
            format_func=lambda o: rotulos_unid_t.get(o, o),
            index=obter_indice_opcao_sessao(st.session_state, "it_trans", "foto_t_out", opcoes_t_out_foto, 0),
            key=estado.key("foto_t_out"),
        )
        zerar_t0 = p6.checkbox(
            _tr("chk_zerar_t0"),
            value=obter_bool_sessao(st.session_state, "it_trans", "foto_z_t0", True),
            key=estado.key("foto_z_t0"),
        )
        descartar_ultimo = p7.checkbox(
            _tr("chk_descartar_ultimo_foto"),
            value=obter_bool_sessao(st.session_state, "it_trans", "foto_drop_last", True),
            key=estado.key("foto_drop_last"),
        )

        st.markdown(f"**{_tr('janelas_iluminacao')}:**")
        j1, j2, j3, j4, j5 = st.columns([1.2, 1.75, 0.7, 0.65, 0.65])
        opcoes_ciclos_foto = ["Lista Manual de Intervalos", "Periódico Automático", "Sem Faixas (Estabilidade Contínua)"]
        rotulos_ciclos_foto = {
            "Lista Manual de Intervalos": _tr("ciclos_lista_manual"),
            "Periódico Automático": _tr("ciclos_periodico"),
            "Sem Faixas (Estabilidade Contínua)": _tr("ciclos_sem_faixas_foto"),
        }
        modo_ciclos_foto = j1.radio(
            _tr("definicao_on_off"),
            opcoes_ciclos_foto,
            format_func=lambda o: rotulos_ciclos_foto.get(o, o),
            index=obter_indice_opcao_sessao(st.session_state, "it_trans", "foto_modo_ciclos", opcoes_ciclos_foto, 0),
            key=estado.key("foto_modo_ciclos"),
        )
        salvar_param_sessao(st.session_state, "it_trans", "foto_unid_bruta", str(unid_i_bruta))
        salvar_param_sessao(st.session_state, "it_trans", "foto_modo_y", str(modo_y_foto))
        salvar_param_sessao(st.session_state, "it_trans", "foto_t_in", str(unid_tempo_entrada))
        salvar_param_sessao(st.session_state, "it_trans", "foto_t_out", str(unid_tempo_plot))
        salvar_param_sessao(st.session_state, "it_trans", "foto_z_t0", bool(zerar_t0))
        salvar_param_sessao(st.session_state, "it_trans", "foto_drop_last", bool(descartar_ultimo))
        salvar_param_sessao(st.session_state, "it_trans", "foto_modo_ciclos", str(modo_ciclos_foto))

        if unid_tempo_plot.startswith("Minutos"):
            sigla_t_plot = "min"
            fator_plot_para_seg = 60.0
            lbl_x_foto = _tr("eixo_tempo_min")
        elif unid_tempo_plot.startswith("Horas"):
            sigla_t_plot = "h"
            fator_plot_para_seg = 3600.0
            lbl_x_foto = _tr("eixo_tempo_h")
        else:
            sigla_t_plot = "s"
            fator_plot_para_seg = 1.0
            lbl_x_foto = _tr("eixo_tempo_s")

        janelas_luz: List[Tuple[float, float]] = []
        if modo_ciclos_foto == "Lista Manual de Intervalos":
            str_jan_foto = j2.text_input(
                _tr("pulsos_luz", unidade=sigla_t_plot),
                value="1-2, 3-4, 5-6",
                key=estado.key("foto_str_jan"),
            )
            janelas_luz = _parsear_janelas_it(str_jan_foto)
        elif modo_ciclos_foto == "Periódico Automático":
            jc1, jc2, jc3, jc4 = j2.columns(4)
            t_ini_1 = float(jc1.number_input(_tr("primeiro_pulso_on"), 0.0, 1e5, 1.0, step=0.5, key=estado.key("foto_p_ini")))
            dur_on = float(jc2.number_input(_tr("duracao_on"), 0.01, 1e4, 1.0, step=0.5, key=estado.key("foto_p_on")))
            dur_off = float(jc3.number_input(_tr("duracao_off"), 0.01, 1e4, 1.0, step=0.5, key=estado.key("foto_p_off")))
            n_ciclos_p = int(jc4.number_input(_tr("num_ciclos"), 1, 100, 3, key=estado.key("foto_p_n")))
            janelas_luz = _gerar_janelas_periodicas_it(t_ini_1, dur_on, dur_off, n_ciclos_p)

        rotulo_luz = j3.text_input(_tr("rotulo_on"), value=_tr("padrao_rotulo_on"), key=estado.key("foto_rot_luz"))
        rotulo_escuro = j4.text_input(_tr("rotulo_off"), value=_tr("padrao_rotulo_off"), key=estado.key("foto_rot_esc"))
        cor_faixa_foto = j5.color_picker(_tr("cor_faixa"), value="#FFE082", key=estado.key("foto_cor_faixa"))

        cfg_efetivo = seletor_preset_ui(cfg_plot, estado, mostrar_paleta=True)

    usar_virgula = bool(cfg_efetivo.get("usar_virgula", True))
    fator_t_in_sec = {"Segundos (s)": 1.0, "Minutos (min)": 60.0, "Horas (h)": 3600.0}[unid_tempo_entrada]
    fator_i_bruta_si = {
        "A (Ampere — Padrão Keithley)": 1.0,
        "µA (Microampere)": 1e-6,
        "mA (Miliampere)": 1e-3,
        "nA (Nanoampere)": 1e-9,
    }[unid_i_bruta]

    nomes_can = _extrair_nomes_canonicos_it([arq_l.nome for arq_l in lidos])
    curvas_foto: List[Dict[str, Any]] = []
    for arq_l, nome_can in zip(lidos, nomes_can):
        df_c, meta_c, info_c = arq_l.resultado
        v_raw_c, _ = extrair_coluna_tensao_it(meta_c, df_c, info_c)
        t_sec_c, i_si_c, v_arr_c, diag_c = _preparar_serie_temporal_it(
            df_c,
            info_c,
            fator_t_in_sec=fator_t_in_sec,
            fator_i_si=fator_i_bruta_si,
            v_raw=v_raw_c,
            zerar_t0=zerar_t0,
            descartar_ultimo=descartar_ultimo,
            isolar_pico_inicial=False,
        )
        if diag_c["n_oflo_descartados"] > 0:
            msg_aviso(_tr("aviso_oflo_foto", arquivo=arq_l.nome, qtd=diag_c["n_oflo_descartados"]))
        elif diag_c["n_nao_finitos_descartados"] > 0:
            msg_aviso(_tr("aviso_nao_finitos_foto", arquivo=arq_l.nome, qtd=diag_c["n_nao_finitos_descartados"]))
        t_plot_c = t_sec_c / fator_plot_para_seg
        if len(t_plot_c) < 2 or float(np.max(t_plot_c)) <= float(np.min(t_plot_c)):
            continue
        curvas_foto.append(
            {
                "nome": arq_l.nome,
                "nome_canonico": nome_can,
                "t_plot": t_plot_c,
                "i_si": i_si_c,
                "v_raw": v_arr_c,
            }
        )

    if not curvas_foto:
        _podar_estado_it(estado, modo_ativo=_MODO_FOTORESPOSTA_IT, limpar_series=True)
        msg_aviso(_tr("aviso_nenhuma_curva_foto"))
        return

    assin_arqs_foto = hashlib.sha1(
        "|".join(f"{c['nome_canonico']}:{len(c['t_plot'])}" for c in curvas_foto).encode("utf-8")
    ).hexdigest()[:10]
    _podar_estado_it(
        estado,
        modo_ativo=_MODO_FOTORESPOSTA_IT,
        assin_arqs_foto_ativa=assin_arqs_foto,
    )

    with st.expander(_tr("expander_sel_curvas_foto"), expanded=len(curvas_foto) > 1):
        nomes_disp_foto = [c["nome_canonico"] for c in curvas_foto]
        selecionados_foto = st.multiselect(
            _tr("curvas_incluidas_foto"),
            options=nomes_disp_foto,
            default=nomes_disp_foto,
            key=estado.key("foto_sel_files", assin_arqs_foto),
        )

    ativas_foto = [c for c in curvas_foto if c["nome_canonico"] in selecionados_foto]
    if not ativas_foto:
        _podar_estado_it(
            estado,
            modo_ativo=_MODO_FOTORESPOSTA_IT,
            assin_arqs_foto_ativa=assin_arqs_foto,
            limpar_series=True,
        )
        msg_sem_dados(_tr("selecione_curva_foto"))
        return

    cfg_series_foto = render_controle_series(
        [c["nome_canonico"] for c in ativas_foto],
        cfg_efetivo,
        _KEY_SERIES_IT_FOTO,
        titulo=_tr("titulo_series_foto"),
    )
    ativas_ord = aplicar_config_series_it(ativas_foto, cfg_series_foto)
    if not ativas_ord:
        _podar_estado_it(
            estado,
            modo_ativo=_MODO_FOTORESPOSTA_IT,
            assin_arqs_foto_ativa=assin_arqs_foto,
            limpar_series=True,
        )
        return

    t_min_abs = float(min(np.min(c["t_plot"]) for c in ativas_ord))
    t_max_abs = float(max(np.max(c["t_plot"]) for c in ativas_ord))
    if t_max_abs <= t_min_abs:
        msg_aviso(_tr("aviso_tempo_constante_foto"))
        return

    chave_sl_foto = estado.key("slider_corte", _MODO_FOTORESPOSTA_IT)
    chave_escala_t = estado.key("foto_escala_t_prev")
    escala_t_atual = (unid_tempo_entrada, sigla_t_plot, bool(zerar_t0))
    if st.session_state.get(chave_escala_t) != escala_t_atual:
        st.session_state[chave_escala_t] = escala_t_atual
        st.session_state[chave_sl_foto] = (t_min_abs, t_max_abs)

    if chave_sl_foto in st.session_state:
        prev_tf = st.session_state[chave_sl_foto]
        if isinstance(prev_tf, (tuple, list)) and len(prev_tf) == 2:
            try:
                p0, p1 = float(prev_tf[0]), float(prev_tf[1])
                c0 = float(min(max(p0, t_min_abs), t_max_abs))
                c1 = float(min(max(p1, t_min_abs), t_max_abs))
                st.session_state[chave_sl_foto] = (c0, c1) if c1 > c0 else (t_min_abs, t_max_abs)
            except (TypeError, ValueError):
                st.session_state[chave_sl_foto] = (t_min_abs, t_max_abs)
        else:
            st.session_state[chave_sl_foto] = (t_min_abs, t_max_abs)

    kwargs_sl_f: Dict[str, Any] = {
        "min_value": t_min_abs,
        "max_value": t_max_abs,
        "key": chave_sl_foto,
    }
    if chave_sl_foto not in st.session_state:
        kwargs_sl_f["value"] = (t_min_abs, t_max_abs)
    t_min_corte, t_max_corte = st.slider(
        _tr("janela_temporal_foto", eixo_x=lbl_x_foto),
        **kwargs_sl_f,
    )
    if t_max_corte <= t_min_corte:
        msg_aviso(_tr("aviso_janela_invalida"))
        return

    janelas_validas = sorted(
        [(a, b) for (a, b) in janelas_luz if b > t_min_corte and a < t_max_corte],
        key=lambda par: par[0],
    )

    prep_foto = executar_com_aviso_ui(
        montar_tabela_comparativa_fotoresposta,
        ativas_ord,
        janelas_validas,
        fator_plot_para_seg=fator_plot_para_seg,
        t_min=t_min_corte,
        t_max=t_max_corte,
        contexto=_tr("ctx_analise_foto"),
        fallback=None,
    )
    if prep_foto is None:
        return
    series_foto, df_resumo_foto, df_ciclos_foto = prep_foto
    if not series_foto:
        msg_aviso(_tr("aviso_sem_pontos_janela_foto"))
        return

    mapa_avisos_core = {
        "Janelas ON/OFF sobrepostas ou encostadas foram mescladas automaticamente.": _tr("aviso_core_janelas_mescladas"),
        "Nenhum trecho no escuro fora das janelas ON/OFF.": _tr("aviso_core_sem_trecho_escuro"),
    }
    avisos_vistos: set[str] = set()
    for item_av in series_foto:
        for txt_av in item_av["foto"].get("avisos", ()):
            if txt_av not in avisos_vistos:
                avisos_vistos.add(txt_av)
                st.info(f"ℹ️ {mapa_avisos_core.get(txt_av, txt_av)}")

    for item_f in series_foto:
        foto = item_f["foto"]
        payload_foto: Dict[str, Any] = {"foto_n_ciclos": int(foto["n_ciclos"])}
        for chave_reg, chave_f in (
            ("foto_i_escuro", "i_escuro_medio_a"),
            ("foto_i_luz", "i_luz_medio_a"),
            ("foto_delta_i", "delta_i_medio_a"),
            ("foto_ganho_pct", "ganho_medio_pct"),
            ("foto_razao_on_off", "razao_on_off_media"),
            ("foto_retencao_pct", "retencao_final_pct"),
            ("foto_decaimento_pct", "decaimento_total_pct"),
            ("foto_cov_delta_i_pct", "cov_delta_i_pct"),
            ("foto_deriva_pct_min", "taxa_deriva_pct_min"),
            ("foto_var_acumulada_pct", "variacao_acumulada_final_pct"),
        ):
            val_f = foto.get(chave_f)
            if val_f is not None and np.isfinite(float(val_f)):
                payload_foto[chave_reg] = float(val_f)
        coletor.adicionar(
            item_f["nome_canonico"],
            payload_foto,
            unidades=UNIDADES_FOTORESPOSTA_REGISTRO,
            meta={
                "modo": _MODO_FOTORESPOSTA_IT,
                "arquivo": item_f["nome"],
                "rotulo_legenda": item_f["label"],
                "cor_serie": item_f["color"],
                "unidade_corrente_bruta": unid_i_bruta.split(" ")[0],
                "unidade_tempo": sigla_t_plot,
                "n_ciclos_on_off": int(foto["n_ciclos"]),
                "janela_tempo": [float(t_min_corte), float(t_max_corte)],
            },
        )

    n_ciclos_max = max((int(s["foto"]["n_ciclos"]) for s in series_foto), default=0)
    razoes_f = [float(s["foto"]["razao_on_off_media"]) for s in series_foto if np.isfinite(s["foto"]["razao_on_off_media"])]
    retencoes_f = [float(s["foto"]["retencao_final_pct"]) for s in series_foto if np.isfinite(s["foto"]["retencao_final_pct"])]
    melhor_razao = max(razoes_f) if razoes_f else float("nan")
    melhor_ret = max(retencoes_f) if retencoes_f else float("nan")

    linha_metricas(
        [
            (_tr("metrica_curvas_ativas"), len(series_foto)),
            (_tr("metrica_ciclos_on_off"), n_ciclos_max),
            (_tr("metrica_melhor_razao"), fmt_num(melhor_razao, 2, usar_virgula) if np.isfinite(melhor_razao) else "—"),
            (_tr("metrica_melhor_retencao"), f"{fmt_num(melhor_ret, 1, usar_virgula)} %" if np.isfinite(melhor_ret) else "—"),
        ],
        usar_virgula=usar_virgula,
        casas=2,
    )

    def _gerar_fig_foto() -> Figure:
        return plotar_comparacao_fotoresposta_it(
            series_foto,
            cfg_efetivo,
            modo_y=modo_y_foto,
            xlabel=lbl_x_foto,
            ylabel=_rotulo_eixo_y_it(modo_y_foto, fotoresposta=True),
            titulo=titulo_foto.strip() or None,
            janelas_luz=janelas_validas,
            cor_faixa=cor_faixa_foto,
            rotulo_luz=rotulo_luz,
            rotulo_escuro=rotulo_escuro,
            limites_x=(t_min_corte, t_max_corte),
        )

    fig_foto = executar_com_aviso_ui(_gerar_fig_foto, contexto=_tr("ctx_plot_foto"), fallback=None)
    rotulo_base_foto = series_foto[0]["label"]

    frames_curvas_foto: List[pd.DataFrame] = []
    for item_f in series_foto:
        y_conv_f, lbl_y_f = converter_corrente_foto_para_eixo_y(
            item_f["i_si"],
            modo_y=modo_y_foto,
            i_escuro_ref_a=item_f["foto"]["i_escuro_ref_a"],
        )
        frames_curvas_foto.append(
            pd.DataFrame(
                {
                    "Serie": item_f["label"],
                    "Arquivo": item_f["nome"],
                    f"Tempo ({sigla_t_plot})": item_f["t_plot"],
                    "Corrente (uA)": item_f["i_si"] * 1e6,
                    lbl_y_f: y_conv_f,
                }
            )
        )
    df_curvas_foto = pd.concat(frames_curvas_foto, ignore_index=True)

    st.markdown("#### " + _tr("titulo_curvas_foto", formula="$I \\times t$"))
    tem_fig_foto = fig_foto is not None
    try:
        cg_f, cm_f = st.columns([2.15, 1.15])
        with cg_f:
            if fig_foto is not None:
                st.pyplot(fig_foto)
        with cm_f:
            if fig_foto is not None:
                botao_download_figura(fig_foto, f"Fotoresposta_Ixt_{rotulo_base_foto}", cfg_efetivo, estado.key("foto_fig"))
            botao_download_csv(
                df_curvas_foto,
                f"Curvas_Fotoresposta_Ixt_{rotulo_base_foto}",
                cfg_efetivo,
                estado.key("foto_csv_curvas"),
                label=_tr("baixar_series_foto_csv"),
            )
            validas_foto = [s for s in series_foto if s["foto"]["tem_fotoresposta"]]
            if validas_foto:
                dest = max(
                    validas_foto,
                    key=lambda it: abs(float(it["foto"]["delta_i_abs_medio_a"])),
                )
                fd = dest["foto"]
                st.caption(f"**{_tr('maior_fotoresposta')}:** {dest['label']}")
                st.metric(_tr("metrica_delta_i_medio"), f"{fmt_num(fd['delta_i_medio_a'] * 1e6, 3, usar_virgula)} µA")
                if np.isfinite(fd["ganho_medio_pct"]):
                    st.metric(_tr("metrica_ganho_medio"), f"{fmt_num(fd['ganho_medio_pct'], 1, usar_virgula)} %")
                if np.isfinite(fd["razao_on_off_media"]):
                    st.metric(_tr("metrica_razao_on_off"), fmt_num(fd["razao_on_off_media"], 2, usar_virgula))
                if np.isfinite(fd["retencao_final_pct"]):
                    st.metric(_tr("metrica_retencao_ultimo"), f"{fmt_num(fd['retencao_final_pct'], 1, usar_virgula)} %")
            else:
                st.info(_tr("info_sem_fotoresposta"))
    finally:
        if fig_foto is not None:
            plt.close(fig_foto)

    st.markdown(f"#### {_tr('titulo_resumo_foto')}")
    mapa_obs_foto = {
        "Sem faixas ON/OFF (estabilidade contínua).": _tr("obs_sem_faixas"),
        "Sinal constante / ruído sem fotocorrente mensurável.": _tr("obs_sinal_constante"),
        "1 ciclo ON/OFF (retenção/CoV ciclo a ciclo requer ≥ 2 ciclos).": _tr("obs_um_ciclo"),
    }
    df_resumo_exib = df_resumo_foto.copy()
    if "Observação" in df_resumo_exib.columns:
        df_resumo_exib["Observação"] = df_resumo_exib["Observação"].map(lambda v: mapa_obs_foto.get(v, v))
    colunas_resumo_foto = {
        "Série": _tr("col_serie"),
        "Arquivo": _tr("col_arquivo"),
        "Ciclos ON/OFF": _tr("col_ciclos_on_off"),
        "I_OFF Médio (µA)": _tr("col_i_off_medio"),
        "I_ON Médio (µA)": _tr("col_i_on_medio"),
        "ΔI Médio (µA)": _tr("col_delta_i_medio"),
        "Ganho ΔI/I_OFF (%)": _tr("col_ganho_pct"),
        "Razão I_ON/I_OFF": _tr("col_razao_on_off"),
        "Retenção N/1 (%)": _tr("col_retencao_n1"),
        "Decaimento (%)": _tr("col_decaimento"),
        "Deriva (%/min)": _tr("col_deriva_min"),
        "Var. Acum. (%)": _tr("col_var_acum"),
        "Observação": _tr("col_observacao"),
    }
    st.dataframe(df_resumo_exib, use_container_width=True, hide_index=True, column_config=colunas_resumo_foto)
    botao_download_csv(
        df_resumo_foto,
        f"Resumo_Fotoresposta_Ixt_{rotulo_base_foto}",
        cfg_efetivo,
        estado.key("foto_csv_resumo"),
        label=_tr("baixar_resumo_foto_csv"),
    )

    if not df_ciclos_foto.empty:
        colunas_ciclos_foto = {
            "Série": _tr("col_serie"),
            "Arquivo": _tr("col_arquivo"),
            "Ciclo": _tr("col_ciclo"),
            "Início": _tr("col_inicio"),
            "Fim": _tr("col_fim"),
            "Ganho (%)": _tr("col_ganho_ciclo"),
            "Razão I_ON/I_OFF": _tr("col_razao_on_off"),
            "Retenção vs C1 (%)": _tr("col_retencao_c1"),
        }
        with st.expander(_tr("expander_ciclos_foto"), expanded=False):
            st.dataframe(df_ciclos_foto, use_container_width=True, hide_index=True, column_config=colunas_ciclos_foto)
            botao_download_csv(
                df_ciclos_foto,
                f"Ciclos_Fotoresposta_Ixt_{rotulo_base_foto}",
                cfg_efetivo,
                estado.key("foto_csv_ciclos"),
                label=_tr("baixar_ciclos_foto_csv"),
            )

    st.divider()
    assinatura_zip_foto = _montar_assinatura_zip_it(
        cfg_series_foto,
        [(s["t_plot"], s["i_si"]) for s in series_foto],
        entrada.opcoes,
        cfg_efetivo,
        _MODO_FOTORESPOSTA_IT,
        titulo_foto,
        unid_i_bruta,
        modo_y_foto,
        unid_tempo_entrada,
        unid_tempo_plot,
        zerar_t0,
        descartar_ultimo,
        janelas_validas,
        cor_faixa_foto,
        rotulo_luz,
        rotulo_escuro,
        t_min_corte,
        t_max_corte,
        st.session_state.get("idioma", DEFAULT_LOCALE),
    )

    def _construir_zip_foto() -> bytes:
        tabelas_zip: Dict[str, pd.DataFrame] = {
            "tabelas/resumo_fotoresposta.csv": df_resumo_foto,
            "dados/curvas_fotoresposta.csv": df_curvas_foto,
        }
        if not df_ciclos_foto.empty:
            tabelas_zip["tabelas/ciclos_on_off_fotoresposta.csv"] = df_ciclos_foto

        figuras_zip: Dict[str, Figure] = {}
        try:
            if tem_fig_foto:
                figuras_zip[f"figuras/fotoresposta_{nome_seguro_arquivo(rotulo_base_foto)}"] = _gerar_fig_foto()

            return exportar_resultados_zip(
                cfg_efetivo,
                tabelas=tabelas_zip,
                figuras=figuras_zip,
                metadados={
                    "modulo": TITLE,
                    "modo_trabalho": _MODO_FOTORESPOSTA_IT,
                    "arquivos": [s["nome"] for s in series_foto],
                    "nomes_canonicos": [s["nome_canonico"] for s in series_foto],
                    "series_config": cfg_series_foto,
                    "unidade_tempo": sigla_t_plot,
                    "modo_y": modo_y_foto,
                    "janelas_luz": janelas_validas,
                },
                fechar_figuras=True,
            )
        except Exception:
            for fig_aberta in figuras_zip.values():
                plt.close(fig_aberta)
            raise

    render_botao_exportacao_zip(
        estado,
        cfg_efetivo,
        _construir_zip_foto,
        assinatura=assinatura_zip_foto,
        nome_arquivo=f"Pacote_Fotoresposta_Ixt_{nome_seguro_arquivo(rotulo_base_foto)}.zip",
        label_gerar=_tr("gerar_zip_foto"),
        label_baixar=_tr("baixar_zip_foto"),
    )


def _render_corpo(cfg_plot: dict, coletor: ColetorResultados) -> None:
    estado = namespace_estado("it")

    cabecalho_secao(
        _tr("cabecalho_titulo"),
        _tr("cabecalho_descricao"),
        icone=ICON,
    )

    chave_modo_it = estado.key("modo_trabalho")
    modo_salvo_it = estado.get("modo_salvo")
    if chave_modo_it not in st.session_state and modo_salvo_it in _MODOS_TRABALHO_IT:
        st.session_state[chave_modo_it] = modo_salvo_it
    elif chave_modo_it in st.session_state and st.session_state[chave_modo_it] not in _MODOS_TRABALHO_IT:
        st.session_state[chave_modo_it] = _MODO_SENSORES_IT

    rotulos_trabalho = {
        _MODO_SENSORES_IT: _tr("modo_trabalho_sensores"),
        _MODO_FOTORESPOSTA_IT: _tr("modo_trabalho_fotoresposta"),
    }
    modo_sel = st.radio(
        _tr("modo_trabalho"),
        options=list(_MODOS_TRABALHO_IT),
        format_func=lambda m: rotulos_trabalho.get(str(m), str(m)),
        horizontal=True,
        key=chave_modo_it,
        on_change=_ao_trocar_modo_it,
        args=(estado.prefixo,),
    )
    modo_trabalho = str(modo_sel) if modo_sel in _MODOS_TRABALHO_IT else _MODO_SENSORES_IT
    estado.set("modo_salvo", modo_trabalho)

    rotulo_uploader_it = (
        _tr("uploader_sensores")
        if modo_trabalho == _MODO_SENSORES_IT
        else _tr("uploader_fotoresposta")
    )
    entrada = painel_entrada(
        "it_foto" if modo_trabalho == _MODO_FOTORESPOSTA_IT else "it",
        rotulo_uploader_it,
        tipos=None,
        multiplos=(modo_trabalho == _MODO_FOTORESPOSTA_IT),
        key_uploader=(
            estado.key("uploader", _MODO_FOTORESPOSTA_IT)
            if modo_trabalho == _MODO_FOTORESPOSTA_IT
            else "it_uploader"
        ),
    )

    if modo_trabalho == _MODO_FOTORESPOSTA_IT:
        _render_modo_fotoresposta_it(
            estado=estado,
            entrada=entrada,
            cfg_plot=cfg_plot,
            coletor=coletor,
        )
        return

    df_it = None
    meta_it = None
    info_escala = None
    nome_arquivo_it = ""
    v_raw_bruto: Optional[np.ndarray] = None
    col_v_nome: Optional[str] = None
    if not entrada.vazia:
        lidos = ler_arquivos(entrada, extrair_keithley_it, contexto_erro=_tr("ctx_arquivo_it"))
        if not lidos:
            _podar_estado_it(estado, modo_ativo=_MODO_SENSORES_IT, limpar_series=True)
            return
        df_it, meta_it, info_escala = lidos[0].resultado
        nome_arquivo_it = lidos[0].nome
        v_raw_bruto, col_v_nome = extrair_coluna_tensao_it(meta_it, df_it, info_escala)
    else:
        _podar_estado_it(estado, modo_ativo=_MODO_SENSORES_IT, limpar_series=True)

    rotulos_unid_bruta = _rotulos_unid_bruta_it()
    rotulos_modo_y = _rotulos_modo_y_it()
    rotulos_unid_t = _rotulos_unid_tempo_it()

    with st.expander(_tr("expander_params_sensores"), expanded=True):
        if info_escala is not None:
            info_v_txt = _tr("info_col_tensao", col_v=col_v_nome) if col_v_nome else ""
            med_it_txt = f"{info_escala['mediana_abs_bruta']:.4g}" if np.isfinite(info_escala.get("mediana_abs_bruta", np.nan)) else "—"
            unid_sug_it = rotulos_unid_bruta.get(info_escala["unidade_sugerida"], info_escala["unidade_sugerida"])
            st.caption(
                _tr(
                    "inspecao_coluna_sensores",
                    col_i=info_escala["col_i"],
                    mediana=med_it_txt,
                    unid_sugerida=unid_sug_it,
                    info_v=info_v_txt,
                )
            )

        t1, t3, t4 = st.columns([1.4, 1.0, 1.0])
        titulo_it = t1.text_input(
            _tr("titulo_grafico"),
            value=_tr("padrao_titulo_sensores"),
            key="it_titulo",
        )
        opcoes_unid_bruta_it = [
            "A (Ampere — Padrão Keithley)",
            "µA (Microampere)",
            "mA (Miliampere)",
            "nA (Nanoampere)",
        ]
        opcoes_modo_y_it = [
            "Corrente Absoluta (µA)",
            "Corrente Absoluta (nA)",
            "Corrente Absoluta (mA)",
            "Corrente Absoluta (A)",
            "Resposta Relativa ΔI/I₀ (%)",
            "Corrente Normalizada (I/I₀)",
        ]
        unid_i_bruta = t3.selectbox(
            _tr("unidade_corrente_bruta"),
            options=opcoes_unid_bruta_it,
            format_func=lambda o: rotulos_unid_bruta.get(o, o),
            index=obter_indice_opcao_sessao(st.session_state, "it_trans", "it_unid_bruta", opcoes_unid_bruta_it, 0),
            help=_tr("ajuda_unidade_corrente_bruta"),
            key="it_unid_bruta",
        )
        modo_y_it = t4.selectbox(
            _tr("grandeza_eixo_y"),
            options=opcoes_modo_y_it,
            format_func=lambda o: rotulos_modo_y.get(o, o),
            index=obter_indice_opcao_sessao(st.session_state, "it_trans", "it_modo_y", opcoes_modo_y_it, 0),
            key="it_modo_y",
        )

        if info_escala is not None:
            sigla_escolhida = unid_i_bruta.split(" ")[0]
            sigla_sugerida = info_escala["unidade_sugerida"].split(" ")[0]
            if sigla_escolhida != sigla_sugerida:
                unid_sug_aviso = rotulos_unid_bruta.get(info_escala["unidade_sugerida"], info_escala["unidade_sugerida"])
                st.info(
                    _tr(
                        "aviso_escala_divergente",
                        escolhida=sigla_escolhida,
                        sugerida=unid_sug_aviso,
                        mediana=f"{info_escala['mediana_abs_bruta']:.4g}",
                    )
                )

        t5, t6, t7, t8 = st.columns(4)
        opcoes_t_in_it = ["Segundos (s)", "Minutos (min)", "Horas (h)"]
        opcoes_t_out_it = ["Minutos (min)", "Segundos (s)", "Horas (h)"]
        opcoes_drift_it = [
            "Desativada (Sinal Original)",
            "Âncoras Pré-Pulso (Interpolação Linear)",
            "Regressão Linear nas Zonas de Purga",
            "Polinomial Grau 2 nas Zonas de Purga",
            "Reta Simples Início–Fim da Janela",
        ]
        rotulos_drift_it = {
            "Desativada (Sinal Original)": _tr("drift_desativada"),
            "Âncoras Pré-Pulso (Interpolação Linear)": _tr("drift_ancoras"),
            "Regressão Linear nas Zonas de Purga": _tr("drift_linear_purga"),
            "Polinomial Grau 2 nas Zonas de Purga": _tr("drift_poly2_purga"),
            "Reta Simples Início–Fim da Janela": _tr("drift_reta_simples"),
        }
        opcoes_trec_it = [
            "90% de retorno à base pré-pulso (Padrão)",
            "90% da amplitude recuperada na purga",
        ]
        rotulos_trec_it = {
            "90% de retorno à base pré-pulso (Padrão)": _tr("trec_base_pre"),
            "90% da amplitude recuperada na purga": _tr("trec_amp_purga"),
        }
        unid_tempo_entrada = t5.selectbox(
            _tr("unidade_tempo_arquivo"),
            opcoes_t_in_it,
            format_func=lambda o: rotulos_unid_t.get(o, o),
            index=obter_indice_opcao_sessao(st.session_state, "it_trans", "it_t_in", opcoes_t_in_it, 0),
            key="it_t_in",
        )
        unid_tempo_plot = t6.selectbox(
            _tr("unidade_tempo_eixo_x"),
            opcoes_t_out_it,
            format_func=lambda o: rotulos_unid_t.get(o, o),
            index=obter_indice_opcao_sessao(st.session_state, "it_trans", "it_t_out", opcoes_t_out_it, 0),
            key="it_t_out",
        )
        modo_drift = t7.selectbox(
            _tr("correcao_drift"),
            options=opcoes_drift_it,
            format_func=lambda o: rotulos_drift_it.get(o, o),
            index=obter_indice_opcao_sessao(st.session_state, "it_trans", "it_drift_mode", opcoes_drift_it, 0),
            help=_tr("ajuda_drift"),
            key="it_drift_mode",
        )
        criterio_trec = t8.selectbox(
            _tr("criterio_trec"),
            options=opcoes_trec_it,
            format_func=lambda o: rotulos_trec_it.get(o, o),
            index=obter_indice_opcao_sessao(st.session_state, "it_trans", "it_crit_trec", opcoes_trec_it, 0),
            help=_tr("ajuda_criterio_trec"),
            key="it_crit_trec",
        )

        t9, t10, t12 = st.columns([1.0, 1.2, 0.9])
        zerar_t0 = t9.checkbox(
            _tr("chk_zerar_t0"),
            value=obter_bool_sessao(st.session_state, "it_trans", "it_z_t0", True),
            key="it_z_t0",
        )
        marcar_pontos_cinetica = t10.checkbox(
            _tr("chk_marcar_cinetica"),
            value=False,
            key="it_mk_t90",
        )
        cor_faixa_it = t12.color_picker(_tr("cor_faixas_gas"), value="#8CA2FF", key="it_cor_f")

        st.markdown(f"**{_tr('config_janelas_analito')}:**")
        f1, f2, f3 = st.columns([1.25, 2.15, 1.0])
        opcoes_ciclos_it = ["Lista Manual de Intervalos", "Periódico Automático", "Sem Faixas"]
        rotulos_ciclos_it = {
            "Lista Manual de Intervalos": _tr("ciclos_lista_manual"),
            "Periódico Automático": _tr("ciclos_periodico"),
            "Sem Faixas": _tr("ciclos_sem_faixas"),
        }
        modo_ciclos = f1.radio(
            _tr("definicao_ciclos"),
            opcoes_ciclos_it,
            format_func=lambda o: rotulos_ciclos_it.get(o, o),
            index=obter_indice_opcao_sessao(st.session_state, "it_trans", "it_modo_ciclos", opcoes_ciclos_it, 0),
            key="it_modo_ciclos",
        )
        salvar_param_sessao(st.session_state, "it_trans", "it_unid_bruta", str(unid_i_bruta))
        salvar_param_sessao(st.session_state, "it_trans", "it_modo_y", str(modo_y_it))
        salvar_param_sessao(st.session_state, "it_trans", "it_t_in", str(unid_tempo_entrada))
        salvar_param_sessao(st.session_state, "it_trans", "it_t_out", str(unid_tempo_plot))
        salvar_param_sessao(st.session_state, "it_trans", "it_drift_mode", str(modo_drift))
        salvar_param_sessao(st.session_state, "it_trans", "it_crit_trec", str(criterio_trec))
        salvar_param_sessao(st.session_state, "it_trans", "it_z_t0", bool(zerar_t0))
        salvar_param_sessao(st.session_state, "it_trans", "it_modo_ciclos", str(modo_ciclos))

        janelas_gas: List[Tuple[float, float]] = []
        sigla_t_plot = unid_tempo_plot.split(" ")[0]
        if modo_ciclos == "Lista Manual de Intervalos":
            str_janelas = f2.text_input(
                _tr("intervalos_exposicao", unidade=sigla_t_plot),
                value="2-3, 5-6, 8-9, 11-12, 14-15",
                help=_tr("ajuda_intervalos_exposicao"),
                key="it_str_jan",
            )
            for bloco in str_janelas.split(","):
                if "-" in bloco:
                    partes = bloco.strip().split("-")
                    if len(partes) == 2:
                        try:
                            ini, fim = float(partes[0]), float(partes[1])
                            if fim > ini:
                                janelas_gas.append((ini, fim))
                        except ValueError:
                            pass
        elif modo_ciclos == "Periódico Automático":
            pc1, pc2, pc3, pc4 = f2.columns(4)
            t_ini_1 = float(pc1.number_input(_tr("primeiro_pulso"), 0.0, 1e5, 2.0, step=0.5, key="it_p_ini"))
            dur_gas = float(pc2.number_input(_tr("duracao_gas"), 0.01, 1e4, 1.0, step=0.5, key="it_p_gas"))
            dur_purga = float(pc3.number_input(_tr("duracao_purga"), 0.01, 1e4, 2.0, step=0.5, key="it_p_pur"))
            n_ciclos = int(pc4.number_input(_tr("num_ciclos"), 1, 50, 5, key="it_p_n"))
            for k_c in range(n_ciclos):
                ini = t_ini_1 + k_c * (dur_gas + dur_purga)
                janelas_gas.append((ini, ini + dur_gas))

        rotulo_purga = f3.text_input(_tr("rotulo_purga"), value="N$_2$", key="it_rot_purga")

        cfg_efetivo = seletor_preset_ui(cfg_plot, estado, mostrar_paleta=True)

    usar_virgula = bool(cfg_efetivo.get("usar_virgula", True))

    if df_it is None:
        _podar_estado_it(estado, modo_ativo=_MODO_SENSORES_IT, limpar_series=True)
        msg_sem_dados(_tr("sem_dados_sensores"))
        return

    _podar_estado_it(estado, modo_ativo=_MODO_SENSORES_IT, limpar_series=False)

    # 1. Conversão explícita de tempo para segundos mantendo uma cópia bruta intacta
    fator_t_in_sec = {"Segundos (s)": 1.0, "Minutos (min)": 60.0, "Horas (h)": 3600.0}[unid_tempo_entrada]
    t_sec_raw_intact, i_bruta_raw_intact, v_raw_intact, diag_raw_it = _preparar_serie_temporal_it(
        df_it,
        info_escala,
        fator_t_in_sec=fator_t_in_sec,
        fator_i_si=1.0,
        v_raw=v_raw_bruto,
        zerar_t0=zerar_t0,
        descartar_ultimo=False,
        isolar_pico_inicial=False,
    )

    if diag_raw_it["n_oflo_descartados"] > 0:
        msg_aviso(_tr("aviso_oflo_sensores", arquivo=nome_arquivo_it, qtd=diag_raw_it["n_oflo_descartados"]))
    elif diag_raw_it["n_nao_finitos_descartados"] > 0:
        msg_aviso(_tr("aviso_nao_finitos_sensores", arquivo=nome_arquivo_it, qtd=diag_raw_it["n_nao_finitos_descartados"]))

    isolar_pico_ini = False
    if diag_raw_it["tem_pico_inicial"]:
        st.info(
            _tr(
                "info_pico_inicial",
                qtd=diag_raw_it["n_picos_iniciais"],
                tempo=f"{diag_raw_it['t_inicio_estavel_s']:.2f}",
            )
        )
        isolar_pico_ini = st.checkbox(
            _tr("chk_isolar_pico"),
            value=False,
            key=estado.key("isolar_pico_ini"),
        )

    t_sec_full = t_sec_raw_intact.copy()
    i_bruta_full = i_bruta_raw_intact.copy()

    # Remover o último ponto apenas nos gráficos de ciclos (bug de queda no fim da aquisição)
    descartar_ultimo = st.checkbox(
        _tr("chk_descartar_ultimo_sensores"),
        value=obter_bool_sessao(st.session_state, "it_trans", "it_drop_last", True),
        key="it_drop_last",
    )
    salvar_param_sessao(st.session_state, "it_trans", "it_drop_last", bool(descartar_ultimo))
    if descartar_ultimo and len(t_sec_full) > 3:
        t_sec_full = t_sec_full[:-1]
        i_bruta_full = i_bruta_full[:-1]

    if isolar_pico_ini and diag_raw_it["tem_pico_inicial"]:
        pico_info_ciclos = detectar_transitorio_inicial_it(t_sec_full, i_bruta_full)
        if pico_info_ciclos["tem_pico_inicial"] and int(np.sum(pico_info_ciclos["mask_sem_pico_inicial"])) >= 3:
            m_sem_pico = pico_info_ciclos["mask_sem_pico_inicial"]
            t_sec_full = t_sec_full[m_sem_pico]
            i_bruta_full = i_bruta_full[m_sem_pico]

    if unid_tempo_plot.startswith("Minutos"):
        fator_plot_para_seg = 60.0
        lbl_x_it = _tr("eixo_tempo_min")
        limite_padrao_x = 17.0
    elif unid_tempo_plot.startswith("Horas"):
        fator_plot_para_seg = 3600.0
        lbl_x_it = _tr("eixo_tempo_h")
        limite_padrao_x = 17.0 / 60.0
    else:
        fator_plot_para_seg = 1.0
        lbl_x_it = _tr("eixo_tempo_s")
        limite_padrao_x = 17.0 * 60.0

    t_plot_full = t_sec_full / fator_plot_para_seg
    t_plot_raw_intact = t_sec_raw_intact / fator_plot_para_seg

    if float(np.max(t_plot_full)) <= float(np.min(t_plot_full)):
        msg_aviso(_tr("aviso_tempo_constante"))
        return

    t_min_abs = float(np.min(t_plot_full))
    t_max_abs = float(np.max(t_plot_full))
    t_max_lim = min(t_max_abs, limite_padrao_x) if t_max_abs > limite_padrao_x else t_max_abs
    t_max_padrao = min(t_max_abs, limite_padrao_x) if t_max_abs > t_min_abs else t_max_abs

    if "it_slider_corte" in st.session_state:
        prev_t = st.session_state["it_slider_corte"]
        if isinstance(prev_t, (tuple, list)) and len(prev_t) == 2:
            try:
                p0, p1 = float(prev_t[0]), float(prev_t[1])
                c0 = float(min(max(p0, t_min_abs), t_max_lim))
                c1 = float(min(max(p1, t_min_abs), t_max_lim))
                st.session_state["it_slider_corte"] = (c0, c1) if c1 > c0 else (t_min_abs, t_max_padrao)
            except (TypeError, ValueError):
                st.session_state["it_slider_corte"] = (t_min_abs, t_max_padrao)
        else:
            st.session_state["it_slider_corte"] = (t_min_abs, t_max_padrao)

    kwargs_sl_t: Dict[str, Any] = {
        "min_value": t_min_abs,
        "max_value": t_max_lim,
        "key": "it_slider_corte",
    }
    if "it_slider_corte" not in st.session_state:
        kwargs_sl_t["value"] = (t_min_abs, t_max_padrao)
    t_min_corte, t_max_corte = st.slider(
        _tr("recortar_janela_temporal", eixo_x=lbl_x_it),
        **kwargs_sl_t,
    )
    mask_t = (t_plot_full >= t_min_corte) & (t_plot_full <= t_max_corte)
    t_plot = t_plot_full[mask_t]

    if len(t_plot) < 3:
        msg_aviso(_tr("aviso_poucos_pontos_janela"))
        return

    # 2. Conversão explícita da corrente bruta para Amperes (SI)
    fator_i_bruta_si = {
        "A (Ampere — Padrão Keithley)": 1.0,
        "µA (Microampere)": 1e-6,
        "mA (Miliampere)": 1e-3,
        "nA (Nanoampere)": 1e-9,
    }[unid_i_bruta]
    i_amp_orig = i_bruta_full[mask_t] * fator_i_bruta_si

    janelas_validas = sorted(
        [(a, b) for (a, b) in janelas_gas if b > t_min_corte and a < t_max_corte],
        key=lambda par: par[0],
    )

    # 3. Estimativa e correção opcional de Drift de Linha de Base
    curva_base_si = _estimar_curva_drift(t_plot, i_amp_orig, janelas_validas, modo_drift)
    mostrar_base_no_grafico = False
    if curva_base_si is not None:
        mostrar_base_no_grafico = st.checkbox(
            _tr("chk_mostrar_base"),
            value=False,
            key="it_show_drift_ref",
        )
        i_amp_si = i_amp_orig - (curva_base_si - curva_base_si[0])
    else:
        i_amp_si = i_amp_orig.copy()

    nome_canonico_it = _nome_canonico_arquivo_it(nome_arquivo_it)
    nomes_series_it = listar_series_ativas_it(
        nome_canonico_it,
        exibir_drift_ref=bool(curva_base_si is not None and mostrar_base_no_grafico),
        marcar_pontos_cinetica=bool(marcar_pontos_cinetica),
    )
    cfg_series_it = render_controle_series(
        nomes_series_it,
        cfg_efetivo,
        _KEY_SERIES_IT,
        titulo=_tr("titulo_series_it"),
    )
    item_prin_it = next((s for s in cfg_series_it if s["nome_original"] == nome_canonico_it), None)
    rotulo_curva_it = item_prin_it["rotulo"] if item_prin_it else nome_canonico_it
    cor_curva_it = item_prin_it["cor"] if item_prin_it else cor_da_paleta(0, cfg_efetivo)

    if janelas_validas and np.any(t_plot <= janelas_validas[0][0]):
        pts_pre0 = i_amp_si[t_plot <= janelas_validas[0][0]]
        i0_base = float(np.median(pts_pre0[-min(len(pts_pre0), 10):]))
    else:
        i0_base = float(np.median(i_amp_si[: max(3, min(15, len(i_amp_si)))]))
    if abs(i0_base) < 1e-18:
        i0_base = 1e-12

    col_y_export_it = {
        "Corrente Absoluta (µA)": "Corrente, I (µA)",
        "Corrente Absoluta (nA)": "Corrente, I (nA)",
        "Corrente Absoluta (mA)": "Corrente, I (mA)",
        "Corrente Absoluta (A)": "Corrente, I (A)",
        "Resposta Relativa ΔI/I₀ (%)": "Resposta Relativa, ΔI/I$_0$ (%)",
        "Corrente Normalizada (I/I₀)": "Corrente Normalizada, I/I$_0$",
    }.get(modo_y_it, "Corrente Normalizada, I/I$_0$")

    def _converter_si_para_eixo_y(arr_si: np.ndarray) -> Tuple[np.ndarray, str]:
        lbl_y = _rotulo_eixo_y_it(modo_y_it, fotoresposta=False)
        if modo_y_it == "Corrente Absoluta (µA)":
            return arr_si * 1e6, lbl_y
        if modo_y_it == "Corrente Absoluta (nA)":
            return arr_si * 1e9, lbl_y
        if modo_y_it == "Corrente Absoluta (mA)":
            return arr_si * 1e3, lbl_y
        if modo_y_it == "Corrente Absoluta (A)":
            return arr_si, lbl_y
        if modo_y_it == "Resposta Relativa ΔI/I₀ (%)":
            return ((arr_si - i0_base) / abs(i0_base)) * 100.0, lbl_y
        return arr_si / i0_base, lbl_y

    y_it, lbl_y_it = _converter_si_para_eixo_y(i_amp_si)

    # 4. Métricas e CoVs de todos os ciclos (0–17 min) e sem o 1º ciclo
    metricas_todos, pt90_todos, ptrec_todos = _calcular_ciclos(
        t_plot, i_amp_si, y_it, janelas_validas, t_max_corte, sigla_t_plot, fator_plot_para_seg, criterio_trec
    )
    covs_rotulo_todos, covs_chave_todos = _calcular_covs_bloco(
        metricas_todos, t_plot, i_amp_si, janelas_validas, t_max_corte
    )

    janelas_sem_1o = janelas_validas[1:] if len(janelas_validas) > 1 else []
    metricas_sem_1o, pt90_sem_1o, ptrec_sem_1o = _calcular_ciclos(
        t_plot, i_amp_si, y_it, janelas_sem_1o, t_max_corte, sigla_t_plot, fator_plot_para_seg, criterio_trec
    )
    covs_rotulo_sem_1o, covs_chave_sem_1o = _calcular_covs_bloco(
        metricas_sem_1o, t_plot, i_amp_si, janelas_sem_1o, t_max_corte
    )

    # Registro central: usa análise sem o 1º ciclo quando houver >= 2 ciclos, senão todos os ciclos
    metricas_reg = metricas_sem_1o if len(metricas_sem_1o) >= 1 else metricas_todos
    covs_reg = covs_chave_sem_1o if len(metricas_sem_1o) >= 1 else covs_chave_todos

    if metricas_reg:
        df_reg_ciclos = pd.DataFrame(metricas_reg)

        def _media_ou_nan(coluna: str) -> float:
            if coluna not in df_reg_ciclos.columns:
                return float("nan")
            serie = df_reg_ciclos[coluna].dropna()
            return float(serie.mean()) if len(serie) else float("nan")

        payload_registro = {
            "sensibilidade": _media_ou_nan("Sensib. ΔI/I₀ (%)"),
            "t90": _media_ou_nan("t90 (s)"),
            "t_rec90": _media_ou_nan("t_rec90 (s)"),
            "recuperacao": _media_ou_nan("Recuperação (%)"),
            "n_ciclos": int(len(df_reg_ciclos)),
            "I0": float(i0_base),
        }
        for chave_cov, val_cov in covs_reg.items():
            payload_registro[chave_cov] = float(val_cov) if np.isfinite(val_cov) else float("nan")

        coletor.adicionar(
            nome_canonico_it,
            _filtrar_metricas_finitas_it(payload_registro),
            unidades=_UNIDADES_IT,
            meta={
                "arquivo": nome_arquivo_it,
                "rotulo_legenda": rotulo_curva_it,
                "cor_serie": cor_curva_it,
                "unidade_corrente_bruta": unid_i_bruta.split(" ")[0],
                "correcao_drift": modo_drift,
                "criterio_trec": criterio_trec,
                "janela_tempo": [float(t_min_corte), float(t_max_corte)],
                "unidade_tempo": sigla_t_plot,
                "n_janelas_gas": int(len(janelas_validas)),
                "excluiu_primeiro_ciclo": len(janelas_validas) > 1,
            },
        )

    # 5. Gráfico 1: Todos os ciclos (0 até 17 min)
    res_bloco_todos = _render_bloco_grafico(
        subtitulo=_tr("subtitulo_todos_ciclos"),
        sufixo_key="todos",
        titulo_base=titulo_it,
        legenda_it=rotulo_curva_it,
        lbl_x_it=lbl_x_it,
        lbl_y_it=lbl_y_it,
        sigla_t_plot=sigla_t_plot,
        t_plot=t_plot,
        y_it=y_it,
        i_amp_orig=i_amp_orig,
        i_amp_si=i_amp_si,
        curva_base_si=curva_base_si,
        mostrar_base_no_grafico=mostrar_base_no_grafico,
        converter_si_fn=_converter_si_para_eixo_y,
        janelas_exibir=janelas_validas,
        metricas_ciclos=metricas_todos,
        covs_rotulo=covs_rotulo_todos,
        pontos_t90_plot=pt90_todos,
        pontos_trec_plot=ptrec_todos,
        t_min_corte=t_min_corte,
        t_max_corte=t_max_corte,
        cor_curva_it=cor_curva_it,
        cor_faixa_it=cor_faixa_it,
        rotulo_purga=rotulo_purga,
        marcar_pontos_cinetica=marcar_pontos_cinetica,
        usar_virgula=usar_virgula,
        cfg_plot=cfg_efetivo,
        nome_canonico_it=nome_canonico_it,
        nome_arquivo_it=nome_arquivo_it,
        series_cfg=cfg_series_it,
        col_y_export=col_y_export_it,
    )

    st.divider()

    # 6. Gráfico 2: Sem o 1º ciclo (0 – 17 min)
    t_ini_sem_1o = None
    if len(janelas_validas) > 1:
        dur_2o = max(1e-6, janelas_validas[1][1] - janelas_validas[1][0])
        t_ini_sem_1o = max(t_min_corte, janelas_validas[1][0] - 0.35 * dur_2o)

    res_bloco_sem_1o = _render_bloco_grafico(
        subtitulo=_tr("subtitulo_sem_1o_ciclo"),
        sufixo_key="sem_1o",
        titulo_base=f"{titulo_it} ({_tr('sufixo_sem_1o_ciclo')})".strip(),
        legenda_it=rotulo_curva_it,
        lbl_x_it=lbl_x_it,
        lbl_y_it=lbl_y_it,
        sigla_t_plot=sigla_t_plot,
        t_plot=t_plot,
        y_it=y_it,
        i_amp_orig=i_amp_orig,
        i_amp_si=i_amp_si,
        curva_base_si=curva_base_si,
        mostrar_base_no_grafico=mostrar_base_no_grafico,
        converter_si_fn=_converter_si_para_eixo_y,
        janelas_exibir=janelas_sem_1o,
        metricas_ciclos=metricas_sem_1o,
        covs_rotulo=covs_rotulo_sem_1o,
        pontos_t90_plot=pt90_sem_1o,
        pontos_trec_plot=ptrec_sem_1o,
        t_min_corte=t_min_corte,
        t_max_corte=t_max_corte,
        t_min_exibir=t_ini_sem_1o,
        cor_curva_it=cor_curva_it,
        cor_faixa_it=cor_faixa_it,
        rotulo_purga=rotulo_purga,
        marcar_pontos_cinetica=marcar_pontos_cinetica,
        usar_virgula=usar_virgula,
        cfg_plot=cfg_efetivo,
        nome_canonico_it=nome_canonico_it,
        nome_arquivo_it=nome_arquivo_it,
        series_cfg=cfg_series_it,
        col_y_export=col_y_export_it,
    )

    # 7. Análises opcionais (opt-in): V(t), Estabilidade no Patamar (I/I₀) e Dinâmica Temporal (dI/dt)
    st.divider()
    if t_max_corte >= t_max_abs - 1e-9:
        mask_raw_opt = t_plot_raw_intact >= t_min_corte
    else:
        mask_raw_opt = (t_plot_raw_intact >= t_min_corte) & (t_plot_raw_intact <= t_max_corte)
    if int(np.sum(mask_raw_opt)) < 2:
        mask_raw_opt = np.ones(len(t_sec_raw_intact), dtype=bool)

    t_sec_opt = t_sec_raw_intact[mask_raw_opt]
    t_plot_opt = t_plot_raw_intact[mask_raw_opt]
    i_si_opt = i_bruta_raw_intact[mask_raw_opt] * fator_i_bruta_si
    v_opt = v_raw_intact[mask_raw_opt] if v_raw_intact is not None else None

    res_vt_opt: Optional[Dict[str, Any]] = None
    res_est_opt: Optional[Dict[str, Any]] = None
    res_din_opt: Optional[Dict[str, Any]] = None

    with st.expander(_tr("expander_analises_opcionais"), expanded=False):
        st.caption(_tr("caption_analises_opcionais"))
        oc1, oc2, oc3 = st.columns(3)
        ativar_v_t = oc1.checkbox(_tr("chk_opt_vt"), value=False, key=estado.key("opt_vt"))
        ativar_estab = oc2.checkbox(_tr("chk_opt_estab"), value=False, key=estado.key("opt_est"))
        ativar_din = oc3.checkbox(_tr("chk_opt_din"), value=False, key=estado.key("opt_din"))

        if ativar_v_t:
            if v_opt is None:
                st.info(_tr("info_sem_coluna_v"))
            else:
                def _gerar_fig_vt() -> Figure:
                    return plotar_tensao_it(
                        t_plot_opt,
                        v_opt,
                        cfg_efetivo,
                        xlabel=lbl_x_it,
                        cor=cor_curva_it,
                        rotulo=f"{rotulo_curva_it} — V(t)",
                    )

                fig_vt = _gerar_fig_vt()
                try:
                    st.pyplot(fig_vt)
                    botao_download_figura(fig_vt, f"Tensao_V_t_{rotulo_curva_it}", cfg_efetivo, estado.key("vt_fig"))
                finally:
                    plt.close(fig_vt)
                res_vt_opt = {
                    "construtor_fig": _gerar_fig_vt,
                    "df_csv": pd.DataFrame({f"Tempo ({sigla_t_plot})": t_plot_opt, "Tensao (V)": v_opt}),
                }

        if ativar_estab:
            res_est_opt = _render_bloco_estabilidade_it(
                estado=estado,
                cfg_efetivo=cfg_efetivo,
                legenda_it=rotulo_curva_it,
                lbl_x_it=lbl_x_it,
                sigla_t_plot=sigla_t_plot,
                fator_plot_para_seg=fator_plot_para_seg,
                t_sec_raw=t_sec_opt,
                i_si_raw=i_si_opt,
                v_raw=v_opt,
                cor_curva_it=cor_curva_it,
                usar_virgula=usar_virgula,
            )

        if ativar_din:
            mask_pat_din = res_est_opt["mask_patamar"] if res_est_opt is not None else None
            if mask_pat_din is None and v_opt is not None:
                from core.it_core import detectar_patamar_ativo_it

                mask_pat_din = detectar_patamar_ativo_it(t_sec_opt, i_si_opt, v_opt)["mask_patamar"]
            res_din_opt = _render_bloco_dinamica_it(
                estado=estado,
                cfg_efetivo=cfg_efetivo,
                legenda_it=rotulo_curva_it,
                lbl_x_it=lbl_x_it,
                sigla_t_plot=sigla_t_plot,
                fator_plot_para_seg=fator_plot_para_seg,
                t_sec_raw=t_sec_opt,
                i_si_raw=i_si_opt,
                mask_patamar=mask_pat_din,
                cor_curva_it=cor_curva_it,
                usar_virgula=usar_virgula,
            )

    # 8. Exportação consolidada em `.zip`
    st.divider()
    dados_zip_sens = [(t_plot, i_amp_si)]
    if res_vt_opt is not None:
        dados_zip_sens.append((t_plot_opt, v_opt if v_opt is not None else np.array([], dtype=float)))
    assinatura_zip_it = _montar_assinatura_zip_it(
        cfg_series_it,
        dados_zip_sens,
        entrada.opcoes,
        cfg_efetivo,
        _MODO_SENSORES_IT,
        nome_arquivo_it,
        nome_canonico_it,
        rotulo_curva_it,
        cor_curva_it,
        cor_faixa_it,
        titulo_it,
        rotulo_purga,
        marcar_pontos_cinetica,
        mostrar_base_no_grafico,
        unid_i_bruta,
        unid_tempo_entrada,
        unid_tempo_plot,
        modo_y_it,
        modo_drift,
        criterio_trec,
        zerar_t0,
        isolar_pico_ini,
        janelas_validas,
        t_min_corte,
        t_max_corte,
        descartar_ultimo,
        ativar_v_t,
        ativar_estab,
        ativar_din,
        st.session_state.get("idioma", DEFAULT_LOCALE),
    )

    def _construir_zip_it() -> bytes:
        tabelas_zip: Dict[str, pd.DataFrame] = {
            "dados/serie_temporal_todos_ciclos.csv": res_bloco_todos["df_serie"],
        }
        if res_bloco_todos.get("df_ciclos") is not None:
            tabelas_zip["tabelas/metricas_todos_ciclos.csv"] = res_bloco_todos["df_ciclos"]
        if res_bloco_sem_1o.get("df_ciclos") is not None:
            tabelas_zip["tabelas/metricas_sem_1o_ciclo.csv"] = res_bloco_sem_1o["df_ciclos"]

        figuras_zip: Dict[str, Figure] = {}
        try:
            figuras_zip[f"figuras/ixt_{nome_seguro_arquivo(rotulo_curva_it)}_todos"] = res_bloco_todos["construtor_fig"]()
            figuras_zip[f"figuras/ixt_{nome_seguro_arquivo(rotulo_curva_it)}_sem_1o"] = res_bloco_sem_1o["construtor_fig"]()
            if res_vt_opt is not None:
                tabelas_zip["dados/perfil_tensao_vt.csv"] = res_vt_opt["df_csv"]
                figuras_zip["figuras/tensao_vt"] = res_vt_opt["construtor_fig"]()
            if res_est_opt is not None:
                tabelas_zip["dados/estabilidade_patamar_i_i0.csv"] = res_est_opt["df_csv"]
                figuras_zip["figuras/estabilidade_patamar"] = res_est_opt["construtor_fig"]()
            if res_din_opt is not None:
                tabelas_zip["dados/dinamica_temporal_didt.csv"] = res_din_opt["df_csv"]
                figuras_zip["figuras/dinamica_temporal_didt"] = res_din_opt["construtor_fig"]()

            return exportar_resultados_zip(
                cfg_efetivo,
                tabelas=tabelas_zip,
                figuras=figuras_zip,
                metadados={
                    "modulo": TITLE,
                    "modo_trabalho": _MODO_SENSORES_IT,
                    "arquivo": nome_arquivo_it,
                    "nome_canonico": nome_canonico_it,
                    "amostra": rotulo_curva_it,
                    "series_config": cfg_series_it,
                    "unidade_tempo": sigla_t_plot,
                    "correcao_drift": modo_drift,
                },
                fechar_figuras=True,
            )
        except Exception:
            for fig_aberta in figuras_zip.values():
                plt.close(fig_aberta)
            raise

    render_botao_exportacao_zip(
        estado,
        cfg_efetivo,
        _construir_zip_it,
        assinatura=assinatura_zip_it,
        nome_arquivo=f"Pacote_Ixt_{nome_seguro_arquivo(rotulo_curva_it)}.zip",
        label_gerar=_tr("gerar_zip_it"),
        label_baixar=_tr("baixar_zip_it"),
    )


def render(cfg_plot: dict) -> None:
    """Ponto de entrada do app.py: o corpo roda dentro da sessão de registro central de resultados."""
    with sessao_resultados(registro_central.TEC_IT, _ORIGEM_REGISTRO, cfg_plot, "it_reg") as coletor:
        _render_corpo(cfg_plot, coletor)
