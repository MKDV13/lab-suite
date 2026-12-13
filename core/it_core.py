# -*- coding: utf-8 -*-
"""
core/it_core.py
Núcleo científico puro (sem chamadas `st.*`) para análises opcionais de séries I × t:
  - Extração opcional da coluna de Tensão V(t) alinhada aos dados I × t sem alterar o parser padrão
  - Detecção de patamar ativo e proteção contra ponto(s) final(is) em 0 V apenas nos cálculos
  - Análise de estabilidade temporal: I(t)/I(t₀) e variação percentual acumulada
  - Dinâmica temporal: dI/dt, taxa de deriva linear (A/s e %/min) e detecção opcional de picos/vales
  - Geração de figuras respeitando `cfg_plot` e presets visuais
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.signal import find_peaks

from core.addon_utils import aplicar_estilo_figura
from core.parsers import ResultadoLeituraTabela, converter_serie_float
from core.presets_export import cor_da_paleta, estilo_serie_cfg

_FATOR_ESCALA_CORRENTE: Dict[str, float] = {
    "A": 1.0,
    "mA": 1e3,
    "µA": 1e6,
    "nA": 1e9,
}
_TOL_CORRENTE_REF_A: float = 1e-12  # 1 pA: piso físico seguro para evitar explosão numérica 1/I₀

UNIDADES_FOTORESPOSTA_REGISTRO: Dict[str, str] = {
    "foto_i_escuro": "A",
    "foto_i_luz": "A",
    "foto_delta_i": "A",
    "foto_ganho_pct": "%",
    "foto_razao_on_off": "adim",
    "foto_retencao_pct": "%",
    "foto_decaimento_pct": "%",
    "foto_cov_delta_i_pct": "%",
    "foto_deriva_pct_min": "%/min",
    "foto_var_acumulada_pct": "%",
}

_MODOS_Y_FOTORESPOSTA: Tuple[str, ...] = (
    "Corrente Absoluta (µA)",
    "Corrente Absoluta (nA)",
    "Corrente Absoluta (mA)",
    "Corrente Absoluta (A)",
    "Resposta Relativa ΔI/I₀ (%)",
    "Corrente Normalizada (I/I₀)",
)


def extrair_coluna_tensao_it(
    res: Optional[ResultadoLeituraTabela],
    df_it: pd.DataFrame,
    info_escala: Mapping[str, Any],
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """
    Extrai opcionalmente um vetor de tensão `V(t)` alinhado linha a linha com `df_it`
    a partir de `res.df`, preservando integralmente o contrato 2-colunas de `extrair_keithley_it`.
    """
    if res is None or res.df is None or res.df.empty or df_it is None or df_it.empty:
        return None, None

    col_t = info_escala.get("col_t")
    col_i = info_escala.get("col_i")
    if col_t not in res.df.columns or col_i not in res.df.columns:
        return None, None

    col_v: Optional[str] = None
    for col in res.df.columns:
        if col in (col_t, col_i):
            continue
        low = str(col).strip().lower()
        tok_limpo = re.sub(r"[^a-z0-9]+", "", re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", low))
        if any(w in low for w in ("volt", "tens", "source", "bias", "poten", "v (", "v[")) or tok_limpo in {
            "v",
            "e",
            "vbias",
            "ewe",
            "vdc",
        }:
            col_v = str(col)
            break

    if col_v is None:
        return None, None

    dec = getattr(res, "decimal_usado", "auto") or "auto"
    s_t = converter_serie_float(res.df[col_t], decimal=dec)
    s_i = converter_serie_float(res.df[col_i], decimal=dec)
    s_v = converter_serie_float(res.df[col_v], decimal=dec)

    mask_ti = s_t.notna() & s_i.notna()
    v_alinhado = s_v.loc[mask_ti].to_numpy(dtype=float)
    if len(v_alinhado) != len(df_it) or int(np.sum(np.isfinite(v_alinhado))) < 2:
        return None, None

    return v_alinhado, col_v


def detectar_patamar_ativo_it(
    t_sec: Sequence[float],
    i_si: Sequence[float],
    v_arr: Optional[Sequence[float]] = None,
    *,
    tol_v_zero: float = 1e-6,
    fracao_patamar: float = 0.5,
) -> Dict[str, Any]:
    """
    Identifica o patamar ativo de polarização sem apagar pontos dos dados brutos.
    Quando `v_arr` está presente, sinaliza pontos em 0 V (especialmente ponto final de queda).
    """
    t_arr = np.asarray(t_sec, dtype=float)
    i_arr = np.asarray(i_si, dtype=float)
    finitos_ti = np.isfinite(t_arr) & np.isfinite(i_arr)

    if v_arr is None:
        return {
            "mask_patamar": finitos_ti.copy(),
            "mask_zero_v": np.zeros(len(t_arr), dtype=bool),
            "ponto_final_zero_v": False,
            "n_finais_zero_v": 0,
            "n_total_zero_v": 0,
            "v_patamar_mediana": float("nan"),
            "criterio": "sem_coluna_tensao",
        }

    v_np = np.asarray(v_arr, dtype=float)
    if len(v_np) != len(t_arr):
        raise ValueError("O vetor de tensão V(t) deve ter o mesmo comprimento de Tempo e Corrente.")

    finitos_v = finitos_ti & np.isfinite(v_np)
    v_nao_nulos = np.abs(v_np[finitos_v & (np.abs(v_np) > float(tol_v_zero))])
    if len(v_nao_nulos) == 0:
        return {
            "mask_patamar": finitos_ti.copy(),
            "mask_zero_v": np.zeros(len(t_arr), dtype=bool),
            "ponto_final_zero_v": False,
            "n_finais_zero_v": 0,
            "n_total_zero_v": 0,
            "v_patamar_mediana": 0.0 if np.any(finitos_v) else float("nan"),
            "criterio": "sem_patamar_nao_nulo",
        }

    v_ref = float(np.median(v_nao_nulos))
    limiar_v = max(float(tol_v_zero), float(fracao_patamar) * v_ref)
    is_zero_v = finitos_v & (np.abs(v_np) < limiar_v)
    mask_patamar = finitos_ti & (~is_zero_v)

    n_finais_zero = 0
    for val_flag in reversed(is_zero_v.tolist()):
        if val_flag:
            n_finais_zero += 1
        else:
            break

    if int(np.sum(mask_patamar)) < 2:
        mask_patamar = finitos_ti.copy()

    v_ativos = v_np[mask_patamar & np.isfinite(v_np)]
    v_med = float(np.median(v_ativos)) if len(v_ativos) > 0 else float("nan")

    return {
        "mask_patamar": mask_patamar,
        "mask_zero_v": is_zero_v,
        "ponto_final_zero_v": bool(n_finais_zero > 0),
        "n_finais_zero_v": int(n_finais_zero),
        "n_total_zero_v": int(np.sum(is_zero_v)),
        "v_patamar_mediana": v_med,
        "criterio": "limiar_tensao",
    }


def detectar_transitorio_inicial_it(
    t_sec: Sequence[float],
    i_si: Sequence[float],
    *,
    max_pontos_iniciais: int = 5,
    fator_mad: float = 8.0,
    fracao_janela_inicial: float = 0.05,
) -> Dict[str, Any]:
    """
    Detecta picos iniciais contíguos de chaveamento/assentamento no início da aquisição
    sem alterar nem deslocar os valores originais do eixo de tempo `t_sec`.
    """
    t_arr = np.asarray(t_sec, dtype=float)
    i_arr = np.asarray(i_si, dtype=float)
    n = len(i_arr)
    mask_sem_pico = np.ones(n, dtype=bool)
    finitos = np.isfinite(t_arr) & np.isfinite(i_arr)
    idxs_fin = np.flatnonzero(finitos)

    if len(idxs_fin) < 6 or len(t_arr) != n:
        return {
            "tem_pico_inicial": False,
            "n_picos_iniciais": 0,
            "indices_picos_iniciais": [],
            "mask_sem_pico_inicial": mask_sem_pico,
            "t_inicio_estavel_s": float(t_arr[idxs_fin[0]]) if len(idxs_fin) > 0 else float("nan"),
            "amplitude_pico_a": float("nan"),
        }

    n_fin = len(idxs_fin)
    k_max = min(
        max(1, int(max_pontos_iniciais)),
        max(2, int(math.ceil(n_fin * float(fracao_janela_inicial)))),
        max(0, n_fin - 4),
    )
    if k_max <= 0:
        return {
            "tem_pico_inicial": False,
            "n_picos_iniciais": 0,
            "indices_picos_iniciais": [],
            "mask_sem_pico_inicial": mask_sem_pico,
            "t_inicio_estavel_s": float(t_arr[idxs_fin[0]]),
            "amplitude_pico_a": float("nan"),
        }

    fim_ref = min(n_fin, k_max + max(8, n_fin // 4))
    i_ref = i_arr[idxs_fin[k_max:fim_ref]]
    med_ref = float(np.median(i_ref))
    mad_ref = float(np.median(np.abs(i_ref - med_ref)))
    diffs_ref = np.abs(np.diff(i_ref))
    mad_diff = float(np.median(diffs_ref)) if len(diffs_ref) > 0 else 0.0
    escala = max(1.4826 * mad_ref, 3.0 * 1.4826 * mad_diff, 0.20 * abs(med_ref), 1e-12)
    limiar = float(fator_mad) * escala

    # Só marca se os desvios formarem um bloco contíguo a partir do 1º ponto finito
    ultimo_anomalo = -1
    for pos_k in range(k_max):
        desvio_k = abs(float(i_arr[idxs_fin[pos_k]]) - med_ref)
        if desvio_k > limiar:
            ultimo_anomalo = pos_k
        else:
            break

    if ultimo_anomalo < 0:
        return {
            "tem_pico_inicial": False,
            "n_picos_iniciais": 0,
            "indices_picos_iniciais": [],
            "mask_sem_pico_inicial": mask_sem_pico,
            "t_inicio_estavel_s": float(t_arr[idxs_fin[0]]),
            "amplitude_pico_a": float("nan"),
        }

    indices_picos = [int(idxs_fin[pos_k]) for pos_k in range(ultimo_anomalo + 1)]
    for idx_p in indices_picos:
        mask_sem_pico[idx_p] = False

    idx_estavel = idxs_fin[ultimo_anomalo + 1]
    amp_pico = float(np.max(np.abs(i_arr[indices_picos] - med_ref)))
    return {
        "tem_pico_inicial": True,
        "n_picos_iniciais": int(len(indices_picos)),
        "indices_picos_iniciais": indices_picos,
        "mask_sem_pico_inicial": mask_sem_pico,
        "t_inicio_estavel_s": float(t_arr[idx_estavel]),
        "amplitude_pico_a": amp_pico,
    }


def analisar_estabilidade_it(
    t_sec: Sequence[float],
    i_si: Sequence[float],
    v_arr: Optional[Sequence[float]] = None,
    *,
    excluir_zero_v_patamar: bool = True,
    ignorar_pico_inicial: bool = False,
    n_pontos_t0: int = 1,
    tol_v_zero: float = 1e-6,
    fracao_patamar: float = 0.5,
) -> Dict[str, Any]:
    """
    Calcula `I(t)/I(t₀)` e a variação percentual acumulada preservando todos os dados brutos.
    Quando `excluir_zero_v_patamar=True`, pontos em 0 V são excluídos apenas das métricas do patamar.
    """
    t_arr = np.asarray(t_sec, dtype=float)
    i_arr = np.asarray(i_si, dtype=float)
    if len(t_arr) != len(i_arr) or len(t_arr) < 2:
        raise ValueError("São necessários ao menos 2 pontos válidos para analisar a estabilidade I×t.")

    det = detectar_patamar_ativo_it(
        t_arr,
        i_arr,
        v_arr,
        tol_v_zero=tol_v_zero,
        fracao_patamar=fracao_patamar,
    )
    finitos_ti = np.isfinite(t_arr) & np.isfinite(i_arr)
    mask_calc = det["mask_patamar"] if excluir_zero_v_patamar else finitos_ti
    if int(np.sum(mask_calc)) < 2:
        mask_calc = finitos_ti
    if int(np.sum(mask_calc)) < 2:
        raise ValueError("São necessários ao menos 2 pontos finitos para analisar a estabilidade I×t.")

    idxs_calc = np.flatnonzero(mask_calc)
    pico_ini_info = detectar_transitorio_inicial_it(t_arr[idxs_calc], i_arr[idxs_calc])
    if ignorar_pico_inicial and pico_ini_info["tem_pico_inicial"]:
        mask_sem_p = mask_calc.copy()
        for idx_local in pico_ini_info["indices_picos_iniciais"]:
            mask_sem_p[idxs_calc[idx_local]] = False
        if int(np.sum(mask_sem_p)) >= 2:
            mask_calc = mask_sem_p

    t_pat = t_arr[mask_calc]
    i_pat = i_arr[mask_calc]

    n_ref = max(1, min(int(n_pontos_t0), len(i_pat)))
    i_t0 = float(i_pat[0]) if n_ref == 1 else float(np.median(i_pat[:n_ref]))
    if not np.isfinite(i_t0) or abs(i_t0) <= _TOL_CORRENTE_REF_A:
        i_norm_full = np.full_like(i_arr, np.nan, dtype=float)
        var_pct_full = np.full_like(i_arr, np.nan, dtype=float)
        i_norm_pat = np.full_like(i_pat, np.nan, dtype=float)
        var_pct_pat = np.full_like(i_pat, np.nan, dtype=float)
        razao_final = float("nan")
        var_final_pct = float("nan")
        var_max_abs_pct = float("nan")
    else:
        i_norm_full = i_arr / i_t0
        var_pct_full = ((i_arr - i_t0) / abs(i_t0)) * 100.0
        i_norm_pat = i_pat / i_t0
        var_pct_pat = ((i_pat - i_t0) / abs(i_t0)) * 100.0
        razao_final = float(i_norm_pat[-1])
        var_final_pct = float(var_pct_pat[-1])
        var_max_abs_pct = float(np.max(np.abs(var_pct_pat)))

    media_pat = float(np.mean(i_pat))
    desvio_pat = float(np.std(i_pat, ddof=1)) if len(i_pat) > 1 else 0.0
    cov_pat = float((desvio_pat / abs(media_pat)) * 100.0) if abs(media_pat) > _TOL_CORRENTE_REF_A else float("nan")

    return {
        "t_full": t_arr,
        "i_full": i_arr,
        "i_norm_full": i_norm_full,
        "variacao_acumulada_pct_full": var_pct_full,
        "t_patamar": t_pat,
        "i_patamar": i_pat,
        "i_norm_patamar": i_norm_pat,
        "variacao_acumulada_patamar_pct": var_pct_pat,
        "i_t0_a": float(i_t0),
        "i_final_patamar_a": float(i_pat[-1]),
        "razao_final_i_i0": razao_final,
        "variacao_acumulada_final_pct": var_final_pct,
        "variacao_max_abs_pct": var_max_abs_pct,
        "media_patamar_a": media_pat,
        "desvio_patamar_a": desvio_pat,
        "cov_patamar_pct": cov_pat,
        "n_pontos_brutos": int(len(t_arr)),
        "n_pontos_patamar": int(len(t_pat)),
        "n_pontos_excluidos": int(np.sum(finitos_ti) - np.sum(mask_calc)),
        "excluir_zero_v_patamar": bool(excluir_zero_v_patamar),
        "mask_patamar": det["mask_patamar"],
        "mask_zero_v": det["mask_zero_v"],
        "mask_calc": mask_calc,
        "ponto_final_zero_v": bool(det["ponto_final_zero_v"]),
        "n_finais_zero_v": int(det["n_finais_zero_v"]),
        "n_total_zero_v": int(det["n_total_zero_v"]),
        "v_patamar_mediana": float(det["v_patamar_mediana"]),
        "pico_inicial_detectado": bool(pico_ini_info["tem_pico_inicial"]),
        "n_picos_iniciais": int(pico_ini_info["n_picos_iniciais"]),
    }


def analisar_dinamica_temporal_it(
    t_sec: Sequence[float],
    i_si: Sequence[float],
    *,
    mask_ativo: Optional[Sequence[bool]] = None,
    prominencia_rel: float = 0.05,
    distancia_min_pts: int = 2,
) -> Dict[str, Any]:
    """
    Calcula taxa de variação `dI/dt`, deriva linear (`A/s` e `%/min`) e detecção opcional
    de picos e vales locais via `scipy.signal.find_peaks` (segura em séries planas).
    """
    t_arr = np.asarray(t_sec, dtype=float)
    i_arr = np.asarray(i_si, dtype=float)
    if len(t_arr) != len(i_arr):
        raise ValueError("Tempo e Corrente devem possuir o mesmo comprimento.")

    mask = np.isfinite(t_arr) & np.isfinite(i_arr)
    if mask_ativo is not None:
        m_at = np.asarray(mask_ativo, dtype=bool)
        if len(m_at) != len(t_arr):
            raise ValueError("`mask_ativo` deve ter o mesmo comprimento da série.")
        mask = mask & m_at

    if int(np.sum(mask)) < 3:
        raise ValueError("São necessários ao menos 3 pontos válidos para calcular dI/dt.")

    df_ord = (
        pd.DataFrame({"t": np.round(t_arr[mask], 6), "i": i_arr[mask]})
        .groupby("t", as_index=False)["i"]
        .mean()
        .sort_values("t")
    )
    if len(df_ord) < 3 or float(np.ptp(df_ord["t"])) <= 1e-12:
        raise ValueError("São necessários ao menos 3 instantes de tempo distintos para dI/dt.")

    t_u = df_ord["t"].to_numpy(dtype=float)
    i_u = df_ord["i"].to_numpy(dtype=float)

    di_dt = np.gradient(i_u, t_u)
    slope, intercept = np.polyfit(t_u, i_u, 1)
    i_fit = slope * t_u + intercept
    ss_res = float(np.sum((i_u - i_fit) ** 2))
    ss_tot = float(np.sum((i_u - np.mean(i_u)) ** 2))
    r2_deriva = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0

    i0_din = abs(float(i_u[0]))
    taxa_pct_min = float((slope * 60.0 / i0_din) * 100.0) if i0_din > _TOL_CORRENTE_REF_A else float("nan")

    t_picos = np.array([], dtype=float)
    i_picos = np.array([], dtype=float)
    t_vales = np.array([], dtype=float)
    i_vales = np.array([], dtype=float)
    amp_mod = 0.0
    mod_pct = 0.0
    periodo_medio_s = float("nan")

    amp_sinal = float(np.ptp(i_u))
    if len(i_u) >= 5 and amp_sinal > 1e-15:
        prom = max(amp_sinal * float(prominencia_rel), 1e-15)
        dist = max(1, int(distancia_min_pts))
        idx_picos, _ = find_peaks(i_u, prominence=prom, distance=dist)
        idx_vales, _ = find_peaks(-i_u, prominence=prom, distance=dist)
        if len(idx_picos) > 0:
            t_picos = t_u[idx_picos]
            i_picos = i_u[idx_picos]
        if len(idx_vales) > 0:
            t_vales = t_u[idx_vales]
            i_vales = i_u[idx_vales]
        if len(i_picos) > 0 and len(i_vales) > 0:
            amp_mod = float(np.median(i_picos) - np.median(i_vales))
            base_mod = max(1e-18, abs(float(np.median(i_vales))))
            mod_pct = float((amp_mod / base_mod) * 100.0)
        if len(t_picos) >= 2:
            periodo_medio_s = float(np.mean(np.diff(t_picos)))

    return {
        "t_sec": t_u,
        "i_si": i_u,
        "di_dt_a_s": di_dt,
        "di_dt_media_a_s": float(np.mean(di_dt)),
        "di_dt_mediana_a_s": float(np.median(di_dt)),
        "di_dt_max_abs_a_s": float(np.max(np.abs(di_dt))),
        "taxa_deriva_a_s": float(slope),
        "taxa_deriva_pct_min": taxa_pct_min,
        "r2_deriva": float(r2_deriva),
        "t_picos": t_picos,
        "i_picos": i_picos,
        "t_vales": t_vales,
        "i_vales": i_vales,
        "n_picos": int(len(t_picos)),
        "n_vales": int(len(t_vales)),
        "amplitude_modulacao_a": amp_mod,
        "modulacao_pct": mod_pct,
        "periodo_medio_s": periodo_medio_s,
        "n_pontos": int(len(t_u)),
    }


def plotar_tensao_it(
    t_plot: Sequence[float],
    v_arr: Sequence[float],
    cfg_plot: Mapping[str, Any],
    *,
    xlabel: str,
    titulo: Optional[str] = None,
    cor: Optional[str] = None,
    rotulo: Optional[str] = None,
) -> Figure:
    """Plota o perfil de tensão aplicada `V(t)` respeitando `cfg_plot`."""
    t_np = np.asarray(t_plot, dtype=float)
    v_np = np.asarray(v_arr, dtype=float)
    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), max(3.6, float(cfg_plot.get("fig_h", 5.4)) * 0.72)),
        dpi=150,
    )
    try:
        lw, ms = estilo_serie_cfg(cfg_plot)
        cor_ef = str(cor) if cor else cor_da_paleta(0, cfg_plot)
        rotulo_ef = str(rotulo).strip() if rotulo is not None and str(rotulo).strip() else "Tensão Aplicada, V(t)"
        ax.plot(
            t_np,
            v_np,
            color=cor_ef,
            linewidth=lw,
            marker="o",
            markersize=max(2.5, ms * 0.55),
            label=rotulo_ef,
            zorder=3,
        )
        aplicar_estilo_figura(
            fig,
            ax,
            cfg_plot,
            xlabel=xlabel,
            ylabel="Tensão, V (V)",
            titulo=titulo,
            legenda_loc="best",
        )
        return fig
    except Exception:
        plt.close(fig)
        raise


def plotar_estabilidade_it(
    res_estab: Mapping[str, Any],
    cfg_plot: Mapping[str, Any],
    *,
    xlabel: str = "Tempo (s)",
    fator_tempo_para_plot: float = 1.0,
    exibir_bruto_zero_v: bool = True,
    titulo: Optional[str] = None,
    cor_patamar: Optional[str] = None,
    rotulo_patamar: Optional[str] = None,
) -> Figure:
    """
    Gera figura dupla (`I(t)/I(t₀)` e `Variação Acumulada (%)`) destacando eventual ponto 0 V
    excluído das métricas sem remover os pontos brutos.
    """
    fator_t = max(1e-12, float(fator_tempo_para_plot))
    t_pat = np.asarray(res_estab["t_patamar"], dtype=float) / fator_t
    y_norm_pat = np.asarray(res_estab["i_norm_patamar"], dtype=float)
    y_var_pat = np.asarray(res_estab["variacao_acumulada_patamar_pct"], dtype=float)

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.4)) * 1.15),
        dpi=150,
    )
    try:
        lw, ms = estilo_serie_cfg(cfg_plot)
        cor_pat = str(cor_patamar) if cor_patamar else cor_da_paleta(0, cfg_plot)
        cor_var = cor_da_paleta(1, cfg_plot)
        rot_pat = (
            str(rotulo_patamar).strip()
            if rotulo_patamar is not None and str(rotulo_patamar).strip()
            else "Patamar Ativo: I(t)/I(t₀)"
        )

        ax1.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9, zorder=1)
        ax1.plot(t_pat, y_norm_pat, color=cor_pat, linewidth=lw, label=rot_pat, zorder=3)

        ax2.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9, zorder=1)
        ax2.plot(t_pat, y_var_pat, color=cor_var, linewidth=lw, label="Variação Acumulada (%)", zorder=3)

        if exibir_bruto_zero_v and int(res_estab.get("n_pontos_excluidos", 0)) > 0:
            mask_exc = ~np.asarray(res_estab["mask_calc"], dtype=bool)
            if np.any(mask_exc):
                t_exc = np.asarray(res_estab["t_full"], dtype=float)[mask_exc] / fator_t
                yn_exc = np.asarray(res_estab["i_norm_full"], dtype=float)[mask_exc]
                yv_exc = np.asarray(res_estab["variacao_acumulada_pct_full"], dtype=float)[mask_exc]
                m_exc_fin = np.isfinite(t_exc) & np.isfinite(yn_exc) & np.isfinite(yv_exc)
                if np.any(m_exc_fin):
                    ax1.plot(t_exc[m_exc_fin], yn_exc[m_exc_fin], "x", color="#C0392B", markersize=max(5.5, ms * 1.2), label="Ponto 0 V (excluído do cálculo)", zorder=5)
                    ax2.plot(t_exc[m_exc_fin], yv_exc[m_exc_fin], "x", color="#C0392B", markersize=max(5.5, ms * 1.2), label="Ponto 0 V (excluído do cálculo)", zorder=5)

        aplicar_estilo_figura(
            fig,
            ax1,
            cfg_plot,
            xlabel="",
            ylabel="Corrente Normalizada, I(t)/I(t₀)",
            titulo=titulo,
            legenda_loc="best",
        )
        aplicar_estilo_figura(
            fig,
            ax2,
            cfg_plot,
            xlabel=xlabel,
            ylabel="Variação Acumulada (%)",
            legenda_loc="best",
        )
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def plotar_dinamica_it(
    res_din: Mapping[str, Any],
    cfg_plot: Mapping[str, Any],
    *,
    fator_tempo_para_plot: float = 1.0,
    xlabel: str = "Tempo (s)",
    unidade_corrente: str = "µA",
    mostrar_extremos: bool = True,
    titulo: Optional[str] = None,
    cor_corrente: Optional[str] = None,
    rotulo_corrente: Optional[str] = None,
) -> Figure:
    """Gera figura dupla com `I(t)` (picos/vales locais opcionais) e `dI/dt`."""
    fator_t = max(1e-12, float(fator_tempo_para_plot))
    fator_i = _FATOR_ESCALA_CORRENTE.get(unidade_corrente, 1e6)
    unid_rot = unidade_corrente if unidade_corrente in _FATOR_ESCALA_CORRENTE else "µA"

    t_plot = np.asarray(res_din["t_sec"], dtype=float) / fator_t
    i_plot = np.asarray(res_din["i_si"], dtype=float) * fator_i
    didt_plot = np.asarray(res_din["di_dt_a_s"], dtype=float) * fator_i

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.4)) * 1.15),
        dpi=150,
    )
    try:
        lw, ms = estilo_serie_cfg(cfg_plot)
        cor_i = str(cor_corrente) if cor_corrente else cor_da_paleta(0, cfg_plot)
        rot_i = (
            str(rotulo_corrente).strip()
            if rotulo_corrente is not None and str(rotulo_corrente).strip()
            else "Corrente, I(t)"
        )

        ax1.plot(t_plot, i_plot, color=cor_i, linewidth=lw, label=rot_i, zorder=3)
        if mostrar_extremos:
            t_pk = np.asarray(res_din.get("t_picos", []), dtype=float)
            i_pk = np.asarray(res_din.get("i_picos", []), dtype=float)
            t_vl = np.asarray(res_din.get("t_vales", []), dtype=float)
            i_vl = np.asarray(res_din.get("i_vales", []), dtype=float)
            if len(t_pk) > 0:
                ax1.plot(t_pk / fator_t, i_pk * fator_i, "^", color="#D35400", markersize=max(5.5, ms * 1.1), label=f"Picos ({len(t_pk)})", zorder=5)
            if len(t_vl) > 0:
                ax1.plot(t_vl / fator_t, i_vl * fator_i, "v", color="#1F618D", markersize=max(5.5, ms * 1.1), label=f"Vales ({len(t_vl)})", zorder=5)

        ax2.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9, zorder=1)
        ax2.plot(t_plot, didt_plot, color=cor_da_paleta(2, cfg_plot), linewidth=lw, label="Taxa de variação, dI/dt", zorder=3)

        aplicar_estilo_figura(
            fig,
            ax1,
            cfg_plot,
            xlabel="",
            ylabel=f"Corrente, I ({unid_rot})",
            titulo=titulo,
            legenda_loc="best",
        )
        aplicar_estilo_figura(
            fig,
            ax2,
            cfg_plot,
            xlabel=xlabel,
            ylabel=f"Derivada, dI/dt ({unid_rot}/s)",
            legenda_loc="best",
        )
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


# ==============================================================================
# FOTORESPOSTA / LUZ (AM 1,5G — CICLOS ON/OFF & COMPARAÇÃO MULTI-AMOSTRA)
# ==============================================================================
def converter_corrente_foto_para_eixo_y(
    i_si: Sequence[float] | np.ndarray,
    *,
    modo_y: str,
    i_escuro_ref_a: float,
    tol_ref_a: float = _TOL_CORRENTE_REF_A,
) -> Tuple[np.ndarray, str]:
    """Converte vetor de corrente SI (A) para a grandeza selecionada no eixo Y de fotoresposta."""
    arr = np.asarray(i_si, dtype=float)
    if modo_y == "Corrente Absoluta (µA)":
        return arr * 1e6, "Corrente, I (µA)"
    if modo_y == "Corrente Absoluta (nA)":
        return arr * 1e9, "Corrente, I (nA)"
    if modo_y == "Corrente Absoluta (mA)":
        return arr * 1e3, "Corrente, I (mA)"
    if modo_y == "Corrente Absoluta (A)":
        return arr, "Corrente, I (A)"

    ref = float(i_escuro_ref_a)
    if modo_y == "Resposta Relativa ΔI/I₀ (%)":
        lbl = "Fotoresposta Relativa, ΔI/I$_0$ (%)"
        if not np.isfinite(ref) or abs(ref) <= float(tol_ref_a):
            return np.full_like(arr, np.nan, dtype=float), lbl
        return ((arr - ref) / abs(ref)) * 100.0, lbl
    if modo_y == "Corrente Normalizada (I/I₀)":
        lbl = "Corrente Normalizada, I/I$_0$"
        if not np.isfinite(ref) or abs(ref) <= float(tol_ref_a):
            return np.full_like(arr, np.nan, dtype=float), lbl
        return arr / ref, lbl
    raise ValueError(f"Modo de eixo Y desconhecido para fotoresposta: '{modo_y}'.")


_converter_corrente_foto_para_eixo_y = converter_corrente_foto_para_eixo_y


def _normalizar_janelas_luz_it(
    janelas_luz: Sequence[Tuple[float, float]],
    t_min_lim: float,
    t_max_lim: float,
) -> Tuple[List[Tuple[float, float]], bool]:
    """Filtra, recorta e mescla janelas ON/OFF sobrepostas ou encostadas."""
    candidatas: List[Tuple[float, float]] = []
    for item in janelas_luz or ():
        try:
            a_raw, b_raw = float(item[0]), float(item[1])
        except (TypeError, ValueError, IndexError):
            continue
        if not (np.isfinite(a_raw) and np.isfinite(b_raw)) or b_raw <= a_raw:
            continue
        a_clip = max(float(t_min_lim), a_raw)
        b_clip = min(float(t_max_lim), b_raw)
        if b_clip > a_clip:
            candidatas.append((a_clip, b_clip))

    if not candidatas:
        return [], False

    candidatas.sort(key=lambda par: par[0])
    mescladas: List[Tuple[float, float]] = [candidatas[0]]
    houve_mescla = False
    for a, b in candidatas[1:]:
        prev_a, prev_b = mescladas[-1]
        if a <= prev_b + 1e-12:
            houve_mescla = True
            mescladas[-1] = (prev_a, max(prev_b, b))
        else:
            mescladas.append((a, b))
    return mescladas, houve_mescla


def _estimar_ruido_linha_base_a(i_off: np.ndarray) -> float:
    """Estima desvio-padrão de ruído de alta frequência na linha de base escura via MAD de ΔI."""
    if len(i_off) < 4:
        return 0.0
    diffs = np.diff(np.asarray(i_off, dtype=float))
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) < 3:
        return 0.0
    med = float(np.median(diffs))
    mad = float(np.median(np.abs(diffs - med)))
    return float((1.4826 * mad) / np.sqrt(2.0))


def analisar_fotoresposta_it(
    t_plot: Sequence[float],
    i_si: Sequence[float],
    janelas_luz: Sequence[Tuple[float, float]] = (),
    *,
    fator_plot_para_seg: float = 60.0,
    v_arr: Optional[Sequence[float]] = None,
    excluir_zero_v_patamar: bool = True,
    tol_foto_a: float = 1e-15,
    tol_ref_a: float = _TOL_CORRENTE_REF_A,
    fator_ruido_foto: float = 3.0,
) -> Dict[str, Any]:
    """
    Analisa ciclos de fotoresposta ON/OFF (ex.: iluminação AM 1,5G vs. escuro):
      - ΔI, ganho percentual ΔI/I_OFF (%), razão claro/escuro (I_ON/I_OFF)
      - Retenção e decaimento ciclo a ciclo (%), CoV(ΔI %)
      - Deriva linear no escuro, piso de ruído (SNR) e estabilidade acumulada
    """
    t_raw = np.asarray(t_plot, dtype=float)
    i_raw = np.asarray(i_si, dtype=float)
    if t_raw.shape != i_raw.shape:
        raise ValueError("Os vetores de tempo e corrente devem possuir o mesmo tamanho.")

    if v_arr is not None:
        v_raw = np.asarray(v_arr, dtype=float)
        if v_raw.shape != t_raw.shape:
            raise ValueError("O vetor de tensão V(t) deve possuir o mesmo tamanho da série I×t.")
        mask_ok = np.isfinite(t_raw) & np.isfinite(i_raw) & np.isfinite(v_raw)
    else:
        v_raw = None
        mask_ok = np.isfinite(t_raw) & np.isfinite(i_raw)

    if int(np.sum(mask_ok)) < 2:
        raise ValueError("São necessários pelo menos 2 pontos válidos para análise de fotoresposta.")

    idx_sort = np.argsort(t_raw[mask_ok], kind="mergesort")
    t_arr = t_raw[mask_ok][idx_sort]
    i_arr = i_raw[mask_ok][idx_sort]
    v_ord = v_raw[mask_ok][idx_sort] if v_raw is not None else None
    fator_seg = max(1e-12, float(fator_plot_para_seg))
    t_sec = t_arr * fator_seg

    janelas_validas, janelas_mescladas = _normalizar_janelas_luz_it(
        janelas_luz, float(t_arr[0]), float(t_arr[-1])
    )
    avisos: List[str] = []
    if janelas_mescladas:
        avisos.append("Janelas ON/OFF sobrepostas ou encostadas foram mescladas automaticamente.")

    mask_off = np.ones(len(t_arr), dtype=bool)
    for t_ini, t_fim in janelas_validas:
        mask_off[(t_arr >= t_ini) & (t_arr <= t_fim)] = False

    if janelas_validas:
        mask_pre0 = mask_off & (t_arr < janelas_validas[0][0])
        if np.any(mask_pre0):
            pts_pre0 = i_arr[mask_pre0]
            i_escuro_ref = float(np.median(pts_pre0[-min(len(pts_pre0), 10) :]))
        elif np.any(mask_off):
            # Pulso 1 começa já em t=0: usa o primeiro segmento OFF real após o pulso
            idx_off = np.flatnonzero(mask_off)
            quebras = np.flatnonzero(np.diff(idx_off) > 1)
            fim_seg = int(quebras[0] + 1) if len(quebras) > 0 else len(idx_off)
            pts_off0 = i_arr[idx_off[:fim_seg]]
            i_escuro_ref = float(np.median(pts_off0[: min(len(pts_off0), 10)]))
        else:
            i_escuro_ref = float(np.median(i_arr[: max(2, min(15, len(i_arr)))]))
            avisos.append("Nenhum trecho no escuro fora das janelas ON/OFF.")
    else:
        i_escuro_ref = float(np.median(i_arr[: max(2, min(15, len(i_arr)))]))

    # Estabilidade avaliada no escuro quando há janelas ON/OFF para evitar distorção se o recorte terminar em ON
    if janelas_validas and int(np.sum(mask_off)) >= 2:
        res_estab = analisar_estabilidade_it(
            t_sec[mask_off],
            i_arr[mask_off],
            v_ord[mask_off] if v_ord is not None else None,
            excluir_zero_v_patamar=excluir_zero_v_patamar,
        )
    else:
        res_estab = analisar_estabilidade_it(
            t_sec,
            i_arr,
            v_ord,
            excluir_zero_v_patamar=excluir_zero_v_patamar,
        )

    taxa_deriva_a_s = float("nan")
    taxa_deriva_pct_min = float("nan")
    try:
        if janelas_validas and int(np.sum(mask_off)) >= 3 and float(np.ptp(t_sec[mask_off])) > 1e-12:
            res_din = analisar_dinamica_temporal_it(t_sec[mask_off], i_arr[mask_off])
            taxa_deriva_a_s = float(res_din["taxa_deriva_a_s"])
            taxa_deriva_pct_min = float(res_din["taxa_deriva_pct_min"])
        elif len(t_sec) >= 3 and float(np.ptp(t_sec)) > 1e-12:
            res_din = analisar_dinamica_temporal_it(t_sec, i_arr)
            taxa_deriva_a_s = float(res_din["taxa_deriva_a_s"])
            taxa_deriva_pct_min = float(res_din["taxa_deriva_pct_min"])
    except ValueError:
        pass

    ruido_off_a = _estimar_ruido_linha_base_a(i_arr[mask_off]) if int(np.sum(mask_off)) >= 4 else 0.0
    tol_ref = float(tol_ref_a)
    limiar_foto = max(float(tol_foto_a), float(fator_ruido_foto) * ruido_off_a)

    ciclos: List[Dict[str, Any]] = []
    deltas_med_abs: List[float] = []
    for idx_j, (t_ini, t_fim) in enumerate(janelas_validas):
        mask_on = (t_arr >= t_ini) & (t_arr <= t_fim)
        if not np.any(mask_on):
            continue

        prev_fim = janelas_validas[idx_j - 1][1] if idx_j > 0 else float(t_arr[0])
        next_ini = janelas_validas[idx_j + 1][0] if (idx_j + 1) < len(janelas_validas) else float(t_arr[-1])

        mask_pre = mask_off & (t_arr >= prev_fim) & (t_arr < t_ini)
        if np.any(mask_pre):
            pts_off = i_arr[mask_pre]
            i_off = float(np.median(pts_off[-min(len(pts_off), 10) :]))
        else:
            # Ex.: pulso 1 iniciando em t=0 -> usa segmento OFF imediatamente posterior ao pulso
            mask_post = mask_off & (t_arr > t_fim) & (t_arr <= next_ini)
            if np.any(mask_post):
                pts_post = i_arr[mask_post]
                i_off = float(np.median(pts_post[: min(len(pts_post), 10)]))
            else:
                i_off = float(i_escuro_ref)

        i_on_pts = i_arr[mask_on]
        idx_ext = int(np.argmax(np.abs(i_on_pts - i_off)))
        i_on = float(i_on_pts[idx_ext])
        delta_i = float(i_on - i_off)
        delta_i_abs = float(abs(delta_i))
        deltas_med_abs.append(float(abs(float(np.median(i_on_pts)) - i_off)))

        if abs(i_off) > tol_ref:
            ganho_pct = float((delta_i / abs(i_off)) * 100.0)
            razao_on_off = float(abs(i_on) / abs(i_off))
        else:
            ganho_pct = float("nan")
            razao_on_off = float("nan")

        ciclos.append(
            {
                "ciclo": len(ciclos) + 1,
                "t_ini": float(t_ini),
                "t_fim": float(t_fim),
                "i_off_a": float(i_off),
                "i_on_a": float(i_on),
                "delta_i_a": delta_i,
                "delta_i_abs_a": delta_i_abs,
                "ganho_pct": ganho_pct,
                "razao_on_off": razao_on_off,
                "retencao_vs_c1_pct": float("nan"),
            }
        )

    if ciclos:
        i_escuro_medio_a = float(np.mean([c["i_off_a"] for c in ciclos]))
        i_luz_medio_a = float(np.mean([c["i_on_a"] for c in ciclos]))
        delta_i_medio_a = float(np.mean([c["delta_i_a"] for c in ciclos]))
        delta_i_abs_medio_a = float(np.mean([c["delta_i_abs_a"] for c in ciclos]))
        delta_med_medio_abs = float(np.mean(deltas_med_abs)) if deltas_med_abs else 0.0
        ganhos_validos = [c["ganho_pct"] for c in ciclos if np.isfinite(c["ganho_pct"])]
        razoes_validas = [c["razao_on_off"] for c in ciclos if np.isfinite(c["razao_on_off"])]
        ganho_medio_pct = float(np.mean(ganhos_validos)) if ganhos_validos else float("nan")
        razao_on_off_media = float(np.mean(razoes_validas)) if razoes_validas else float("nan")
        tem_fotoresposta = bool(delta_med_medio_abs > limiar_foto and delta_i_abs_medio_a > limiar_foto)

        if tem_fotoresposta:
            delta_1 = float(ciclos[0]["delta_i_abs_a"])
            if delta_1 > limiar_foto:
                for c_item in ciclos:
                    c_item["retencao_vs_c1_pct"] = float((c_item["delta_i_abs_a"] / delta_1) * 100.0)
            if len(ciclos) >= 2 and delta_1 > limiar_foto:
                delta_last = float(ciclos[-1]["delta_i_abs_a"])
                retencao_final_pct = float((delta_last / delta_1) * 100.0)
                decaimento_total_pct = float(((delta_1 - delta_last) / delta_1) * 100.0)
                arr_d = np.array([c["delta_i_abs_a"] for c in ciclos], dtype=float)
                media_d = float(np.mean(arr_d))
                cov_delta_i_pct = (
                    float((np.std(arr_d, ddof=1) / media_d) * 100.0)
                    if media_d > limiar_foto
                    else float("nan")
                )
            else:
                retencao_final_pct = float("nan")
                decaimento_total_pct = float("nan")
                cov_delta_i_pct = float("nan")
        else:
            retencao_final_pct = float("nan")
            decaimento_total_pct = float("nan")
            cov_delta_i_pct = float("nan")
    else:
        i_escuro_medio_a = float(i_escuro_ref)
        i_luz_medio_a = float("nan")
        delta_i_medio_a = float("nan")
        delta_i_abs_medio_a = float("nan")
        ganho_medio_pct = float("nan")
        razao_on_off_media = float("nan")
        retencao_final_pct = float("nan")
        decaimento_total_pct = float("nan")
        cov_delta_i_pct = float("nan")
        tem_fotoresposta = False

    n_ciclos = len(ciclos)
    if n_ciclos == 0:
        observacao = "Sem faixas ON/OFF (estabilidade contínua)."
    elif not tem_fotoresposta:
        observacao = "Sinal constante / ruído sem fotocorrente mensurável."
    elif n_ciclos == 1:
        observacao = "1 ciclo ON/OFF (retenção/CoV ciclo a ciclo requer ≥ 2 ciclos)."
    else:
        observacao = "OK"

    return {
        "n_ciclos": int(n_ciclos),
        "tem_fotoresposta": tem_fotoresposta,
        "observacao": observacao,
        "i_escuro_ref_a": float(i_escuro_ref),
        "i_escuro_medio_a": i_escuro_medio_a,
        "i_luz_medio_a": i_luz_medio_a,
        "delta_i_medio_a": delta_i_medio_a,
        "delta_i_abs_medio_a": delta_i_abs_medio_a,
        "ganho_medio_pct": ganho_medio_pct,
        "razao_on_off_media": razao_on_off_media,
        "retencao_final_pct": retencao_final_pct,
        "decaimento_total_pct": decaimento_total_pct,
        "cov_delta_i_pct": cov_delta_i_pct,
        "taxa_deriva_a_s": taxa_deriva_a_s,
        "taxa_deriva_pct_min": taxa_deriva_pct_min,
        "variacao_acumulada_final_pct": float(res_estab["variacao_acumulada_final_pct"]),
        "variacao_max_abs_pct": float(res_estab["variacao_max_abs_pct"]),
        "cov_estabilidade_pct": float(res_estab["cov_patamar_pct"]),
        "ruido_off_a": float(ruido_off_a),
        "janelas_sobrepostas_mescladas": bool(janelas_mescladas),
        "avisos": avisos,
        "ciclos": ciclos,
        "janelas_validas": janelas_validas,
        "t_plot": t_arr,
        "i_si": i_arr,
    }


def montar_tabela_comparativa_fotoresposta(
    amostras: Sequence[Mapping[str, Any]],
    janelas_luz: Sequence[Tuple[float, float]] = (),
    *,
    fator_plot_para_seg: float = 60.0,
    t_min: Optional[float] = None,
    t_max: Optional[float] = None,
    excluir_zero_v_patamar: bool = True,
    tol_foto_a: float = 1e-15,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    """
    Avalia múltiplas amostras/condições de fotoresposta individualmente (sem mutar entrada)
    e retorna `(series_foto, df_resumo, df_ciclos_todos)`.
    """
    series_foto: List[Dict[str, Any]] = []
    linhas_resumo: List[Dict[str, Any]] = []
    linhas_ciclos: List[Dict[str, Any]] = []

    for item in amostras or ():
        t_arr = np.asarray(item["t_plot"], dtype=float)
        i_arr = np.asarray(item["i_si"], dtype=float)
        v_item = item.get("v_raw")
        v_arr = np.asarray(v_item, dtype=float) if v_item is not None else None

        mask = np.isfinite(t_arr) & np.isfinite(i_arr)
        if v_arr is not None:
            mask = mask & np.isfinite(v_arr)
        if t_min is not None:
            mask = mask & (t_arr >= float(t_min))
        if t_max is not None:
            mask = mask & (t_arr <= float(t_max))

        if int(np.sum(mask)) < 2:
            continue

        t_sub = t_arr[mask]
        i_sub = i_arr[mask]
        v_sub = v_arr[mask] if v_arr is not None else None

        foto = analisar_fotoresposta_it(
            t_sub,
            i_sub,
            janelas_luz,
            fator_plot_para_seg=fator_plot_para_seg,
            v_arr=v_sub,
            excluir_zero_v_patamar=excluir_zero_v_patamar,
            tol_foto_a=tol_foto_a,
        )

        nome_arq = str(item.get("nome") or item.get("nome_canonico") or f"Curva {len(series_foto) + 1}")
        nome_can = str(item.get("nome_canonico") or nome_arq)
        rotulo = str(item.get("label") or nome_can)
        cor = item.get("color")

        series_foto.append(
            {
                "nome": nome_arq,
                "nome_canonico": nome_can,
                "label": rotulo,
                "color": cor,
                "t_plot": foto["t_plot"],
                "i_si": foto["i_si"],
                "foto": foto,
            }
        )
        linhas_resumo.append(
            {
                "Série": rotulo,
                "Arquivo": nome_arq,
                "Ciclos ON/OFF": foto["n_ciclos"],
                "I_OFF Médio (µA)": foto["i_escuro_medio_a"] * 1e6 if np.isfinite(foto["i_escuro_medio_a"]) else float("nan"),
                "I_ON Médio (µA)": foto["i_luz_medio_a"] * 1e6 if np.isfinite(foto["i_luz_medio_a"]) else float("nan"),
                "ΔI Médio (µA)": foto["delta_i_medio_a"] * 1e6 if np.isfinite(foto["delta_i_medio_a"]) else float("nan"),
                "Ganho ΔI/I_OFF (%)": foto["ganho_medio_pct"],
                "Razão I_ON/I_OFF": foto["razao_on_off_media"],
                "Retenção N/1 (%)": foto["retencao_final_pct"],
                "Decaimento (%)": foto["decaimento_total_pct"],
                "CoV ΔI (%)": foto["cov_delta_i_pct"],
                "Deriva (%/min)": foto["taxa_deriva_pct_min"],
                "Var. Acum. (%)": foto["variacao_acumulada_final_pct"],
                "Observação": foto["observacao"],
            }
        )

        for c_item in foto["ciclos"]:
            linhas_ciclos.append(
                {
                    "Série": rotulo,
                    "Arquivo": nome_arq,
                    "Ciclo": c_item["ciclo"],
                    "Início": c_item["t_ini"],
                    "Fim": c_item["t_fim"],
                    "I_OFF (µA)": c_item["i_off_a"] * 1e6,
                    "I_ON (µA)": c_item["i_on_a"] * 1e6,
                    "ΔI (µA)": c_item["delta_i_a"] * 1e6,
                    "Ganho (%)": c_item["ganho_pct"],
                    "Razão I_ON/I_OFF": c_item["razao_on_off"],
                    "Retenção vs C1 (%)": c_item["retencao_vs_c1_pct"],
                }
            )

    cols_resumo = [
        "Série",
        "Arquivo",
        "Ciclos ON/OFF",
        "I_OFF Médio (µA)",
        "I_ON Médio (µA)",
        "ΔI Médio (µA)",
        "Ganho ΔI/I_OFF (%)",
        "Razão I_ON/I_OFF",
        "Retenção N/1 (%)",
        "Decaimento (%)",
        "CoV ΔI (%)",
        "Deriva (%/min)",
        "Var. Acum. (%)",
        "Observação",
    ]
    cols_ciclos = [
        "Série",
        "Arquivo",
        "Ciclo",
        "Início",
        "Fim",
        "I_OFF (µA)",
        "I_ON (µA)",
        "ΔI (µA)",
        "Ganho (%)",
        "Razão I_ON/I_OFF",
        "Retenção vs C1 (%)",
    ]
    return (
        series_foto,
        pd.DataFrame(linhas_resumo, columns=cols_resumo),
        pd.DataFrame(linhas_ciclos, columns=cols_ciclos),
    )


def plotar_comparacao_fotoresposta_it(
    series_foto: Sequence[Mapping[str, Any]],
    cfg_plot: Mapping[str, Any],
    *,
    modo_y: str = "Corrente Absoluta (µA)",
    xlabel: str = "Tempo em minutos",
    ylabel: Optional[str] = None,
    titulo: Optional[str] = None,
    janelas_luz: Sequence[Tuple[float, float]] = (),
    cor_faixa: str = "#FFE082",
    rotulo_luz: str = "AM 1,5G",
    rotulo_escuro: str = "Escuro",
    limites_x: Optional[Tuple[float, float]] = None,
    limites_y: Optional[Tuple[float, float]] = None,
    legenda_loc: str = "best",
) -> Figure:
    """Plota comparação multi-curva de fotoresposta ON/OFF respeitando `cfg_plot` e ordem/cores."""
    if not series_foto:
        raise ValueError("Nenhuma série disponível para o gráfico de fotoresposta.")

    # Pré-validação completa ANTES de abrir qualquer figura Matplotlib (evita vazamento)
    curvas_prep: List[Tuple[np.ndarray, np.ndarray, str, str, str]] = []
    t_mins: List[float] = []
    t_maxs: List[float] = []
    y_finitos: List[np.ndarray] = []
    ylabel_auto = ylabel

    for idx, item in enumerate(series_foto):
        t_arr = np.asarray(item["t_plot"], dtype=float)
        i_arr = np.asarray(item["i_si"], dtype=float)
        if len(t_arr) == 0 or len(t_arr) != len(i_arr):
            continue
        foto_info = item.get("foto") or {}
        i_ref = float(foto_info.get("i_escuro_ref_a", float(i_arr[0])))
        y_vals, lbl_y_conv = converter_corrente_foto_para_eixo_y(
            i_arr,
            modo_y=modo_y,
            i_escuro_ref_a=i_ref,
        )
        if ylabel_auto is None:
            ylabel_auto = lbl_y_conv

        t_mins.append(float(np.min(t_arr)))
        t_maxs.append(float(np.max(t_arr)))
        y_fin = y_vals[np.isfinite(y_vals)]
        if len(y_fin) > 0:
            y_finitos.append(y_fin)

        cor = str(item.get("color") or cor_da_paleta(idx, cfg_plot))
        rotulo = str(item.get("label") or item.get("nome_canonico") or f"Série {idx + 1}")
        linestyle = str(item.get("linestyle", "-"))
        curvas_prep.append((t_arr, y_vals, linestyle, cor, rotulo))

    if not curvas_prep:
        raise ValueError("Nenhuma série válida disponível para o gráfico de fotoresposta.")
    if not y_finitos:
        raise ValueError(
            "Não foi possível normalizar as curvas: corrente escura de referência I₀ ≈ 0 A."
        )

    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.2))),
        dpi=150,
    )
    try:
        lw, _ms = estilo_serie_cfg(cfg_plot)
        for idx, (t_arr, y_vals, linestyle, cor, rotulo) in enumerate(curvas_prep):
            if not np.any(np.isfinite(y_vals)):
                continue
            ax.plot(
                t_arr,
                y_vals,
                linestyle=linestyle,
                color=cor,
                linewidth=lw,
                label=rotulo,
                zorder=3 + idx,
            )

        x_ini = float(limites_x[0]) if limites_x is not None else min(t_mins)
        x_fim = float(limites_x[1]) if limites_x is not None else max(t_maxs)
        if x_fim > x_ini:
            ax.set_xlim(x_ini, x_fim)

        y_concat = np.concatenate(y_finitos)
        y_span = max(1e-12, float(np.max(y_concat) - np.min(y_concat)))
        if limites_y is not None:
            ax.set_ylim(float(limites_y[0]), float(limites_y[1]))
        else:
            ax.set_ylim(float(np.min(y_concat)) - 0.10 * y_span, float(np.max(y_concat)) + 0.16 * y_span)

        janelas_plot, _ = _normalizar_janelas_luz_it(janelas_luz, x_ini, x_fim)
        if janelas_plot:
            font_esc = max(7, int(cfg_plot.get("font_ticks", 9)) - 1)
            trans_top = ax.get_xaxis_transform()
            for a, b in janelas_plot:
                ax.axvspan(a, b, color=cor_faixa, alpha=0.35, lw=0, zorder=1)
                if rotulo_luz.strip():
                    ax.text(
                        0.5 * (a + b),
                        0.95,
                        rotulo_luz.strip(),
                        transform=trans_top,
                        ha="center",
                        va="top",
                        fontsize=font_esc,
                        color="#5D4037",
                        zorder=2,
                    )

            if rotulo_escuro.strip():
                lacunas: List[Tuple[float, float]] = []
                cursor = x_ini
                for a, b in janelas_plot:
                    if a > cursor:
                        lacunas.append((cursor, a))
                    cursor = max(cursor, b)
                if x_fim > cursor:
                    lacunas.append((cursor, x_fim))
                largura_total = max(1e-12, x_fim - x_ini)
                for l0, l1 in lacunas:
                    if (l1 - l0) >= 0.06 * largura_total:
                        ax.text(
                            0.5 * (l0 + l1),
                            0.95,
                            rotulo_escuro.strip(),
                            transform=trans_top,
                            ha="center",
                            va="top",
                            fontsize=font_esc,
                            color="#444444",
                            zorder=2,
                        )

        aplicar_estilo_figura(
            fig,
            ax,
            cfg_plot,
            xlabel=xlabel,
            ylabel=ylabel_auto or "Corrente, I (µA)",
            titulo=titulo,
            legenda_loc=legenda_loc,
            labelpad=7,
        )
        return fig
    except Exception:
        plt.close(fig)
        raise
