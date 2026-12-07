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


def analisar_estabilidade_it(
    t_sec: Sequence[float],
    i_si: Sequence[float],
    v_arr: Optional[Sequence[float]] = None,
    *,
    excluir_zero_v_patamar: bool = True,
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

    t_pat = t_arr[mask_calc]
    i_pat = i_arr[mask_calc]

    n_ref = max(1, min(int(n_pontos_t0), len(i_pat)))
    i_t0 = float(i_pat[0]) if n_ref == 1 else float(np.median(i_pat[:n_ref]))
    if abs(i_t0) < 1e-18:
        i_t0_seg = 1e-18 if i_t0 >= 0 else -1e-18
    else:
        i_t0_seg = i_t0

    i_norm_full = i_arr / i_t0_seg
    var_pct_full = ((i_arr - i_t0) / abs(i_t0_seg)) * 100.0

    i_norm_pat = i_pat / i_t0_seg
    var_pct_pat = ((i_pat - i_t0) / abs(i_t0_seg)) * 100.0

    media_pat = float(np.mean(i_pat))
    desvio_pat = float(np.std(i_pat, ddof=1)) if len(i_pat) > 1 else 0.0
    cov_pat = float((desvio_pat / abs(media_pat)) * 100.0) if abs(media_pat) > 1e-18 else float("nan")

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
        "razao_final_i_i0": float(i_norm_pat[-1]),
        "variacao_acumulada_final_pct": float(var_pct_pat[-1]),
        "variacao_max_abs_pct": float(np.max(np.abs(var_pct_pat))),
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

    ref_i0 = max(1e-18, abs(float(i_u[0])))
    taxa_pct_min = float((slope * 60.0 / ref_i0) * 100.0)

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
            ax1.plot(t_exc, yn_exc, "x", color="#C0392B", markersize=max(5.5, ms * 1.2), label="Ponto 0 V (excluído do cálculo)", zorder=5)
            ax2.plot(t_exc, yv_exc, "x", color="#C0392B", markersize=max(5.5, ms * 1.2), label="Ponto 0 V (excluído do cálculo)", zorder=5)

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
