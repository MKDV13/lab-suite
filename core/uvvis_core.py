# -*- coding: utf-8 -*-
"""
core/uvvis_core.py
Núcleo científico puro (sem chamadas `st.*`) para análise UV-Vis opcional:
  - Normalização espectral (`nenhuma`, `pico` = Abs/Abs_max, `minmax` = 0..1)
  - Derivada espectral `dA/dλ` com suavização Savitzky–Golay opcional e cruzamentos de zero
  - Inferência opcional de valor de série (concentração/volume/espessura) a partir do nome
  - Regressão Beer–Lambert opcional (`A = ε·ℓ·c + b` ou forçada pela origem)
  - Geração de figuras respeitando `cfg_plot` e presets visuais
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.signal import savgol_filter

from core.estilo import aplicar_estilo_figura, fmt_cientifico, fmt_num
from core.presets_export import cor_da_paleta, estilo_serie_cfg

_MODOS_NORMALIZACAO: Dict[str, str] = {
    "nenhuma": "Absorbância (u.a.)",
    "pico": "Absorbância Normalizada (A / A_máx)",
    "minmax": "Absorbância Normalizada (0 a 1)",
}

_RE_VALOR_SERIE = re.compile(
    r"(?<![a-zA-Z0-9])"
    r"(?<!\d[.,])"
    r"(?<!\d[eE][+-])"
    r"(\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?)\s*"
    r"(mg/mL|mg/L|µg/mL|ug/mL|mol/L|mmol/L|µmol/L|umol/L|µM|uM|mM|nM|M|ppm|ppb|µL|uL|mL|nm|%)"
    r"(?![a-zA-Z0-9])",
    flags=re.IGNORECASE,
)


def normalizar_espectro_uvvis(
    abs_vals: Sequence[float],
    modo: str = "nenhuma",
) -> Tuple[np.ndarray, str]:
    """
    Aplica normalização opcional ao espectro UV-Vis sem alterar os dados brutos.
      - `nenhuma`: absorbância bruta
      - `pico`: razão pelo pico máximo positivo (`Abs / Abs_max`)
      - `minmax`: reescala linear `(Abs - Abs_min) / (Abs_max - Abs_min)`
    """
    arr = np.asarray(abs_vals, dtype=float).copy()
    modo_id = str(modo or "nenhuma").strip().lower()
    if modo_id not in _MODOS_NORMALIZACAO:
        raise ValueError(f"Modo de normalização UV-Vis desconhecido: '{modo}'.")

    if modo_id == "nenhuma":
        return arr, _MODOS_NORMALIZACAO["nenhuma"]

    finitos = np.isfinite(arr)
    if not np.any(finitos):
        return arr, _MODOS_NORMALIZACAO[modo_id]

    if modo_id == "pico":
        a_max = float(np.max(arr[finitos]))
        if a_max <= 1e-15:
            return arr, _MODOS_NORMALIZACAO["pico"]
        return arr / a_max, _MODOS_NORMALIZACAO["pico"]

    a_min = float(np.min(arr[finitos]))
    a_max = float(np.max(arr[finitos]))
    if (a_max - a_min) <= 1e-15:
        return arr, _MODOS_NORMALIZACAO["minmax"]
    return (arr - a_min) / (a_max - a_min), _MODOS_NORMALIZACAO["minmax"]


def calcular_derivada_espectral(
    wl: Sequence[float],
    abs_vals: Sequence[float],
    *,
    suavizar_janela: int = 0,
    ordem_poly: int = 2,
) -> Dict[str, Any]:
    """
    Calcula a derivada espectral `dA/dλ` sobre comprimentos de onda ordenados e únicos,
    com suavização Savitzky–Golay opcional e detecção de máximos por cruzamento de zero.
    """
    wl_arr = np.asarray(wl, dtype=float)
    abs_arr = np.asarray(abs_vals, dtype=float)
    finitos = np.isfinite(wl_arr) & np.isfinite(abs_arr) & (wl_arr > 0.0)
    if int(finitos.sum()) < 3:
        raise ValueError("São necessários pelo menos 3 pontos válidos para calcular dA/dλ.")

    df_ord = (
        pd.DataFrame({"wl": np.round(wl_arr[finitos], 6), "abs": abs_arr[finitos]})
        .groupby("wl", as_index=False)["abs"]
        .mean()
        .sort_values("wl")
    )
    if len(df_ord) < 3:
        raise ValueError("São necessários pelo menos 3 comprimentos de onda distintos para dA/dλ.")

    wl_u = df_ord["wl"].to_numpy(dtype=float)
    a_u = df_ord["abs"].to_numpy(dtype=float)

    janela_efetiva = 0
    a_proc = a_u.copy()
    if int(suavizar_janela) >= 5 and len(a_u) >= 5:
        win = min(int(suavizar_janela), len(a_u))
        if win % 2 == 0:
            win -= 1
        ordem_ef = min(int(ordem_poly), win - 1)
        if win >= 5 and ordem_ef >= 1 and win > ordem_ef:
            a_proc = savgol_filter(a_u, window_length=win, polyorder=ordem_ef)
            janela_efetiva = win

    da_dl = np.gradient(a_proc, wl_u)
    fin_grad = np.isfinite(da_dl)

    cruzamentos_pico: List[float] = []
    for idx in range(len(da_dl) - 1):
        y0, y1 = float(da_dl[idx]), float(da_dl[idx + 1])
        if np.isfinite(y0) and np.isfinite(y1) and y0 > 0.0 and y1 <= 0.0 and (y0 - y1) > 1e-18:
            frac = y0 / (y0 - y1)
            wl_zero = float(wl_u[idx] + frac * (wl_u[idx + 1] - wl_u[idx]))
            if np.isfinite(wl_zero):
                cruzamentos_pico.append(wl_zero)

    if np.any(fin_grad):
        da_pos = np.where(fin_grad, da_dl, -np.inf)
        da_neg = np.where(fin_grad, da_dl, np.inf)
        idx_pos = int(np.argmax(da_pos))
        idx_neg = int(np.argmin(da_neg))
        wl_pos = float(wl_u[idx_pos])
        wl_neg = float(wl_u[idx_neg])
        max_d = float(da_dl[idx_pos])
        min_d = float(da_dl[idx_neg])
    else:
        wl_pos = wl_neg = max_d = min_d = float("nan")

    return {
        "wl": wl_u,
        "abs_suavizada": a_proc,
        "da_dl": da_dl,
        "janela_suavizacao": janela_efetiva,
        "cruzamentos_pico_nm": cruzamentos_pico,
        "wl_inflexao_pos_nm": wl_pos,
        "wl_inflexao_neg_nm": wl_neg,
        "max_derivada": max_d,
        "min_derivada": min_d,
        "n_pontos": int(len(wl_u)),
    }


def detectar_saturacao_uvvis(
    wl: Sequence[float],
    abs_vals: Sequence[float],
    *,
    limiar_abs: float = 2.5,
    min_pontos: int = 3,
    tol_plato: float = 1e-3,
) -> Dict[str, Any]:
    """
    Detecta platôs de pico achatado/truncado em alta absorbância (saturação de detector/luz espúria)
    sem descartar nem distorcer pontos válidos.
    """
    wl_arr = np.asarray(wl, dtype=float)
    ab_arr = np.asarray(abs_vals, dtype=float)
    mask = np.isfinite(wl_arr) & np.isfinite(ab_arr) & (wl_arr > 0.0)
    if int(np.sum(mask)) < max(int(min_pontos), 2):
        return {
            "saturado": False,
            "n_pontos": 0,
            "abs_max": float("nan"),
            "wl_inicio_nm": float("nan"),
            "wl_fim_nm": float("nan"),
            "aviso": "",
        }

    wl_ok = wl_arr[mask]
    ab_ok = ab_arr[mask]
    ord_wl = np.argsort(wl_ok, kind="mergesort")
    wl_ok = wl_ok[ord_wl]
    ab_ok = ab_ok[ord_wl]

    abs_max = float(np.max(ab_ok))
    if not np.isfinite(abs_max) or abs_max < float(limiar_abs):
        return {
            "saturado": False,
            "n_pontos": 0,
            "abs_max": abs_max,
            "wl_inicio_nm": float("nan"),
            "wl_fim_nm": float("nan"),
            "aviso": "",
        }

    tol = max(float(tol_plato), 1e-9)
    n_req = max(int(min_pontos), 2)
    teto_plato = max(float(limiar_abs), abs_max - 5.0 * tol)
    em_pico = ab_ok >= teto_plato

    melhor_ini = -1
    melhor_fim = -1
    melhor_len = 0
    i = 0
    n_tot = len(ab_ok)
    while i < n_tot:
        if not em_pico[i]:
            i += 1
            continue
        j = i + 1
        val_min = ab_ok[i]
        val_max = ab_ok[i]
        while j < n_tot and em_pico[j]:
            n_min = min(val_min, ab_ok[j])
            n_max = max(val_max, ab_ok[j])
            if (n_max - n_min) > 2.0 * tol and abs(ab_ok[j] - ab_ok[j - 1]) > tol:
                break
            val_min, val_max = n_min, n_max
            j += 1
        comp = j - i
        if comp >= n_req and comp > melhor_len:
            melhor_len = comp
            melhor_ini = i
            melhor_fim = j - 1
        i = j

    if melhor_len < n_req or melhor_ini < 0:
        return {
            "saturado": False,
            "n_pontos": 0,
            "abs_max": abs_max,
            "wl_inicio_nm": float("nan"),
            "wl_fim_nm": float("nan"),
            "aviso": "",
        }

    wl_ini = float(wl_ok[melhor_ini])
    wl_fim = float(wl_ok[melhor_fim])
    aviso = (
        f"Possível saturação/truncamento de pico em alta absorbância "
        f"(platô de {melhor_len} pontos em {wl_ini:.1f}–{wl_fim:.1f} nm, A_máx ≈ {abs_max:.3f})."
    )
    return {
        "saturado": True,
        "n_pontos": int(melhor_len),
        "abs_max": abs_max,
        "wl_inicio_nm": wl_ini,
        "wl_fim_nm": wl_fim,
        "aviso": aviso,
    }


def inferir_valor_serie_uvvis(nome_amostra: str) -> Tuple[Optional[float], str]:
    """
    Extrai opcionalmente `(valor, unidade)` de concentração/volume/espessura a partir do
    nome da amostra (ex.: `'P3HT 10 uM'`, `'Filme_0,5mg/mL'`). Retorna `(None, "")` quando ausente.
    """
    match = _RE_VALOR_SERIE.search(str(nome_amostra or ""))
    if not match:
        return None, ""
    val_str = match.group(1).replace(",", ".")
    unidade = match.group(2)
    try:
        val = float(val_str)
    except ValueError:
        return None, ""
    if not np.isfinite(val):
        return None, ""
    return val, unidade


def analisar_beer_lambert(
    concentracoes: Sequence[float],
    absorbancias: Sequence[float],
    *,
    caminho_optico_cm: float = 1.0,
    forcar_origem: bool = False,
) -> Dict[str, Any]:
    """
    Ajuste linear Beer–Lambert `A = (ε·ℓ)·c + b` (ou `A = (ε·ℓ)·c` quando `forcar_origem=True`).
    Retorna `slope`, `intercept`, `eps_efetivo`, `r2`, `rmse`, `residuos`, etc.
    """
    ell = float(caminho_optico_cm)
    if not np.isfinite(ell) or ell <= 0.0:
        raise ValueError("O caminho óptico ℓ deve ser positivo e finito (em cm).")

    c_arr = np.asarray(concentracoes, dtype=float)
    a_arr = np.asarray(absorbancias, dtype=float)
    if len(c_arr) != len(a_arr):
        raise ValueError("Os vetores de concentração e absorbância devem ter o mesmo tamanho.")

    mask = np.isfinite(c_arr) & np.isfinite(a_arr)
    c_ok = c_arr[mask]
    a_ok = a_arr[mask]
    if len(c_ok) < 2 or float(np.ptp(c_ok)) <= 1e-15:
        raise ValueError("São necessários pelo menos 2 valores distintos da série para ajustar Beer–Lambert.")

    ordem = np.argsort(c_ok)
    c_ord = c_ok[ordem]
    a_ord = a_ok[ordem]

    if forcar_origem:
        denom = float(np.sum(c_ord ** 2))
        if denom <= 1e-30:
            raise ValueError("Valores da série nulos; não é possível ajustar reta pela origem.")
        slope = float(np.sum(c_ord * a_ord) / denom)
        intercept = 0.0
    else:
        slope_f, intercept_f = np.polyfit(c_ord, a_ord, 1)
        slope = float(slope_f)
        intercept = float(intercept_f)

    a_fit = slope * c_ord + intercept
    residuos = a_ord - a_fit
    ss_res = float(np.sum(residuos ** 2))
    ss_tot = float(np.sum((a_ord - np.mean(a_ord)) ** 2))
    if ss_tot > 1e-30:
        r2 = 1.0 - (ss_res / ss_tot)
    else:
        r2 = 1.0 if ss_res <= 1e-30 else 0.0
    rmse = float(np.sqrt(np.mean(residuos ** 2)))

    return {
        "slope": slope,
        "intercept": intercept,
        "eps_efetivo": float(slope / ell),
        "caminho_optico_cm": ell,
        "forcar_origem": bool(forcar_origem),
        "r2": float(r2),
        "rmse": rmse,
        "desvio_max_abs": float(np.max(np.abs(residuos))),
        "n_pontos": int(len(c_ord)),
        "c_ordenado": c_ord,
        "a_ordenado": a_ord,
        "a_fit_ordenado": a_fit,
        "residuos": residuos,
    }


def plotar_derivada_uvvis(
    series_deriv: Sequence[Mapping[str, Any]],
    cfg_plot: Mapping[str, Any],
    *,
    wl_min: Optional[float] = None,
    wl_max: Optional[float] = None,
    titulo: Optional[str] = None,
) -> Figure:
    """Plota as curvas de derivada espectral `dA/dλ` respeitando `cfg_plot` e presets."""
    if not series_deriv:
        raise ValueError("Nenhuma curva de derivada dA/dλ disponível para plotagem.")

    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.4))),
        dpi=150,
    )
    try:
        lw, _ms = estilo_serie_cfg(cfg_plot)
        ax.axhline(0.0, color="#555555", linestyle="--", linewidth=0.9, zorder=1)

        for idx, item in enumerate(series_deriv):
            cor = str(item.get("color") or cor_da_paleta(idx, cfg_plot))
            ax.plot(
                np.asarray(item["wl"], dtype=float),
                np.asarray(item["da_dl"], dtype=float),
                color=cor,
                linewidth=lw,
                label=str(item.get("label") or f"Espectro {idx + 1}"),
                zorder=3 + idx,
            )

        if wl_min is not None and wl_max is not None and float(wl_max) > float(wl_min):
            ax.set_xlim(float(wl_min), float(wl_max))

        aplicar_estilo_figura(
            fig,
            ax,
            cfg_plot,
            xlabel="Comprimento de Onda, λ (nm)",
            ylabel="Derivada Espectral, dA/dλ (nm⁻¹)",
            titulo=titulo,
            legenda_loc="best",
        )
        return fig
    except Exception:
        plt.close(fig)
        raise


def plotar_beer_lambert(
    res_bl: Mapping[str, Any],
    cfg_plot: Mapping[str, Any],
    *,
    unidade_conc: str = "u.a.",
    wl_ref_label: str = "λ_ref",
    titulo: Optional[str] = None,
) -> Figure:
    """Plota os pontos experimentais e a reta de Beer–Lambert respeitando `cfg_plot`."""
    c_ord = np.asarray(res_bl["c_ordenado"], dtype=float)
    a_ord = np.asarray(res_bl["a_ordenado"], dtype=float)
    a_fit = np.asarray(res_bl["a_fit_ordenado"], dtype=float)
    usar_virgula = bool(cfg_plot.get("usar_virgula", True))

    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.4)), float(cfg_plot.get("fig_h", 5.2))),
        dpi=150,
    )
    try:
        lw, ms = estilo_serie_cfg(cfg_plot)
        cor_pts = cor_da_paleta(0, cfg_plot)
        cor_fit = cor_da_paleta(1, cfg_plot)

        ax.plot(
            c_ord,
            a_ord,
            "o",
            color=cor_pts,
            markersize=max(4.5, ms * 1.1),
            label=f"Pontos Experimentais ({wl_ref_label})",
            zorder=4,
        )
        ax.plot(
            c_ord,
            a_fit,
            "--",
            color=cor_fit,
            linewidth=max(1.4, lw),
            label="Ajuste Linear Beer–Lambert",
            zorder=5,
        )

        unid_limpa = str(unidade_conc or "").strip()
        xlabel = f"Concentração / Série ({unid_limpa})" if unid_limpa else "Valor da Série"
        slope_v = float(res_bl["slope"])
        inter_v = float(res_bl["intercept"])
        eps_v = float(res_bl["eps_efetivo"])
        r2_v = float(res_bl["r2"])
        slope_txt = fmt_cientifico(slope_v, 2, None, usar_virgula) if np.isfinite(slope_v) else "—"
        if np.isfinite(inter_v):
            sinal_b = "+" if inter_v >= 0 else "-"
            inter_txt = f"{sinal_b} {fmt_num(abs(inter_v), 4, usar_virgula)}"
        else:
            inter_txt = "+ —"
        eps_txt = fmt_cientifico(eps_v, 2, None, usar_virgula) if np.isfinite(eps_v) else "—"
        r2_txt = fmt_num(r2_v, 4, usar_virgula) if np.isfinite(r2_v) else "—"
        txt_eq = (
            f"A = {slope_txt}·c {inter_txt}\n"
            f"ε_eff = {eps_txt}\n"
            f"R² = {r2_txt}"
        )
        ax.text(
            0.05,
            0.93,
            txt_eq,
            transform=ax.transAxes,
            fontsize=max(8, int(cfg_plot.get("font_labels", 12)) - 1),
            verticalalignment="top",
        )

        aplicar_estilo_figura(
            fig,
            ax,
            cfg_plot,
            xlabel=xlabel,
            ylabel="Absorbância, A (u.a.)",
            titulo=titulo,
            legenda_loc="lower right",
        )
        return fig
    except Exception:
        plt.close(fig)
        raise
