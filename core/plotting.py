# -*- coding: utf-8 -*-
"""
core/plotting.py
Utilitários gráficos padronizados no estilo OriginPro (eixos, ticks internos,
formatação numérica ABNT/Internacional e exportação vetorial/alta resolução).
"""

import io
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.figure import Figure
import streamlit as st

MODOS_LEGENDA: Tuple[str, ...] = (
    "interna",
    "fora_direita",
    "fora_acima",
    "fora_abaixo",
    "ocultar",
)

ROTULOS_MODOS_LEGENDA: Dict[str, str] = {
    "interna": "Interna (padrão)",
    "fora_direita": "Externa à direita",
    "fora_acima": "Externa acima",
    "fora_abaixo": "Externa abaixo",
    "ocultar": "Ocultar legenda (ideal para legenda separada)",
}


def normalizar_modo_legenda(valor: Any) -> str:
    """Normaliza `legend_mode`, retornando `'interna'` quando ausente ou inválido."""
    if isinstance(valor, str):
        norm = valor.strip().lower()
        if norm in MODOS_LEGENDA:
            return norm
    return "interna"


def fmt_num(val: Optional[float], casas: int = 2, usar_virgula: bool = True) -> str:
    """Formata um número em ponto flutuante respeitando vírgula (ABNT) ou ponto decimal."""
    if val is None or not np.isfinite(val):
        return "—"
    if abs(val) < 10 ** (-(casas + 4)):
        val = 0.0
    s = f"{val:.{casas}f}"
    return s.replace(".", ",") if usar_virgula else s


def fmt_cientifico(
    val: Optional[float],
    casas: int = 2,
    exp_fixo: Optional[int] = None,
    usar_virgula: bool = True,
) -> str:
    """Formata número em notação científica compatível com LaTeX/Matplotlib (ex: 1,12 × 10⁻⁵)."""
    if val is None or not np.isfinite(val):
        return "—"
    if val == 0.0:
        return fmt_num(0.0, casas, usar_virgula)
    exp = exp_fixo if exp_fixo is not None else int(np.floor(np.log10(abs(val))))
    mantissa = val / (10.0 ** exp)
    m_str = fmt_num(mantissa, casas, usar_virgula)
    return f"{m_str} × 10$^{{{exp}}}$"


def fmt_eng_zview(val: Optional[float]) -> str:
    """Formata número em notação científica enxuta pronta para colar no ZView 2.9c (sempre ponto)."""
    if val is None or not np.isfinite(val):
        return "0"
    if val == 0.0:
        return "0"
    if 0.01 <= abs(val) < 10000.0:
        return f"{val:.5g}"
    return f"{val:.4e}"


def _formatador_linear_origin(usar_virgula: bool):
    """Evita artefatos como '-0' ou '1e-16' nos ticks lineares e aplica separador decimal."""
    def _fmt(x, pos):
        if abs(x) < 1e-12:
            x = 0.0
        s = f"{x:g}"
        if s == "-0":
            s = "0"
        return s.replace(".", ",") if usar_virgula else s

    return ticker.FuncFormatter(_fmt)


def aplicar_estilo_origin(
    ax: plt.Axes,
    cfg: dict,
    log_x: bool = False,
    log_y: bool = False,
    top_spine: bool = True,
    right_spine: bool = True,
) -> None:
    """Aplica o padrão visual clássico do OriginPro em um eixo Matplotlib."""
    plt.rcParams["font.family"] = cfg.get("font_family", "sans-serif")
    plt.rcParams["mathtext.fontset"] = "dejavusans" if cfg.get("font_family") == "sans-serif" else "stix"

    spine_lw = float(cfg.get("spine_lw", 1.1))
    tick_dir = cfg.get("tick_dir", "in")
    ticks_tr = bool(cfg.get("ticks_top_right", True))
    font_ticks = int(cfg.get("font_ticks", 10))
    usar_virgula = bool(cfg.get("usar_virgula", True))

    ax.tick_params(
        which="both",
        direction=tick_dir,
        top=ticks_tr and top_spine,
        right=ticks_tr and right_spine,
        labelsize=font_ticks,
        colors="black",
    )
    ax.tick_params(which="major", length=6.0, width=spine_lw)
    ax.tick_params(which="minor", length=3.2, width=max(0.7, spine_lw * 0.8))

    if cfg.get("minor_ticks", True):
        if not log_x:
            ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(2))
        if not log_y:
            ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))

    for name, spine in ax.spines.items():
        spine.set_linewidth(spine_lw)
        spine.set_color("black")
        if name == "top" and not top_spine:
            spine.set_visible(False)
        if name == "right" and not right_spine:
            spine.set_visible(False)

    grid_style = cfg.get("grid_style", "Desativada (Padrão Origin)")
    if grid_style == "Tracejada suave":
        ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.45, color="#888888")
    elif grid_style == "Sólida fina":
        ax.grid(True, which="major", linestyle="-", linewidth=0.5, alpha=0.30, color="#999999")
    else:
        ax.grid(False)

    if not log_x:
        ax.xaxis.set_major_formatter(_formatador_linear_origin(usar_virgula))
    if not log_y:
        ax.yaxis.set_major_formatter(_formatador_linear_origin(usar_virgula))


def formatar_eixo_freq_bode(
    ax: plt.Axes,
    usar_virgula: bool = True,
    notacao_potencia: bool = False,
) -> None:
    """Formata o eixo logarítmico de frequência para Diagramas de Bode."""
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=14))
    ax.xaxis.set_minor_locator(
        ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=120)
    )

    if not notacao_potencia:
        def _fmt_freq(val, pos):
            if val <= 0:
                return ""
            exp = np.log10(val)
            if abs(exp - round(exp)) > 1e-6:
                return ""
            if val >= 1.0:
                return f"{int(round(val))}"
            s = f"{val:g}"
            return s.replace(".", ",") if usar_virgula else s

        ax.xaxis.set_major_formatter(ticker.FuncFormatter(_fmt_freq))
    else:
        ax.xaxis.set_major_formatter(ticker.LogFormatterMathtext(base=10.0))


def _mesma_posicao_eixo(ax_a: plt.Axes, ax_b: plt.Axes) -> bool:
    """Retorna True se `ax_a` e `ax_b` ocupam o mesmo retângulo/subplot (ex.: eixos twinx/twiny)."""
    if ax_a is ax_b:
        return True
    try:
        ss_a = ax_a.get_subplotspec()
        ss_b = ax_b.get_subplotspec()
        if ss_a is not None and ss_b is not None:
            return bool(ss_a == ss_b)
    except Exception:
        pass
    try:
        b_a = ax_a.get_position().bounds
        b_b = ax_b.get_position().bounds
        return all(abs(x - y) < 1e-3 for x, y in zip(b_a, b_b))
    except Exception:
        return False


def coletar_handles_labels_figura(fig_ou_ax: Any) -> Tuple[List[Any], List[str]]:
    """
    Coleta `(handles, labels)` válidos de uma `Figure` ou `Axes` (incluindo irmãos `twinx`),
    ignorando rótulos vazios/iniciados por `_` e deduplicando entradas idênticas na ordem original.
    """
    if isinstance(fig_ou_ax, plt.Axes):
        fig_pai = getattr(fig_ou_ax, "figure", None)
        if fig_pai is not None and hasattr(fig_pai, "axes"):
            eixos = [ax for ax in fig_pai.axes if _mesma_posicao_eixo(fig_ou_ax, ax)]
            if fig_ou_ax not in eixos:
                eixos.insert(0, fig_ou_ax)
        else:
            eixos = [fig_ou_ax]
    elif isinstance(fig_ou_ax, Figure) or hasattr(fig_ou_ax, "axes"):
        eixos = list(getattr(fig_ou_ax, "axes", []))
    else:
        return [], []

    handles_out: List[Any] = []
    labels_out: List[str] = []
    vistos: set[str] = set()

    for ax_item in eixos:
        extra = getattr(ax_item, "_lab_suite_legend_entries", None)
        if isinstance(extra, tuple) and len(extra) == 2 and extra[0]:
            h_ax, l_ax = list(extra[0]), list(extra[1])
        else:
            h_ax, l_ax = ax_item.get_legend_handles_labels()
            if not h_ax:
                leg_exist = ax_item.get_legend()
                if leg_exist is not None:
                    h_leg = getattr(leg_exist, "legend_handles", None)
                    if h_leg is None:
                        h_leg = getattr(leg_exist, "legendHandles", [])
                    t_leg = [t.get_text() for t in leg_exist.get_texts()]
                    h_ax, l_ax = list(h_leg), list(t_leg)

        for handle, label in zip(h_ax, l_ax):
            lbl_s = str(label or "").strip()
            if not lbl_s or lbl_s.startswith("_") or lbl_s in vistos:
                continue
            vistos.add(lbl_s)
            handles_out.append(handle)
            labels_out.append(lbl_s)

    return handles_out, labels_out


def gerar_figura_legenda_isolada(
    fig_ou_ax: Any,
    cfg_plot: Optional[Mapping[str, Any]] = None,
    *,
    ncol: int = 1,
) -> Optional[Figure]:
    """
    Gera uma figura limpa contendo apenas a legenda de `fig_ou_ax` no padrão Origin.
    Retorna `None` quando não houver séries com rótulos válidos.
    """
    handles, labels = coletar_handles_labels_figura(fig_ou_ax)
    if not handles or not labels:
        return None

    cfg = dict(cfg_plot or {})
    font_family = str(cfg.get("font_family", "sans-serif") or "sans-serif")
    plt.rcParams["font.family"] = font_family
    plt.rcParams["mathtext.fontset"] = "dejavusans" if font_family == "sans-serif" else "stix"

    font_legend = max(6, int(cfg.get("font_legend", 10)))
    spine_lw = max(0.5, float(cfg.get("spine_lw", 1.1)))
    ncol_eff = max(1, min(int(ncol or 1), len(labels)))
    n_rows = math.ceil(len(labels) / ncol_eff)
    max_chars = max((len(lbl) for lbl in labels), default=8)

    w_col = max(1.6, min(6.2, 0.95 + max_chars * font_legend * 0.0085))
    w_in = max(2.2, min(16.0, ncol_eff * w_col + 0.45))
    h_in = max(0.75, min(14.0, n_rows * max(0.28, font_legend * 0.032) + 0.45))

    fig_leg, ax_leg = plt.subplots(figsize=(w_in, h_in), dpi=150)
    try:
        fig_leg.patch.set_facecolor("white")
        ax_leg.set_facecolor("white")
        ax_leg.axis("off")

        leg = ax_leg.legend(
            handles,
            labels,
            loc="center",
            ncol=ncol_eff,
            frameon=True,
            fancybox=False,
            edgecolor="black",
            facecolor="white",
            fontsize=font_legend,
        )
        leg.get_frame().set_linewidth(max(0.6, spine_lw * 0.85))
        fig_leg.tight_layout(pad=0.25)
        return fig_leg
    except Exception:
        plt.close(fig_leg)
        raise


def botao_download_figura(
    fig: plt.Figure,
    nome_base: str,
    cfg: dict,
    key_suffix: str,
) -> None:
    """Renderiza botão de exportação da figura (e da legenda isolada quando houver rótulos)."""
    cfg_ef = dict(cfg or {})
    fmt = str(cfg_ef.get("export_fmt", "PNG")).strip().lower()
    if fmt not in ("png", "pdf", "svg", "tiff"):
        fmt = "png"
    dpi = int(cfg_ef.get("export_dpi", 300))
    transp = bool(cfg_ef.get("transparent_bg", False))

    mime_map = {
        "png": "image/png",
        "pdf": "application/pdf",
        "svg": "image/svg+xml",
        "tiff": "image/tiff",
    }
    buf = io.BytesIO()
    fig.savefig(
        buf,
        format=fmt,
        dpi=dpi,
        bbox_inches="tight",
        transparent=transp,
    )
    nome_limpo = re.sub(r"[^\w\-]+", "_", nome_base).strip("_") or "grafico"

    fig_leg = gerar_figura_legenda_isolada(fig, cfg_ef)
    if fig_leg is None:
        st.download_button(
            label=f"📥 Baixar Figura ({fmt.upper()} • {dpi} DPI)",
            data=buf.getvalue(),
            file_name=f"{nome_limpo}.{fmt}",
            mime=mime_map.get(fmt, "image/png"),
            key=f"dl_fig_{key_suffix}_{nome_limpo}",
            use_container_width=True,
        )
        return

    try:
        buf_leg = io.BytesIO()
        fig_leg.savefig(
            buf_leg,
            format=fmt,
            dpi=dpi,
            bbox_inches="tight",
            transparent=transp,
        )
        bytes_leg = buf_leg.getvalue()
    finally:
        plt.close(fig_leg)

    modo_leg = normalizar_modo_legenda(cfg_ef.get("legend_mode"))
    proporcao = [1.6, 1.0] if modo_leg == "ocultar" else [2.2, 1.0]
    try:
        c_fig, c_leg = st.columns(proporcao)
    except Exception:
        c_fig = c_leg = st

    c_fig.download_button(
        label=f"📥 Baixar Figura ({fmt.upper()} • {dpi} DPI)",
        data=buf.getvalue(),
        file_name=f"{nome_limpo}.{fmt}",
        mime=mime_map.get(fmt, "image/png"),
        key=f"dl_fig_{key_suffix}_{nome_limpo}",
        use_container_width=True,
    )
    c_leg.download_button(
        label=f"🏷️ Legenda ({fmt.upper()})",
        data=bytes_leg,
        file_name=f"{nome_limpo}_legenda.{fmt}",
        mime=mime_map.get(fmt, "image/png"),
        key=f"dl_leg_{key_suffix}_{nome_limpo}",
        use_container_width=True,
        help="Exporta apenas a legenda isolada com o mesmo formato e DPI da figura.",
    )


def botao_download_csv(
    df: pd.DataFrame,
    nome_base: str,
    cfg: dict,
    key_suffix: str,
    label: str = "📊 Baixar Tabela Consolidada (.CSV)",
) -> None:
    """Exporta DataFrame respeitando padrão CSV Internacional (, / .) ou Excel Brasil (; / , com UTF-8 BOM)."""
    csv_br = bool(cfg.get("csv_br", False))
    sep = ";" if csv_br else ","
    dec = "," if csv_br else "."
    enc = "utf-8-sig" if csv_br else "utf-8"

    conteudo = df.to_csv(index=False, sep=sep, decimal=dec).encode(enc)
    nome_limpo = re.sub(r"[^\w\-]+", "_", nome_base).strip("_") or "dados"
    st.download_button(
        label=label,
        data=conteudo,
        file_name=f"{nome_limpo}.csv",
        mime="text/csv",
        key=f"dl_csv_{key_suffix}_{nome_limpo}",
        use_container_width=True,
    )
