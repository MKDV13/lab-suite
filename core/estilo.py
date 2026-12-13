# -*- coding: utf-8 -*-
"""
core/estilo.py
Motor puro de estilo gráfico (padrão OriginPro), formatação numérica científica,
paletas de cores e construção de legendas em Matplotlib.

Zero dependências de Streamlit (`st.*`) para permitir uso direto em scripts,
notebooks, pipelines headless e em todos os núcleos `core/*_core.py`.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from core.presets_export import PALETAS_CORES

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

_RE_COR_HEX_SERIE = re.compile(r"^#[0-9a-fA-F]{6}$")
_RE_COR_HEX_CURTA = re.compile(r"^#[0-9a-fA-F]{3}$")

__all__ = [
    "MODOS_LEGENDA",
    "ROTULOS_MODOS_LEGENDA",
    "aplicar_estilo_figura",
    "aplicar_estilo_origin",
    "coletar_handles_labels_figura",
    "fmt_cientifico",
    "fmt_eng_zview",
    "fmt_num",
    "formatar_eixo_freq_bode",
    "gerar_figura_legenda_isolada",
    "legenda_origin",
    "normalizar_cor_hex",
    "normalizar_cor_hex_serie",
    "normalizar_modo_legenda",
    "nova_figura_origin",
    "podar_chaves_revisao_series",
    "resolver_paleta_series",
]


def normalizar_modo_legenda(valor: Any) -> str:
    """Normaliza `legend_mode`, retornando `'interna'` quando ausente ou inválido."""
    if isinstance(valor, str):
        norm = valor.strip().lower()
        if norm in MODOS_LEGENDA:
            return norm
    return "interna"


def normalizar_cor_hex_serie(cor: Any) -> Optional[str]:
    """Normaliza `#RRGGBB` para maiúsculas se válido; retorna `None` caso contrário."""
    if isinstance(cor, str):
        limpo = cor.strip()
        if _RE_COR_HEX_SERIE.fullmatch(limpo):
            return limpo.upper()
    return None


def normalizar_cor_hex(
    cor: Any,
    fallback: str = "#1f77b4",
    *,
    maiusculas: bool = False,
) -> str:
    """Garante uma string hexadecimal `#RRGGBB` válida (aceita `#RGB` ou `#RRGGBB`)."""
    def _conv(val: Any) -> Optional[str]:
        txt = str(val or "").strip()
        if _RE_COR_HEX_SERIE.fullmatch(txt):
            return txt.upper() if maiusculas else txt.lower()
        if _RE_COR_HEX_CURTA.fullmatch(txt):
            exp = "#" + "".join(c * 2 for c in txt[1:])
            return exp.upper() if maiusculas else exp.lower()
        return None

    res = _conv(cor)
    if res is not None:
        return res
    fb = _conv(fallback)
    if fb is not None:
        return fb
    return "#1F77B4" if maiusculas else "#1f77b4"


def resolver_paleta_series(
    cfg_plot: Optional[Mapping[str, Any]],
    paleta_padrao: Optional[Sequence[str]] = None,
) -> Tuple[str, ...]:
    """Resolve tupla de cores `#RRGGBB` válidas a partir de `paleta_padrao` ou `cfg_plot`."""
    if paleta_padrao:
        validas = tuple(
            c_norm
            for c_norm in (normalizar_cor_hex_serie(c) for c in paleta_padrao)
            if c_norm is not None
        )
        if validas:
            return validas
    if cfg_plot:
        pal_cfg = cfg_plot.get("palette")
        if isinstance(pal_cfg, (list, tuple)):
            validas = tuple(
                c_norm
                for c_norm in (normalizar_cor_hex_serie(c) for c in pal_cfg)
                if c_norm is not None
            )
            if validas:
                return validas
        pal_id = cfg_plot.get("palette_id")
        if isinstance(pal_id, str) and pal_id in PALETAS_CORES:
            return tuple(c.upper() for c in PALETAS_CORES[pal_id])
    return tuple(c.upper() for c in PALETAS_CORES["origin_classico"])


def podar_chaves_revisao_series(
    st_state: MutableMapping[str, Any],
    pref: str,
    rev_antiga: int,
) -> int:
    """Remove chaves de widgets da revisão anterior após reordenação ou reset."""
    pref_ser = f"{pref}_ser_"
    sufixo_rev = f"_{int(rev_antiga)}"
    removidas = 0
    for k in list(st_state.keys()):
        if isinstance(k, str) and k.startswith(pref_ser) and k.endswith(sufixo_rev):
            del st_state[k]
            removidas += 1
    return removidas


def para_float_seguro(val: Any) -> Optional[float]:
    """Converte valor numérico para float finito, rejeitando None, booleanos e inválidos."""
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


_para_float_seguro = para_float_seguro


def fmt_num(val: Optional[float], casas: int = 2, usar_virgula: bool = True) -> str:
    """Formata um número em ponto flutuante respeitando vírgula (ABNT) ou ponto decimal."""
    fval = para_float_seguro(val)
    if fval is None:
        return "—"
    if abs(fval) < 10 ** (-(casas + 4)):
        fval = 0.0
    s = f"{fval:.{casas}f}"
    return s.replace(".", ",") if usar_virgula else s


def fmt_cientifico(
    val: Optional[float],
    casas: int = 2,
    exp_fixo: Optional[int] = None,
    usar_virgula: bool = True,
) -> str:
    """Formata número em notação científica compatível com LaTeX/Matplotlib (ex: 1,12 × 10⁻⁵)."""
    fval = para_float_seguro(val)
    if fval is None:
        return "—"
    if fval == 0.0:
        return fmt_num(0.0, casas, usar_virgula)
    exp = int(exp_fixo) if exp_fixo is not None else int(math.floor(math.log10(abs(fval))))
    try:
        denom = 10.0 ** exp
        if denom == 0.0 or not math.isfinite(denom):
            raise OverflowError
        mantissa = fval / denom
        if not math.isfinite(mantissa):
            raise OverflowError
        m_str = fmt_num(mantissa, casas, usar_virgula)
    except (OverflowError, ZeroDivisionError):
        exp_auto = int(math.floor(math.log10(abs(fval))))
        s_sci = f"{fval:.{max(0, int(casas))}e}"
        m_parte, _, e_parte = s_sci.partition("e")
        if exp_fixo is None:
            exp = int(e_parte) if e_parte else exp_auto
            m_str = m_parte.replace(".", ",") if usar_virgula else m_parte
        else:
            delta = exp_auto - exp
            try:
                mantissa_fb = float(m_parte) * (10.0 ** delta)
                if not math.isfinite(mantissa_fb):
                    return "—"
                m_str = fmt_num(mantissa_fb, casas, usar_virgula)
            except (OverflowError, ValueError):
                return "—"
    return f"{m_str} × 10$^{{{exp}}}$"


def fmt_eng_zview(val: Optional[float]) -> str:
    """Formata número em notação científica enxuta pronta para colar no ZView 2.9c (sempre ponto)."""
    fval = para_float_seguro(val)
    if fval is None or fval == 0.0:
        return "0"
    if 0.01 <= abs(fval) < 10000.0:
        return f"{fval:.5g}"
    return f"{fval:.4e}"


def formatador_linear_origin(usar_virgula: bool, axis: Optional[Any] = None):
    """Evita artefatos numéricos ('-0' ou ruído ~1e-12 do alcance do eixo) aplicando separador decimal."""
    def _fmt(x, pos):
        fx = para_float_seguro(x)
        if fx is None:
            return ""
        if axis is not None:
            try:
                vmin, vmax = axis.get_view_interval()
                span = max(abs(float(vmax) - float(vmin)), abs(float(vmin)), abs(float(vmax)))
                if math.isfinite(span) and span > 0.0 and abs(fx) <= 1e-12 * span:
                    fx = 0.0
            except Exception:
                pass
        if fx == 0.0:
            fx = 0.0
        s = f"{fx:g}"
        if s == "-0":
            s = "0"
        return s.replace(".", ",") if usar_virgula else s

    return ticker.FuncFormatter(_fmt)


_formatador_linear_origin = formatador_linear_origin


def aplicar_estilo_origin(
    ax: Axes,
    cfg: dict,
    log_x: bool = False,
    log_y: bool = False,
    top_spine: bool = True,
    right_spine: bool = True,
) -> None:
    """Aplica o padrão visual clássico do OriginPro em um eixo Matplotlib."""
    font_family = str(cfg.get("font_family", "sans-serif") or "sans-serif")
    plt.rcParams["font.family"] = font_family
    plt.rcParams["mathtext.fontset"] = "dejavusans" if font_family == "sans-serif" else "stix"
    ax.xaxis.label.set_fontfamily(font_family)
    ax.yaxis.label.set_fontfamily(font_family)
    ax.title.set_fontfamily(font_family)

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
        ax.xaxis.set_major_formatter(formatador_linear_origin(usar_virgula, ax.xaxis))
    if not log_y:
        ax.yaxis.set_major_formatter(formatador_linear_origin(usar_virgula, ax.yaxis))


def formatar_eixo_freq_bode(
    ax: Axes,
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


def mesma_posicao_eixo(ax_a: Axes, ax_b: Axes) -> bool:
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


_mesma_posicao_eixo = mesma_posicao_eixo


def coletar_handles_labels_figura(fig_ou_ax: Any) -> Tuple[List[Any], List[str]]:
    """
    Coleta `(handles, labels)` válidos de uma `Figure` ou `Axes` (incluindo irmãos `twinx`),
    ignorando rótulos vazios/iniciados por `_` e deduplicando entradas idênticas na ordem original.
    """
    if isinstance(fig_ou_ax, plt.Axes):
        fig_pai = getattr(fig_ou_ax, "figure", None)
        if fig_pai is not None and hasattr(fig_pai, "axes"):
            eixos = [ax for ax in fig_pai.axes if mesma_posicao_eixo(fig_ou_ax, ax)]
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


def nova_figura_origin(
    cfg_plot: dict,
    xlabel: str = "",
    ylabel: str = "",
    *,
    log_x: bool = False,
    log_y: bool = False,
    dpi: int = 150,
    labelpad: int = 6,
    _estilo_fn: Optional[Any] = None,
) -> Tuple[Figure, Axes]:
    """
    Cria `(fig, ax)` com as dimensões configuradas, rótulos nas fontes escolhidas e o estilo Origin
    aplicado por `aplicar_estilo_origin`.
    """
    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.5))),
        dpi=dpi,
    )
    try:
        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        (_estilo_fn or aplicar_estilo_origin)(ax, cfg_plot, log_x=log_x, log_y=log_y)
        fonte = int(cfg_plot.get("font_labels", 12))
        font_family = str(cfg_plot.get("font_family", "sans-serif") or "sans-serif")
        ax.set_xlabel(xlabel, fontsize=fonte, labelpad=labelpad, fontfamily=font_family)
        ax.set_ylabel(ylabel, fontsize=fonte, labelpad=labelpad, fontfamily=font_family)
        return fig, ax
    except Exception:
        plt.close(fig)
        raise


def detectar_eixo_twinx(ax: Axes) -> Optional[Axes]:
    """Retorna o eixo irmão `twinx` (eixo Y à direita na mesma posição) se existir."""
    fig = getattr(ax, "figure", None)
    if fig is None or not hasattr(fig, "axes"):
        return None
    try:
        shared_x = set(ax.get_shared_x_axes().get_siblings(ax))
    except Exception:
        shared_x = set()
    try:
        pos_ax = ax.get_position().bounds
    except Exception:
        pos_ax = None

    for outro in fig.axes:
        if outro is ax:
            continue
        if outro.yaxis.get_label_position() != "right":
            continue
        mesma_pos = False
        try:
            ss_a, ss_b = ax.get_subplotspec(), outro.get_subplotspec()
            if ss_a is not None and ss_b is not None:
                mesma_pos = bool(ss_a == ss_b)
        except Exception:
            pass
        if not mesma_pos and pos_ax is not None:
            try:
                pos_b = outro.get_position().bounds
                mesma_pos = all(abs(x - y) < 1e-3 for x, y in zip(pos_ax, pos_b))
            except Exception:
                mesma_pos = False
        if mesma_pos or (outro in shared_x and pos_ax is not None):
            return outro
    return None


_detectar_eixo_twinx = detectar_eixo_twinx


def legenda_origin(ax: Axes, cfg_plot: dict, loc: str = "best", **kwargs: Any) -> Any:
    """
    Legenda no padrão Origin (moldura preta fina, sem cantos arredondados).
    Respeita `cfg_plot.get("legend_mode", "interna")`:
      - `"interna"`: comportamento padrão interno ao eixo
      - `"fora_direita"`, `"fora_acima"`, `"fora_abaixo"`: posiciona fora sem comprimir o gráfico
      - `"ocultar"`: oculta a legenda no eixo (preservando entradas para legenda isolada)
    Retorna None se não há rótulos ou quando ocultada.
    """
    cfg_ef = cfg_plot or {}
    params_in = dict(kwargs)
    if "handles" in params_in and params_in["handles"] is not None:
        raw_h = list(params_in["handles"])
        if "labels" in params_in and params_in["labels"] is not None:
            raw_l = [str(x) for x in params_in["labels"]]
        else:
            raw_l = [str(getattr(h, "get_label", lambda: "")() or "") for h in raw_h]
        ax._lab_suite_legend_entries = (raw_h, raw_l)
    else:
        raw_h, raw_l = ax.get_legend_handles_labels()

    if not raw_h:
        return None

    modo = normalizar_modo_legenda(cfg_ef.get("legend_mode"))
    fig = getattr(ax, "figure", None)

    if modo == "ocultar":
        leg_ant = ax.get_legend()
        if leg_ant is not None:
            leg_ant.remove()
        if fig is not None and hasattr(fig, "_lab_suite_base_figsize"):
            exp_map = getattr(fig, "_lab_suite_legend_expansions", {})
            if isinstance(exp_map, dict) and id(ax) in exp_map:
                exp_map[id(ax)] = (0.0, 0.0)
                base_w, base_h = fig._lab_suite_base_figsize
                total_ew = max((v[0] for v in exp_map.values()), default=0.0)
                total_eh = max((v[1] for v in exp_map.values()), default=0.0)
                fig.set_size_inches(base_w + total_ew, base_h + total_eh, forward=True)
        return None

    params: Dict[str, Any] = dict(
        loc=loc,
        frameon=True,
        fancybox=False,
        edgecolor="black",
        fontsize=int(cfg_ef.get("font_legend", 10)),
    )
    params.update(params_in)

    if modo == "interna":
        leg = ax.legend(**params)
        leg.get_frame().set_linewidth(0.9)
        return leg

    labels_vis = [
        str(l).strip() for l in raw_l if str(l or "").strip() and not str(l).strip().startswith("_")
    ] or [str(l) for l in raw_l]
    n_itens = max(1, len(labels_vis))
    max_chars = max((len(lbl) for lbl in labels_vis), default=8)
    font_leg = max(6, int(params.get("fontsize", 10)))
    item_w_in = max(1.15, min(4.2, 0.72 + max_chars * font_leg * 0.0085))
    row_h_in = max(0.24, font_leg * 0.030)

    if fig is not None:
        if not hasattr(fig, "_lab_suite_base_figsize"):
            sz = fig.get_size_inches()
            fig._lab_suite_base_figsize = (float(sz[0]), float(sz[1]))
        base_w, base_h = fig._lab_suite_base_figsize
        exp_map = getattr(fig, "_lab_suite_legend_expansions", None)
        if not isinstance(exp_map, dict):
            exp_map = {}
            fig._lab_suite_legend_expansions = exp_map
    else:
        base_w, base_h = float(cfg_ef.get("fig_w", 7.8)), float(cfg_ef.get("fig_h", 5.5))
        exp_map = {}

    extra_w = 0.0
    extra_h = 0.0

    if modo == "fora_direita":
        ncol_eff = max(1, int(params.get("ncol", 1) or 1))
        ax_twin = detectar_eixo_twinx(ax)
        dx_twinx = 0.0
        if ax_twin is not None:
            dx_twinx = 0.14 if bool(ax_twin.get_ylabel().strip()) else 0.09
        extra_w = max(1.6, min(5.5, ncol_eff * item_w_in + (0.95 if ax_twin is not None else 0.45)))
        params["loc"] = "upper left"
        params["bbox_to_anchor"] = (1.02 + dx_twinx, 1.0)
        params.setdefault("borderaxespad", 0.0)
    elif modo == "fora_acima":
        if "ncol" not in params:
            ncol_auto = max(1, min(4, n_itens, int(max(1.0, (base_w - 0.6) // max(item_w_in, 1.0)))))
            params["ncol"] = ncol_auto
        else:
            ncol_auto = max(1, int(params["ncol"]))
        n_rows = math.ceil(n_itens / ncol_auto)
        tem_titulo = bool((ax.get_title() or "").strip())
        extra_h = max(0.55, min(3.5, n_rows * row_h_in + (0.65 if tem_titulo else 0.35)))
        params["loc"] = "lower center"
        params["bbox_to_anchor"] = (0.5, 1.13 if tem_titulo else 1.04)
        params.setdefault("borderaxespad", 0.0)
    elif modo == "fora_abaixo":
        if "ncol" not in params:
            ncol_auto = max(1, min(4, n_itens, int(max(1.0, (base_w - 0.6) // max(item_w_in, 1.0)))))
            params["ncol"] = ncol_auto
        else:
            ncol_auto = max(1, int(params["ncol"]))
        n_rows = math.ceil(n_itens / ncol_auto)
        tem_xlabel = bool((ax.get_xlabel() or "").strip())
        gap_in = 0.52 if tem_xlabel else 0.28
        extra_h = max(0.55, min(3.5, n_rows * row_h_in + gap_in + 0.2))
        params["loc"] = "upper center"
        params["bbox_to_anchor"] = (0.5, -(gap_in / max(base_h, 2.5)))
        params.setdefault("borderaxespad", 0.0)

    if fig is not None:
        exp_map[id(ax)] = (extra_w, extra_h)
        total_ew = max((v[0] for v in exp_map.values()), default=0.0)
        total_eh = max((v[1] for v in exp_map.values()), default=0.0)
        fig.set_size_inches(base_w + total_ew, base_h + total_eh, forward=True)

    leg = ax.legend(**params)
    leg.get_frame().set_linewidth(0.9)
    return leg


def aplicar_estilo_figura(
    fig: Figure,
    ax: Axes,
    cfg_plot: Mapping[str, Any],
    *,
    xlabel: str = "",
    ylabel: str = "",
    titulo: Optional[str] = None,
    log_x: bool = False,
    log_y: bool = False,
    legenda_loc: Optional[str] = "best",
    labelpad: int = 6,
) -> Tuple[Figure, Axes]:
    """Atalho único para aplicar estilo OriginPro, rótulos, título opcional e legenda."""
    font_labels = int(cfg_plot.get("font_labels", 12))
    font_family = str(cfg_plot.get("font_family", "sans-serif") or "sans-serif")
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    aplicar_estilo_origin(ax, dict(cfg_plot), log_x=log_x, log_y=log_y)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=font_labels, labelpad=labelpad, fontfamily=font_family)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=font_labels, labelpad=labelpad, fontfamily=font_family)
    if titulo and str(titulo).strip():
        ax.set_title(str(titulo).strip(), fontsize=font_labels, pad=8, fontfamily=font_family)
    if legenda_loc:
        legenda_origin(ax, dict(cfg_plot), loc=legenda_loc)
    fig.tight_layout()
    return fig, ax
