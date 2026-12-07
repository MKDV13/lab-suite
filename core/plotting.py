# -*- coding: utf-8 -*-
"""
core/plotting.py
Utilitários gráficos padronizados no estilo OriginPro (eixos, ticks internos,
formatação numérica ABNT/Internacional e exportação vetorial/alta resolução).
"""

import io
import math
import re
import struct
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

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


def _para_float_seguro(val: Any) -> Optional[float]:
    """Converte valor numérico para float finito, rejeitando None, booleanos e inválidos."""
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def fmt_num(val: Optional[float], casas: int = 2, usar_virgula: bool = True) -> str:
    """Formata um número em ponto flutuante respeitando vírgula (ABNT) ou ponto decimal."""
    fval = _para_float_seguro(val)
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
    fval = _para_float_seguro(val)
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
    fval = _para_float_seguro(val)
    if fval is None or fval == 0.0:
        return "0"
    if 0.01 <= abs(fval) < 10000.0:
        return f"{fval:.5g}"
    return f"{fval:.4e}"


def _formatador_linear_origin(usar_virgula: bool, axis: Optional[Any] = None):
    """Evita artefatos numéricos ('-0' ou ruído ~1e-12 do alcance do eixo) aplicando separador decimal."""
    def _fmt(x, pos):
        fx = _para_float_seguro(x)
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


def aplicar_estilo_origin(
    ax: plt.Axes,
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
        ax.xaxis.set_major_formatter(_formatador_linear_origin(usar_virgula, ax.xaxis))
    if not log_y:
        ax.yaxis.set_major_formatter(_formatador_linear_origin(usar_virgula, ax.yaxis))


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
    *,
    permitir_painel: bool = True,
) -> None:
    """Renderiza botão de exportação da figura (além de legenda isolada e envio para o Painel)."""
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
        if permitir_painel:
            try:
                cols = st.columns([3.0, 1.1])
                if isinstance(cols, (list, tuple)) and len(cols) == 2:
                    c_fig, c_pnl = cols
                else:
                    c_fig = c_pnl = st
            except Exception:
                c_fig = c_pnl = st
        else:
            c_fig = st
            c_pnl = None

        c_fig.download_button(
            label=f"📥 Baixar Figura ({fmt.upper()} • {dpi} DPI)",
            data=buf.getvalue(),
            file_name=f"{nome_limpo}.{fmt}",
            mime=mime_map.get(fmt, "image/png"),
            key=f"dl_fig_{key_suffix}_{nome_limpo}",
            use_container_width=True,
        )
        if permitir_painel and c_pnl is not None:
            _render_botao_adicionar_painel(c_pnl, fig, nome_base, f"{key_suffix}_{nome_limpo}")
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
    if permitir_painel:
        proporcao = [1.5, 1.0, 0.9] if modo_leg == "ocultar" else [2.0, 1.0, 0.9]
        try:
            cols = st.columns(proporcao)
            if isinstance(cols, (list, tuple)) and len(cols) == 3:
                c_fig, c_leg, c_pnl = cols
            else:
                c_fig = c_leg = c_pnl = st
        except Exception:
            c_fig = c_leg = c_pnl = st
    else:
        proporcao = [1.6, 1.0] if modo_leg == "ocultar" else [2.2, 1.0]
        try:
            cols = st.columns(proporcao)
            if isinstance(cols, (list, tuple)) and len(cols) == 2:
                c_fig, c_leg = cols
            else:
                c_fig = c_leg = st
        except Exception:
            c_fig = c_leg = st
        c_pnl = None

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
    if permitir_painel and c_pnl is not None:
        _render_botao_adicionar_painel(c_pnl, fig, nome_base, f"{key_suffix}_{nome_limpo}")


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


# ==============================================================================
# GALERIA DE FIGURAS DA SESSÃO PARA MONTAGEM DE PAINÉIS (a), (b), (c), (d)
# ==============================================================================
CHAVE_GALERIA_PAINEL = "suite_painel_figuras"
MAX_FIGURAS_PAINEL = 16
THUMB_LARGURA_MAX_PAINEL = 200
_CHAVE_CONTADOR_PAINEL = "_suite_painel_seq"


def _estado_painel(estado: Optional[MutableMapping[str, Any]] = None) -> MutableMapping[str, Any]:
    return st.session_state if estado is None else estado


def _dimensoes_imagem_bytes(img_bytes: bytes) -> Tuple[int, int]:
    """Lê dimensões `(largura_px, altura_px)` de bytes PNG/JPG validando integridade básica."""
    if not isinstance(img_bytes, (bytes, bytearray)) or not img_bytes:
        raise ValueError("Conteúdo de imagem vazio.")
    raw = bytes(img_bytes)
    if raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) >= 24 and raw[12:16] == b"IHDR":
        largura, altura = struct.unpack(">II", raw[16:24])
        if largura > 0 and altura > 0:
            return int(largura), int(altura)

    try:
        from PIL import Image  # noqa: PLC0415

        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            largura, altura = img.size
            if largura <= 0 or altura <= 0:
                raise ValueError("Dimensões de imagem inválidas.")
            return int(largura), int(altura)
    except Exception as exc:
        raise ValueError(f"Imagem inválida ou corrompida: {exc}") from exc


def _normalizar_para_png_bytes(img_bytes: bytes) -> Tuple[bytes, int, int]:
    """Valida integridade real da imagem e converte para PNG RGB com fundo branco explícito."""
    if not isinstance(img_bytes, (bytes, bytearray)) or not img_bytes:
        raise ValueError("Conteúdo de imagem vazio.")
    raw = bytes(img_bytes)

    try:
        from PIL import Image  # noqa: PLC0415

        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            largura, altura = int(img.width), int(img.height)
            if largura <= 0 or altura <= 0:
                raise ValueError("Dimensões de imagem inválidas.")
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                fundo = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                comp = Image.alpha_composite(fundo, rgba).convert("RGB")
            elif img.format == "PNG" and img.mode == "RGB":
                return raw, largura, altura
            else:
                comp = img.convert("RGB")
            buf = io.BytesIO()
            comp.save(buf, format="PNG")
            png_bytes = buf.getvalue()
            return png_bytes, int(comp.width), int(comp.height)
    except Exception as exc:
        raise ValueError(f"Não foi possível decodificar a imagem enviada: {exc}") from exc


def figura_para_png_painel(fig: Figure, *, dpi: int = 300) -> Tuple[bytes, int, int]:
    """Renderiza uma `Figure` Matplotlib em PNG de alta resolução com fundo branco explícito."""
    if fig is None or not hasattr(fig, "savefig"):
        raise ValueError("Figura Matplotlib inválida para captura no painel.")
    dpi_eff = max(72, int(dpi))
    facecolor_ant = fig.patch.get_facecolor()
    try:
        fig.patch.set_facecolor("white")
        buf = io.BytesIO()
        fig.savefig(
            buf,
            format="png",
            dpi=dpi_eff,
            bbox_inches="tight",
            transparent=False,
            facecolor="white",
        )
        png_bytes = buf.getvalue()
    finally:
        fig.patch.set_facecolor(facecolor_ant)

    largura, altura = _dimensoes_imagem_bytes(png_bytes)
    return png_bytes, largura, altura


def _gerar_thumbnail_png(
    png_bytes: bytes,
    largura_max: int = THUMB_LARGURA_MAX_PAINEL,
) -> bytes:
    """Gera miniatura PNG leve (RGB, fundo branco) mantendo a proporção para exibição na lista."""
    try:
        from PIL import Image  # noqa: PLC0415

        lim_w = max(32, int(largura_max))
        with Image.open(io.BytesIO(png_bytes)) as img:
            img.load()
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                fundo = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                comp = Image.alpha_composite(fundo, rgba).convert("RGB")
            else:
                comp = img.convert("RGB")

            if comp.width > lim_w:
                nova_h = max(1, int(round(comp.height * (lim_w / float(comp.width)))))
                filtro = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.LANCZOS)
                comp = comp.resize((lim_w, nova_h), filtro)

            buf = io.BytesIO()
            comp.save(buf, format="PNG", optimize=True)
            return buf.getvalue()
    except Exception:
        return png_bytes


def listar_figuras_painel(
    estado: Optional[MutableMapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Retorna cópia da lista de figuras capturadas na galeria da sessão."""
    alvo = _estado_painel(estado)
    lista = alvo.get(CHAVE_GALERIA_PAINEL)
    if not isinstance(lista, list):
        return []
    return [dict(item) for item in lista if isinstance(item, Mapping)]


def adicionar_figura_painel(
    fig_ou_bytes: Union[Figure, bytes, bytearray],
    titulo: str = "",
    *,
    dpi: int = 300,
    limite: int = MAX_FIGURAS_PAINEL,
    estado: Optional[MutableMapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Adiciona uma figura (`Figure` ou bytes PNG/JPG) à galeria da sessão respeitando o limite."""
    if isinstance(fig_ou_bytes, (bytes, bytearray)):
        png_bytes, largura_px, altura_px = _normalizar_para_png_bytes(bytes(fig_ou_bytes))
    else:
        png_bytes, largura_px, altura_px = figura_para_png_painel(fig_ou_bytes, dpi=dpi)

    thumb_bytes = _gerar_thumbnail_png(png_bytes, largura_max=THUMB_LARGURA_MAX_PAINEL)

    alvo = _estado_painel(estado)
    seq = int(alvo.get(_CHAVE_CONTADOR_PAINEL, 0)) + 1
    alvo[_CHAVE_CONTADOR_PAINEL] = seq

    titulo_limpo = str(titulo or "").strip() or f"Figura {seq}"
    entrada: Dict[str, Any] = {
        "id": f"fig_{seq:03d}",
        "titulo": titulo_limpo,
        "png_bytes": png_bytes,
        "thumb_bytes": thumb_bytes,
        "largura_px": int(largura_px),
        "altura_px": int(altura_px),
    }

    atual = alvo.get(CHAVE_GALERIA_PAINEL)
    if not isinstance(atual, list):
        atual = []
        alvo[CHAVE_GALERIA_PAINEL] = atual

    lim_eff = max(1, int(limite))
    while len(atual) >= lim_eff:
        atual.pop(0)
    atual.append(entrada)
    return dict(entrada)


def remover_figura_painel(
    item_id: str,
    estado: Optional[MutableMapping[str, Any]] = None,
) -> bool:
    """Remove uma figura da galeria pelo `id`. Retorna True se algum item foi removido."""
    alvo = _estado_painel(estado)
    atual = alvo.get(CHAVE_GALERIA_PAINEL)
    if not isinstance(atual, list):
        return False
    antes = len(atual)
    alvo[CHAVE_GALERIA_PAINEL] = [item for item in atual if item.get("id") != item_id]
    return len(alvo[CHAVE_GALERIA_PAINEL]) < antes


def renomear_figura_painel(
    item_id: str,
    novo_titulo: str,
    estado: Optional[MutableMapping[str, Any]] = None,
) -> bool:
    """Atualiza o título de exibição/referência de um item da galeria."""
    titulo_limpo = str(novo_titulo or "").strip()
    if not titulo_limpo:
        return False
    alvo = _estado_painel(estado)
    atual = alvo.get(CHAVE_GALERIA_PAINEL)
    if not isinstance(atual, list):
        return False
    for item in atual:
        if item.get("id") == item_id:
            item["titulo"] = titulo_limpo
            return True
    return False


def reordenar_figuras_painel(
    nova_ordem_ids: Sequence[str],
    estado: Optional[MutableMapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Reordena a galeria conforme `nova_ordem_ids` (preservando itens não citados ao final)."""
    alvo = _estado_painel(estado)
    atual = alvo.get(CHAVE_GALERIA_PAINEL)
    if not isinstance(atual, list) or not atual:
        return []

    por_id = {str(item.get("id")): item for item in atual if isinstance(item, Mapping)}
    vistos: set[str] = set()
    nova_lista: List[Dict[str, Any]] = []
    for item_id in nova_ordem_ids:
        sid = str(item_id)
        if sid in por_id and sid not in vistos:
            vistos.add(sid)
            nova_lista.append(dict(por_id[sid]))
    for item in atual:
        sid = str(item.get("id"))
        if sid not in vistos:
            vistos.add(sid)
            nova_lista.append(dict(item))
    alvo[CHAVE_GALERIA_PAINEL] = nova_lista
    return [dict(item) for item in nova_lista]


def mover_figura_painel(
    item_id: str,
    deslocamento: int,
    estado: Optional[MutableMapping[str, Any]] = None,
) -> bool:
    """Move um item uma posição para cima (`-1`) ou para baixo (`+1`) na galeria."""
    alvo = _estado_painel(estado)
    atual = alvo.get(CHAVE_GALERIA_PAINEL)
    if not isinstance(atual, list) or len(atual) < 2:
        return False
    idx = next((i for i, item in enumerate(atual) if item.get("id") == item_id), -1)
    if idx < 0:
        return False
    novo_idx = idx + int(deslocamento)
    if novo_idx < 0 or novo_idx >= len(atual) or novo_idx == idx:
        return False
    atual[idx], atual[novo_idx] = atual[novo_idx], atual[idx]
    return True


def limpar_galeria_painel(
    estado: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Remove todas as figuras da galeria da sessão e retorna quantas existiam."""
    alvo = _estado_painel(estado)
    atual = alvo.get(CHAVE_GALERIA_PAINEL)
    if not isinstance(atual, list):
        return 0
    qtd = len(atual)
    alvo[CHAVE_GALERIA_PAINEL] = []
    return qtd


def _render_botao_adicionar_painel(
    container: Any,
    fig: Figure,
    nome_base: str,
    key_suffix: str,
) -> None:
    """Renderiza botão discreto `➕ Painel` em `container` com fallback seguro para `st.button`."""
    btn_fn = getattr(container, "button", None) or getattr(st, "button", None)
    if not callable(btn_fn):
        return
    clicou = btn_fn(
        "➕ Painel",
        key=f"add_pnl_{key_suffix}",
        use_container_width=True,
        help="Captura esta figura em 300 DPI para montar painéis (a), (b), (c)...",
    )
    if clicou:
        item = adicionar_figura_painel(fig, titulo=nome_base, dpi=300)
        msg = f"Figura '{item['titulo']}' adicionada ao Montador de Painéis ({len(listar_figuras_painel())}/{MAX_FIGURAS_PAINEL})."
        toast_fn = getattr(st, "toast", None)
        if callable(toast_fn):
            toast_fn(msg, icon="🖼️")
        else:
            st.caption(f"✅ {msg}")
