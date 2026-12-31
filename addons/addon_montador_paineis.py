# -*- coding: utf-8 -*-
"""
addons/addon_montador_paineis.py
Add-on utilitário: Montador de Painéis de Subfiguras (a), (b), (c), (d)

Combina figuras capturadas na sessão (via botão "➕ Painel") e imagens enviadas
(.png/.jpg, inclusive legendas isoladas) em grades prontas para artigo ou apresentação,
preservando proporção original, fundo branco explícito e exportação vetorial/alta resolução.
"""

from __future__ import annotations

import hashlib
import io
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.figure import Figure

from core.addon_utils import executar_com_aviso_ui, namespace_estado
from core.i18n import DEFAULT_LOCALE, t
from core.plotting import (
    MAX_FIGURAS_PAINEL,
    adicionar_figura_painel,
    botao_download_figura,
    limpar_galeria_painel,
    listar_figuras_painel,
    mover_figura_painel,
    remover_figura_painel,
    renomear_figura_painel,
)
from core.presets_export import PRESETS_DIMENSAO
from core.ui import cabecalho_secao, msg_aviso, msg_sem_dados

# ==============================================================================
# CONTRATO OBRIGATÓRIO DO ADD-ON
# ==============================================================================
TITLE = "Montador de Painéis"
ICON = "🖼️"
ORDER = 995


# ==============================================================================
# CONSTANTES DE LAYOUT, RÓTULOS E DIMENSÕES
# ==============================================================================
LAYOUTS_PAINEL: "OrderedDict[str, Optional[Tuple[int, int]]]" = OrderedDict(
    [
        ("1x2", (1, 2)),
        ("2x1", (2, 1)),
        ("2x2", (2, 2)),
        ("1x3", (1, 3)),
        ("3x1", (3, 1)),
        ("2x3", (2, 3)),
        ("personalizado", None),
    ]
)

ROTULOS_LAYOUTS: Dict[str, str] = {
    "1x2": "1 × 2 (lado a lado)",
    "2x1": "2 × 1 (empilhado)",
    "2x2": "2 × 2 (grade quádrupla)",
    "1x3": "1 × 3 (linha tripla)",
    "3x1": "3 × 1 (coluna tripla)",
    "2x3": "2 × 3 (6 painéis)",
    "personalizado": "Grade personalizada (linhas × colunas)",
}

ESTILOS_ROTULO: Tuple[str, ...] = ("(a)", "a)", "A", "nenhum")
ROTULOS_ESTILOS: Dict[str, str] = {
    "(a)": "(a), (b), (c)...",
    "a)": "a), b), c)...",
    "A": "A, B, C...",
    "nenhum": "Nenhum",
}

POSICOES_ROTULO: Tuple[str, ...] = ("interno_sup_esq", "acima_esq")
ROTULOS_POSICOES: Dict[str, str] = {
    "interno_sup_esq": "Canto superior esquerdo interno",
    "acima_esq": "Acima da subfigura (à esquerda)",
}


# ==============================================================================
# CAMADA 1 PURA — COMPOSITOR DE PAINÉIS (SEM st.*)
# ==============================================================================
def resolver_grade_painel(
    layout: str,
    *,
    n_linhas: int = 2,
    n_colunas: int = 2,
) -> Tuple[int, int]:
    """Resolve `(n_linhas, n_colunas)` a partir do layout nomeado ou grade personalizada."""
    chave = str(layout or "").strip().lower().replace("×", "x")
    if chave not in LAYOUTS_PAINEL:
        raise ValueError(
            f"Layout de painel desconhecido: '{layout}'. Opções: {list(LAYOUTS_PAINEL.keys())}."
        )
    fixo = LAYOUTS_PAINEL[chave]
    if fixo is not None:
        return fixo

    rows = int(n_linhas)
    cols = int(n_colunas)
    if not (1 <= rows <= 6) or not (1 <= cols <= 6):
        raise ValueError("A grade personalizada deve ter entre 1 e 6 linhas/colunas.")
    return rows, cols


def _indice_para_letras(indice: int) -> str:
    """Converte 0 -> 'a', 25 -> 'z', 26 -> 'aa', ..."""
    if indice < 0:
        raise ValueError("Índice de subfigura não pode ser negativo.")
    n = int(indice)
    letras: List[str] = []
    while True:
        letras.append(chr(ord("a") + (n % 26)))
        n = (n // 26) - 1
        if n < 0:
            break
    return "".join(reversed(letras))


def gerar_rotulo_subfigura(indice: int, estilo: str = "(a)") -> str:
    """Gera o rótulo formatado de subfigura para `indice` (`0, 1, 2...`)."""
    norm = str(estilo or "").strip()
    if norm.lower() == "nenhum":
        return ""
    base = _indice_para_letras(indice)
    if norm == "(a)":
        return f"({base})"
    if norm == "a)":
        return f"{base})"
    if norm == "A":
        return base.upper()
    raise ValueError(
        f"Estilo de rótulo desconhecido: '{estilo}'. Opções: {list(ESTILOS_ROTULO)}."
    )


def carregar_imagem_para_array(origem: Union[Mapping[str, Any], bytes, bytearray, np.ndarray]) -> np.ndarray:
    """
    Decodifica imagem (`dict` da galeria, `bytes` PNG/JPG ou `np.ndarray`) para array RGB uint8/float,
    compondo eventual canal alfa sobre fundo branco.
    """
    if isinstance(origem, Mapping):
        if "png_bytes" in origem:
            origem = origem["png_bytes"]
        elif "bytes" in origem:
            origem = origem["bytes"]
        elif "imagem" in origem:
            origem = origem["imagem"]
        else:
            raise ValueError("Item de imagem sem chave 'png_bytes', 'bytes' ou 'imagem'.")

    if isinstance(origem, np.ndarray):
        arr = np.asarray(origem)
        if arr.size == 0 or arr.ndim not in (2, 3):
            raise ValueError("Array de imagem deve ser 2D (tons de cinza) ou 3D (RGB/RGBA) não vazio.")
        if arr.ndim == 3 and arr.shape[2] not in (3, 4):
            raise ValueError(
                f"Array 3D de imagem deve ter 3 (RGB) ou 4 (RGBA) canais; recebido {arr.shape[2]}."
            )
        if arr.ndim == 3 and arr.shape[2] == 4:
            # Compõe RGBA sobre fundo branco
            if np.issubdtype(arr.dtype, np.integer):
                max_val = float(np.iinfo(arr.dtype).max)
                rgba = np.clip(arr.astype(np.float32), 0.0, max_val) / max_val
            elif np.issubdtype(arr.dtype, np.floating):
                rgba = np.clip(
                    np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0),
                    0.0,
                    1.0,
                )
            else:
                raise ValueError(f"Tipo de dados de imagem RGBA não suportado: {arr.dtype}.")
            alfa = rgba[:, :, 3:4]
            rgb = rgba[:, :, :3] * alfa + (1.0 - alfa)
            return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

        if arr.dtype == np.uint8:
            return arr
        if np.issubdtype(arr.dtype, np.integer):
            max_val = float(np.iinfo(arr.dtype).max)
            norm = np.clip(arr.astype(np.float32), 0.0, max_val) / max_val
            return np.clip(norm * 255.0, 0, 255).round().astype(np.uint8)
        if np.issubdtype(arr.dtype, np.floating):
            return np.clip(
                np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
        if np.issubdtype(arr.dtype, np.bool_):
            return arr.astype(np.uint8) * 255
        raise ValueError(f"Tipo de dados de imagem não suportado: {arr.dtype}.")

    if isinstance(origem, (bytes, bytearray)):
        raw = bytes(origem)
        if not raw:
            raise ValueError("Conteúdo de imagem vazio.")
        try:
            from PIL import Image  # noqa: PLC0415

            with Image.open(io.BytesIO(raw)) as img:
                img.load()
                if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                    rgba = img.convert("RGBA")
                    fundo = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    rgb = Image.alpha_composite(fundo, rgba).convert("RGB")
                else:
                    rgb = img.convert("RGB")
                return np.asarray(rgb, dtype=np.uint8)
        except Exception as exc:
            raise ValueError(f"Conteúdo de imagem inválido ou corrompido: {exc}") from exc

    raise TypeError(
        f"Tipo de entrada de imagem não suportado: {type(origem).__name__}. "
        "Use bytes PNG/JPG, dict da galeria ou numpy.ndarray."
    )


def sugerir_dimensoes_painel(
    imagens: Sequence[Union[Mapping[str, Any], bytes, bytearray, np.ndarray]],
    n_linhas: int,
    n_colunas: int,
    *,
    largura_pol: float = 7.01,
    wspace: float = 0.08,
    hspace: float = 0.12,
) -> Tuple[float, float]:
    """Sugere `(largura_pol, altura_pol)` preservando a razão de aspecto média das imagens."""
    w_tot = max(2.0, min(18.0, float(largura_pol)))
    rows = max(1, int(n_linhas))
    cols = max(1, int(n_colunas))

    razoes: List[float] = []
    for item in imagens[: rows * cols]:
        if isinstance(item, Mapping) and item.get("largura_px") and item.get("altura_px"):
            w_px = float(item["largura_px"])
            h_px = float(item["altura_px"])
            if w_px > 0 and h_px > 0:
                razoes.append(h_px / w_px)
                continue
        arr = carregar_imagem_para_array(item)
        h_px, w_px = float(arr.shape[0]), float(arr.shape[1])
        if w_px > 0 and h_px > 0:
            razoes.append(h_px / w_px)

    razao_media = float(np.mean(razoes)) if razoes else 0.72
    w_cel = w_tot / (cols + max(0, cols - 1) * max(0.0, float(wspace)) * 0.5)
    h_cel = w_cel * razao_media
    h_tot = h_cel * rows * (1.0 + max(0, rows - 1) * max(0.0, float(hspace)) * 0.45) + 0.35
    h_tot = max(2.0, min(18.0, float(h_tot)))
    return round(w_tot, 2), round(h_tot, 2)


def compor_painel_subfiguras(
    imagens: Sequence[Union[Mapping[str, Any], bytes, bytearray, np.ndarray]],
    cfg_plot: Optional[Mapping[str, Any]] = None,
    *,
    layout: str = "1x2",
    n_linhas: int = 2,
    n_colunas: int = 2,
    estilo_rotulo: str = "(a)",
    posicao_rotulo: str = "interno_sup_esq",
    tamanho_rotulo: Optional[int] = None,
    rotulo_negrito: bool = True,
    wspace: float = 0.08,
    hspace: float = 0.12,
    margem_externa: float = 0.03,
    largura_pol: Optional[float] = None,
    altura_pol: Optional[float] = None,
    dpi: int = 150,
) -> Figure:
    """
    Compõe uma grade de subfiguras `(a)`, `(b)`, `(c)`... no padrão editorial do `lab-suite`.
    Função pura sem `st.*`; não muta `cfg_plot` e fecha a figura caso ocorra erro interno.
    """
    if not imagens:
        raise ValueError("Nenhuma imagem informada para compor o painel.")

    cfg = dict(cfg_plot or {})
    rows, cols = resolver_grade_painel(layout, n_linhas=n_linhas, n_colunas=n_colunas)

    estilo_norm = str(estilo_rotulo or "").strip()
    if estilo_norm.lower() == "nenhum":
        estilo_norm = "nenhum"
    if estilo_norm not in ESTILOS_ROTULO:
        raise ValueError(
            f"Estilo de rótulo inválido: '{estilo_rotulo}'. Opções: {list(ESTILOS_ROTULO)}."
        )

    pos_norm = str(posicao_rotulo or "").strip().lower()
    if pos_norm not in POSICOES_ROTULO:
        raise ValueError(
            f"Posição de rótulo inválida: '{posicao_rotulo}'. Opções: {list(POSICOES_ROTULO)}."
        )

    capacidade = rows * cols
    arrays: List[np.ndarray] = [carregar_imagem_para_array(item) for item in imagens[:capacidade]]

    font_family = str(cfg.get("font_family", "sans-serif") or "sans-serif")
    rc_override = {
        "font.family": font_family,
        "mathtext.fontset": "dejavusans" if font_family == "sans-serif" else "stix",
    }

    fig_w = float(largura_pol if largura_pol is not None else cfg.get("fig_w", 7.8))
    fig_h = float(altura_pol if altura_pol is not None else cfg.get("fig_h", 5.5))
    fig_w = max(2.0, min(20.0, fig_w))
    fig_h = max(1.8, min(20.0, fig_h))

    tam_rot = int(tamanho_rotulo if tamanho_rotulo is not None else cfg.get("font_labels", 12))
    tam_rot = max(6, min(32, tam_rot))
    peso_rot = "bold" if rotulo_negrito else "normal"

    wsp = max(0.0, min(0.8, float(wspace)))
    hsp = max(0.0, min(0.8, float(hspace)))
    if pos_norm == "acima_esq" and estilo_norm != "nenhum":
        hsp = max(hsp, 0.16)

    marg = max(0.005, min(0.15, float(margem_externa)))
    top_adj = 1.0 - marg
    if pos_norm == "acima_esq" and estilo_norm != "nenhum":
        top_adj = min(top_adj, 0.93)

    with plt.rc_context(rc_override):
        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=(fig_w, fig_h),
            dpi=max(72, int(dpi)),
            squeeze=False,
        )
        try:
            fig.patch.set_facecolor("white")
            eixos_planos = list(axes.flat)

            for idx, ax in enumerate(eixos_planos):
                ax.set_facecolor("white")
                ax.axis("off")

                if idx >= len(arrays):
                    continue

                ax.imshow(arrays[idx], aspect="equal", interpolation="lanczos")
                rotulo = gerar_rotulo_subfigura(idx, estilo_norm)
                if rotulo:
                    if pos_norm == "interno_sup_esq":
                        ax.text(
                            0.02,
                            0.98,
                            rotulo,
                            transform=ax.transAxes,
                            ha="left",
                            va="top",
                            fontsize=tam_rot,
                            fontweight=peso_rot,
                            fontfamily=font_family,
                            color="black",
                            bbox=dict(
                                boxstyle="square,pad=0.18",
                                facecolor="white",
                                edgecolor="none",
                                alpha=0.82,
                            ),
                            zorder=10,
                        )
                    else:
                        ax.set_title(
                            rotulo,
                            loc="left",
                            fontsize=tam_rot,
                            fontweight=peso_rot,
                            fontfamily=font_family,
                            color="black",
                            pad=6,
                        )

            fig.subplots_adjust(
                left=marg,
                right=1.0 - marg,
                bottom=marg,
                top=top_adj,
                wspace=wsp,
                hspace=hsp,
            )
            return fig
        except Exception:
            plt.close(fig)
            raise


# ==============================================================================
# CAMADA 2: INTERFACE STREAMLIT (DENTRO DO @st.fragment DO app.py)
# ==============================================================================
@st.cache_data(show_spinner=False, max_entries=32)
def _decodificar_png_cacheado(digest_sha1: str, _png_bytes: bytes) -> np.ndarray:
    """Decodifica bytes PNG/JPG em array RGB uint8 com cache indexado pelo SHA-1 dos bytes."""
    del digest_sha1
    return carregar_imagem_para_array(_png_bytes)


def _decodificar_galeria_cacheada(itens: Sequence[Mapping[str, Any]]) -> List[np.ndarray]:
    """Decodifica as imagens da galeria usando cache por hash SHA-1 dos bytes originais."""
    arrays: List[np.ndarray] = []
    for item in itens:
        raw = bytes(item["png_bytes"])
        digest = hashlib.sha1(raw).hexdigest()
        arrays.append(_decodificar_png_cacheado(digest, raw))
    return arrays


_PREFIXOS_ITEM_PAINEL: Tuple[str, ...] = ("tit", "up", "dn", "rm")


def _podar_chaves_titulos_painel(
    estado: Any,
    ids_ativos: set[str],
    store: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Remove chaves por item (`tit`, `up`, `dn`, `rm`) órfãs da galeria."""
    alvo = st.session_state if store is None else store
    prefixos = tuple(f"{estado.key(p)}_" for p in _PREFIXOS_ITEM_PAINEL)
    validas = {estado.key(p, iid) for p in _PREFIXOS_ITEM_PAINEL for iid in ids_ativos}
    removidas = 0
    for k in list(alvo.keys()):
        if isinstance(k, str) and k.startswith(prefixos) and k not in validas:
            del alvo[k]
            removidas += 1
    return removidas


def _ao_renomear_item(item_id: str, key_widget: str) -> None:
    novo = str(st.session_state.get(key_widget, "") or "").strip()
    if novo:
        renomear_figura_painel(item_id, novo)


def _ao_mover_item(item_id: str, delta: int) -> None:
    mover_figura_painel(item_id, delta)


def _ao_remover_item(item_id: str) -> None:
    remover_figura_painel(item_id)
    estado = namespace_estado("painel")
    for pref in _PREFIXOS_ITEM_PAINEL:
        st.session_state.pop(estado.key(pref, item_id), None)


def _ao_limpar_galeria() -> None:
    limpar_galeria_painel()
    _podar_chaves_titulos_painel(namespace_estado("painel"), set())


def _tr(chave_tr: str, **kwargs: Any) -> str:
    idioma = st.session_state.get("idioma", DEFAULT_LOCALE)
    return t(f"addons.montador_paineis.{chave_tr}", lang=idioma, **kwargs)


def _render_corpo(cfg_plot: dict) -> None:
    estado = namespace_estado("painel")

    cabecalho_secao(
        _tr("cabecalho_titulo"),
        _tr("cabecalho_subtitulo"),
        icone=ICON,
    )

    # 1. Fontes de imagem: uploader + galeria da sessão
    with st.expander(_tr("expander_imagens_externas"), expanded=False):
        c_up, c_btn = st.columns([2.6, 1.0])
        arqs_img = c_up.file_uploader(
            _tr("uploader_imagens"),
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key=estado.key("uploader_imgs"),
        )
        with c_btn:
            st.write("")
            if st.button(
                _tr("btn_importar_galeria"),
                disabled=not bool(arqs_img),
                use_container_width=True,
                key=estado.key("btn_importar"),
            ):
                adicionadas = 0
                for arq in arqs_img or []:
                    titulo_padrao = Path(str(arq.name)).stem
                    res_add = executar_com_aviso_ui(
                        adicionar_figura_painel,
                        arq.getvalue(),
                        titulo=titulo_padrao,
                        contexto=_tr("ctx_importar_img", nome=arq.name),
                        fallback=None,
                    )
                    if res_add is not None:
                        adicionadas += 1
                if adicionadas:
                    st.success(_tr("msg_imagens_adicionadas", qtd=adicionadas))

    galeria = listar_figuras_painel()
    _podar_chaves_titulos_painel(estado, {str(item["id"]) for item in galeria})
    ct1, ct2 = st.columns([3.0, 1.0])
    ct1.markdown(_tr("lbl_figuras_galeria", qtd=len(galeria), maximo=MAX_FIGURAS_PAINEL))
    ct2.button(
        _tr("btn_limpar_galeria"),
        disabled=(len(galeria) == 0),
        use_container_width=True,
        key=estado.key("btn_limpar"),
        on_click=_ao_limpar_galeria,
    )

    if not galeria:
        msg_sem_dados(_tr("msg_galeria_vazia"))
        return

    # 2. Configuração do Painel
    with st.expander(_tr("expander_config_painel"), expanded=True):
        c_lay, c_est, c_pos = st.columns([1.2, 1.0, 1.3])
        rotulos_layout_ui = {
            "1x2": _tr("layout_1x2"),
            "2x1": _tr("layout_2x1"),
            "2x2": _tr("layout_2x2"),
            "1x3": _tr("layout_1x3"),
            "3x1": _tr("layout_3x1"),
            "2x3": _tr("layout_2x3"),
            "personalizado": _tr("layout_personalizado"),
        }
        layout_sel = str(
            c_lay.selectbox(
                _tr("sel_layout_grade"),
                options=list(LAYOUTS_PAINEL.keys()),
                format_func=lambda k: rotulos_layout_ui.get(k, k),
                index=0,
                key=estado.key("layout"),
            )
        )
        rotulos_estilo_ui = {
            "(a)": ROTULOS_ESTILOS["(a)"],
            "a)": ROTULOS_ESTILOS["a)"],
            "A": ROTULOS_ESTILOS["A"],
            "nenhum": _tr("estilo_rotulo_nenhum"),
        }
        estilo_sel = str(
            c_est.selectbox(
                _tr("sel_estilo_rotulos"),
                options=list(ESTILOS_ROTULO),
                format_func=lambda k: rotulos_estilo_ui.get(k, k),
                index=0,
                key=estado.key("estilo_rotulo"),
            )
        )
        rotulos_pos_ui = {
            "interno_sup_esq": _tr("pos_interno_sup_esq"),
            "acima_esq": _tr("pos_acima_esq"),
        }
        pos_sel = str(
            c_pos.selectbox(
                _tr("sel_pos_rotulos"),
                options=list(POSICOES_ROTULO),
                format_func=lambda k: rotulos_pos_ui.get(k, k),
                index=0,
                disabled=(estilo_sel == "nenhum"),
                key=estado.key("pos_rotulo"),
            )
        )

        n_lin_custom = 2
        n_col_custom = 2
        if layout_sel == "personalizado":
            cp1, cp2 = st.columns(2)
            n_lin_custom = int(cp1.number_input(_tr("input_linhas"), min_value=1, max_value=6, value=2, step=1, key=estado.key("n_lin")))
            n_col_custom = int(cp2.number_input(_tr("input_colunas"), min_value=1, max_value=6, value=2, step=1, key=estado.key("n_col")))

        rows, cols = resolver_grade_painel(layout_sel, n_linhas=n_lin_custom, n_colunas=n_col_custom)

        cr1, cr2, cr3, cr4 = st.columns([1.0, 1.0, 1.0, 1.1])
        tam_rotulo = int(
            cr1.number_input(
                _tr("input_tam_rotulo"),
                min_value=6,
                max_value=28,
                value=max(6, min(28, int(cfg_plot.get("font_labels", 12)))),
                step=1,
                disabled=(estilo_sel == "nenhum"),
                key=estado.key("tam_rotulo"),
            )
        )
        negrito = bool(
            cr2.checkbox(
                _tr("chk_rotulo_negrito"),
                value=True,
                disabled=(estilo_sel == "nenhum"),
                key=estado.key("negrito"),
            )
        )
        wspace = float(
            cr3.slider(
                _tr("slider_wspace"),
                min_value=0.0,
                max_value=0.5,
                value=0.08,
                step=0.02,
                key=estado.key("wspace"),
            )
        )
        hspace = float(
            cr4.slider(
                _tr("slider_hspace"),
                min_value=0.0,
                max_value=0.5,
                value=0.12,
                step=0.02,
                key=estado.key("hspace"),
            )
        )

        cd1, cd2, cd3, cd4 = st.columns([1.5, 1.1, 1.0, 1.0])
        rotulos_preset_tam_ui = {
            "sidebar_global": _tr("preset_sidebar_global", w=cfg_plot.get("fig_w", 7.8), h=cfg_plot.get("fig_h", 5.5)),
            "artigo_coluna_dupla": _tr("preset_artigo_coluna_dupla"),
            "slide_16_9": _tr("preset_slide_16_9"),
            "personalizado": _tr("preset_personalizado"),
        }
        preset_tam = str(
            cd1.selectbox(
                _tr("sel_tamanho_base"),
                options=["sidebar_global", "artigo_coluna_dupla", "slide_16_9", "personalizado"],
                format_func=lambda k: rotulos_preset_tam_ui.get(k, k),
                index=1,
                key=estado.key("preset_tam"),
            )
        )
        altura_auto = bool(
            cd2.checkbox(
                _tr("chk_altura_auto"),
                value=True,
                key=estado.key("alt_auto"),
                help=_tr("help_altura_auto"),
            )
        )
        margem_ext = float(
            cd3.number_input(
                _tr("input_margem_ext"),
                min_value=0.01,
                max_value=0.12,
                value=0.03,
                step=0.01,
                key=estado.key("margem"),
            )
        )

        if preset_tam == "sidebar_global":
            w_base = float(cfg_plot.get("fig_w", 7.8))
            h_base = float(cfg_plot.get("fig_h", 5.5))
        elif preset_tam in PRESETS_DIMENSAO:
            pr = PRESETS_DIMENSAO[preset_tam]
            w_base = float(pr.fig_w)
            h_base = float(pr.fig_h)
        else:
            w_base = float(
                cd4.number_input(
                    _tr("input_largura_pol"),
                    min_value=2.5,
                    max_value=18.0,
                    value=7.8,
                    step=0.1,
                    key=estado.key("w_manual"),
                )
            )
            h_base = float(cfg_plot.get("fig_h", 5.5))

        if altura_auto:
            h_fallback = max(2.0, min(18.0, float(h_base)))
            w_fallback = max(2.0, min(18.0, float(w_base)))
            w_painel, h_painel = executar_com_aviso_ui(
                sugerir_dimensoes_painel,
                galeria,
                rows,
                cols,
                largura_pol=w_base,
                wspace=wspace,
                hspace=hspace,
                contexto=_tr("ctx_dimensoes_auto"),
                fallback=(round(w_fallback, 2), round(h_fallback, 2)),
            )
            if preset_tam != "personalizado":
                cd4.metric(_tr("metrica_dimensao_final"), f"{w_painel:.2f} × {h_painel:.2f}")
        else:
            w_painel = w_base
            h_painel = float(
                st.number_input(
                    _tr("input_altura_manual"),
                    min_value=2.0,
                    max_value=18.0,
                    value=max(2.0, min(18.0, float(h_base))),
                    step=0.1,
                    key=estado.key("h_manual"),
                )
            )

    # 3. Organização da ordem e títulos
    with st.expander(_tr("expander_ordenar_subfiguras"), expanded=True):
        capacidade = rows * cols
        for idx, item in enumerate(galeria):
            item_id = str(item["id"])
            rot_prev = gerar_rotulo_subfigura(idx, estilo_sel) if idx < capacidade else _tr("rotulo_fora_da_grade")
            col_img, col_tit, col_dim, col_up, col_dn, col_rm = st.columns([0.9, 2.5, 1.0, 0.5, 0.5, 0.5])
            try:
                col_img.image(item.get("thumb_bytes") or item["png_bytes"], width=92)
            except Exception:  # noqa: BLE001 - miniatura corrompida não pode impedir o botão de remoção
                col_img.caption(_tr("caption_previa_indisponivel"))
            key_tit = estado.key("tit", item_id)
            if key_tit not in st.session_state:
                st.session_state[key_tit] = item["titulo"]
            col_tit.text_input(
                _tr("input_subfigura", rotulo=rot_prev or f"#{idx + 1}"),
                key=key_tit,
                on_change=_ao_renomear_item,
                args=(item_id, key_tit),
            )
            col_dim.caption(
                _tr(
                    "caption_dim_posicao",
                    w=item["largura_px"],
                    h=item["altura_px"],
                    pos=rot_prev or _tr("rotulo_sem_rotulo"),
                )
            )
            with col_up:
                st.write("")
                st.button(
                    "⬆️",
                    key=estado.key("up", item_id),
                    disabled=(idx == 0),
                    use_container_width=True,
                    on_click=_ao_mover_item,
                    args=(item_id, -1),
                    help=_tr("help_mover_cima"),
                )
            with col_dn:
                st.write("")
                st.button(
                    "⬇️",
                    key=estado.key("dn", item_id),
                    disabled=(idx == len(galeria) - 1),
                    use_container_width=True,
                    on_click=_ao_mover_item,
                    args=(item_id, 1),
                    help=_tr("help_mover_baixo"),
                )
            with col_rm:
                st.write("")
                st.button(
                    "🗑️",
                    key=estado.key("rm", item_id),
                    use_container_width=True,
                    on_click=_ao_remover_item,
                    args=(item_id,),
                    help=_tr("help_remover_galeria"),
                )

    capacidade = rows * cols
    if len(galeria) > capacidade:
        msg_aviso(
            _tr(
                "aviso_excesso_galeria",
                rows=rows,
                cols=cols,
                capacidade=capacidade,
                total=len(galeria),
            )
        )

    # 4. Prévia e Exportação
    st.markdown(_tr("secao_previa_painel"))
    arrays_painel = executar_com_aviso_ui(
        _decodificar_galeria_cacheada,
        galeria[:capacidade],
        contexto=_tr("ctx_decodificacao"),
        fallback=None,
    )
    if not arrays_painel:
        return

    fig_painel = executar_com_aviso_ui(
        compor_painel_subfiguras,
        arrays_painel,
        cfg_plot,
        layout=layout_sel,
        n_linhas=n_lin_custom,
        n_colunas=n_col_custom,
        estilo_rotulo=estilo_sel,
        posicao_rotulo=pos_sel,
        tamanho_rotulo=tam_rotulo,
        rotulo_negrito=negrito,
        wspace=wspace,
        hspace=hspace,
        margem_externa=margem_ext,
        largura_pol=w_painel,
        altura_pol=h_painel,
        contexto=_tr("ctx_composicao"),
        fallback=None,
    )
    if fig_painel is None:
        return
    try:
        st.pyplot(fig_painel, use_container_width=False)
        nome_arquivo_base = f"Painel_{rows}x{cols}_{min(len(galeria), capacidade)}figs"
        cfg_download = {**cfg_plot, "transparent_bg": False}
        botao_download_figura(
            fig_painel,
            nome_arquivo_base,
            cfg_download,
            estado.key("dl_painel"),
            permitir_painel=False,
        )
    finally:
        plt.close(fig_painel)


def render(cfg_plot: dict) -> None:
    """Ponto de entrada obrigatório chamado pelo `app.py` dentro de um `@st.fragment`."""
    _render_corpo(cfg_plot)
