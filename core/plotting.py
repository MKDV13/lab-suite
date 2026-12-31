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
from matplotlib.figure import Figure

from core.i18n import DEFAULT_LOCALE, t
from core.estilo import (
    MODOS_LEGENDA,
    ROTULOS_MODOS_LEGENDA,
    aplicar_estilo_origin,
    coletar_handles_labels_figura,
    fmt_cientifico,
    fmt_eng_zview,
    fmt_num,
    formatador_linear_origin,
    formatar_eixo_freq_bode,
    gerar_figura_legenda_isolada,
    mesma_posicao_eixo,
    normalizar_modo_legenda,
    para_float_seguro,
)

_formatador_linear_origin = formatador_linear_origin
_mesma_posicao_eixo = mesma_posicao_eixo
_para_float_seguro = para_float_seguro


def _obter_streamlit() -> Any:
    """Importa `streamlit` sob demanda, preservando hooks de teste atribuídos em `plotting.st`."""
    hook = globals().get("st")
    if hook is not None:
        return hook
    import streamlit as _st  # noqa: PLC0415

    return _st


def __getattr__(name: str) -> Any:
    """Fornece `plotting.st` sob demanda (PEP 562) sem importar `streamlit` no import do módulo."""
    if name == "st":
        import streamlit as _st  # noqa: PLC0415

        return _st
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _idioma_ativo(st_mod: Any = None) -> str:
    """Lê o idioma ativo em `session_state['idioma']` com fallback para `DEFAULT_LOCALE`."""
    try:
        alvo = _obter_streamlit() if st_mod is None else st_mod
        estado = getattr(alvo, "session_state", None)
        if isinstance(estado, Mapping):
            return str(estado.get("idioma", DEFAULT_LOCALE) or DEFAULT_LOCALE)
    except Exception:
        pass
    return DEFAULT_LOCALE


def botao_download_figura(
    fig: plt.Figure,
    nome_base: str,
    cfg: dict,
    key_suffix: str,
    *,
    permitir_painel: bool = True,
) -> None:
    """Renderiza botão de exportação da figura (além de legenda isolada e envio para o Painel)."""
    st_mod = _obter_streamlit()
    lang = _idioma_ativo(st_mod)
    cfg_ef = dict(cfg or {})
    fmt = str(cfg_ef.get("export_fmt", "PNG")).strip().lower()
    if fmt not in ("png", "pdf", "svg", "tiff"):
        fmt = "png"
    dpi = int(cfg_ef.get("export_dpi", 300))
    transp = bool(cfg_ef.get("transparent_bg", False))

    mime_map = {
        "png": "image/png",
        "pdf": "image/pdf",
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
                cols = st_mod.columns([3.0, 1.1])
                if isinstance(cols, (list, tuple)) and len(cols) == 2:
                    c_fig, c_pnl = cols
                else:
                    c_fig = c_pnl = st_mod
            except Exception:
                c_fig = c_pnl = st_mod
        else:
            c_fig = st_mod
            c_pnl = None

        c_fig.download_button(
            label=t("plotting.download_figure_label", lang=lang, fmt=fmt.upper(), dpi=dpi),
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
            cols = st_mod.columns(proporcao)
            if isinstance(cols, (list, tuple)) and len(cols) == 3:
                c_fig, c_leg, c_pnl = cols
            else:
                c_fig = c_leg = c_pnl = st_mod
        except Exception:
            c_fig = c_leg = c_pnl = st_mod
    else:
        proporcao = [1.6, 1.0] if modo_leg == "ocultar" else [2.2, 1.0]
        try:
            cols = st_mod.columns(proporcao)
            if isinstance(cols, (list, tuple)) and len(cols) == 2:
                c_fig, c_leg = cols
            else:
                c_fig = c_leg = st_mod
        except Exception:
            c_fig = c_leg = st_mod
        c_pnl = None

    c_fig.download_button(
        label=t("plotting.download_figure_label", lang=lang, fmt=fmt.upper(), dpi=dpi),
        data=buf.getvalue(),
        file_name=f"{nome_limpo}.{fmt}",
        mime=mime_map.get(fmt, "image/png"),
        key=f"dl_fig_{key_suffix}_{nome_limpo}",
        use_container_width=True,
    )
    c_leg.download_button(
        label=t("plotting.download_legend_label", lang=lang, fmt=fmt.upper()),
        data=bytes_leg,
        file_name=f"{nome_limpo}_legenda.{fmt}",
        mime=mime_map.get(fmt, "image/png"),
        key=f"dl_leg_{key_suffix}_{nome_limpo}",
        use_container_width=True,
        help=t("plotting.download_legend_help", lang=lang),
    )
    if permitir_painel and c_pnl is not None:
        _render_botao_adicionar_painel(c_pnl, fig, nome_base, f"{key_suffix}_{nome_limpo}")


def botao_download_csv(
    df: pd.DataFrame,
    nome_base: str,
    cfg: dict,
    key_suffix: str,
    label: Optional[str] = None,
) -> None:
    """Exporta DataFrame respeitando padrão CSV Internacional (, / .) ou Excel Brasil (; / , com UTF-8 BOM)."""
    st_mod = _obter_streamlit()
    lang = _idioma_ativo(st_mod)
    csv_br = bool(cfg.get("csv_br", False))
    sep = ";" if csv_br else ","
    dec = "," if csv_br else "."
    enc = "utf-8-sig" if csv_br else "utf-8"

    conteudo = df.to_csv(index=False, sep=sep, decimal=dec).encode(enc)
    nome_limpo = re.sub(r"[^\w\-]+", "_", nome_base).strip("_") or "dados"
    st_mod.download_button(
        label=label if label is not None else t("plotting.download_csv_label", lang=lang),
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
    return _obter_streamlit().session_state if estado is None else estado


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

    lang_item = (
        str(alvo.get("idioma", DEFAULT_LOCALE) or DEFAULT_LOCALE)
        if isinstance(alvo, Mapping)
        else DEFAULT_LOCALE
    )
    titulo_limpo = str(titulo or "").strip() or t("plotting.panel.default_figure_title", lang=lang_item, seq=seq)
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
    st_mod = _obter_streamlit()
    lang = _idioma_ativo(st_mod)
    btn_fn = getattr(container, "button", None) or getattr(st_mod, "button", None)
    if not callable(btn_fn):
        return
    clicou = btn_fn(
        t("plotting.panel.add_button", lang=lang),
        key=f"add_pnl_{key_suffix}",
        use_container_width=True,
        help=t("plotting.panel.add_help", lang=lang),
    )
    if clicou:
        item = adicionar_figura_painel(fig, titulo=nome_base, dpi=300)
        msg = t(
            "plotting.panel.added_toast",
            lang=lang,
            titulo=item["titulo"],
            atual=len(listar_figuras_painel()),
            maximo=MAX_FIGURAS_PAINEL,
        )
        toast_fn = getattr(st_mod, "toast", None)
        if callable(toast_fn):
            toast_fn(msg, icon="🖼️")
        else:
            st_mod.caption(f"✅ {msg}")
