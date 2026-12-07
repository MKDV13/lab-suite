# -*- coding: utf-8 -*-
"""
core/presets_export.py
Presets de visualização científica (incluindo paletas acessíveis a daltonismo)
e empacotador consolidado em memória (.zip) compatível com `cfg_plot`, add-ons
individuais e o fluxo de processamento em lote.

Zero chamadas `st.*`: totalmente testável fora do Streamlit e compatível com
`st.download_button` via `io.BytesIO`.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections import OrderedDict
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure


# ==============================================================================
# PALETAS DE CORES (PADRÃO ORIGIN + DALTONISMO + PUBLICAÇÃO P&B)
# ==============================================================================
PALETAS_CORES: "OrderedDict[str, Tuple[str, ...]]" = OrderedDict(
    [
        (
            "origin_classico",
            (
                "#000000",
                "#1F618D",
                "#E60000",
                "#1E8449",
                "#8E44AD",
                "#D68910",
                "#117864",
                "#C0392B",
                "#2E86C1",
            ),
        ),
        (
            "okabe_ito",
            (
                "#000000",
                "#0072B2",
                "#D55E00",
                "#009E73",
                "#CC79A7",
                "#E69F00",
                "#56B4E9",
                "#F0E442",
            ),
        ),
        (
            "tol_bright",
            (
                "#4477AA",
                "#EE6677",
                "#228833",
                "#CCBB44",
                "#66CCEE",
                "#AA3377",
                "#BBBBBB",
                "#000000",
            ),
        ),
        (
            "tol_muted",
            (
                "#332288",
                "#88CCEE",
                "#44AA99",
                "#117733",
                "#999933",
                "#DDCC77",
                "#CC6677",
                "#882255",
                "#AA4499",
            ),
        ),
        (
            "grayscale_pub",
            (
                "#000000",
                "#404040",
                "#737373",
                "#262626",
                "#595959",
                "#8C8C8C",
            ),
        ),
    ]
)

ROTULOS_PALETAS: Dict[str, str] = {
    "origin_classico": "Origin Clássico",
    "okabe_ito": "Okabe-Ito (Daltonismo / Colorblind-Safe)",
    "tol_bright": "Paul Tol Bright (Daltonismo / Alto Contraste)",
    "tol_muted": "Paul Tol Muted (Daltonismo / Suave)",
    "grayscale_pub": "Escala de Cinza (Impressão P&B)",
}


# ==============================================================================
# PRESETS DE DIMENSÃO PARA PERIÓDICOS CIENTÍFICOS E APRESENTAÇÕES
# ==============================================================================
CM_POR_POLEGADA = 2.54


def cm_para_polegadas(cm: float, casas: int = 2) -> float:
    """Converte medida física em centímetros para polegadas (`Matplotlib figsize`)."""
    val = float(cm) / CM_POR_POLEGADA
    return round(val, int(casas))


@dataclass(frozen=True)
class PresetDimensaoPeriodico:
    """Preset global de dimensões físicas (cm -> pol) e escala proporcional de fontes/bordas."""

    id: str
    nome: str
    descricao: str
    fig_w: float
    fig_h: float
    font_labels: int
    font_ticks: int
    font_legend: int
    spine_lw: float
    line_width: float
    marker_size: float
    largura_cm: Optional[float] = None
    altura_cm: Optional[float] = None


PRESETS_DIMENSAO: "OrderedDict[str, PresetDimensaoPeriodico]" = OrderedDict(
    [
        (
            "padrao_lab_suite",
            PresetDimensaoPeriodico(
                id="padrao_lab_suite",
                nome="Padrão Lab Suite (7,8 × 5,5 pol)",
                descricao="Dimensões e escala padrão equilibradas do Lab Suite.",
                fig_w=7.8,
                fig_h=5.5,
                font_labels=12,
                font_ticks=10,
                font_legend=10,
                spine_lw=1.1,
                line_width=1.5,
                marker_size=4.5,
            ),
        ),
        (
            "artigo_coluna_simples",
            PresetDimensaoPeriodico(
                id="artigo_coluna_simples",
                nome="Artigo — Coluna Simples (8,5 cm)",
                descricao="Largura de 1 coluna em periódicos (Nature/ACS/Wiley: 8,5 cm ≈ 3,35 × 2,60 pol) com fontes compactas.",
                largura_cm=8.5,
                altura_cm=6.6,
                fig_w=cm_para_polegadas(8.5),
                fig_h=cm_para_polegadas(6.6),
                font_labels=9,
                font_ticks=8,
                font_legend=8,
                spine_lw=0.8,
                line_width=1.2,
                marker_size=3.5,
            ),
        ),
        (
            "artigo_coluna_dupla",
            PresetDimensaoPeriodico(
                id="artigo_coluna_dupla",
                nome="Artigo — Coluna Dupla (17,8 cm)",
                descricao="Largura de 2 colunas / página inteira (17,8 cm ≈ 7,01 × 4,50 pol) para figuras largas.",
                largura_cm=17.8,
                altura_cm=11.43,
                fig_w=cm_para_polegadas(17.8),
                fig_h=cm_para_polegadas(11.43),
                font_labels=11,
                font_ticks=9,
                font_legend=9,
                spine_lw=1.0,
                line_width=1.5,
                marker_size=4.2,
            ),
        ),
        (
            "slide_16_9",
            PresetDimensaoPeriodico(
                id="slide_16_9",
                nome="Slide 16:9 / Apresentação (10,0 × 5,6 pol)",
                descricao="Formato panorâmico para projeção e seminários (25,4 × 14,2 cm) com fontes e traços ampliados.",
                largura_cm=25.4,
                altura_cm=14.22,
                fig_w=cm_para_polegadas(25.4),
                fig_h=cm_para_polegadas(14.22),
                font_labels=15,
                font_ticks=13,
                font_legend=12,
                spine_lw=1.5,
                line_width=2.2,
                marker_size=6.0,
            ),
        ),
    ]
)


def listar_presets_dimensao() -> List[PresetDimensaoPeriodico]:
    """Devolve todos os presets de dimensão para periódicos e apresentações."""
    return list(PRESETS_DIMENSAO.values())


def obter_preset_dimensao(preset_id: str) -> PresetDimensaoPeriodico:
    """Devolve o preset de dimensão pelo identificador ou levanta `ValueError` claro."""
    if preset_id not in PRESETS_DIMENSAO:
        raise ValueError(
            f"Preset de dimensão desconhecido: '{preset_id}'. Opções: {list(PRESETS_DIMENSAO.keys())}."
        )
    return PRESETS_DIMENSAO[preset_id]


def aplicar_preset_dimensao_cfg(
    cfg_plot: Optional[Mapping[str, Any]],
    preset_id: str,
) -> Dict[str, Any]:
    """Aplica dimensões físicas, fontes e espessuras proporcionais sem mutar `cfg_plot`."""
    base: Dict[str, Any] = dict(cfg_plot or {})
    preset = obter_preset_dimensao(preset_id)
    base["preset_id"] = preset.id
    base["fig_w"] = float(preset.fig_w)
    base["fig_h"] = float(preset.fig_h)
    base["font_labels"] = int(preset.font_labels)
    base["font_ticks"] = int(preset.font_ticks)
    base["font_legend"] = int(preset.font_legend)
    base["spine_lw"] = float(preset.spine_lw)
    base["line_width"] = float(preset.line_width)
    base["marker_size"] = float(preset.marker_size)
    return base


# ==============================================================================
# PRESETS DE VISUALIZAÇÃO E EXPORTAÇÃO
# ==============================================================================
@dataclass(frozen=True)
class PresetVisualizacao:
    """
    Preset de estilo gráfico e exportação. Campos com valor `None` preservam
    a configuração global vinda da barra lateral (`cfg_plot`).
    """

    id: str
    nome: str
    descricao: str
    palette_id: str = "origin_classico"
    fig_w: Optional[float] = None
    fig_h: Optional[float] = None
    export_dpi: Optional[int] = None
    export_fmt: Optional[str] = None
    font_family: Optional[str] = None
    font_labels: Optional[int] = None
    font_ticks: Optional[int] = None
    font_legend: Optional[int] = None
    spine_lw: Optional[float] = None
    line_width: float = 1.5
    marker_size: float = 4.5
    tick_dir: Optional[str] = None
    ticks_top_right: Optional[bool] = None
    minor_ticks: Optional[bool] = None
    grid_style: Optional[str] = None
    usar_virgula: Optional[bool] = None
    transparent_bg: Optional[bool] = None


PRESETS_VISUALIZACAO: "OrderedDict[str, PresetVisualizacao]" = OrderedDict(
    [
        (
            "sidebar_global",
            PresetVisualizacao(
                id="sidebar_global",
                nome="Padrão Global (Barra Lateral)",
                descricao="Mantém exatamente fontes, dimensões, DPI, formato e separador decimal escolhidos na barra lateral.",
                palette_id="origin_classico",
                line_width=1.5,
                marker_size=4.5,
            ),
        ),
        (
            "artigo_nature_okabe",
            PresetVisualizacao(
                id="artigo_nature_okabe",
                nome="Artigo Científico — 1 Coluna (Okabe-Ito · 600 DPI)",
                descricao="Compacto para periódico internacional (ponto decimal, sans-serif, 600 DPI, paleta acessível a daltonismo).",
                palette_id="okabe_ito",
                fig_w=6.4,
                fig_h=4.6,
                export_dpi=600,
                font_family="sans-serif",
                font_labels=11,
                font_ticks=9,
                font_legend=9,
                spine_lw=1.1,
                line_width=1.5,
                marker_size=4.4,
                tick_dir="in",
                ticks_top_right=True,
                minor_ticks=True,
                grid_style="Desativada (Padrão Origin)",
                usar_virgula=False,
            ),
        ),
        (
            "artigo_duplo_tol",
            PresetVisualizacao(
                id="artigo_duplo_tol",
                nome="Artigo Científico — 2 Colunas (Paul Tol · 600 DPI)",
                descricao="Largo para figuras multi-painel em periódicos (serif, ponto decimal, 600 DPI, Paul Tol Bright).",
                palette_id="tol_bright",
                fig_w=8.4,
                fig_h=5.6,
                export_dpi=600,
                font_family="serif",
                font_labels=12,
                font_ticks=10,
                font_legend=10,
                spine_lw=1.2,
                line_width=1.6,
                marker_size=4.6,
                tick_dir="in",
                ticks_top_right=True,
                minor_ticks=True,
                grid_style="Desativada (Padrão Origin)",
                usar_virgula=False,
            ),
        ),
        (
            "tese_abnt",
            PresetVisualizacao(
                id="tese_abnt",
                nome="Dissertação / Tese ABNT (Okabe-Ito · 300 DPI)",
                descricao="Formatação em vírgula decimal (ABNT), fonte serifada, grade tracejada suave e 300 DPI.",
                palette_id="okabe_ito",
                fig_w=7.8,
                fig_h=5.4,
                export_dpi=300,
                font_family="serif",
                font_labels=12,
                font_ticks=10,
                font_legend=10,
                spine_lw=1.1,
                line_width=1.5,
                marker_size=4.6,
                tick_dir="in",
                ticks_top_right=True,
                minor_ticks=True,
                grid_style="Tracejada suave",
                usar_virgula=True,
            ),
        ),
        (
            "apresentacao_slides",
            PresetVisualizacao(
                id="apresentacao_slides",
                nome="Apresentação / Slides (Okabe-Ito · Alto Contraste)",
                descricao="Fontes, linhas e marcadores ampliados para projeção em seminários e defesas.",
                palette_id="okabe_ito",
                fig_w=8.6,
                fig_h=5.4,
                export_dpi=300,
                font_family="sans-serif",
                font_labels=14,
                font_ticks=12,
                font_legend=11,
                spine_lw=1.4,
                line_width=2.1,
                marker_size=6.0,
                tick_dir="in",
                ticks_top_right=True,
                minor_ticks=True,
                grid_style="Tracejada suave",
            ),
        ),
        (
            "impressao_pb",
            PresetVisualizacao(
                id="impressao_pb",
                nome="Impressão P&B / Escala de Cinza (600 DPI)",
                descricao="Alto contraste monocromático com distinção por marcadores e tons de cinza.",
                palette_id="grayscale_pub",
                fig_w=7.4,
                fig_h=5.2,
                export_dpi=600,
                font_family="serif",
                font_labels=12,
                font_ticks=10,
                font_legend=10,
                spine_lw=1.2,
                line_width=1.6,
                marker_size=5.0,
                tick_dir="in",
                ticks_top_right=True,
                minor_ticks=True,
                grid_style="Desativada (Padrão Origin)",
            ),
        ),
    ]
)

_CAMPOS_OVERRIDE_CFG: Tuple[str, ...] = (
    "fig_w",
    "fig_h",
    "export_dpi",
    "export_fmt",
    "font_family",
    "font_labels",
    "font_ticks",
    "font_legend",
    "spine_lw",
    "tick_dir",
    "ticks_top_right",
    "minor_ticks",
    "grid_style",
    "usar_virgula",
    "transparent_bg",
)


def listar_presets() -> List[PresetVisualizacao]:
    """Devolve todos os presets cadastrados na ordem de exibição."""
    return list(PRESETS_VISUALIZACAO.values())


def obter_preset(preset_id: str) -> PresetVisualizacao:
    """Devolve o preset pelo identificador ou levanta `ValueError` claro."""
    if preset_id not in PRESETS_VISUALIZACAO:
        raise ValueError(
            f"Preset de visualização desconhecido: '{preset_id}'. Opções: {list(PRESETS_VISUALIZACAO.keys())}."
        )
    return PRESETS_VISUALIZACAO[preset_id]


def obter_paleta(palette_id: str) -> Tuple[str, ...]:
    """Devolve a tupla de cores hexadecimais da paleta ou levanta `ValueError` claro."""
    if palette_id not in PALETAS_CORES:
        raise ValueError(
            f"Paleta de cores desconhecida: '{palette_id}'. Opções: {list(PALETAS_CORES.keys())}."
        )
    return PALETAS_CORES[palette_id]


def aplicar_preset_cfg(
    cfg_plot: Optional[Mapping[str, Any]],
    preset_id: str = "sidebar_global",
    *,
    palette_override: Optional[str] = None,
    formato_override: Optional[str] = None,
    dpi_override: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Aplica um `PresetVisualizacao` sobre uma cópia de `cfg_plot` (sem mutar o original).
    Campos do preset iguais a `None` mantêm o valor atual da barra lateral global.
    """
    base: Dict[str, Any] = dict(cfg_plot or {})
    preset = obter_preset(preset_id)

    for campo in _CAMPOS_OVERRIDE_CFG:
        valor = getattr(preset, campo)
        if valor is not None:
            base[campo] = valor

    pal_base = base.get("palette_id")
    if palette_override:
        pal_id = palette_override
    elif preset.id == "sidebar_global" and isinstance(pal_base, str) and pal_base in PALETAS_CORES:
        pal_id = pal_base
    else:
        pal_id = preset.palette_id
    cores = obter_paleta(pal_id)

    if formato_override:
        fmt_norm = str(formato_override).strip().upper()
        if fmt_norm not in ("PNG", "PDF", "SVG", "TIFF"):
            raise ValueError(f"Formato de figura não suportado: '{formato_override}'.")
        base["export_fmt"] = fmt_norm

    if dpi_override is not None:
        dpi_val = int(dpi_override)
        if dpi_val < 50 or dpi_val > 2400:
            raise ValueError(f"DPI fora da faixa suportada (50–2400): {dpi_val}.")
        base["export_dpi"] = dpi_val

    base["preset_id"] = preset.id
    base["preset_nome"] = preset.nome
    base["palette_id"] = pal_id
    base["palette"] = tuple(cores)
    if preset.id == "sidebar_global":
        lw_raw = base.get("line_width")
        ms_raw = base.get("marker_size")
        base["line_width"] = (
            float(lw_raw)
            if isinstance(lw_raw, (int, float)) and not isinstance(lw_raw, bool)
            else float(preset.line_width)
        )
        base["marker_size"] = (
            float(ms_raw)
            if isinstance(ms_raw, (int, float)) and not isinstance(ms_raw, bool)
            else float(preset.marker_size)
        )
    else:
        base["line_width"] = float(preset.line_width)
        base["marker_size"] = float(preset.marker_size)
    return base


def cor_da_paleta(idx: int, cfg_plot: Optional[Mapping[str, Any]] = None) -> str:
    """Retorna a cor correspondente ao índice `idx` respeitando `cfg_plot['palette']`."""
    if cfg_plot:
        pal = cfg_plot.get("palette")
        if isinstance(pal, (list, tuple)) and len(pal) > 0:
            return str(pal[idx % len(pal)])
        pal_id = cfg_plot.get("palette_id")
        if isinstance(pal_id, str) and pal_id in PALETAS_CORES:
            cores = PALETAS_CORES[pal_id]
            return cores[idx % len(cores)]
    cores = PALETAS_CORES["origin_classico"]
    return cores[idx % len(cores)]


def estilo_serie_cfg(cfg_plot: Optional[Mapping[str, Any]] = None) -> Tuple[float, float]:
    """Retorna `(line_width, marker_size)` efetivos a partir de `cfg_plot`."""
    if not cfg_plot:
        return 1.5, 4.5
    lw = float(cfg_plot.get("line_width", 1.5))
    ms = float(cfg_plot.get("marker_size", 4.5))
    return lw, ms


# ==============================================================================
# UTILITÁRIOS DE SERIALIZAÇÃO E EMPACOTAMENTO .ZIP EM MEMÓRIA
# ==============================================================================
def nome_seguro_arquivo(texto: str, padrao: str = "item") -> str:
    """Normaliza nome para uso seguro dentro de caminhos de arquivo em arquivos .zip."""
    limpo = re.sub(r"[^\w\-.]+", "_", str(texto or "").strip()).strip("_")
    return limpo or padrao


def dataframe_para_csv_bytes(df: pd.DataFrame, cfg_plot: Mapping[str, Any]) -> bytes:
    """Serializa DataFrame em bytes CSV respeitando `cfg_plot['csv_br']`."""
    csv_br = bool(cfg_plot.get("csv_br", False))
    sep = ";" if csv_br else ","
    dec = "," if csv_br else "."
    enc = "utf-8-sig" if csv_br else "utf-8"
    return df.to_csv(index=False, sep=sep, decimal=dec).encode(enc)


def figura_para_bytes(fig: Figure, cfg_plot: Mapping[str, Any]) -> Tuple[bytes, str]:
    """Renderiza `Figure` em memória respeitando `export_fmt`, `export_dpi` e `transparent_bg`."""
    fmt = str(cfg_plot.get("export_fmt", "PNG")).strip().lower()
    if fmt not in ("png", "pdf", "svg", "tiff"):
        fmt = "png"
    dpi = int(cfg_plot.get("export_dpi", 300))
    transp = bool(cfg_plot.get("transparent_bg", False))
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight", transparent=transp)
    return buf.getvalue(), fmt


class PacoteExportacaoZip:
    """
    Construtor em memória (`io.BytesIO`) para pacotes consolidados `.zip`:
      - tabelas e séries em `.csv` (padrão Internacional ou Excel Brasil)
      - figuras em alta resolução respeitando `cfg_plot` e o preset ativo
      - manifesto JSON (`MANIFEST.json`) e log opcional de avisos (`LEIAME.txt`)
    """

    def __init__(
        self,
        cfg_plot: Mapping[str, Any],
        *,
        preset_id: Optional[str] = None,
        metadados: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.cfg_plot: Dict[str, Any] = (
            aplicar_preset_cfg(cfg_plot, preset_id) if preset_id else dict(cfg_plot or {})
        )
        self.metadados: Dict[str, Any] = dict(metadados or {})
        self._buffer = io.BytesIO()
        self._zf = zipfile.ZipFile(self._buffer, "w", zipfile.ZIP_DEFLATED)
        self._arquivos: List[str] = []
        self._avisos: List[str] = []
        self._finalizado = False

    @property
    def zipfile(self) -> zipfile.ZipFile:
        return self._zf

    @property
    def arquivos(self) -> List[str]:
        return list(self._arquivos)

    @property
    def avisos(self) -> List[str]:
        return list(self._avisos)

    def _garantir_aberto(self) -> None:
        if self._finalizado:
            raise RuntimeError("PacoteExportacaoZip já foi finalizado e fechado.")

    def _normalizar_caminho(self, caminho: str) -> str:
        c = str(caminho).replace("\\", "/").lstrip("/")
        if not c:
            raise ValueError("O caminho interno no arquivo .zip não pode ser vazio.")
        return c

    def adicionar_bytes(self, caminho: str, dados: bytes) -> str:
        self._garantir_aberto()
        norm = self._normalizar_caminho(caminho)
        self._zf.writestr(norm, dados)
        self._arquivos.append(norm)
        return norm

    def adicionar_texto(self, caminho: str, texto: str, encoding: str = "utf-8") -> str:
        return self.adicionar_bytes(caminho, str(texto).encode(encoding))

    def adicionar_json(self, caminho: str, obj: Any, indent: int = 2) -> str:
        conteudo = json.dumps(obj, ensure_ascii=False, indent=indent, default=str)
        return self.adicionar_texto(caminho, conteudo)

    def adicionar_csv(self, caminho: str, df: pd.DataFrame) -> str:
        norm = self._normalizar_caminho(caminho)
        if not norm.lower().endswith(".csv"):
            norm = f"{norm}.csv"
        return self.adicionar_bytes(norm, dataframe_para_csv_bytes(df, self.cfg_plot))

    def adicionar_figura(
        self,
        caminho_sem_ext: str,
        fig: Figure,
        *,
        fechar: bool = True,
        capturar_erro: bool = False,
    ) -> Optional[str]:
        self._garantir_aberto()
        base = self._normalizar_caminho(caminho_sem_ext)
        for ext_known in (".png", ".pdf", ".svg", ".tiff"):
            if base.lower().endswith(ext_known):
                base = base[: -len(ext_known)]
                break
        try:
            raw, ext = figura_para_bytes(fig, self.cfg_plot)
            return self.adicionar_bytes(f"{base}.{ext}", raw)
        except Exception as exc:  # noqa: BLE001
            if capturar_erro:
                self.registrar_aviso(f"Figura '{base}': {type(exc).__name__}: {exc}")
                return None
            raise
        finally:
            if fechar:
                plt.close(fig)

    def registrar_aviso(self, mensagem: str) -> None:
        msg = str(mensagem).strip()
        if msg:
            self._avisos.append(msg)

    def registrar_arquivo_externo(self, caminho: str) -> None:
        """Registra no manifesto um caminho escrito diretamente via `self.zipfile`."""
        norm = self._normalizar_caminho(caminho)
        if norm not in self._arquivos:
            self._arquivos.append(norm)

    def fechar(self) -> None:
        """Fecha o arquivo `.zip` em memória de forma segura e idempotente."""
        if not self._finalizado:
            try:
                self._zf.close()
            finally:
                self._finalizado = True

    def __enter__(self) -> "PacoteExportacaoZip":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.fechar()

    def finalizar(self, *, incluir_manifesto: bool = True) -> bytes:
        if self._finalizado:
            return self._buffer.getvalue()
        try:
            if self._avisos and "LEIAME.txt" not in self._arquivos:
                self.adicionar_texto(
                    "LEIAME.txt",
                    "Avisos durante a geração do pacote:\n" + "\n".join(f"- {a}" for a in self._avisos) + "\n",
                )
            if incluir_manifesto:
                manifesto = {
                    "gerado_em": datetime.now().isoformat(timespec="seconds"),
                    "preset": {
                        "id": self.cfg_plot.get("preset_id", "sidebar_global"),
                        "nome": self.cfg_plot.get("preset_nome", "Padrão Global (Barra Lateral)"),
                        "palette_id": self.cfg_plot.get("palette_id", "origin_classico"),
                    },
                    "estilo": {
                        "export_fmt": str(self.cfg_plot.get("export_fmt", "PNG")).upper(),
                        "export_dpi": int(self.cfg_plot.get("export_dpi", 300)),
                        "fig_w": float(self.cfg_plot.get("fig_w", 7.8)),
                        "fig_h": float(self.cfg_plot.get("fig_h", 5.5)),
                        "font_family": self.cfg_plot.get("font_family", "sans-serif"),
                        "usar_virgula": bool(self.cfg_plot.get("usar_virgula", True)),
                        "csv_br": bool(self.cfg_plot.get("csv_br", False)),
                        "transparent_bg": bool(self.cfg_plot.get("transparent_bg", False)),
                    },
                    "metadados": self.metadados,
                    "n_arquivos": len(self._arquivos) + 1,
                    "arquivos": self._arquivos + ["MANIFEST.json"],
                    "avisos": list(self._avisos),
                }
                self.adicionar_json("MANIFEST.json", manifesto)
        finally:
            self.fechar()
        return self._buffer.getvalue()


def empacotar_zip_em_memoria(
    cfg_plot: Mapping[str, Any],
    *,
    tabelas: Optional[Mapping[str, pd.DataFrame]] = None,
    figuras: Optional[Mapping[str, Figure]] = None,
    arquivos_texto: Optional[Mapping[str, str]] = None,
    metadados: Optional[Mapping[str, Any]] = None,
    avisos: Optional[Sequence[str]] = None,
    preset_id: Optional[str] = None,
    fechar_figuras: bool = True,
) -> bytes:
    """
    Atalho funcional para gerar um arquivo `.zip` em memória (`bytes`) a partir
    de tabelas DataFrame, figuras Matplotlib e arquivos de texto auxiliares.
    """
    figs_abertas = [fig for fig in (figuras or {}).values() if fig is not None]
    try:
        with PacoteExportacaoZip(cfg_plot, preset_id=preset_id, metadados=metadados) as pacote:
            for nome_tab, df in (tabelas or {}).items():
                if df is not None:
                    pacote.adicionar_csv(nome_tab, df)
            for nome_fig, fig in (figuras or {}).items():
                if fig is not None:
                    pacote.adicionar_figura(nome_fig, fig, fechar=fechar_figuras)
            for nome_txt, conteudo in (arquivos_texto or {}).items():
                pacote.adicionar_texto(nome_txt, conteudo)
            for av in (avisos or ()):
                pacote.registrar_aviso(av)
            return pacote.finalizar(incluir_manifesto=True)
    finally:
        if fechar_figuras:
            for fig in figs_abertas:
                plt.close(fig)
