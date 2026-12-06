# -*- coding: utf-8 -*-
"""
core/ui_theme.py
Persistência local de preferências (.lab_suite_prefs.json), temas trocáveis
(Lab Dark / Preto Clássico / Lab Light / Brasil) via CSS com seletores estáveis e cabeçalho da barra lateral.
"""

from __future__ import annotations

import base64
import functools
import html
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import streamlit as st

TEMA_DARK = "lab_dark"
TEMA_CLASSIC_DARK = "classic_dark"
TEMA_LIGHT = "lab_light"
TEMA_BRASIL = "brasil"
TEMAS_VALIDOS = (TEMA_DARK, TEMA_CLASSIC_DARK, TEMA_LIGHT, TEMA_BRASIL)
ROTULOS_TEMAS: Dict[str, str] = {
    TEMA_DARK: "Lab Dark",
    TEMA_CLASSIC_DARK: "Preto Clássico",
    TEMA_LIGHT: "Lab Light",
    TEMA_BRASIL: "🇧🇷 Brasil",
}

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
PREFS_PATH_PADRAO = RAIZ_PROJETO / ".lab_suite_prefs.json"
ICONE_PADRAO = RAIZ_PROJETO / "assets" / "icons" / "lab_suite.ico"


def normalizar_tema(tema: Any) -> str:
    """Retorna um identificador de tema válido (`lab_dark`, `classic_dark`, `lab_light` ou `brasil`; padrão `lab_dark`)."""
    if isinstance(tema, str):
        limpo = tema.strip().lower()
        if limpo in TEMAS_VALIDOS:
            return limpo
    return TEMA_DARK


def sanitizar_preferencias(dados: Any) -> Dict[str, Any]:
    """Normaliza preferências para tipos simples válidos (`theme`, `enabled_community_addons`)."""
    if not isinstance(dados, Mapping):
        return {"theme": TEMA_DARK, "enabled_community_addons": []}

    tema = normalizar_tema(dados.get("theme"))
    bruto_lista = dados.get("enabled_community_addons", [])
    habilitados: List[str] = []
    vistos = set()

    if isinstance(bruto_lista, (list, tuple, set)):
        for item in bruto_lista:
            if isinstance(item, str):
                nome = item.strip()
                if nome and nome not in vistos:
                    vistos.add(nome)
                    habilitados.append(nome)

    return {
        "theme": tema,
        "enabled_community_addons": habilitados,
    }


def carregar_preferencias(caminho: Optional[Path] = None) -> Dict[str, Any]:
    """Lê preferências locais com fallback limpo se o arquivo estiver ausente ou corrompido."""
    alvo = Path(caminho) if caminho is not None else PREFS_PATH_PADRAO
    try:
        if not alvo.is_file():
            return sanitizar_preferencias(None)
        texto = alvo.read_text(encoding="utf-8")
        if not texto.strip():
            return sanitizar_preferencias(None)
        dados = json.loads(texto)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return sanitizar_preferencias(None)
    return sanitizar_preferencias(dados)


def salvar_preferencias(prefs: Mapping[str, Any], caminho: Optional[Path] = None) -> bool:
    """Persiste preferências locais em UTF-8 usando gravação atômica temporária."""
    alvo = Path(caminho) if caminho is not None else PREFS_PATH_PADRAO
    limpas = sanitizar_preferencias(prefs)
    conteudo = json.dumps(limpas, ensure_ascii=False, indent=2) + "\n"
    tmp_path = alvo.with_name(f".{alvo.name}.tmp.{os.getpid()}")

    try:
        alvo.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(conteudo, encoding="utf-8")
        os.replace(tmp_path, alvo)
        return True
    except OSError:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        try:
            alvo.write_text(conteudo, encoding="utf-8")
            return True
        except OSError:
            return False


def obter_tokens_tema(tema: str) -> Dict[str, str]:
    """Retorna a paleta de tokens CSS do tema selecionado."""
    tema_id = normalizar_tema(tema)
    if tema_id == TEMA_LIGHT:
        return {
            "id": TEMA_LIGHT,
            "color_scheme": "light",
            "bg": "#F8FAFC",
            "surface": "#FFFFFF",
            "elevated": "#F1F5F9",
            "input_bg": "#FFFFFF",
            "border": "rgba(15, 23, 42, 0.12)",
            "border_strong": "rgba(15, 23, 42, 0.22)",
            "text": "#0F172A",
            "muted": "#475569",
            "accent": "#06B6D4",
            "accent_2": "#38BDF8",
            "accent_text": "#0284C7",
            "accent_contrast": "#0B1220",
            "accent_soft": "rgba(6, 182, 212, 0.12)",
            "header_bg": "rgba(248, 250, 252, 0.88)",
            "shadow": "0 1px 3px rgba(15, 23, 42, 0.06)",
        }

    if tema_id == TEMA_CLASSIC_DARK:
        return {
            "id": TEMA_CLASSIC_DARK,
            "color_scheme": "dark",
            "bg": "#0E1117",
            "surface": "#161B22",
            "elevated": "#262730",
            "input_bg": "#1C1F26",
            "border": "rgba(250, 250, 250, 0.12)",
            "border_strong": "rgba(250, 250, 250, 0.24)",
            "text": "#FAFAFA",
            "muted": "#A3A8B8",
            "accent": "#06B6D4",
            "accent_2": "#38BDF8",
            "accent_text": "#38BDF8",
            "accent_contrast": "#0B1220",
            "accent_soft": "rgba(6, 182, 212, 0.12)",
            "header_bg": "rgba(14, 17, 23, 0.88)",
            "shadow": "0 2px 8px rgba(0, 0, 0, 0.45)",
        }

    if tema_id == TEMA_BRASIL:
        return {
            "id": TEMA_BRASIL,
            "color_scheme": "dark",
            "bg": "#062417",
            "surface": "#0B3623",
            "elevated": "#10452D",
            "input_bg": "#082C1D",
            "border": "rgba(250, 204, 21, 0.18)",
            "border_strong": "rgba(250, 204, 21, 0.34)",
            "text": "#F8FAFC",
            "muted": "#B7D7C7",
            "accent": "#FACC15",
            "accent_2": "#3B82F6",
            "accent_text": "#FACC15",
            "accent_contrast": "#052E16",
            "accent_soft": "rgba(250, 204, 21, 0.14)",
            "header_bg": "rgba(6, 36, 23, 0.88)",
            "shadow": "0 2px 8px rgba(2, 18, 11, 0.45)",
        }

    return {
        "id": TEMA_DARK,
        "color_scheme": "dark",
        "bg": "#0B1220",
        "surface": "#131C2E",
        "elevated": "#182338",
        "input_bg": "#0F172A",
        "border": "rgba(148, 163, 184, 0.16)",
        "border_strong": "rgba(148, 163, 184, 0.28)",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "accent": "#06B6D4",
        "accent_2": "#38BDF8",
        "accent_text": "#38BDF8",
        "accent_contrast": "#0B1220",
        "accent_soft": "rgba(6, 182, 212, 0.14)",
        "header_bg": "rgba(11, 18, 32, 0.86)",
        "shadow": "0 2px 8px rgba(2, 6, 23, 0.35)",
    }


def gerar_css_tema(tema: str) -> str:
    """Gera folha de estilo CSS limpa para os temas do Lab Suite sem afetar figuras Matplotlib."""
    t = obter_tokens_tema(tema)
    return f"""
:root {{
    color-scheme: {t["color_scheme"]};
    --background-color: {t["bg"]};
    --secondary-background-color: {t["surface"]};
    --text-color: {t["text"]};
    --primary-color: {t["accent"]};

    --ls-bg: {t["bg"]};
    --ls-surface: {t["surface"]};
    --ls-elevated: {t["elevated"]};
    --ls-input-bg: {t["input_bg"]};
    --ls-border: {t["border"]};
    --ls-border-strong: {t["border_strong"]};
    --ls-text: {t["text"]};
    --ls-muted: {t["muted"]};
    --ls-accent: {t["accent"]};
    --ls-accent-2: {t["accent_2"]};
    --ls-accent-text: {t["accent_text"]};
    --ls-accent-contrast: {t["accent_contrast"]};
    --ls-accent-soft: {t["accent_soft"]};
    --ls-header-bg: {t["header_bg"]};
    --ls-shadow: {t["shadow"]};
}}

html, body, .stApp, [data-testid="stAppViewContainer"] {{
    background-color: var(--ls-bg) !important;
    color: var(--ls-text) !important;
}}

[data-testid="stHeader"] {{
    background-color: var(--ls-header-bg) !important;
    backdrop-filter: blur(8px);
}}

[data-testid="stMainBlockContainer"],
.block-container {{
    padding-top: 1.4rem !important;
    padding-bottom: 2rem !important;
}}

footer,
[data-testid="stFooter"],
[data-testid="stDeployButton"],
.stAppDeployButton {{
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
}}

[data-testid="stSidebar"] {{
    background-color: var(--ls-surface) !important;
    border-right: 1px solid var(--ls-border) !important;
}}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
    padding-top: 1rem !important;
}}

[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4,
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] label,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {{
    color: var(--ls-text);
}}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {{
    color: var(--ls-muted) !important;
}}

/* Cabeçalho institucional na barra lateral */
.ls-brand-header {{
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.65rem 0.75rem;
    margin-bottom: 0.85rem;
    background: var(--ls-elevated);
    border: 1px solid var(--ls-border);
    border-left: 3px solid var(--ls-accent-2);
    border-radius: 10px;
    box-shadow: var(--ls-shadow);
}}

.ls-brand-icon {{
    width: 40px;
    height: 40px;
    border-radius: 8px;
    flex-shrink: 0;
    object-fit: contain;
}}

.ls-brand-title {{
    font-size: 1.05rem;
    font-weight: 700;
    line-height: 1.2;
    color: var(--ls-text);
}}

.ls-brand-sub {{
    font-size: 0.76rem;
    color: var(--ls-muted);
    margin-top: 0.1rem;
}}

/* Cards, métricas, expanders e contêineres */
[data-testid="stMetric"] {{
    background-color: var(--ls-surface) !important;
    border: 1px solid var(--ls-border) !important;
    border-radius: 10px !important;
    padding: 0.75rem 0.9rem !important;
    box-shadow: var(--ls-shadow);
}}

[data-testid="stMetricLabel"] p {{
    color: var(--ls-muted) !important;
}}

[data-testid="stMetricValue"] {{
    color: var(--ls-text) !important;
}}

[data-testid="stExpander"] {{
    background-color: var(--ls-surface) !important;
    border: 1px solid var(--ls-border) !important;
    border-radius: 10px !important;
    overflow: hidden;
}}

[data-testid="stVerticalBlockBorderWrapper"] {{
    border-radius: 10px !important;
    border-color: var(--ls-border) !important;
}}

/* Uploader com borda tracejada e realce em ciano no hover */
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--ls-surface) !important;
    border: 1.5px dashed var(--ls-border-strong) !important;
    border-radius: 10px !important;
    transition: border-color 0.18s ease, background-color 0.18s ease;
}}

[data-testid="stFileUploader"] section:hover,
[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: var(--ls-accent) !important;
    background-color: var(--ls-accent-soft) !important;
}}

/* Inputs e botões adaptados ao tema */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {{
    background-color: var(--ls-input-bg) !important;
    color: var(--ls-text) !important;
    border-color: var(--ls-border-strong) !important;
    border-radius: 8px !important;
}}

[data-testid="stButton"] button,
[data-testid="stDownloadButton"] button {{
    border-radius: 8px !important;
    border-color: var(--ls-border-strong) !important;
}}

[data-testid="stButton"] button:hover,
[data-testid="stDownloadButton"] button:hover {{
    border-color: var(--ls-accent) !important;
    color: var(--ls-accent-text) !important;
}}

[data-testid="stButton"] button[kind="primary"],
[data-testid="stButton"] button[data-testid="stBaseButton-primary"] {{
    background-color: var(--ls-accent) !important;
    color: var(--ls-accent-contrast) !important;
    border-color: var(--ls-accent) !important;
    font-weight: 600;
}}

[data-testid="stButton"] button[kind="primary"]:hover,
[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover {{
    filter: brightness(1.06);
    color: var(--ls-accent-contrast) !important;
}}

[data-testid="stToggle"] input:checked + div,
[data-baseweb="checkbox"] input[type="checkbox"]:checked + div {{
    background-color: var(--ls-accent) !important;
    border-color: var(--ls-accent) !important;
}}

[data-testid="stSlider"] [role="slider"] {{
    background-color: var(--ls-accent) !important;
    border-color: var(--ls-accent-contrast) !important;
}}

/* Abas principais e sub-abas */
[data-testid="stTabs"] [role="tablist"] {{
    gap: 0.25rem;
    border-bottom: 1px solid var(--ls-border);
}}

[data-testid="stTabs"] button[role="tab"] {{
    color: var(--ls-muted) !important;
    border-radius: 8px 8px 0 0 !important;
}}

[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
    color: var(--ls-accent-text) !important;
    border-bottom: 2px solid var(--ls-accent) !important;
}}

[data-testid="stAlert"] {{
    border-radius: 10px !important;
}}
"""


@functools.lru_cache(maxsize=4)
def _carregar_icone_base64_cacheado(caminho_str: str) -> Optional[str]:
    caminho = Path(caminho_str)
    if not caminho.is_file():
        return None
    try:
        if caminho.suffix.lower() == ".png":
            return base64.b64encode(caminho.read_bytes()).decode("ascii")
        from PIL import Image

        with Image.open(caminho) as img:
            rgba = img.convert("RGBA").resize((64, 64), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgba.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def carregar_icone_base64(caminho_icone: Optional[Path] = None) -> Optional[str]:
    """Converte o ícone do projeto para PNG em base64 (ou retorna None se indisponível)."""
    alvo = Path(caminho_icone) if caminho_icone is not None else ICONE_PADRAO
    return _carregar_icone_base64_cacheado(str(alvo))


def aplicar_tema(tema: str) -> str:
    """Injeta o CSS do tema escolhido no Streamlit e retorna o identificador normalizado."""
    tema_norm = normalizar_tema(tema)
    css = gerar_css_tema(tema_norm)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    return tema_norm


def render_cabecalho_sidebar(
    caminho_icone: Optional[Path] = None,
    titulo: str = "Lab Suite",
    subtitulo: str = "Suíte Analítica Modular",
) -> None:
    """Exibe ícone e marca compactos no topo da barra lateral."""
    b64 = carregar_icone_base64(caminho_icone)
    titulo_html = html.escape(titulo)
    sub_html = html.escape(subtitulo)
    if b64:
        icone_html = f'<img class="ls-brand-icon" src="data:image/png;base64,{b64}" alt="{titulo_html}" />'
    else:
        icone_html = ""

    st.sidebar.markdown(
        (
            '<div class="ls-brand-header">'
            f"{icone_html}"
            "<div>"
            f'<div class="ls-brand-title">{titulo_html}</div>'
            f'<div class="ls-brand-sub">{sub_html}</div>'
            "</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )
