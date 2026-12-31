# -*- coding: utf-8 -*-
"""
core/i18n.py
Fundação de internacionalização (i18n) 100% headless do Lab Suite.

Carrega dicionários JSON hierárquicos de `locales/<lang>.json` com cache em memória
e fallback seguro (`lang` -> `pt_br` -> chave original), sem importar `streamlit`.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Mapping, Tuple

DEFAULT_LOCALE: str = "pt_br"
SUPPORTED_LOCALES: Tuple[str, ...] = ("pt_br", "en", "es", "fr", "ru")
LOCALE_LABELS: Dict[str, str] = {
    "pt_br": "Português (BR)",
    "en": "English",
    "es": "Español",
    "fr": "Français",
    "ru": "Русский",
}
LOCALES_DIR: Path = Path(__file__).resolve().parent.parent / "locales"

__all__ = [
    "DEFAULT_LOCALE",
    "LOCALES_DIR",
    "LOCALE_LABELS",
    "SUPPORTED_LOCALES",
    "clear_locale_cache",
    "get_locale_label",
    "load_locale",
    "normalize_locale",
    "t",
    "translate_addon_title",
]


def normalize_locale(lang: Any) -> str:
    """Normaliza um código de idioma (ex.: `'pt-BR'` -> `'pt_br'`) com fallback seguro."""
    if isinstance(lang, str):
        limpo = lang.strip().lower().replace("-", "_")
        if limpo in SUPPORTED_LOCALES:
            return limpo
    return DEFAULT_LOCALE


def get_locale_label(lang: str) -> str:
    """Retorna o rótulo legível do idioma informado."""
    loc = normalize_locale(lang)
    return LOCALE_LABELS.get(loc, str(lang))


def _flatten_catalog(dados: Mapping[str, Any], prefixo: str = "") -> Dict[str, str]:
    """Achata um dicionário JSON hierárquico em chaves pontuadas (`namespace.subchave`)."""
    flat: Dict[str, str] = {}
    for chave_raw, valor in dados.items():
        chave_str = str(chave_raw).strip()
        if not chave_str:
            continue
        chave_completa = f"{prefixo}.{chave_str}" if prefixo else chave_str
        if isinstance(valor, Mapping):
            flat.update(_flatten_catalog(valor, chave_completa))
        elif isinstance(valor, str):
            flat[chave_completa] = valor
    return flat


@functools.lru_cache(maxsize=16)
def load_locale(lang: str) -> Mapping[str, str]:
    """Lê e cacheia o catálogo achatado de `locales/<lang>.json` (somente leitura)."""
    loc = normalize_locale(lang)
    caminho = LOCALES_DIR / f"{loc}.json"
    try:
        if not caminho.is_file():
            return MappingProxyType({})
        bruto = json.loads(caminho.read_text(encoding="utf-8"))
        if not isinstance(bruto, Mapping):
            return MappingProxyType({})
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return MappingProxyType({})
    return MappingProxyType(_flatten_catalog(bruto))


def clear_locale_cache() -> None:
    """Limpa o cache em memória dos catálogos de idioma."""
    load_locale.cache_clear()


def t(key: str, lang: str = DEFAULT_LOCALE, **kwargs: Any) -> str:
    """
    Traduz `key` para `lang` com fallback seguro (`lang` -> `pt_br` -> `key`).
    Nunca lança exceção por chave ausente, idioma inválido ou erro de formatação.
    """
    if not isinstance(key, str) or not key:
        return "" if key is None else str(key)

    loc = normalize_locale(lang)
    catalogo = load_locale(loc)
    template = catalogo.get(key)
    if template is None and loc != DEFAULT_LOCALE:
        template = load_locale(DEFAULT_LOCALE).get(key)
    if template is None:
        template = key

    if not kwargs:
        return template
    try:
        return template.format(**kwargs)
    except Exception:
        return template


def _extrair_stem_addon(module_name: str) -> str:
    nome = str(module_name or "").strip()
    if not nome:
        return ""
    if nome.lower().endswith(".py"):
        nome = nome[:-3]
    if "." in nome:
        nome = nome.rsplit(".", 1)[-1]
    return nome.strip()


def translate_addon_title(
    module_name: str,
    default_title: str,
    lang: str = DEFAULT_LOCALE,
) -> str:
    """
    Resolve o título traduzido de um add-on pela chave opcional `addons.<stem>.title`,
    com fallback para `pt_br` e depois para `default_title` sem alterar `addons/*.py`.
    """
    stem = _extrair_stem_addon(module_name)
    if not stem:
        return default_title

    chave = f"addons.{stem}.title"
    loc = normalize_locale(lang)
    valor = load_locale(loc).get(chave)
    if valor is None and loc != DEFAULT_LOCALE:
        valor = load_locale(DEFAULT_LOCALE).get(chave)
    if valor is None or not valor.strip():
        return default_title
    return valor
