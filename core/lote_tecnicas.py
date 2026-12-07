# -*- coding: utf-8 -*-
"""
core/lote_tecnicas.py
Fachada fina de descoberta dinâmica e retrocompatibilidade para o Processamento em Lote.

Cada técnica oficial expõe diretamente `get_batch_spec()` em `addons/addon_*.py`
reaproveitando suas próprias funções puras (Camada 1) e esquema declarativo `ParametroLote`.
Este módulo apenas descobre os add-ons oficiais quando o catálogo não vem pré-publicado
pelo `app.py` e mantém aliases de compatibilidade para testes legados.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from core.lote import (
    MARCADORES_CONJUNTA,
    SubResultado,
    TecnicaLote,
    aplicar_titulo_se_houver,
    descobrir_tecnicas_lote,
    gerar_figura_grupo_tecnica,
    media_de_subresultados,
    por_arquivo_e_media,
    rotulo_serie_grupo,
)
from core.parsers import OpcoesParser

BASE_DIR = Path(__file__).resolve().parent.parent

ADDON_IV = "addon_iv_dc"
ADDON_IT = "addon_it_transiente"
ADDON_EIS = "addon_eis_solartron"
ADDON_ZVIEW = "addon_zview_preditor"
ADDON_UVVIS = "addon_uvvis"
ADDON_EIS_QUANTITATIVO = "addon_eis_quantitativo"
ADDON_IMPEDANCIA = "addon_impedancia_solartron"

# Reexportações internas legadas (helpers genéricos agora vivem em core/lote.py)
_media_de_subresultados = media_de_subresultados
_por_arquivo_e_media = por_arquivo_e_media
_rotulo_serie = rotulo_serie_grupo
_aplicar_titulo_se_houver = aplicar_titulo_se_houver

_MAPA_CONSTANTES_ADDON: Dict[str, Tuple[str, str]] = {
    "IV_MODOS": (ADDON_IV, "IV_MODOS"),
    "IV_ROTULO_MODO": (ADDON_IV, "IV_ROTULO_MODO"),
    "IV_PARAMETROS": (ADDON_IV, "IV_PARAMETROS"),
    "IT_DRIFTS": (ADDON_IT, "IT_DRIFTS"),
    "IT_CRITERIOS_TREC": (ADDON_IT, "IT_CRITERIOS_TREC"),
    "IT_UNIDADES_I": (ADDON_IT, "IT_UNIDADES_I"),
    "IT_UNIDADES_T": (ADDON_IT, "IT_UNIDADES_T"),
    "IT_MODOS_CICLOS": (ADDON_IT, "IT_MODOS_CICLOS"),
    "IT_PARAMETROS": (ADDON_IT, "IT_PARAMETROS"),
    "EIS_PARAMETROS": (ADDON_EIS, "EIS_PARAMETROS"),
    "EIS_EEC_PARAMETROS": (ADDON_EIS_QUANTITATIVO, "EIS_EEC_PARAMETROS"),
    "ZV_PESOS": (ADDON_ZVIEW, "ZV_PESOS"),
    "ZV_INDUTORES": (ADDON_ZVIEW, "ZV_INDUTORES"),
    "ZV_PARAMETROS": (ADDON_ZVIEW, "ZV_PARAMETROS"),
    "UV_TRANSICOES": (ADDON_UVVIS, "UV_TRANSICOES"),
    "UV_ROTULO_TRANSICAO": (ADDON_UVVIS, "UV_ROTULO_TRANSICAO"),
    "UV_ROTULO_AJUSTE": (ADDON_UVVIS, "UV_ROTULO_AJUSTE"),
    "UV_ROTULO_BASE": (ADDON_UVVIS, "UV_ROTULO_BASE"),
    "UV_PARAMETROS": (ADDON_UVVIS, "UV_PARAMETROS"),
    "IMPEDANCIA_LOTE_PARAMETROS": (ADDON_IMPEDANCIA, "IMPEDANCIA_LOTE_PARAMETROS"),
}


def _modulo_addon(stem: str) -> Any:
    """Retorna o módulo `addons.<stem>` já carregado ou importa-o sob demanda."""
    nome_mod = f"addons.{stem}"
    mod = sys.modules.get(nome_mod)
    if mod is not None:
        return mod

    caminho = BASE_DIR / "addons" / f"{stem}.py"
    if not caminho.exists():
        raise RuntimeError(f"Add-on '{stem}.py' não encontrado em {caminho.parent}.")

    spec = importlib.util.spec_from_file_location(nome_mod, str(caminho))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Não foi possível carregar '{stem}.py'.")

    mod = importlib.util.module_from_spec(spec)
    sys.modules[nome_mod] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(nome_mod, None)
        raise
    return mod


def __getattr__(name: str) -> Any:
    if name in _MAPA_CONSTANTES_ADDON:
        stem, attr = _MAPA_CONSTANTES_ADDON[name]
        return getattr(_modulo_addon(stem), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ==============================================================================
# WRAPPERS FINOS DE RETROCOMPATIBILIDADE PARA TESTES LEGADOS
# ==============================================================================
def _iv_parsear(conteudo: bytes, nome: str, opcoes: OpcoesParser, params: Dict[str, Any]) -> Any:
    return _modulo_addon(ADDON_IV)._iv_lote_parsear(conteudo, nome, opcoes, params)


def _iv_calcular(grupo: Any, params: Dict[str, Any]) -> Any:
    return _modulo_addon(ADDON_IV)._iv_lote_calcular(grupo, params)


def _uv_para_tauc(wl: Any, absorb: Any, gamma: float = 2.0, espessura_nm: Optional[float] = None) -> Any:
    return _modulo_addon(ADDON_UVVIS).converter_para_tauc_uvvis(
        wl, absorb, gamma_exp=gamma, espessura_nm=espessura_nm
    )


def _clonar_analise_com_rotulo(an: Any, amostra: str, condicao: Optional[str] = None) -> Any:
    return _modulo_addon(ADDON_EIS_QUANTITATIVO)._clonar_analise_com_rotulo(
        an, amostra, condicao=condicao
    )


# ==============================================================================
# DESCOBERTA DINÂMICA DAS TÉCNICAS OFICIAIS
# ==============================================================================
def construir_tecnicas() -> Dict[str, TecnicaLote]:
    """Descobre dinamicamente as especificações `get_batch_spec()` em `addons/*.py`."""
    pasta_addons = BASE_DIR / "addons"
    modulos = []
    for caminho in sorted(pasta_addons.glob("*.py")):
        if caminho.name.startswith("_") or caminho.stem == "addon_lote_amostras":
            continue
        try:
            modulos.append(_modulo_addon(caminho.stem))
        except Exception:  # noqa: BLE001 - falha em um add-on não pode abortar a descoberta dinâmica
            continue
    catalogo, _ = descobrir_tecnicas_lote(modulos)
    return catalogo


def gerar_figura_grupo(
    tid: str,
    series: Sequence[Tuple[str, SubResultado]],
    id_saida: str,
    cfg_plot: dict,
    tecnicas: Optional[Dict[str, TecnicaLote]] = None,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Any:
    """Despacha geração de figura conjunta para a técnica selecionada."""
    if not series:
        raise ValueError("Nenhuma série disponível para gerar o gráfico conjunto.")
    catalogo = tecnicas or construir_tecnicas()
    if tid not in catalogo:
        raise KeyError(f"Técnica '{tid}' não encontrada no catálogo ativo.")
    return gerar_figura_grupo_tecnica(
        catalogo[tid],
        series,
        id_saida,
        cfg_plot,
        rotulos_custom=rotulos_custom,
        titulo_custom=titulo_custom,
    )
