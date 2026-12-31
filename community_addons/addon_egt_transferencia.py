# -*- coding: utf-8 -*-
"""
community_addons/addon_egt_transferencia.py
Módulo: Caracterização Elétrica de Transistores de Porta Eletrolítica (EGTs)
  - Leitura nativa de arquivos `.xls` (OLE2/BIFF) multi-aba do Keithley 4200
    (e fallback para `.xlsx`, `.csv`, `.txt`, `.dat`, `.tsv`)
  - Extração automática de metadados da aba `Settings` (quando presente) ou via nome do arquivo
  - Segmentação automática de varredura dupla (Ida vs. Volta) com vértice duplicado
  - Extração quantitativa fiel ao fluxo OriginLab:
      * Razão Ion/Ioff (filtrando zeros/NaN)
      * Subthreshold Swing (SS, mV/dec) estritamente após VGS(Ioff)
      * Tensão de Threshold (Vth, V) por extrapolação linear de sqrt(|IDS|)
      * Mobilidade de portadores no regime de saturação (μ·Ci e μ_sat em cm²/V·s)
      * Transcondutância máxima (gm,max, µS) via d|IDS|/dVGS (Savitzky-Golay opcional)
      * Análise completa de histerese (ΔVth, ΔV_meia em Imid, sentido CW/CCW)
  - Modos de trabalho: Comparação entre Amostras e Variação de VDS Dedicada
  - Gráficos OriginPro (Transferência Double-Y, Comparação de Figuras de Mérito,
    Legenda Isolada, Auditoria de Ajustes 1×3 e Evolução vs. VDS)
  - Integração opcional ao Relatório Consolidado (`core/resultados.py`) e exportação `.zip`
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.signal import savgol_filter

from core.addon_utils import (
    TabelaCarregada,
    executar_com_aviso_ui,
    exportar_resultados_zip,
    extrair_metadados_nome,
    extrair_stem_e_extensao,
    ler_tabela_flexivel,
    namespace_estado,
    render_botao_exportacao_zip,
    seletor_preset_ui,
    validar_colunas_tabela,
)
from core.i18n import DEFAULT_LOCALE, t
from core.parsers import OpcoesParser, ResultadoLeituraTabela, converter_serie_float
from core.plotting import aplicar_estilo_origin, botao_download_csv, botao_download_figura, fmt_cientifico, fmt_num
from core.presets_export import cor_da_paleta, estilo_serie_cfg, nome_seguro_arquivo
from core.ui import (
    ColetorResultados,
    cabecalho_secao,
    legenda_origin,
    linha_metricas,
    msg_aviso,
    msg_erro_leitura,
    msg_sem_dados,
    painel_entrada,
    sessao_resultados,
)
from core.upload_store import (
    obter_bool_sessao,
    obter_indice_opcao_sessao,
    obter_numero_sessao,
    restaurar_widgets_sem_default_sessao,
    salvar_param_sessao,
)

# ==============================================================================
# CONTRATO OBRIGATÓRIO DO ADD-ON (validado por app.py e tests/test_addon_contract.py)
# ==============================================================================
TITLE = "Transferência (EGTs)"
ICON = "⚡"
ORDER = 70

TEC_EGT = "EGT-Transferência"
ORIGEM_REGISTRO = "addon_egt_transferencia"

ALIASES_EGT: Dict[str, Tuple[str, ...]] = {
    "VGS": ("BaseV", "VGS", "Vg", "V_g", "Gate Voltage", "V_GS", "GateV"),
    "IDS": ("CollectorI", "IDS", "Id", "I_d", "Drain Current", "I_DS", "DrainI"),
    "VDS": ("CollectorV", "VDS", "Vd", "V_d", "Drain Voltage", "V_DS", "DrainV"),
    "IGS": ("BaseI", "IGS", "Ig", "I_g", "Gate Current", "I_GS", "GateI"),
}

_ABAS_AUXILIARES_IGNORAR = {"calc", "settings", "setting", "info", "summary", "readme", "notes"}
_RE_VDS_NOME = re.compile(r"vds[-_= ]*([+-]?\d+(?:[.,]\d+)?)\s*v?", re.IGNORECASE)
_TRAPZ_FN = getattr(np, "trapezoid", None) or getattr(np, "trapz")

_FATORES_COMPRIMENTO_M: Dict[str, float] = {
    "m": 1.0,
    "cm": 1e-2,
    "mm": 1e-3,
    "um": 1e-6,
    "µm": 1e-6,
    "μm": 1e-6,
}

_FATORES_CI_F_CM2: Dict[str, float] = {
    "F/cm²": 1.0,
    "F/cm2": 1.0,
    "µF/cm²": 1e-6,
    "uF/cm²": 1e-6,
    "µF/cm2": 1e-6,
    "uF/cm2": 1e-6,
    "μF/cm²": 1e-6,
    "nF/cm²": 1e-9,
    "nF/cm2": 1e-9,
}

OPCOES_LEGENDA_EGT: Tuple[Tuple[str, str], ...] = (
    ("lower right", "Inferior direita (interna)"),
    ("best", "Automática (interna)"),
    ("upper left", "Superior esquerda (interna)"),
    ("upper right", "Superior direita (interna)"),
    ("lower left", "Inferior esquerda (interna)"),
    ("fora_direita", "Externa à direita"),
    ("fora_acima", "Externa acima (colunas)"),
    ("fora_abaixo", "Externa abaixo (colunas)"),
    ("ocultar", "Ocultar legenda"),
)

MODOS_COMPARACAO_MERITO: Tuple[Tuple[str, str], ...] = (
    ("por_curva", "Por Curva (individual)"),
    ("amostra_x_vds", "Por Amostra × VDS (barras agrupadas)"),
    ("media_por_vds", "Média entre Amostras por VDS (média ± DP)"),
)

UNIDADES_COMPRIMENTO_W: Tuple[str, ...] = ("mm", "µm", "cm", "m")
UNIDADES_COMPRIMENTO_L: Tuple[str, ...] = ("µm", "mm", "cm", "m")

PRESETS_GEOMETRIA_EGT: Tuple[Tuple[str, str, Optional[Dict[str, Any]]], ...] = (
    ("personalizado", "Personalizado", None),
    (
        "ossila_ito_ide",
        "Ossila ITO Interdigitado (W = 30 mm × L = 50 µm | W/L = 600)",
        {
            "w": 30.0,
            "unidade_w": "mm",
            "l": 50.0,
            "unidade_l": "µm",
            "tipo_entrada": "direto",
            "n_canais": 1,
        },
    ),
)

OPCOES_ORIGEM_GEOMETRIA: Tuple[str, ...] = (
    "Nominal (desenho)",
    "Medida (microscopia)",
)


# ==============================================================================
# CAMADA 1: DATACLASSES E FUNÇÕES PURAS (testáveis no pytest sem Streamlit)
# ==============================================================================
@dataclass(frozen=True)
class CurvaEGTCarregada:
    """Representa uma curva de transferência individual carregada de um arquivo/aba."""

    arquivo: str
    amostra: str
    aba: str
    vds: Optional[float]
    df: pd.DataFrame
    colunas_mapeadas: Dict[str, Optional[str]] = field(default_factory=dict)
    metadados_settings: Dict[str, str] = field(default_factory=dict)
    rotulo_padrao: str = ""
    avisos: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ArquivoEGTCarregado:
    """Resultado completo da leitura de um arquivo Keithley 4200 ou tabular."""

    nome_arquivo: str
    formato: str
    curvas: Tuple[CurvaEGTCarregada, ...]
    abas_ignoradas: Tuple[str, ...] = ()
    settings_por_aba: Dict[str, Dict[str, str]] = field(default_factory=dict)
    avisos: Tuple[str, ...] = ()
    meta_leitura: Optional[ResultadoLeituraTabela] = None


@dataclass(frozen=True)
class SegmentacaoVarredura:
    """Segmentação de varredura simples ou dupla (Ida e Volta)."""

    dupla: bool
    ida: pd.DataFrame
    volta: Optional[pd.DataFrame]
    vertice_duplicado: bool
    direcao_ida: float
    indice_inversao: Optional[int]


@dataclass(frozen=True)
class AjusteLinearRegiao:
    """Resultado de ajuste linear OLS em uma região específica (SS ou Vth)."""

    valor_parametro: float
    slope: float
    intercept: float
    r2: float
    vgs_min: float
    vgs_max: float
    n_pontos: int
    manual: bool = False
    aviso: Optional[str] = None


@dataclass(frozen=True)
class MobilidadeRamoEGT:
    """Parâmetros de mobilidade de portadores no regime de saturação."""

    slope_sqrt_ids: float
    w: Optional[float]
    l: Optional[float]
    unidade_w: str
    unidade_l: str
    raz_l_w: float
    ci_F_cm2: Optional[float]
    constante_cm2_F: float
    mu_ci_A_V2: float
    mu_sat_cm2_Vs: float
    aviso: Optional[str] = None
    n_canais: int = 1
    w_eff: Optional[float] = None
    razao_w_l: float = float("nan")
    alerta_l_maior_w: bool = False


@dataclass(frozen=True)
class ParametrosRamoEGT:
    """Parâmetros elétricos extraídos para um ramo (Ida ou Volta)."""

    trecho: str
    ion: float
    ioff: float
    vgs_ion: float
    vgs_ioff: float
    ion_ioff: float
    ss_ajuste: Optional[AjusteLinearRegiao]
    vth_ajuste: Optional[AjusteLinearRegiao]
    gm_max_uS: float
    vgs_gm_max: float
    vgs_ord: np.ndarray
    abs_ids_ord: np.ndarray
    log_ids_ord: np.ndarray
    sqrt_ids_ord: np.ndarray
    gm_uS_ord: np.ndarray
    avisos: Tuple[str, ...] = ()
    mobilidade: Optional[MobilidadeRamoEGT] = None


@dataclass(frozen=True)
class AnaliseHistereseEGT:
    """Métricas de histerese comparando Ida e Volta."""

    delta_vth_V: float
    delta_vth_mV: float
    delta_v_meia_V: float
    delta_v_meia_mV: float
    i_mid_A: float
    v_mid_ida: float
    v_mid_volta: float
    diff_log_medio: float
    area_log_V: float
    volta_acima_ida: Optional[bool]
    sentido: str
    aviso: Optional[str] = None


@dataclass(frozen=True)
class ResultadoCurvaEGT:
    """Resultado consolidado de uma curva EGT analisada."""

    curva: CurvaEGTCarregada
    rotulo: str
    tipo_canal: str
    segmentacao: SegmentacaoVarredura
    ida: ParametrosRamoEGT
    volta: Optional[ParametrosRamoEGT]
    histerese: Optional[AnaliseHistereseEGT]
    df_tratada: pd.DataFrame
    avisos: Tuple[str, ...] = ()
    w: Optional[float] = None
    l: Optional[float] = None
    ci_F_cm2: Optional[float] = None
    unidade_w: str = "mm"
    unidade_l: str = "mm"
    n_canais: int = 1
    w_eff: Optional[float] = None
    origem_geometria: str = "Nominal (desenho)"


def _normalizar_chave_aba_settings(nome: str) -> str:
    chave = re.sub(r"[^a-z0-9]+", "", str(nome or "").strip().casefold())
    if chave in ("initialrun", "initial", "run1"):
        return "data"
    return chave


def _limpar_celula_texto(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float):
        if math.isnan(val):
            return ""
        if val.is_integer():
            return str(int(val))
    return str(val).strip()


def _formatar_vds_curto(vds: float, usar_virgula: bool = True) -> str:
    if not np.isfinite(vds):
        return "—"
    if abs(vds - round(vds)) < 1e-6:
        casas = 1
    elif abs(vds * 10 - round(vds * 10)) < 1e-6:
        casas = 1
    else:
        casas = 2
    return fmt_num(float(vds), casas=casas, usar_virgula=usar_virgula)


def _rotulo_padrao_curva(amostra: str, aba: str, vds: Optional[float], usar_virgula: bool = True) -> str:
    if vds is not None and np.isfinite(vds):
        return f"{amostra} | VDS = {_formatar_vds_curto(vds, usar_virgula)} V"
    return f"{amostra} | {aba}"


def _inferir_vds_da_serie(serie_vds: Optional[pd.Series], meta_settings: Mapping[str, str]) -> Optional[float]:
    if serie_vds is not None:
        arr = pd.to_numeric(serie_vds, errors="coerce").to_numpy(dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size > 0:
            med = float(np.median(arr))
            med_round = round(med, 4)
            if abs(med - med_round) < 1e-5:
                return float(med_round)
            return med
    vds_txt = str(meta_settings.get("VDS Programado", "")).replace(",", ".").strip()
    if vds_txt:
        try:
            return float(vds_txt)
        except ValueError:
            pass
    return None


def extrair_metadados_settings_keithley(linhas: Sequence[Sequence[Any]]) -> Dict[str, Dict[str, str]]:
    """
    Extrai metadados úteis da aba `Settings` exportada pelo Keithley 4200
    (Test Name, Dual Sweep Mode, Step, Hold Time, Sweep Delay, Last Executed, etc.),
    indexados pelo nome normalizado do bloco (`data`, `append1`, `append2`, ...).
    """
    if not linhas:
        return {}

    linhas_str: List[List[str]] = [[_limpar_celula_texto(c) for c in row] for row in linhas]
    blocos: List[Tuple[str, List[List[str]]]] = []
    bloco_atual = "_global"
    linhas_bloco: List[List[str]] = []

    i = 0
    while i < len(linhas_str):
        row = linhas_str[i]
        c0 = row[0] if row else ""
        if c0.startswith("==="):
            if i + 2 < len(linhas_str) and (linhas_str[i + 2][0] if linhas_str[i + 2] else "").startswith("==="):
                if linhas_bloco:
                    blocos.append((bloco_atual, linhas_bloco))
                    linhas_bloco = []
                titulo_bloco = linhas_str[i + 1][0] if i + 1 < len(linhas_str) and linhas_str[i + 1] else "_global"
                bloco_atual = _normalizar_chave_aba_settings(titulo_bloco) or "_global"
                i += 3
                continue
        linhas_bloco.append(row)
        i += 1
    if linhas_bloco:
        blocos.append((bloco_atual, linhas_bloco))

    campos_simples = {
        "Test Name",
        "Mode",
        "Speed",
        "Sweep Delay",
        "Hold Time",
        "Site Coordinate",
        "Last Executed",
        "KTEI Version",
        "Execution Time",
    }
    campos_terminal = {
        "Dual Sweep Mode",
        "Step",
        "Start/Level",
        "Stop",
        "Number of Points",
        "Forcing Function",
    }

    resultado: Dict[str, Dict[str, str]] = {}
    for nome_bloco, rows in blocos:
        meta: Dict[str, str] = {}
        col_sweep: Optional[int] = None
        col_bias: Optional[int] = None

        # Primeira passagem: campos simples e identificação das colunas de Sweep e Bias
        for row in rows:
            if not row:
                continue
            chave = row[0]
            if chave in campos_simples and len(row) > 1 and row[1]:
                meta[chave] = row[1]
            elif chave == "Master/Slave":
                for c_idx in range(1, len(row)):
                    if row[c_idx].casefold() == "master":
                        col_sweep = c_idx
            elif chave == "Forcing Function":
                for c_idx in range(1, len(row)):
                    val_cf = row[c_idx].casefold()
                    if "sweep" in val_cf and col_sweep is None:
                        col_sweep = c_idx
                    if "bias" in val_cf and col_bias is None:
                        col_bias = c_idx

        # Segunda passagem: extrair configurações da coluna de varredura e bias
        for row in rows:
            if not row:
                continue
            chave = row[0]
            if chave in campos_terminal:
                if col_sweep is not None and col_sweep < len(row):
                    val = row[col_sweep]
                else:
                    cands = [c for c in row[1:] if c and c.upper() != "N/A"]
                    val = cands[-1] if cands else ""
                if val and val.upper() != "N/A":
                    meta[chave] = val
            if chave == "Start/Level" and col_bias is not None and col_bias < len(row):
                v_bias = row[col_bias]
                if v_bias and v_bias.upper() != "N/A":
                    meta["VDS Programado"] = v_bias

        if meta:
            resultado[nome_bloco] = meta

    return resultado


def _detectar_cabecalho_e_dataframe(linhas_brutas: Sequence[Sequence[Any]]) -> Optional[pd.DataFrame]:
    """Localiza a linha de cabeçalho em uma matriz de células (Excel) e monta um DataFrame limpo."""
    if not linhas_brutas:
        return None

    linhas = [list(r) for r in linhas_brutas if any(_limpar_celula_texto(c) != "" for c in r)]
    if len(linhas) < 2:
        return None

    idx_hdr = 0
    melhor_score = -1
    tokens_esperados = {
        "basev",
        "collectori",
        "collectorv",
        "basei",
        "vgs",
        "ids",
        "vds",
        "igs",
        "vg",
        "id",
        "vd",
        "ig",
        "gate voltage",
        "drain current",
    }

    for idx_r, row in enumerate(linhas[: min(10, len(linhas))]):
        textos = [_limpar_celula_texto(c) for c in row]
        nao_vazios = [t for t in textos if t != ""]
        if len(nao_vazios) < 2:
            continue
        score = sum(1 for t in nao_vazios if t.casefold() in tokens_esperados) * 10
        # Se a linha seguinte contém valores numéricos, reforça que idx_r é cabeçalho
        if idx_r + 1 < len(linhas):
            n_num_prox = sum(
                1
                for c in linhas[idx_r + 1]
                if isinstance(c, (int, float)) and not (isinstance(c, float) and math.isnan(c))
            )
            if n_num_prox >= 2:
                score += 5
        if score > melhor_score:
            melhor_score = score
            idx_hdr = idx_r

    hdr_raw = linhas[idx_hdr]
    dados_raw = linhas[idx_hdr + 1 :]
    n_cols = max(len(hdr_raw), max((len(r) for r in dados_raw), default=0))
    if n_cols < 2 or not dados_raw:
        return None

    cols: List[str] = []
    vistos: Dict[str, int] = {}
    for c_idx in range(n_cols):
        bruto = _limpar_celula_texto(hdr_raw[c_idx]) if c_idx < len(hdr_raw) else ""
        nome = bruto if bruto and not bruto.lower().startswith("unnamed") else f"Col_{c_idx + 1}"
        if nome in vistos:
            vistos[nome] += 1
            nome = f"{nome}_{vistos[nome]}"
        else:
            vistos[nome] = 1
        cols.append(nome)

    matriz = []
    for r in dados_raw:
        linha_pad = list(r) + [np.nan] * (n_cols - len(r))
        matriz.append(linha_pad[:n_cols])

    df = pd.DataFrame(matriz, columns=cols)
    # Remove colunas totalmente vazias
    cols_validas = []
    for c in df.columns:
        serie = df[c]
        tem_algo = serie.apply(lambda v: _limpar_celula_texto(v) != "").any()
        if tem_algo:
            cols_validas.append(c)
    df = df[cols_validas].dropna(how="all").reset_index(drop=True)
    return df if not df.empty else None


_RE_UNIDADE_CORRENTE_DELIM = re.compile(r"(?:[\(\[/]\s*)(m|u|µ|μ|n|p)a(?:\s*[\)\]]|\s*$)", re.IGNORECASE)
_RE_UNIDADE_CORRENTE_TOKEN = re.compile(r"(?:^|[\s_\-])(m|u|µ|μ|n|p)A(?:$|[\s_\-])")
_FATOR_CORRENTE_A: Dict[str, float] = {
    "m": 1e-3,
    "u": 1e-6,
    "µ": 1e-6,
    "μ": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
}
_RE_SUFIXO_UNIDADE_EGT = re.compile(r"\s*(?:\([^()]*\)|\[[^\[\]]*\])\s*$")


def _escala_corrente_para_A(nome_coluna: Optional[str]) -> float:
    """Detecta unidade de corrente no cabeçalho (`mA`, `µA`, `nA`, `pA`) e retorna fator para A."""
    if not nome_coluna:
        return 1.0
    txt = str(nome_coluna).strip()
    m = _RE_UNIDADE_CORRENTE_DELIM.search(txt)
    if m:
        pref = m.group(1)
        return _FATOR_CORRENTE_A.get(pref, _FATOR_CORRENTE_A.get(pref.lower(), 1.0))
    m_tok = _RE_UNIDADE_CORRENTE_TOKEN.search(txt)
    if m_tok:
        pref = m_tok.group(1)
        return _FATOR_CORRENTE_A.get(pref, _FATOR_CORRENTE_A.get(pref.lower(), 1.0))
    return 1.0


def _norm_token_egt(texto: str) -> str:
    return re.sub(r"[\s_\-\(\)\[\]\|]+", "", str(texto or "").strip().casefold())


def _limpar_base_coluna_egt(nome_coluna: str) -> str:
    sem_unid = _RE_SUFIXO_UNIDADE_EGT.sub("", str(nome_coluna or "").strip())
    return re.sub(r"\s*\|.*$", "", sem_unid).strip()


def _mapear_colunas_egt(colunas_numericas: Sequence[str]) -> Dict[str, Optional[str]]:
    """
    Mapeia `VGS`, `IDS`, `VDS` e `IGS` apenas sobre colunas numéricas, evitando falsos
    positivos de aliases curtos (`Id`, `Ig`, `Vg`, `Vd`) em `PointID`/`SampleID`/`Signal`.
    """
    cols = [str(c) for c in colunas_numericas]
    bases = {c: _limpar_base_coluna_egt(c) for c in cols}
    bases_low = {c: bases[c].casefold() for c in cols}
    bases_norm = {c: _norm_token_egt(bases[c]) for c in cols}
    bases_tok = {c: re.sub(r"[_\-]+", " ", bases[c]).casefold() for c in cols}

    usadas: set = set()
    resultado: Dict[str, Optional[str]] = {papel: None for papel in ALIASES_EGT}

    # Passada 1: igualdade exata (sem sufixo de unidade) — aliases específicos primeiro
    for papel, candidatos in ALIASES_EGT.items():
        cands_norm_long = [_norm_token_egt(a) for a in candidatos if len(_norm_token_egt(a)) >= 3]
        cands_low_long = [str(a).strip().casefold() for a in candidatos if len(_norm_token_egt(a)) >= 3]
        cands_norm_short = [_norm_token_egt(a) for a in candidatos if len(_norm_token_egt(a)) < 3]
        cands_low_short = [str(a).strip().casefold() for a in candidatos if len(_norm_token_egt(a)) < 3]

        encontrada: Optional[str] = None
        for c in cols:
            if c in usadas:
                continue
            if bases_low[c] in cands_low_long or bases_norm[c] in cands_norm_long:
                encontrada = c
                break
        if encontrada is None:
            for c in cols:
                if c in usadas:
                    continue
                if bases_low[c] in cands_low_short or bases_norm[c] in cands_norm_short:
                    encontrada = c
                    break
        if encontrada is not None:
            usadas.add(encontrada)
            resultado[papel] = encontrada

    # Passada 2: aliases longos (>= 3 chars) com fronteira de token
    for papel, candidatos in ALIASES_EGT.items():
        if resultado[papel] is not None:
            continue
        cands_long = [str(a).strip() for a in candidatos if len(_norm_token_egt(a)) >= 3]
        encontrada = None
        for c in cols:
            if c in usadas:
                continue
            tok_c = bases_tok[c]
            for alias in cands_long:
                alias_tok = re.sub(r"[_\-]+", " ", alias).casefold()
                if re.search(rf"(?:^|[^a-z0-9]){re.escape(alias_tok)}(?:$|[^a-z0-9])", tok_c):
                    encontrada = c
                    break
            if encontrada is not None:
                break
        if encontrada is not None:
            usadas.add(encontrada)
            resultado[papel] = encontrada

    # Passada 3: aliases curtos de 2 caracteres somente como token inicial isolado
    for papel, candidatos in ALIASES_EGT.items():
        if resultado[papel] is not None:
            continue
        cands_short = [str(a).strip().casefold() for a in candidatos if len(_norm_token_egt(a)) < 3]
        if not cands_short:
            continue
        encontrada = None
        for c in cols:
            if c in usadas:
                continue
            c_ini = c.strip().lstrip("|").strip().casefold()
            for alias_s in cands_short:
                if re.match(rf"^{re.escape(alias_s)}(?:$|[\s|\(\[\_/0-9\-])", c_ini):
                    encontrada = c
                    break
            if encontrada is not None:
                break
        if encontrada is not None:
            usadas.add(encontrada)
            resultado[papel] = encontrada

    return resultado


def _padronizar_df_aba_egt(
    df_raw: pd.DataFrame,
    *,
    arquivo: str,
    amostra: str,
    aba: str,
    meta_settings: Mapping[str, str],
    decimal: str = ".",
    usar_virgula_rotulo: bool = True,
) -> Optional[CurvaEGTCarregada]:
    """Converte colunas numéricas, mapeia aliases EGT e constrói `CurvaEGTCarregada`."""
    df_conv = pd.DataFrame(index=df_raw.index)
    cols_num: List[str] = []

    for col in df_raw.columns:
        nome = str(col).strip()
        if pd.api.types.is_numeric_dtype(df_raw[col]):
            s_num = pd.to_numeric(df_raw[col], errors="coerce").astype(float)
            if int(np.isfinite(s_num.to_numpy(dtype=float)).sum()) >= 3:
                df_conv[nome] = s_num
                cols_num.append(nome)
            else:
                df_conv[nome] = df_raw[col]
        else:
            s_num = converter_serie_float(df_raw[col], decimal=decimal)
            if int(np.isfinite(s_num.to_numpy(dtype=float)).sum()) >= 3:
                df_conv[nome] = s_num
                cols_num.append(nome)
            else:
                df_conv[nome] = df_raw[col].astype(str).str.strip()

    if len(cols_num) < 2:
        return None

    mapa = _mapear_colunas_egt(cols_num)
    if mapa.get("VGS") is None or mapa.get("IDS") is None:
        return None

    escala_ids = _escala_corrente_para_A(mapa["IDS"])
    df_out = pd.DataFrame()
    df_out["VGS"] = pd.to_numeric(df_conv[mapa["VGS"]], errors="coerce")
    df_out["IDS"] = pd.to_numeric(df_conv[mapa["IDS"]], errors="coerce") * escala_ids
    if mapa.get("VDS") is not None:
        df_out["VDS"] = pd.to_numeric(df_conv[mapa["VDS"]], errors="coerce")
    if mapa.get("IGS") is not None:
        escala_igs = _escala_corrente_para_A(mapa["IGS"])
        df_out["IGS"] = pd.to_numeric(df_conv[mapa["IGS"]], errors="coerce") * escala_igs

    mask_fin = np.isfinite(df_out["VGS"].to_numpy(dtype=float)) & np.isfinite(df_out["IDS"].to_numpy(dtype=float))
    df_out = df_out.loc[mask_fin].reset_index(drop=True)
    if len(df_out) < 5:
        return None

    vds_val = _inferir_vds_da_serie(df_out["VDS"] if "VDS" in df_out.columns else None, meta_settings)
    if vds_val is None:
        m_vds = _RE_VDS_NOME.search(arquivo)
        if m_vds:
            try:
                vds_val = float(m_vds.group(1).replace(",", "."))
            except ValueError:
                vds_val = None

    avisos: List[str] = []
    if "IGS" not in df_out.columns:
        avisos.append(f"Aba '{aba}': coluna de corrente de porta (IGS/BaseI) ausente.")

    rotulo = _rotulo_padrao_curva(amostra, aba, vds_val, usar_virgula=usar_virgula_rotulo)
    return CurvaEGTCarregada(
        arquivo=arquivo,
        amostra=amostra,
        aba=aba,
        vds=vds_val,
        df=df_out,
        colunas_mapeadas=mapa,
        metadados_settings=dict(meta_settings),
        rotulo_padrao=rotulo,
        avisos=tuple(avisos),
    )


def _aplicar_fallback_metadados_nome(
    nome_limpo: str,
    amostra_stem: str,
    settings_por_aba: Mapping[str, Mapping[str, str]],
) -> Tuple[str, Dict[str, str]]:
    """
    Usa `extrair_metadados_nome` do núcleo como fallback quando a aba `Settings`
    não estiver presente no arquivo carregado.
    """
    if settings_por_aba:
        return amostra_stem, {}
    meta_nome = extrair_metadados_nome(
        nome_limpo,
        tokens_ignorar=("xls", "xlsx", "csv", "txt", "dat", "tsv"),
    )
    amostra_inf = (meta_nome.amostra or "").strip() or amostra_stem
    meta_fb: Dict[str, str] = {
        "Origem Metadados": "Nome do arquivo",
        "Amostra Inferida": amostra_inf,
    }
    if meta_nome.condicao and meta_nome.condicao != "Padrão":
        meta_fb["Condição"] = meta_nome.condicao
    if meta_nome.parametros_nome:
        meta_fb["Parâmetros Nome"] = meta_nome.parametros_nome
    if meta_nome.data_iso:
        meta_fb["Data"] = meta_nome.data_iso
    return amostra_inf, meta_fb


def ler_arquivo_egt(
    conteudo_bytes: bytes,
    nome_arquivo: str = "dados.xls",
    *,
    opcoes: Optional[OpcoesParser] = None,
    usar_virgula_rotulo: bool = True,
) -> ArquivoEGTCarregado:
    """
    Lê arquivos do Keithley 4200 (`.xls` binário multi-aba ou `.xlsx`) e tabelas
    `.csv`/`.txt`/`.dat`/`.tsv`, ignorando abas vazias/auxiliares (`Calc`, `Settings`),
    extraindo metadados de `Settings` (ou do nome do arquivo quando ausente) e
    detectando VDS constante por aba.
    """
    if not conteudo_bytes or not conteudo_bytes.strip():
        raise ValueError(f"O arquivo '{nome_arquivo}' está vazio.")

    amostra_stem, ext = extrair_stem_e_extensao(nome_arquivo)
    nome_limpo = str(nome_arquivo or "").replace("\\", "/").split("/")[-1].strip() or "dados"

    if ext == "xls":
        if importlib.util.find_spec("xlrd") is None:
            raise ValueError(
                f"O arquivo '{nome_limpo}' está no formato `.xls` binário (Keithley 4200), mas a biblioteca "
                "`xlrd` não está instalada no ambiente. Instale com `pip install xlrd>=2.0.1` "
                "(ou execute `pip install -r requirements.txt`)."
            )
        import xlrd  # noqa: PLC0415

        try:
            wb = xlrd.open_workbook(file_contents=conteudo_bytes, logfile=io.StringIO())
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Falha ao abrir arquivo `.xls` '{nome_limpo}': {exc}") from exc

        settings_por_aba: Dict[str, Dict[str, str]] = {}
        for sh_name in wb.sheet_names():
            if sh_name.strip().casefold() == "settings":
                sh_set = wb.sheet_by_name(sh_name)
                linhas_set = [sh_set.row_values(r) for r in range(sh_set.nrows)]
                settings_por_aba = extrair_metadados_settings_keithley(linhas_set)
                break

        amostra_eff, meta_fb = _aplicar_fallback_metadados_nome(nome_limpo, amostra_stem, settings_por_aba)
        if not settings_por_aba and meta_fb:
            settings_por_aba = {"_arquivo": meta_fb}

        curvas: List[CurvaEGTCarregada] = []
        abas_ignoradas: List[str] = []
        avisos: List[str] = []

        for sh_name in wb.sheet_names():
            norm_name = sh_name.strip().casefold()
            if norm_name in _ABAS_AUXILIARES_IGNORAR:
                abas_ignoradas.append(sh_name)
                continue
            sh = wb.sheet_by_name(sh_name)
            if sh.nrows < 3 or sh.ncols < 2:
                abas_ignoradas.append(sh_name)
                continue

            linhas_sh = [sh.row_values(r) for r in range(sh.nrows)]
            df_raw = _detectar_cabecalho_e_dataframe(linhas_sh)
            if df_raw is None:
                abas_ignoradas.append(sh_name)
                avisos.append(f"Aba '{sh_name}' ignorada por não conter colunas reconhecíveis de VGS e IDS.")
                continue

            chave_set = _normalizar_chave_aba_settings(sh_name)
            meta_set = settings_por_aba.get(chave_set) or settings_por_aba.get("_global") or meta_fb
            curva = _padronizar_df_aba_egt(
                df_raw,
                arquivo=nome_limpo,
                amostra=amostra_eff,
                aba=sh_name,
                meta_settings=meta_set,
                decimal=".",
                usar_virgula_rotulo=usar_virgula_rotulo,
            )
            if curva is None:
                abas_ignoradas.append(sh_name)
                avisos.append(f"Aba '{sh_name}' ignorada por não conter colunas reconhecíveis de VGS e IDS.")
                continue

            curvas.append(curva)
            avisos.extend(curva.avisos)

        if not curvas:
            raise ValueError(
                f"Nenhuma aba de medida válida (com colunas VGS/BaseV e IDS/CollectorI) foi encontrada em '{nome_limpo}'."
            )

        return ArquivoEGTCarregado(
            nome_arquivo=nome_limpo,
            formato="xls",
            curvas=tuple(curvas),
            abas_ignoradas=tuple(abas_ignoradas),
            settings_por_aba=settings_por_aba,
            avisos=tuple(dict.fromkeys(avisos)),
            meta_leitura=None,
        )

    if ext == "xlsx":
        if importlib.util.find_spec("openpyxl") is None:
            raise ValueError(
                f"O arquivo '{nome_limpo}' está no formato `.xlsx`, mas `openpyxl` não está instalado. "
                "Exporte como `.xls` (Keithley) ou `.csv`, ou instale `openpyxl`."
            )
        import openpyxl  # noqa: PLC0415

        try:
            wb = openpyxl.load_workbook(io.BytesIO(conteudo_bytes), data_only=True, read_only=True)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Falha ao abrir arquivo `.xlsx` '{nome_limpo}': {exc}") from exc

        try:
            sheet_names = list(wb.sheetnames)
            settings_por_aba = {}
            for sh_name in sheet_names:
                if sh_name.strip().casefold() == "settings":
                    ws_set = wb[sh_name]
                    linhas_set = [list(r) for r in ws_set.iter_rows(values_only=True)]
                    settings_por_aba = extrair_metadados_settings_keithley(linhas_set)
                    break

            amostra_eff, meta_fb = _aplicar_fallback_metadados_nome(nome_limpo, amostra_stem, settings_por_aba)
            if not settings_por_aba and meta_fb:
                settings_por_aba = {"_arquivo": meta_fb}

            curvas = []
            abas_ignoradas = []
            avisos = []
            for sh_name in sheet_names:
                if sh_name.strip().casefold() in _ABAS_AUXILIARES_IGNORAR:
                    abas_ignoradas.append(sh_name)
                    continue
                ws = wb[sh_name]
                linhas_ws = [list(r) for r in ws.iter_rows(values_only=True)]
                df_raw = _detectar_cabecalho_e_dataframe(linhas_ws)
                if df_raw is None:
                    abas_ignoradas.append(sh_name)
                    tem_conteudo = any(any(_limpar_celula_texto(c) != "" for c in r) for r in linhas_ws)
                    if tem_conteudo:
                        avisos.append(f"Aba '{sh_name}' ignorada por não conter colunas reconhecíveis de VGS e IDS.")
                    continue
                chave_set = _normalizar_chave_aba_settings(sh_name)
                meta_set = settings_por_aba.get(chave_set) or settings_por_aba.get("_global") or meta_fb
                curva = _padronizar_df_aba_egt(
                    df_raw,
                    arquivo=nome_limpo,
                    amostra=amostra_eff,
                    aba=sh_name,
                    meta_settings=meta_set,
                    decimal=".",
                    usar_virgula_rotulo=usar_virgula_rotulo,
                )
                if curva is None:
                    abas_ignoradas.append(sh_name)
                    avisos.append(f"Aba '{sh_name}' ignorada por não conter colunas reconhecíveis de VGS e IDS.")
                    continue
                curvas.append(curva)
                avisos.extend(curva.avisos)
        finally:
            wb.close()

        if not curvas:
            raise ValueError(f"Nenhuma aba de medida válida com VGS e IDS encontrada em '{nome_limpo}'.")

        return ArquivoEGTCarregado(
            nome_arquivo=nome_limpo,
            formato="xlsx",
            curvas=tuple(curvas),
            abas_ignoradas=tuple(abas_ignoradas),
            settings_por_aba=settings_por_aba,
            avisos=tuple(dict.fromkeys(avisos)),
            meta_leitura=None,
        )

    # Fallback tabular (.csv, .txt, .dat, .tsv) usando core/addon_utils.py
    tab: TabelaCarregada = ler_tabela_flexivel(
        conteudo_bytes,
        nome_arquivo=nome_limpo,
        opcoes=opcoes,
        aliases_colunas=None,
        colunas_obrigatorias=(),
        min_linhas=5,
        min_colunas_numericas=2,
    )
    amostra_eff, meta_fb = _aplicar_fallback_metadados_nome(nome_limpo, amostra_stem, {})
    curva = _padronizar_df_aba_egt(
        tab.df,
        arquivo=nome_limpo,
        amostra=amostra_eff,
        aba="Dados",
        meta_settings=meta_fb,
        decimal=tab.meta_leitura.decimal_usado,
        usar_virgula_rotulo=usar_virgula_rotulo,
    )
    if curva is None:
        cols_disp = ", ".join(map(str, tab.df.columns))
        raise ValueError(
            f"Não foi possível extrair colunas VGS e IDS válidas de '{nome_limpo}'. "
            f"Colunas disponíveis: {cols_disp}."
        )

    return ArquivoEGTCarregado(
        nome_arquivo=nome_limpo,
        formato=ext or "txt",
        curvas=(curva,),
        abas_ignoradas=(),
        settings_por_aba={"_arquivo": meta_fb} if meta_fb else {},
        avisos=curva.avisos,
        meta_leitura=tab.meta_leitura,
    )


def segmentar_varredura(df: pd.DataFrame, col_vgs: str = "VGS") -> SegmentacaoVarredura:
    """
    Detecta automaticamente se a varredura é simples ou dupla (ida e volta),
    separando no ponto de inversão de `VGS` e tratando vértices duplicados
    sem criar `dVGS = 0` na derivada.
    """
    validar_colunas_tabela(df, [col_vgs], numericas=[col_vgs], min_pontos_validos=3, contexto="segmentação de varredura")
    df_limpo = df.copy()
    vgs_num = pd.to_numeric(df_limpo[col_vgs], errors="coerce")
    df_limpo = df_limpo.loc[np.isfinite(vgs_num.to_numpy(dtype=float))].reset_index(drop=True)
    df_limpo[col_vgs] = pd.to_numeric(df_limpo[col_vgs], errors="coerce").astype(float)

    v = df_limpo[col_vgs].to_numpy(dtype=float)
    n = len(v)
    if n < 3:
        raise ValueError("São necessários pelo menos 3 pontos válidos de VGS para segmentar a varredura.")

    dv = np.diff(v)
    passos_nz = np.abs(dv[np.abs(dv) > 1e-12])
    passo_med = float(np.median(passos_nz)) if passos_nz.size > 0 else 0.0
    tol_zero = max(1e-9, passo_med * 0.05)

    dv_sig = np.where(np.abs(dv) > tol_zero, np.sign(dv), 0.0)
    nz_indices = np.flatnonzero(dv_sig != 0.0)
    if nz_indices.size == 0:
        return SegmentacaoVarredura(
            dupla=False,
            ida=df_limpo,
            volta=None,
            vertice_duplicado=False,
            direcao_ida=1.0,
            indice_inversao=None,
        )

    # Direção inicial majoritária nos primeiros passos não-nulos
    primeiros = dv_sig[nz_indices[: min(5, nz_indices.size)]]
    direcao_ida = 1.0 if float(np.sum(primeiros)) >= 0.0 else -1.0

    # Localiza o extremo ao longo da direção inicial
    if direcao_ida > 0:
        v_ext = float(np.max(v))
    else:
        v_ext = float(np.min(v))

    idxs_ext = np.flatnonzero(np.abs(v - v_ext) <= tol_zero)
    # Bloco contíguo do primeiro platô de extremo (ou maior bloco)
    p_ini = int(idxs_ext[0])
    p_fim = p_ini
    while p_fim + 1 < n and abs(v[p_fim + 1] - v_ext) <= tol_zero:
        p_fim += 1

    span = float(np.max(v) - np.min(v))
    tem_ida = p_ini >= 2
    tem_volta = (n - 1 - p_fim) >= 2

    dupla = False
    if tem_ida and tem_volta and span > tol_zero:
        exc_ida = (v[p_ini] - v[0]) * direcao_ida
        exc_volta = (v[-1] - v[p_fim]) * (-direcao_ida)
        if exc_ida >= 0.2 * span and exc_volta >= 0.2 * span:
            dupla = True

    if not dupla:
        return SegmentacaoVarredura(
            dupla=False,
            ida=df_limpo,
            volta=None,
            vertice_duplicado=False,
            direcao_ida=direcao_ida,
            indice_inversao=None,
        )

    vertice_dup = p_fim > p_ini
    df_ida = df_limpo.iloc[: p_ini + 1].copy().reset_index(drop=True)
    df_volta = df_limpo.iloc[p_fim:].copy().reset_index(drop=True)

    return SegmentacaoVarredura(
        dupla=True,
        ida=df_ida,
        volta=df_volta,
        vertice_duplicado=vertice_dup,
        direcao_ida=direcao_ida,
        indice_inversao=p_ini,
    )


def _ajustar_ols(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Regressão linear simples (slope, intercept, R²) protegida contra variância zero."""
    if x.size < 2 or y.size < 2:
        raise ValueError("Regressão linear requer ao menos 2 pontos.")
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    dy = y - ym
    ss_xx = float(np.dot(dx, dx))
    if ss_xx <= 1e-24:
        raise ValueError("Variância nula em VGS na janela de ajuste.")
    slope = float(np.dot(dx, dy) / ss_xx)
    intercept = ym - slope * xm
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum(dy ** 2))
    if ss_tot <= 1e-30:
        r2 = 1.0 if ss_res <= 1e-30 else 0.0
    else:
        r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot))
    return slope, intercept, r2


def _buscar_janela_linear(
    v_sub: np.ndarray,
    y_sub: np.ndarray,
    *,
    janela: int,
    r2_min: float,
    dir_on: float,
    modo: str,
) -> Optional[AjusteLinearRegiao]:
    """
    Varre janelas contíguas após VGS(Ioff) e escolhe a região de maior inclinação
    na direção de ligação (`dir_on * slope > 0`) que satisfaça `R² >= r2_min`,
    com fallback para a janela de maior `R²` caso nenhuma atinja o limiar.
    """
    n = len(v_sub)
    if n < 3:
        return None
    w = max(3, min(int(janela), n))

    candidatos_validos: List[Tuple[float, float, float, float, float, float, int]] = []
    todos_candidatos: List[Tuple[float, float, float, float, float, float, int]] = []

    for i in range(0, n - w + 1):
        xw = v_sub[i : i + w]
        yw = y_sub[i : i + w]
        try:
            slope, intercept, r2 = _ajustar_ols(xw, yw)
        except ValueError:
            continue
        inclinacao_dir = dir_on * slope
        if inclinacao_dir <= 1e-12:
            continue
        vmin = float(np.min(xw))
        vmax = float(np.max(xw))
        item = (inclinacao_dir, r2, slope, intercept, vmin, vmax, w)
        todos_candidatos.append(item)
        if r2 >= float(r2_min):
            candidatos_validos.append(item)

    if not todos_candidatos:
        return None

    aviso: Optional[str] = None
    if candidatos_validos:
        # Maior inclinação na direção de condução (empate: maior R²)
        melhor = max(candidatos_validos, key=lambda c: (c[0], c[1]))
    else:
        # Fallback: maior R² (empate: maior inclinação)
        melhor = max(todos_candidatos, key=lambda c: (c[1], c[0]))
        aviso = f"Nenhuma janela atingiu R² ≥ {r2_min:.3f}; aplicado fallback pela janela de maior R² ({melhor[1]:.4f})."

    _, r2_m, slope_m, inter_m, vmin_m, vmax_m, n_pts = melhor
    if modo == "SS":
        valor = 1000.0 / abs(slope_m)
    else:
        valor = -inter_m / slope_m

    return AjusteLinearRegiao(
        valor_parametro=float(valor),
        slope=float(slope_m),
        intercept=float(inter_m),
        r2=float(r2_m),
        vgs_min=vmin_m,
        vgs_max=vmax_m,
        n_pontos=n_pts,
        manual=False,
        aviso=aviso,
    )


def _ajustar_regiao_manual(
    v_all: np.ndarray,
    y_all: np.ndarray,
    faixa: Tuple[float, float],
    *,
    modo: str,
    dir_on: Optional[float] = None,
) -> Optional[AjusteLinearRegiao]:
    v_lo, v_hi = min(float(faixa[0]), float(faixa[1])), max(float(faixa[0]), float(faixa[1]))
    mask = (v_all >= v_lo - 1e-9) & (v_all <= v_hi + 1e-9)
    if int(np.sum(mask)) < 2:
        return AjusteLinearRegiao(
            valor_parametro=float("nan"),
            slope=float("nan"),
            intercept=float("nan"),
            r2=float("nan"),
            vgs_min=v_lo,
            vgs_max=v_hi,
            n_pontos=int(np.sum(mask)),
            manual=True,
            aviso=f"Faixa manual [{v_lo:.2f}, {v_hi:.2f}] V possui menos de 2 pontos válidos.",
        )

    xw = v_all[mask]
    yw = y_all[mask]
    try:
        slope, intercept, r2 = _ajustar_ols(xw, yw)
    except ValueError as exc:
        return AjusteLinearRegiao(
            valor_parametro=float("nan"),
            slope=float("nan"),
            intercept=float("nan"),
            r2=float("nan"),
            vgs_min=float(np.min(xw)),
            vgs_max=float(np.max(xw)),
            n_pontos=int(xw.size),
            manual=True,
            aviso=str(exc),
        )

    if not np.isfinite(slope) or not np.isfinite(intercept) or abs(slope) <= 1e-12:
        valor = float("nan")
        slope_ret = float("nan")
        aviso: Optional[str] = "Inclinação nula ou não finita na faixa manual selecionada."
    elif dir_on is not None and (float(dir_on) * slope) <= 1e-12:
        valor = float("nan")
        slope_ret = float("nan")
        aviso = "Inclinação incompatível com a polaridade do canal na faixa manual selecionada."
    else:
        valor = (1000.0 / abs(slope)) if modo == "SS" else (-intercept / slope)
        if not np.isfinite(valor):
            valor = float("nan")
            slope_ret = float("nan")
            aviso = "Parâmetro não finito obtido na faixa manual selecionada."
        else:
            slope_ret = float(slope)
            aviso = None

    return AjusteLinearRegiao(
        valor_parametro=float(valor),
        slope=slope_ret,
        intercept=float(intercept),
        r2=float(r2),
        vgs_min=float(np.min(xw)),
        vgs_max=float(np.max(xw)),
        n_pontos=int(xw.size),
        manual=True,
        aviso=aviso,
    )


def calcular_passo_slider(
    v_min: float,
    v_max: float,
    vgs_ord: Optional[np.ndarray] = None,
) -> float:
    """
    Calcula um `step` adaptativo positivo e estritamente menor que a amplitude
    (`v_max - v_min`), respeitando tanto o passo experimental real quanto
    varreduras curtas (ex.: amplitude de 0,1 V ou 0,02 V).
    """
    amplitude = abs(float(v_max) - float(v_min))
    if not np.isfinite(amplitude) or amplitude <= 1e-12:
        return 1e-4

    passo_real: Optional[float] = None
    if vgs_ord is not None and len(vgs_ord) >= 2:
        arr = np.sort(np.asarray(vgs_ord, dtype=float))
        arr = arr[np.isfinite(arr)]
        if arr.size >= 2:
            diffs = np.diff(arr)
            diffs_pos = diffs[diffs > 1e-12]
            if diffs_pos.size > 0:
                passo_real = float(np.median(diffs_pos))

    if passo_real is not None and passo_real > 0.0:
        cand = min(passo_real, amplitude / 20.0)
    else:
        cand = amplitude / 100.0

    cand = max(1e-6, min(cand, amplitude * 0.25))
    exp = math.floor(math.log10(cand))
    mant = cand / (10.0 ** exp)
    if mant >= 5.0:
        base_m = 5.0
    elif mant >= 2.0:
        base_m = 2.0
    else:
        base_m = 1.0
    step = base_m * (10.0 ** exp)
    if step >= amplitude * 0.5:
        step = amplitude / 20.0
    casas = max(1, min(8, -exp + 1))
    step = round(float(step), casas)
    if step <= 0.0 or step >= amplitude:
        step = amplitude / 25.0
    return float(step)


def _fator_comprimento_m(unidade: str) -> float:
    chave = str(unidade or "mm").strip()
    if chave not in _FATORES_COMPRIMENTO_M:
        raise ValueError(f"Unidade de comprimento inválida: '{unidade}'. Use 'mm', 'µm', 'cm' ou 'm'.")
    return _FATORES_COMPRIMENTO_M[chave]


def _fator_ci_f_cm2(unidade: str) -> float:
    chave = str(unidade or "µF/cm²").strip()
    if chave not in _FATORES_CI_F_CM2:
        raise ValueError(f"Unidade de capacitância inválida: '{unidade}'. Use 'µF/cm²' ou 'F/cm²'.")
    return _FATORES_CI_F_CM2[chave]


def calcular_canais_ide(n_dedos: int) -> int:
    """Converte número total de dedos N de um eletrodo interdigitado em canais ativos (N - 1, mín. 1)."""
    return max(1, int(n_dedos) - 1)


def resumir_geometria_canal(
    w: Optional[float],
    unidade_w: str,
    l: Optional[float],
    unidade_l: Optional[str] = None,
    *,
    n_canais: int = 1,
) -> Optional[Dict[str, Any]]:
    """
    Calcula largura efetiva W_eff = n_canais * W, razão adimensional W_eff/L
    e flag `alerta_l_maior_w` (True quando L > W_eff na mesma unidade SI).
    """
    un_w = str(unidade_w or "mm").strip()
    un_l = str(unidade_l if unidade_l is not None else un_w).strip()
    fat_w = _fator_comprimento_m(un_w)
    fat_l = _fator_comprimento_m(un_l)

    if w is None or l is None or not np.isfinite(w) or not np.isfinite(l) or float(w) <= 0.0 or float(l) <= 0.0:
        return None

    n_canais_eff = max(1, int(n_canais))
    w_val = float(w)
    l_val = float(l)
    w_eff = w_val * float(n_canais_eff)
    w_eff_m = w_eff * fat_w
    l_m = l_val * fat_l
    return {
        "n_canais": n_canais_eff,
        "w": w_val,
        "w_eff": float(w_eff),
        "unidade_w": un_w,
        "l": l_val,
        "unidade_l": un_l,
        "w_eff_m": float(w_eff_m),
        "l_m": float(l_m),
        "raz_l_w": float(l_m / w_eff_m),
        "razao_w_l": float(w_eff_m / l_m),
        "alerta_l_maior_w": bool(l_m > w_eff_m),
    }


def calcular_mobilidade_saturacao(
    slope_sqrt_ids: float,
    *,
    w: Optional[float] = None,
    l: Optional[float] = None,
    ci: Optional[float] = None,
    unidade_w: str = "mm",
    unidade_l: Optional[str] = None,
    unidade_ci: str = "µF/cm²",
    n_canais: int = 1,
    n_dedos: Optional[int] = None,
    w_val: Optional[float] = None,
    l_val: Optional[float] = None,
    ci_val: Optional[float] = None,
) -> Optional[MobilidadeRamoEGT]:
    """
    Calcula a mobilidade de portadores no regime de saturação (padrão Origin/laboratório):
      - W_eff = n_canais * W                                [unidade_w]
      - mu*Ci = (2 * L / W_eff) * slope^2                   [A/V²]
      - Constante = (2 * L) / (W_eff * Ci)                  [cm²/F]   (quando Ci > 0)
      - mu_sat = Constante * slope^2                        [cm²/(V·s)]
    """
    w_num = w if w is not None else w_val
    l_num = l if l is not None else l_val
    ci_num = ci if ci is not None else ci_val

    un_w = str(unidade_w or "mm").strip()
    un_l = str(unidade_l if unidade_l is not None else un_w).strip()
    fat_ci = _fator_ci_f_cm2(unidade_ci)
    n_canais_eff = calcular_canais_ide(n_dedos) if n_dedos is not None else max(1, int(n_canais))

    geo = resumir_geometria_canal(w_num, un_w, l_num, un_l, n_canais=n_canais_eff)
    if geo is None or not np.isfinite(slope_sqrt_ids):
        return None

    slope_val = float(slope_sqrt_ids)
    raz_l_w = float(geo["raz_l_w"])
    razao_w_l = float(geo["razao_w_l"])
    alerta_l_maior_w = bool(geo["alerta_l_maior_w"])
    mu_ci = 2.0 * raz_l_w * (slope_val ** 2)

    avisos_mob: List[str] = []
    if ci_num is not None and np.isfinite(ci_num) and float(ci_num) > 0.0:
        ci_f_cm2: Optional[float] = float(ci_num) * fat_ci
        constante = (2.0 * raz_l_w) / ci_f_cm2
        mu_sat = constante * (slope_val ** 2)
    else:
        ci_f_cm2 = None
        constante = float("nan")
        mu_sat = float("nan")
        if ci_num is not None and np.isfinite(ci_num) and float(ci_num) <= 0.0:
            avisos_mob.append("Capacitância Ci ≤ 0 ignorada; calculado apenas o produto μ·Ci.")

    if alerta_l_maior_w:
        avisos_mob.append("L > W_eff: verifique se Largura (W) e Comprimento do canal (L) não foram digitados invertidos.")

    aviso = " | ".join(avisos_mob) if avisos_mob else None

    return MobilidadeRamoEGT(
        slope_sqrt_ids=slope_val,
        w=float(geo["w"]),
        l=float(geo["l"]),
        unidade_w=un_w,
        unidade_l=un_l,
        raz_l_w=raz_l_w,
        ci_F_cm2=ci_f_cm2,
        constante_cm2_F=float(constante),
        mu_ci_A_V2=float(mu_ci),
        mu_sat_cm2_Vs=float(mu_sat),
        aviso=aviso,
        n_canais=int(geo["n_canais"]),
        w_eff=float(geo["w_eff"]),
        razao_w_l=razao_w_l,
        alerta_l_maior_w=alerta_l_maior_w,
    )


def extrair_parametros_ramo(
    df_ramo: pd.DataFrame,
    *,
    trecho: str = "ida",
    tipo_canal: str = "n",
    janela_ss: int = 6,
    r2_min_ss: float = 0.98,
    janela_vth: int = 8,
    r2_min_vth: float = 0.99,
    faixa_ss: Optional[Tuple[float, float]] = None,
    faixa_vth: Optional[Tuple[float, float]] = None,
    suavizar_gm: bool = False,
    savgol_window: int = 7,
    savgol_polyorder: int = 2,
    ignorar_bordas_gm: int = 0,
    w: Optional[float] = None,
    l: Optional[float] = None,
    ci: Optional[float] = None,
    unidade_w: str = "mm",
    unidade_l: Optional[str] = None,
    unidade_ci: str = "µF/cm²",
    n_canais: int = 1,
) -> ParametrosRamoEGT:
    """
    Calcula Ion/Ioff, Subthreshold Swing (SS), Tensão de Threshold (Vth),
    Transcondutância máxima (gm,max) e Mobilidade de portadores (quando W e L
    são informados) para um ramo (`ida` ou `volta`) de EGT.
    """
    validar_colunas_tabela(df_ramo, ["VGS", "IDS"], numericas=["VGS", "IDS"], min_pontos_validos=4, contexto=f"ramo {trecho}")
    canal = str(tipo_canal or "n").strip().lower()
    if canal not in ("n", "p"):
        raise ValueError(f"tipo_canal inválido: '{tipo_canal}'. Use 'n' ou 'p'.")
    dir_on = 1.0 if canal == "n" else -1.0

    pares = df_ramo[["VGS", "IDS"]].apply(pd.to_numeric, errors="coerce").dropna()
    v_raw = pares["VGS"].to_numpy(dtype=float)
    i_raw = pares["IDS"].to_numpy(dtype=float)
    abs_raw = np.abs(i_raw)

    # Filtra apenas pontos estritamente positivos e finitos para log10(|IDS|) e Ion/Ioff
    valid_pos = np.isfinite(v_raw) & np.isfinite(abs_raw) & (abs_raw > 0.0)
    if int(np.sum(valid_pos)) < 4:
        raise ValueError(f"O ramo '{trecho}' não possui ao menos 4 pontos com |IDS| > 0.")

    v_pos = v_raw[valid_pos]
    abs_pos = abs_raw[valid_pos]

    # Ordena na direção de ligação do dispositivo (crescente em VGS para tipo-n, decrescente para tipo-p)
    ordem_on = np.argsort(v_pos * dir_on, kind="mergesort")
    v_on = v_pos[ordem_on]
    abs_on = abs_pos[ordem_on]
    log_on = np.log10(abs_on)
    sqrt_on = np.sqrt(abs_on)

    idx_ion = int(np.argmax(abs_on))
    idx_ioff = int(np.argmin(abs_on))
    ion = float(abs_on[idx_ion])
    ioff = float(abs_on[idx_ioff])
    vgs_ion = float(v_on[idx_ion])
    vgs_ioff = float(v_on[idx_ioff])
    ion_ioff = float(ion / ioff) if ioff > 0.0 else float("nan")

    avisos: List[str] = []

    # Busca estritamente após VGS(Ioff) na direção de condução
    if idx_ioff + 1 <= len(v_on) - 3:
        v_pos_ioff = v_on[idx_ioff + 1 :]
        log_pos_ioff = log_on[idx_ioff + 1 :]
        sqrt_pos_ioff = sqrt_on[idx_ioff + 1 :]
    else:
        v_pos_ioff = v_on[idx_ioff:]
        log_pos_ioff = log_on[idx_ioff:]
        sqrt_pos_ioff = sqrt_on[idx_ioff:]
        if len(v_pos_ioff) < 3:
            avisos.append(f"{trecho}: poucos pontos após VGS(Ioff) ({vgs_ioff:.2f} V) para ajuste automático.")

    # Subthreshold Swing (SS)
    if faixa_ss is not None:
        ss_ajuste = _ajustar_regiao_manual(v_on, log_on, faixa_ss, modo="SS", dir_on=dir_on)
    else:
        ss_ajuste = _buscar_janela_linear(
            v_pos_ioff,
            log_pos_ioff,
            janela=janela_ss,
            r2_min=r2_min_ss,
            dir_on=dir_on,
            modo="SS",
        )
    if ss_ajuste is not None and ss_ajuste.aviso:
        avisos.append(f"{trecho} (SS): {ss_ajuste.aviso}")

    # Tensão de Threshold (Vth)
    if faixa_vth is not None:
        vth_ajuste = _ajustar_regiao_manual(v_on, sqrt_on, faixa_vth, modo="Vth", dir_on=dir_on)
    else:
        vth_ajuste = _buscar_janela_linear(
            v_pos_ioff,
            sqrt_pos_ioff,
            janela=janela_vth,
            r2_min=r2_min_vth,
            dir_on=dir_on,
            modo="Vth",
        )
    if vth_ajuste is not None and vth_ajuste.aviso:
        avisos.append(f"{trecho} (Vth): {vth_ajuste.aviso}")

    # Mobilidade no regime de saturação usando vth_ajuste.slope com polaridade válida
    mobilidade: Optional[MobilidadeRamoEGT] = None
    if (
        vth_ajuste is not None
        and np.isfinite(vth_ajuste.slope)
        and np.isfinite(vth_ajuste.valor_parametro)
        and (dir_on * float(vth_ajuste.slope)) > 1e-12
    ):
        mobilidade = calcular_mobilidade_saturacao(
            vth_ajuste.slope,
            w=w,
            l=l,
            ci=ci,
            unidade_w=unidade_w,
            unidade_l=unidade_l,
            unidade_ci=unidade_ci,
            n_canais=n_canais,
        )
        if mobilidade is not None and mobilidade.aviso:
            avisos.append(f"{trecho} (Mobilidade): {mobilidade.aviso}")

    # Transcondutância gm = d|IDS|/dVGS (ordenada por VGS crescente, sem VGS duplicados)
    df_gm = (
        pd.DataFrame({"VGS": v_pos, "ABS_IDS": abs_pos})
        .groupby("VGS", as_index=False)["ABS_IDS"]
        .mean()
        .sort_values("VGS", kind="mergesort")
        .reset_index(drop=True)
    )
    v_gm = df_gm["VGS"].to_numpy(dtype=float)
    abs_gm = df_gm["ABS_IDS"].to_numpy(dtype=float)

    if len(v_gm) >= 3:
        abs_para_deriv = abs_gm.copy()
        if suavizar_gm:
            win = int(savgol_window)
            if win % 2 == 0:
                win += 1
            win = min(win, len(abs_gm) if len(abs_gm) % 2 == 1 else len(abs_gm) - 1)
            poly = int(savgol_polyorder)
            if win >= 3 and 0 <= poly < win:
                abs_para_deriv = savgol_filter(abs_gm, window_length=win, polyorder=poly)
            elif poly < 0 or poly >= win:
                avisos.append(
                    f"{trecho} (gm): ordem polinomial inválida para Savitzky-Golay (polyorder={poly}, janela={win})."
                )
            else:
                avisos.append(f"{trecho} (gm): pontos insuficientes para Savitzky-Golay (janela {savgol_window}).")

        gm_uS = dir_on * np.gradient(abs_para_deriv, v_gm) * 1e6
        b = max(0, int(ignorar_bordas_gm))
        if b > 0 and len(gm_uS) > 2 * b:
            fatia_gm = gm_uS[b:-b]
            offset_b = b
        else:
            fatia_gm = gm_uS
            offset_b = 0
        mask_fin_gm = np.isfinite(fatia_gm)
        if np.any(mask_fin_gm):
            idxs_fin_gm = np.flatnonzero(mask_fin_gm)
            idx_local = int(idxs_fin_gm[int(np.argmax(fatia_gm[mask_fin_gm]))])
            idx_gm_max = offset_b + idx_local
            gm_max_uS = float(gm_uS[idx_gm_max])
            vgs_gm_max = float(v_gm[idx_gm_max])
        else:
            gm_max_uS = float("nan")
            vgs_gm_max = float("nan")
            avisos.append(f"{trecho} (gm): nenhum ponto finito encontrado para determinar o pico de gm.")
    else:
        gm_uS = np.full_like(v_gm, np.nan)
        gm_max_uS = float("nan")
        vgs_gm_max = float("nan")
        avisos.append(f"{trecho} (gm): menos de 3 pontos distintos em VGS.")

    # Séries ordenadas em VGS crescente para plotagem e CSV tratado
    log_gm = np.log10(abs_gm)
    sqrt_gm = np.sqrt(abs_gm)

    return ParametrosRamoEGT(
        trecho=trecho,
        ion=ion,
        ioff=ioff,
        vgs_ion=vgs_ion,
        vgs_ioff=vgs_ioff,
        ion_ioff=ion_ioff,
        ss_ajuste=ss_ajuste,
        vth_ajuste=vth_ajuste,
        gm_max_uS=gm_max_uS,
        vgs_gm_max=vgs_gm_max,
        vgs_ord=v_gm,
        abs_ids_ord=abs_gm,
        log_ids_ord=log_gm,
        sqrt_ids_ord=sqrt_gm,
        gm_uS_ord=gm_uS,
        avisos=tuple(avisos),
        mobilidade=mobilidade,
    )


def _interpolar_vgs_em_corrente(
    ramo: ParametrosRamoEGT,
    i_alvo: float,
    tipo_canal: str,
) -> Optional[float]:
    """Interpola VGS correspondente a `i_alvo` ao longo da região de condução (Ioff -> Ion)."""
    if not np.isfinite(i_alvo) or i_alvo <= 0.0:
        return None
    dir_on = 1.0 if tipo_canal == "n" else -1.0
    ordem_on = np.argsort(ramo.vgs_ord * dir_on, kind="mergesort")
    v_on = ramo.vgs_ord[ordem_on]
    log_on = ramo.log_ids_ord[ordem_on]

    i0 = int(np.argmin(log_on))
    i1 = int(np.argmax(log_on))
    if i1 <= i0:
        v_seg = v_on
        log_seg = log_on
    else:
        v_seg = v_on[i0 : i1 + 1]
        log_seg = log_on[i0 : i1 + 1]

    # Garante monotonicidade de log_seg para inversão unívoca por np.interp
    log_mono = np.maximum.accumulate(log_seg)
    alvo_log = math.log10(i_alvo)
    if alvo_log < float(log_mono[0]) - 1e-9 or alvo_log > float(log_mono[-1]) + 1e-9:
        return None
    return float(np.interp(alvo_log, log_mono, v_seg))


def analisar_histerese(
    param_ida: ParametrosRamoEGT,
    param_volta: ParametrosRamoEGT,
    *,
    direcao_ida: float = 1.0,
    tipo_canal: str = "n",
) -> AnaliseHistereseEGT:
    """
    Calcula ΔVth, ΔV_meia (em Imid = sqrt(Ion*Ioff)), diferença média em log10|IDS|,
    área logarítmica e sentido do laço de histerese (CW vs. CCW).
    """
    vth_i = param_ida.vth_ajuste.valor_parametro if param_ida.vth_ajuste else float("nan")
    vth_v = param_volta.vth_ajuste.valor_parametro if param_volta.vth_ajuste else float("nan")
    delta_vth = float(vth_v - vth_i) if (np.isfinite(vth_i) and np.isfinite(vth_v)) else float("nan")
    delta_vth_mv = delta_vth * 1000.0 if np.isfinite(delta_vth) else float("nan")

    aviso: Optional[str] = None
    i_mid = math.sqrt(param_ida.ion * param_ida.ioff) if (param_ida.ion > 0 and param_ida.ioff > 0) else float("nan")
    v_mid_i = _interpolar_vgs_em_corrente(param_ida, i_mid, tipo_canal)
    v_mid_v = _interpolar_vgs_em_corrente(param_volta, i_mid, tipo_canal)

    if v_mid_i is None or v_mid_v is None:
        # Fallback: média geométrica da janela de corrente comum entre ida e volta
        ioff_comum = max(param_ida.ioff, param_volta.ioff)
        ion_comum = min(param_ida.ion, param_volta.ion)
        if ion_comum > ioff_comum > 0.0:
            i_mid = math.sqrt(ion_comum * ioff_comum)
            v_mid_i = _interpolar_vgs_em_corrente(param_ida, i_mid, tipo_canal)
            v_mid_v = _interpolar_vgs_em_corrente(param_volta, i_mid, tipo_canal)
            aviso = "Imid ajustada para a faixa comum de corrente entre Ida e Volta."

    if v_mid_i is not None and v_mid_v is not None:
        delta_v_meia = float(v_mid_v - v_mid_i)
        delta_v_meia_mv = delta_v_meia * 1000.0
    else:
        v_mid_i = float("nan")
        v_mid_v = float("nan")
        delta_v_meia = float("nan")
        delta_v_meia_mv = float("nan")
        aviso = "Não foi possível interpolar ΔV_meia na faixa comum de corrente."

    v_ini = max(float(np.min(param_ida.vgs_ord)), float(np.min(param_volta.vgs_ord)))
    v_fim = min(float(np.max(param_ida.vgs_ord)), float(np.max(param_volta.vgs_ord)))
    if v_fim > v_ini:
        v_grid = np.linspace(v_ini, v_fim, 200)
        log_i_g = np.interp(v_grid, param_ida.vgs_ord, param_ida.log_ids_ord)
        log_v_g = np.interp(v_grid, param_volta.vgs_ord, param_volta.log_ids_ord)
        diff = log_v_g - log_i_g
        diff_medio = float(np.mean(diff))
        area_log = float(_TRAPZ_FN(diff, v_grid))
    else:
        diff_medio = float("nan")
        area_log = float("nan")

    if not np.isfinite(diff_medio) or abs(diff_medio) <= 0.01:
        volta_acima = None
        sentido = "Desprezível"
    else:
        volta_acima = diff_medio > 0.0
        # Se a varredura vai em direcao_ida > 0 (ex.: -1 -> +3 V), volta acima da ida => Anti-horária (CCW)
        if direcao_ida * diff_medio > 0.0:
            sentido = "Anti-horária (CCW)"
        else:
            sentido = "Horária (CW)"

    return AnaliseHistereseEGT(
        delta_vth_V=delta_vth,
        delta_vth_mV=delta_vth_mv,
        delta_v_meia_V=delta_v_meia,
        delta_v_meia_mV=delta_v_meia_mv,
        i_mid_A=i_mid,
        v_mid_ida=float(v_mid_i),
        v_mid_volta=float(v_mid_v),
        diff_log_medio=diff_medio,
        area_log_V=area_log,
        volta_acima_ida=volta_acima,
        sentido=sentido,
        aviso=aviso,
    )


def _montar_df_tratada(
    curva: CurvaEGTCarregada,
    seg: SegmentacaoVarredura,
    param_ida: ParametrosRamoEGT,
    param_volta: Optional[ParametrosRamoEGT],
) -> pd.DataFrame:
    """Constrói DataFrame tratado pronto para inspeção e exportação CSV."""
    blocos: List[pd.DataFrame] = []
    for nome_trecho, df_seg, param in [("ida", seg.ida, param_ida), ("volta", seg.volta, param_volta)]:
        if df_seg is None or param is None:
            continue
        vgs = pd.to_numeric(df_seg["VGS"], errors="coerce").to_numpy(dtype=float)
        ids = pd.to_numeric(df_seg["IDS"], errors="coerce").to_numpy(dtype=float)
        abs_ids = np.abs(ids)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ids = np.where(abs_ids > 0.0, np.log10(abs_ids), np.nan)
            sqrt_ids = np.sqrt(abs_ids)
        gm_interp = np.interp(vgs, param.vgs_ord, param.gm_uS_ord) if param.vgs_ord.size >= 2 else np.full_like(vgs, np.nan)

        dados: Dict[str, Any] = {
            "VGS": vgs,
            "IDS": ids,
            "|IDS|": abs_ids,
            "log10_|IDS|": log_ids,
            "sqrt_|IDS|": sqrt_ids,
            "gm_uS": gm_interp,
        }
        if "IGS" in df_seg.columns:
            dados["|IGS|"] = np.abs(pd.to_numeric(df_seg["IGS"], errors="coerce").to_numpy(dtype=float))
        else:
            dados["|IGS|"] = np.full_like(vgs, np.nan)
        if "VDS" in df_seg.columns:
            dados["VDS"] = pd.to_numeric(df_seg["VDS"], errors="coerce").to_numpy(dtype=float)
        elif curva.vds is not None:
            dados["VDS"] = np.full_like(vgs, float(curva.vds))
        dados["trecho"] = nome_trecho
        blocos.append(pd.DataFrame(dados))

    return pd.concat(blocos, ignore_index=True) if blocos else pd.DataFrame()


def analisar_curva_egt(
    curva: CurvaEGTCarregada,
    *,
    rotulo: Optional[str] = None,
    tipo_canal: str = "n",
    janela_ss: int = 6,
    r2_min_ss: float = 0.98,
    janela_vth: int = 8,
    r2_min_vth: float = 0.99,
    faixa_ss_ida: Optional[Tuple[float, float]] = None,
    faixa_vth_ida: Optional[Tuple[float, float]] = None,
    faixa_ss_volta: Optional[Tuple[float, float]] = None,
    faixa_vth_volta: Optional[Tuple[float, float]] = None,
    suavizar_gm: bool = False,
    savgol_window: int = 7,
    savgol_polyorder: int = 2,
    ignorar_bordas_gm: int = 0,
    w: Optional[float] = None,
    l: Optional[float] = None,
    ci: Optional[float] = None,
    unidade_w: str = "mm",
    unidade_l: Optional[str] = None,
    unidade_ci: str = "µF/cm²",
    n_canais: int = 1,
    origem_geometria: str = "Nominal (desenho)",
) -> ResultadoCurvaEGT:
    """Pipeline completo de segmentação, extração de parâmetros, mobilidade e histerese."""
    seg = segmentar_varredura(curva.df, "VGS")

    un_w = str(unidade_w or "mm").strip()
    un_l = str(unidade_l if unidade_l is not None else un_w).strip()
    fat_ci = _fator_ci_f_cm2(unidade_ci)
    n_canais_eff = max(1, int(n_canais))
    w_val = float(w) if (w is not None and np.isfinite(w) and float(w) > 0.0) else None
    w_eff_val = (w_val * float(n_canais_eff)) if w_val is not None else None
    l_val = float(l) if (l is not None and np.isfinite(l) and float(l) > 0.0) else None
    ci_f_cm2 = float(ci) * fat_ci if (ci is not None and np.isfinite(ci) and float(ci) > 0.0) else None
    origem_geo = str(origem_geometria or "Nominal (desenho)").strip()

    param_ida = extrair_parametros_ramo(
        seg.ida,
        trecho="ida",
        tipo_canal=tipo_canal,
        janela_ss=janela_ss,
        r2_min_ss=r2_min_ss,
        janela_vth=janela_vth,
        r2_min_vth=r2_min_vth,
        faixa_ss=faixa_ss_ida,
        faixa_vth=faixa_vth_ida,
        suavizar_gm=suavizar_gm,
        savgol_window=savgol_window,
        savgol_polyorder=savgol_polyorder,
        ignorar_bordas_gm=ignorar_bordas_gm,
        w=w_val,
        l=l_val,
        ci=ci,
        unidade_w=un_w,
        unidade_l=un_l,
        unidade_ci=unidade_ci,
        n_canais=n_canais_eff,
    )

    param_volta: Optional[ParametrosRamoEGT] = None
    histerese: Optional[AnaliseHistereseEGT] = None
    avisos = list(curva.avisos) + list(param_ida.avisos)

    if seg.dupla and seg.volta is not None and len(seg.volta) >= 4:
        try:
            param_volta = extrair_parametros_ramo(
                seg.volta,
                trecho="volta",
                tipo_canal=tipo_canal,
                janela_ss=janela_ss,
                r2_min_ss=r2_min_ss,
                janela_vth=janela_vth,
                r2_min_vth=r2_min_vth,
                faixa_ss=faixa_ss_volta,
                faixa_vth=faixa_vth_volta,
                suavizar_gm=suavizar_gm,
                savgol_window=savgol_window,
                savgol_polyorder=savgol_polyorder,
                ignorar_bordas_gm=ignorar_bordas_gm,
                w=w_val,
                l=l_val,
                ci=ci,
                unidade_w=un_w,
                unidade_l=un_l,
                unidade_ci=unidade_ci,
                n_canais=n_canais_eff,
            )
            avisos.extend(param_volta.avisos)
            histerese = analisar_histerese(
                param_ida,
                param_volta,
                direcao_ida=seg.direcao_ida,
                tipo_canal=tipo_canal,
            )
            if histerese.aviso:
                avisos.append(histerese.aviso)
        except ValueError as exc:
            avisos.append(f"Não foi possível analisar o ramo de volta: {exc}")

    df_tratada = _montar_df_tratada(curva, seg, param_ida, param_volta)
    rotulo_fin = str(rotulo or "").strip() or curva.rotulo_padrao or _rotulo_padrao_curva(curva.amostra, curva.aba, curva.vds)

    return ResultadoCurvaEGT(
        curva=curva,
        rotulo=rotulo_fin,
        tipo_canal=tipo_canal,
        segmentacao=seg,
        ida=param_ida,
        volta=param_volta,
        histerese=histerese,
        df_tratada=df_tratada,
        avisos=tuple(dict.fromkeys(avisos)),
        w=w_val,
        l=l_val,
        ci_F_cm2=ci_f_cm2,
        unidade_w=un_w,
        unidade_l=un_l,
        n_canais=n_canais_eff,
        w_eff=w_eff_val,
        origem_geometria=origem_geo,
    )


def _fmt_faixa(ajuste: Optional[AjusteLinearRegiao], usar_virgula: bool) -> str:
    if ajuste is None or not np.isfinite(ajuste.vgs_min) or not np.isfinite(ajuste.vgs_max):
        return "—"
    tag = " [M]" if ajuste.manual else ""
    return f"[{fmt_num(ajuste.vgs_min, 2, usar_virgula)}; {fmt_num(ajuste.vgs_max, 2, usar_virgula)}] V{tag}"


def montar_tabela_resumo_egt(
    resultados: Sequence[ResultadoCurvaEGT],
    *,
    usar_virgula: bool = True,
) -> pd.DataFrame:
    """Constrói a tabela resumo completa (com colunas numéricas preservadas para CSV)."""
    linhas: List[Dict[str, Any]] = []
    for res in resultados:
        ida = res.ida
        volta = res.volta
        hist = res.histerese
        ss_i = ida.ss_ajuste.valor_parametro if ida.ss_ajuste else np.nan
        r2_ss_i = ida.ss_ajuste.r2 if ida.ss_ajuste else np.nan
        vth_i = ida.vth_ajuste.valor_parametro if ida.vth_ajuste else np.nan
        r2_vth_i = ida.vth_ajuste.r2 if ida.vth_ajuste else np.nan
        slope_vth_i = ida.vth_ajuste.slope if ida.vth_ajuste else np.nan

        ss_v = volta.ss_ajuste.valor_parametro if (volta and volta.ss_ajuste) else np.nan
        vth_v = volta.vth_ajuste.valor_parametro if (volta and volta.vth_ajuste) else np.nan

        mob_i = ida.mobilidade
        mob_v = volta.mobilidade if volta else None
        geo_res = resumir_geometria_canal(
            res.w,
            res.unidade_w,
            res.l,
            res.unidade_l,
            n_canais=res.n_canais,
        )
        canais_tab = (
            int(mob_i.n_canais)
            if mob_i is not None
            else (int(res.n_canais) if res.w is not None else np.nan)
        )
        w_eff_tab = (
            float(mob_i.w_eff)
            if (mob_i is not None and mob_i.w_eff is not None)
            else (float(res.w_eff) if res.w_eff is not None else np.nan)
        )
        razao_wl_tab = (
            float(mob_i.razao_w_l)
            if mob_i is not None
            else (float(geo_res["razao_w_l"]) if geo_res is not None else np.nan)
        )

        linhas.append(
            {
                "Amostra": res.curva.amostra,
                "Legenda": res.rotulo,
                "Aba": res.curva.aba,
                "VDS (V)": float(res.curva.vds) if res.curva.vds is not None else np.nan,
                "Varredura": "Dupla (Ida+Volta)" if res.segmentacao.dupla else "Simples",
                "W": float(res.w) if res.w is not None else (float(mob_i.w) if (mob_i and mob_i.w is not None) else np.nan),
                "Canais": canais_tab,
                "W_eff": w_eff_tab,
                "L": float(res.l) if res.l is not None else (float(mob_i.l) if (mob_i and mob_i.l is not None) else np.nan),
                "W_eff/L": razao_wl_tab,
                "Origem Geometria": str(res.origem_geometria or "Nominal (desenho)"),
                "Ci (F/cm²)": float(res.ci_F_cm2) if res.ci_F_cm2 is not None else (float(mob_i.ci_F_cm2) if (mob_i and mob_i.ci_F_cm2 is not None) else np.nan),
                "Ion Ida (A)": ida.ion,
                "Ioff Ida (A)": ida.ioff,
                "VGS_Ioff Ida (V)": ida.vgs_ioff,
                "Ion/Ioff Ida": ida.ion_ioff,
                "Ion/Ioff Volta": volta.ion_ioff if volta else np.nan,
                "SS Ida (mV/dec)": ss_i,
                "R2_SS Ida": r2_ss_i,
                "Faixa SS Ida": _fmt_faixa(ida.ss_ajuste, usar_virgula),
                "SS Volta (mV/dec)": ss_v,
                "Vth Ida (V)": vth_i,
                "R2_Vth Ida": r2_vth_i,
                "Faixa Vth Ida": _fmt_faixa(ida.vth_ajuste, usar_virgula),
                "Vth Volta (V)": vth_v,
                "Slope sqrt(|IDS|) Ida (A^1/2/V)": slope_vth_i,
                "Constante 2L/(W*Ci) (cm²/F)": mob_i.constante_cm2_F if mob_i else np.nan,
                "mu*Ci Ida (A/V²)": mob_i.mu_ci_A_V2 if mob_i else np.nan,
                "Mobilidade Ida (cm²/V.s)": mob_i.mu_sat_cm2_Vs if mob_i else np.nan,
                "Mobilidade Volta (cm²/V.s)": mob_v.mu_sat_cm2_Vs if mob_v else np.nan,
                "Delta_Vth (V)": hist.delta_vth_V if hist else np.nan,
                "Delta_Vth (mV)": hist.delta_vth_mV if hist else np.nan,
                "Delta_V_meia (V)": hist.delta_v_meia_V if hist else np.nan,
                "Sentido Histerese": hist.sentido if hist else "—",
                "gm,max Ida (uS)": ida.gm_max_uS,
                "VGS_gm,max Ida (V)": ida.vgs_gm_max,
                "gm,max Volta (uS)": volta.gm_max_uS if volta else np.nan,
                "Arquivo": res.curva.arquivo,
            }
        )
    return pd.DataFrame(linhas)


def _limites_decadas_log(valores: Sequence[np.ndarray]) -> Tuple[float, float]:
    positivos = [arr[np.isfinite(arr) & (arr > 0.0)] for arr in valores if arr is not None and arr.size > 0]
    positivos = [arr for arr in positivos if arr.size > 0]
    if not positivos:
        return 1e-11, 1e-3
    vmin = min(float(np.min(a)) for a in positivos)
    vmax = max(float(np.max(a)) for a in positivos)
    exp_min = math.floor(math.log10(vmin)) - 0.5
    exp_max = math.ceil(math.log10(vmax)) + 0.5
    if exp_max <= exp_min:
        exp_max = exp_min + 2.0
    return 10.0 ** exp_min, 10.0 ** exp_max


def _configurar_eixo_log_y(ax: Axes, cfg_plot: Mapping[str, Any], *, aplicar_minor: bool = True) -> None:
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=20))
    ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext(base=10.0))
    if aplicar_minor and cfg_plot.get("minor_ticks", True):
        ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=150))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())


def _construir_handles_legenda_transferencia(
    resultados: Sequence[ResultadoCurvaEGT],
    cfg_plot: Mapping[str, Any],
    *,
    mostrar_trechos: str = "ida_volta",
    mostrar_igs: bool = True,
    mostrar_marcadores: bool = True,
    diferenciar_ida_volta: bool = False,
    rotulos_plot: Optional[Mapping[str, str]] = None,
) -> List[Line2D]:
    """Constrói handles Line2D idênticos aos do gráfico Double-Y para uso na legenda isolada."""
    rp = rotulos_plot or {}
    lbl_ida = str(rp.get("fwd", "Ida"))
    lbl_volta = str(rp.get("rev", "Volta"))
    lw_base, ms_base = estilo_serie_cfg(cfg_plot)
    lw_ids = max(1.8, lw_base * 1.2)
    lw_igs = max(0.9, lw_base * 0.68)
    ms_ids = max(3.5, ms_base * 0.88)

    handles_ids: List[Line2D] = []
    handles_igs: List[Line2D] = []
    tem_algum_igs = mostrar_igs and any("IGS" in r.curva.df.columns for r in resultados)

    for idx, res in enumerate(resultados):
        cor = cor_da_paleta(idx, cfg_plot)
        seg = res.segmentacao
        tem_dupla = bool(seg.dupla and seg.volta is not None)

        if diferenciar_ida_volta and mostrar_trechos == "ida_volta" and tem_dupla:
            handles_ids.append(
                Line2D(
                    [0],
                    [0],
                    linestyle="-",
                    marker="o" if mostrar_marcadores else None,
                    markersize=ms_ids if mostrar_marcadores else 0.0,
                    markerfacecolor=cor,
                    markeredgecolor=cor,
                    color=cor,
                    linewidth=lw_ids,
                    label=f"$|\\mathrm{{I}}_{{\\mathrm{{DS}}}}|$ {res.rotulo} ({lbl_ida})",
                )
            )
            handles_ids.append(
                Line2D(
                    [0],
                    [0],
                    linestyle="--",
                    marker="o" if mostrar_marcadores else None,
                    markersize=ms_ids if mostrar_marcadores else 0.0,
                    markerfacecolor="white",
                    markeredgecolor=cor,
                    color=cor,
                    linewidth=lw_ids,
                    label=f"$|\\mathrm{{I}}_{{\\mathrm{{DS}}}}|$ {res.rotulo} ({lbl_volta})",
                )
            )
        else:
            handles_ids.append(
                Line2D(
                    [0],
                    [0],
                    linestyle="-",
                    marker="o" if mostrar_marcadores else None,
                    markersize=ms_ids if mostrar_marcadores else 0.0,
                    markerfacecolor=cor,
                    markeredgecolor=cor,
                    color=cor,
                    linewidth=lw_ids,
                    label=f"$|\\mathrm{{I}}_{{\\mathrm{{DS}}}}|$ {res.rotulo}",
                )
            )

        if tem_algum_igs and "IGS" in res.curva.df.columns:
            handles_igs.append(
                Line2D(
                    [0],
                    [0],
                    linestyle="-",
                    color=cor,
                    linewidth=lw_igs,
                    label=f"$|\\mathrm{{I}}_{{\\mathrm{{GS}}}}|$ {res.rotulo}",
                )
            )

    return handles_ids + handles_igs


def plotar_legenda_isolada(
    resultados: Sequence[ResultadoCurvaEGT],
    cfg_plot: Mapping[str, Any],
    *,
    mostrar_igs: bool = True,
    mostrar_marcadores: bool = True,
    diferenciar_ida_volta: bool = False,
    ncol: int = 1,
    mostrar_trechos: str = "ida_volta",
    rotulos_plot: Optional[Mapping[str, str]] = None,
) -> Figure:
    """
    Gera uma figura enxuta contendo exclusivamente a caixa de legenda com as
    mesmas cores, linhas, marcadores e rótulos do gráfico principal Double-Y.
    """
    if not resultados:
        raise ValueError("Nenhuma curva EGT disponível para gerar a legenda.")

    handles = _construir_handles_legenda_transferencia(
        resultados,
        cfg_plot,
        mostrar_trechos=mostrar_trechos,
        mostrar_igs=mostrar_igs,
        mostrar_marcadores=mostrar_marcadores,
        diferenciar_ida_volta=diferenciar_ida_volta,
        rotulos_plot=rotulos_plot,
    )
    n_cols = max(1, int(ncol))
    n_itens = max(1, len(handles))
    n_linhas = math.ceil(n_itens / n_cols)
    font_leg = int(cfg_plot.get("font_legend", 10))
    larg = max(2.8, min(14.0, 2.8 * n_cols + 0.06 * max((len(h.get_label()) for h in handles), default=12)))
    alt = max(1.0, 0.38 * n_linhas + 0.45)

    rc_leg = {
        "font.family": cfg_plot.get("font_family", "sans-serif"),
        "mathtext.fontset": "dejavusans" if cfg_plot.get("font_family") == "sans-serif" else "stix",
    }
    with plt.rc_context(rc_leg):
        fig, ax = plt.subplots(figsize=(larg, alt), dpi=150)
        try:
            fig.patch.set_facecolor("white")
            ax.axis("off")

            if handles:
                leg = ax.legend(
                    handles,
                    [h.get_label() for h in handles],
                    loc="center",
                    ncol=n_cols,
                    frameon=True,
                    fancybox=False,
                    edgecolor="black",
                    facecolor="white",
                    framealpha=1.0,
                    fontsize=font_leg,
                )
                leg.get_frame().set_linewidth(0.9)

            fig.tight_layout(pad=0.2)
            return fig
        except Exception:
            plt.close(fig)
            raise


def plotar_transferencia_double_y(
    resultados: Sequence[ResultadoCurvaEGT],
    cfg_plot: Mapping[str, Any],
    *,
    mostrar_trechos: str = "ida_volta",
    mostrar_igs: bool = True,
    rotulo_interno: str = "",
    legenda_loc: str = "lower right",
    acoplar_eixos_y: bool = True,
    ylim_ids: Optional[Tuple[float, float]] = None,
    ylim_igs: Optional[Tuple[float, float]] = None,
    mostrar_marcadores: bool = True,
    diferenciar_ida_volta: bool = False,
    rotulos_plot: Optional[Mapping[str, str]] = None,
) -> Figure:
    """
    Gráfico Principal Double-Y no estilo OriginPro:
      - Eixo X: V_GS (V) linear
      - Eixo Y esquerdo: |I_DS| (A) log, linha espessa com círculos preenchidos (-o)
      - Eixo Y direito: |I_GS| (A) log, linha fina sem marcadores (-), mesma cor
    Suporta diferenciação visual Ida/Volta e posições internas/externas/oculta de legenda.
    """
    if not resultados:
        raise ValueError("Nenhuma curva EGT disponível para plotagem.")

    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.5))),
        dpi=150,
    )
    try:
        return _preencher_transferencia_double_y(
            fig,
            ax,
            resultados,
            cfg_plot,
            mostrar_trechos=mostrar_trechos,
            mostrar_igs=mostrar_igs,
            rotulo_interno=rotulo_interno,
            legenda_loc=legenda_loc,
            acoplar_eixos_y=acoplar_eixos_y,
            ylim_ids=ylim_ids,
            ylim_igs=ylim_igs,
            mostrar_marcadores=mostrar_marcadores,
            diferenciar_ida_volta=diferenciar_ida_volta,
            rotulos_plot=rotulos_plot,
        )
    except Exception:
        plt.close(fig)
        raise


def _preencher_transferencia_double_y(
    fig: Figure,
    ax: Axes,
    resultados: Sequence[ResultadoCurvaEGT],
    cfg_plot: Mapping[str, Any],
    *,
    mostrar_trechos: str,
    mostrar_igs: bool,
    rotulo_interno: str,
    legenda_loc: str,
    acoplar_eixos_y: bool,
    ylim_ids: Optional[Tuple[float, float]],
    ylim_igs: Optional[Tuple[float, float]],
    mostrar_marcadores: bool,
    diferenciar_ida_volta: bool,
    rotulos_plot: Optional[Mapping[str, str]] = None,
) -> Figure:
    rp = rotulos_plot or {}
    lbl_ida = str(rp.get("fwd", "Ida"))
    lbl_volta = str(rp.get("rev", "Volta"))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    lw_base, ms_base = estilo_serie_cfg(cfg_plot)
    lw_ids = max(1.8, lw_base * 1.2)
    lw_igs = max(0.9, lw_base * 0.68)
    ms_ids = max(3.5, ms_base * 0.88)

    handles_ids: List[Any] = []
    handles_igs: List[Any] = []
    todos_ids: List[np.ndarray] = []
    todos_igs: List[np.ndarray] = []

    tem_algum_igs = mostrar_igs and any("IGS" in r.curva.df.columns for r in resultados)
    ax2: Optional[Axes] = ax.twinx() if tem_algum_igs else None

    for idx, res in enumerate(resultados):
        cor = cor_da_paleta(idx, cfg_plot)
        seg = res.segmentacao
        tem_dupla = bool(seg.dupla and seg.volta is not None)

        if diferenciar_ida_volta and mostrar_trechos == "ida_volta" and tem_dupla:
            # Ida: linha sólida, marcador preenchido
            vgs_i = pd.to_numeric(seg.ida["VGS"], errors="coerce").to_numpy(dtype=float)
            ids_i = np.abs(pd.to_numeric(seg.ida["IDS"], errors="coerce").to_numpy(dtype=float))
            m_i = np.isfinite(vgs_i) & np.isfinite(ids_i) & (ids_i > 0.0)
            if np.any(m_i):
                todos_ids.append(ids_i[m_i])
                (h_i,) = ax.plot(
                    vgs_i[m_i],
                    ids_i[m_i],
                    linestyle="-",
                    marker="o" if mostrar_marcadores else None,
                    markersize=ms_ids if mostrar_marcadores else 0.0,
                    markerfacecolor=cor,
                    markeredgecolor=cor,
                    color=cor,
                    linewidth=lw_ids,
                    label=f"$|\\mathrm{{I}}_{{\\mathrm{{DS}}}}|$ {res.rotulo} ({lbl_ida})",
                    zorder=4,
                )
                handles_ids.append(h_i)

            # Volta: linha tracejada, marcador vazado
            assert seg.volta is not None
            vgs_v = pd.to_numeric(seg.volta["VGS"], errors="coerce").to_numpy(dtype=float)
            ids_v = np.abs(pd.to_numeric(seg.volta["IDS"], errors="coerce").to_numpy(dtype=float))
            m_v = np.isfinite(vgs_v) & np.isfinite(ids_v) & (ids_v > 0.0)
            if np.any(m_v):
                todos_ids.append(ids_v[m_v])
                (h_v,) = ax.plot(
                    vgs_v[m_v],
                    ids_v[m_v],
                    linestyle="--",
                    marker="o" if mostrar_marcadores else None,
                    markersize=ms_ids if mostrar_marcadores else 0.0,
                    markerfacecolor="white",
                    markeredgecolor=cor,
                    color=cor,
                    linewidth=lw_ids,
                    label=f"$|\\mathrm{{I}}_{{\\mathrm{{DS}}}}|$ {res.rotulo} ({lbl_volta})",
                    zorder=4,
                )
                handles_ids.append(h_v)

            if ax2 is not None and "IGS" in seg.ida.columns:
                igs_i = np.abs(pd.to_numeric(seg.ida["IGS"], errors="coerce").to_numpy(dtype=float))
                mi_g = np.isfinite(vgs_i) & np.isfinite(igs_i) & (igs_i > 0.0)
                if np.any(mi_g):
                    todos_igs.append(igs_i[mi_g])
                    (h_gi,) = ax2.plot(
                        vgs_i[mi_g],
                        igs_i[mi_g],
                        linestyle="-",
                        color=cor,
                        linewidth=lw_igs,
                        label=f"$|\\mathrm{{I}}_{{\\mathrm{{GS}}}}|$ {res.rotulo}",
                        zorder=2,
                    )
                    handles_igs.append(h_gi)
                if "IGS" in seg.volta.columns:
                    igs_v = np.abs(pd.to_numeric(seg.volta["IGS"], errors="coerce").to_numpy(dtype=float))
                    mv_g = np.isfinite(vgs_v) & np.isfinite(igs_v) & (igs_v > 0.0)
                    if np.any(mv_g):
                        todos_igs.append(igs_v[mv_g])
                        ax2.plot(
                            vgs_v[mv_g],
                            igs_v[mv_g],
                            linestyle="--",
                            color=cor,
                            linewidth=lw_igs,
                            label="_nolegend_",
                            zorder=2,
                        )
        else:
            if mostrar_trechos == "ida":
                df_plot = seg.ida
            elif mostrar_trechos == "volta" and seg.volta is not None:
                df_plot = seg.volta
            else:
                df_plot = res.curva.df

            vgs = pd.to_numeric(df_plot["VGS"], errors="coerce").to_numpy(dtype=float)
            abs_ids = np.abs(pd.to_numeric(df_plot["IDS"], errors="coerce").to_numpy(dtype=float))
            mask_ids = np.isfinite(vgs) & np.isfinite(abs_ids) & (abs_ids > 0.0)

            if np.any(mask_ids):
                todos_ids.append(abs_ids[mask_ids])
                (h_ids,) = ax.plot(
                    vgs[mask_ids],
                    abs_ids[mask_ids],
                    linestyle="-",
                    marker="o" if mostrar_marcadores else None,
                    markersize=ms_ids if mostrar_marcadores else 0.0,
                    markerfacecolor=cor,
                    markeredgecolor=cor,
                    color=cor,
                    linewidth=lw_ids,
                    label=f"$|\\mathrm{{I}}_{{\\mathrm{{DS}}}}|$ {res.rotulo}",
                    zorder=4,
                )
                handles_ids.append(h_ids)

            if ax2 is not None and "IGS" in df_plot.columns:
                abs_igs = np.abs(pd.to_numeric(df_plot["IGS"], errors="coerce").to_numpy(dtype=float))
                mask_igs = np.isfinite(vgs) & np.isfinite(abs_igs) & (abs_igs > 0.0)
                if np.any(mask_igs):
                    todos_igs.append(abs_igs[mask_igs])
                    (h_igs,) = ax2.plot(
                        vgs[mask_igs],
                        abs_igs[mask_igs],
                        linestyle="-",
                        color=cor,
                        linewidth=lw_igs,
                        label=f"$|\\mathrm{{I}}_{{\\mathrm{{GS}}}}|$ {res.rotulo}",
                        zorder=2,
                    )
                    handles_igs.append(h_igs)

    font_labels = int(cfg_plot.get("font_labels", 12))
    font_ticks = int(cfg_plot.get("font_ticks", 10))
    spine_lw = float(cfg_plot.get("spine_lw", 1.1))
    tick_dir = str(cfg_plot.get("tick_dir", "in"))
    ticks_tr = bool(cfg_plot.get("ticks_top_right", True))

    ax.set_xlabel(r"$V_{\mathrm{GS}}$ (V)", fontsize=font_labels, labelpad=6)
    ax.set_ylabel(r"$|I_{\mathrm{DS}}|$ (A)", fontsize=font_labels, labelpad=6)

    aplicar_estilo_origin(
        ax,
        dict(cfg_plot),
        log_x=False,
        log_y=True,
        top_spine=True,
        right_spine=(ax2 is None),
    )
    _configurar_eixo_log_y(ax, cfg_plot)

    if ax2 is not None:
        ax2.set_ylabel(r"$|I_{\mathrm{GS}}|$ (A)", fontsize=font_labels, labelpad=8)
        _configurar_eixo_log_y(ax2, cfg_plot)
        ax2.tick_params(
            axis="y",
            which="both",
            direction=tick_dir,
            right=True,
            left=False,
            labelsize=font_ticks,
            colors="black",
        )
        ax2.tick_params(axis="y", which="major", length=6.0, width=spine_lw)
        ax2.tick_params(axis="y", which="minor", length=3.2, width=max(0.7, spine_lw * 0.8))
        for sp_name in ("top", "bottom", "left"):
            ax2.spines[sp_name].set_visible(False)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_linewidth(spine_lw)
        ax2.spines["right"].set_color("black")
        # Garante ticks superiores no eixo principal mesmo com twinx
        ax.tick_params(axis="x", which="both", top=ticks_tr, direction=tick_dir)

    # Limites de eixo Y (acoplados ou independentes)
    if acoplar_eixos_y:
        if ylim_ids is not None and ylim_ids[1] > ylim_ids[0] > 0:
            y_lo, y_hi = float(ylim_ids[0]), float(ylim_ids[1])
        else:
            y_lo, y_hi = _limites_decadas_log(todos_ids + todos_igs)
        ax.set_ylim(y_lo, y_hi)
        if ax2 is not None:
            ax2.set_ylim(y_lo, y_hi)
    else:
        y1_lo, y1_hi = ylim_ids if (ylim_ids is not None and ylim_ids[1] > ylim_ids[0] > 0) else _limites_decadas_log(todos_ids)
        ax.set_ylim(y1_lo, y1_hi)
        if ax2 is not None:
            y2_lo, y2_hi = ylim_igs if (ylim_igs is not None and ylim_igs[1] > ylim_igs[0] > 0) else _limites_decadas_log(todos_igs)
            ax2.set_ylim(y2_lo, y2_hi)

    if rotulo_interno and str(rotulo_interno).strip():
        ax.text(
            0.03,
            0.94,
            str(rotulo_interno).strip(),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=font_labels,
            fontweight="bold",
            color="black",
            zorder=15,
        )

    handles_totais = handles_ids + handles_igs
    labels_totais = [h.get_label() for h in handles_totais]
    leg_mode = str(legenda_loc or "lower right").strip()
    rect_layout: Optional[Tuple[float, float, float, float]] = None

    if handles_totais and leg_mode != "ocultar":
        alvo_leg = ax2 if ax2 is not None else ax
        font_leg = int(cfg_plot.get("font_legend", 10))
        if leg_mode == "fora_direita":
            anchor_x = 1.16 if ax2 is not None else 1.03
            leg = alvo_leg.legend(
                handles_totais,
                labels_totais,
                loc="center left",
                bbox_to_anchor=(anchor_x, 0.5),
                frameon=True,
                fancybox=False,
                edgecolor="black",
                facecolor="white",
                framealpha=0.95,
                fontsize=font_leg,
            )
            rect_layout = (0.0, 0.0, 0.78, 1.0)
        elif leg_mode == "fora_acima":
            ncol_ext = min(3, max(1, len(handles_totais)))
            leg = alvo_leg.legend(
                handles_totais,
                labels_totais,
                loc="lower center",
                bbox_to_anchor=(0.5, 1.03),
                ncol=ncol_ext,
                frameon=True,
                fancybox=False,
                edgecolor="black",
                facecolor="white",
                framealpha=0.95,
                fontsize=font_leg,
            )
            rect_layout = (0.0, 0.0, 1.0, 0.86)
        elif leg_mode == "fora_abaixo":
            ncol_ext = min(3, max(1, len(handles_totais)))
            leg = alvo_leg.legend(
                handles_totais,
                labels_totais,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.17),
                ncol=ncol_ext,
                frameon=True,
                fancybox=False,
                edgecolor="black",
                facecolor="white",
                framealpha=0.95,
                fontsize=font_leg,
            )
            rect_layout = (0.0, 0.14, 1.0, 1.0)
        else:
            leg = alvo_leg.legend(
                handles_totais,
                labels_totais,
                loc=leg_mode,
                frameon=True,
                fancybox=False,
                edgecolor="black",
                facecolor="white",
                framealpha=0.95,
                fontsize=font_leg,
            )
        leg.get_frame().set_linewidth(0.9)
        leg.set_zorder(25)

    if rect_layout is not None:
        fig.tight_layout(rect=rect_layout)
    else:
        fig.tight_layout()
    return fig


def plotar_auditoria_ajustes(
    resultado: ResultadoCurvaEGT,
    cfg_plot: Mapping[str, Any],
    *,
    mostrar_volta: bool = True,
    rotulos_plot: Optional[Mapping[str, str]] = None,
) -> Figure:
    """
    Figura 1×3 de auditoria matemática dos ajustes para uma curva selecionada:
      A) log10(|IDS|) × VGS (Ioff, janela sublimiar e reta de SS)
      B) sqrt(|IDS|) × VGS (janela linear e extrapolação até Vth)
      C) gm (µS) × VGS (pico gm,max e VGS(gm,max))
    """
    largura_base = max(11.5, float(cfg_plot.get("fig_w", 7.8)) * 1.65)
    altura_base = max(4.2, float(cfg_plot.get("fig_h", 5.5)) * 0.78)
    fig, axes = plt.subplots(1, 3, figsize=(largura_base, altura_base), dpi=150)
    try:
        return _preencher_auditoria_ajustes(
            fig,
            axes,
            resultado,
            cfg_plot,
            mostrar_volta=mostrar_volta,
            rotulos_plot=rotulos_plot,
        )
    except Exception:
        plt.close(fig)
        raise


def _preencher_auditoria_ajustes(
    fig: Figure,
    axes: Any,
    resultado: ResultadoCurvaEGT,
    cfg_plot: Mapping[str, Any],
    *,
    mostrar_volta: bool,
    rotulos_plot: Optional[Mapping[str, str]] = None,
) -> Figure:
    rp = rotulos_plot or {}
    lbl_ida = str(rp.get("fwd", "Ida"))
    lbl_volta = str(rp.get("rev", "Volta"))
    lbl_ss_fit = str(rp.get("ss_fit", "Ajuste SS"))
    lbl_vth_extrap = str(rp.get("vth_extrap", "Extrapolação $V_{th}$"))
    lbl_vth_title = str(rp.get("vth_title", "Tensão de Threshold ($V_{th}$)"))
    lbl_gm_title = str(rp.get("gm_title", r"Transcondutância ($g_m$)"))
    lbl_audit_prefix = str(rp.get("audit_suptitle_prefix", "Auditoria de Extração"))
    fig.patch.set_facecolor("white")
    for ax_sub in axes:
        ax_sub.set_facecolor("white")

    usar_virgula = bool(cfg_plot.get("usar_virgula", True))
    font_labels = int(cfg_plot.get("font_labels", 12))
    font_legend = int(cfg_plot.get("font_legend", 10))
    lw, ms = estilo_serie_cfg(cfg_plot)
    cor_ida = cor_da_paleta(0, cfg_plot)
    cor_volta = cor_da_paleta(1, cfg_plot)
    cor_fit = cor_da_paleta(2, cfg_plot)

    ida = resultado.ida
    volta = resultado.volta if (mostrar_volta and resultado.volta is not None) else None

    # --- Subgráfico A: log10(|IDS|) x VGS (SS) ---
    ax_a = axes[0]
    ax_a.plot(
        ida.vgs_ord,
        ida.log_ids_ord,
        linestyle="-",
        marker="o",
        markersize=max(3.0, ms * 0.75),
        linewidth=lw,
        color=cor_ida,
        label=lbl_ida,
        zorder=3,
    )
    if volta is not None:
        ax_a.plot(
            volta.vgs_ord,
            volta.log_ids_ord,
            linestyle="--",
            marker="o",
            markersize=max(2.5, ms * 0.6),
            linewidth=max(1.0, lw * 0.85),
            color=cor_volta,
            alpha=0.85,
            label=lbl_volta,
            zorder=2,
        )
    ax_a.scatter(
        [ida.vgs_ioff],
        [math.log10(ida.ioff)],
        color="#D55E00",
        edgecolor="black",
        s=55,
        zorder=5,
        label=f"$I_{{\\mathrm{{off}}}}$ ({fmt_num(ida.vgs_ioff, 2, usar_virgula)} V)",
    )
    if ida.ss_ajuste is not None and np.isfinite(ida.ss_ajuste.slope):
        aj = ida.ss_ajuste
        vx = np.linspace(aj.vgs_min, aj.vgs_max, 40)
        vy = aj.slope * vx + aj.intercept
        ax_a.axvspan(aj.vgs_min, aj.vgs_max, color=cor_fit, alpha=0.12, zorder=1)
        ax_a.plot(vx, vy, linestyle="-", linewidth=max(2.0, lw * 1.4), color=cor_fit, label=lbl_ss_fit, zorder=6)
        txt_a = (
            f"SS = {fmt_num(aj.valor_parametro, 1, usar_virgula)} mV/dec\n"
            f"$R^2$ = {fmt_num(aj.r2, 4, usar_virgula)}"
        )
        ax_a.text(
            0.04,
            0.95,
            txt_a,
            transform=ax_a.transAxes,
            ha="left",
            va="top",
            fontsize=max(8, font_legend - 1),
            bbox=dict(boxstyle="square,pad=0.3", facecolor="white", edgecolor="black", alpha=0.9),
            zorder=10,
        )

    ax_a.set_xlabel(r"$V_{\mathrm{GS}}$ (V)", fontsize=font_labels)
    ax_a.set_ylabel(r"$\log_{10}(|I_{\mathrm{DS}}|)$", fontsize=font_labels)
    ax_a.set_title("Subthreshold Swing (SS)", fontsize=font_labels, pad=6)
    aplicar_estilo_origin(ax_a, dict(cfg_plot), log_x=False, log_y=False)
    legenda_origin(ax_a, dict(cfg_plot), loc="lower right", fontsize=max(8, font_legend - 1))

    # --- Subgráfico B: sqrt(|IDS|) x VGS (Vth) ---
    ax_b = axes[1]
    escala_sqrt_ma = math.sqrt(1e3)
    ax_b.plot(
        ida.vgs_ord,
        ida.sqrt_ids_ord * escala_sqrt_ma,
        linestyle="-",
        marker="o",
        markersize=max(3.0, ms * 0.75),
        linewidth=lw,
        color=cor_ida,
        label=lbl_ida,
        zorder=3,
    )
    if volta is not None:
        ax_b.plot(
            volta.vgs_ord,
            volta.sqrt_ids_ord * escala_sqrt_ma,
            linestyle="--",
            marker="o",
            markersize=max(2.5, ms * 0.6),
            linewidth=max(1.0, lw * 0.85),
            color=cor_volta,
            alpha=0.85,
            label=lbl_volta,
            zorder=2,
        )

    if ida.vth_ajuste is not None and np.isfinite(ida.vth_ajuste.valor_parametro):
        aj_v = ida.vth_ajuste
        v_dom_fin = ida.vgs_ord[np.isfinite(ida.vgs_ord)]
        if len(v_dom_fin) > 0:
            v_dom_min = float(np.min(v_dom_fin))
            v_dom_max = float(np.max(v_dom_fin))
        else:
            v_dom_min = float(aj_v.vgs_min)
            v_dom_max = float(aj_v.vgs_max)
        span_dom = max(1e-6, v_dom_max - v_dom_min)
        lim_lo = v_dom_min - 0.5 * span_dom
        lim_hi = v_dom_max + 0.5 * span_dom
        v_ext_lo = max(lim_lo, min(float(aj_v.vgs_min), float(aj_v.valor_parametro)))
        v_ext_hi = min(lim_hi, max(float(aj_v.vgs_max), float(aj_v.valor_parametro)))
        if v_ext_hi <= v_ext_lo:
            v_ext_lo = float(aj_v.vgs_min)
            v_ext_hi = float(aj_v.vgs_max)
        vx_ext = np.linspace(v_ext_lo, v_ext_hi, 50)
        vy_ext = (aj_v.slope * vx_ext + aj_v.intercept) * escala_sqrt_ma
        ax_b.axvspan(aj_v.vgs_min, aj_v.vgs_max, color=cor_fit, alpha=0.12, zorder=1)
        ax_b.plot(vx_ext, vy_ext, linestyle="-", linewidth=max(2.0, lw * 1.4), color=cor_fit, label=lbl_vth_extrap, zorder=6)
        ax_b.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9, zorder=1)
        if lim_lo <= float(aj_v.valor_parametro) <= lim_hi:
            ax_b.scatter([aj_v.valor_parametro], [0.0], color=cor_fit, edgecolor="black", s=60, zorder=7)
        linhas_txt = [
            f"$V_{{th}}$ = {fmt_num(aj_v.valor_parametro, 3, usar_virgula)} V",
            f"$R^2$ = {fmt_num(aj_v.r2, 4, usar_virgula)}",
        ]
        if ida.mobilidade is not None:
            if np.isfinite(ida.mobilidade.mu_sat_cm2_Vs):
                linhas_txt.append(
                    f"$\\mu_{{\\mathrm{{sat}}}}$ = {fmt_num(ida.mobilidade.mu_sat_cm2_Vs, 3, usar_virgula)} cm²/V·s"
                )
            elif np.isfinite(ida.mobilidade.mu_ci_A_V2):
                linhas_txt.append(f"$\\mu C_i$ = {fmt_cientifico(ida.mobilidade.mu_ci_A_V2, 2, usar_virgula=usar_virgula)} A/V²")
        if volta is not None and resultado.histerese is not None and np.isfinite(resultado.histerese.delta_vth_V):
            linhas_txt.append(f"$\\Delta V_{{th}}$ = {fmt_num(resultado.histerese.delta_vth_mV, 1, usar_virgula)} mV")
        ax_b.text(
            0.04,
            0.95,
            "\n".join(linhas_txt),
            transform=ax_b.transAxes,
            ha="left",
            va="top",
            fontsize=max(8, font_legend - 1),
            bbox=dict(boxstyle="square,pad=0.3", facecolor="white", edgecolor="black", alpha=0.9),
            zorder=10,
        )

    ax_b.set_xlabel(r"$V_{\mathrm{GS}}$ (V)", fontsize=font_labels)
    ax_b.set_ylabel(r"$\sqrt{|I_{\mathrm{DS}}|}$ ($\mathrm{mA}^{1/2}$)", fontsize=font_labels)
    ax_b.set_title(lbl_vth_title, fontsize=font_labels, pad=6)
    aplicar_estilo_origin(ax_b, dict(cfg_plot), log_x=False, log_y=False)
    legenda_origin(ax_b, dict(cfg_plot), loc="lower right", fontsize=max(8, font_legend - 1))

    # --- Subgráfico C: gm (uS) x VGS ---
    ax_c = axes[2]
    ax_c.plot(
        ida.vgs_ord,
        ida.gm_uS_ord,
        linestyle="-",
        marker="o",
        markersize=max(3.0, ms * 0.75),
        linewidth=lw,
        color=cor_ida,
        label=f"$g_m$ {lbl_ida}",
        zorder=3,
    )
    if volta is not None:
        ax_c.plot(
            volta.vgs_ord,
            volta.gm_uS_ord,
            linestyle="--",
            marker="o",
            markersize=max(2.5, ms * 0.6),
            linewidth=max(1.0, lw * 0.85),
            color=cor_volta,
            alpha=0.85,
            label=f"$g_m$ {lbl_volta}",
            zorder=2,
        )
    if np.isfinite(ida.gm_max_uS) and np.isfinite(ida.vgs_gm_max):
        ax_c.axvline(ida.vgs_gm_max, color=cor_fit, linestyle=":", linewidth=1.1, zorder=2)
        ax_c.scatter([ida.vgs_gm_max], [ida.gm_max_uS], color=cor_fit, edgecolor="black", s=60, zorder=6, label="$g_{m,\\max}$")
        txt_c = (
            f"$g_{{m,\\max}}$ = {fmt_num(ida.gm_max_uS, 2, usar_virgula)} µS\n"
            f"$V_{{GS}}$ = {fmt_num(ida.vgs_gm_max, 2, usar_virgula)} V"
        )
        ax_c.text(
            0.04,
            0.95,
            txt_c,
            transform=ax_c.transAxes,
            ha="left",
            va="top",
            fontsize=max(8, font_legend - 1),
            bbox=dict(boxstyle="square,pad=0.3", facecolor="white", edgecolor="black", alpha=0.9),
            zorder=10,
        )

    ax_c.set_xlabel(r"$V_{\mathrm{GS}}$ (V)", fontsize=font_labels)
    ax_c.set_ylabel(r"$g_m$ ($\mu$S)", fontsize=font_labels)
    ax_c.set_title(lbl_gm_title, fontsize=font_labels, pad=6)
    aplicar_estilo_origin(ax_c, dict(cfg_plot), log_x=False, log_y=False)
    legenda_origin(ax_c, dict(cfg_plot), loc="lower right", fontsize=max(8, font_legend - 1))

    fig.suptitle(f"{lbl_audit_prefix} — {resultado.rotulo}", fontsize=font_labels + 1, fontweight="bold")
    fig.tight_layout()
    return fig


def _series_evolucao_por_grupo(
    grupo: Sequence[ResultadoCurvaEGT],
) -> Dict[str, np.ndarray]:
    """Extrai arrays ordenados por VDS para uma única amostra em `plotar_evolucao_vds`."""
    ord_grp = sorted(grupo, key=lambda r: float(r.curva.vds))
    return {
        "vds": np.array([float(r.curva.vds) for r in ord_grp], dtype=float),
        "ion_ioff": np.array([r.ida.ion_ioff for r in ord_grp], dtype=float),
        "ss_ida": np.array(
            [r.ida.ss_ajuste.valor_parametro if r.ida.ss_ajuste else np.nan for r in ord_grp],
            dtype=float,
        ),
        "vth_ida": np.array(
            [r.ida.vth_ajuste.valor_parametro if r.ida.vth_ajuste else np.nan for r in ord_grp],
            dtype=float,
        ),
        "vth_volta": np.array(
            [
                r.volta.vth_ajuste.valor_parametro
                if (r.volta and r.volta.vth_ajuste)
                else np.nan
                for r in ord_grp
            ],
            dtype=float,
        ),
        "gm_ida": np.array([r.ida.gm_max_uS for r in ord_grp], dtype=float),
        "delta_vth_mv": np.array(
            [r.histerese.delta_vth_mV if r.histerese else np.nan for r in ord_grp],
            dtype=float,
        ),
    }


def plotar_evolucao_vds(
    resultados: Sequence[ResultadoCurvaEGT],
    cfg_plot: Mapping[str, Any],
    *,
    rotulos_plot: Optional[Mapping[str, str]] = None,
) -> Figure:
    """
    Gráfico 2×2 para Modo 2 (Variação de VDS): Ion/Ioff, SS, Vth (Ida/Volta) e gm,max vs. VDS.
    """
    validos = [r for r in resultados if r.curva.vds is not None and np.isfinite(r.curva.vds)]
    if len(validos) < 2 or len(listar_vds_distintos(validos)) < 2:
        raise ValueError("São necessários pelo menos 2 valores distintos de VDS para plotar a evolução.")

    grupos_dict: Dict[str, List[ResultadoCurvaEGT]] = {}
    for r in validos:
        am_nome = str(r.curva.amostra or r.rotulo or "Amostra").strip() or "Amostra"
        grupos_dict.setdefault(am_nome, []).append(r)

    grupos_series: List[Tuple[str, Dict[str, np.ndarray]]] = [
        (am_nome, _series_evolucao_por_grupo(lista_r))
        for am_nome, lista_r in grupos_dict.items()
    ]

    larg = max(9.0, float(cfg_plot.get("fig_w", 7.8)) * 1.2)
    alt = max(6.8, float(cfg_plot.get("fig_h", 5.5)) * 1.2)
    fig, axes = plt.subplots(2, 2, figsize=(larg, alt), dpi=150)
    try:
        return _preencher_evolucao_vds(
            fig,
            axes,
            grupos_series,
            cfg_plot,
            rotulos_plot=rotulos_plot,
        )
    except Exception:
        plt.close(fig)
        raise


def _preencher_evolucao_vds(
    fig: Figure,
    axes: Any,
    grupos_series: Sequence[Tuple[str, Dict[str, np.ndarray]]],
    cfg_plot: Mapping[str, Any],
    *,
    rotulos_plot: Optional[Mapping[str, str]] = None,
) -> Figure:
    rp = rotulos_plot or {}
    lbl_ida = str(rp.get("fwd", "Ida"))
    lbl_volta = str(rp.get("rev", "Volta"))
    lbl_evol_prefix = str(rp.get("evol_suptitle_prefix", r"Evolução dos Parâmetros com $V_{DS}$"))
    lbl_evol_multi = str(rp.get("evol_multi", "Múltiplas Amostras"))
    fig.patch.set_facecolor("white")
    for ax_sub in axes.ravel():
        ax_sub.set_facecolor("white")

    lw, ms = estilo_serie_cfg(cfg_plot)
    font_labels = int(cfg_plot.get("font_labels", 12))
    ax00, ax01, ax10, ax11 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    multi_amostra = len(grupos_series) > 1
    tem_delta_global = any(
        bool(np.any(np.isfinite(s["delta_vth_mv"]))) for _, s in grupos_series
    )
    ax11_r = ax11.twinx() if tem_delta_global else None

    if not multi_amostra:
        amostra_tit, s = grupos_series[0]
        c0 = cor_da_paleta(0, cfg_plot)
        c1 = cor_da_paleta(1, cfg_plot)
        c2 = cor_da_paleta(2, cfg_plot)
        vds = s["vds"]
        ion_ioff = s["ion_ioff"]
        ss_ida = s["ss_ida"]
        vth_ida = s["vth_ida"]
        vth_volta = s["vth_volta"]
        gm_ida = s["gm_ida"]
        delta_vth_mv = s["delta_vth_mv"]

        m_io = np.isfinite(ion_ioff) & (ion_ioff > 0.0)
        if np.any(m_io):
            ax00.plot(vds[m_io], ion_ioff[m_io], "-o", color=c0, linewidth=lw, markersize=ms, label=lbl_ida)

        m_ss = np.isfinite(ss_ida)
        if np.any(m_ss):
            ax01.plot(vds[m_ss], ss_ida[m_ss], "-s", color=c1, linewidth=lw, markersize=ms, label=f"SS {lbl_ida}")

        m_vi = np.isfinite(vth_ida)
        if np.any(m_vi):
            ax10.plot(vds[m_vi], vth_ida[m_vi], "-o", color=c0, linewidth=lw, markersize=ms, label=f"$V_{{th}}$ {lbl_ida}")
        m_vv = np.isfinite(vth_volta)
        if np.any(m_vv):
            ax10.plot(vds[m_vv], vth_volta[m_vv], "--^", color=c2, linewidth=lw, markersize=ms, label=f"$V_{{th}}$ {lbl_volta}")

        m_gm = np.isfinite(gm_ida)
        if np.any(m_gm):
            ax11.plot(vds[m_gm], gm_ida[m_gm], "-D", color=c0, linewidth=lw, markersize=ms, label=f"$g_{{m,\\max}}$ {lbl_ida}")
        m_dv = np.isfinite(delta_vth_mv)
        if ax11_r is not None and np.any(m_dv):
            ax11_r.plot(
                vds[m_dv],
                delta_vth_mv[m_dv],
                ":o",
                color=c1,
                linewidth=max(1.2, lw * 0.9),
                markersize=ms,
                label=r"$\Delta V_{th}$",
            )
    else:
        marcadores = ("o", "s", "^", "D", "v", "P", "X")
        for idx_a, (am_nome, s) in enumerate(grupos_series):
            cor = cor_da_paleta(idx_a, cfg_plot)
            mk = marcadores[idx_a % len(marcadores)]
            vds = s["vds"]
            ion_ioff = s["ion_ioff"]
            ss_ida = s["ss_ida"]
            vth_ida = s["vth_ida"]
            vth_volta = s["vth_volta"]
            gm_ida = s["gm_ida"]
            delta_vth_mv = s["delta_vth_mv"]

            m_io = np.isfinite(ion_ioff) & (ion_ioff > 0.0)
            if np.any(m_io):
                ax00.plot(
                    vds[m_io],
                    ion_ioff[m_io],
                    linestyle="-",
                    marker=mk,
                    color=cor,
                    linewidth=lw,
                    markersize=ms,
                    label=am_nome,
                )

            m_ss = np.isfinite(ss_ida)
            if np.any(m_ss):
                ax01.plot(
                    vds[m_ss],
                    ss_ida[m_ss],
                    linestyle="-",
                    marker=mk,
                    color=cor,
                    linewidth=lw,
                    markersize=ms,
                    label=am_nome,
                )

            m_vi = np.isfinite(vth_ida)
            if np.any(m_vi):
                ax10.plot(
                    vds[m_vi],
                    vth_ida[m_vi],
                    linestyle="-",
                    marker=mk,
                    color=cor,
                    linewidth=lw,
                    markersize=ms,
                    label=f"{am_nome} ({lbl_ida})",
                )
            m_vv = np.isfinite(vth_volta)
            if np.any(m_vv):
                ax10.plot(
                    vds[m_vv],
                    vth_volta[m_vv],
                    linestyle="--",
                    marker=mk,
                    color=cor,
                    linewidth=lw,
                    markersize=ms,
                    label=f"{am_nome} ({lbl_volta})",
                )

            m_gm = np.isfinite(gm_ida)
            if np.any(m_gm):
                ax11.plot(
                    vds[m_gm],
                    gm_ida[m_gm],
                    linestyle="-",
                    marker=mk,
                    color=cor,
                    linewidth=lw,
                    markersize=ms,
                    label=am_nome,
                )
            m_dv = np.isfinite(delta_vth_mv)
            if ax11_r is not None and np.any(m_dv):
                ax11_r.plot(
                    vds[m_dv],
                    delta_vth_mv[m_dv],
                    linestyle=":",
                    marker=mk,
                    color=cor,
                    linewidth=max(1.2, lw * 0.9),
                    markersize=ms,
                    label=f"{am_nome} ($\\Delta V_{{th}}$)",
                )

    ax00.set_xlabel(r"$V_{\mathrm{DS}}$ (V)", fontsize=font_labels)
    ax00.set_ylabel(r"$I_{\mathrm{on}} / I_{\mathrm{off}}$", fontsize=font_labels)
    aplicar_estilo_origin(ax00, dict(cfg_plot), log_x=False, log_y=True)
    _configurar_eixo_log_y(ax00, cfg_plot)
    if multi_amostra and ax00.get_legend_handles_labels()[0]:
        legenda_origin(ax00, dict(cfg_plot), loc="best")

    ax01.set_xlabel(r"$V_{\mathrm{DS}}$ (V)", fontsize=font_labels)
    ax01.set_ylabel("SS (mV/dec)", fontsize=font_labels)
    aplicar_estilo_origin(ax01, dict(cfg_plot), log_x=False, log_y=False)
    if multi_amostra and ax01.get_legend_handles_labels()[0]:
        legenda_origin(ax01, dict(cfg_plot), loc="best")

    ax10.set_xlabel(r"$V_{\mathrm{DS}}$ (V)", fontsize=font_labels)
    ax10.set_ylabel(r"$V_{th}$ (V)", fontsize=font_labels)
    aplicar_estilo_origin(ax10, dict(cfg_plot), log_x=False, log_y=False)
    if ax10.get_legend_handles_labels()[0]:
        legenda_origin(ax10, dict(cfg_plot), loc="best")

    ax11.set_xlabel(r"$V_{\mathrm{DS}}$ (V)", fontsize=font_labels)
    ax11.set_ylabel(r"$g_{m,\max}$ ($\mu$S)", fontsize=font_labels)
    if ax11_r is not None:
        ax11_r.set_ylabel(r"$\Delta V_{th}$ (mV)", fontsize=font_labels)
        aplicar_estilo_origin(ax11, dict(cfg_plot), log_x=False, log_y=False, right_spine=False)
        ax11_r.tick_params(axis="y", direction=cfg_plot.get("tick_dir", "in"), labelsize=int(cfg_plot.get("font_ticks", 10)))
        h1, l1 = ax11.get_legend_handles_labels()
        h2, l2 = ax11_r.get_legend_handles_labels()
        if h1 or h2:
            leg = ax11_r.legend(h1 + h2, l1 + l2, loc="best", frameon=True, fancybox=False, edgecolor="black", fontsize=int(cfg_plot.get("font_legend", 10)))
            leg.get_frame().set_linewidth(0.9)
    else:
        aplicar_estilo_origin(ax11, dict(cfg_plot), log_x=False, log_y=False)
        if multi_amostra and ax11.get_legend_handles_labels()[0]:
            legenda_origin(ax11, dict(cfg_plot), loc="best")

    if not multi_amostra:
        fig.suptitle(
            f"{lbl_evol_prefix} — {grupos_series[0][0]}",
            fontsize=font_labels + 1,
            fontweight="bold",
        )
    else:
        fig.suptitle(
            f"{lbl_evol_prefix} — {lbl_evol_multi}",
            fontsize=font_labels + 1,
            fontweight="bold",
        )
    fig.tight_layout()
    return fig


def _extrair_valor_metrica_ramo(
    ramo: Optional[ParametrosRamoEGT],
    histerese: Optional[AnaliseHistereseEGT],
    chave: str,
) -> float:
    if chave == "delta_vth":
        return float(histerese.delta_vth_mV) if histerese else float("nan")
    if ramo is None:
        return float("nan")
    if chave == "ion_ioff":
        return float(ramo.ion_ioff)
    if chave == "ss":
        return float(ramo.ss_ajuste.valor_parametro) if ramo.ss_ajuste else float("nan")
    if chave == "vth":
        return float(ramo.vth_ajuste.valor_parametro) if ramo.vth_ajuste else float("nan")
    if chave == "gm_max":
        return float(ramo.gm_max_uS)
    if chave == "mobilidade":
        return float(ramo.mobilidade.mu_sat_cm2_Vs) if ramo.mobilidade else float("nan")
    return float("nan")


def _chave_vds(vds: Optional[float]) -> Optional[float]:
    if vds is None or not np.isfinite(vds):
        return None
    val = round(float(vds), 4)
    return 0.0 if val == 0.0 else val


def listar_vds_distintos(resultados: Sequence[ResultadoCurvaEGT]) -> List[float]:
    """Retorna os valores distintos de VDS presentes nas curvas, ordenados crescentemente."""
    chaves = {_chave_vds(r.curva.vds) for r in resultados}
    return sorted(v for v in chaves if v is not None)


def filtrar_resultados_por_vds(
    resultados: Sequence[ResultadoCurvaEGT],
    vds_filtro: Optional[float],
) -> List[ResultadoCurvaEGT]:
    """Filtra resultados por um valor específico de VDS (ou retorna todos se `vds_filtro is None`)."""
    if vds_filtro is None:
        return list(resultados)
    alvo = _chave_vds(vds_filtro)
    if alvo is None:
        return list(resultados)
    filtrados: List[ResultadoCurvaEGT] = []
    for r in resultados:
        vk = _chave_vds(r.curva.vds)
        if vk is not None and abs(vk - alvo) <= 5e-5:
            filtrados.append(r)
    return filtrados


def _encurtar_rotulo_curva_x(rotulo: str) -> str:
    texto = str(rotulo or "").strip()
    texto = re.sub(r"\s*\|\s*VDS\s*=\s*", "\n", texto, flags=re.IGNORECASE)
    texto = re.sub(r"\s*\|\s*", "\n", texto)
    return texto


def _calcular_rotacao_x(labels: Sequence[str]) -> Tuple[int, str, Optional[str]]:
    linhas = [parte for lb in labels for parte in str(lb or "").splitlines() if parte]
    max_len = max((len(p) for p in linhas), default=0)
    n_cat = len(labels)
    if n_cat > 10:
        return 60, "right", "anchor"
    if n_cat >= 5 or max_len > 12:
        return 45, "right", "anchor"
    return 0, "center", None


def _resumo_grupo_metrica(
    grupo: Sequence[ResultadoCurvaEGT],
    m_key: str,
    *,
    ramo_volta: bool,
    is_log: bool,
) -> Tuple[float, float, int]:
    vals = np.array(
        [
            _extrair_valor_metrica_ramo(r.volta if ramo_volta else r.ida, r.histerese, m_key)
            for r in grupo
        ],
        dtype=float,
    )
    vals = vals[np.isfinite(vals)]
    if is_log:
        vals = vals[vals > 0.0]
    if vals.size == 0:
        return float("nan"), 0.0, 0
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0), int(vals.size)


def _yerr_seguro(means: np.ndarray, stds: np.ndarray, counts: np.ndarray, *, is_log: bool) -> Any:
    mask = np.asarray(counts, dtype=int) > 1
    if not np.any(mask):
        return None
    err = np.where(mask, stds, 0.0)
    if is_log:
        err_lo = np.minimum(err, np.abs(means) * 0.85)
        return np.vstack([err_lo, err])
    return err


def _configurar_eixo_x_comparacao(
    ax: Axes,
    x_pos: np.ndarray,
    labels_x: Sequence[str],
    *,
    exibir_labels: bool,
    rot_x: int,
    ha_x: str,
    rot_mode_x: Optional[str],
    fontsize_ticks: int,
) -> None:
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.set_xticks(x_pos)
    if exibir_labels:
        kw_rot: Dict[str, Any] = {"rotation": rot_x, "ha": ha_x, "fontsize": fontsize_ticks}
        if rot_mode_x:
            kw_rot["rotation_mode"] = rot_mode_x
        ax.set_xticklabels(labels_x, **kw_rot)
        ax.tick_params(axis="x", labelbottom=True)
    else:
        ax.set_xticklabels([])
        ax.tick_params(axis="x", labelbottom=False)


def plotar_comparacao_figuras_merito(
    resultados: Sequence[ResultadoCurvaEGT],
    cfg_plot: Mapping[str, Any],
    *,
    modo_comparacao: Optional[str] = None,
    vds_filtro: Optional[float] = None,
    agrupar_por_amostra: bool = False,
    incluir_volta: bool = True,
    metricas: Optional[Sequence[str]] = None,
    rotulos_plot: Optional[Mapping[str, str]] = None,
) -> Figure:
    """
    Gráfico comparativo de figuras de mérito entre curvas sem jamais misturar
    valores distintos de VDS na mesma média:
      - `modo_comparacao="por_curva"`: uma barra (ou par Ida/Volta) por curva filtrada.
      - `modo_comparacao="amostra_x_vds"`: amostras no eixo X, barras lado a lado
        coloridas por VDS com legenda global única no topo e média ± DP apenas para
        réplicas que compartilham o mesmo `(Amostra, VDS)`.
      - `modo_comparacao="media_por_vds"`: média ± DP agregada por VDS entre amostras.
      - `agrupar_por_amostra=True` (retrocompatível): agrupa estritamente por `(Amostra, VDS)`.
    """
    if vds_filtro is None and len(resultados) < 2:
        raise ValueError("São necessárias pelo menos 2 curvas ativas para comparar figuras de mérito.")

    res_filt = filtrar_resultados_por_vds(resultados, vds_filtro)
    if not res_filt:
        raise ValueError("Nenhuma curva ativa corresponde ao filtro de VDS selecionado.")
    if vds_filtro is None and len(res_filt) < 2:
        raise ValueError("São necessárias pelo menos 2 curvas ativas para comparar figuras de mérito.")

    modos_validos = {"por_curva", "amostra_x_vds", "media_por_vds"}
    if modo_comparacao is not None:
        modo_efetivo = str(modo_comparacao).strip()
        if modo_efetivo not in modos_validos:
            raise ValueError(f"modo_comparacao inválido: '{modo_comparacao}'. Use {sorted(modos_validos)}.")
    elif agrupar_por_amostra:
        modo_efetivo = "agrupado_amostra_vds"
    else:
        modo_efetivo = "por_curva"

    rp = rotulos_plot or {}
    lbl_vds_nd = str(rp.get("vds_nd", "VDS n/d"))
    specs_metricas: Dict[str, Tuple[str, str, bool, bool]] = {
        # chave: (titulo, ylabel, is_log, suporta_volta)
        "ion_ioff": (str(rp.get("merit_ion_ioff", r"Razão $I_{\mathrm{on}}/I_{\mathrm{off}}$")), r"$I_{\mathrm{on}} / I_{\mathrm{off}}$", True, False),
        "ss": ("Subthreshold Swing (SS)", "SS (mV/dec)", False, True),
        "vth": (str(rp.get("vth_title", r"Tensão de Threshold ($V_{th}$)")), r"$V_{th}$ (V)", False, True),
        "gm_max": (str(rp.get("merit_gm", r"Transcondutância ($g_{m,\max}$)")), r"$g_{m,\max}$ ($\mu$S)", False, True),
        "mobilidade": (str(rp.get("merit_mob", r"Mobilidade ($\mu_{\mathrm{sat}}$)")), r"$\mu_{\mathrm{sat}}$ ($\mathrm{cm}^2/\mathrm{V\cdot s}$)", False, True),
        "delta_vth": (str(rp.get("merit_hyst", r"Histerese ($\Delta V_{th}$)")), r"$\Delta V_{th}$ (mV)", False, False),
    }

    if metricas is not None:
        escolhidas = [str(m).strip() for m in metricas if str(m).strip() in specs_metricas]
        if not escolhidas:
            raise ValueError(f"Nenhuma métrica válida selecionada em {metricas}.")
    else:
        escolhidas = ["ion_ioff", "ss", "vth", "gm_max"]
        tem_mob = any(
            np.isfinite(_extrair_valor_metrica_ramo(r.ida, r.histerese, "mobilidade"))
            or (incluir_volta and np.isfinite(_extrair_valor_metrica_ramo(r.volta, r.histerese, "mobilidade")))
            for r in res_filt
        )
        if tem_mob:
            escolhidas.append("mobilidade")
        tem_dvth = any(np.isfinite(_extrair_valor_metrica_ramo(r.ida, r.histerese, "delta_vth")) for r in res_filt)
        if tem_dvth:
            escolhidas.append("delta_vth")

    n_m = len(escolhidas)
    if n_m == 1:
        nrows, ncols = 1, 1
    elif n_m == 2:
        nrows, ncols = 1, 2
    elif n_m == 3:
        nrows, ncols = 1, 3
    elif n_m == 4:
        nrows, ncols = 2, 2
    else:
        nrows, ncols = 2, 3

    usar_virgula = bool(cfg_plot.get("usar_virgula", True))
    font_labels = int(cfg_plot.get("font_labels", 12))
    font_ticks = int(cfg_plot.get("font_ticks", 10))
    font_legend = int(cfg_plot.get("font_legend", 10))
    c_ida = cor_da_paleta(0, cfg_plot)
    c_volta = cor_da_paleta(1, cfg_plot)

    # Preparação das categorias e grupos sem jamais misturar VDS distintos na mesma média
    amostras_ord: List[str] = []
    vds_keys: List[Optional[float]] = []
    buckets_av: Dict[Tuple[str, Optional[float]], List[ResultadoCurvaEGT]] = {}
    lista_grupos: List[List[ResultadoCurvaEGT]] = []
    labels_x: List[str] = []

    if modo_efetivo == "amostra_x_vds":
        vds_nums = sorted({vk for vk in (_chave_vds(r.curva.vds) for r in res_filt) if vk is not None})
        tem_none = any(_chave_vds(r.curva.vds) is None for r in res_filt)
        vds_keys = list(vds_nums) + ([None] if tem_none else [])
        for r in res_filt:
            am = str(r.curva.amostra or r.rotulo).strip()
            vk = _chave_vds(r.curva.vds)
            if am not in amostras_ord:
                amostras_ord.append(am)
            buckets_av.setdefault((am, vk), []).append(r)
        labels_x = list(amostras_ord)
        n_cat = len(amostras_ord)
        n_barras_subplot = max(1, n_cat * max(1, len(vds_keys)))
    elif modo_efetivo == "agrupado_amostra_vds":
        grupos_av: Dict[Tuple[str, Optional[float]], List[ResultadoCurvaEGT]] = {}
        for r in res_filt:
            am = str(r.curva.amostra or r.rotulo).strip()
            vk = _chave_vds(r.curva.vds)
            grupos_av.setdefault((am, vk), []).append(r)
        for (am, vk), gr in grupos_av.items():
            lista_grupos.append(gr)
            vds_txt = f"{_formatar_vds_curto(vk, usar_virgula)} V" if vk is not None else lbl_vds_nd
            suf_n = f" (n={len(gr)})" if len(gr) > 1 else ""
            labels_x.append(f"{am}\n{vds_txt}{suf_n}")
        n_cat = len(lista_grupos)
        n_barras_subplot = n_cat * (2 if incluir_volta else 1)
    elif modo_efetivo == "media_por_vds":
        grupos_v: Dict[Optional[float], List[ResultadoCurvaEGT]] = {}
        for r in res_filt:
            vk = _chave_vds(r.curva.vds)
            grupos_v.setdefault(vk, []).append(r)
        chaves_v_ord = sorted((k for k in grupos_v if k is not None)) + ([None] if None in grupos_v else [])
        for vk in chaves_v_ord:
            gr = grupos_v[vk]
            lista_grupos.append(gr)
            vds_txt = f"{_formatar_vds_curto(vk, usar_virgula)} V" if vk is not None else lbl_vds_nd
            labels_x.append(f"{vds_txt}\n(n={len(gr)})")
        n_cat = len(lista_grupos)
        n_barras_subplot = n_cat * (2 if incluir_volta else 1)
    else:  # "por_curva"
        lista_grupos = [[r] for r in res_filt]
        labels_x = [_encurtar_rotulo_curva_x(r.rotulo) for r in res_filt]
        n_cat = len(lista_grupos)
        n_barras_subplot = n_cat * (2 if incluir_volta else 1)

    rot_x, ha_x, rot_mode_x = _calcular_rotacao_x(labels_x)
    larg_sub = max(3.6, 2.2 + 0.42 * n_barras_subplot)
    larg = min(22.0, max(float(cfg_plot.get("fig_w", 7.8)) * (1.55 if ncols == 3 else 1.25), ncols * larg_sub))
    extra_alt_rot = 0.7 if rot_x > 0 else 0.0
    extra_alt_leg = 0.6 if modo_efetivo == "amostra_x_vds" else 0.0
    alt = max(4.6, float(cfg_plot.get("fig_h", 5.5)) * (1.28 if nrows == 2 else 0.88) + extra_alt_rot + extra_alt_leg)

    fig, axes_arr = plt.subplots(nrows, ncols, figsize=(larg, alt), dpi=150, squeeze=False)
    try:
        return _preencher_comparacao_figuras_merito(
            fig,
            axes_arr,
            cfg_plot,
            escolhidas=escolhidas,
            specs_metricas=specs_metricas,
            modo_efetivo=modo_efetivo,
            vds_filtro=vds_filtro,
            incluir_volta=incluir_volta,
            usar_virgula=usar_virgula,
            font_labels=font_labels,
            font_ticks=font_ticks,
            font_legend=font_legend,
            c_ida=c_ida,
            c_volta=c_volta,
            amostras_ord=amostras_ord,
            vds_keys=vds_keys,
            buckets_av=buckets_av,
            lista_grupos=lista_grupos,
            labels_x=labels_x,
            n_cat=n_cat,
            rot_x=rot_x,
            ha_x=ha_x,
            rot_mode_x=rot_mode_x,
            nrows=nrows,
            ncols=ncols,
            rotulos_plot=rotulos_plot,
        )
    except Exception:
        plt.close(fig)
        raise


def _preencher_comparacao_figuras_merito(
    fig: Figure,
    axes_arr: Any,
    cfg_plot: Mapping[str, Any],
    *,
    escolhidas: Sequence[str],
    specs_metricas: Mapping[str, Tuple[str, str, bool, bool]],
    modo_efetivo: str,
    vds_filtro: Optional[float],
    incluir_volta: bool,
    usar_virgula: bool,
    font_labels: int,
    font_ticks: int,
    font_legend: int,
    c_ida: Any,
    c_volta: Any,
    amostras_ord: Sequence[str],
    vds_keys: Sequence[Optional[float]],
    buckets_av: Mapping[Tuple[str, Optional[float]], List[ResultadoCurvaEGT]],
    lista_grupos: Sequence[List[ResultadoCurvaEGT]],
    labels_x: Sequence[str],
    n_cat: int,
    rot_x: int,
    ha_x: str,
    rot_mode_x: Optional[str],
    nrows: int,
    ncols: int,
    rotulos_plot: Optional[Mapping[str, str]] = None,
) -> Figure:
    rp = rotulos_plot or {}
    lbl_ida = str(rp.get("fwd", "Ida"))
    lbl_volta = str(rp.get("rev", "Volta"))
    lbl_vds_nd = str(rp.get("vds_nd", "VDS n/d"))
    lbl_cmp_prefix = str(rp.get("cmp_suptitle_prefix", "Comparação de Figuras de Mérito"))
    lbl_fwd_solid = str(rp.get("fwd_solid", "Ida (sólida)"))
    lbl_rev_hatched = str(rp.get("rev_hatched", "Volta (hachura)"))
    fig.patch.set_facecolor("white")
    n_m = len(escolhidas)
    axes_flat = list(axes_arr.ravel())
    for ax_sub in axes_flat:
        ax_sub.set_facecolor("white")
    x_pos = np.arange(n_cat, dtype=float)
    fs_xtick = max(7, font_ticks - (2 if n_cat > 8 else 1))
    algum_volta_global = False

    for idx_m, m_key in enumerate(escolhidas):
        ax = axes_flat[idx_m]
        titulo_m, ylabel_m, is_log, suporta_volta = specs_metricas[m_key]
        todos_vals_log: List[np.ndarray] = []
        todos_vals_lin: List[float] = []

        if modo_efetivo == "amostra_x_vds":
            n_v = max(1, len(vds_keys))
            slot_v = min(0.28, 0.80 / n_v) if n_v == 1 else 0.80 / n_v
            # Verifica se algum (Amostra, VDS) possui dado finito de Volta
            tem_volta_m = False
            if incluir_volta and suporta_volta:
                for am in amostras_ord:
                    for vk in vds_keys:
                        gr_av = buckets_av.get((am, vk), [])
                        if gr_av:
                            mv, _, _ = _resumo_grupo_metrica(gr_av, m_key, ramo_volta=True, is_log=is_log)
                            if np.isfinite(mv):
                                tem_volta_m = True
                                break
                    if tem_volta_m:
                        break
            if tem_volta_m:
                algum_volta_global = True

            for j_v, vk in enumerate(vds_keys):
                cor_vds = cor_da_paleta(j_v, cfg_plot)
                offset_v = (j_v - (n_v - 1) / 2.0) * slot_v
                mi_l: List[float] = []
                ei_l: List[float] = []
                ci_l: List[int] = []
                mv_l: List[float] = []
                ev_l: List[float] = []
                cv_l: List[int] = []
                for am in amostras_ord:
                    gr_av = buckets_av.get((am, vk), [])
                    mi, ei, ci_n = _resumo_grupo_metrica(gr_av, m_key, ramo_volta=False, is_log=is_log)
                    mv, ev, cv_n = _resumo_grupo_metrica(gr_av, m_key, ramo_volta=True, is_log=is_log)
                    mi_l.append(mi)
                    ei_l.append(ei)
                    ci_l.append(ci_n)
                    mv_l.append(mv)
                    ev_l.append(ev)
                    cv_l.append(cv_n)

                arr_i = np.array(mi_l, dtype=float)
                err_i = np.array(ei_l, dtype=float)
                cnt_i = np.array(ci_l, dtype=int)
                arr_v = np.array(mv_l, dtype=float)
                err_v = np.array(ev_l, dtype=float)
                cnt_v = np.array(cv_l, dtype=int)

                mask_i = np.isfinite(arr_i) & ((arr_i > 0.0) if is_log else True)
                mask_v = np.isfinite(arr_v) & ((arr_v > 0.0) if is_log else True)

                if tem_volta_m:
                    w_sub = slot_v * 0.44
                    if np.any(mask_i):
                        yerr_i = _yerr_seguro(arr_i[mask_i], err_i[mask_i], cnt_i[mask_i], is_log=is_log)
                        ax.bar(
                            x_pos[mask_i] + offset_v - w_sub / 2.0,
                            arr_i[mask_i],
                            width=w_sub,
                            color=cor_vds,
                            edgecolor="black",
                            linewidth=0.75,
                            yerr=yerr_i,
                            capsize=3 if yerr_i is not None else 0,
                            zorder=3,
                        )
                    if np.any(mask_v):
                        yerr_v = _yerr_seguro(arr_v[mask_v], err_v[mask_v], cnt_v[mask_v], is_log=is_log)
                        ax.bar(
                            x_pos[mask_v] + offset_v + w_sub / 2.0,
                            arr_v[mask_v],
                            width=w_sub,
                            color=cor_vds,
                            edgecolor="black",
                            linewidth=0.75,
                            hatch="//",
                            alpha=0.62,
                            yerr=yerr_v,
                            capsize=3 if yerr_v is not None else 0,
                            zorder=3,
                        )
                else:
                    w_sub = slot_v * 0.84
                    if np.any(mask_i):
                        yerr_i = _yerr_seguro(arr_i[mask_i], err_i[mask_i], cnt_i[mask_i], is_log=is_log)
                        ax.bar(
                            x_pos[mask_i] + offset_v,
                            arr_i[mask_i],
                            width=w_sub,
                            color=cor_vds,
                            edgecolor="black",
                            linewidth=0.8,
                            yerr=yerr_i,
                            capsize=3 if yerr_i is not None else 0,
                            zorder=3,
                        )

                if is_log:
                    if np.any(mask_i):
                        todos_vals_log.append(arr_i[mask_i])
                        todos_vals_log.append(arr_i[mask_i] + np.where(cnt_i[mask_i] > 1, err_i[mask_i], 0.0))
                else:
                    todos_vals_lin.extend(arr_i[np.isfinite(arr_i)].tolist())
                    todos_vals_lin.extend(arr_v[np.isfinite(arr_v)].tolist())
        else:
            mi_l = []
            ei_l = []
            ci_l = []
            mv_l = []
            ev_l = []
            cv_l = []
            for gr in lista_grupos:
                mi, ei, ci_n = _resumo_grupo_metrica(gr, m_key, ramo_volta=False, is_log=is_log)
                mv, ev, cv_n = _resumo_grupo_metrica(gr, m_key, ramo_volta=True, is_log=is_log)
                mi_l.append(mi)
                ei_l.append(ei)
                ci_l.append(ci_n)
                mv_l.append(mv)
                ev_l.append(ev)
                cv_l.append(cv_n)

            arr_i = np.array(mi_l, dtype=float)
            err_i = np.array(ei_l, dtype=float)
            cnt_i = np.array(ci_l, dtype=int)
            arr_v = np.array(mv_l, dtype=float)
            err_v = np.array(ev_l, dtype=float)
            cnt_v = np.array(cv_l, dtype=int)

            tem_volta_m = bool(incluir_volta and suporta_volta and np.any(np.isfinite(arr_v)))
            mask_i = np.isfinite(arr_i) & ((arr_i > 0.0) if is_log else True)
            mask_v = np.isfinite(arr_v) & ((arr_v > 0.0) if is_log else True)

            if tem_volta_m:
                w_bar = 0.36
                if np.any(mask_i):
                    yerr_i = _yerr_seguro(arr_i[mask_i], err_i[mask_i], cnt_i[mask_i], is_log=is_log)
                    ax.bar(
                        x_pos[mask_i] - w_bar / 2.0,
                        arr_i[mask_i],
                        width=w_bar,
                        color=c_ida,
                        edgecolor="black",
                        linewidth=0.8,
                        yerr=yerr_i,
                        capsize=4 if yerr_i is not None else 0,
                        label=lbl_ida,
                        zorder=3,
                    )
                if np.any(mask_v):
                    yerr_v = _yerr_seguro(arr_v[mask_v], err_v[mask_v], cnt_v[mask_v], is_log=is_log)
                    ax.bar(
                        x_pos[mask_v] + w_bar / 2.0,
                        arr_v[mask_v],
                        width=w_bar,
                        color=c_volta,
                        edgecolor="black",
                        linewidth=0.8,
                        hatch="//",
                        alpha=0.85,
                        yerr=yerr_v,
                        capsize=4 if yerr_v is not None else 0,
                        label=lbl_volta,
                        zorder=3,
                    )
            else:
                w_bar = 0.56
                cores_bar = [cor_da_paleta(k, cfg_plot) for k in range(len(lista_grupos))]
                if np.any(mask_i):
                    yerr_i = _yerr_seguro(arr_i[mask_i], err_i[mask_i], cnt_i[mask_i], is_log=is_log)
                    ax.bar(
                        x_pos[mask_i],
                        arr_i[mask_i],
                        width=w_bar,
                        color=[cores_bar[k] for k in np.flatnonzero(mask_i)],
                        edgecolor="black",
                        linewidth=0.8,
                        yerr=yerr_i,
                        capsize=4 if yerr_i is not None else 0,
                        zorder=3,
                    )

            if is_log:
                if np.any(mask_i):
                    todos_vals_log.append(arr_i[mask_i])
                    todos_vals_log.append(arr_i[mask_i] + np.where(cnt_i[mask_i] > 1, err_i[mask_i], 0.0))
            else:
                todos_vals_lin.extend(arr_i[np.isfinite(arr_i)].tolist())
                todos_vals_lin.extend(arr_v[np.isfinite(arr_v)].tolist())

            if tem_volta_m:
                legenda_origin(ax, dict(cfg_plot), loc="best", fontsize=max(8, font_legend - 1))

        if not is_log and any(v < 0.0 for v in todos_vals_lin):
            ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9, zorder=1)

        ax.set_ylabel(ylabel_m, fontsize=font_labels)
        ax.set_title(titulo_m, fontsize=font_labels, pad=6)
        aplicar_estilo_origin(ax, dict(cfg_plot), log_x=False, log_y=is_log)
        if is_log:
            _configurar_eixo_log_y(ax, cfg_plot)
            if todos_vals_log:
                y_lo, y_hi = _limites_decadas_log(todos_vals_log)
                ax.set_ylim(y_lo, y_hi)

        row_idx = idx_m // ncols
        exibir_x = not (nrows == 2 and row_idx == 0)
        _configurar_eixo_x_comparacao(
            ax,
            x_pos,
            labels_x,
            exibir_labels=exibir_x,
            rot_x=rot_x,
            ha_x=ha_x,
            rot_mode_x=rot_mode_x,
            fontsize_ticks=fs_xtick,
        )

    for k in range(n_m, len(axes_flat)):
        axes_flat[k].set_visible(False)

    nomes_modo = {
        "por_curva": str(rp.get("cmp_mode_por_curva", "Por Curva")),
        "amostra_x_vds": str(rp.get("cmp_mode_amostra_x_vds", "Por Amostra × VDS")),
        "media_por_vds": str(rp.get("cmp_mode_media_por_vds", "Média entre Amostras por VDS (± DP)")),
        "agrupado_amostra_vds": str(rp.get("cmp_mode_agrupado", "Média ± DP por (Amostra, VDS)")),
    }
    sub_modo = nomes_modo.get(modo_efetivo, str(rp.get("cmp_default", "Comparação")))
    if vds_filtro is not None and np.isfinite(vds_filtro):
        sub_modo = f"{sub_modo} | VDS = {_formatar_vds_curto(float(vds_filtro), usar_virgula)} V"

    fig.suptitle(f"{lbl_cmp_prefix} ({sub_modo})", fontsize=font_labels + 1, fontweight="bold", y=0.985)

    rect_top = 0.94
    if modo_efetivo == "amostra_x_vds":
        handles_globais: List[Patch] = [
            Patch(
                facecolor=cor_da_paleta(j_v, cfg_plot),
                edgecolor="black",
                linewidth=0.8,
                label=(f"VDS = {_formatar_vds_curto(vk, usar_virgula)} V" if vk is not None else lbl_vds_nd),
            )
            for j_v, vk in enumerate(vds_keys)
        ]
        if algum_volta_global:
            handles_globais.extend(
                [
                    Patch(facecolor="#D5D8DC", edgecolor="black", linewidth=0.8, label=lbl_fwd_solid),
                    Patch(facecolor="#D5D8DC", edgecolor="black", linewidth=0.8, hatch="//", alpha=0.65, label=lbl_rev_hatched),
                ]
            )
        ncol_glob = min(len(handles_globais), 6)
        n_lin_leg = max(1, math.ceil(len(handles_globais) / max(1, ncol_glob)))
        fig.legend(
            handles=handles_globais,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.942),
            ncol=ncol_glob,
            frameon=True,
            fontsize=max(8, font_legend - 1),
        )
        rect_top = 0.875 if n_lin_leg == 1 else 0.83

    fig.tight_layout(rect=(0.0, 0.0, 1.0, rect_top), h_pad=1.5, w_pad=1.3)
    return fig


def _slug_unico_egt(base: str, usados_ci: set) -> str:
    """Gera identificador seguro de arquivo único (case-insensitive) dentro do pacote `.zip`."""
    base_limpo = nome_seguro_arquivo(base)
    cand = base_limpo
    idx = 2
    while cand.casefold() in usados_ci:
        cand = f"{base_limpo}_{idx}"
        idx += 1
    usados_ci.add(cand.casefold())
    return cand


def _digest_curva_egt(curva: CurvaEGTCarregada) -> str:
    """Digest determinístico do conteúdo numérico e identificação de uma curva EGT."""
    h = hashlib.sha1()
    h.update(f"{curva.arquivo}|{curva.amostra}|{curva.aba}|{curva.vds}".encode("utf-8"))
    for col in ("VGS", "IDS", "IGS", "VDS"):
        if col in curva.df.columns:
            h.update(col.encode("ascii"))
            arr = np.ascontiguousarray(
                pd.to_numeric(curva.df[col], errors="coerce").to_numpy(dtype=np.float64)
            )
            h.update(arr.tobytes())
    return h.hexdigest()[:12]


def _assinatura_pacote_zip_egt(
    resultados: Sequence[ResultadoCurvaEGT],
    geometria_assinatura: Sequence[str],
    *,
    modo_trabalho: str,
    tipo_canal: str,
    preset_geo: str,
    origem_geometria: str,
    unidade_w: str,
    unidade_l: str,
    unidade_ci: str,
    janela_ss: int,
    r2_min_ss: float,
    janela_vth: int,
    r2_min_vth: float,
    suavizar_gm: bool,
    savgol_win: int,
    ignorar_bordas_gm: int,
    overrides_por_curva: Mapping[str, Any],
    opts_plot: Mapping[str, Any],
    cfg_efetivo: Mapping[str, Any],
    opcoes_parser: Optional[OpcoesParser] = None,
    idioma: str = DEFAULT_LOCALE,
) -> str:
    """Gera assinatura determinística completa para cache de exportação `.zip` do módulo EGT."""
    payload = {
        "idioma": str(idioma),
        "curvas": [
            (_digest_curva_egt(r.curva), str(r.curva.amostra), str(r.rotulo))
            for r in resultados
        ],
        "geometria": list(geometria_assinatura),
        "opcoes_parser": opcoes_parser.to_cache_tuple() if opcoes_parser is not None else None,
        "extracao": [
            str(modo_trabalho),
            str(tipo_canal),
            str(preset_geo),
            str(origem_geometria),
            str(unidade_w),
            str(unidade_l),
            str(unidade_ci),
            int(janela_ss),
            float(r2_min_ss),
            int(janela_vth),
            float(r2_min_vth),
            bool(suavizar_gm),
            int(savgol_win),
            int(ignorar_bordas_gm),
        ],
        "overrides": {str(k): v for k, v in sorted(overrides_por_curva.items())},
        "opts_plot": {str(k): opts_plot[k] for k in sorted(opts_plot)},
        "cfg_efetivo": {str(k): cfg_efetivo[k] for k in sorted(cfg_efetivo)},
    }
    bruto = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(bruto.encode("utf-8")).hexdigest()[:12]


def construir_pacote_zip_egt(
    resultados: Sequence[ResultadoCurvaEGT],
    df_resumo: pd.DataFrame,
    cfg_plot: Mapping[str, Any],
    *,
    opts_plot: Optional[Mapping[str, Any]] = None,
    modo_trabalho: str = "comparacao",
    avisos: Sequence[str] = (),
    rotulos_plot: Optional[Mapping[str, str]] = None,
) -> bytes:
    """Gera o pacote `.zip` em memória com figuras, legenda isolada, comparação, resumo e curvas tratadas."""
    if not resultados:
        raise ValueError("Nenhum resultado disponível para empacotamento.")

    opts = dict(opts_plot or {})
    figuras: Dict[str, Figure] = {}
    tabelas: Dict[str, pd.DataFrame] = {"tabelas/resumo_parametros_egt.csv": df_resumo}

    mostrar_trechos = str(opts.get("mostrar_trechos", "ida_volta"))
    mostrar_igs = bool(opts.get("mostrar_igs", True))
    mostrar_marcadores = bool(opts.get("mostrar_marcadores", True))
    diferenciar_ida_volta = bool(opts.get("diferenciar_ida_volta", False))

    try:
        figuras["figuras/transferencia_double_y"] = plotar_transferencia_double_y(
            resultados,
            cfg_plot,
            mostrar_trechos=mostrar_trechos,
            mostrar_igs=mostrar_igs,
            rotulo_interno=str(opts.get("rotulo_interno", "")),
            legenda_loc=str(opts.get("legenda_loc", "lower right")),
            acoplar_eixos_y=bool(opts.get("acoplar_eixos_y", True)),
            ylim_ids=opts.get("ylim_ids"),
            ylim_igs=opts.get("ylim_igs"),
            mostrar_marcadores=mostrar_marcadores,
            diferenciar_ida_volta=diferenciar_ida_volta,
            rotulos_plot=rotulos_plot,
        )

        figuras["figuras/legenda_transferencia"] = plotar_legenda_isolada(
            resultados,
            cfg_plot,
            mostrar_igs=mostrar_igs,
            mostrar_marcadores=mostrar_marcadores,
            diferenciar_ida_volta=diferenciar_ida_volta,
            ncol=int(opts.get("legenda_ncol", 1)),
            mostrar_trechos=mostrar_trechos,
            rotulos_plot=rotulos_plot,
        )

        cmp_vds_filtro = opts.get("cmp_vds_filtro")
        res_cmp_zip = filtrar_resultados_por_vds(resultados, cmp_vds_filtro)
        if len(resultados) >= 2 and res_cmp_zip and (cmp_vds_filtro is not None or len(res_cmp_zip) >= 2):
            figuras["figuras/comparacao_figuras_merito"] = plotar_comparacao_figuras_merito(
                resultados,
                cfg_plot,
                modo_comparacao=opts.get("cmp_modo"),
                vds_filtro=cmp_vds_filtro,
                agrupar_por_amostra=bool(opts.get("cmp_agrupar_amostra", False)),
                incluir_volta=bool(opts.get("cmp_incluir_volta", True)),
                rotulos_plot=rotulos_plot,
            )

        mostrar_volta_aud = mostrar_trechos != "ida"
        slugs_usados: set = set()
        geo_curvas_meta: List[Dict[str, Any]] = []
        for res in resultados:
            slug = _slug_unico_egt(f"{res.curva.amostra}_{res.curva.aba}", slugs_usados)

            tabelas[f"dados/{slug}_tratada.csv"] = res.df_tratada
            figuras[f"figuras/auditoria_{slug}"] = plotar_auditoria_ajustes(
                res,
                cfg_plot,
                mostrar_volta=mostrar_volta_aud,
                rotulos_plot=rotulos_plot,
            )
            geo_res = resumir_geometria_canal(
                res.w,
                res.unidade_w,
                res.l,
                res.unidade_l,
                n_canais=res.n_canais,
            )
            geo_curvas_meta.append(
                {
                    "rotulo": res.rotulo,
                    "w": res.w,
                    "unidade_w": res.unidade_w,
                    "l": res.l,
                    "unidade_l": res.unidade_l,
                    "n_canais": res.n_canais,
                    "w_eff": res.w_eff,
                    "razao_w_l": float(geo_res["razao_w_l"]) if geo_res is not None else None,
                    "alerta_l_maior_w": bool(geo_res["alerta_l_maior_w"]) if geo_res is not None else False,
                    "origem_geometria": res.origem_geometria,
                }
            )

        vds_distintos = {round(float(r.curva.vds), 4) for r in resultados if r.curva.vds is not None and np.isfinite(r.curva.vds)}
        if modo_trabalho == "variacao_vds" and len(vds_distintos) >= 2:
            figuras["figuras/evolucao_parametros_vds"] = plotar_evolucao_vds(
                resultados,
                cfg_plot,
                rotulos_plot=rotulos_plot,
            )

        return exportar_resultados_zip(
            cfg_plot,
            tabelas=tabelas,
            figuras=figuras,
            metadados={
                "modulo": TITLE,
                "modo_trabalho": modo_trabalho,
                "n_curvas": len(resultados),
                "geometria": {
                    "preset": opts.get("preset_geometria", "personalizado"),
                    "origem_geometria": opts.get("origem_geometria", resultados[0].origem_geometria),
                    "unidade_w": opts.get("unidade_w", resultados[0].unidade_w),
                    "unidade_l": opts.get("unidade_l", resultados[0].unidade_l),
                    "unidade_ci": opts.get("unidade_ci", "µF/cm²"),
                    "curvas": geo_curvas_meta,
                },
                "opcoes_grafico": {
                    k: v for k, v in opts.items() if isinstance(v, (str, int, float, bool, list, tuple)) or v is None
                },
            },
            avisos=list(avisos),
            fechar_figuras=True,
        )
    except Exception:
        for fig_aberta in figuras.values():
            plt.close(fig_aberta)
        raise


def _metricas_e_unidades_egt(
    res_curva: ResultadoCurvaEGT,
) -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, Any]]:
    """Extrai métricas escalares, unidades e metadados para `core/resultados.py` e lote."""
    m_reg: Dict[str, Any] = {
        "Ion_A": res_curva.ida.ion,
        "Ioff_A": res_curva.ida.ioff,
        "Ion_Ioff": res_curva.ida.ion_ioff,
        "gm_max_ida_uS": res_curva.ida.gm_max_uS,
    }
    if res_curva.w_eff is not None:
        m_reg["Canais"] = int(res_curva.n_canais)
        m_reg["W_eff"] = float(res_curva.w_eff)
    if res_curva.curva.vds is not None:
        m_reg["VDS_V"] = float(res_curva.curva.vds)
    if res_curva.ida.ss_ajuste and np.isfinite(res_curva.ida.ss_ajuste.valor_parametro):
        m_reg["SS_ida_mV_dec"] = res_curva.ida.ss_ajuste.valor_parametro
    if res_curva.ida.vth_ajuste and np.isfinite(res_curva.ida.vth_ajuste.valor_parametro):
        m_reg["Vth_ida_V"] = res_curva.ida.vth_ajuste.valor_parametro
        if np.isfinite(res_curva.ida.vth_ajuste.slope):
            m_reg["Slope_sqrt_IDS_ida"] = res_curva.ida.vth_ajuste.slope
    if res_curva.ida.mobilidade is not None:
        mob_i = res_curva.ida.mobilidade
        if np.isfinite(mob_i.razao_w_l):
            m_reg["Razao_Weff_L"] = mob_i.razao_w_l
        if np.isfinite(mob_i.constante_cm2_F):
            m_reg["Constante_2L_WCi"] = mob_i.constante_cm2_F
        if np.isfinite(mob_i.mu_ci_A_V2):
            m_reg["mu_Ci_ida_A_V2"] = mob_i.mu_ci_A_V2
        if np.isfinite(mob_i.mu_sat_cm2_Vs):
            m_reg["mu_sat_ida_cm2_Vs"] = mob_i.mu_sat_cm2_Vs
    if res_curva.volta:
        m_reg["gm_max_volta_uS"] = res_curva.volta.gm_max_uS
        if res_curva.volta.ss_ajuste and np.isfinite(res_curva.volta.ss_ajuste.valor_parametro):
            m_reg["SS_volta_mV_dec"] = res_curva.volta.ss_ajuste.valor_parametro
        if res_curva.volta.vth_ajuste and np.isfinite(res_curva.volta.vth_ajuste.valor_parametro):
            m_reg["Vth_volta_V"] = res_curva.volta.vth_ajuste.valor_parametro
        if res_curva.volta.mobilidade is not None and np.isfinite(res_curva.volta.mobilidade.mu_sat_cm2_Vs):
            m_reg["mu_sat_volta_cm2_Vs"] = res_curva.volta.mobilidade.mu_sat_cm2_Vs
    if res_curva.histerese:
        if np.isfinite(res_curva.histerese.delta_vth_V):
            m_reg["Delta_Vth_V"] = res_curva.histerese.delta_vth_V
        if np.isfinite(res_curva.histerese.delta_v_meia_V):
            m_reg["Delta_Vmeia_V"] = res_curva.histerese.delta_v_meia_V
        m_reg["Histerese_sentido"] = res_curva.histerese.sentido

    unidades = {
        "VDS_V": "V",
        "W_eff": res_curva.unidade_w,
        "Razao_Weff_L": "adim.",
        "Ion_A": "A",
        "Ioff_A": "A",
        "SS_ida_mV_dec": "mV/dec",
        "SS_volta_mV_dec": "mV/dec",
        "Vth_ida_V": "V",
        "Vth_volta_V": "V",
        "Slope_sqrt_IDS_ida": "A^(1/2)/V",
        "Constante_2L_WCi": "cm²/F",
        "mu_Ci_ida_A_V2": "A/V²",
        "mu_sat_ida_cm2_Vs": "cm²/(V·s)",
        "mu_sat_volta_cm2_Vs": "cm²/(V·s)",
        "Delta_Vth_V": "V",
        "Delta_Vmeia_V": "V",
        "gm_max_ida_uS": "µS",
        "gm_max_volta_uS": "µS",
    }
    meta = {
        "arquivo": res_curva.curva.arquivo,
        "aba": res_curva.curva.aba,
        "tipo_canal": res_curva.tipo_canal,
        "origem_geometria": res_curva.origem_geometria,
        "unidade_w": res_curva.unidade_w,
        "unidade_l": res_curva.unidade_l,
    }
    m_limpo: Dict[str, Any] = {}
    for k, v in m_reg.items():
        if isinstance(v, (bool, np.bool_)):
            m_limpo[k] = bool(v)
        elif isinstance(v, (int, float, np.integer, np.floating)):
            fv = float(v)
            if math.isfinite(fv):
                m_limpo[k] = int(v) if isinstance(v, (int, np.integer)) else fv
        elif isinstance(v, str) and v.strip():
            m_limpo[k] = v.strip()
    unid_limpo = {k: v for k, v in unidades.items() if k in m_limpo}
    return m_limpo, unid_limpo, meta


def _egt_lote_parsear(
    conteudo: bytes,
    nome: str,
    opcoes: OpcoesParser,
    params: Dict[str, Any],
) -> ArquivoEGTCarregado:
    del params
    return ler_arquivo_egt(conteudo, nome_arquivo=nome, opcoes=opcoes)


def _param_int(params: Mapping[str, Any], chave: str, padrao: int) -> int:
    val = params.get(chave)
    if val is None or (isinstance(val, str) and not val.strip()):
        return int(padrao)
    try:
        num = float(val)
        return int(num) if math.isfinite(num) else int(padrao)
    except (TypeError, ValueError):
        return int(padrao)


def _param_float(params: Mapping[str, Any], chave: str, padrao: float) -> float:
    val = params.get(chave)
    if val is None or (isinstance(val, str) and not val.strip()):
        return float(padrao)
    try:
        num = float(val)
        return num if math.isfinite(num) else float(padrao)
    except (TypeError, ValueError):
        return float(padrao)


def _param_float_pos_opc(params: Mapping[str, Any], chave: str) -> Optional[float]:
    val = params.get(chave)
    if val is None or (isinstance(val, str) and not val.strip()):
        return None
    try:
        num = float(val)
        return num if (math.isfinite(num) and num > 0.0) else None
    except (TypeError, ValueError):
        return None


def _param_str(params: Mapping[str, Any], chave: str, padrao: str) -> str:
    val = params.get(chave)
    if val is None:
        return padrao
    txt = str(val).strip()
    return txt or padrao


def _modo_comparacao_auto(resultados: Sequence[ResultadoCurvaEGT]) -> str:
    amostras = {str(r.curva.amostra or r.rotulo).strip() for r in resultados}
    if len(amostras) >= 2 and len(listar_vds_distintos(resultados)) >= 2:
        return "amostra_x_vds"
    return "por_curva"


def _egt_lote_calcular(grupo: Sequence[Any], params: Dict[str, Any]) -> List[Any]:
    from core.lote import SubResultado  # noqa: PLC0415 - import tardio sobrevive ao hot-reload de core/

    curvas = [c for item in grupo for c in item.dados.curvas]
    if not curvas:
        raise ValueError("Nenhuma curva EGT válida encontrada no grupo.")

    tipo_canal = _param_str(params, "tipo_canal", "n")
    janela_ss = _param_int(params, "janela_ss", 6)
    r2_min_ss = _param_float(params, "r2_min_ss", 0.98)
    janela_vth = _param_int(params, "janela_vth", 8)
    r2_min_vth = _param_float(params, "r2_min_vth", 0.99)
    suavizar_gm = bool(params.get("suavizar_gm", False))
    savgol_window = _param_int(params, "savgol_window", 7)
    ignorar_bordas_gm = _param_int(params, "ignorar_bordas_gm", 0)

    calc_mob = bool(params.get("calcular_mobilidade", False))
    if calc_mob:
        w_val = _param_float_pos_opc(params, "w")
        l_val = _param_float_pos_opc(params, "l")
        ci_val = _param_float_pos_opc(params, "ci")
    else:
        w_val = None
        l_val = None
        ci_val = None

    unidade_w = _param_str(params, "unidade_w", "mm")
    unidade_l = _param_str(params, "unidade_l", "µm")
    unidade_ci = _param_str(params, "unidade_ci", "µF/cm²")
    if not calc_mob:
        if unidade_w not in _FATORES_COMPRIMENTO_M:
            unidade_w = "mm"
        if unidade_l not in _FATORES_COMPRIMENTO_M:
            unidade_l = "µm"
        if unidade_ci not in _FATORES_CI_F_CM2:
            unidade_ci = "µF/cm²"
    n_canais = max(1, _param_int(params, "n_canais", 1))
    origem_geometria = _param_str(params, "origem_geometria", OPCOES_ORIGEM_GEOMETRIA[0])

    resultados_grupo: List[ResultadoCurvaEGT] = [
        analisar_curva_egt(
            curva,
            tipo_canal=tipo_canal,
            janela_ss=janela_ss,
            r2_min_ss=r2_min_ss,
            janela_vth=janela_vth,
            r2_min_vth=r2_min_vth,
            suavizar_gm=suavizar_gm,
            savgol_window=savgol_window,
            ignorar_bordas_gm=ignorar_bordas_gm,
            w=w_val,
            l=l_val,
            ci=ci_val,
            unidade_w=unidade_w,
            unidade_l=unidade_l,
            unidade_ci=unidade_ci,
            n_canais=n_canais,
            origem_geometria=origem_geometria,
        )
        for curva in curvas
    ]

    multi = len(resultados_grupo) > 1
    sufixos_vistos: Dict[str, int] = {}
    subs: List[SubResultado] = []
    for res in resultados_grupo:
        if not multi:
            sufixo = ""
        else:
            base_suf = (
                f"VDS={res.curva.vds:g}V"
                if res.curva.vds is not None and np.isfinite(res.curva.vds)
                else str(res.curva.aba)
            )
            cont = sufixos_vistos.get(base_suf, 0) + 1
            sufixos_vistos[base_suf] = cont
            sufixo = base_suf if cont == 1 else f"{base_suf} #{cont}"

        metricas, unidades, meta = _metricas_e_unidades_egt(res)
        subs.append(
            SubResultado(
                sufixo=sufixo,
                metricas=metricas,
                unidades=unidades,
                meta=meta,
                dados={
                    "resultado": res,
                    "resultados_grupo": resultados_grupo,
                    "params": dict(params),
                },
                avisos=list(res.avisos),
            )
        )
    return subs


def _egt_lote_preparar_exibicao(
    amostra: str,
    subs: List[Any],
    ids_saida: Sequence[str],
) -> List[Tuple[Any, List[str]]]:
    """Propaga o nome da amostra canônica e deduplica saídas consolidadas em arquivos multi-aba."""
    resultados_atualizados: List[ResultadoCurvaEGT] = []
    for sub in subs:
        res: ResultadoCurvaEGT = sub.dados["resultado"]
        rot = f"{amostra} · {sub.sufixo}" if sub.sufixo else amostra
        res_aj = replace(
            res,
            curva=replace(res.curva, amostra=amostra),
            rotulo=rot,
        )
        sub.dados["resultado"] = res_aj
        resultados_atualizados.append(res_aj)

    saidas_consolidadas = {"evolucao_vds", "comparacao_merito"}
    pares: List[Tuple[Any, List[str]]] = []
    for idx_s, sub in enumerate(subs):
        sub.dados["resultados_grupo"] = resultados_atualizados
        sids_sub = [
            sid for sid in ids_saida
            if not (idx_s > 0 and sid in saidas_consolidadas)
        ]
        pares.append((sub, sids_sub))
    return pares


def _egt_lote_figura(sub: Any, id_saida: str, cfg_plot: dict) -> Figure:
    res: ResultadoCurvaEGT = sub.dados["resultado"]
    params = sub.dados.get("params", {})
    trechos = _param_str(params, "mostrar_trechos", "ida_volta")
    mostrar_igs = bool(params.get("mostrar_igs", True))
    mostrar_marcadores = bool(params.get("mostrar_marcadores", True))
    diferenciar_ida_volta = bool(params.get("diferenciar_ida_volta", False))
    legenda_loc = _param_str(params, "legenda_loc", "lower right")

    if id_saida == "transferencia_double_y":
        return plotar_transferencia_double_y(
            [res],
            cfg_plot,
            mostrar_trechos=trechos,
            mostrar_igs=mostrar_igs,
            legenda_loc=legenda_loc,
            mostrar_marcadores=mostrar_marcadores,
            diferenciar_ida_volta=diferenciar_ida_volta,
        )
    if id_saida == "legenda_isolada":
        return plotar_legenda_isolada(
            [res],
            cfg_plot,
            mostrar_igs=mostrar_igs,
            mostrar_marcadores=mostrar_marcadores,
            diferenciar_ida_volta=diferenciar_ida_volta,
            mostrar_trechos=trechos,
        )
    if id_saida == "auditoria_ajustes":
        return plotar_auditoria_ajustes(
            res,
            cfg_plot,
            mostrar_volta=(trechos != "ida"),
        )
    if id_saida == "evolucao_vds":
        lista_vds = sub.dados.get("resultados_grupo") or [res]
        return plotar_evolucao_vds(lista_vds, cfg_plot)
    if id_saida == "comparacao_merito":
        lista_grp = sub.dados.get("resultados_grupo") or [res]
        return plotar_comparacao_figuras_merito(
            lista_grp,
            cfg_plot,
            modo_comparacao=_modo_comparacao_auto(lista_grp),
            incluir_volta=(trechos != "ida"),
        )
    raise ValueError(f"Saída EGT desconhecida no lote: '{id_saida}'.")


def _egt_lote_figura_grupo(
    series: Sequence[Tuple[str, Any]],
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Figure:
    if not series:
        raise ValueError("Nenhuma série EGT disponível para o gráfico conjunto.")

    rot_map = rotulos_custom or {}
    lista_res: List[ResultadoCurvaEGT] = []
    for amostra, sub in series:
        res: ResultadoCurvaEGT = sub.dados["resultado"]
        base_rot = str(rot_map.get(amostra, "")).strip() or amostra
        rot_final = f"{base_rot} · {sub.sufixo}" if sub.sufixo else base_rot
        lista_res.append(
            replace(
                res,
                curva=replace(res.curva, amostra=base_rot),
                rotulo=rot_final,
            )
        )

    params0 = series[0][1].dados.get("params", {})
    trechos = _param_str(params0, "mostrar_trechos", "ida_volta")
    mostrar_igs = bool(params0.get("mostrar_igs", True))
    mostrar_marcadores = bool(params0.get("mostrar_marcadores", True))
    diferenciar_ida_volta = bool(params0.get("diferenciar_ida_volta", False))
    legenda_loc = _param_str(params0, "legenda_loc", "lower right")
    font_labels = int(cfg_plot.get("font_labels", 12))

    if id_saida == "transferencia_double_y":
        fig = plotar_transferencia_double_y(
            lista_res,
            cfg_plot,
            mostrar_trechos=trechos,
            mostrar_igs=mostrar_igs,
            legenda_loc=legenda_loc,
            mostrar_marcadores=mostrar_marcadores,
            diferenciar_ida_volta=diferenciar_ida_volta,
        )
        try:
            if titulo_custom:
                if legenda_loc in ("fora_direita", "fora_acima", "fora_abaixo"):
                    fig.suptitle(titulo_custom, fontsize=font_labels + 1, fontweight="bold")
                    rects = {
                        "fora_direita": (0.0, 0.0, 0.78, 0.94),
                        "fora_acima": (0.0, 0.0, 1.0, 0.80),
                        "fora_abaixo": (0.0, 0.14, 1.0, 0.94),
                    }
                    fig.tight_layout(rect=rects[legenda_loc])
                elif fig.axes:
                    fig.axes[0].set_title(titulo_custom, fontsize=font_labels, pad=8)
                    fig.tight_layout()
            return fig
        except Exception:
            plt.close(fig)
            raise
    if id_saida == "legenda_isolada":
        fig = plotar_legenda_isolada(
            lista_res,
            cfg_plot,
            mostrar_igs=mostrar_igs,
            mostrar_marcadores=mostrar_marcadores,
            diferenciar_ida_volta=diferenciar_ida_volta,
            mostrar_trechos=trechos,
        )
        try:
            if titulo_custom:
                fig.suptitle(titulo_custom, fontsize=font_labels + 1, fontweight="bold")
                fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
            return fig
        except Exception:
            plt.close(fig)
            raise
    if id_saida == "evolucao_vds":
        fig = plotar_evolucao_vds(lista_res, cfg_plot)
        try:
            if titulo_custom:
                fig.suptitle(titulo_custom, fontsize=font_labels + 1, fontweight="bold")
                fig.tight_layout()
            return fig
        except Exception:
            plt.close(fig)
            raise
    if id_saida == "comparacao_merito":
        fig = plotar_comparacao_figuras_merito(
            lista_res,
            cfg_plot,
            modo_comparacao=_modo_comparacao_auto(lista_res),
            incluir_volta=(trechos != "ida"),
        )
        try:
            if titulo_custom:
                fig.suptitle(titulo_custom, fontsize=font_labels + 1, fontweight="bold", y=0.985)
            return fig
        except Exception:
            plt.close(fig)
            raise
    if id_saida == "auditoria_ajustes":
        fig = plotar_auditoria_ajustes(lista_res[0], cfg_plot, mostrar_volta=(trechos != "ida"))
        try:
            if titulo_custom:
                fig.suptitle(titulo_custom, fontsize=font_labels + 1, fontweight="bold")
                fig.tight_layout()
            return fig
        except Exception:
            plt.close(fig)
            raise
    raise ValueError(f"Saída EGT desconhecida no gráfico conjunto: '{id_saida}'.")


def _egt_lote_zip_extra(
    pacote: Any,
    itens_subs: Sequence[Tuple[str, List[Any]]],
    cfg_plot: Mapping[str, Any],
    params: Mapping[str, Any],
) -> None:
    resultados: List[ResultadoCurvaEGT] = []
    slugs_usados: set = set()
    for amostra, subs in itens_subs:
        for sub in subs:
            res: ResultadoCurvaEGT = sub.dados["resultado"]
            rot = f"{amostra} · {sub.sufixo}" if sub.sufixo else amostra
            res_aj = replace(
                res,
                curva=replace(res.curva, amostra=amostra),
                rotulo=rot,
            )
            resultados.append(res_aj)
            if not res_aj.df_tratada.empty:
                slug = _slug_unico_egt(f"{amostra}_{res_aj.curva.aba}", slugs_usados)
                pacote.adicionar_csv(f"dados/egt/{slug}_tratada.csv", res_aj.df_tratada)

    if resultados:
        df_resumo = montar_tabela_resumo_egt(
            resultados,
            usar_virgula=bool(cfg_plot.get("usar_virgula", True)),
        )
        pacote.adicionar_csv("tabelas/egt_resumo_lote.csv", df_resumo)

        trechos = _param_str(params, "mostrar_trechos", "ida_volta")
        mostrar_igs = bool(params.get("mostrar_igs", True))
        mostrar_marcadores = bool(params.get("mostrar_marcadores", True))
        diferenciar_ida_volta = bool(params.get("diferenciar_ida_volta", False))

        fig_leg = plotar_legenda_isolada(
            resultados,
            cfg_plot,
            mostrar_igs=mostrar_igs,
            mostrar_marcadores=mostrar_marcadores,
            diferenciar_ida_volta=diferenciar_ida_volta,
            mostrar_trechos=trechos,
        )
        try:
            pacote.adicionar_figura("figuras/egt_legenda_transferencia", fig_leg, fechar=True)
        except Exception:
            plt.close(fig_leg)
            raise

        if len(resultados) >= 2:
            fig_cmp: Optional[Figure] = None
            try:
                fig_cmp = plotar_comparacao_figuras_merito(
                    resultados,
                    cfg_plot,
                    modo_comparacao=_modo_comparacao_auto(resultados),
                    incluir_volta=(trechos != "ida"),
                )
                pacote.adicionar_figura("figuras/egt_comparacao_figuras_merito", fig_cmp, fechar=True)
                fig_cmp = None
            except ValueError as exc:
                if fig_cmp is not None:
                    plt.close(fig_cmp)
                pacote.registrar_aviso(f"EGT Comparação de Figuras de Mérito: {exc}")
            except Exception:
                if fig_cmp is not None:
                    plt.close(fig_cmp)
                raise


def get_batch_spec() -> Any:
    """Contrato opcional de integração dinâmica com o Processamento em Lote (`core/lote.py`)."""
    from core.lote import ParametroLote, SaidaLote, TecnicaLote  # noqa: PLC0415

    return TecnicaLote(
        id="egt",
        rotulo="Transferência EGT (Keithley 4200)",
        tecnica_resultados=TEC_EGT,
        extensoes=(".xls", ".xlsx", ".csv", ".txt", ".dat"),
        palavras_chave=("egt", "transfer", "transferencia", "k4200", "4200", "fet", "ofet"),
        saidas=(
            SaidaLote("transferencia_double_y", "Transferência Double-Y (|IDS| e |IGS|)"),
            SaidaLote("auditoria_ajustes", "Auditoria 1×3 (SS, Vth, gm)"),
            SaidaLote("evolucao_vds", "Evolução vs. VDS (grupos multi-VDS)"),
            SaidaLote("comparacao_merito", "Comparação de Figuras de Mérito (por VDS)"),
            SaidaLote("legenda_isolada", "Legenda Isolada para Publicação"),
        ),
        saidas_padrao=("transferencia_double_y",),
        parametros_padrao={
            "tipo_canal": "n",
            "janela_ss": 6,
            "r2_min_ss": 0.98,
            "janela_vth": 8,
            "r2_min_vth": 0.99,
            "suavizar_gm": False,
            "savgol_window": 7,
            "ignorar_bordas_gm": 0,
            "mostrar_trechos": "ida_volta",
            "mostrar_igs": True,
            "mostrar_marcadores": True,
            "legenda_loc": "lower right",
            "diferenciar_ida_volta": False,
            "calcular_mobilidade": False,
            "w": 30.0,
            "unidade_w": "mm",
            "l": 50.0,
            "unidade_l": "µm",
            "n_canais": 1,
            "ci": 0.0,
            "unidade_ci": "µF/cm²",
            "origem_geometria": OPCOES_ORIGEM_GEOMETRIA[0],
        },
        parametros_schema=(
            ParametroLote(
                chave="tipo_canal",
                rotulo="Tipo de canal",
                tipo="select",
                padrao="n",
                opcoes=("n", "p"),
                rotulos_opcoes={"n": "Tipo-n (VGS crescente liga)", "p": "Tipo-p (VGS decrescente liga)"},
            ),
            ParametroLote("janela_ss", "Janela SS (pts)", "int", 6, min_val=3, max_val=20, step=1),
            ParametroLote("r2_min_ss", "R² mínimo (SS)", "float", 0.98, min_val=0.80, max_val=0.9999, step=0.005, formato="%.4f"),
            ParametroLote("janela_vth", "Janela Vth (pts)", "int", 8, min_val=3, max_val=30, step=1),
            ParametroLote("r2_min_vth", "R² mínimo (Vth)", "float", 0.99, min_val=0.80, max_val=0.9999, step=0.005, formato="%.4f"),
            ParametroLote("suavizar_gm", "Suavizar gm (Savitzky-Golay)", "bool", False),
            ParametroLote(
                "savgol_window",
                "Janela Savitzky-Golay",
                "int",
                7,
                min_val=5,
                max_val=21,
                step=2,
                visivel_se=("suavizar_gm", True),
            ),
            ParametroLote("ignorar_bordas_gm", "Ignorar bordas em gm (pts)", "int", 0, min_val=0, max_val=5, step=1),
            ParametroLote(
                chave="mostrar_trechos",
                rotulo="Trechos exibidos no gráfico",
                tipo="select",
                padrao="ida_volta",
                opcoes=("ida_volta", "ida", "volta"),
                rotulos_opcoes={"ida_volta": "Ida + Volta", "ida": "Apenas Ida", "volta": "Apenas Volta"},
            ),
            ParametroLote("mostrar_igs", "Exibir |IGS| no eixo direito", "bool", True),
            ParametroLote("mostrar_marcadores", "Marcadores em |IDS| (-o)", "bool", True),
            ParametroLote(
                chave="legenda_loc",
                rotulo="Posição da legenda",
                tipo="select",
                padrao="lower right",
                opcoes=tuple(k for k, _ in OPCOES_LEGENDA_EGT),
                rotulos_opcoes=dict(OPCOES_LEGENDA_EGT),
            ),
            ParametroLote("diferenciar_ida_volta", "Diferenciar Ida vs. Volta no gráfico", "bool", False),
            ParametroLote("calcular_mobilidade", "Calcular mobilidade (μ·Ci e μsat)", "bool", False),
            ParametroLote("w", "Largura do canal W", "float", 30.0, min_val=0.001, step=1.0, visivel_se=("calcular_mobilidade", True)),
            ParametroLote("unidade_w", "Unidade de W", "select", "mm", UNIDADES_COMPRIMENTO_W, visivel_se=("calcular_mobilidade", True)),
            ParametroLote("l", "Comprimento do canal L", "float", 50.0, min_val=0.001, step=1.0, visivel_se=("calcular_mobilidade", True)),
            ParametroLote("unidade_l", "Unidade de L", "select", "µm", UNIDADES_COMPRIMENTO_L, visivel_se=("calcular_mobilidade", True)),
            ParametroLote("n_canais", "Nº de canais em paralelo", "int", 1, min_val=1, max_val=200, step=1, visivel_se=("calcular_mobilidade", True)),
            ParametroLote("ci", "Capacitância específica Ci (0 = apenas μ·Ci)", "float", 0.0, min_val=0.0, step=0.5, visivel_se=("calcular_mobilidade", True)),
            ParametroLote("unidade_ci", "Unidade de Ci", "select", "µF/cm²", ("µF/cm²", "F/cm²", "nF/cm²"), visivel_se=("calcular_mobilidade", True)),
            ParametroLote("origem_geometria", "Origem da geometria", "select", OPCOES_ORIGEM_GEOMETRIA[0], OPCOES_ORIGEM_GEOMETRIA, visivel_se=("calcular_mobilidade", True)),
        ),
        parsear=_egt_lote_parsear,
        calcular=_egt_lote_calcular,
        gerar_saida=_egt_lote_figura,
        gerar_figura_grupo=_egt_lote_figura_grupo,
        preparar_subs_exibicao=_egt_lote_preparar_exibicao,
        exportar_zip_extra=_egt_lote_zip_extra,
        substitui_zip_figuras_padrao=False,
        permite_replicas=True,
        ordem=float(ORDER),
        descricao="Extrai Ion/Ioff, SS, Vth, gm,max, histerese e mobilidade opcional; arquivos .xls multi-aba geram '<amostra> · VDS=...'.",
    )


# ==============================================================================
# CAMADA 2: INTERFACE STREAMLIT (executa isolada dentro de @st.fragment)
# ==============================================================================
def _id_curva(curva: CurvaEGTCarregada) -> str:
    return hashlib.sha1(f"{curva.arquivo}::{curva.aba}".encode("utf-8")).hexdigest()[:10]


def _formatar_tabela_exibicao(
    df: pd.DataFrame,
    usar_virgula: bool,
    *,
    mapa_display_valores: Optional[Mapping[str, Mapping[str, str]]] = None,
) -> pd.DataFrame:
    df_ex = df.copy()
    if mapa_display_valores:
        for col_m, mapa_col in mapa_display_valores.items():
            if col_m in df_ex.columns:
                df_ex[col_m] = df_ex[col_m].map(
                    lambda v, _m=mapa_col: _m.get(str(v), v) if pd.notna(v) else v
                )
    cols_sci = (
        "Ion Ida (A)",
        "Ioff Ida (A)",
        "Ion/Ioff Ida",
        "Ion/Ioff Volta",
        "Ci (F/cm²)",
        "Slope sqrt(|IDS|) Ida (A^1/2/V)",
        "mu*Ci Ida (A/V²)",
    )
    cols_num1 = ("Constante 2L/(W*Ci) (cm²/F)",)
    cols_num2 = ("VDS (V)", "W_eff/L", "VGS_Ioff Ida (V)", "SS Ida (mV/dec)", "SS Volta (mV/dec)", "gm,max Ida (uS)", "VGS_gm,max Ida (V)", "gm,max Volta (uS)", "Delta_Vth (mV)")
    cols_num3 = ("W", "W_eff", "L", "Vth Ida (V)", "Vth Volta (V)", "Delta_Vth (V)", "Delta_V_meia (V)")
    cols_r2 = ("R2_SS Ida", "R2_Vth Ida")
    cols_mob = ("Mobilidade Ida (cm²/V.s)", "Mobilidade Volta (cm²/V.s)")

    if "Canais" in df_ex.columns:
        df_ex["Canais"] = df_ex["Canais"].map(lambda v: str(int(round(float(v)))) if pd.notna(v) else "—")

    for c in cols_sci:
        if c in df_ex.columns:
            df_ex[c] = df_ex[c].map(lambda v: fmt_cientifico(float(v), 2, usar_virgula=usar_virgula) if pd.notna(v) else "—")
    for c in cols_num1:
        if c in df_ex.columns:
            df_ex[c] = df_ex[c].map(lambda v: fmt_num(float(v), 1, usar_virgula=usar_virgula) if pd.notna(v) else "—")
    for c in cols_num2:
        if c in df_ex.columns:
            df_ex[c] = df_ex[c].map(lambda v: fmt_num(float(v), 2, usar_virgula=usar_virgula) if pd.notna(v) else "—")
    for c in cols_num3:
        if c in df_ex.columns:
            df_ex[c] = df_ex[c].map(lambda v: fmt_num(float(v), 3, usar_virgula=usar_virgula) if pd.notna(v) else "—")
    for c in cols_r2:
        if c in df_ex.columns:
            df_ex[c] = df_ex[c].map(lambda v: fmt_num(float(v), 4, usar_virgula=usar_virgula) if pd.notna(v) else "—")
    for c in cols_mob:
        if c in df_ex.columns:
            df_ex[c] = df_ex[c].map(
                lambda v: (
                    "—"
                    if pd.isna(v)
                    else (
                        fmt_num(float(v), 4, usar_virgula)
                        if 1e-3 <= abs(float(v)) < 1e4
                        else fmt_cientifico(float(v), 2, usar_virgula=usar_virgula)
                    )
                )
            )
    return df_ex


def _assinatura_grade_egt(
    todas_curvas: Sequence[CurvaEGTCarregada],
    *,
    preset_geo: str,
    unidade_w: str,
    unidade_l: str,
    unidade_ci: str,
) -> str:
    """Assinatura completa da grade incluindo conteúdo numérico e parâmetros de geometria."""
    partes = [_digest_curva_egt(c) for c in todas_curvas] + [
        str(preset_geo),
        str(unidade_w),
        str(unidade_l),
        str(unidade_ci),
    ]
    return hashlib.sha1("|".join(partes).encode("utf-8")).hexdigest()[:10]


def _sanitizar_celula_float_pos_egt(val: Any) -> Optional[float]:
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval) or fval <= 0.0:
        return None
    return fval


def _sanitizar_canais_egt(val: Any) -> int:
    if val is None or isinstance(val, (bool, np.bool_)):
        return 1
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return 1
    if not math.isfinite(fval):
        return 1
    return max(1, int(round(fval)))


def _sanitizar_intervalo_slider_egt(
    estado: Any,
    chave_rng: str,
    v_min: float,
    v_max: float,
    default_par: Tuple[float, float],
) -> Optional[Tuple[float, float]]:
    """Garante faixa válida para `st.slider` ou remove chave e retorna `None` se VGS for constante."""
    if not (math.isfinite(v_min) and math.isfinite(v_max)) or v_max <= v_min + 1e-12:
        estado.pop(chave_rng, None)
        return None

    d0, d1 = float(default_par[0]), float(default_par[1])
    if not (math.isfinite(d0) and math.isfinite(d1)):
        d_lo, d_hi = float(v_min), float(v_max)
    else:
        d_lo = max(float(v_min), min(d0, d1))
        d_hi = min(float(v_max), max(d0, d1))
        if d_hi <= d_lo:
            d_lo, d_hi = float(v_min), float(v_max)

    if estado.has(chave_rng):
        salvo = estado.get(chave_rng)
        valido = False
        if isinstance(salvo, (list, tuple)) and len(salvo) == 2:
            try:
                s0, s1 = float(salvo[0]), float(salvo[1])
                if math.isfinite(s0) and math.isfinite(s1):
                    lo_aj = max(float(v_min), min(s0, s1))
                    hi_aj = min(float(v_max), max(s0, s1))
                    if hi_aj > lo_aj:
                        estado.set(chave_rng, (lo_aj, hi_aj))
                        valido = True
            except (TypeError, ValueError):
                valido = False
        if not valido:
            estado.set(chave_rng, (d_lo, d_hi))

    return (d_lo, d_hi)


def _podar_estado_egt(
    estado: Any,
    *,
    chave_grade_ativa: Optional[str] = None,
    cids_ativos: Optional[Sequence[str]] = None,
    limpar_zip: bool = False,
    store: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Remove chaves órfãs (`grade_curvas_*`, `ovr_*`) e invalida cache `.zip` obsoleto."""
    alvo: MutableMapping[str, Any] = st.session_state if store is None else store
    pref_grade = estado.key("grade_curvas") + "_"
    pref_ovr = estado.key("ovr") + "_"
    chave_grade_real = estado.key(chave_grade_ativa) if chave_grade_ativa else None
    cids_set = {str(c) for c in (cids_ativos or ())}

    remover: List[str] = []
    for k in list(alvo.keys()):
        if not isinstance(k, str):
            continue
        if k.startswith(pref_grade):
            if chave_grade_real is None or k != chave_grade_real:
                remover.append(k)
        elif k.startswith(pref_ovr):
            if "_on_" in k:
                cid_k = k.split("_on_", 1)[1]
            elif "_rng_" in k:
                cid_k = k.split("_rng_", 1)[1]
            else:
                cid_k = ""
            if not cid_k or cid_k not in cids_set:
                remover.append(k)

    if not cids_set:
        for suf in ("sel_auditoria", "cmp_vds_filtro", "cmp_modo", "cmp_ctx_sug_prev"):
            remover.append(estado.key(suf))

    if limpar_zip:
        remover.append(estado.key("cache_zip"))
        remover.append(estado.key("zip_cache"))

    removidas = 0
    for k in dict.fromkeys(remover):
        if k in alvo:
            del alvo[k]
            removidas += 1
    return removidas


def _ler_overrides_salvos(estado: Any, cid: str) -> Dict[str, Optional[Tuple[float, float]]]:
    def _ler_par(chave_on: str, chave_rng: str) -> Optional[Tuple[float, float]]:
        if not bool(estado.get(chave_on, False)):
            return None
        rng = estado.get(chave_rng)
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            try:
                v0, v1 = float(rng[0]), float(rng[1])
                if math.isfinite(v0) and math.isfinite(v1):
                    return (v0, v1)
            except (TypeError, ValueError):
                return None
        return None

    return {
        "ss_ida": _ler_par(f"ovr_ss_ida_on_{cid}", f"ovr_ss_ida_rng_{cid}"),
        "vth_ida": _ler_par(f"ovr_vth_ida_on_{cid}", f"ovr_vth_ida_rng_{cid}"),
        "ss_volta": _ler_par(f"ovr_ss_volta_on_{cid}", f"ovr_ss_volta_rng_{cid}"),
        "vth_volta": _ler_par(f"ovr_vth_volta_on_{cid}", f"ovr_vth_volta_rng_{cid}"),
    }


def _idioma_ativo() -> str:
    try:
        return str(st.session_state.get("idioma", DEFAULT_LOCALE) or DEFAULT_LOCALE)
    except Exception:
        return DEFAULT_LOCALE


def _tr(chave_tr: str, **kwargs: Any) -> str:
    return t(f"addons.egt_transferencia.{chave_tr}", lang=_idioma_ativo(), **kwargs)


def _montar_rotulos_plot_egt() -> Dict[str, str]:
    """Constrói mapa de rótulos localizados para as funções puras de plotagem."""
    return {
        "fwd": _tr("plot_fwd"),
        "rev": _tr("plot_rev"),
        "ss_fit": _tr("plot_ss_fit"),
        "vth_extrap": _tr("plot_vth_extrap"),
        "vth_title": _tr("plot_vth_title"),
        "gm_title": _tr("plot_gm_title"),
        "audit_suptitle_prefix": _tr("plot_audit_suptitle_prefix"),
        "evol_suptitle_prefix": _tr("plot_evol_suptitle_prefix"),
        "evol_multi": _tr("plot_evol_multi"),
        "merit_ion_ioff": _tr("plot_merit_ion_ioff", sym=r"$I_{\mathrm{on}}/I_{\mathrm{off}}$"),
        "merit_gm": _tr("plot_merit_gm", sym=r"$g_{m,\max}$"),
        "merit_mob": _tr("plot_merit_mob", sym=r"$\mu_{\mathrm{sat}}$"),
        "merit_hyst": _tr("plot_merit_hyst", sym=r"$\Delta V_{th}$"),
        "vds_nd": _tr("plot_vds_nd"),
        "cmp_mode_por_curva": _tr("plot_cmp_mode_por_curva"),
        "cmp_mode_amostra_x_vds": _tr("plot_cmp_mode_amostra_x_vds"),
        "cmp_mode_media_por_vds": _tr("plot_cmp_mode_media_por_vds"),
        "cmp_mode_agrupado": _tr("plot_cmp_mode_agrupado"),
        "cmp_default": _tr("plot_cmp_default"),
        "cmp_suptitle_prefix": _tr("plot_cmp_suptitle_prefix"),
        "fwd_solid": _tr("plot_fwd_solid"),
        "rev_hatched": _tr("plot_rev_hatched"),
    }


def _render_corpo(cfg_plot: dict, coletor: ColetorResultados) -> None:
    estado = namespace_estado("egt")

    cabecalho_secao(
        _tr("header_title"),
        _tr("header_subtitle"),
        icone=ICON,
    )

    opcoes_modo_egt = [
        "Modo 1 — Comparação entre Amostras / Arquivos",
        "Modo 2 — Variação de VDS (Dedicado)",
    ]
    rotulos_modo_egt = {
        opcoes_modo_egt[0]: _tr("mode_1_label"),
        opcoes_modo_egt[1]: _tr("mode_2_label"),
    }
    chave_modo_egt = estado.key("modo")
    modo_salvo_egt = estado.get("modo_salvo")
    if chave_modo_egt not in st.session_state and modo_salvo_egt in opcoes_modo_egt:
        st.session_state[chave_modo_egt] = modo_salvo_egt
    elif chave_modo_egt in st.session_state and st.session_state[chave_modo_egt] not in opcoes_modo_egt:
        st.session_state[chave_modo_egt] = opcoes_modo_egt[0]

    modo_label = st.radio(
        _tr("work_mode_label"),
        options=opcoes_modo_egt,
        format_func=lambda k: rotulos_modo_egt.get(k, k),
        horizontal=True,
        key=chave_modo_egt,
    )
    modo_label_str = str(modo_label) if modo_label in opcoes_modo_egt else opcoes_modo_egt[0]
    estado.set("modo_salvo", modo_label_str)
    modo_trabalho = "variacao_vds" if modo_label_str.startswith("Modo 2") else "comparacao"
    if estado.has("modo_prev") and estado.get("modo_prev") != modo_trabalho:
        _podar_estado_egt(estado, limpar_zip=True)
    estado.set("modo_prev", modo_trabalho)

    rotulo_up = (
        _tr("upload_label_cmp")
        if modo_trabalho == "comparacao"
        else _tr("upload_label_vds")
    )
    entrada = painel_entrada(
        estado.prefixo,
        rotulo_up,
        tipos=("xls", "xlsx", "csv", "txt", "dat"),
        multiplos=(modo_trabalho == "comparacao"),
        key_uploader=estado.key("uploader", modo_trabalho),
    )
    if entrada.vazia:
        _podar_estado_egt(estado, limpar_zip=True)
        msg_sem_dados(_tr("msg_no_data"))
        return

    usar_virgula_ini = bool(cfg_plot.get("usar_virgula", True))
    arquivos_lidos: List[ArquivoEGTCarregado] = []
    for arq in entrada.arquivos:
        try:
            lido = ler_arquivo_egt(
                arq.getvalue(),
                nome_arquivo=str(arq.name),
                opcoes=entrada.opcoes,
                usar_virgula_rotulo=usar_virgula_ini,
            )
            arquivos_lidos.append(lido)
        except Exception as exc:  # noqa: BLE001
            msg_erro_leitura(str(arq.name), exc, contexto=_tr("ctx_read_error"))

    if not arquivos_lidos:
        _podar_estado_egt(estado, limpar_zip=True)
        return

    # Painel retrátil com metadados extraídos da aba Settings (Keithley 4200)
    settings_exibiveis = [
        (a.nome_arquivo, a.settings_por_aba, a.abas_ignoradas)
        for a in arquivos_lidos
        if a.settings_por_aba or a.abas_ignoradas
    ]
    if settings_exibiveis:
        with st.expander(_tr("expander_settings"), expanded=False):
            for nome_arq, sets_dict, ign in settings_exibiveis:
                suf_ign = _tr("settings_ignored_sheets", sheets=", ".join(ign)) if ign else ""
                st.markdown(f"**{nome_arq}**{suf_ign}")
                if sets_dict:
                    linhas_set = [{"Bloco": k, **v} for k, v in sets_dict.items()]
                    st.dataframe(
                        pd.DataFrame(linhas_set),
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Bloco": st.column_config.TextColumn(_tr("settings_col_block")),
                        },
                    )

    todas_curvas: List[CurvaEGTCarregada] = [c for a in arquivos_lidos for c in a.curvas]
    if not todas_curvas:
        _podar_estado_egt(estado, limpar_zip=True)
        msg_aviso(_tr("warn_no_valid_curves"))
        return

    # Controles de extração física, geometria/capacitância (W, L, Ci) e preset visual (sem st.sidebar)
    with st.expander(_tr("expander_extraction"), expanded=False):
        p1, p2, p3, p4 = st.columns(4)
        opcoes_tipo_canal = ["Tipo-n (VGS crescente liga)", "Tipo-p (VGS decrescente liga)"]
        rotulos_tipo_canal = {
            opcoes_tipo_canal[0]: _tr("channel_n_label"),
            opcoes_tipo_canal[1]: _tr("channel_p_label"),
        }
        tipo_canal_lbl = p1.selectbox(
            _tr("label_channel_type"),
            options=opcoes_tipo_canal,
            format_func=lambda k: rotulos_tipo_canal.get(k, k),
            index=obter_indice_opcao_sessao(st.session_state, "egt_ext", "tipo_canal", opcoes_tipo_canal, 0),
            key=estado.key("tipo_canal"),
        )
        tipo_canal = "p" if tipo_canal_lbl.startswith("Tipo-p") else "n"
        janela_ss = int(
            p2.number_input(
                _tr("label_ss_window"),
                min_value=3,
                max_value=20,
                value=int(obter_numero_sessao(st.session_state, "egt_ext", "win_ss", 6, min_val=3, max_val=20, tipo=int)),
                step=1,
                key=estado.key("win_ss"),
            )
        )
        r2_min_ss = float(
            p3.number_input(
                _tr("label_r2_min_ss"),
                min_value=0.80,
                max_value=0.9999,
                value=float(obter_numero_sessao(st.session_state, "egt_ext", "r2_ss", 0.98, min_val=0.80, max_val=0.9999, tipo=float)),
                step=0.005,
                format="%.4f",
                key=estado.key("r2_ss"),
            )
        )
        janela_vth = int(
            p4.number_input(
                _tr("label_vth_window"),
                min_value=3,
                max_value=30,
                value=int(obter_numero_sessao(st.session_state, "egt_ext", "win_vth", 8, min_val=3, max_val=30, tipo=int)),
                step=1,
                key=estado.key("win_vth"),
            )
        )

        q1, q2, q3, q4 = st.columns(4)
        r2_min_vth = float(
            q1.number_input(
                _tr("label_r2_min_vth"),
                min_value=0.80,
                max_value=0.9999,
                value=float(obter_numero_sessao(st.session_state, "egt_ext", "r2_vth", 0.99, min_val=0.80, max_val=0.9999, tipo=float)),
                step=0.005,
                format="%.4f",
                key=estado.key("r2_vth"),
            )
        )
        suavizar_gm = bool(
            q2.checkbox(
                _tr("chk_smooth_gm"),
                value=obter_bool_sessao(st.session_state, "egt_ext", "sg_on", False),
                key=estado.key("sg_on"),
            )
        )
        sg_win_def = int(obter_numero_sessao(st.session_state, "egt_ext", "sg_win", 7, min_val=5, max_val=21, tipo=int))
        if sg_win_def % 2 == 0:
            sg_win_def = 7
        savgol_win = int(
            q3.number_input(
                _tr("label_savgol_win"),
                min_value=5,
                max_value=21,
                value=sg_win_def,
                step=2,
                disabled=not suavizar_gm,
                key=estado.key("sg_win"),
            )
        )
        ignorar_bordas_gm = int(
            q4.number_input(
                _tr("label_gm_edges"),
                min_value=0,
                max_value=5,
                value=int(obter_numero_sessao(st.session_state, "egt_ext", "gm_edge", 0, min_val=0, max_val=5, tipo=int)),
                step=1,
                key=estado.key("gm_edge"),
            )
        )
        salvar_param_sessao(st.session_state, "egt_ext", "tipo_canal", str(tipo_canal_lbl))
        salvar_param_sessao(st.session_state, "egt_ext", "win_ss", janela_ss)
        salvar_param_sessao(st.session_state, "egt_ext", "r2_ss", r2_min_ss)
        salvar_param_sessao(st.session_state, "egt_ext", "win_vth", janela_vth)
        salvar_param_sessao(st.session_state, "egt_ext", "r2_vth", r2_min_vth)
        salvar_param_sessao(st.session_state, "egt_ext", "sg_on", bool(suavizar_gm))
        salvar_param_sessao(st.session_state, "egt_ext", "sg_win", savgol_win)
        salvar_param_sessao(st.session_state, "egt_ext", "gm_edge", ignorar_bordas_gm)

        st.markdown(_tr("geom_section_title"))
        opcoes_preset_keys = [k for k, _, _ in PRESETS_GEOMETRIA_EGT]
        rotulos_preset_map = {
            "personalizado": _tr("geom_preset_custom"),
            "ossila_ito_ide": _tr("geom_preset_ossila"),
        }
        cfg_preset_map = {k: cfg for k, _, cfg in PRESETS_GEOMETRIA_EGT}
        rotulos_origem_geo = {
            OPCOES_ORIGEM_GEOMETRIA[0]: _tr("geom_origin_nominal"),
            OPCOES_ORIGEM_GEOMETRIA[1]: _tr("geom_origin_measured"),
        }

        preset_era_ausente = not estado.has("mob_preset")
        restaurar_widgets_sem_default_sessao(
            st.session_state,
            "egt_mob",
            {
                estado.key("mob_preset"): {"param": "mob_preset", "tipo": "opcao", "opcoes": opcoes_preset_keys},
                estado.key("mob_tipo_entrada"): {"param": "mob_tipo_entrada", "tipo": "opcao", "opcoes": ["direto", "ide_dedos"]},
                estado.key("mob_origem"): {"param": "mob_origem", "tipo": "opcao", "opcoes": list(OPCOES_ORIGEM_GEOMETRIA)},
                estado.key("mob_w"): {"param": "mob_w", "tipo": "float", "min_val": 0.0},
                estado.key("mob_un_w"): {"param": "mob_un_w", "tipo": "opcao", "opcoes": list(UNIDADES_COMPRIMENTO_W)},
                estado.key("mob_l"): {"param": "mob_l", "tipo": "float", "min_val": 0.0},
                estado.key("mob_un_l"): {"param": "mob_un_l", "tipo": "opcao", "opcoes": list(UNIDADES_COMPRIMENTO_L)},
                estado.key("mob_ide_modo"): {"param": "mob_ide_modo", "tipo": "opcao", "opcoes": ["canais", "dedos"]},
                estado.key("mob_canais"): {"param": "mob_canais", "tipo": "int", "min_val": 1},
                estado.key("mob_dedos"): {"param": "mob_dedos", "tipo": "int", "min_val": 2},
                estado.key("mob_ci"): {"param": "mob_ci", "tipo": "float", "min_val": 0.0},
                estado.key("mob_un_ci"): {"param": "mob_un_ci", "tipo": "opcao", "opcoes": ["µF/cm²", "F/cm²"]},
            },
        )
        if preset_era_ausente and estado.has("mob_preset"):
            estado.set("mob_preset_prev", str(estado.get("mob_preset")))

        estado.setdefault("mob_preset", "personalizado")
        if estado.get("mob_preset") not in opcoes_preset_keys:
            estado.set("mob_preset", "personalizado")
        estado.setdefault("mob_preset_prev", str(estado.get("mob_preset", "personalizado")))
        estado.setdefault("mob_tipo_entrada", "direto")
        if estado.get("mob_tipo_entrada") not in ("direto", "ide_dedos"):
            estado.set("mob_tipo_entrada", "direto")
        estado.setdefault("mob_origem", OPCOES_ORIGEM_GEOMETRIA[0])
        if estado.get("mob_origem") not in OPCOES_ORIGEM_GEOMETRIA:
            estado.set("mob_origem", OPCOES_ORIGEM_GEOMETRIA[0])
        estado.setdefault("mob_w", 2.0)
        estado.setdefault("mob_un_w", "mm")
        if estado.get("mob_un_w") not in UNIDADES_COMPRIMENTO_W:
            estado.set("mob_un_w", "mm")
        estado.setdefault("mob_l", 500.0)
        estado.setdefault("mob_un_l", "µm")
        if estado.get("mob_un_l") not in UNIDADES_COMPRIMENTO_L:
            estado.set("mob_un_l", "µm")
        estado.setdefault("mob_ide_modo", "canais")
        if estado.get("mob_ide_modo") not in ("canais", "dedos"):
            estado.set("mob_ide_modo", "canais")
        estado.setdefault("mob_canais", 1)
        estado.setdefault("mob_dedos", 10)
        estado.setdefault("mob_ci", 0.0)
        estado.setdefault("mob_un_ci", "µF/cm²")
        if estado.get("mob_un_ci") not in ("µF/cm²", "F/cm²"):
            estado.set("mob_un_ci", "µF/cm²")

        g_pre1, g_pre2, g_pre3 = st.columns([1.45, 1.45, 1.0])
        preset_geo = str(
            g_pre1.selectbox(
                _tr("label_geom_preset"),
                options=opcoes_preset_keys,
                format_func=lambda k: rotulos_preset_map.get(k, k),
                key=estado.key("mob_preset"),
            )
        )
        if preset_geo != estado.get("mob_preset_prev"):
            estado.set("mob_preset_prev", preset_geo)
            cfg_pre = cfg_preset_map.get(preset_geo)
            if cfg_pre is not None:
                estado.set("mob_w", float(cfg_pre["w"]))
                estado.set("mob_un_w", str(cfg_pre["unidade_w"]))
                estado.set("mob_l", float(cfg_pre["l"]))
                estado.set("mob_un_l", str(cfg_pre["unidade_l"]))
                estado.set("mob_tipo_entrada", str(cfg_pre["tipo_entrada"]))
                estado.set("mob_canais", int(cfg_pre["n_canais"]))

        tipo_entrada = str(
            g_pre2.selectbox(
                _tr("label_geom_input_type"),
                options=["direto", "ide_dedos"],
                format_func=lambda k: (
                    _tr("geom_input_direct")
                    if k == "direto"
                    else _tr("geom_input_ide")
                ),
                key=estado.key("mob_tipo_entrada"),
            )
        )
        origem_geometria = str(
            g_pre3.selectbox(
                _tr("label_geom_origin"),
                options=list(OPCOES_ORIGEM_GEOMETRIA),
                format_func=lambda k: rotulos_origem_geo.get(k, k),
                key=estado.key("mob_origem"),
            )
        )

        m1, m2, m3, m4, m5, m6 = st.columns([1.05, 0.72, 1.05, 0.72, 1.15, 0.85])
        rotulo_w_campo = _tr("label_w_finger") if tipo_entrada == "ide_dedos" else _tr("label_w_default")
        w_padrao = float(
            m1.number_input(
                rotulo_w_campo,
                min_value=0.0,
                step=0.1,
                format="%.4g",
                key=estado.key("mob_w"),
            )
        )
        unidade_w = str(
            m2.selectbox(
                _tr("label_unit_w"),
                options=list(UNIDADES_COMPRIMENTO_W),
                key=estado.key("mob_un_w"),
            )
        )
        step_l_inp = 1.0 if str(estado.get("mob_un_l", "µm")) == "µm" else 0.1
        l_padrao = float(
            m3.number_input(
                _tr("label_l_default"),
                min_value=0.0,
                step=step_l_inp,
                format="%.4g",
                key=estado.key("mob_l"),
            )
        )
        unidade_l = str(
            m4.selectbox(
                _tr("label_unit_l"),
                options=list(UNIDADES_COMPRIMENTO_L),
                key=estado.key("mob_un_l"),
            )
        )
        ci_padrao = float(
            m5.number_input(
                _tr("label_ci_optional"),
                min_value=0.0,
                step=0.5,
                format="%.4g",
                help=_tr("help_ci_optional"),
                key=estado.key("mob_ci"),
            )
        )
        unidade_ci = str(
            m6.selectbox(
                _tr("label_unit_ci"),
                options=["µF/cm²", "F/cm²"],
                key=estado.key("mob_un_ci"),
            )
        )

        if tipo_entrada == "ide_dedos":
            ide1, ide2 = st.columns([1.5, 1.0])
            ide_modo = str(
                ide1.radio(
                    _tr("label_ide_mode"),
                    options=["canais", "dedos"],
                    horizontal=True,
                    format_func=lambda k: (
                        _tr("ide_mode_channels")
                        if k == "canais"
                        else _tr("ide_mode_fingers")
                    ),
                    key=estado.key("mob_ide_modo"),
                )
            )
            if ide_modo == "dedos":
                n_dedos_padrao = int(
                    ide2.number_input(
                        _tr("label_num_fingers"),
                        min_value=2,
                        step=1,
                        key=estado.key("mob_dedos"),
                    )
                )
                canais_padrao = calcular_canais_ide(n_dedos_padrao)
            else:
                canais_padrao = int(
                    ide2.number_input(
                        _tr("label_num_channels"),
                        min_value=1,
                        step=1,
                        key=estado.key("mob_canais"),
                    )
                )
        else:
            canais_padrao = 1

        salvar_param_sessao(st.session_state, "egt_mob", "mob_preset", preset_geo)
        salvar_param_sessao(st.session_state, "egt_mob", "mob_tipo_entrada", tipo_entrada)
        salvar_param_sessao(st.session_state, "egt_mob", "mob_origem", origem_geometria)
        salvar_param_sessao(st.session_state, "egt_mob", "mob_w", w_padrao)
        salvar_param_sessao(st.session_state, "egt_mob", "mob_un_w", unidade_w)
        salvar_param_sessao(st.session_state, "egt_mob", "mob_l", l_padrao)
        salvar_param_sessao(st.session_state, "egt_mob", "mob_un_l", unidade_l)
        salvar_param_sessao(st.session_state, "egt_mob", "mob_ci", ci_padrao)
        salvar_param_sessao(st.session_state, "egt_mob", "mob_un_ci", unidade_ci)
        if tipo_entrada == "ide_dedos":
            salvar_param_sessao(st.session_state, "egt_mob", "mob_ide_modo", ide_modo)
            if ide_modo == "dedos":
                salvar_param_sessao(st.session_state, "egt_mob", "mob_dedos", n_dedos_padrao)
            else:
                salvar_param_sessao(st.session_state, "egt_mob", "mob_canais", canais_padrao)

        geo_padrao = resumir_geometria_canal(
            w_padrao,
            unidade_w,
            l_padrao,
            unidade_l,
            n_canais=canais_padrao,
        )
        usar_virg_geo = bool(cfg_plot.get("usar_virgula", True))
        if geo_padrao is not None:
            w_eff_txt = fmt_num(geo_padrao["w_eff"], 3, usar_virgula=usar_virg_geo)
            l_txt = fmt_num(geo_padrao["l"], 3, usar_virgula=usar_virg_geo)
            wl_txt = fmt_num(geo_padrao["razao_w_l"], 2, usar_virgula=usar_virg_geo)
            origem_geo_disp = rotulos_origem_geo.get(origem_geometria, origem_geometria)
            st.caption(
                _tr(
                    "caption_geom_summary",
                    w_eff=w_eff_txt,
                    un_w=unidade_w,
                    n_canais=geo_padrao["n_canais"],
                    l_val=l_txt,
                    un_l=unidade_l,
                    wl=wl_txt,
                    origem=origem_geo_disp,
                )
            )
            if geo_padrao["alerta_l_maior_w"]:
                st.warning(_tr("warn_l_gt_w"))

        cfg_efetivo = seletor_preset_ui(cfg_plot, estado, mostrar_paleta=True)

    # Grade editável para seleção de curvas/abas, geometria (W, L, Canais, Ci) e legendas
    linhas_grade = []
    for c in todas_curvas:
        linhas_grade.append(
            {
                "Ativa": True,
                "Arquivo": c.arquivo,
                "Aba": c.aba,
                "VDS (V)": float(c.vds) if c.vds is not None else np.nan,
                "Pontos": len(c.df),
                "Amostra": c.amostra,
                "Legenda": c.rotulo_padrao,
                "W": w_padrao if w_padrao > 0.0 else np.nan,
                "L": l_padrao if l_padrao > 0.0 else np.nan,
                "Canais": int(canais_padrao),
                "Ci": ci_padrao if ci_padrao > 0.0 else np.nan,
            }
        )
    df_grade_in = pd.DataFrame(linhas_grade)
    assin_grade = _assinatura_grade_egt(
        todas_curvas,
        preset_geo=preset_geo,
        unidade_w=unidade_w,
        unidade_l=unidade_l,
        unidade_ci=unidade_ci,
    )
    suf_grade_ativa = f"grade_curvas_{modo_trabalho}_{assin_grade}"

    rot_col_w = f"{_tr('col_w_finger_short') if tipo_entrada == 'ide_dedos' else 'W'} ({unidade_w})"
    with st.expander(_tr("expander_curves_table"), expanded=(modo_trabalho == "comparacao")):
        df_grade_ed = st.data_editor(
            df_grade_in,
            key=estado.key(suf_grade_ativa),
            hide_index=True,
            use_container_width=True,
            num_rows="fixed",
            disabled=["Arquivo", "Aba", "VDS (V)", "Pontos"],
            column_config={
                "Ativa": st.column_config.CheckboxColumn(_tr("col_active"), default=True),
                "Arquivo": st.column_config.TextColumn(_tr("col_file")),
                "Aba": st.column_config.TextColumn(_tr("col_sheet")),
                "VDS (V)": st.column_config.NumberColumn("VDS (V)", format="%.2f"),
                "Pontos": st.column_config.NumberColumn(_tr("col_points"), format="%d"),
                "Amostra": st.column_config.TextColumn(_tr("col_sample")),
                "Legenda": st.column_config.TextColumn(_tr("col_plot_legend")),
                "W": st.column_config.NumberColumn(rot_col_w, min_value=0.0, format="%.4g"),
                "L": st.column_config.NumberColumn(f"L ({unidade_l})", min_value=0.0, format="%.4g"),
                "Canais": st.column_config.NumberColumn(_tr("col_channels"), min_value=1, step=1, format="%d"),
                "Ci": st.column_config.NumberColumn(f"Ci ({unidade_ci})", min_value=0.0, format="%.4g"),
            },
        )

    curvas_ativas: List[Tuple[CurvaEGTCarregada, str, Optional[float], Optional[float], int, Optional[float]]] = []
    for idx_c, orig in enumerate(todas_curvas):
        if idx_c < len(df_grade_ed):
            r = df_grade_ed.iloc[idx_c]
            if not bool(r["Ativa"]):
                continue
            amostra_ed = str(r["Amostra"] if pd.notna(r["Amostra"]) else "").strip() or orig.amostra
            leg_ed = str(r["Legenda"] if pd.notna(r["Legenda"]) else "").strip() or orig.rotulo_padrao
            w_ed = _sanitizar_celula_float_pos_egt(r["W"]) if "W" in r else None
            l_ed = _sanitizar_celula_float_pos_egt(r["L"]) if "L" in r else None
            canais_ed = _sanitizar_canais_egt(r["Canais"]) if "Canais" in r else 1
            ci_ed = _sanitizar_celula_float_pos_egt(r["Ci"]) if "Ci" in r else None
            curva_aj = CurvaEGTCarregada(
                arquivo=orig.arquivo,
                amostra=amostra_ed,
                aba=orig.aba,
                vds=orig.vds,
                df=orig.df,
                colunas_mapeadas=orig.colunas_mapeadas,
                metadados_settings=orig.metadados_settings,
                rotulo_padrao=orig.rotulo_padrao,
                avisos=orig.avisos,
            )
            curvas_ativas.append((curva_aj, leg_ed, w_ed, l_ed, canais_ed, ci_ed))

    if not curvas_ativas:
        _podar_estado_egt(estado, chave_grade_ativa=suf_grade_ativa, cids_ativos=(), limpar_zip=True)
        msg_aviso(_tr("warn_no_active_curves"))
        return

    with st.expander(_tr("expander_main_plot_opts"), expanded=False):
        g1, g2, g3, g4 = st.columns(4)
        opcoes_trecho = ["Ida + Volta (Laço completo)", "Apenas Ida", "Apenas Volta"]
        rotulos_trecho = {
            opcoes_trecho[0]: _tr("sweep_both"),
            opcoes_trecho[1]: _tr("sweep_fwd_only"),
            opcoes_trecho[2]: _tr("sweep_rev_only"),
        }
        trecho_lbl = g1.selectbox(
            _tr("label_displayed_sweeps"),
            options=opcoes_trecho,
            format_func=lambda k: rotulos_trecho.get(k, k),
            index=0,
            key=estado.key("trechos"),
        )
        if trecho_lbl.startswith("Apenas Ida"):
            mostrar_trechos = "ida"
        elif trecho_lbl.startswith("Apenas Volta"):
            mostrar_trechos = "volta"
        else:
            mostrar_trechos = "ida_volta"

        mostrar_igs = bool(g2.checkbox(_tr("chk_show_igs"), value=True, key=estado.key("show_igs")))
        mostrar_marcadores = bool(g3.checkbox(_tr("chk_show_markers"), value=True, key=estado.key("show_markers")))
        opcoes_leg_keys = [k for k, _ in OPCOES_LEGENDA_EGT]
        rotulos_leg_map = {
            "lower right": _tr("leg_lower_right"),
            "best": _tr("leg_best"),
            "upper left": _tr("leg_upper_left"),
            "upper right": _tr("leg_upper_right"),
            "lower left": _tr("leg_lower_left"),
            "fora_direita": _tr("leg_out_right"),
            "fora_acima": _tr("leg_out_top"),
            "fora_abaixo": _tr("leg_out_bottom"),
            "ocultar": _tr("leg_hide"),
        }
        legenda_loc = str(
            g4.selectbox(
                _tr("label_legend_pos"),
                options=opcoes_leg_keys,
                index=0,
                format_func=lambda k: rotulos_leg_map.get(k, k),
                key=estado.key("leg_loc"),
            )
        )

        h1, h2, h3, h4 = st.columns([1.2, 1.0, 0.9, 0.9])
        rotulo_interno = h1.text_input(
            _tr("label_inner_tag"),
            value="",
            placeholder=_tr("placeholder_inner_tag"),
            key=estado.key("rotulo_interno"),
        )
        diferenciar_ida_volta = bool(
            h2.checkbox(
                _tr("chk_diff_fwd_rev"),
                value=False,
                key=estado.key("diff_ida_volta"),
            )
        )
        acoplar_eixos_y = bool(h3.checkbox(_tr("chk_couple_y"), value=True, key=estado.key("acoplar_y")))
        ajuste_lim_manual = bool(h4.checkbox(_tr("chk_manual_ylim"), value=False, key=estado.key("ylim_manual")))

        ylim_ids: Optional[Tuple[float, float]] = None
        ylim_igs: Optional[Tuple[float, float]] = None
        if ajuste_lim_manual:
            l1, l2, l3, l4 = st.columns(4)
            exp_ids_min = int(l1.number_input(_tr("label_log_ids_min"), -14, 0, -11, key=estado.key("exp_ids_min")))
            exp_ids_max = int(l2.number_input(_tr("label_log_ids_max"), -10, 2, -2, key=estado.key("exp_ids_max")))
            if exp_ids_max > exp_ids_min:
                ylim_ids = (10.0 ** exp_ids_min, 10.0 ** exp_ids_max)
            if not acoplar_eixos_y:
                exp_igs_min = int(l3.number_input(_tr("label_log_igs_min"), -14, 0, -11, key=estado.key("exp_igs_min")))
                exp_igs_max = int(l4.number_input(_tr("label_log_igs_max"), -10, 2, -2, key=estado.key("exp_igs_max")))
                if exp_igs_max > exp_igs_min:
                    ylim_igs = (10.0 ** exp_igs_min, 10.0 ** exp_igs_max)

    usar_virgula = bool(cfg_efetivo.get("usar_virgula", True))
    rotulos_plot = _montar_rotulos_plot_egt()

    cids_ativos: List[str] = []
    vistos_cid: set = set()
    for idx_c, (curva_aj, _, _, _, _, _) in enumerate(curvas_ativas):
        cid_base = _id_curva(curva_aj)
        cid_unico = cid_base if cid_base not in vistos_cid else f"{cid_base}_{idx_c}"
        vistos_cid.add(cid_unico)
        cids_ativos.append(cid_unico)

    _podar_estado_egt(
        estado,
        chave_grade_ativa=suf_grade_ativa,
        cids_ativos=cids_ativos,
        limpar_zip=False,
    )

    # Processamento científico de todas as curvas ativas (lendo eventuais overrides manuais salvos)
    resultados: List[ResultadoCurvaEGT] = []
    cids_resultados: List[str] = []
    avisos_globais: List[str] = []
    overrides_por_curva: Dict[str, Dict[str, Optional[Tuple[float, float]]]] = {}
    geometria_assinatura: List[str] = []

    for cid, (curva_aj, legenda_ed, w_ed, l_ed, canais_ed, ci_ed) in zip(cids_ativos, curvas_ativas):
        ovrs = _ler_overrides_salvos(estado, cid)
        overrides_por_curva[cid] = ovrs
        geometria_assinatura.append(f"{cid}:{w_ed}:{l_ed}:{canais_ed}:{ci_ed}")
        res_curva = executar_com_aviso_ui(
            analisar_curva_egt,
            curva_aj,
            rotulo=legenda_ed,
            tipo_canal=tipo_canal,
            janela_ss=janela_ss,
            r2_min_ss=r2_min_ss,
            janela_vth=janela_vth,
            r2_min_vth=r2_min_vth,
            faixa_ss_ida=ovrs["ss_ida"],
            faixa_vth_ida=ovrs["vth_ida"],
            faixa_ss_volta=ovrs["ss_volta"],
            faixa_vth_volta=ovrs["vth_volta"],
            suavizar_gm=suavizar_gm,
            savgol_window=savgol_win,
            ignorar_bordas_gm=ignorar_bordas_gm,
            w=w_ed,
            l=l_ed,
            ci=ci_ed,
            unidade_w=unidade_w,
            unidade_l=unidade_l,
            unidade_ci=unidade_ci,
            n_canais=canais_ed,
            origem_geometria=origem_geometria,
            contexto=_tr("ctx_analyze_curve", legenda=legenda_ed),
            fallback=None,
        )
        if res_curva is None:
            avisos_globais.append(_tr("warn_curve_failed", legenda=legenda_ed))
            continue
        resultados.append(res_curva)
        cids_resultados.append(cid)
        avisos_globais.extend(res_curva.avisos)

        # Publica métricas escalares no Relatório Consolidado
        m_reg, unid_reg, meta_reg = _metricas_e_unidades_egt(res_curva)

        coletor.adicionar(
            res_curva.rotulo,
            m_reg,
            unidades=unid_reg,
            meta=meta_reg,
            desambiguar=f"{res_curva.curva.arquivo}:{res_curva.curva.aba}",
        )

    if not resultados:
        _podar_estado_egt(estado, chave_grade_ativa=suf_grade_ativa, cids_ativos=(), limpar_zip=True)
        return

    # 1) Gráfico Principal — Transferência Double-Y + Legenda Isolada
    st.markdown(_tr("section_main_plot"))
    fig_main = plotar_transferencia_double_y(
        resultados,
        cfg_efetivo,
        mostrar_trechos=mostrar_trechos,
        mostrar_igs=mostrar_igs,
        rotulo_interno=rotulo_interno,
        legenda_loc=legenda_loc,
        acoplar_eixos_y=acoplar_eixos_y,
        ylim_ids=ylim_ids,
        ylim_igs=ylim_igs,
        mostrar_marcadores=mostrar_marcadores,
        diferenciar_ida_volta=diferenciar_ida_volta,
        rotulos_plot=rotulos_plot,
    )
    try:
        st.pyplot(fig_main)
        botao_download_figura(
            fig_main,
            "EGT_Transferencia_DoubleY",
            cfg_efetivo,
            estado.key("fig_main"),
        )
    finally:
        plt.close(fig_main)

    with st.expander(_tr("expander_isolated_legend"), expanded=(legenda_loc == "ocultar")):
        legenda_ncol = int(
            st.number_input(
                _tr("label_legend_cols"),
                min_value=1,
                max_value=4,
                value=1,
                step=1,
                key=estado.key("legenda_ncol"),
            )
        )
        fig_leg = plotar_legenda_isolada(
            resultados,
            cfg_efetivo,
            mostrar_igs=mostrar_igs,
            mostrar_marcadores=mostrar_marcadores,
            diferenciar_ida_volta=diferenciar_ida_volta,
            ncol=legenda_ncol,
            mostrar_trechos=mostrar_trechos,
            rotulos_plot=rotulos_plot,
        )
        try:
            st.pyplot(fig_leg)
            botao_download_figura(
                fig_leg,
                "EGT_Legenda",
                cfg_efetivo,
                estado.key("fig_leg"),
            )
        finally:
            plt.close(fig_leg)

    # 2) Comparação de Figuras de Mérito entre Curvas (sem misturar VDS)
    cmp_vds_filtro: Optional[float] = None
    cmp_modo = "por_curva"
    cmp_incluir_volta = True
    if len(resultados) >= 2:
        st.markdown(_tr("section_merit_cmp"))
        vds_unicos_cmp = listar_vds_distintos(resultados)
        amostras_unicas_cmp = list(dict.fromkeys(str(r.curva.amostra or r.rotulo).strip() for r in resultados))
        opcoes_vds_cmp: List[Optional[float]] = [None] + vds_unicos_cmp
        if estado.get("cmp_vds_filtro") not in opcoes_vds_cmp:
            estado.set("cmp_vds_filtro", None)

        opcoes_modo_cmp = [k for k, _ in MODOS_COMPARACAO_MERITO]
        rotulos_modo_cmp = {
            "por_curva": _tr("cmp_mode_por_curva"),
            "amostra_x_vds": _tr("cmp_mode_amostra_x_vds"),
            "media_por_vds": _tr("cmp_mode_media_por_vds"),
        }

        cm1, cm2, cm3 = st.columns([1.0, 1.45, 1.05])
        cmp_vds_filtro = cm1.selectbox(
            _tr("label_vds_filter"),
            options=opcoes_vds_cmp,
            format_func=lambda v: _tr("filter_all_vds") if v is None else f"{_formatar_vds_curto(float(v), usar_virgula)} V",
            key=estado.key("cmp_vds_filtro"),
        )

        ctx_sug_axv = (
            len(amostras_unicas_cmp) >= 2
            and len(vds_unicos_cmp) >= 2
            and cmp_vds_filtro is None
        )
        if not estado.has("cmp_modo") or estado.get("cmp_modo") not in opcoes_modo_cmp:
            estado.set("cmp_modo", "amostra_x_vds" if ctx_sug_axv else "por_curva")
        elif ctx_sug_axv and not bool(estado.get("cmp_ctx_sug_prev", False)):
            estado.set("cmp_modo", "amostra_x_vds")
        estado.set("cmp_ctx_sug_prev", ctx_sug_axv)

        cmp_modo = str(
            cm2.selectbox(
                _tr("label_cmp_mode"),
                options=opcoes_modo_cmp,
                format_func=lambda k: rotulos_modo_cmp.get(k, k),
                key=estado.key("cmp_modo"),
            )
        )
        cmp_incluir_volta = bool(
            cm3.checkbox(
                _tr("chk_cmp_include_rev"),
                value=True,
                key=estado.key("cmp_volta"),
            )
        )

        fig_cmp = executar_com_aviso_ui(
            plotar_comparacao_figuras_merito,
            resultados,
            cfg_efetivo,
            modo_comparacao=cmp_modo,
            vds_filtro=cmp_vds_filtro,
            incluir_volta=cmp_incluir_volta,
            rotulos_plot=rotulos_plot,
            contexto=_tr("ctx_merit_cmp"),
            fallback=None,
        )
        if fig_cmp is not None:
            try:
                st.pyplot(fig_cmp)
                suf_vds = (
                    f"_VDS_{nome_seguro_arquivo(_formatar_vds_curto(float(cmp_vds_filtro), False))}V"
                    if cmp_vds_filtro is not None
                    else ""
                )
                botao_download_figura(
                    fig_cmp,
                    f"EGT_Comparacao_Figuras_Merito_{cmp_modo}{suf_vds}",
                    cfg_efetivo,
                    estado.key("fig_cmp", cmp_modo, str(cmp_vds_filtro)),
                )
            finally:
                plt.close(fig_cmp)

    # 3) Seção dedicada de Evolução vs VDS (Modo 2)
    vds_distintos = {round(float(r.curva.vds), 4) for r in resultados if r.curva.vds is not None and np.isfinite(r.curva.vds)}
    if modo_trabalho == "variacao_vds" and len(vds_distintos) >= 2:
        st.markdown(_tr("section_evol_vds"))
        fig_vds = plotar_evolucao_vds(resultados, cfg_efetivo, rotulos_plot=rotulos_plot)
        try:
            st.pyplot(fig_vds)
            botao_download_figura(
                fig_vds,
                f"EGT_Evolucao_VDS_{nome_seguro_arquivo(resultados[0].curva.amostra)}",
                cfg_efetivo,
                estado.key("fig_vds"),
            )
        finally:
            plt.close(fig_vds)
        df_evol_vds = (
            montar_tabela_resumo_egt(sorted(resultados, key=lambda r: float(r.curva.vds) if r.curva.vds is not None else 0.0), usar_virgula=usar_virgula)[
                [
                    "Aba",
                    "VDS (V)",
                    "Ion/Ioff Ida",
                    "SS Ida (mV/dec)",
                    "Vth Ida (V)",
                    "Vth Volta (V)",
                    "Delta_Vth (mV)",
                    "gm,max Ida (uS)",
                    "Mobilidade Ida (cm²/V.s)",
                ]
            ]
        )
        st.dataframe(
            _formatar_tabela_exibicao(df_evol_vds, usar_virgula),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Aba": st.column_config.TextColumn(_tr("col_sheet")),
                "Ion/Ioff Ida": st.column_config.TextColumn(_tr("col_ion_ioff_fwd")),
                "SS Ida (mV/dec)": st.column_config.TextColumn(_tr("col_ss_fwd")),
                "Vth Ida (V)": st.column_config.TextColumn(_tr("col_vth_fwd")),
                "Vth Volta (V)": st.column_config.TextColumn(_tr("col_vth_rev")),
                "Delta_Vth (mV)": st.column_config.TextColumn(_tr("col_delta_vth_mv")),
                "gm,max Ida (uS)": st.column_config.TextColumn(_tr("col_gm_fwd")),
                "Mobilidade Ida (cm²/V.s)": st.column_config.TextColumn(_tr("col_mob_fwd")),
            },
        )

    # 4) Auditoria dos Ajustes e Override Manual por Curva
    st.markdown(_tr("section_audit"))
    cids_aud: List[str] = list(cids_resultados)
    mapa_aud: Dict[str, ResultadoCurvaEGT] = dict(zip(cids_aud, resultados))

    if estado.has("sel_auditoria") and estado.get("sel_auditoria") not in cids_aud:
        estado.set("sel_auditoria", cids_aud[0])

    cid_sel = str(
        st.selectbox(
            _tr("label_select_audit_curve"),
            options=cids_aud,
            format_func=lambda cid_k: mapa_aud[cid_k].rotulo,
            key=estado.key("sel_auditoria"),
        )
    )
    res_aud = mapa_aud[cid_sel]
    cid_aud = cid_sel

    v_min_curva = float(np.min(res_aud.ida.vgs_ord))
    v_max_curva = float(np.max(res_aud.ida.vgs_ord))
    passo_slider = calcular_passo_slider(v_min_curva, v_max_curva, res_aud.ida.vgs_ord)

    ss_def = (
        (float(res_aud.ida.ss_ajuste.vgs_min), float(res_aud.ida.ss_ajuste.vgs_max))
        if res_aud.ida.ss_ajuste
        else (v_min_curva, v_max_curva)
    )
    vth_def = (
        (float(res_aud.ida.vth_ajuste.vgs_min), float(res_aud.ida.vth_ajuste.vgs_max))
        if res_aud.ida.vth_ajuste
        else (v_min_curva, v_max_curva)
    )

    with st.expander(_tr("expander_manual_override"), expanded=False):
        oa1, oa2 = st.columns(2)
        with oa1:
            ovr_ss_on = st.checkbox(_tr("chk_ovr_ss_fwd"), value=False, key=estado.key(f"ovr_ss_ida_on_{cid_aud}"))
            val_ss_i = _sanitizar_intervalo_slider_egt(
                estado, f"ovr_ss_ida_rng_{cid_aud}", v_min_curva, v_max_curva, ss_def
            )
            if val_ss_i is not None:
                st.slider(
                    _tr("slider_ss_fwd"),
                    min_value=v_min_curva,
                    max_value=v_max_curva,
                    value=val_ss_i,
                    step=passo_slider,
                    disabled=not ovr_ss_on,
                    key=estado.key(f"ovr_ss_ida_rng_{cid_aud}"),
                )
            else:
                st.caption(_tr("caption_const_vgs_ss_fwd"))
            if res_aud.volta is not None:
                v_min_v = float(np.min(res_aud.volta.vgs_ord))
                v_max_v = float(np.max(res_aud.volta.vgs_ord))
                passo_v = calcular_passo_slider(v_min_v, v_max_v, res_aud.volta.vgs_ord)
                ss_v_def = (
                    (float(res_aud.volta.ss_ajuste.vgs_min), float(res_aud.volta.ss_ajuste.vgs_max))
                    if res_aud.volta.ss_ajuste
                    else (v_min_v, v_max_v)
                )
                ovr_ss_v_on = st.checkbox(_tr("chk_ovr_ss_rev"), value=False, key=estado.key(f"ovr_ss_volta_on_{cid_aud}"))
                val_ss_v = _sanitizar_intervalo_slider_egt(
                    estado, f"ovr_ss_volta_rng_{cid_aud}", v_min_v, v_max_v, ss_v_def
                )
                if val_ss_v is not None:
                    st.slider(
                        _tr("slider_ss_rev"),
                        min_value=v_min_v,
                        max_value=v_max_v,
                        value=val_ss_v,
                        step=passo_v,
                        disabled=not ovr_ss_v_on,
                        key=estado.key(f"ovr_ss_volta_rng_{cid_aud}"),
                    )
                else:
                    st.caption(_tr("caption_const_vgs_ss_rev"))
        with oa2:
            ovr_vth_on = st.checkbox(_tr("chk_ovr_vth_fwd"), value=False, key=estado.key(f"ovr_vth_ida_on_{cid_aud}"))
            val_vth_i = _sanitizar_intervalo_slider_egt(
                estado, f"ovr_vth_ida_rng_{cid_aud}", v_min_curva, v_max_curva, vth_def
            )
            if val_vth_i is not None:
                st.slider(
                    _tr("slider_vth_fwd"),
                    min_value=v_min_curva,
                    max_value=v_max_curva,
                    value=val_vth_i,
                    step=passo_slider,
                    disabled=not ovr_vth_on,
                    key=estado.key(f"ovr_vth_ida_rng_{cid_aud}"),
                )
            else:
                st.caption(_tr("caption_const_vgs_vth_fwd"))
            if res_aud.volta is not None:
                v_min_v = float(np.min(res_aud.volta.vgs_ord))
                v_max_v = float(np.max(res_aud.volta.vgs_ord))
                passo_v = calcular_passo_slider(v_min_v, v_max_v, res_aud.volta.vgs_ord)
                vth_v_def = (
                    (float(res_aud.volta.vth_ajuste.vgs_min), float(res_aud.volta.vth_ajuste.vgs_max))
                    if res_aud.volta.vth_ajuste
                    else (v_min_v, v_max_v)
                )
                ovr_vth_v_on = st.checkbox(_tr("chk_ovr_vth_rev"), value=False, key=estado.key(f"ovr_vth_volta_on_{cid_aud}"))
                val_vth_v = _sanitizar_intervalo_slider_egt(
                    estado, f"ovr_vth_volta_rng_{cid_aud}", v_min_v, v_max_v, vth_v_def
                )
                if val_vth_v is not None:
                    st.slider(
                        _tr("slider_vth_rev"),
                        min_value=v_min_v,
                        max_value=v_max_v,
                        value=val_vth_v,
                        step=passo_v,
                        disabled=not ovr_vth_v_on,
                        key=estado.key(f"ovr_vth_volta_rng_{cid_aud}"),
                    )
                else:
                    st.caption(_tr("caption_const_vgs_vth_rev"))

    mapa_hyst_disp = {
        "Anti-horária (CCW)": _tr("hyst_ccw"),
        "Horária (CW)": _tr("hyst_cw"),
        "Desprezível": _tr("hyst_negligible"),
    }
    mapa_sweep_disp = {
        "Dupla (Ida+Volta)": _tr("sweep_type_dual"),
        "Simples": _tr("sweep_type_single"),
    }

    mob_aud = res_aud.ida.mobilidade
    if mob_aud is not None and np.isfinite(mob_aud.mu_sat_cm2_Vs):
        card_mob = (_tr("metric_mu_sat_fwd"), mob_aud.mu_sat_cm2_Vs)
    elif mob_aud is not None and np.isfinite(mob_aud.mu_ci_A_V2):
        txt_muci = f"{mob_aud.mu_ci_A_V2:.2e}".replace(".", ",") if usar_virgula else f"{mob_aud.mu_ci_A_V2:.2e}"
        card_mob = (_tr("metric_mu_ci_fwd"), txt_muci)
    else:
        card_mob = (_tr("metric_mu_sat_fwd"), float("nan"))

    hyst_card_val = (
        mapa_hyst_disp.get(res_aud.histerese.sentido, res_aud.histerese.sentido)
        if res_aud.histerese
        else _tr("sweep_type_single")
    )
    linha_metricas(
        [
            (_tr("metric_ion_ioff_fwd"), f"{res_aud.ida.ion_ioff:.2e}".replace(".", ",") if usar_virgula else f"{res_aud.ida.ion_ioff:.2e}"),
            (_tr("metric_ss_fwd"), res_aud.ida.ss_ajuste.valor_parametro if res_aud.ida.ss_ajuste else float("nan")),
            (_tr("metric_vth_fwd"), res_aud.ida.vth_ajuste.valor_parametro if res_aud.ida.vth_ajuste else float("nan")),
            card_mob,
            (_tr("metric_gm_max_fwd"), res_aud.ida.gm_max_uS),
            ("ΔVth (mV)", res_aud.histerese.delta_vth_mV if res_aud.histerese else float("nan")),
            (_tr("metric_hysteresis"), hyst_card_val),
        ],
        usar_virgula=usar_virgula,
        casas=3,
    )

    mostrar_volta_aud = st.checkbox(
        _tr("chk_overlay_rev_audit"),
        value=(res_aud.volta is not None),
        disabled=(res_aud.volta is None),
        key=estado.key("show_volta_aud"),
    )
    fig_aud = plotar_auditoria_ajustes(
        res_aud,
        cfg_efetivo,
        mostrar_volta=mostrar_volta_aud,
        rotulos_plot=rotulos_plot,
    )
    try:
        st.pyplot(fig_aud)
        botao_download_figura(
            fig_aud,
            f"EGT_Auditoria_{nome_seguro_arquivo(res_aud.rotulo)}",
            cfg_efetivo,
            estado.key("fig_aud", cid_aud),
        )
    finally:
        plt.close(fig_aud)

    if mob_aud is not None and mob_aud.alerta_l_maior_w:
        st.warning(_tr("warn_l_gt_w"))
    geo_aud = resumir_geometria_canal(
        res_aud.w,
        res_aud.unidade_w,
        res_aud.l,
        res_aud.unidade_l,
        n_canais=res_aud.n_canais,
    )
    if geo_aud is not None:
        origem_aud_disp = rotulos_origem_geo.get(res_aud.origem_geometria, res_aud.origem_geometria)
        st.caption(
            _tr(
                "caption_geom_audit",
                origem=origem_aud_disp,
                w_eff=fmt_num(geo_aud["w_eff"], 3, usar_virgula),
                un_w=res_aud.unidade_w,
                n_canais=geo_aud["n_canais"],
                l_val=fmt_num(geo_aud["l"], 3, usar_virgula),
                un_l=res_aud.unidade_l,
                wl=fmt_num(geo_aud["razao_w_l"], 2, usar_virgula),
            )
        )

    if res_aud.avisos:
        for av in res_aud.avisos:
            st.caption(f"ℹ️ {av}")

    # 5) Tabela Resumo Completa & Exportação .CSV / .ZIP
    st.markdown(_tr("section_summary_export"))
    df_resumo = montar_tabela_resumo_egt(resultados, usar_virgula=usar_virgula)
    origem_cfg_disp = rotulos_origem_geo.get(origem_geometria, origem_geometria)
    st.caption(
        _tr(
            "caption_geom_configured",
            origem=origem_cfg_disp,
            un_w=unidade_w,
            un_l=unidade_l,
            un_ci=unidade_ci,
        )
    )
    st.dataframe(
        _formatar_tabela_exibicao(
            df_resumo,
            usar_virgula,
            mapa_display_valores={
                "Varredura": mapa_sweep_disp,
                "Origem Geometria": rotulos_origem_geo,
                "Sentido Histerese": mapa_hyst_disp,
            },
        ),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Amostra": st.column_config.TextColumn(_tr("col_sample")),
            "Legenda": st.column_config.TextColumn(_tr("col_legend")),
            "Aba": st.column_config.TextColumn(_tr("col_sheet")),
            "Varredura": st.column_config.TextColumn(_tr("col_sweep")),
            "Canais": st.column_config.TextColumn(_tr("col_channels")),
            "Origem Geometria": st.column_config.TextColumn(_tr("col_geom_origin")),
            "Ion Ida (A)": st.column_config.TextColumn(_tr("col_ion_fwd")),
            "Ioff Ida (A)": st.column_config.TextColumn(_tr("col_ioff_fwd")),
            "VGS_Ioff Ida (V)": st.column_config.TextColumn(_tr("col_vgs_ioff_fwd")),
            "Ion/Ioff Ida": st.column_config.TextColumn(_tr("col_ion_ioff_fwd")),
            "Ion/Ioff Volta": st.column_config.TextColumn(_tr("col_ion_ioff_rev")),
            "SS Ida (mV/dec)": st.column_config.TextColumn(_tr("col_ss_fwd")),
            "R2_SS Ida": st.column_config.TextColumn(_tr("col_r2_ss_fwd")),
            "Faixa SS Ida": st.column_config.TextColumn(_tr("col_range_ss_fwd")),
            "SS Volta (mV/dec)": st.column_config.TextColumn(_tr("col_ss_rev")),
            "Vth Ida (V)": st.column_config.TextColumn(_tr("col_vth_fwd")),
            "R2_Vth Ida": st.column_config.TextColumn(_tr("col_r2_vth_fwd")),
            "Faixa Vth Ida": st.column_config.TextColumn(_tr("col_range_vth_fwd")),
            "Vth Volta (V)": st.column_config.TextColumn(_tr("col_vth_rev")),
            "Slope sqrt(|IDS|) Ida (A^1/2/V)": st.column_config.TextColumn(_tr("col_slope_sqrt_fwd")),
            "Constante 2L/(W*Ci) (cm²/F)": st.column_config.TextColumn(_tr("col_const_2lwci")),
            "mu*Ci Ida (A/V²)": st.column_config.TextColumn(_tr("col_muci_fwd")),
            "Mobilidade Ida (cm²/V.s)": st.column_config.TextColumn(_tr("col_mob_fwd")),
            "Mobilidade Volta (cm²/V.s)": st.column_config.TextColumn(_tr("col_mob_rev")),
            "Delta_Vth (V)": st.column_config.TextColumn(_tr("col_delta_vth_v")),
            "Delta_Vth (mV)": st.column_config.TextColumn(_tr("col_delta_vth_mv")),
            "Delta_V_meia (V)": st.column_config.TextColumn(_tr("col_delta_vmid_v")),
            "Sentido Histerese": st.column_config.TextColumn(_tr("col_hyst_dir")),
            "gm,max Ida (uS)": st.column_config.TextColumn(_tr("col_gm_fwd")),
            "VGS_gm,max Ida (V)": st.column_config.TextColumn(_tr("col_vgs_gm_fwd")),
            "gm,max Volta (uS)": st.column_config.TextColumn(_tr("col_gm_rev")),
            "Arquivo": st.column_config.TextColumn(_tr("col_file")),
        },
    )

    opts_plot = {
        "mostrar_trechos": mostrar_trechos,
        "mostrar_igs": mostrar_igs,
        "rotulo_interno": rotulo_interno,
        "legenda_loc": legenda_loc,
        "acoplar_eixos_y": acoplar_eixos_y,
        "ylim_ids": ylim_ids,
        "ylim_igs": ylim_igs,
        "mostrar_marcadores": mostrar_marcadores,
        "diferenciar_ida_volta": diferenciar_ida_volta,
        "legenda_ncol": legenda_ncol,
        "cmp_modo": cmp_modo,
        "cmp_vds_filtro": cmp_vds_filtro,
        "cmp_incluir_volta": cmp_incluir_volta,
        "preset_geometria": preset_geo,
        "origem_geometria": origem_geometria,
        "unidade_w": unidade_w,
        "unidade_l": unidade_l,
        "unidade_ci": unidade_ci,
    }

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        botao_download_csv(
            df_resumo,
            "Resumo_Parametros_EGT",
            cfg_efetivo,
            estado.key("dl_csv"),
            label=_tr("btn_download_csv"),
        )
    with col_dl2:
        assinatura_zip = _assinatura_pacote_zip_egt(
            resultados,
            geometria_assinatura,
            modo_trabalho=modo_trabalho,
            tipo_canal=tipo_canal,
            preset_geo=preset_geo,
            origem_geometria=origem_geometria,
            unidade_w=unidade_w,
            unidade_l=unidade_l,
            unidade_ci=unidade_ci,
            janela_ss=janela_ss,
            r2_min_ss=r2_min_ss,
            janela_vth=janela_vth,
            r2_min_vth=r2_min_vth,
            suavizar_gm=suavizar_gm,
            savgol_win=savgol_win,
            ignorar_bordas_gm=ignorar_bordas_gm,
            overrides_por_curva=overrides_por_curva,
            opts_plot=opts_plot,
            cfg_efetivo=cfg_efetivo,
            opcoes_parser=entrada.opcoes,
            idioma=_idioma_ativo(),
        )

        render_botao_exportacao_zip(
            estado,
            cfg_efetivo,
            lambda: construir_pacote_zip_egt(
                resultados,
                df_resumo,
                cfg_efetivo,
                opts_plot=opts_plot,
                modo_trabalho=modo_trabalho,
                avisos=list(dict.fromkeys(avisos_globais)),
                rotulos_plot=rotulos_plot,
            ),
            assinatura=assinatura_zip,
            nome_arquivo="Pacote_EGT_Transferencia.zip",
        )


def render(cfg_plot: dict) -> None:
    """Ponto de entrada obrigatório chamado pelo `app.py` dentro de um `@st.fragment`."""
    with sessao_resultados(TEC_EGT, ORIGEM_REGISTRO, cfg_plot, "egt_reg") as coletor:
        _render_corpo(cfg_plot, coletor)
