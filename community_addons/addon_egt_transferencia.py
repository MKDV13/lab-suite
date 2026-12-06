# -*- coding: utf-8 -*-
"""
addons/addon_egt_transferencia.py
Módulo: Caracterização Elétrica de Transistores de Porta Eletrolítica (EGTs)
  - Leitura nativa de arquivos `.xls` (OLE2/BIFF) multi-aba do Keithley 4200
    (e fallback para `.xlsx`, `.csv`, `.txt`, `.dat`, `.tsv`)
  - Extração automática de metadados da aba `Settings` (quando presente)
  - Segmentação automática de varredura dupla (Ida vs. Volta) com vértice duplicado
  - Extração quantitativa fiel ao fluxo OriginLab:
      * Razão Ion/Ioff (filtrando zeros/NaN)
      * Subthreshold Swing (SS, mV/dec) estritamente após VGS(Ioff)
      * Tensão de Threshold (Vth, V) por extrapolação linear de sqrt(|IDS|)
      * Transcondutância máxima (gm,max, µS) via d|IDS|/dVGS (Savitzky-Golay opcional)
      * Análise completa de histerese (ΔVth, ΔV_meia em Imid, sentido CW/CCW)
  - Modos de trabalho: Comparação entre Amostras e Variação de VDS Dedicada
  - Gráficos OriginPro (Transferência Double-Y, Auditoria de Ajustes 1×3 e Evolução vs. VDS)
  - Integração opcional ao Relatório Consolidado (`core/resultados.py`) e exportação `.zip`
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.signal import savgol_filter

from core.addon_utils import (
    TabelaCarregada,
    _extrair_stem_e_extensao,
    executar_com_aviso_ui,
    exportar_resultados_zip,
    ler_tabela_flexivel,
    mapear_colunas_por_alias,
    namespace_estado,
    render_botao_exportacao_zip,
    seletor_preset_ui,
    validar_colunas_tabela,
)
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

    mapa = mapear_colunas_por_alias(list(df_conv.columns), ALIASES_EGT)
    if mapa.get("VGS") is None or mapa.get("IDS") is None:
        return None

    df_out = pd.DataFrame()
    df_out["VGS"] = pd.to_numeric(df_conv[mapa["VGS"]], errors="coerce")
    df_out["IDS"] = pd.to_numeric(df_conv[mapa["IDS"]], errors="coerce")
    if mapa.get("VDS") is not None:
        df_out["VDS"] = pd.to_numeric(df_conv[mapa["VDS"]], errors="coerce")
    if mapa.get("IGS") is not None:
        df_out["IGS"] = pd.to_numeric(df_conv[mapa["IGS"]], errors="coerce")

    df_out = df_out.dropna(subset=["VGS", "IDS"]).reset_index(drop=True)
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
    extraindo metadados de `Settings` e detectando VDS constante por aba.
    """
    if not conteudo_bytes or not conteudo_bytes.strip():
        raise ValueError(f"O arquivo '{nome_arquivo}' está vazio.")

    amostra_stem, ext = _extrair_stem_e_extensao(nome_arquivo)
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
                continue

            chave_set = _normalizar_chave_aba_settings(sh_name)
            meta_set = settings_por_aba.get(chave_set) or settings_por_aba.get("_global") or {}
            curva = _padronizar_df_aba_egt(
                df_raw,
                arquivo=nome_limpo,
                amostra=amostra_stem,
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
                    continue
                chave_set = _normalizar_chave_aba_settings(sh_name)
                meta_set = settings_por_aba.get(chave_set) or settings_por_aba.get("_global") or {}
                curva = _padronizar_df_aba_egt(
                    df_raw,
                    arquivo=nome_limpo,
                    amostra=amostra_stem,
                    aba=sh_name,
                    meta_settings=meta_set,
                    decimal=".",
                    usar_virgula_rotulo=usar_virgula_rotulo,
                )
                if curva is None:
                    abas_ignoradas.append(sh_name)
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
        aliases_colunas=ALIASES_EGT,
        colunas_obrigatorias=("VGS", "IDS"),
        min_linhas=5,
        min_colunas_numericas=2,
    )
    curva = _padronizar_df_aba_egt(
        tab.df,
        arquivo=nome_limpo,
        amostra=amostra_stem,
        aba="Dados",
        meta_settings={},
        decimal=tab.meta_leitura.decimal_usado,
        usar_virgula_rotulo=usar_virgula_rotulo,
    )
    if curva is None:
        raise ValueError(f"Não foi possível extrair colunas VGS e IDS válidas de '{nome_limpo}'.")

    return ArquivoEGTCarregado(
        nome_arquivo=nome_limpo,
        formato=ext or "txt",
        curvas=(curva,),
        abas_ignoradas=(),
        settings_por_aba={},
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

    if abs(slope) <= 1e-18:
        valor = float("nan")
        aviso = "Inclinação nula na faixa manual selecionada."
    else:
        valor = (1000.0 / abs(slope)) if modo == "SS" else (-intercept / slope)
        aviso = None

    return AjusteLinearRegiao(
        valor_parametro=float(valor),
        slope=float(slope),
        intercept=float(intercept),
        r2=float(r2),
        vgs_min=float(np.min(xw)),
        vgs_max=float(np.max(xw)),
        n_pontos=int(xw.size),
        manual=True,
        aviso=aviso,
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
) -> ParametrosRamoEGT:
    """
    Calcula Ion/Ioff, Subthreshold Swing (SS), Tensão de Threshold (Vth) e
    Transcondutância máxima (gm,max) para um ramo (`ida` ou `volta`) de EGT.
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
        ss_ajuste = _ajustar_regiao_manual(v_on, log_on, faixa_ss, modo="SS")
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
        vth_ajuste = _ajustar_regiao_manual(v_on, sqrt_on, faixa_vth, modo="Vth")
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
            if win >= 3 and win > poly:
                abs_para_deriv = savgol_filter(abs_gm, window_length=win, polyorder=poly)
            else:
                avisos.append(f"{trecho} (gm): pontos insuficientes para Savitzky-Golay (janela {savgol_window}).")

        gm_uS = dir_on * np.gradient(abs_para_deriv, v_gm) * 1e6
        b = max(0, int(ignorar_bordas_gm))
        if b > 0 and len(gm_uS) > 2 * b:
            fatia_gm = gm_uS[b:-b]
            idx_local = int(np.argmax(fatia_gm))
            idx_gm_max = b + idx_local
        else:
            idx_gm_max = int(np.argmax(gm_uS))
        gm_max_uS = float(gm_uS[idx_gm_max])
        vgs_gm_max = float(v_gm[idx_gm_max])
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
) -> ResultadoCurvaEGT:
    """Pipeline completo de segmentação, extração de parâmetros e histerese para uma curva EGT."""
    seg = segmentar_varredura(curva.df, "VGS")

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

        ss_v = volta.ss_ajuste.valor_parametro if (volta and volta.ss_ajuste) else np.nan
        vth_v = volta.vth_ajuste.valor_parametro if (volta and volta.vth_ajuste) else np.nan

        linhas.append(
            {
                "Amostra": res.curva.amostra,
                "Legenda": res.rotulo,
                "Aba": res.curva.aba,
                "VDS (V)": float(res.curva.vds) if res.curva.vds is not None else np.nan,
                "Varredura": "Dupla (Ida+Volta)" if res.segmentacao.dupla else "Simples",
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
) -> Figure:
    """
    Gráfico Principal Double-Y no estilo OriginPro:
      - Eixo X: V_GS (V) linear
      - Eixo Y esquerdo: |I_DS| (A) log, linha espessa com círculos preenchidos (-o)
      - Eixo Y direito: |I_GS| (A) log, linha fina sem marcadores (-), mesma cor
    """
    if not resultados:
        raise ValueError("Nenhuma curva EGT disponível para plotagem.")

    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.5))),
        dpi=150,
    )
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
    if handles_totais:
        alvo_leg = ax2 if ax2 is not None else ax
        leg = alvo_leg.legend(
            handles_totais,
            labels_totais,
            loc=legenda_loc,
            frameon=True,
            fancybox=False,
            edgecolor="black",
            facecolor="white",
            framealpha=0.95,
            fontsize=int(cfg_plot.get("font_legend", 10)),
        )
        leg.get_frame().set_linewidth(0.9)
        leg.set_zorder(25)

    fig.tight_layout()
    return fig


def plotar_auditoria_ajustes(
    resultado: ResultadoCurvaEGT,
    cfg_plot: Mapping[str, Any],
    *,
    mostrar_volta: bool = True,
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
        label="Ida",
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
            label="Volta",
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
        ax_a.plot(vx, vy, linestyle="-", linewidth=max(2.0, lw * 1.4), color=cor_fit, label="Ajuste SS", zorder=6)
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
    ax_b.plot(
        ida.vgs_ord,
        ida.sqrt_ids_ord * 1e3,
        linestyle="-",
        marker="o",
        markersize=max(3.0, ms * 0.75),
        linewidth=lw,
        color=cor_ida,
        label="Ida",
        zorder=3,
    )
    if volta is not None:
        ax_b.plot(
            volta.vgs_ord,
            volta.sqrt_ids_ord * 1e3,
            linestyle="--",
            marker="o",
            markersize=max(2.5, ms * 0.6),
            linewidth=max(1.0, lw * 0.85),
            color=cor_volta,
            alpha=0.85,
            label="Volta",
            zorder=2,
        )

    if ida.vth_ajuste is not None and np.isfinite(ida.vth_ajuste.valor_parametro):
        aj_v = ida.vth_ajuste
        v_ext_lo = min(aj_v.vgs_min, aj_v.valor_parametro)
        v_ext_hi = max(aj_v.vgs_max, aj_v.valor_parametro)
        vx_ext = np.linspace(v_ext_lo, v_ext_hi, 50)
        vy_ext = (aj_v.slope * vx_ext + aj_v.intercept) * 1e3
        ax_b.axvspan(aj_v.vgs_min, aj_v.vgs_max, color=cor_fit, alpha=0.12, zorder=1)
        ax_b.plot(vx_ext, vy_ext, linestyle="-", linewidth=max(2.0, lw * 1.4), color=cor_fit, label="Extrapolação $V_{th}$", zorder=6)
        ax_b.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9, zorder=1)
        ax_b.scatter([aj_v.valor_parametro], [0.0], color=cor_fit, edgecolor="black", s=60, zorder=7)
        linhas_txt = [
            f"$V_{{th}}$ = {fmt_num(aj_v.valor_parametro, 3, usar_virgula)} V",
            f"$R^2$ = {fmt_num(aj_v.r2, 4, usar_virgula)}",
        ]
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
    ax_b.set_title("Tensão de Threshold ($V_{th}$)", fontsize=font_labels, pad=6)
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
        label="$g_m$ Ida",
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
            label="$g_m$ Volta",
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
    ax_c.set_title(r"Transcondutância ($g_m$)", fontsize=font_labels, pad=6)
    aplicar_estilo_origin(ax_c, dict(cfg_plot), log_x=False, log_y=False)
    legenda_origin(ax_c, dict(cfg_plot), loc="lower right", fontsize=max(8, font_legend - 1))

    fig.suptitle(f"Auditoria de Extração — {resultado.rotulo}", fontsize=font_labels + 1, fontweight="bold")
    fig.tight_layout()
    return fig


def plotar_evolucao_vds(
    resultados: Sequence[ResultadoCurvaEGT],
    cfg_plot: Mapping[str, Any],
) -> Figure:
    """
    Gráfico 2×2 para Modo 2 (Variação de VDS): Ion/Ioff, SS, Vth (Ida/Volta) e gm,max vs. VDS.
    """
    validos = [r for r in resultados if r.curva.vds is not None and np.isfinite(r.curva.vds)]
    if len(validos) < 2:
        raise ValueError("São necessários pelo menos 2 valores válidos de VDS para plotar a evolução.")

    validos = sorted(validos, key=lambda r: float(r.curva.vds))
    vds = np.array([float(r.curva.vds) for r in validos], dtype=float)
    ion_ioff = np.array([r.ida.ion_ioff for r in validos], dtype=float)
    ss_ida = np.array([r.ida.ss_ajuste.valor_parametro if r.ida.ss_ajuste else np.nan for r in validos], dtype=float)
    vth_ida = np.array([r.ida.vth_ajuste.valor_parametro if r.ida.vth_ajuste else np.nan for r in validos], dtype=float)
    vth_volta = np.array([r.volta.vth_ajuste.valor_parametro if (r.volta and r.volta.vth_ajuste) else np.nan for r in validos], dtype=float)
    gm_ida = np.array([r.ida.gm_max_uS for r in validos], dtype=float)
    delta_vth_mv = np.array([r.histerese.delta_vth_mV if r.histerese else np.nan for r in validos], dtype=float)

    larg = max(9.0, float(cfg_plot.get("fig_w", 7.8)) * 1.2)
    alt = max(6.8, float(cfg_plot.get("fig_h", 5.5)) * 1.2)
    fig, axes = plt.subplots(2, 2, figsize=(larg, alt), dpi=150)

    lw, ms = estilo_serie_cfg(cfg_plot)
    font_labels = int(cfg_plot.get("font_labels", 12))
    c0 = cor_da_paleta(0, cfg_plot)
    c1 = cor_da_paleta(1, cfg_plot)
    c2 = cor_da_paleta(2, cfg_plot)

    # 1) Ion/Ioff
    ax00 = axes[0, 0]
    m_io = np.isfinite(ion_ioff) & (ion_ioff > 0.0)
    if np.any(m_io):
        ax00.plot(vds[m_io], ion_ioff[m_io], "-o", color=c0, linewidth=lw, markersize=ms, label="Ida")
    ax00.set_xlabel(r"$V_{\mathrm{DS}}$ (V)", fontsize=font_labels)
    ax00.set_ylabel(r"$I_{\mathrm{on}} / I_{\mathrm{off}}$", fontsize=font_labels)
    aplicar_estilo_origin(ax00, dict(cfg_plot), log_x=False, log_y=True)
    _configurar_eixo_log_y(ax00, cfg_plot)

    # 2) SS
    ax01 = axes[0, 1]
    m_ss = np.isfinite(ss_ida)
    if np.any(m_ss):
        ax01.plot(vds[m_ss], ss_ida[m_ss], "-s", color=c1, linewidth=lw, markersize=ms, label="SS Ida")
    ax01.set_xlabel(r"$V_{\mathrm{DS}}$ (V)", fontsize=font_labels)
    ax01.set_ylabel("SS (mV/dec)", fontsize=font_labels)
    aplicar_estilo_origin(ax01, dict(cfg_plot), log_x=False, log_y=False)

    # 3) Vth Ida/Volta + ΔVth
    ax10 = axes[1, 0]
    m_vi = np.isfinite(vth_ida)
    if np.any(m_vi):
        ax10.plot(vds[m_vi], vth_ida[m_vi], "-o", color=c0, linewidth=lw, markersize=ms, label=r"$V_{th}$ Ida")
    m_vv = np.isfinite(vth_volta)
    if np.any(m_vv):
        ax10.plot(vds[m_vv], vth_volta[m_vv], "--^", color=c2, linewidth=lw, markersize=ms, label=r"$V_{th}$ Volta")
    ax10.set_xlabel(r"$V_{\mathrm{DS}}$ (V)", fontsize=font_labels)
    ax10.set_ylabel(r"$V_{th}$ (V)", fontsize=font_labels)
    aplicar_estilo_origin(ax10, dict(cfg_plot), log_x=False, log_y=False)
    legenda_origin(ax10, dict(cfg_plot), loc="best")

    # 4) gm,max e ΔVth (eixo secundário se houver ΔVth)
    ax11 = axes[1, 1]
    m_gm = np.isfinite(gm_ida)
    if np.any(m_gm):
        ax11.plot(vds[m_gm], gm_ida[m_gm], "-D", color=c0, linewidth=lw, markersize=ms, label=r"$g_{m,\max}$ Ida")
    ax11.set_xlabel(r"$V_{\mathrm{DS}}$ (V)", fontsize=font_labels)
    ax11.set_ylabel(r"$g_{m,\max}$ ($\mu$S)", fontsize=font_labels)
    m_dv = np.isfinite(delta_vth_mv)
    if np.any(m_dv):
        ax11_r = ax11.twinx()
        ax11_r.plot(vds[m_dv], delta_vth_mv[m_dv], ":o", color=c1, linewidth=max(1.2, lw * 0.9), markersize=ms, label=r"$\Delta V_{th}$")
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

    amostra_tit = validos[0].curva.amostra
    fig.suptitle(f"Evolução dos Parâmetros com $V_{{DS}}$ — {amostra_tit}", fontsize=font_labels + 1, fontweight="bold")
    fig.tight_layout()
    return fig


def construir_pacote_zip_egt(
    resultados: Sequence[ResultadoCurvaEGT],
    df_resumo: pd.DataFrame,
    cfg_plot: Mapping[str, Any],
    *,
    opts_plot: Optional[Mapping[str, Any]] = None,
    modo_trabalho: str = "comparacao",
    avisos: Sequence[str] = (),
) -> bytes:
    """Gera o pacote `.zip` em memória com figuras, tabela resumo e curvas tratadas."""
    if not resultados:
        raise ValueError("Nenhum resultado disponível para empacotamento.")

    opts = dict(opts_plot or {})
    figuras: Dict[str, Figure] = {}
    tabelas: Dict[str, pd.DataFrame] = {"tabelas/resumo_parametros_egt.csv": df_resumo}

    figuras["figuras/transferencia_double_y"] = plotar_transferencia_double_y(
        resultados,
        cfg_plot,
        mostrar_trechos=str(opts.get("mostrar_trechos", "ida_volta")),
        mostrar_igs=bool(opts.get("mostrar_igs", True)),
        rotulo_interno=str(opts.get("rotulo_interno", "")),
        legenda_loc=str(opts.get("legenda_loc", "lower right")),
        acoplar_eixos_y=bool(opts.get("acoplar_eixos_y", True)),
        ylim_ids=opts.get("ylim_ids"),
        ylim_igs=opts.get("ylim_igs"),
        mostrar_marcadores=bool(opts.get("mostrar_marcadores", True)),
    )

    mostrar_volta_aud = str(opts.get("mostrar_trechos", "ida_volta")) != "ida"
    nomes_usados: Dict[str, int] = {}
    for res in resultados:
        base_nome = nome_seguro_arquivo(f"{res.curva.amostra}_{res.curva.aba}")
        if base_nome in nomes_usados:
            nomes_usados[base_nome] += 1
            slug = f"{base_nome}_{nomes_usados[base_nome]}"
        else:
            nomes_usados[base_nome] = 1
            slug = base_nome

        tabelas[f"dados/{slug}_tratada.csv"] = res.df_tratada
        figuras[f"figuras/auditoria_{slug}"] = plotar_auditoria_ajustes(
            res,
            cfg_plot,
            mostrar_volta=mostrar_volta_aud,
        )

    vds_distintos = {round(float(r.curva.vds), 4) for r in resultados if r.curva.vds is not None and np.isfinite(r.curva.vds)}
    if modo_trabalho == "variacao_vds" and len(vds_distintos) >= 2:
        figuras["figuras/evolucao_parametros_vds"] = plotar_evolucao_vds(resultados, cfg_plot)

    return exportar_resultados_zip(
        cfg_plot,
        tabelas=tabelas,
        figuras=figuras,
        metadados={
            "modulo": TITLE,
            "modo_trabalho": modo_trabalho,
            "n_curvas": len(resultados),
            "opcoes_grafico": {
                k: v for k, v in opts.items() if isinstance(v, (str, int, float, bool, list, tuple)) or v is None
            },
        },
        avisos=list(avisos),
        fechar_figuras=True,
    )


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
    if res_curva.curva.vds is not None:
        m_reg["VDS_V"] = float(res_curva.curva.vds)
    if res_curva.ida.ss_ajuste and np.isfinite(res_curva.ida.ss_ajuste.valor_parametro):
        m_reg["SS_ida_mV_dec"] = res_curva.ida.ss_ajuste.valor_parametro
    if res_curva.ida.vth_ajuste and np.isfinite(res_curva.ida.vth_ajuste.valor_parametro):
        m_reg["Vth_ida_V"] = res_curva.ida.vth_ajuste.valor_parametro
    if res_curva.volta:
        m_reg["gm_max_volta_uS"] = res_curva.volta.gm_max_uS
        if res_curva.volta.ss_ajuste and np.isfinite(res_curva.volta.ss_ajuste.valor_parametro):
            m_reg["SS_volta_mV_dec"] = res_curva.volta.ss_ajuste.valor_parametro
        if res_curva.volta.vth_ajuste and np.isfinite(res_curva.volta.vth_ajuste.valor_parametro):
            m_reg["Vth_volta_V"] = res_curva.volta.vth_ajuste.valor_parametro
    if res_curva.histerese:
        if np.isfinite(res_curva.histerese.delta_vth_V):
            m_reg["Delta_Vth_V"] = res_curva.histerese.delta_vth_V
        if np.isfinite(res_curva.histerese.delta_v_meia_V):
            m_reg["Delta_Vmeia_V"] = res_curva.histerese.delta_v_meia_V
        m_reg["Histerese_sentido"] = res_curva.histerese.sentido

    unidades = {
        "VDS_V": "V",
        "Ion_A": "A",
        "Ioff_A": "A",
        "SS_ida_mV_dec": "mV/dec",
        "SS_volta_mV_dec": "mV/dec",
        "Vth_ida_V": "V",
        "Vth_volta_V": "V",
        "Delta_Vth_V": "V",
        "Delta_Vmeia_V": "V",
        "gm_max_ida_uS": "µS",
        "gm_max_volta_uS": "µS",
    }
    meta = {
        "arquivo": res_curva.curva.arquivo,
        "aba": res_curva.curva.aba,
        "tipo_canal": res_curva.tipo_canal,
    }
    return m_reg, unidades, meta


def _egt_lote_parsear(
    conteudo: bytes,
    nome: str,
    opcoes: OpcoesParser,
    params: Dict[str, Any],
) -> ArquivoEGTCarregado:
    del params
    return ler_arquivo_egt(conteudo, nome_arquivo=nome, opcoes=opcoes)


def _egt_lote_calcular(grupo: Sequence[Any], params: Dict[str, Any]) -> List[Any]:
    from core.lote import SubResultado  # noqa: PLC0415 - import tardio sobrevive ao hot-reload de core/

    curvas = [c for item in grupo for c in item.dados.curvas]
    if not curvas:
        raise ValueError("Nenhuma curva EGT válida encontrada no grupo.")

    tipo_canal = str(params.get("tipo_canal", "n"))
    janela_ss = int(params.get("janela_ss", 6))
    r2_min_ss = float(params.get("r2_min_ss", 0.98))
    janela_vth = int(params.get("janela_vth", 8))
    r2_min_vth = float(params.get("r2_min_vth", 0.99))
    suavizar_gm = bool(params.get("suavizar_gm", False))
    savgol_window = int(params.get("savgol_window", 7))
    ignorar_bordas_gm = int(params.get("ignorar_bordas_gm", 0))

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


def _egt_lote_figura(sub: Any, id_saida: str, cfg_plot: dict) -> Figure:
    res: ResultadoCurvaEGT = sub.dados["resultado"]
    params = sub.dados.get("params", {})
    trechos = str(params.get("mostrar_trechos", "ida_volta"))
    mostrar_igs = bool(params.get("mostrar_igs", True))

    if id_saida == "transferencia_double_y":
        return plotar_transferencia_double_y(
            [res],
            cfg_plot,
            mostrar_trechos=trechos,
            mostrar_igs=mostrar_igs,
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
        lista_res.append(replace(res, rotulo=rot_final))

    params0 = series[0][1].dados.get("params", {})
    trechos = str(params0.get("mostrar_trechos", "ida_volta"))
    mostrar_igs = bool(params0.get("mostrar_igs", True))

    if id_saida == "transferencia_double_y":
        fig = plotar_transferencia_double_y(
            lista_res,
            cfg_plot,
            mostrar_trechos=trechos,
            mostrar_igs=mostrar_igs,
        )
        if titulo_custom and fig.axes:
            fig.axes[0].set_title(titulo_custom, fontsize=int(cfg_plot.get("font_labels", 12)), pad=8)
            fig.tight_layout()
        return fig
    if id_saida == "evolucao_vds":
        fig = plotar_evolucao_vds(lista_res, cfg_plot)
        if titulo_custom:
            fig.suptitle(titulo_custom, fontsize=int(cfg_plot.get("font_labels", 12)) + 1, fontweight="bold")
            fig.tight_layout()
        return fig
    if id_saida == "auditoria_ajustes":
        fig = plotar_auditoria_ajustes(lista_res[0], cfg_plot, mostrar_volta=(trechos != "ida"))
        if titulo_custom:
            fig.suptitle(titulo_custom, fontsize=int(cfg_plot.get("font_labels", 12)) + 1, fontweight="bold")
            fig.tight_layout()
        return fig
    raise ValueError(f"Saída EGT desconhecida no gráfico conjunto: '{id_saida}'.")


def _egt_lote_zip_extra(
    pacote: Any,
    itens_subs: Sequence[Tuple[str, List[Any]]],
    cfg_plot: Mapping[str, Any],
    params: Mapping[str, Any],
) -> None:
    del params
    resultados: List[ResultadoCurvaEGT] = []
    nomes_usados: Dict[str, int] = {}
    for amostra, subs in itens_subs:
        for sub in subs:
            res: ResultadoCurvaEGT = sub.dados["resultado"]
            rot = f"{amostra} · {sub.sufixo}" if sub.sufixo else amostra
            resultados.append(replace(res, rotulo=rot))
            if not res.df_tratada.empty:
                base_slug = nome_seguro_arquivo(f"{amostra}_{res.curva.aba}")
                cont = nomes_usados.get(base_slug, 0) + 1
                nomes_usados[base_slug] = cont
                slug = base_slug if cont == 1 else f"{base_slug}_{cont}"
                pacote.adicionar_csv(f"dados/egt/{slug}_tratada.csv", res.df_tratada)

    if resultados:
        df_resumo = montar_tabela_resumo_egt(
            resultados,
            usar_virgula=bool(cfg_plot.get("usar_virgula", True)),
        )
        pacote.adicionar_csv("tabelas/egt_resumo_lote.csv", df_resumo)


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
        ),
        parsear=_egt_lote_parsear,
        calcular=_egt_lote_calcular,
        gerar_saida=_egt_lote_figura,
        gerar_figura_grupo=_egt_lote_figura_grupo,
        exportar_zip_extra=_egt_lote_zip_extra,
        substitui_zip_figuras_padrao=False,
        permite_replicas=True,
        ordem=float(ORDER),
        descricao="Extrai Ion/Ioff, SS, Vth, gm,max e histerese; arquivos .xls multi-aba geram '<amostra> · VDS=...'.",
    )


# ==============================================================================
# CAMADA 2: INTERFACE STREAMLIT (executa isolada dentro de @st.fragment)
# ==============================================================================
def _id_curva(curva: CurvaEGTCarregada) -> str:
    return hashlib.sha1(f"{curva.arquivo}::{curva.aba}".encode("utf-8")).hexdigest()[:10]


def _formatar_tabela_exibicao(df: pd.DataFrame, usar_virgula: bool) -> pd.DataFrame:
    df_ex = df.copy()
    cols_sci = ("Ion Ida (A)", "Ioff Ida (A)", "Ion/Ioff Ida", "Ion/Ioff Volta")
    cols_num2 = ("VDS (V)", "VGS_Ioff Ida (V)", "SS Ida (mV/dec)", "SS Volta (mV/dec)", "gm,max Ida (uS)", "VGS_gm,max Ida (V)", "gm,max Volta (uS)", "Delta_Vth (mV)")
    cols_num3 = ("Vth Ida (V)", "Vth Volta (V)", "Delta_Vth (V)", "Delta_V_meia (V)")
    cols_r2 = ("R2_SS Ida", "R2_Vth Ida")

    for c in cols_sci:
        if c in df_ex.columns:
            df_ex[c] = df_ex[c].map(lambda v: fmt_cientifico(float(v), 2, usar_virgula=usar_virgula) if pd.notna(v) else "—")
    for c in cols_num2:
        if c in df_ex.columns:
            df_ex[c] = df_ex[c].map(lambda v: fmt_num(float(v), 2, usar_virgula=usar_virgula) if pd.notna(v) else "—")
    for c in cols_num3:
        if c in df_ex.columns:
            df_ex[c] = df_ex[c].map(lambda v: fmt_num(float(v), 3, usar_virgula=usar_virgula) if pd.notna(v) else "—")
    for c in cols_r2:
        if c in df_ex.columns:
            df_ex[c] = df_ex[c].map(lambda v: fmt_num(float(v), 4, usar_virgula=usar_virgula) if pd.notna(v) else "—")
    return df_ex


def _ler_overrides_salvos(estado: Any, cid: str) -> Dict[str, Optional[Tuple[float, float]]]:
    def _ler_par(chave_on: str, chave_rng: str) -> Optional[Tuple[float, float]]:
        if not bool(estado.get(chave_on, False)):
            return None
        rng = estado.get(chave_rng)
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            return (float(rng[0]), float(rng[1]))
        return None

    return {
        "ss_ida": _ler_par(f"ovr_ss_ida_on_{cid}", f"ovr_ss_ida_rng_{cid}"),
        "vth_ida": _ler_par(f"ovr_vth_ida_on_{cid}", f"ovr_vth_ida_rng_{cid}"),
        "ss_volta": _ler_par(f"ovr_ss_volta_on_{cid}", f"ovr_ss_volta_rng_{cid}"),
        "vth_volta": _ler_par(f"ovr_vth_volta_on_{cid}", f"ovr_vth_volta_rng_{cid}"),
    }


def _render_corpo(cfg_plot: dict, coletor: ColetorResultados) -> None:
    estado = namespace_estado("egt")

    cabecalho_secao(
        "Caracterização de Transistores de Porta Eletrolítica (EGTs)",
        "Leitura nativa de planilhas `.xls` multi-aba do Keithley 4200 (e fallback tabular), "
        "segmentação Ida/Volta, extração fiel ao OriginLab (Ion/Ioff, SS, Vth, gm,max) e análise de histerese.",
        icone=ICON,
    )

    modo_label = st.radio(
        "Modo de Trabalho",
        options=[
            "Modo 1 — Comparação entre Amostras / Arquivos",
            "Modo 2 — Variação de VDS (Dedicado)",
        ],
        horizontal=True,
        key=estado.key("modo"),
    )
    modo_trabalho = "variacao_vds" if modo_label.startswith("Modo 2") else "comparacao"

    rotulo_up = (
        "Carregar arquivos de transferência (.xls do Keithley 4200, .xlsx, .csv, .txt, .dat)"
        if modo_trabalho == "comparacao"
        else "Carregar arquivo `.xls` único com abas de variação de VDS (Data, Append1, Append2...)"
    )
    entrada = painel_entrada(
        estado.prefixo,
        rotulo_up,
        tipos=("xls", "xlsx", "csv", "txt", "dat"),
        multiplos=(modo_trabalho == "comparacao"),
        key_uploader=estado.key("uploader", modo_trabalho),
    )
    if entrada.vazia:
        msg_sem_dados("Envie acima o(s) arquivo(s) `.xls` do Keithley 4200 ou tabelas CSV/TXT para iniciar a análise.")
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
            msg_erro_leitura(str(arq.name), exc, contexto="arquivo EGT")

    if not arquivos_lidos:
        return

    # Painel retrátil com metadados extraídos da aba Settings (Keithley 4200)
    settings_exibiveis = [
        (a.nome_arquivo, a.settings_por_aba, a.abas_ignoradas)
        for a in arquivos_lidos
        if a.settings_por_aba or a.abas_ignoradas
    ]
    if settings_exibiveis:
        with st.expander("🧾 Metadados do Keithley 4200 (`Settings`) e Abas Detectadas", expanded=False):
            for nome_arq, sets_dict, ign in settings_exibiveis:
                st.markdown(f"**{nome_arq}**" + (f" — abas auxiliares/vazias ignoradas: `{', '.join(ign)}`" if ign else ""))
                if sets_dict:
                    linhas_set = [{"Bloco": k, **v} for k, v in sets_dict.items()]
                    st.dataframe(pd.DataFrame(linhas_set), use_container_width=True, hide_index=True)

    todas_curvas: List[CurvaEGTCarregada] = [c for a in arquivos_lidos for c in a.curvas]
    if not todas_curvas:
        msg_aviso("Nenhuma curva válida foi encontrada nos arquivos carregados.")
        return

    # Grade editável para seleção de curvas/abas e edição de legendas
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
            }
        )
    df_grade_in = pd.DataFrame(linhas_grade)
    assin_grade = hashlib.sha1(
        "|".join(f"{c.arquivo}:{c.aba}:{len(c.df)}" for c in todas_curvas).encode("utf-8")
    ).hexdigest()[:10]

    with st.expander("📋 Curvas Carregadas, Seleção de Abas ($V_{DS}$) e Legendas Editáveis", expanded=(modo_trabalho == "comparacao")):
        df_grade_ed = st.data_editor(
            df_grade_in,
            key=estado.key("grade_curvas", modo_trabalho, assin_grade),
            hide_index=True,
            use_container_width=True,
            num_rows="fixed",
            disabled=["Arquivo", "Aba", "VDS (V)", "Pontos"],
            column_config={
                "Ativa": st.column_config.CheckboxColumn("Ativa", default=True),
                "VDS (V)": st.column_config.NumberColumn("VDS (V)", format="%.2f"),
                "Amostra": st.column_config.TextColumn("Amostra"),
                "Legenda": st.column_config.TextColumn("Legenda no Gráfico"),
            },
        )

    curvas_ativas: List[Tuple[CurvaEGTCarregada, str]] = []
    for idx_c, orig in enumerate(todas_curvas):
        if idx_c < len(df_grade_ed):
            r = df_grade_ed.iloc[idx_c]
            if not bool(r["Ativa"]):
                continue
            amostra_ed = str(r["Amostra"] if pd.notna(r["Amostra"]) else "").strip() or orig.amostra
            leg_ed = str(r["Legenda"] if pd.notna(r["Legenda"]) else "").strip() or orig.rotulo_padrao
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
            curvas_ativas.append((curva_aj, leg_ed))

    if not curvas_ativas:
        msg_aviso("Nenhuma curva marcada como ativa na tabela acima.")
        return

    # Controles de extração física e preset visual (dentro da aba, sem st.sidebar)
    with st.expander("⚙️ Parâmetros de Extração Física e Estilo Visual", expanded=False):
        p1, p2, p3, p4 = st.columns(4)
        tipo_canal_lbl = p1.selectbox(
            "Tipo de Canal",
            options=["Tipo-n (VGS crescente liga)", "Tipo-p (VGS decrescente liga)"],
            index=0,
            key=estado.key("tipo_canal"),
        )
        tipo_canal = "p" if tipo_canal_lbl.startswith("Tipo-p") else "n"
        janela_ss = int(p2.number_input("Janela SS (pts)", min_value=3, max_value=20, value=6, step=1, key=estado.key("win_ss")))
        r2_min_ss = float(p3.number_input("R² mínimo (SS)", min_value=0.80, max_value=0.9999, value=0.98, step=0.005, format="%.4f", key=estado.key("r2_ss")))
        janela_vth = int(p4.number_input("Janela Vth (pts)", min_value=3, max_value=30, value=8, step=1, key=estado.key("win_vth")))

        q1, q2, q3, q4 = st.columns(4)
        r2_min_vth = float(q1.number_input("R² mínimo (Vth)", min_value=0.80, max_value=0.9999, value=0.99, step=0.005, format="%.4f", key=estado.key("r2_vth")))
        suavizar_gm = bool(q2.checkbox("Suavizar gm (Savitzky-Golay)", value=False, key=estado.key("sg_on")))
        savgol_win = int(q3.number_input("Janela Savitzky-Golay", min_value=5, max_value=21, value=7, step=2, disabled=not suavizar_gm, key=estado.key("sg_win")))
        ignorar_bordas_gm = int(q4.number_input("Ignorar bordas em gm (pts)", min_value=0, max_value=5, value=0, step=1, key=estado.key("gm_edge")))

        cfg_efetivo = seletor_preset_ui(cfg_plot, estado, mostrar_paleta=True)

    with st.expander("🎨 Opções do Gráfico Principal (Double-Y)", expanded=False):
        g1, g2, g3, g4 = st.columns(4)
        trecho_lbl = g1.selectbox(
            "Trechos exibidos",
            options=["Ida + Volta (Laço completo)", "Apenas Ida", "Apenas Volta"],
            index=0,
            key=estado.key("trechos"),
        )
        if trecho_lbl.startswith("Apenas Ida"):
            mostrar_trechos = "ida"
        elif trecho_lbl.startswith("Apenas Volta"):
            mostrar_trechos = "volta"
        else:
            mostrar_trechos = "ida_volta"

        mostrar_igs = bool(g2.checkbox("Exibir |IGS| no eixo direito", value=True, key=estado.key("show_igs")))
        mostrar_marcadores = bool(g3.checkbox("Marcadores em |IDS| (-o)", value=True, key=estado.key("show_markers")))
        legenda_loc = str(
            g4.selectbox(
                "Posição da Legenda",
                options=["lower right", "best", "upper left", "upper right", "lower left"],
                index=0,
                key=estado.key("leg_loc"),
            )
        )

        h1, h2, h3 = st.columns([1.4, 1.0, 1.0])
        rotulo_interno = h1.text_input(
            "Rótulo interno no gráfico (canto sup. esquerdo)",
            value="",
            placeholder="Ex.: Kraft Paper",
            key=estado.key("rotulo_interno"),
        )
        acoplar_eixos_y = bool(h2.checkbox("Acoplar décadas de |IDS| e |IGS|", value=True, key=estado.key("acoplar_y")))
        ajuste_lim_manual = bool(h3.checkbox("Limites manuais do eixo Y", value=False, key=estado.key("ylim_manual")))

        ylim_ids: Optional[Tuple[float, float]] = None
        ylim_igs: Optional[Tuple[float, float]] = None
        if ajuste_lim_manual:
            l1, l2, l3, l4 = st.columns(4)
            exp_ids_min = int(l1.number_input("log10 |IDS| mín", -14, 0, -11, key=estado.key("exp_ids_min")))
            exp_ids_max = int(l2.number_input("log10 |IDS| máx", -10, 2, -2, key=estado.key("exp_ids_max")))
            if exp_ids_max > exp_ids_min:
                ylim_ids = (10.0 ** exp_ids_min, 10.0 ** exp_ids_max)
            if not acoplar_eixos_y:
                exp_igs_min = int(l3.number_input("log10 |IGS| mín", -14, 0, -11, key=estado.key("exp_igs_min")))
                exp_igs_max = int(l4.number_input("log10 |IGS| máx", -10, 2, -2, key=estado.key("exp_igs_max")))
                if exp_igs_max > exp_igs_min:
                    ylim_igs = (10.0 ** exp_igs_min, 10.0 ** exp_igs_max)

    usar_virgula = bool(cfg_efetivo.get("usar_virgula", True))

    # Processamento científico de todas as curvas ativas (lendo eventuais overrides manuais salvos)
    resultados: List[ResultadoCurvaEGT] = []
    avisos_globais: List[str] = []
    overrides_por_curva: Dict[str, Dict[str, Optional[Tuple[float, float]]]] = {}

    for curva_aj, legenda_ed in curvas_ativas:
        cid = _id_curva(curva_aj)
        ovrs = _ler_overrides_salvos(estado, cid)
        overrides_por_curva[cid] = ovrs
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
            contexto=f"análise de '{legenda_ed}'",
            fallback=None,
        )
        if res_curva is None:
            avisos_globais.append(f"Falha ao processar '{legenda_ed}'.")
            continue
        resultados.append(res_curva)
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
        return

    # 1) Gráfico Principal — Transferência Double-Y
    st.markdown("### 📈 Gráfico Principal — Transferência Double-Y")
    opts_plot = {
        "mostrar_trechos": mostrar_trechos,
        "mostrar_igs": mostrar_igs,
        "rotulo_interno": rotulo_interno,
        "legenda_loc": legenda_loc,
        "acoplar_eixos_y": acoplar_eixos_y,
        "ylim_ids": ylim_ids,
        "ylim_igs": ylim_igs,
        "mostrar_marcadores": mostrar_marcadores,
    }
    fig_main = plotar_transferencia_double_y(resultados, cfg_efetivo, **opts_plot)
    st.pyplot(fig_main)
    botao_download_figura(
        fig_main,
        "EGT_Transferencia_DoubleY",
        cfg_efetivo,
        estado.key("fig_main"),
    )
    plt.close(fig_main)

    # 2) Seção dedicada de Evolução vs VDS (Modo 2)
    vds_distintos = {round(float(r.curva.vds), 4) for r in resultados if r.curva.vds is not None and np.isfinite(r.curva.vds)}
    if modo_trabalho == "variacao_vds" and len(vds_distintos) >= 2:
        st.markdown("### 📉 Evolução dos Parâmetros em Função de $V_{DS}$")
        fig_vds = plotar_evolucao_vds(resultados, cfg_efetivo)
        st.pyplot(fig_vds)
        botao_download_figura(
            fig_vds,
            f"EGT_Evolucao_VDS_{nome_seguro_arquivo(resultados[0].curva.amostra)}",
            cfg_efetivo,
            estado.key("fig_vds"),
        )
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
                ]
            ]
        )
        st.dataframe(_formatar_tabela_exibicao(df_evol_vds, usar_virgula), use_container_width=True, hide_index=True)

    # 3) Auditoria dos Ajustes e Override Manual por Curva
    st.markdown("### 🔬 Auditoria dos Ajustes (Ida vs. Volta) e Override Manual")
    rotulos_aud = [r.rotulo for r in resultados]
    idx_aud = st.selectbox(
        "Selecionar curva para auditoria",
        options=list(range(len(resultados))),
        format_func=lambda i: rotulos_aud[i],
        key=estado.key("sel_auditoria"),
    )
    res_aud = resultados[int(idx_aud)]
    cid_aud = _id_curva(res_aud.curva)

    v_min_curva = float(np.min(res_aud.ida.vgs_ord))
    v_max_curva = float(np.max(res_aud.ida.vgs_ord))
    passo_slider = 0.05 if (v_max_curva - v_min_curva) >= 0.5 else 0.01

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

    with st.expander("🎛️ Override Manual das Faixas de Ajuste (curva selecionada)", expanded=False):
        oa1, oa2 = st.columns(2)
        with oa1:
            ovr_ss_on = st.checkbox("Override manual de SS (Ida)", value=False, key=estado.key(f"ovr_ss_ida_on_{cid_aud}"))
            st.slider(
                "Faixa VGS para SS Ida (V)",
                min_value=v_min_curva,
                max_value=v_max_curva,
                value=(max(v_min_curva, ss_def[0]), min(v_max_curva, ss_def[1])),
                step=passo_slider,
                disabled=not ovr_ss_on,
                key=estado.key(f"ovr_ss_ida_rng_{cid_aud}"),
            )
            if res_aud.volta is not None:
                ss_v_def = (
                    (float(res_aud.volta.ss_ajuste.vgs_min), float(res_aud.volta.ss_ajuste.vgs_max))
                    if res_aud.volta.ss_ajuste
                    else (v_min_curva, v_max_curva)
                )
                ovr_ss_v_on = st.checkbox("Override manual de SS (Volta)", value=False, key=estado.key(f"ovr_ss_volta_on_{cid_aud}"))
                st.slider(
                    "Faixa VGS para SS Volta (V)",
                    min_value=v_min_curva,
                    max_value=v_max_curva,
                    value=(max(v_min_curva, ss_v_def[0]), min(v_max_curva, ss_v_def[1])),
                    step=passo_slider,
                    disabled=not ovr_ss_v_on,
                    key=estado.key(f"ovr_ss_volta_rng_{cid_aud}"),
                )
        with oa2:
            ovr_vth_on = st.checkbox("Override manual de Vth (Ida)", value=False, key=estado.key(f"ovr_vth_ida_on_{cid_aud}"))
            st.slider(
                "Faixa VGS para Vth Ida (V)",
                min_value=v_min_curva,
                max_value=v_max_curva,
                value=(max(v_min_curva, vth_def[0]), min(v_max_curva, vth_def[1])),
                step=passo_slider,
                disabled=not ovr_vth_on,
                key=estado.key(f"ovr_vth_ida_rng_{cid_aud}"),
            )
            if res_aud.volta is not None:
                vth_v_def = (
                    (float(res_aud.volta.vth_ajuste.vgs_min), float(res_aud.volta.vth_ajuste.vgs_max))
                    if res_aud.volta.vth_ajuste
                    else (v_min_curva, v_max_curva)
                )
                ovr_vth_v_on = st.checkbox("Override manual de Vth (Volta)", value=False, key=estado.key(f"ovr_vth_volta_on_{cid_aud}"))
                st.slider(
                    "Faixa VGS para Vth Volta (V)",
                    min_value=v_min_curva,
                    max_value=v_max_curva,
                    value=(max(v_min_curva, vth_v_def[0]), min(v_max_curva, vth_v_def[1])),
                    step=passo_slider,
                    disabled=not ovr_vth_v_on,
                    key=estado.key(f"ovr_vth_volta_rng_{cid_aud}"),
                )

    linha_metricas(
        [
            ("Ion/Ioff (Ida)", f"{res_aud.ida.ion_ioff:.2e}".replace(".", ",") if usar_virgula else f"{res_aud.ida.ion_ioff:.2e}"),
            ("SS Ida (mV/dec)", res_aud.ida.ss_ajuste.valor_parametro if res_aud.ida.ss_ajuste else float("nan")),
            ("Vth Ida (V)", res_aud.ida.vth_ajuste.valor_parametro if res_aud.ida.vth_ajuste else float("nan")),
            ("gm,max Ida (µS)", res_aud.ida.gm_max_uS),
            ("ΔVth (mV)", res_aud.histerese.delta_vth_mV if res_aud.histerese else float("nan")),
            ("Histerese", res_aud.histerese.sentido if res_aud.histerese else "Simples"),
        ],
        usar_virgula=usar_virgula,
        casas=3,
    )

    mostrar_volta_aud = st.checkbox(
        "Sobrepor ramo de Volta nos gráficos de auditoria",
        value=(res_aud.volta is not None),
        disabled=(res_aud.volta is None),
        key=estado.key("show_volta_aud"),
    )
    fig_aud = plotar_auditoria_ajustes(res_aud, cfg_efetivo, mostrar_volta=mostrar_volta_aud)
    st.pyplot(fig_aud)
    botao_download_figura(
        fig_aud,
        f"EGT_Auditoria_{nome_seguro_arquivo(res_aud.rotulo)}",
        cfg_efetivo,
        estado.key("fig_aud", cid_aud),
    )
    plt.close(fig_aud)

    if res_aud.avisos:
        for av in res_aud.avisos:
            st.caption(f"ℹ️ {av}")

    # 4) Tabela Resumo Completa & Exportação .CSV / .ZIP
    st.markdown("### 📊 Tabela Resumo de Parâmetros e Exportação")
    df_resumo = montar_tabela_resumo_egt(resultados, usar_virgula=usar_virgula)
    st.dataframe(_formatar_tabela_exibicao(df_resumo, usar_virgula), use_container_width=True, hide_index=True)

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        botao_download_csv(
            df_resumo,
            "Resumo_Parametros_EGT",
            cfg_efetivo,
            estado.key("dl_csv"),
            label="📊 Baixar Tabela Resumo (.CSV)",
        )
    with col_dl2:
        assinatura_zip = hashlib.sha1(
            "|".join(
                [f"{r.curva.arquivo}:{r.curva.aba}:{r.rotulo}" for r in resultados]
                + [
                    modo_trabalho,
                    tipo_canal,
                    str(janela_ss),
                    str(r2_min_ss),
                    str(janela_vth),
                    str(r2_min_vth),
                    str(suavizar_gm),
                    str(savgol_win),
                    str(ignorar_bordas_gm),
                    str(overrides_por_curva),
                    str(opts_plot),
                    str(cfg_efetivo.get("preset_id")),
                    str(cfg_efetivo.get("palette_id")),
                    str(cfg_efetivo.get("export_fmt")),
                    str(cfg_efetivo.get("export_dpi")),
                    str(cfg_efetivo.get("csv_br")),
                    str(cfg_efetivo.get("usar_virgula")),
                ]
            ).encode("utf-8")
        ).hexdigest()[:12]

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
            ),
            assinatura=assinatura_zip,
            nome_arquivo="Pacote_EGT_Transferencia.zip",
        )


def render(cfg_plot: dict) -> None:
    """Ponto de entrada obrigatório chamado pelo `app.py` dentro de um `@st.fragment`."""
    with sessao_resultados(TEC_EGT, ORIGEM_REGISTRO, cfg_plot, "egt_reg") as coletor:
        _render_corpo(cfg_plot, coletor)
