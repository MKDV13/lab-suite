# -*- coding: utf-8 -*-
"""
core/iv_core.py
Núcleo científico puro (sem chamadas `st.*`) para análise elétrica DC (2 terminais):
  - Leitura universal (Keithley, Keysight, Autolab, Ivium, planilhas CSV/TXT/TSV/DAT/XLSX)
  - Conversão de unidades e cálculo de densidade de corrente (J × V)
  - Regime Ôhmico / Linear (R, G, R², resistividade ρ e condutividade σ)
  - Análise Semilog (log|I| × V) e razão de retificação |I(+V0) / I(-V0)|
  - Análise de Histerese / Varredura Cíclica (Ida/Volta, área do laço e abertura ΔI)
  - Geração de figuras OriginPro/presets e empacotamento consolidado em `.zip`
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.signal import savgol_filter

from core.addon_utils import (
    MetadadosArquivo,
    TabelaCarregada,
    _extrair_stem_e_extensao,
    _normalizar_colunas_numericas,
    _tentar_leitura_mista,
    aplicar_estilo_figura,
    exportar_resultados_zip,
    extrair_metadados_nome,
    ler_tabela_flexivel,
    mapear_colunas_por_alias,
)
from core.parsers import (
    OpcoesParser,
    ResultadoLeituraTabela,
    _eh_token_overflow,
    _normalizar_zeros_assinados,
    _split_linha_candidato,
    converter_token_float,
    decodificar_bytes_seguro,
    extrair_keithley_iv,
)
from core.plotting import fmt_cientifico, fmt_num
from core.presets_export import cor_da_paleta, estilo_serie_cfg

UNIDADES_TENSAO: Dict[str, float] = {"V": 1.0, "mV": 1e3}
UNIDADES_CORRENTE: Dict[str, float] = {"A": 1.0, "mA": 1e3, "µA": 1e6, "nA": 1e9}

FATOR_ENTRADA_TENSAO: Dict[str, float] = {
    "V": 1.0,
    "mV": 1e-3,
    "µV": 1e-6,
    "uV": 1e-6,
    "μV": 1e-6,
}

FATOR_ENTRADA_CORRENTE: Dict[str, float] = {
    "A": 1.0,
    "mA": 1e-3,
    "µA": 1e-6,
    "uA": 1e-6,
    "μA": 1e-6,
    "nA": 1e-9,
    "pA": 1e-12,
}

UNIDADES_IV_REGISTRO: Dict[str, str] = {
    "R": "Ω",
    "G": "S",
    "sigma": "S/m",
    "rho": "Ω·m",
    "slope": "A/V",
    "R_ida": "Ω",
    "G_ida": "S",
    "sigma_ida": "S/m",
    "slope_ida": "A/V",
    "R_volta": "Ω",
    "G_volta": "S",
    "sigma_volta": "S/m",
    "slope_volta": "A/V",
    "area_histerese": "W",
    "abertura_histerese": "A",
    "desvio_max_histerese": "%",
    "razao_retificacao": "adim",
    "J_max": "A/cm²",
    "J_sc": "mA/cm²",
    "V_oc": "V",
    "J_max_pv": "mA/cm²",
    "V_max_pv": "V",
    "P_max": "mW/cm²",
    "FF": "%",
    "eta": "%",
    "R_s_pv": "Ω·cm²",
    "R_sh_pv": "Ω·cm²",
}

IRRADIANCIA_AM15G_MW_CM2: float = 100.0

UNIDADES_AREA_PV: Dict[str, float] = {
    "cm²": 1.0,
    "mm²": 1e-2,
    "m²": 1e4,
}
_ALIASES_AREA_PV: Dict[str, float] = {
    **UNIDADES_AREA_PV,
    "cm2": 1.0,
    "mm2": 1e-2,
    "m2": 1e4,
}

UNIDADES_IRRADIANCIA_PV: Dict[str, float] = {
    "mW/cm²": 1.0,
    "W/m²": 0.1,
    "W/cm²": 1e3,
}
_ALIASES_IRRADIANCIA_PV: Dict[str, float] = {
    **UNIDADES_IRRADIANCIA_PV,
    "mW/cm2": 1.0,
    "W/m2": 0.1,
    "W/cm2": 1e3,
}

UNIDADES_J_PV: Dict[str, float] = {
    "mA/cm²": 1.0,
    "A/cm²": 1e3,
    "µA/cm²": 1e-3,
    "A/m²": 0.1,
}
_ALIASES_J_PV: Dict[str, float] = {
    **UNIDADES_J_PV,
    "mA/cm2": 1.0,
    "A/cm2": 1e3,
    "uA/cm2": 1e-3,
    "uA/cm²": 1e-3,
    "μA/cm²": 1e-3,
    "μA/cm2": 1e-3,
    "A/m2": 0.1,
}

_ALIASES_IV_LONGOS: Dict[str, Tuple[str, ...]] = {
    "time": ("Time Stamp (sec)", "Time Stamp", "Time", "Tempo", "Timestamp", "Elapsed", "Time (s)", "Tempo (s)"),
    "voltage": (
        "Source Voltage",
        "Voltage",
        "Potential",
        "Potencial",
        "Tensão",
        "Tensao",
        "WE(1).Potential",
        "Ewe",
        "Volt",
        "Bias",
        "V (V)",
        "V (mV)",
        "E (V)",
        "E (mV)",
    ),
    "current": (
        "Measure Current",
        "Current",
        "Corrente",
        "WE(1).Current",
        "Curr",
        "Corr",
        "I (A)",
        "I (mA)",
        "I (µA)",
        "I (uA)",
        "I (nA)",
        "I (pA)",
        "J (mA/cm²)",
        "J (mA/cm2)",
        "Current Density",
        "Current Density (mA/cm²)",
        "Current Density (mA/cm2)",
        "Densidade de Corrente",
    ),
}

_TOKENS_EXATOS_TENSAO = {
    "v",
    "e",
    "ewe",
    "vdc",
    "vbias",
    "vd",
    "vds",
    "vg",
    "u",
    "tensao",
    "potential",
    "potencial",
    "voltage",
    "volt",
    "bias",
}
_TOKENS_EXATOS_CORRENTE = {
    "i",
    "im",
    "id",
    "ids",
    "idc",
    "imeas",
    "curr",
    "corr",
    "current",
    "corrente",
    "j",
    "jd",
    "jdc",
    "jmeas",
    "currentdensity",
    "densidadecorrente",
    "densidadedecorrente",
}
_TOKENS_EXATOS_TEMPO = {"t", "time", "tempo", "sec", "timestamp"}

_RE_SECAO_UNIDADE = re.compile(r"(?:\(([^)]+)\)|\[([^\]]+)\]|/\s*([a-zA-Zµμ]+)\s*$)")
_MARCADORES_SERIE = ("o", "s", "^", "D", "v", "P", "X", "<", ">")


@dataclass
class CurvaIVCarregada:
    """Representação normalizada em SI (V, A) de uma curva elétrica I×V DC."""

    nome_arquivo: str
    df: pd.DataFrame
    df_bruto: pd.DataFrame
    colunas_numericas: List[str]
    col_v_origem: str
    col_i_origem: str
    col_t_origem: Optional[str]
    fator_v_origem: float
    fator_i_origem: float
    origem_parser: str
    meta_leitura: ResultadoLeituraTabela
    metadados: MetadadosArquivo
    avisos: List[str] = field(default_factory=list)
    entrada_eh_densidade_j: bool = False
    unidade_j_origem: Optional[str] = None


def integrar_trapezio(y: np.ndarray, x: np.ndarray) -> float:
    """Compatível tanto com NumPy 2.x (`np.trapezoid`) quanto com NumPy 1.x (`np.trapz`)."""
    func = getattr(np, "trapezoid", None)
    if func is not None:
        return float(func(y, x))
    return float(np.trapz(y, x))


def _remover_acentos(texto: str) -> str:
    norm = unicodedata.normalize("NFKD", str(texto))
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def _token_base_coluna(nome: str) -> str:
    sem_unidade = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", str(nome))
    sem_unidade = sem_unidade.split("/", 1)[0]
    sem_acento = _remover_acentos(sem_unidade).casefold()
    return re.sub(r"[^a-z0-9]+", "", sem_acento)


def mapear_colunas_iv(colunas: Sequence[str]) -> Dict[str, Optional[str]]:
    """
    Mapeia colunas reais para `time`, `voltage` e `current` evitando falsos
    positivos com aliases curtos (ex.: `'Im'` nunca casa por substring em `'Time'`).
    """
    cols_str = [str(c) for c in colunas]
    mapa = mapear_colunas_por_alias(cols_str, _ALIASES_IV_LONGOS)
    usadas = {v for v in mapa.values() if v is not None}

    pares_tokens = (
        ("voltage", _TOKENS_EXATOS_TENSAO),
        ("current", _TOKENS_EXATOS_CORRENTE),
        ("time", _TOKENS_EXATOS_TEMPO),
    )
    for papel, conjunto in pares_tokens:
        if mapa.get(papel) is not None:
            continue
        for col in cols_str:
            if col in usadas:
                continue
            tok = _token_base_coluna(col)
            if tok in conjunto:
                mapa[papel] = col
                usadas.add(col)
                break

    # Compatibilidade segura com LabWorks (`Source` -> tensão, `Measure` -> corrente)
    if mapa.get("voltage") is None:
        for col in cols_str:
            if col not in usadas and _token_base_coluna(col) == "source":
                mapa["voltage"] = col
                usadas.add(col)
                break
    if mapa.get("current") is None:
        for col in cols_str:
            if col not in usadas and _token_base_coluna(col) == "measure":
                mapa["current"] = col
                usadas.add(col)
                break

    return mapa


def detectar_coluna_densidade_j(nome_coluna: str) -> Tuple[bool, Optional[str]]:
    """
    Detecta se o cabeçalho representa densidade de corrente (`J`, `mA/cm²`, `A/cm²`, etc.)
    e devolve `(eh_densidade_j, unidade_normalizada)`.
    """
    txt = str(nome_coluna or "").strip()
    regras_j = (
        (r"(?:[µuμ]a\s*/\s*cm(?:\^?2|²)|[µuμ]a\s*cm\s*-2)", "µA/cm²"),
        (r"(?:ma\s*/\s*cm(?:\^?2|²)|ma\s*cm\s*-2)", "mA/cm²"),
        (r"(?:(?<![a-zA-Z])a\s*/\s*cm(?:\^?2|²)|(?<![a-zA-Z])a\s*cm\s*-2)", "A/cm²"),
        (r"(?:(?<![a-zA-Z])a\s*/\s*m(?:\^?2|²)|(?<![a-zA-Z])a\s*m\s*-2)", "A/m²"),
    )
    for regex, rotulo in regras_j:
        if re.search(regex, txt, flags=re.IGNORECASE):
            return True, rotulo
    tok = _token_base_coluna(txt)
    if tok in {"j", "jd", "jdc", "jmeas", "currentdensity", "densidadecorrente", "densidadedecorrente"}:
        return True, None
    return False, None


def detectar_fator_unidade_cabecalho(nome_coluna: str, grandeza: str) -> Tuple[float, str]:
    """
    Detecta unidade explícita no cabeçalho (`(...)`, `[...]` ou `/unid`) e devolve
    `(fator_para_SI, rotulo_unidade)`. Não dispara falsos positivos em nomes sem unidade.
    """
    if grandeza == "current":
        eh_j, unid_j = detectar_coluna_densidade_j(nome_coluna)
        if eh_j and unid_j is not None:
            return 1.0, unid_j

    candidatos: List[str] = []
    for m in _RE_SECAO_UNIDADE.finditer(str(nome_coluna or "")):
        trecho = next((g for g in m.groups() if g), "")
        if trecho.strip():
            candidatos.append(trecho.strip())

    if grandeza == "voltage":
        regras = (
            (r"(?<![a-zA-Z])[µuμ]v(?![a-zA-Z])", 1e-6, "µV"),
            (r"(?<![a-zA-Z])mv(?![a-zA-Z])", 1e-3, "mV"),
            (r"(?<![a-zA-Z])v(?![a-zA-Z])", 1.0, "V"),
        )
        padrao = (1.0, "V")
    elif grandeza == "current":
        regras = (
            (r"(?<![a-zA-Z])pa(?![a-zA-Z])", 1e-12, "pA"),
            (r"(?<![a-zA-Z])na(?![a-zA-Z])", 1e-9, "nA"),
            (r"(?<![a-zA-Z])[µuμ]a(?![a-zA-Z])", 1e-6, "µA"),
            (r"(?<![a-zA-Z])ma(?![a-zA-Z])", 1e-3, "mA"),
            (r"(?<![a-zA-Z])a(?![a-zA-Z])", 1.0, "A"),
        )
        padrao = (1.0, "A")
    else:
        return 1.0, ""

    for trecho in candidatos:
        for regex, fator, rotulo in regras:
            if re.search(regex, trecho, flags=re.IGNORECASE):
                return fator, rotulo
    return padrao


def classificar_varredura_iv(v: np.ndarray, *, tol_dv: float = 1e-12) -> Dict[str, Any]:
    """
    Classifica cada ponto da varredura em Ida (`+1`, ΔV > 0) ou Volta (`-1`, ΔV < 0),
    herdando a direção em platôs de tensão repetida (e o 1º ponto herdando do 2º).
    """
    v_arr = np.asarray(v, dtype=float)
    if v_arr.ndim != 1 or len(v_arr) < 2:
        raise ValueError("São necessários ao menos 2 pontos de tensão para classificar a varredura.")

    dv = np.diff(v_arr, prepend=v_arr[0])
    if len(dv) > 1 and abs(dv[0]) <= tol_dv:
        dv[0] = dv[1]

    dirs = np.where(dv > tol_dv, 1, np.where(dv < -tol_dv, -1, 0))
    primeiro_nao_nulo = next((int(d) for d in dirs if d != 0), 1)
    ultimo_sinal = primeiro_nao_nulo
    for idx in range(len(dirs)):
        if dirs[idx] == 0:
            dirs[idx] = ultimo_sinal
        else:
            ultimo_sinal = int(dirs[idx])

    inversoes = np.where(dirs[1:] != dirs[:-1])[0] + 1
    tem_ida = bool(np.any(dirs > 0))
    tem_volta = bool(np.any(dirs < 0))
    return {
        "sweep_sign": dirs.astype(int),
        "sweep_branch": np.where(dirs >= 0, "Ida (ΔV > 0)", "Volta (ΔV < 0)"),
        "tem_ida": tem_ida,
        "tem_volta": tem_volta,
        "tem_histerese": bool(tem_ida and tem_volta),
        "indices_inversao": [int(i) for i in inversoes],
        "n_inversoes": int(len(inversoes)),
    }


def detectar_saturacao_iv(
    v: np.ndarray,
    i: np.ndarray,
    *,
    min_pontos_plato: int = 3,
    tol_rel_corrente: float = 1e-4,
    tol_dv: float = 1e-9,
) -> Dict[str, Any]:
    """
    Detecta platôs de saturação/compliance de corrente (agnóstico a modelo de SMU)
    onde a tensão varia (`|ΔV| > tol_dv`) mas `|I|` permanece travado próximo ao máximo.
    """
    v_arr = np.asarray(v, dtype=float)
    i_arr = np.asarray(i, dtype=float)
    mask_fin = np.isfinite(v_arr) & np.isfinite(i_arr)
    mask_sat = np.zeros(len(i_arr), dtype=bool)
    if int(np.sum(mask_fin)) < int(min_pontos_plato):
        return {
            "saturacao_detectada": False,
            "n_pontos_saturados": 0,
            "corrente_saturacao_a": float("nan"),
            "mask_saturado": mask_sat,
        }

    abs_i = np.abs(i_arr)
    i_max_abs = float(np.nanmax(abs_i[mask_fin]))
    if not np.isfinite(i_max_abs) or i_max_abs <= 1e-12:
        return {
            "saturacao_detectada": False,
            "n_pontos_saturados": 0,
            "corrente_saturacao_a": float("nan"),
            "mask_saturado": mask_sat,
        }

    piso_topo = 0.999 * i_max_abs
    tol_abs = max(1e-15, float(tol_rel_corrente) * i_max_abs)
    n = len(i_arr)
    idx = 0
    while idx < n:
        if not (mask_fin[idx] and abs_i[idx] >= piso_topo):
            idx += 1
            continue
        fim = idx
        dv_acum = 0.0
        while fim + 1 < n and mask_fin[fim + 1] and abs_i[fim + 1] >= piso_topo:
            if abs(i_arr[fim + 1] - i_arr[idx]) <= tol_abs:
                dv_acum = max(dv_acum, abs(float(v_arr[fim + 1] - v_arr[idx])))
                fim += 1
            else:
                break
        comp = fim - idx + 1
        if comp >= int(min_pontos_plato) and dv_acum > float(tol_dv):
            mask_sat[idx : fim + 1] = True
        idx = fim + 1

    n_sat = int(np.sum(mask_sat))
    return {
        "saturacao_detectada": bool(n_sat > 0),
        "n_pontos_saturados": n_sat,
        "corrente_saturacao_a": i_max_abs if n_sat > 0 else float("nan"),
        "mask_saturado": mask_sat,
    }


def construir_dataframe_iv(
    df_bruto: pd.DataFrame,
    col_v: str,
    col_i: str,
    *,
    col_t: Optional[str] = None,
    fator_v: float = 1.0,
    fator_i: float = 1.0,
    df_bruto_raw: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Normaliza um DataFrame tabular para o esquema canônico I×V em unidades SI (V, A)."""
    if col_v not in df_bruto.columns or col_i not in df_bruto.columns:
        cols = ", ".join(map(str, df_bruto.columns))
        raise ValueError(f"Colunas selecionadas ({col_v}, {col_i}) ausentes. Disponíveis: {cols}.")
    if col_v == col_i:
        raise ValueError("As colunas de Tensão e Corrente não podem ser a mesma.")

    v_num = pd.to_numeric(df_bruto[col_v], errors="coerce").to_numpy(dtype=float) * float(fator_v)
    i_num = pd.to_numeric(df_bruto[col_i], errors="coerce").to_numpy(dtype=float) * float(fator_i)
    if col_t and col_t in df_bruto.columns:
        t_num = pd.to_numeric(df_bruto[col_t], errors="coerce").to_numpy(dtype=float)
        mask_t = np.isfinite(t_num)
        t_limpo = np.where(mask_t, t_num, np.arange(len(df_bruto), dtype=float))
    else:
        t_limpo = np.arange(len(df_bruto), dtype=float)

    v_fin = np.isfinite(v_num)
    i_fin = np.isfinite(i_num)
    mask_valido = v_fin & i_fin
    n_nao_finitos_descartados = int(len(df_bruto) - int(mask_valido.sum()))
    if int(mask_valido.sum()) < 2:
        raise ValueError("Menos de 2 pares válidos (Tensão, Corrente) encontrados após limpeza.")

    n_oflo_corrente = 0
    if df_bruto_raw is not None and col_i in df_bruto_raw.columns:
        n_oflo_corrente = int(sum(1 for val in df_bruto_raw[col_i] if _eh_token_overflow(val)))
    elif col_i in df_bruto.columns:
        n_oflo_corrente = int(sum(1 for val in df_bruto[col_i] if _eh_token_overflow(val)))

    tensoes_oflo = [float(val) for val in _normalizar_zeros_assinados(v_num[v_fin & (~i_fin)][:20])]

    ordem = np.arange(len(df_bruto), dtype=int)[mask_valido]
    v_ok = _normalizar_zeros_assinados(v_num[mask_valido])
    i_ok = _normalizar_zeros_assinados(i_num[mask_valido])
    t_ok = _normalizar_zeros_assinados(t_limpo[mask_valido])

    varredura = classificar_varredura_iv(v_ok)
    sat = detectar_saturacao_iv(v_ok, i_ok)
    out = pd.DataFrame(
        {
            "Order": ordem,
            "Time": t_ok,
            "Voltage": v_ok,
            "Current": i_ok,
            "Sweep_Sign": varredura["sweep_sign"],
            "Sweep_Branch": varredura["sweep_branch"],
        }
    )
    out.attrs["tem_histerese"] = varredura["tem_histerese"]
    out.attrs["n_inversoes"] = varredura["n_inversoes"]
    out.attrs["n_nao_finitos_descartados"] = n_nao_finitos_descartados
    out.attrs["n_oflo_corrente"] = n_oflo_corrente
    out.attrs["tensoes_oflo"] = tensoes_oflo
    out.attrs["saturacao_detectada"] = sat["saturacao_detectada"]
    out.attrs["n_pontos_saturados"] = sat["n_pontos_saturados"]
    out.attrs["corrente_saturacao_a"] = sat["corrente_saturacao_a"]
    return out


def _tentar_ler_labworks_iv(
    conteudo_bytes: bytes,
    nome_arquivo: str = "dados.csv",
    opcoes: Optional[OpcoesParser] = None,
) -> Optional[Tuple[TabelaCarregada, Dict[str, str], List[str]]]:
    """
    Leitor dedicado e seguro para arquivos `LabWorks Log Data File` (`[Header]`, `[Data]`,
    `Time Stamp (sec),Source,Measure`), ignorando metadados e linhas vazias/incompletas.
    Retorna `None` imediatamente se o arquivo não apresentar assinatura LabWorks.
    """
    opts = opcoes or OpcoesParser()
    texto, enc_usado = decodificar_bytes_seguro(conteudo_bytes, opts.encoding)
    linhas = texto.splitlines()
    if opts.skip_extra > 0 and opts.skip_extra < len(linhas):
        linhas = linhas[opts.skip_extra:]

    if len(linhas) < 4:
        return None

    topo = [ln.strip().lower() for ln in linhas[:80]]
    tem_assinatura = any("labworks log data file" in s for s in topo)
    idx_header = next((i for i, s in enumerate(topo) if s == "[header]"), None)
    idx_data = next((i for i, ln in enumerate(linhas) if ln.strip().lower() in ("[data]", "[dados]")), None)

    if idx_data is None:
        return None
    if not tem_assinatura and idx_header is None:
        return None

    # Extrair pares chave/valor de [Header]
    meta_hdr: Dict[str, str] = {}
    ini_hdr = (idx_header + 1) if idx_header is not None else 0
    for ln in linhas[ini_hdr:idx_data]:
        s = ln.strip()
        if not s:
            continue
        for sep_kv in ("=", ":", ","):
            if sep_kv in s:
                k, v = s.split(sep_kv, 1)
                if k.strip():
                    meta_hdr[k.strip().lower()] = v.strip()
                break

    # Localizar linha de cabeçalho imediatamente após [Data]
    idx_cols: Optional[int] = None
    for idx in range(idx_data + 1, len(linhas)):
        if linhas[idx].strip():
            idx_cols = idx
            break
    if idx_cols is None:
        return None

    linha_hdr = linhas[idx_cols]
    if opts.sep != "auto":
        sep_lw = opts.sep
    elif linha_hdr.count("\t") >= 2:
        sep_lw = "\t"
    elif linha_hdr.count(";") > linha_hdr.count(",") and linha_hdr.count(";") >= 1:
        sep_lw = ";"
    else:
        sep_lw = ","

    cols_hdr_raw = _split_linha_candidato(linha_hdr, sep_lw)
    if cols_hdr_raw and cols_hdr_raw[-1] == "":
        cols_hdr_raw = cols_hdr_raw[:-1]
    if len(cols_hdr_raw) < 2:
        return None

    cols_hdr: List[str] = []
    vistas: Dict[str, int] = {}
    for pos, nome_c in enumerate(cols_hdr_raw):
        base = nome_c.strip() or f"Col_{pos + 1}"
        cont = vistas.get(base, 0) + 1
        vistas[base] = cont
        cols_hdr.append(base if cont == 1 else f"{base}_{cont}")

    n_cols = len(cols_hdr)
    linhas_candidatas: List[List[str]] = []
    n_incompletas = 0

    for ln in linhas[idx_cols + 1:]:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("[") and s.endswith("]"):
            break
        toks = _split_linha_candidato(s, sep_lw)
        if len(toks) > n_cols and toks[-1] == "":
            toks = toks[:-1]
        if len(toks) < n_cols or any(t.strip() == "" for t in toks[:n_cols]):
            n_incompletas += 1
            continue
        linhas_candidatas.append(toks[:n_cols])

    if len(linhas_candidatas) < 2:
        return None

    if opts.decimal != "auto":
        dec_lw = opts.decimal
    else:
        amostra_txt = " ".join(" ".join(r) for r in linhas_candidatas[:20])
        dec_lw = "," if (sep_lw != "," and "," in amostra_txt and "." not in amostra_txt) else "."

    linhas_validas: List[List[str]] = []
    for toks in linhas_candidatas:
        n_fin = sum(1 for t in toks if np.isfinite(converter_token_float(t, dec_lw)))
        if n_fin < 2:
            n_incompletas += 1
            continue
        linhas_validas.append(toks)

    if len(linhas_validas) < 2:
        return None

    df_bruto = pd.DataFrame(linhas_validas, columns=cols_hdr)
    df_num, cols_num = _normalizar_colunas_numericas(df_bruto, dec_lw)
    df_num = df_num.dropna(how="all").reset_index(drop=True)
    if len(df_num) < 2 or len(cols_num) < 2:
        return None

    meta_lw = ResultadoLeituraTabela(
        df=df_bruto.head(30),
        encoding_usado=enc_usado,
        sep_usado=sep_lw,
        decimal_usado=dec_lw,
        linha_inicio_dados=idx_cols + 1,
        tem_cabecalho=True,
        linhas_brutas_topo=linhas[:15],
    )
    tab = TabelaCarregada(
        nome_arquivo=str(nome_arquivo),
        df=df_num,
        df_bruto=df_bruto,
        colunas_numericas=cols_num,
        meta_leitura=meta_lw,
    )
    avisos_lw: List[str] = []
    if n_incompletas > 0:
        avisos_lw.append(
            f"{n_incompletas} linha(s) incompleta(s) ou truncada(s) foram ignoradas com segurança no bloco [Data] LabWorks."
        )
    return tab, meta_hdr, avisos_lw


def ler_arquivo_iv_universal(
    conteudo_bytes: bytes,
    nome_arquivo: str = "dados.csv",
    *,
    opcoes: Optional[OpcoesParser] = None,
    col_v: Optional[str] = None,
    col_i: Optional[str] = None,
    col_t: Optional[str] = None,
    fator_v_override: Optional[float] = None,
    fator_i_override: Optional[float] = None,
    converter_unidades_cabecalho: bool = True,
) -> CurvaIVCarregada:
    """
    Lê curvas I×V de qualquer equipamento/planilha (arquivos com ou sem extensão:
    `LabWorks Log Data File`, `.csv`, `.txt`, `.tsv`, `.dat`, `.xlsx`) com fallback integral para
    `extrair_keithley_iv` em arquivos legados.
    """
    _, ext = _extrair_stem_e_extensao(nome_arquivo)
    avisos: List[str] = []
    meta_nome = extrair_metadados_nome(nome_arquivo)

    tab: Optional[TabelaCarregada] = None
    erro_flex: Optional[Exception] = None
    origem_parser_pref: Optional[str] = None
    meta_labworks: Dict[str, str] = {}

    if ext not in ("xlsx", "xls"):
        res_lw = _tentar_ler_labworks_iv(conteudo_bytes, nome_arquivo, opcoes=opcoes)
        if res_lw is not None:
            tab, meta_labworks, avisos_lw = res_lw
            avisos.extend(avisos_lw)
            origem_parser_pref = "labworks"

    if tab is None:
        try:
            tab = ler_tabela_flexivel(
                conteudo_bytes,
                nome_arquivo=nome_arquivo,
                opcoes=opcoes,
                converter_numericas=True,
                min_linhas=2,
                min_colunas_numericas=2,
            )
        except Exception as exc:  # noqa: BLE001
            erro_flex = exc
            if ext in ("xlsx", "xls"):
                raise
            misto = _tentar_leitura_mista(conteudo_bytes, opcoes)
            if misto is not None:
                df_m, meta_m = misto
                df_n, cols_n = _normalizar_colunas_numericas(df_m, meta_m.decimal_usado)
                df_n = df_n.dropna(how="all").reset_index(drop=True)
                if len(df_n) >= 2 and len(cols_n) >= 2:
                    tab = TabelaCarregada(
                        nome_arquivo=str(nome_arquivo),
                        df=df_n,
                        df_bruto=df_m,
                        colunas_numericas=cols_n,
                        meta_leitura=meta_m,
                    )

    if tab is not None:
        cols_num = list(tab.colunas_numericas)
        mapa = mapear_colunas_iv(cols_num)

        if origem_parser_pref == "labworks" and meta_labworks:
            src_fn = meta_labworks.get("source function", "").lower()
            meas_fn = meta_labworks.get("measure function", "").lower()
            if "current" in src_fn and "volt" in meas_fn:
                col_src = next((c for c in cols_num if _token_base_coluna(c) == "source"), None)
                col_meas = next((c for c in cols_num if _token_base_coluna(c) == "measure"), None)
                if col_src and col_meas:
                    mapa["voltage"] = col_meas
                    mapa["current"] = col_src

        col_v_esc = col_v if (col_v and col_v in tab.df.columns) else mapa.get("voltage")
        col_i_esc = col_i if (col_i and col_i in tab.df.columns) else mapa.get("current")
        col_t_esc = col_t if (col_t and col_t in tab.df.columns) else mapa.get("time")

        if col_v_esc is None or col_i_esc is None:
            if len(cols_num) >= 3:
                col_t_esc = col_t_esc or cols_num[0]
                col_v_esc = col_v_esc or cols_num[1]
                col_i_esc = col_i_esc or cols_num[2]
            elif len(cols_num) == 2:
                col_v_esc = col_v_esc or cols_num[0]
                col_i_esc = col_i_esc or cols_num[1]

        if col_v_esc is not None and col_i_esc is not None and col_v_esc != col_i_esc:
            if fator_v_override is not None:
                fv = float(fator_v_override)
            elif converter_unidades_cabecalho:
                fv, _ = detectar_fator_unidade_cabecalho(col_v_esc, "voltage")
            else:
                fv = 1.0

            if fator_i_override is not None:
                fi = float(fator_i_override)
                eh_j_det, unid_j_det = False, None
            elif converter_unidades_cabecalho:
                eh_j_det, unid_j_det = detectar_coluna_densidade_j(col_i_esc)
                if eh_j_det:
                    fi = 1.0
                else:
                    fi, _ = detectar_fator_unidade_cabecalho(col_i_esc, "current")
            else:
                fi = 1.0
                eh_j_det, unid_j_det = detectar_coluna_densidade_j(col_i_esc)

            try:
                df_iv = construir_dataframe_iv(
                    tab.df,
                    col_v_esc,
                    col_i_esc,
                    col_t=col_t_esc,
                    fator_v=fv,
                    fator_i=fi,
                    df_bruto_raw=tab.df_bruto,
                )
                n_nf_iv = int(df_iv.attrs.get("n_nao_finitos_descartados", 0))
                n_oflo_iv = int(df_iv.attrs.get("n_oflo_corrente", 0))
                if n_oflo_iv > 0:
                    avisos.append(
                        f"{nome_arquivo}: {n_oflo_iv} leitura(s) de sobrecarga (OFLO/OVLD) ignorada(s) "
                        "preservando os pontos válidos antes e após a ocorrência."
                    )
                elif n_nf_iv > 0:
                    avisos.append(
                        f"{nome_arquivo}: {n_nf_iv} ponto(s) não finito(s) (NaN/inf) ignorado(s) preservando "
                        "os demais pontos válidos."
                    )
                if df_iv.attrs.get("saturacao_detectada"):
                    i_sat = float(df_iv.attrs.get("corrente_saturacao_a", float("nan")))
                    n_sat = int(df_iv.attrs.get("n_pontos_saturados", 0))
                    avisos.append(
                        f"{nome_arquivo}: possível patamar de saturação/compliance detectado "
                        f"({n_sat} pontos próximos a |I| = {i_sat:.3e} A)."
                    )
                return CurvaIVCarregada(
                    nome_arquivo=str(nome_arquivo),
                    df=df_iv,
                    df_bruto=tab.df,
                    colunas_numericas=cols_num,
                    col_v_origem=str(col_v_esc),
                    col_i_origem=str(col_i_esc),
                    col_t_origem=str(col_t_esc) if col_t_esc else None,
                    fator_v_origem=fv,
                    fator_i_origem=fi,
                    origem_parser=origem_parser_pref or ("universal" if ext not in ("xlsx", "xls") else "excel"),
                    meta_leitura=tab.meta_leitura,
                    metadados=meta_nome,
                    avisos=avisos,
                    entrada_eh_densidade_j=bool(eh_j_det),
                    unidade_j_origem=unid_j_det or ("mA/cm²" if eh_j_det else None),
                )
            except ValueError as exc_iv:
                erro_flex = exc_iv
                if ext in ("xlsx", "xls"):
                    raise

    # Fallback integral para o extrator histórico Keithley em arquivos texto/.dat/.csv
    try:
        df_k, meta_k = extrair_keithley_iv(conteudo_bytes, opcoes=opcoes)
    except Exception as exc_k:
        if erro_flex is not None:
            raise ValueError(f"{erro_flex} (fallback Keithley: {exc_k})") from exc_k
        raise

    fv_fb = float(fator_v_override) if fator_v_override is not None else 1.0
    fi_fb = float(fator_i_override) if fator_i_override is not None else 1.0
    if fv_fb != 1.0 or fi_fb != 1.0:
        attrs_orig = dict(df_k.attrs)
        df_k = df_k.copy()
        df_k["Voltage"] = _normalizar_zeros_assinados(df_k["Voltage"].to_numpy(dtype=float) * fv_fb)
        df_k["Current"] = _normalizar_zeros_assinados(df_k["Current"].to_numpy(dtype=float) * fi_fb)
        varr = classificar_varredura_iv(df_k["Voltage"].to_numpy(dtype=float))
        df_k["Sweep_Sign"] = varr["sweep_sign"]
        df_k["Sweep_Branch"] = varr["sweep_branch"]
        df_k.attrs.update(attrs_orig)
        df_k.attrs["tem_histerese"] = varr["tem_histerese"]

    sat_fb = detectar_saturacao_iv(
        df_k["Voltage"].to_numpy(dtype=float),
        df_k["Current"].to_numpy(dtype=float),
    )
    df_k.attrs["saturacao_detectada"] = sat_fb["saturacao_detectada"]
    df_k.attrs["n_pontos_saturados"] = sat_fb["n_pontos_saturados"]
    df_k.attrs["corrente_saturacao_a"] = sat_fb["corrente_saturacao_a"]
    n_nf_fb = int(df_k.attrs.get("n_nao_finitos_descartados", 0))
    n_oflo_fb = int(df_k.attrs.get("n_oflo_corrente", 0))
    if n_oflo_fb > 0:
        avisos.append(
            f"{nome_arquivo}: {n_oflo_fb} leitura(s) de sobrecarga (OFLO/OVLD) ignorada(s) "
            "preservando os pontos válidos antes e após a ocorrência."
        )
    elif n_nf_fb > 0:
        avisos.append(
            f"{nome_arquivo}: {n_nf_fb} ponto(s) não finito(s) (NaN/inf) ignorado(s) preservando "
            "os demais pontos válidos."
        )
    if sat_fb["saturacao_detectada"]:
        avisos.append(
            f"{nome_arquivo}: possível patamar de saturação/compliance detectado "
            f"({sat_fb['n_pontos_saturados']} pontos próximos a |I| = {sat_fb['corrente_saturacao_a']:.3e} A)."
        )

    return CurvaIVCarregada(
        nome_arquivo=str(nome_arquivo),
        df=df_k,
        df_bruto=df_k[["Time", "Voltage", "Current"]].copy(),
        colunas_numericas=["Time", "Voltage", "Current"],
        col_v_origem="Voltage",
        col_i_origem="Current",
        col_t_origem="Time",
        fator_v_origem=fv_fb,
        fator_i_origem=fi_fb,
        origem_parser="keithley_fallback",
        meta_leitura=meta_k,
        metadados=meta_nome,
        avisos=avisos,
    )


def calcular_densidade_corrente(
    corrente_a: np.ndarray,
    area_cm2: float,
    *,
    unidade_corrente: str = "mA",
) -> np.ndarray:
    """Converte corrente `I` (A) em densidade de corrente `J` na unidade `<unid>/cm²`."""
    area = float(area_cm2)
    if not np.isfinite(area) or area <= 0.0:
        raise ValueError("A área ativa deve ser um número positivo e finito (em cm²).")
    if unidade_corrente not in UNIDADES_CORRENTE:
        raise ValueError(f"Unidade de corrente desconhecida: '{unidade_corrente}'.")
    fator = UNIDADES_CORRENTE[unidade_corrente]
    return (np.asarray(corrente_a, dtype=float) / area) * fator


def converter_eixo_y(
    corrente_a: np.ndarray,
    *,
    unidade_corrente: str = "µA",
    area_cm2: Optional[float] = None,
) -> Tuple[np.ndarray, str]:
    """Devolve `(y_plot, unidade_y)` em corrente (`I`) ou densidade (`J`, se `area_cm2` informada)."""
    if unidade_corrente not in UNIDADES_CORRENTE:
        raise ValueError(f"Unidade de corrente desconhecida: '{unidade_corrente}'.")
    if area_cm2 is not None:
        y = calcular_densidade_corrente(corrente_a, area_cm2, unidade_corrente=unidade_corrente)
        return y, f"{unidade_corrente}/cm²"
    return np.asarray(corrente_a, dtype=float) * UNIDADES_CORRENTE[unidade_corrente], unidade_corrente


def interpolar_ramo_iv(
    amostras: Sequence[Mapping[str, Any]],
    v_grid: np.ndarray,
    v_min: float,
    v_max: float,
    sinal_ramo: Optional[int] = None,
) -> Optional[np.ndarray]:
    """
    Interpola as amostras ativas sobre `v_grid`.
      - `sinal_ramo=None`: agrupa todos os pontos (média Ida + Volta por tensão)
      - `sinal_ramo=+1`: apenas Ida (`Sweep_Sign > 0`)
      - `sinal_ramo=-1`: apenas Volta (`Sweep_Sign < 0`)
    """
    curvas: List[np.ndarray] = []
    for item in amostras:
        df_a = item["df"]
        v_raw = pd.to_numeric(df_a["Voltage"], errors="coerce").to_numpy(dtype=float)
        i_raw = pd.to_numeric(df_a["Current"], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(v_raw) & np.isfinite(i_raw) & (v_raw >= v_min) & (v_raw <= v_max)
        if sinal_ramo is not None:
            mask = mask & (df_a["Sweep_Sign"].to_numpy() == sinal_ramo)
        df_sub = df_a.loc[mask, ["Voltage", "Current"]].copy()
        if len(df_sub) < 2:
            continue

        v_r = np.round(df_sub["Voltage"].to_numpy(dtype=float), 6)
        v_r = _normalizar_zeros_assinados(v_r)
        df_sub["V_round"] = v_r
        df_grp = df_sub.groupby("V_round", as_index=False)["Current"].mean().sort_values("V_round")
        if len(df_grp) >= 2:
            v_vals = df_grp["V_round"].to_numpy(dtype=float)
            i_vals = df_grp["Current"].to_numpy(dtype=float)
            curvas.append(np.interp(v_grid, v_vals, i_vals))

    if not curvas:
        return None
    return np.array(curvas, dtype=float)


def ajustar_regime_ohmico(
    v: np.ndarray,
    i: np.ndarray,
    *,
    fator_geom: Optional[float] = 5.1,
    espessura_cm: Optional[float] = None,
    area_cm2: Optional[float] = None,
    v_min: Optional[float] = None,
    v_max: Optional[float] = None,
) -> Dict[str, float]:
    """
    Ajuste linear `I = G·V + b` no regime ôhmico com extração de `R`, `G`, `R²`,
    `RMSE` e (quando geometria é fornecida) condutividade `σ` e resistividade `ρ`.
    """
    v_arr = np.asarray(v, dtype=float)
    i_arr = np.asarray(i, dtype=float)
    mask = np.isfinite(v_arr) & np.isfinite(i_arr)
    if v_min is not None:
        mask = mask & (v_arr >= float(v_min))
    if v_max is not None:
        mask = mask & (v_arr <= float(v_max))

    v_ok = v_arr[mask]
    i_ok = i_arr[mask]
    if len(v_ok) < 2 or float(np.ptp(v_ok)) <= 1e-15:
        raise ValueError("São necessários pelo menos 2 pontos com ΔV > 0 para o ajuste ôhmico.")

    slope, intercept = np.polyfit(v_ok, i_ok, 1)
    i_fit = intercept + slope * v_ok
    residuo = i_ok - i_fit
    ss_res = float(np.sum(residuo ** 2))
    ss_tot = float(np.sum((i_ok - np.mean(i_ok)) ** 2))
    if ss_tot > 0.0:
        r2 = 1.0 - (ss_res / ss_tot)
    else:
        r2 = 1.0 if ss_res <= 1e-30 else 0.0
    rmse_a = float(np.sqrt(np.mean(residuo ** 2)))

    r_ohms = (1.0 / float(slope)) if (np.isfinite(slope) and abs(float(slope)) > 1e-30) else float("nan")

    k_eff = float("nan")
    sigma_sm = float("nan")
    sigma_s_cm = float("nan")
    rho_ohm_m = float("nan")
    rho_ohm_cm = float("nan")

    if espessura_cm is not None and area_cm2 is not None:
        if espessura_cm > 0 and area_cm2 > 0:
            k_eff = (float(espessura_cm) / float(area_cm2)) * 100.0
            sigma_sm = k_eff * float(slope)
    elif fator_geom is not None and float(fator_geom) > 0:
        k_eff = float(fator_geom)
        sigma_sm = k_eff * float(slope)

    if np.isfinite(sigma_sm):
        sigma_s_cm = sigma_sm / 100.0
        if abs(sigma_sm) > 1e-30:
            rho_ohm_m = 1.0 / sigma_sm
            rho_ohm_cm = rho_ohm_m * 100.0

    return {
        "slope": float(slope),
        "conductance_s": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "rmse_a": rmse_a,
        "r_ohms": float(r_ohms),
        "sigma_sm": float(sigma_sm),
        "sigma_s_cm": float(sigma_s_cm),
        "resistivity_ohm_m": float(rho_ohm_m),
        "resistivity_ohm_cm": float(rho_ohm_cm),
        "fator_geom_efetivo_m_inv": float(k_eff),
        "n_pontos": float(len(v_ok)),
    }


def preparar_dados_semilog(
    v: np.ndarray,
    y: np.ndarray,
    *,
    piso_abs: float = 1e-18,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Prepara `(V, |Y|)` seguro para plotagem em escala logarítmica, descartando zeros
    exatos, valores não finitos e amplitudes `<= piso_abs`.
    """
    v_arr = np.asarray(v, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    finitos = np.isfinite(v_arr) & np.isfinite(y_arr)
    abs_y = np.abs(y_arr)
    validos = finitos & (abs_y > float(piso_abs))
    n_descartados = int(len(v_arr) - int(validos.sum()))
    return v_arr[validos], abs_y[validos], n_descartados


def calcular_razao_retificacao(
    v: np.ndarray,
    i: np.ndarray,
    v0: float,
    *,
    piso_corrente: float = 1e-18,
) -> Dict[str, Any]:
    """
    Calcula a razão de retificação `RR = |I(+V0)| / |I(-V0)|` por interpolação
    sobre os dados ordenados em `V`.
    """
    v0_val = float(v0)
    if not np.isfinite(v0_val) or v0_val <= 0.0:
        raise ValueError("A tensão de referência V0 deve ser positiva (> 0 V).")

    v_arr = np.asarray(v, dtype=float)
    i_arr = np.asarray(i, dtype=float)
    mask = np.isfinite(v_arr) & np.isfinite(i_arr)
    if int(mask.sum()) < 2:
        raise ValueError("São necessários pelo menos 2 pontos válidos para calcular a retificação.")

    v_limpo = _normalizar_zeros_assinados(v_arr[mask])
    i_limpo = _normalizar_zeros_assinados(i_arr[mask])
    df_ord = (
        pd.DataFrame({"V": _normalizar_zeros_assinados(np.round(v_limpo, 6)), "I": i_limpo})
        .groupby("V", as_index=False)["I"]
        .mean()
        .sort_values("V")
    )
    v_u = df_ord["V"].to_numpy(dtype=float)
    i_u = df_ord["I"].to_numpy(dtype=float)

    v_min = float(v_u[0])
    v_max = float(v_u[-1])
    if v_min > -v0_val or v_max < v0_val:
        return {
            "disponivel": False,
            "v0": v0_val,
            "i_pos": float("nan"),
            "i_neg": float("nan"),
            "razao_retificacao": float("nan"),
            "log10_rr": float("nan"),
            "motivo": f"A faixa medida ({v_min:.3g} a {v_max:.3g} V) não cobre ±{v0_val:.3g} V.",
        }

    i_pos = float(np.interp(v0_val, v_u, i_u))
    i_neg = float(np.interp(-v0_val, v_u, i_u))
    if not (np.isfinite(i_pos) and np.isfinite(i_neg)):
        return {
            "disponivel": False,
            "v0": v0_val,
            "i_pos": float("nan"),
            "i_neg": float("nan"),
            "razao_retificacao": float("nan"),
            "log10_rr": float("nan"),
            "motivo": "Valores não finitos em ±V0 impedem o cálculo de retificação.",
        }
    abs_pos = abs(i_pos)
    abs_neg = abs(i_neg)

    if abs_neg <= float(piso_corrente):
        rr = float("inf") if abs_pos > float(piso_corrente) else float("nan")
        log10_rr = float("inf") if np.isinf(rr) else float("nan")
    else:
        rr = abs_pos / abs_neg
        log10_rr = float(np.log10(rr)) if rr > 0 else float("nan")

    return {
        "disponivel": True,
        "v0": v0_val,
        "i_pos": i_pos,
        "i_neg": i_neg,
        "razao_retificacao": float(rr),
        "log10_rr": log10_rr,
        "motivo": "",
    }


def analisar_histerese_iv(
    v_grid: np.ndarray,
    i_ida: np.ndarray,
    i_volta: np.ndarray,
    *,
    area_cm2: Optional[float] = None,
) -> Dict[str, float]:
    """
    Quantifica a histerese elétrica entre os ramos de Ida (`ΔV > 0`) e Volta (`ΔV < 0`)
    sobre uma grade crescente comum `v_grid`.
    """
    v_arr = np.asarray(v_grid, dtype=float)
    ida = np.asarray(i_ida, dtype=float)
    volta = np.asarray(i_volta, dtype=float)
    if len(v_arr) < 2 or len(ida) != len(v_arr) or len(volta) != len(v_arr):
        raise ValueError("Grade de tensão e curvas Ida/Volta devem ter o mesmo tamanho (>= 2 pontos).")

    mask_fin = np.isfinite(v_arr) & np.isfinite(ida) & np.isfinite(volta)
    if int(np.sum(mask_fin)) < 2:
        raise ValueError("São necessários pelo menos 2 pontos finitos para quantificar a histerese.")

    v_f = v_arr[mask_fin]
    ida_f = ida[mask_fin]
    volta_f = volta[mask_fin]
    ordem = np.argsort(v_f)
    v_ord = v_f[ordem]
    diff = ida_f[ordem] - volta_f[ordem]
    diff_abs = np.abs(diff)

    area_abs_w = integrar_trapezio(diff_abs, v_ord)
    area_signed_w = integrar_trapezio(diff, v_ord)
    idx_max = int(np.argmax(diff_abs))
    abertura_max_a = float(diff_abs[idx_max])
    v_abertura = float(v_ord[idx_max])

    pico_i = max(1e-15, float(np.max(np.abs(np.concatenate([ida_f, volta_f])))))
    desvio_pct = float(abertura_max_a / pico_i * 100.0)

    span_v = float(v_ord[-1] - v_ord[0])
    area_envelope = max(1e-15, pico_i * span_v) if span_v > 0 else 1e-15
    hist_norm_pct = float(area_abs_w / area_envelope * 100.0)

    res: Dict[str, float] = {
        "area_histerese_w": float(area_abs_w),
        "area_histerese_signed_w": float(area_signed_w),
        "abertura_max_a": abertura_max_a,
        "v_abertura_max_v": v_abertura,
        "desvio_max_histerese_pct": desvio_pct,
        "histerese_normalizada_pct": hist_norm_pct,
        "area_histerese_w_cm2": float("nan"),
        "abertura_max_a_cm2": float("nan"),
    }
    if area_cm2 is not None and np.isfinite(float(area_cm2)) and float(area_cm2) > 0:
        a = float(area_cm2)
        res["area_histerese_w_cm2"] = float(area_abs_w / a)
        res["abertura_max_a_cm2"] = float(abertura_max_a / a)
    return res


def formatar_resistencia_iv(r_ohms: float, fmt_sel: str, usar_virgula: bool) -> str:
    if not np.isfinite(r_ohms):
        return "R = —"
    if fmt_sel == "Notação Científica (Ω)":
        return f"R = {fmt_cientifico(r_ohms, 2, None, usar_virgula)} Ω"
    if fmt_sel == "kΩ":
        return f"R = {fmt_num(r_ohms / 1e3, 2, usar_virgula)} kΩ"
    if fmt_sel == "MΩ":
        return f"R = {fmt_num(r_ohms / 1e6, 2, usar_virgula)} MΩ"
    if fmt_sel == "GΩ":
        return f"R = {fmt_num(r_ohms / 1e9, 3, usar_virgula)} GΩ"
    return f"R = {fmt_num(r_ohms, 1, usar_virgula)} Ω"


def formatar_condutividade_iv(sigma_sm: float, fmt_sel: str, usar_virgula: bool) -> str:
    if not np.isfinite(sigma_sm):
        return "σ = —"
    if fmt_sel == "Notação Científica × 10⁻⁶ S/m":
        return f"σ = {fmt_cientifico(sigma_sm, 2, -6, usar_virgula)} S/m"
    if fmt_sel == "Notação Científica Automática (S/m)":
        return f"σ = {fmt_cientifico(sigma_sm, 2, None, usar_virgula)} S/m"
    if fmt_sel == "S/cm":
        return f"σ = {fmt_cientifico(sigma_sm / 100.0, 2, None, usar_virgula)} S/cm"
    if fmt_sel == "µS/m":
        return f"σ = {fmt_num(sigma_sm * 1e6, 2, usar_virgula)} µS/m"
    if fmt_sel == "mS/m":
        return f"σ = {fmt_num(sigma_sm * 1e3, 3, usar_virgula)} mS/m"
    return f"σ = {sigma_sm:.3e} S/m"


def _plotar_serie(
    ax: plt.Axes,
    x_plot: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    n_amostras: int,
    estilo_erro: str,
    cor: str,
    marcador: str,
    label: str,
    lw: float,
    ms: float,
    zorder_base: int = 3,
) -> None:
    if estilo_erro == "Barras de Erro (Padrão Origin)":
        ax.errorbar(
            x_plot,
            y_mean,
            yerr=y_std if n_amostras > 1 else None,
            fmt=marcador,
            color=cor,
            ecolor=cor,
            elinewidth=0.85,
            capsize=2.8,
            markersize=max(3.6, ms),
            label=label,
            zorder=zorder_base,
        )
    elif estilo_erro == "Banda Sombreada":
        ax.plot(
            x_plot,
            y_mean,
            f"{marcador}-",
            color=cor,
            markersize=max(3.4, ms * 0.9),
            linewidth=lw,
            label=label,
            zorder=zorder_base,
        )
        if n_amostras > 1:
            ax.fill_between(
                x_plot,
                y_mean - y_std,
                y_mean + y_std,
                color=cor,
                alpha=0.18,
                zorder=zorder_base - 1,
            )
    else:
        ax.plot(
            x_plot,
            y_mean,
            marcador,
            color=cor,
            markersize=max(3.6, ms),
            label=label,
            zorder=zorder_base,
        )


def plotar_iv_linear(
    v_grid: np.ndarray,
    series: Sequence[Mapping[str, Any]],
    cfg_plot: Mapping[str, Any],
    *,
    xlabel: str,
    ylabel: str,
    titulo: Optional[str] = None,
    unid_v: str = "V",
    unid_i: str = "µA",
    area_cm2: Optional[float] = None,
    estilo_erro: str = "Barras de Erro (Padrão Origin)",
    eixos_zero: bool = True,
    mostrar_individuais: bool = False,
    anotacoes: Sequence[str] = (),
    limites_manuais: Optional[Tuple[float, float, float, float]] = None,
    legenda_loc: str = "best",
) -> Figure:
    """
    Gera figura linear `I × V` ou `J × V` respeitando `cfg_plot` e presets visuais.
    Cada item em `series` é um dict com `rotulo`, `i_mean`, `i_std`, `n_amostras`,
    e opcionalmente `fit`, `individuais`, `cor`, `cor_fit`, `marcador`, `linestyle_fit`.
    """
    if not series:
        raise ValueError("Nenhuma série disponível para plotagem I×V.")

    mult_v = UNIDADES_TENSAO[unid_v]
    x_plot = np.asarray(v_grid, dtype=float) * mult_v
    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.5))),
        dpi=150,
    )
    try:
        lw, ms = estilo_serie_cfg(cfg_plot)

        if eixos_zero:
            ax.axhline(0, color="black", linewidth=0.85, zorder=1)
            ax.axvline(0, color="black", linewidth=0.85, zorder=1)

        for idx, serie in enumerate(series):
            cor = str(serie.get("cor") or cor_da_paleta(idx, cfg_plot))
            cor_fit = str(serie.get("cor_fit") or cor_da_paleta(idx + 2, cfg_plot))
            marcador = str(serie.get("marcador") or _MARCADORES_SERIE[idx % len(_MARCADORES_SERIE)])
            rotulo = str(serie.get("rotulo") or f"Série {idx + 1}")
            n_am = int(serie.get("n_amostras", 1))

            y_mean, _ = converter_eixo_y(serie["i_mean"], unidade_corrente=unid_i, area_cm2=area_cm2)
            y_std, _ = converter_eixo_y(serie["i_std"], unidade_corrente=unid_i, area_cm2=area_cm2)

            if mostrar_individuais and serie.get("individuais") is not None:
                mat = np.asarray(serie["individuais"], dtype=float)
                ind_cores = serie.get("individuais_cores")
                ind_rotulos = serie.get("individuais_rotulos")
                tem_cores_ind = (
                    isinstance(ind_cores, Sequence)
                    and not isinstance(ind_cores, (str, bytes))
                )
                tem_rotulos_ind = (
                    isinstance(ind_rotulos, Sequence)
                    and not isinstance(ind_rotulos, (str, bytes))
                )
                for j, arr_i in enumerate(mat):
                    y_ind, _ = converter_eixo_y(arr_i, unidade_corrente=unid_i, area_cm2=area_cm2)
                    cor_ind = (
                        str(ind_cores[j] or cor)
                        if tem_cores_ind and j < len(ind_cores)
                        else cor
                    )
                    if tem_rotulos_ind and j < len(ind_rotulos):
                        lbl_ind = str(ind_rotulos[j] or "").strip()
                        alpha_ind = 0.45
                    else:
                        lbl_ind = f"Individuais ({rotulo})" if j == 0 else ""
                        alpha_ind = 0.22
                    ax.plot(
                        x_plot,
                        y_ind,
                        color=cor_ind,
                        alpha=alpha_ind,
                        linewidth=max(0.8, lw * 0.6),
                        label=lbl_ind,
                        zorder=1,
                    )

            _plotar_serie(
                ax,
                x_plot,
                y_mean,
                y_std,
                n_am,
                estilo_erro,
                cor,
                marcador,
                rotulo,
                lw,
                ms,
                zorder_base=3 + idx,
            )

            fit = serie.get("fit")
            if fit is not None:
                i_fit = float(fit["intercept"]) + float(fit["slope"]) * np.asarray(v_grid, dtype=float)
                y_fit, _ = converter_eixo_y(i_fit, unidade_corrente=unid_i, area_cm2=area_cm2)
                label_fit = serie.get("label_fit") or ""
                ax.plot(
                    x_plot,
                    y_fit,
                    linestyle=str(serie.get("linestyle_fit", "-")),
                    color=cor_fit,
                    linewidth=max(1.4, lw * 1.1),
                    label=label_fit,
                    zorder=6 + idx,
                )

        if limites_manuais is not None:
            ax.set_xlim(limites_manuais[0], limites_manuais[1])
            ax.set_ylim(limites_manuais[2], limites_manuais[3])
        elif len(x_plot) >= 2 and abs(x_plot[-1] - x_plot[0]) > 0:
            margem = 0.04 * abs(x_plot[-1] - x_plot[0])
            ax.set_xlim(min(x_plot) - margem, max(x_plot) + margem)

        if anotacoes:
            ax.text(
                0.04,
                0.94,
                "\n".join(anotacoes),
                transform=ax.transAxes,
                fontsize=max(8, int(cfg_plot.get("font_labels", 12)) - 1),
                verticalalignment="top",
            )

        aplicar_estilo_figura(
            fig,
            ax,
            cfg_plot,
            xlabel=xlabel,
            ylabel=ylabel,
            titulo=titulo,
            legenda_loc=legenda_loc,
            labelpad=7,
        )
        return fig
    except Exception:
        plt.close(fig)
        raise


def plotar_iv_semilog(
    curvas_semilog: Sequence[Mapping[str, Any]],
    cfg_plot: Mapping[str, Any],
    *,
    xlabel: str,
    ylabel: str,
    titulo: Optional[str] = None,
    unid_v: str = "V",
    unid_i: str = "A",
    area_cm2: Optional[float] = None,
    v0_ref: Optional[float] = None,
    anotacoes: Sequence[str] = (),
) -> Figure:
    """Plota `log|I| × V` ou `log|J| × V` com marcação opcional da tensão de retificação `±V0`."""
    if not curvas_semilog:
        raise ValueError("Nenhuma curva disponível para o gráfico semilog.")

    mult_v = UNIDADES_TENSAO[unid_v]
    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.5))),
        dpi=150,
    )
    try:
        lw, ms = estilo_serie_cfg(cfg_plot)
        plotou_algo = False

        for idx, item in enumerate(curvas_semilog):
            y_conv, _ = converter_eixo_y(item["current"], unidade_corrente=unid_i, area_cm2=area_cm2)
            v_ok, y_abs, _ = preparar_dados_semilog(item["voltage"], y_conv)
            if len(v_ok) == 0:
                continue
            cor = str(item.get("cor") or cor_da_paleta(idx, cfg_plot))
            marcador = str(item.get("marcador") or _MARCADORES_SERIE[idx % len(_MARCADORES_SERIE)])
            ax.plot(
                v_ok * mult_v,
                y_abs,
                linestyle=str(item.get("linestyle", "-")),
                marker=marcador,
                color=cor,
                linewidth=lw,
                markersize=max(3.2, ms * 0.85),
                label=str(item.get("rotulo", f"Curva {idx + 1}")),
                zorder=3 + idx,
            )
            plotou_algo = True

        if not plotou_algo:
            raise ValueError("Todos os pontos possuem corrente nula/inválida para escala logarítmica.")

        if v0_ref is not None and np.isfinite(float(v0_ref)) and float(v0_ref) > 0:
            x_ref = float(v0_ref) * mult_v
            x_min, x_max = ax.get_xlim()
            if x_min <= x_ref <= x_max:
                ax.axvline(x_ref, color="#555555", linestyle=":", linewidth=1.0, zorder=1)
            if x_min <= -x_ref <= x_max:
                ax.axvline(-x_ref, color="#555555", linestyle=":", linewidth=1.0, zorder=1)

        if anotacoes:
            ax.text(
                0.04,
                0.94,
                "\n".join(anotacoes),
                transform=ax.transAxes,
                fontsize=max(8, int(cfg_plot.get("font_labels", 12)) - 1),
                verticalalignment="top",
            )

        aplicar_estilo_figura(
            fig,
            ax,
            cfg_plot,
            xlabel=xlabel,
            ylabel=ylabel,
            titulo=titulo,
            log_y=True,
            legenda_loc="best",
            labelpad=7,
        )
        return fig
    except Exception:
        plt.close(fig)
        raise


def plotar_iv_histerese(
    v_grid: np.ndarray,
    i_ida: Optional[np.ndarray],
    i_volta: Optional[np.ndarray],
    cfg_plot: Mapping[str, Any],
    *,
    rotulo_base: str,
    xlabel: str,
    ylabel: str,
    titulo: Optional[str] = None,
    unid_v: str = "V",
    unid_i: str = "µA",
    area_cm2: Optional[float] = None,
    anotacoes: Sequence[str] = (),
    cor_ida: Optional[str] = None,
    cor_volta: Optional[str] = None,
) -> Figure:
    """Plota o laço de histerese Ida vs. Volta com sombreado da abertura entre ramos."""
    if i_ida is None and i_volta is None:
        raise ValueError("Nenhum ramo (Ida ou Volta) disponível para o gráfico de histerese.")

    mult_v = UNIDADES_TENSAO[unid_v]
    x_plot = np.asarray(v_grid, dtype=float) * mult_v
    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.5))),
        dpi=150,
    )
    try:
        lw, ms = estilo_serie_cfg(cfg_plot)
        ax.axhline(0, color="black", linewidth=0.85, zorder=1)
        ax.axvline(0, color="black", linewidth=0.85, zorder=1)

        cor_ida_ef = str(cor_ida) if cor_ida else cor_da_paleta(0, cfg_plot)
        cor_volta_ef = str(cor_volta) if cor_volta else cor_da_paleta(1, cfg_plot)

        y_ida = None
        y_volta = None
        if i_ida is not None:
            y_ida, _ = converter_eixo_y(i_ida, unidade_corrente=unid_i, area_cm2=area_cm2)
            ax.plot(
                x_plot,
                y_ida,
                linestyle="-",
                marker="o",
                color=cor_ida_ef,
                linewidth=lw,
                markersize=max(3.2, ms * 0.85),
                label=f"{rotulo_base} — Ida (ΔV > 0)",
                zorder=4,
            )
        if i_volta is not None:
            y_volta, _ = converter_eixo_y(i_volta, unidade_corrente=unid_i, area_cm2=area_cm2)
            ax.plot(
                x_plot,
                y_volta,
                linestyle="--",
                marker="s",
                color=cor_volta_ef,
                linewidth=lw,
                markersize=max(3.2, ms * 0.85),
                label=f"{rotulo_base} — Volta (ΔV < 0)",
                zorder=5,
            )

        if y_ida is not None and y_volta is not None:
            ax.fill_between(
                x_plot,
                y_ida,
                y_volta,
                color=cor_da_paleta(2, cfg_plot),
                alpha=0.16,
                label="Área de Histerese",
                zorder=2,
            )

        if anotacoes:
            ax.text(
                0.04,
                0.94,
                "\n".join(anotacoes),
                transform=ax.transAxes,
                fontsize=max(8, int(cfg_plot.get("font_labels", 12)) - 1),
                verticalalignment="top",
            )

        aplicar_estilo_figura(
            fig,
            ax,
            cfg_plot,
            xlabel=xlabel,
            ylabel=ylabel,
            titulo=titulo,
            legenda_loc="best",
            labelpad=7,
        )
        return fig
    except Exception:
        plt.close(fig)
        raise


def calcular_condutancia_diferencial(
    v: Sequence[float],
    i: Sequence[float],
    *,
    suavizar_janela: int = 0,
    ordem_poly: int = 2,
    piso_g: float = 1e-18,
) -> Dict[str, Any]:
    """
    Calcula a condutância diferencial `dI/dV` (S) e a resistência diferencial `R_diff = (dI/dV)⁻¹` (Ω)
    sobre tensões ordenadas e únicas, com suavização Savitzky–Golay opcional (`suavizar_janela >= 5`).
    """
    v_arr = np.asarray(v, dtype=float)
    i_arr = np.asarray(i, dtype=float)
    if len(v_arr) != len(i_arr):
        raise ValueError("Vetores de Tensão e Corrente devem possuir o mesmo comprimento.")

    mask = np.isfinite(v_arr) & np.isfinite(i_arr)
    if int(np.sum(mask)) < 3:
        raise ValueError("São necessários pelo menos 3 pontos válidos para calcular dI/dV.")

    df_ord = (
        pd.DataFrame({"V": np.round(v_arr[mask], 6), "I": i_arr[mask]})
        .groupby("V", as_index=False)["I"]
        .mean()
        .sort_values("V")
    )
    if len(df_ord) < 3 or float(np.ptp(df_ord["V"])) <= 1e-15:
        raise ValueError("São necessários pelo menos 3 valores distintos de tensão para calcular dI/dV.")

    v_u = df_ord["V"].to_numpy(dtype=float)
    i_u = df_ord["I"].to_numpy(dtype=float)

    janela_ef = 0
    i_proc = i_u.copy()
    if int(suavizar_janela) >= 5 and len(i_u) >= 5:
        win = min(int(suavizar_janela), len(i_u))
        if win % 2 == 0:
            win -= 1
        ord_ef = min(int(ordem_poly), win - 1)
        if win >= 5 and ord_ef >= 1 and win > ord_ef:
            i_proc = savgol_filter(i_u, window_length=win, polyorder=ord_ef)
            janela_ef = win

    g_diff = np.gradient(i_proc, v_u)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_diff = np.where(np.isfinite(g_diff) & (np.abs(g_diff) > float(piso_g)), 1.0 / g_diff, np.nan)
    r_valid = r_diff[np.isfinite(r_diff)]
    g_fin_mask = np.isfinite(g_diff)
    if np.any(g_fin_mask):
        idxs_g_fin = np.flatnonzero(g_fin_mask)
        idx_g_max = int(idxs_g_fin[int(np.argmax(g_diff[g_fin_mask]))])
        g_diff_media = float(np.mean(g_diff[g_fin_mask]))
        g_diff_mediana = float(np.median(g_diff[g_fin_mask]))
        g_diff_max = float(g_diff[idx_g_max])
        g_diff_min = float(np.min(g_diff[g_fin_mask]))
        v_g_max = float(v_u[idx_g_max])
    else:
        g_diff_media = float("nan")
        g_diff_mediana = float("nan")
        g_diff_max = float("nan")
        g_diff_min = float("nan")
        v_g_max = float("nan")

    return {
        "v": v_u,
        "i": i_u,
        "i_suavizada": i_proc,
        "g_diff_s": g_diff,
        "r_diff_ohm": r_diff,
        "janela_suavizacao": janela_ef,
        "g_diff_media_s": g_diff_media,
        "g_diff_mediana_s": g_diff_mediana,
        "g_diff_max_s": g_diff_max,
        "g_diff_min_s": g_diff_min,
        "v_g_diff_max_v": v_g_max,
        "r_diff_mediana_ohm": float(np.median(r_valid)) if len(r_valid) > 0 else float("nan"),
        "n_pontos": int(len(v_u)),
    }


def calcular_residuo_linear_iv(
    v: Sequence[float],
    i: Sequence[float],
    *,
    fator_geom: Optional[float] = None,
    espessura_cm: Optional[float] = None,
    area_cm2: Optional[float] = None,
    incluir_intercepto: bool = True,
) -> Dict[str, Any]:
    """
    Calcula o resíduo em relação ao ajuste linear/ôhmico (`ΔI = I - I_linear`),
    RMSE, máximo desvio absoluto e índice de não-linearidade (%).
    """
    v_arr = np.asarray(v, dtype=float)
    i_arr = np.asarray(i, dtype=float)
    if len(v_arr) != len(i_arr):
        raise ValueError("Vetores de Tensão e Corrente devem possuir o mesmo comprimento.")

    mask = np.isfinite(v_arr) & np.isfinite(i_arr)
    v_ok = v_arr[mask]
    i_ok = i_arr[mask]
    if len(v_ok) < 2 or float(np.ptp(v_ok)) <= 1e-15:
        raise ValueError("São necessários pelo menos 2 pontos distintos de tensão para o resíduo linear.")

    ordem = np.argsort(v_ok)
    v_ord = v_ok[ordem]
    i_ord = i_ok[ordem]

    fit = ajustar_regime_ohmico(
        v_ord,
        i_ord,
        fator_geom=fator_geom,
        espessura_cm=espessura_cm,
        area_cm2=area_cm2,
    )

    if incluir_intercepto:
        i_fit = float(fit["intercept"]) + float(fit["slope"]) * v_ord
    else:
        denom = float(np.sum(v_ord ** 2))
        if denom <= 1e-30:
            raise ValueError("Tensão nula em todos os pontos; não é possível ajustar reta pela origem.")
        slope_0 = float(np.sum(v_ord * i_ord) / denom)
        i_fit = slope_0 * v_ord
        fit = dict(fit)
        fit["slope"] = slope_0
        fit["conductance_s"] = slope_0
        fit["intercept"] = 0.0
        fit["r_ohms"] = (1.0 / slope_0) if abs(slope_0) > 1e-30 else float("nan")
        ss_res_0 = float(np.sum((i_ord - i_fit) ** 2))
        ss_tot_0 = float(np.sum((i_ord - np.mean(i_ord)) ** 2))
        fit["r2"] = 1.0 - (ss_res_0 / ss_tot_0) if ss_tot_0 > 0 else 1.0
        fit["rmse_a"] = float(np.sqrt(np.mean((i_ord - i_fit) ** 2)))

    residuo = i_ord - i_fit
    escala_i = max(1e-15, float(np.max(np.abs(i_ord))))
    residuo_rel_pct = (residuo / escala_i) * 100.0
    rmse_a = float(np.sqrt(np.mean(residuo ** 2)))
    idx_max = int(np.argmax(np.abs(residuo)))

    return {
        "v": v_ord,
        "i": i_ord,
        "i_fit": i_fit,
        "residuo_a": residuo,
        "residuo_rel_pct": residuo_rel_pct,
        "rmse_a": rmse_a,
        "residuo_max_abs_a": float(abs(residuo[idx_max])),
        "v_residuo_max_v": float(v_ord[idx_max]),
        "nao_linearidade_pct": float((rmse_a / escala_i) * 100.0),
        "incluir_intercepto": bool(incluir_intercepto),
        "fit": fit,
    }


def plotar_iv_diferencial(
    series_diff: Sequence[Mapping[str, Any]],
    cfg_plot: Mapping[str, Any],
    *,
    xlabel: str,
    ylabel: str,
    titulo: Optional[str] = None,
    unid_v: str = "V",
    grandeza: str = "g",
    fator_escala: float = 1.0,
    anotacoes: Sequence[str] = (),
) -> Figure:
    """Plota condutância diferencial (`dI/dV`) ou resistência diferencial (`R_diff`) por tensão."""
    if not series_diff:
        raise ValueError("Nenhuma série disponível para o gráfico diferencial.")

    mult_v = UNIDADES_TENSAO[unid_v]
    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.2))),
        dpi=150,
    )
    try:
        lw, ms = estilo_serie_cfg(cfg_plot)
        ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.85, zorder=1)
        ax.axvline(0.0, color="#666666", linestyle=":", linewidth=0.85, zorder=1)

        chave_y = "r_diff_ohm" if str(grandeza).lower() == "r" else "g_diff_s"
        plotou = False
        for idx, serie in enumerate(series_diff):
            v_arr = np.asarray(serie["v"], dtype=float) * mult_v
            y_arr = np.asarray(serie[chave_y], dtype=float) * float(fator_escala)
            mask = np.isfinite(v_arr) & np.isfinite(y_arr)
            if not np.any(mask):
                continue
            cor = str(serie.get("cor") or cor_da_paleta(idx, cfg_plot))
            marcador = str(serie.get("marcador") or _MARCADORES_SERIE[idx % len(_MARCADORES_SERIE)])
            ax.plot(
                v_arr[mask],
                y_arr[mask],
                linestyle=str(serie.get("linestyle", "-")),
                marker=marcador,
                color=cor,
                linewidth=lw,
                markersize=max(3.0, ms * 0.75),
                label=str(serie.get("rotulo") or f"Série {idx + 1}"),
                zorder=3 + idx,
            )
            plotou = True

        if not plotou:
            raise ValueError("Não há valores finitos suficientes para plotar a grandeza diferencial.")

        if anotacoes:
            ax.text(
                0.04,
                0.94,
                "\n".join(anotacoes),
                transform=ax.transAxes,
                fontsize=max(8, int(cfg_plot.get("font_labels", 12)) - 1),
                verticalalignment="top",
            )

        aplicar_estilo_figura(
            fig,
            ax,
            cfg_plot,
            xlabel=xlabel,
            ylabel=ylabel,
            titulo=titulo,
            legenda_loc="best",
            labelpad=7,
        )
        return fig
    except Exception:
        plt.close(fig)
        raise


def plotar_iv_residuo_linear(
    series_res: Sequence[Mapping[str, Any]],
    cfg_plot: Mapping[str, Any],
    *,
    xlabel: str,
    ylabel: str,
    titulo: Optional[str] = None,
    unid_v: str = "V",
    unid_i: str = "µA",
    area_cm2: Optional[float] = None,
    anotacoes: Sequence[str] = (),
) -> Figure:
    """Plota o resíduo linear `ΔI = I - I_linear` (ou `ΔJ`) vs. Tensão respeitando `cfg_plot`."""
    if not series_res:
        raise ValueError("Nenhuma série disponível para o gráfico de resíduo linear.")

    mult_v = UNIDADES_TENSAO[unid_v]
    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.2))),
        dpi=150,
    )
    try:
        lw, ms = estilo_serie_cfg(cfg_plot)
        ax.axhline(0.0, color="black", linestyle="-", linewidth=0.9, zorder=1)
        ax.axvline(0.0, color="#666666", linestyle=":", linewidth=0.85, zorder=1)

        for idx, serie in enumerate(series_res):
            v_arr = np.asarray(serie["v"], dtype=float) * mult_v
            y_res, _ = converter_eixo_y(serie["residuo_a"], unidade_corrente=unid_i, area_cm2=area_cm2)
            cor = str(serie.get("cor") or cor_da_paleta(idx, cfg_plot))
            marcador = str(serie.get("marcador") or _MARCADORES_SERIE[idx % len(_MARCADORES_SERIE)])
            ax.plot(
                v_arr,
                y_res,
                linestyle=str(serie.get("linestyle", "-")),
                marker=marcador,
                color=cor,
                linewidth=lw,
                markersize=max(3.0, ms * 0.75),
                label=str(serie.get("rotulo") or f"Série {idx + 1}"),
                zorder=3 + idx,
            )

        if anotacoes:
            ax.text(
                0.04,
                0.94,
                "\n".join(anotacoes),
                transform=ax.transAxes,
                fontsize=max(8, int(cfg_plot.get("font_labels", 12)) - 1),
                verticalalignment="top",
            )

        aplicar_estilo_figura(
            fig,
            ax,
            cfg_plot,
            xlabel=xlabel,
            ylabel=ylabel,
            titulo=titulo,
            legenda_loc="best",
            labelpad=7,
        )
        return fig
    except Exception:
        plt.close(fig)
        raise


def construir_pacote_zip_iv(
    cfg_plot: Mapping[str, Any],
    *,
    df_resumo: pd.DataFrame,
    df_curvas: pd.DataFrame,
    df_diagnostico: Optional[pd.DataFrame] = None,
    figuras: Optional[Mapping[str, Figure]] = None,
    metadados: Optional[Mapping[str, Any]] = None,
    avisos: Optional[Sequence[str]] = None,
    tabelas_extras: Optional[Mapping[str, pd.DataFrame]] = None,
) -> bytes:
    """Empacota tabelas de métricas, curvas processadas, figuras e manifesto em `.zip`."""
    tabelas: Dict[str, pd.DataFrame] = {
        "tabelas/resumo_parametros_iv.csv": df_resumo,
        "dados/curvas_iv_processadas.csv": df_curvas,
    }
    if df_diagnostico is not None and not df_diagnostico.empty:
        tabelas["tabelas/diagnostico_arquivos.csv"] = df_diagnostico
    if tabelas_extras:
        for nome_tab, df_tab in tabelas_extras.items():
            if df_tab is not None and not df_tab.empty:
                tabelas[nome_tab] = df_tab

    return exportar_resultados_zip(
        cfg_plot,
        tabelas=tabelas,
        figuras=figuras,
        metadados=metadados,
        avisos=avisos,
        fechar_figuras=True,
    )


# ==============================================================================
# CARACTERIZAÇÃO FOTOVOLTAICA (OPVs — J-V ESCURO / ILUMINAÇÃO AM 1,5G)
# ==============================================================================
def converter_area_para_cm2(valor: float, unidade: str = "cm²") -> float:
    """Converte área ativa informada em `cm²`, `mm²` ou `m²` para `cm²`."""
    try:
        area_val = float(valor)
    except (TypeError, ValueError) as exc:
        raise ValueError("A área ativa deve ser um número positivo e finito.") from exc
    if not np.isfinite(area_val) or area_val <= 0.0:
        raise ValueError("A área ativa deve ser um número positivo e finito.")
    unid_norm = str(unidade or "").strip()
    if unid_norm not in _ALIASES_AREA_PV:
        raise ValueError(f"Unidade de área desconhecida: '{unidade}'.")
    return area_val * _ALIASES_AREA_PV[unid_norm]


def converter_irradiancia_para_mw_cm2(valor: float, unidade: str = "mW/cm²") -> float:
    """Converte irradiância incidente (`mW/cm²`, `W/m²`, `W/cm²`) para `mW/cm²`."""
    try:
        irr_val = float(valor)
    except (TypeError, ValueError) as exc:
        raise ValueError("A irradiância incidente deve ser um número positivo e finito.") from exc
    if not np.isfinite(irr_val) or irr_val <= 0.0:
        raise ValueError("A irradiância incidente deve ser um número positivo e finito.")
    unid_norm = str(unidade or "").strip()
    if unid_norm not in _ALIASES_IRRADIANCIA_PV:
        raise ValueError(f"Unidade de irradiância desconhecida: '{unidade}'.")
    return irr_val * _ALIASES_IRRADIANCIA_PV[unid_norm]


def _estimar_resistencia_local_ohm_cm2(
    v_ord: np.ndarray,
    j_ma_cm2: np.ndarray,
    v_alvo: float,
) -> float:
    """Estima resistência diferencial local `(dJ/dV)^-1` em `Ω·cm²` próximo a `v_alvo`."""
    if len(v_ord) < 2 or not np.isfinite(v_alvo):
        return float("nan")

    idx_ord = np.argsort(np.abs(v_ord - v_alvo))
    n_pts = min(4, len(v_ord))
    sel = np.sort(idx_ord[:n_pts])
    v_loc = v_ord[sel]
    j_loc = j_ma_cm2[sel]

    slope = float("nan")
    if len(np.unique(v_loc)) >= 2 and np.ptp(v_loc) > 1e-12:
        slope_fit, _ = np.polyfit(v_loc, j_loc, 1)
        slope = float(slope_fit)

    if not np.isfinite(slope) or slope <= 1e-12:
        # Fallback para o par imediatamente adjacente ao alvo
        idx_dir = int(np.searchsorted(v_ord, v_alvo))
        i0 = max(0, min(len(v_ord) - 2, idx_dir - 1))
        dv = float(v_ord[i0 + 1] - v_ord[i0])
        if dv > 1e-12:
            slope = float((j_ma_cm2[i0 + 1] - j_ma_cm2[i0]) / dv)

    if not np.isfinite(slope) or slope <= 1e-12:
        return float("nan")
    return float(1000.0 / slope)


def extrair_parametros_fotovoltaicos(
    v: Sequence[float] | np.ndarray,
    corrente_ou_j: Sequence[float] | np.ndarray,
    *,
    area_cm2: Optional[float] = None,
    unidade_area: str = "cm²",
    irradiancia: float = IRRADIANCIA_AM15G_MW_CM2,
    unidade_irradiancia: str = "mW/cm²",
    entrada_eh_j: bool = False,
    unidade_j_entrada: str = "mA/cm²",
    inverter_corrente: bool = False,
    tol_potencia: float = 1e-9,
) -> Dict[str, Any]:
    """
    Extrai parâmetros fotovoltaicos (`J_sc`, `V_oc`, `J_max`, `V_max`, `P_max`, `FF`, `η`,
    `R_s`, `R_sh`) na convenção do 4º quadrante (`V > 0`, `J < 0` => `P = -V·J > 0`).
    """
    irr_mw_cm2 = converter_irradiancia_para_mw_cm2(irradiancia, unidade_irradiancia)

    v_arr = np.asarray(v, dtype=float)
    y_arr = np.asarray(corrente_ou_j, dtype=float)
    if v_arr.shape != y_arr.shape:
        raise ValueError("Os vetores de tensão e corrente/densidade devem ter o mesmo tamanho.")

    if entrada_eh_j:
        unid_j_norm = str(unidade_j_entrada or "").strip()
        if unid_j_norm not in _ALIASES_J_PV:
            raise ValueError(f"Unidade de densidade de corrente desconhecida: '{unidade_j_entrada}'.")
        area_conv_cm2 = (
            converter_area_para_cm2(area_cm2, unidade_area)
            if area_cm2 is not None
            else None
        )
        j_bruto_ma_cm2 = y_arr * _ALIASES_J_PV[unid_j_norm]
    else:
        if area_cm2 is None:
            raise ValueError("Informe `area_cm2` quando a entrada estiver em corrente (A).")
        area_conv_cm2 = converter_area_para_cm2(area_cm2, unidade_area)
        j_bruto_ma_cm2 = (y_arr / area_conv_cm2) * 1e3

    if inverter_corrente:
        j_bruto_ma_cm2 = -j_bruto_ma_cm2

    mask_ok = np.isfinite(v_arr) & np.isfinite(j_bruto_ma_cm2)
    if int(np.sum(mask_ok)) < 2:
        raise ValueError("São necessários pelo menos 2 pontos válidos para análise fotovoltaica.")

    v_ok = v_arr[mask_ok]
    j_ok = j_bruto_ma_cm2[mask_ok]
    dv_ok = np.diff(v_ok)
    eh_ciclica = bool(np.any(dv_ok > 1e-12) and np.any(dv_ok < -1e-12))

    v_ord: Optional[np.ndarray] = None
    j_ord: Optional[np.ndarray] = None
    if eh_ciclica:
        varr_info = classificar_varredura_iv(v_ok)
        sinal_v = np.asarray(varr_info["sweep_sign"], dtype=int)
        df_ida = (
            pd.DataFrame({"V": v_ok[sinal_v > 0], "J": j_ok[sinal_v > 0]})
            .assign(V_round=lambda d: d["V"].round(6))
            .groupby("V_round", as_index=False)[["V", "J"]]
            .mean()
            .sort_values("V")
            .reset_index(drop=True)
        )
        df_vol = (
            pd.DataFrame({"V": v_ok[sinal_v < 0], "J": j_ok[sinal_v < 0]})
            .assign(V_round=lambda d: d["V"].round(6))
            .groupby("V_round", as_index=False)[["V", "J"]]
            .mean()
            .sort_values("V")
            .reset_index(drop=True)
        )
        if len(df_ida) >= 2 and len(df_vol) >= 2:
            v_i = df_ida["V"].to_numpy(dtype=float)
            j_i = df_ida["J"].to_numpy(dtype=float)
            v_v = df_vol["V"].to_numpy(dtype=float)
            j_v = df_vol["J"].to_numpy(dtype=float)
            ov_min = max(float(v_i[0]), float(v_v[0]))
            ov_max = min(float(v_i[-1]), float(v_v[-1]))
            if ov_max > ov_min:
                j_v_interp = np.interp(v_i, v_v, j_v)
                dentro = (v_i >= ov_min - 1e-9) & (v_i <= ov_max + 1e-9)
                v_ord = v_i
                j_ord = np.where(dentro, 0.5 * (j_i + j_v_interp), j_i)

    if v_ord is None or j_ord is None:
        df_ord = pd.DataFrame({"V": v_ok, "J": j_ok})
        df_ord["V_round"] = df_ord["V"].round(6)
        df_grp = (
            df_ord.groupby("V_round", as_index=False)[["V", "J"]]
            .mean()
            .sort_values("V")
            .reset_index(drop=True)
        )
        if len(df_grp) < 2:
            raise ValueError("São necessários pelo menos 2 pontos distintos de tensão para análise fotovoltaica.")
        v_ord = df_grp["V"].to_numpy(dtype=float)
        j_ord = df_grp["J"].to_numpy(dtype=float)

    if len(v_ord) < 2:
        raise ValueError("São necessários pelo menos 2 pontos distintos de tensão para análise fotovoltaica.")
    potencia_mw_cm2 = -v_ord * j_ord

    cruzou_v0 = bool(v_ord[0] <= 0.0 <= v_ord[-1])
    j_0 = float(np.interp(0.0, v_ord, j_ord)) if cruzou_v0 else float("nan")

    v_oc_v = float("nan")
    cruzou_j0 = False
    if cruzou_v0:
        mask_pos = v_ord > 1e-12
        v_pos = np.concatenate(([0.0], v_ord[mask_pos]))
        j_pos = np.concatenate(([j_0], j_ord[mask_pos]))
    else:
        mask_pos = v_ord > 0.0
        v_pos = v_ord[mask_pos]
        j_pos = j_ord[mask_pos]

    for k in range(len(v_pos) - 1):
        j_k = float(j_pos[k])
        j_nxt = float(j_pos[k + 1])
        v_k = float(v_pos[k])
        v_nxt = float(v_pos[k + 1])
        if j_k < -1e-12 and j_nxt >= 0.0 and (j_nxt - j_k) > 1e-15:
            v_cand_oc = v_k - j_k * (v_nxt - v_k) / (j_nxt - j_k)
            if v_cand_oc > 0.0:
                v_oc_v = float(v_cand_oc)
                cruzou_j0 = True
                break

    if cruzou_v0:
        if j_0 < -1e-12:
            j_sc_ma_cm2 = abs(j_0)
        elif abs(j_0) <= 1e-12:
            j_sc_ma_cm2 = 0.0
        else:
            j_sc_ma_cm2 = float("nan")
    else:
        j_sc_ma_cm2 = float("nan")

    v_max_v = float("nan")
    j_max_ma_cm2 = float("nan")
    j_max_assinado = float("nan")
    p_max_mw_cm2 = float("nan")
    ff = float("nan")
    ff_pct = float("nan")
    eta_pct = float("nan")
    r_s_ohm_cm2 = float("nan")
    r_sh_ohm_cm2 = (
        _estimar_resistencia_local_ohm_cm2(v_ord, j_ord, 0.0) if cruzou_v0 else float("nan")
    )
    valido_pv = False
    if cruzou_v0 and j_0 >= -1e-12:
        tem_potencia_gerada = False
    else:
        tem_potencia_gerada = bool(
            np.any((v_ord > 0.0) & (j_ord < 0.0) & (potencia_mw_cm2 > float(tol_potencia)))
        )

    if cruzou_v0 and j_0 < -1e-12 and cruzou_j0 and np.isfinite(v_oc_v) and v_oc_v > 0.0:
        mask_q4_int = (v_ord > 1e-12) & (v_ord < v_oc_v - 1e-12)
        v_q4 = np.concatenate(([0.0], v_ord[mask_q4_int], [v_oc_v]))
        j_q4 = np.concatenate(([j_0], j_ord[mask_q4_int], [0.0]))

        candidatos: List[Tuple[float, float, float]] = [
            (float(vq), float(jq), float(-vq * jq))
            for vq, jq in zip(v_q4, j_q4)
        ]
        for m in range(len(v_q4) - 1):
            vm = float(v_q4[m])
            vn = float(v_q4[m + 1])
            jm = float(j_q4[m])
            jn = float(j_q4[m + 1])
            dv = vn - vm
            if dv <= 1e-15:
                continue
            b = (jn - jm) / dv
            a = jm - b * vm
            if b > 1e-15:
                v_star = -a / (2.0 * b)
                if vm < v_star < vn:
                    j_star = a + b * v_star
                    candidatos.append((float(v_star), float(j_star), float(-v_star * j_star)))

        v_best, j_best, p_best = max(candidatos, key=lambda item: item[2])
        if p_best > float(tol_potencia):
            tem_potencia_gerada = True
            valido_pv = True
            v_max_v = float(v_best)
            j_max_assinado = float(j_best)
            j_max_ma_cm2 = abs(float(j_best))
            p_max_mw_cm2 = float(p_best)
            ff = float(p_max_mw_cm2 / (v_oc_v * j_sc_ma_cm2))
            ff_pct = float(ff * 100.0)
            eta_pct = float((p_max_mw_cm2 / irr_mw_cm2) * 100.0)
            r_s_ohm_cm2 = _estimar_resistencia_local_ohm_cm2(v_ord, j_ord, v_oc_v)

    # Limpa Jsc/Voc espúrios quando a curva não gera potência PV válida (ex.: escuro com pequeno offset)
    if not valido_pv and cruzou_v0 and not tem_potencia_gerada:
        j_sc_ma_cm2 = float("nan")
        v_oc_v = float("nan")
        cruzou_j0 = False
    elif not valido_pv and cruzou_v0 and p_max_mw_cm2 != p_max_mw_cm2 and j_0 < -1e-12 and cruzou_j0:
        # Cruzou por ruído abaixo de tol_potencia
        j_sc_ma_cm2 = float("nan")
        v_oc_v = float("nan")
        cruzou_j0 = False
        tem_potencia_gerada = False

    if valido_pv:
        motivo = ""
    elif not cruzou_v0:
        motivo = "Janela de tensão não inclui V = 0 V (Jsc indisponível)."
    elif not tem_potencia_gerada:
        motivo = "Sem geração de potência no 4º quadrante (curva no escuro ou polaridade invertida)."
    elif not cruzou_j0:
        motivo = "Curva não cruzou J = 0 para V > 0 (Voc e FF indisponíveis)."
    else:
        motivo = "Potência gerada abaixo do limiar numérico."

    return {
        "valido_pv": valido_pv,
        "tem_potencia_gerada": tem_potencia_gerada,
        "cruzou_v0": cruzou_v0,
        "cruzou_j0": cruzou_j0,
        "motivo": motivo,
        "j_0_ma_cm2": j_0,
        "j_sc_ma_cm2": j_sc_ma_cm2,
        "v_oc_v": v_oc_v,
        "v_max_v": v_max_v,
        "j_max_ma_cm2": j_max_ma_cm2,
        "j_max_assinado_ma_cm2": j_max_assinado,
        "p_max_mw_cm2": p_max_mw_cm2,
        "ff": ff,
        "ff_pct": ff_pct,
        "eta_pct": eta_pct,
        "r_s_ohm_cm2": r_s_ohm_cm2,
        "r_sh_ohm_cm2": r_sh_ohm_cm2,
        "area_cm2": area_conv_cm2,
        "irradiancia_mw_cm2": irr_mw_cm2,
        "v_ordenado": v_ord,
        "j_ma_cm2": j_ord,
        "potencia_mw_cm2": potencia_mw_cm2,
    }


def preparar_comparacao_opv(
    amostras: Sequence[Mapping[str, Any]],
    *,
    area_cm2: float,
    unidade_area: str = "cm²",
    irradiancia: float = IRRADIANCIA_AM15G_MW_CM2,
    unidade_irradiancia: str = "mW/cm²",
    v_min: Optional[float] = None,
    v_max: Optional[float] = None,
    sinal_ramo: Optional[int] = None,
    inverter_corrente: bool = False,
    entrada_eh_j: Optional[bool] = None,
    unidade_j_entrada: str = "mA/cm²",
    tol_potencia: float = 1e-9,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """
    Avalia individualmente múltiplas curvas OPV (ex.: escuro vs. luz, lotes ou técnicas)
    sem promediar amostras distintas e sem mutar os dicionários de entrada.
    """
    area_padrao_cm2 = converter_area_para_cm2(area_cm2, unidade_area)
    irr_mw_cm2 = converter_irradiancia_para_mw_cm2(irradiancia, unidade_irradiancia)

    series_opv: List[Dict[str, Any]] = []
    linhas_resumo: List[Dict[str, Any]] = []

    for item in amostras or ():
        df_a = item.get("df")
        if df_a is None or len(df_a) == 0:
            continue

        mask = pd.Series(True, index=df_a.index)
        if v_min is not None:
            mask = mask & (df_a["Voltage"] >= float(v_min))
        if v_max is not None:
            mask = mask & (df_a["Voltage"] <= float(v_max))
        if sinal_ramo is not None and "Sweep_Sign" in df_a.columns:
            mask = mask & (df_a["Sweep_Sign"] == int(sinal_ramo))

        df_sub = df_a.loc[mask]
        nome_arq = str(item.get("nome") or item.get("nome_canonico") or f"Curva {len(series_opv) + 1}")
        nome_can = str(item.get("nome_canonico") or nome_arq)
        rotulo = str(item.get("label") or nome_can)
        cor = item.get("color")

        if len(df_sub) < 2:
            linhas_resumo.append(
                {
                    "Série": rotulo,
                    "Arquivo": nome_arq,
                    "Condição": "Inválida / Insuficiente",
                    "J_sc (mA/cm²)": float("nan"),
                    "V_oc (V)": float("nan"),
                    "J_max (mA/cm²)": float("nan"),
                    "V_max (V)": float("nan"),
                    "P_max (mW/cm²)": float("nan"),
                    "FF (%)": float("nan"),
                    "η (%)": float("nan"),
                    "R_s (Ω·cm²)": float("nan"),
                    "R_sh (Ω·cm²)": float("nan"),
                    "Observação": "Menos de 2 pontos na janela/ramo selecionado.",
                }
            )
            continue

        v_arr = df_sub["Voltage"].to_numpy(dtype=float)
        i_arr = df_sub["Current"].to_numpy(dtype=float)
        curva_obj = item.get("curva")
        if entrada_eh_j is None:
            eh_j_item = bool(
                item.get(
                    "entrada_eh_j",
                    getattr(curva_obj, "entrada_eh_densidade_j", False) if curva_obj is not None else False,
                )
            )
            unid_j_item = str(
                item.get("unidade_j_entrada")
                or (getattr(curva_obj, "unidade_j_origem", None) if curva_obj is not None else None)
                or unidade_j_entrada
            )
        else:
            eh_j_item = bool(entrada_eh_j)
            unid_j_item = str(item.get("unidade_j_entrada") or unidade_j_entrada)

        y_arr_in = i_arr
        if eh_j_item and curva_obj is not None and not getattr(curva_obj, "entrada_eh_densidade_j", False):
            fator_orig = float(getattr(curva_obj, "fator_i_origem", 1.0) or 1.0)
            if abs(fator_orig - 1.0) > 1e-15:
                y_arr_in = i_arr / fator_orig
        elif (not eh_j_item) and curva_obj is not None and getattr(curva_obj, "entrada_eh_densidade_j", False):
            unid_orig = getattr(curva_obj, "unidade_j_origem", None)
            if unid_orig == "mA/cm²":
                y_arr_in = i_arr * 1e-3
            elif unid_orig == "µA/cm²":
                y_arr_in = i_arr * 1e-6

        area_item = item.get("area_cm2")
        area_item_cm2 = (
            converter_area_para_cm2(float(area_item), "cm²")
            if area_item is not None
            else area_padrao_cm2
        )

        try:
            pv = extrair_parametros_fotovoltaicos(
                v_arr,
                y_arr_in,
                area_cm2=area_item_cm2,
                unidade_area="cm²",
                irradiancia=irr_mw_cm2,
                unidade_irradiancia="mW/cm²",
                entrada_eh_j=eh_j_item,
                unidade_j_entrada=unid_j_item,
                inverter_corrente=inverter_corrente,
                tol_potencia=tol_potencia,
            )
        except ValueError as exc_pv:
            linhas_resumo.append(
                {
                    "Série": rotulo,
                    "Arquivo": nome_arq,
                    "Condição": "Inválida / Insuficiente",
                    "J_sc (mA/cm²)": float("nan"),
                    "V_oc (V)": float("nan"),
                    "J_max (mA/cm²)": float("nan"),
                    "V_max (V)": float("nan"),
                    "P_max (mW/cm²)": float("nan"),
                    "FF (%)": float("nan"),
                    "η (%)": float("nan"),
                    "R_s (Ω·cm²)": float("nan"),
                    "R_sh (Ω·cm²)": float("nan"),
                    "Observação": str(exc_pv),
                }
            )
            continue

        if pv["valido_pv"]:
            condicao = "Iluminada (AM 1,5G / PV)"
        elif pv["cruzou_v0"] and not pv["tem_potencia_gerada"]:
            condicao = "Escuro / Sem geração"
        else:
            condicao = "Parcial / Incompleta"

        series_opv.append(
            {
                "nome": nome_arq,
                "nome_canonico": nome_can,
                "label": rotulo,
                "color": cor,
                "condicao": condicao,
                "pv": pv,
                "df_filtrado": df_sub,
            }
        )
        linhas_resumo.append(
            {
                "Série": rotulo,
                "Arquivo": nome_arq,
                "Condição": condicao,
                "J_sc (mA/cm²)": pv["j_sc_ma_cm2"],
                "V_oc (V)": pv["v_oc_v"],
                "J_max (mA/cm²)": pv["j_max_ma_cm2"],
                "V_max (V)": pv["v_max_v"],
                "P_max (mW/cm²)": pv["p_max_mw_cm2"],
                "FF (%)": pv["ff_pct"],
                "η (%)": pv["eta_pct"],
                "R_s (Ω·cm²)": pv["r_s_ohm_cm2"],
                "R_sh (Ω·cm²)": pv["r_sh_ohm_cm2"],
                "Observação": pv["motivo"] or "OK",
            }
        )

    colunas_pv = [
        "Série",
        "Arquivo",
        "Condição",
        "J_sc (mA/cm²)",
        "V_oc (V)",
        "J_max (mA/cm²)",
        "V_max (V)",
        "P_max (mW/cm²)",
        "FF (%)",
        "η (%)",
        "R_s (Ω·cm²)",
        "R_sh (Ω·cm²)",
        "Observação",
    ]
    df_resumo = pd.DataFrame(linhas_resumo, columns=colunas_pv)
    return series_opv, df_resumo


def plotar_jv_opv(
    series_opv: Sequence[Mapping[str, Any]],
    cfg_plot: Mapping[str, Any],
    *,
    xlabel: str = "Tensão, V (V)",
    ylabel: str = "Densidade de Corrente, J (mA/cm²)",
    titulo: Optional[str] = None,
    unid_v: str = "V",
    destacar_mpp: bool = True,
    destacar_quadrante_potencia: bool = True,
    eixos_zero: bool = True,
    limites_manuais: Optional[Tuple[float, float, float, float]] = None,
    anotacoes: Sequence[str] = (),
    legenda_loc: str = "best",
) -> Figure:
    """Plota comparação multi-amostra de curvas `J × V` para OPVs respeitando `cfg_plot`."""
    if not series_opv:
        raise ValueError("Nenhuma série disponível para o gráfico J×V OPV.")
    if unid_v not in UNIDADES_TENSAO:
        raise ValueError(f"Unidade de tensão desconhecida: '{unid_v}'.")

    mult_v = UNIDADES_TENSAO[unid_v]
    curvas_jv: List[Tuple[Mapping[str, Any], np.ndarray, np.ndarray]] = []
    for item in series_opv:
        pv = item["pv"]
        curvas_jv.append(
            (
                item,
                np.asarray(pv["v_ordenado"], dtype=float) * mult_v,
                np.asarray(pv["j_ma_cm2"], dtype=float),
            )
        )

    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.5))),
        dpi=150,
    )
    try:
        lw, ms = estilo_serie_cfg(cfg_plot)

        if eixos_zero:
            ax.axhline(0.0, color="black", linewidth=0.85, zorder=1)
            ax.axvline(0.0, color="black", linewidth=0.85, zorder=1)

        n_validas_pv = sum(1 for item, _, _ in curvas_jv if item["pv"].get("valido_pv"))
        for idx, (item, x_arr, j_arr) in enumerate(curvas_jv):
            pv = item["pv"]
            cor = str(item.get("color") or cor_da_paleta(idx, cfg_plot))
            marcador = str(item.get("marcador") or _MARCADORES_SERIE[idx % len(_MARCADORES_SERIE)])
            rotulo = str(item.get("label") or item.get("nome_canonico") or f"Série {idx + 1}")
            estilo_linha = str(item.get("linestyle") or ("-" if pv.get("valido_pv") else "--"))

            ax.plot(
                x_arr,
                j_arr,
                linestyle=estilo_linha,
                marker=marcador,
                color=cor,
                linewidth=lw,
                markersize=max(3.0, ms * 0.78),
                label=rotulo,
                zorder=3 + idx,
            )

            if destacar_mpp and pv.get("valido_pv"):
                v_mpp = float(pv["v_max_v"]) * mult_v
                j_mpp = float(pv["j_max_assinado_ma_cm2"])
                if destacar_quadrante_potencia and n_validas_pv == 1:
                    from matplotlib.patches import Rectangle  # noqa: PLC0415

                    rect = Rectangle(
                        (0.0, j_mpp),
                        v_mpp,
                        abs(j_mpp),
                        facecolor=cor,
                        alpha=0.10,
                        edgecolor="none",
                        zorder=2,
                    )
                    ax.add_patch(rect)

                ax.plot(
                    [0.0, v_mpp, v_mpp],
                    [j_mpp, j_mpp, 0.0],
                    linestyle=":",
                    color=cor,
                    linewidth=max(0.9, lw * 0.75),
                    alpha=0.8,
                    zorder=5 + idx,
                )
                ax.plot(
                    [v_mpp],
                    [j_mpp],
                    marker="*",
                    color=cor,
                    markeredgecolor="black",
                    markeredgewidth=0.65,
                    markersize=max(7.5, ms * 1.6),
                    linestyle="None",
                    label="MPP" if n_validas_pv == 1 else "",
                    zorder=8 + idx,
                )

        if limites_manuais is not None:
            ax.set_xlim(limites_manuais[0], limites_manuais[1])
            ax.set_ylim(limites_manuais[2], limites_manuais[3])

        if anotacoes:
            ax.text(
                0.04,
                0.94,
                "\n".join(anotacoes),
                transform=ax.transAxes,
                fontsize=max(8, int(cfg_plot.get("font_labels", 12)) - 1),
                verticalalignment="top",
            )

        aplicar_estilo_figura(
            fig,
            ax,
            cfg_plot,
            xlabel=xlabel,
            ylabel=ylabel,
            titulo=titulo,
            legenda_loc=legenda_loc,
            labelpad=7,
        )
        return fig
    except Exception:
        plt.close(fig)
        raise


def plotar_potencia_opv(
    series_opv: Sequence[Mapping[str, Any]],
    cfg_plot: Mapping[str, Any],
    *,
    xlabel: str = "Tensão, V (V)",
    ylabel: str = "Densidade de Potência, P (mW/cm²)",
    titulo: Optional[str] = None,
    unid_v: str = "V",
    destacar_mpp: bool = True,
    limites_manuais: Optional[Tuple[float, float, float, float]] = None,
    legenda_loc: str = "best",
) -> Figure:
    """Plota curvas de densidade de potência `P × V` no 4º quadrante para séries OPV válidas."""
    series_validas = [item for item in (series_opv or ()) if item.get("pv", {}).get("valido_pv")]
    if not series_validas:
        raise ValueError("Nenhuma curva com geração de potência fotovoltaica válida para plotar P×V.")
    if unid_v not in UNIDADES_TENSAO:
        raise ValueError(f"Unidade de tensão desconhecida: '{unid_v}'.")

    mult_v = UNIDADES_TENSAO[unid_v]
    curvas_pv: List[Tuple[Mapping[str, Any], np.ndarray, np.ndarray, float, float]] = []
    for item in series_validas:
        pv = item["pv"]
        v_ord = np.asarray(pv["v_ordenado"], dtype=float)
        p_ord = np.asarray(pv["potencia_mw_cm2"], dtype=float)
        v_oc = float(pv["v_oc_v"])
        v_max_v = float(pv["v_max_v"])
        p_max_val = float(pv["p_max_mw_cm2"])

        mask_q4 = (v_ord >= 0.0) & (v_ord <= v_oc)
        v_q4 = v_ord[mask_q4]
        p_q4 = np.clip(p_ord[mask_q4], 0.0, None)
        if len(v_q4) == 0 or v_q4[0] > 1e-12:
            v_q4 = np.concatenate(([0.0], v_q4))
            p_q4 = np.concatenate(([0.0], p_q4))
        if v_q4[-1] < v_oc - 1e-12:
            v_q4 = np.concatenate((v_q4, [v_oc]))
            p_q4 = np.concatenate((p_q4, [0.0]))

        # Garante que o vértice analítico do MPP pertença à curva traçada (mesmo em varreduras esparsas)
        if np.isfinite(v_max_v) and np.isfinite(p_max_val) and not np.any(np.abs(v_q4 - v_max_v) <= 1e-9):
            pos = int(np.searchsorted(v_q4, v_max_v))
            v_q4 = np.insert(v_q4, pos, v_max_v)
            p_q4 = np.insert(p_q4, pos, p_max_val)

        curvas_pv.append((item, v_q4 * mult_v, p_q4, v_max_v * mult_v, p_max_val))

    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.0))),
        dpi=150,
    )
    try:
        lw, ms = estilo_serie_cfg(cfg_plot)

        for idx, (item, x_q4, p_q4, v_mpp, p_mpp) in enumerate(curvas_pv):
            cor = str(item.get("color") or cor_da_paleta(idx, cfg_plot))
            marcador = str(item.get("marcador") or _MARCADORES_SERIE[idx % len(_MARCADORES_SERIE)])
            rotulo = str(item.get("label") or item.get("nome_canonico") or f"Série {idx + 1}")

            ax.plot(
                x_q4,
                p_q4,
                linestyle="-",
                marker=marcador,
                color=cor,
                linewidth=lw,
                markersize=max(3.0, ms * 0.72),
                label=rotulo,
                zorder=3 + idx,
            )

            if destacar_mpp:
                ax.plot(
                    [v_mpp],
                    [p_mpp],
                    marker="*",
                    color=cor,
                    markeredgecolor="black",
                    markeredgewidth=0.65,
                    markersize=max(7.5, ms * 1.6),
                    linestyle="None",
                    zorder=8 + idx,
                )

        if limites_manuais is not None:
            ax.set_xlim(limites_manuais[0], limites_manuais[1])
            ax.set_ylim(limites_manuais[2], limites_manuais[3])

        aplicar_estilo_figura(
            fig,
            ax,
            cfg_plot,
            xlabel=xlabel,
            ylabel=ylabel,
            titulo=titulo,
            legenda_loc=legenda_loc,
            labelpad=7,
        )
        return fig
    except Exception:
        plt.close(fig)
        raise
