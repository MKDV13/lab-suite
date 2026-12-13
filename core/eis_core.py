# -*- coding: utf-8 -*-
"""
core/eis_core.py
Núcleo científico puro (zero chamadas Streamlit) para Análise Quantitativa de EIS:
  1. Leitura e normalização de CSV/tabelas EIS (múltiplos dialetos/encodings, mapeamento
     automático de colunas f, Z', Z'', |Z|, fase e inferência de metadados pelo nome do arquivo).
  2. Validação de consistência causal Kramers-Kronig (Linear KK / circuito Voigt linearizado
     com seleção automática pelo critério μ de Schönleber ou número fixo de elementos).
  3. Ajuste de Circuito Equivalente (EEC) via `scipy.optimize.least_squares` com chutes
     iniciais automáticos, erro padrão via matriz Jacobiana (SVD), χ² reduzido,
     capacitância efetiva (Hsu-Mansfeld & Brug) e frequência de relaxação.
  4. Visualizações OriginPro (Nyquist separado por amostra sem duplicar legendas, Bode
     comparativo com ticks homogêneos, e diagnóstico de resíduos KK/ajuste).
  5. Exportação em memória (.csv + pacote único .zip respeitando `cfg_plot`).
"""

from __future__ import annotations

import re
import zipfile
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.optimize import least_squares
from scipy.signal import find_peaks, savgol_filter

from core.estilo import (
    aplicar_estilo_origin,
    formatar_eixo_freq_bode,
    legenda_origin,
    nova_figura_origin,
)
from core.parsers import (
    OpcoesParser,
    ResultadoLeituraTabela,
    converter_serie_float,
    decodificar_bytes_seguro,
    fundir_unidades_cabecalho,
    ler_arquivo_cientifico,
    split_linha_candidato,
)
from core.presets_export import (
    PALETAS_CORES,
    PacoteExportacaoZip,
    aplicar_preset_cfg,
    cor_da_paleta,
    dataframe_para_csv_bytes,
    estilo_serie_cfg,
    figura_para_bytes,
    nome_seguro_arquivo,
)


# ==============================================================================
# CONSTANTES E DEFINIÇÕES DE MODELOS
# ==============================================================================
MODELOS_EEC: "OrderedDict[str, Dict[str, Any]]" = OrderedDict(
    [
        (
            "randles_c",
            {
                "rotulo": "R_s + (R_1 || C_1) — Randles ideal",
                "curto": "Rs + (R1||C1)",
                "parametros": ("R_s", "R_1", "C_1"),
                "unidades": {"R_s": "Ω", "R_1": "Ω", "C_1": "F"},
            },
        ),
        (
            "randles_cpe",
            {
                "rotulo": "R_s + (R_1 || CPE_1) — Randles com CPE",
                "curto": "Rs + (R1||CPE1)",
                "parametros": ("R_s", "R_1", "Q_1", "n_1"),
                "unidades": {"R_s": "Ω", "R_1": "Ω", "Q_1": "S·sⁿ", "n_1": "adim."},
            },
        ),
        (
            "two_arcs_cpe",
            {
                "rotulo": "R_s + (R_1 || CPE_1) + (R_2 || CPE_2) — Dois arcos (filme + interface)",
                "curto": "Rs + (R1||CPE1) + (R2||CPE2)",
                "parametros": ("R_s", "R_1", "Q_1", "n_1", "R_2", "Q_2", "n_2"),
                "unidades": {
                    "R_s": "Ω",
                    "R_1": "Ω",
                    "Q_1": "S·sⁿ",
                    "n_1": "adim.",
                    "R_2": "Ω",
                    "Q_2": "S·sⁿ",
                    "n_2": "adim.",
                },
            },
        ),
    ]
)

MODOS_PESO_EEC: Tuple[str, ...] = ("modulus", "unitario", "escala_max")
ROTULOS_PESO_EEC: Dict[str, str] = {
    "modulus": "Modulus (1 / |Z|)",
    "unitario": "Unitário (sem ponderação)",
    "escala_max": "Escala máxima (1 / |Z|_max)",
}

PALETA_EIS: Tuple[str, ...] = PALETAS_CORES["origin_classico"]
MARCADORES_EIS: Tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "<", ">")

UNIDADES_EIS_EEC: Dict[str, str] = {
    "Z_real_alta_freq": "Ω",
    "Z_real_max": "Ω",
    "minus_Z_imag_pico": "Ω",
    "f_pico": "Hz",
    "R_s": "Ω",
    "R_1": "Ω",
    "C_1": "F",
    "Q_1": "S·sⁿ",
    "n_1": "adim.",
    "C_eff_HM_1": "F",
    "C_eff_Brug_1": "F",
    "f_c_1": "Hz",
    "R_2": "Ω",
    "Q_2": "S·sⁿ",
    "n_2": "adim.",
    "C_eff_HM_2": "F",
    "C_eff_Brug_2": "F",
    "f_c_2": "Hz",
    "R_total_DC": "Ω",
    "chi2_red": "adim.",
    "erro_rms_fit_pct": "%",
    "kk_rms_total_pct": "%",
    "kk_rms_re_pct": "%",
    "kk_rms_im_pct": "%",
    "kk_max_residuo_pct": "%",
    "kk_frac_fora_pct": "%",
    "kk_mu": "adim.",
}


# ==============================================================================
# ESTRUTURAS DE DADOS
# ==============================================================================
@dataclass
class MetadadosEIS:
    """Metadados experimentais extraídos do nome do arquivo (editáveis na UI)."""

    arquivo: str
    amostra: str
    condicao: str = "Padrão"
    tensao_amplitude: str = ""
    data_iso: Optional[str] = None


@dataclass
class EspectroEIS:
    """Espectro EIS lido, normalizado em Ω e Hz, com convenção consistente de -Z''."""

    df: pd.DataFrame
    metadados: MetadadosEIS
    leitura_meta: ResultadoLeituraTabela
    colunas_mapeadas: Dict[str, Optional[str]]
    sinal_zim_invertido: bool
    avisos: List[str] = field(default_factory=list)


@dataclass
class ResultadoKK:
    """Resultado do teste linear de Kramers-Kronig via circuito Voigt."""

    freq: np.ndarray
    z_kk: np.ndarray
    residuo_re_pct: np.ndarray
    residuo_im_pct: np.ndarray
    tolerancia_pct: float
    mascara_fora_tolerancia: np.ndarray
    n_pontos_fora: int
    frac_fora_pct: float
    rms_re_pct: float
    rms_im_pct: float
    rms_total_pct: float
    max_abs_residuo_pct: float
    pseudo_chi2: float
    n_elementos_voigt: int
    mu: float
    valido: bool
    taus: np.ndarray
    avisos: List[str] = field(default_factory=list)


@dataclass
class ResultadoAjusteEEC:
    """Resultado do ajuste não linear por mínimos quadrados (CNLS) de um circuito equivalente."""

    modelo: str
    rotulo_modelo: str
    modo_peso: str
    convergiu: bool
    mensagem_otimizador: str
    parametros: Dict[str, float]
    erros_padrao: Dict[str, float]
    erros_rel_pct: Dict[str, float]
    chi2_red: float
    erro_rms_pct: float
    dof: int
    jacobiana_singular: bool
    cond_jacobiana: float
    c_eff_hm: Dict[str, float]
    c_eff_brug: Dict[str, float]
    freq_relaxacao: Dict[str, float]
    freq: np.ndarray
    z_calc: np.ndarray
    residuo_re_pct: np.ndarray
    residuo_im_pct: np.ndarray
    chutes_iniciais: Dict[str, float]
    avisos: List[str] = field(default_factory=list)


@dataclass
class AnaliseEspectroEIS:
    """Pacote completo (espectro normalizado + validação KK + ajuste EEC + métricas)."""

    espectro: EspectroEIS
    kk: ResultadoKK
    ajuste: Optional[ResultadoAjusteEEC]
    metricas_espectrais: Dict[str, float]
    avisos: List[str] = field(default_factory=list)


# ==============================================================================
# 1. INFERÊNCIA DE METADADOS E LEITURA / NORMALIZAÇÃO DE CSV EIS
# ==============================================================================
_RE_DATA = re.compile(r"(?<!\d)(20\d{2})[-_.]?(\d{2})[-_.]?(\d{2})(?!\d)")
_RE_TENSAO = re.compile(
    r"^(?:(?:ac|dc|vdc|vac|bias|amp|ampl|amplitude|ocp|voc)[_-]*)?"
    r"(?:[+-]?\d+(?:[.,]\d+)?(?:mv(?:rms|pp|p)?|v(?:rms|pp|p)?|mvac|vac|mvdc|vdc)|ocp|voc)$",
    re.IGNORECASE,
)
_RE_CONCENTRACAO = re.compile(r"^\d+(?:[.,]\d+)?(?:ppm|ppb|%|rh)$", re.IGNORECASE)
_RE_RH = re.compile(r"^rh\d+(?:[.,]\d+)?%?$", re.IGNORECASE)
_TOKENS_TECNICA_EIS = {
    "eis",
    "eec",
    "kk",
    "solartron",
    "zplot",
    "zview",
    "nyquist",
    "bode",
    "impedancia",
    "impedância",
    "impedance",
    "freq",
    "sweep",
    "csv",
}
_TOKENS_CONDICAO = {
    "antes",
    "before",
    "pre",
    "pré",
    "inicial",
    "init",
    "baseline",
    "base",
    "seco",
    "dry",
    "durante",
    "during",
    "exposto",
    "exposicao",
    "exposição",
    "exp",
    "pos",
    "pós",
    "after",
    "post",
    "recuperacao",
    "recuperação",
    "rec",
    "recovery",
    "purga",
    "purge",
    "n2",
    "o2",
    "ar",
    "air",
    "umidade",
    "umido",
    "úmido",
    "humidity",
    "humid",
    "nh3",
    "h2s",
    "no2",
    "no",
    "co2",
    "co",
    "h2",
    "ch4",
    "etanol",
    "ethanol",
    "acetona",
    "acetone",
    "metanol",
    "methanol",
    "cov",
    "vocs",
    "on",
    "off",
}


def inferir_metadados_arquivo(nome_arquivo: str) -> MetadadosEIS:
    """
    Infere amostra, condição/gás e tensão/amplitude a partir do nome do arquivo.
    Sempre devolve valores limpos e seguros para edição posterior na interface.
    """
    nome_limpo = str(nome_arquivo or "").replace("\\", "/").split("/")[-1]
    stem = nome_limpo.rsplit(".", 1)[0] if "." in nome_limpo else nome_limpo
    stem = stem.strip() or "Espectro_EIS"

    data_iso: Optional[str] = None
    m_data = _RE_DATA.search(stem)
    if m_data:
        try:
            yy, mm, dd = int(m_data.group(1)), int(m_data.group(2)), int(m_data.group(3))
            if 1 <= mm <= 12 and 1 <= dd <= 31:
                data_iso = f"{yy:04d}-{mm:02d}-{dd:02d}"
                stem_sem_data = (stem[: m_data.start()] + "_" + stem[m_data.end() :]).strip("_")
            else:
                stem_sem_data = stem
        except ValueError:
            stem_sem_data = stem
    else:
        stem_sem_data = stem

    tokens = [t for t in re.split(r"[\s_\-]+", stem_sem_data) if t]
    cond_tokens: List[str] = []
    tensao_tokens: List[str] = []
    amostra_tokens: List[str] = []

    for tok in tokens:
        t_low = tok.casefold()
        if t_low in _TOKENS_TECNICA_EIS:
            continue
        if _RE_TENSAO.match(tok):
            tensao_tokens.append(tok)
        elif t_low in _TOKENS_CONDICAO or _RE_CONCENTRACAO.match(tok) or _RE_RH.match(tok):
            cond_tokens.append(tok)
        else:
            amostra_tokens.append(tok)

    amostra = "_".join(amostra_tokens).strip()
    if not amostra:
        # Se tudo foi classificado como condição/técnica, preserva o stem original limpo como fallback.
        amostra = re.sub(r"\s+", " ", stem_sem_data or stem).strip() or "Amostra_1"

    condicao = " ".join(cond_tokens).strip() or "Padrão"
    tensao = " ".join(tensao_tokens).strip()

    return MetadadosEIS(
        arquivo=nome_limpo or "espectro.csv",
        amostra=amostra,
        condicao=condicao,
        tensao_amplitude=tensao,
        data_iso=data_iso,
    )


def _limpar_aspas_externas(texto: str) -> str:
    """Remove apenas um par externo correspondente de aspas, preservando Z' e Z'' intactos."""
    s = str(texto).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        return s[1:-1].strip()
    return s


def recuperar_colunas_brutas(
    conteudo_bytes: bytes,
    res: ResultadoLeituraTabela,
    opcoes: Optional[OpcoesParser],
) -> List[str]:
    """
    Recupera os nomes originais do cabeçalho sem corromper apóstrofos finais como Z' e Z''.
    (core/parsers.py aplica `.strip(\"'\")` nos nomes, convertendo `Z'` e `Z''` em `Z` e `Z_2`).
    """
    cols_atual = [str(c) for c in res.df.columns]
    if not res.tem_cabecalho or not cols_atual:
        return cols_atual

    opts = opcoes or OpcoesParser()
    texto, _ = decodificar_bytes_seguro(conteudo_bytes, opts.encoding)
    linhas = texto.splitlines()
    if not (0 <= res.linha_inicio_dados < len(linhas)):
        return cols_atual

    fatia = [l for l in linhas[res.linha_inicio_dados :] if l.strip()]
    if len(fatia) < 2:
        return cols_atual

    linha_hdr = fatia[0]
    toks_dados = split_linha_candidato(fatia[1], res.sep_usado)
    if toks_dados and toks_dados[-1] == "":
        toks_dados = toks_dados[:-1]
    n_dados = len(toks_dados)

    toks_hdr = split_linha_candidato(linha_hdr, res.sep_usado)
    if toks_hdr and toks_hdr[-1] == "":
        toks_hdr = toks_hdr[:-1]

    fundido = fundir_unidades_cabecalho(toks_hdr, n_dados)
    nomes_brutos: Optional[List[str]] = None
    if fundido is not None:
        nomes_brutos = fundido
    elif len(toks_hdr) >= 2 and abs(len(toks_hdr) - n_dados) <= 1:
        nomes_brutos = toks_hdr
    else:
        for sh in (",", ";", "\t", r"\s+"):
            if sh == res.sep_usado:
                continue
            th = split_linha_candidato(linha_hdr, sh)
            if th and th[-1] == "":
                th = th[:-1]
            th_adj = fundir_unidades_cabecalho(th, n_dados) or th
            if len(th_adj) >= 2 and abs(len(th_adj) - n_dados) <= 2:
                nomes_brutos = th_adj
                break

    if not nomes_brutos:
        return cols_atual

    # Limpa apenas aspas externas pareadas e deduplica mantendo compatibilidade posicional.
    limpos: List[str] = []
    vistos: Dict[str, int] = {}
    for idx_c, raw in enumerate(nomes_brutos):
        nome = _limpar_aspas_externas(raw)
        if not nome or nome.lower().startswith("unnamed"):
            nome = f"Col_{idx_c + 1}"
        if nome in vistos:
            vistos[nome] += 1
            nome = f"{nome}_{vistos[nome]}"
        else:
            vistos[nome] = 1
        limpos.append(nome)

    if len(limpos) == len(cols_atual):
        return limpos
    if len(limpos) > len(cols_atual):
        # Caso típico: colunas vazias extras no fim foram podadas por ler_arquivo_cientifico.
        return limpos[: len(cols_atual)]
    return cols_atual


def escala_frequencia_header(nome_col: str) -> float:
    if re.search(r"(?<![a-zA-Z])ghz(?![a-zA-Z])", nome_col, re.IGNORECASE):
        return 1e9
    if re.search(r"(?<![a-zA-Z])MHz(?![a-zA-Z])", nome_col):
        return 1e6
    if re.search(r"(?<![a-zA-Z])khz(?![a-zA-Z])", nome_col, re.IGNORECASE):
        return 1e3
    if re.search(r"(?<![a-zA-Z])mHz(?![a-zA-Z])", nome_col):
        return 1e-3
    return 1.0


def escala_impedancia_header(nome_col: str) -> float:
    if re.search(r"(?<![a-zA-Z])[tT](?:ohm|[ωΩ\u2126])(?![a-zA-Z])", nome_col, re.IGNORECASE):
        return 1e12
    if re.search(r"(?<![a-zA-Z])[gG](?:ohm|[ωΩ\u2126])(?![a-zA-Z])", nome_col, re.IGNORECASE):
        return 1e9
    if re.search(r"(?<![a-zA-Z])M(?:ohm|Ohm|OHM|[Ω\u2126])(?![a-zA-Z])", nome_col):
        return 1e6
    if re.search(r"(?<![a-zA-Z])[kK](?:ohm|Ohm|OHM|[Ω\u2126])(?![a-zA-Z])", nome_col):
        return 1e3
    if re.search(r"(?<![a-zA-Z])m(?:ohm|Ohm|OHM|[Ω\u2126])(?![a-zA-Z])", nome_col):
        return 1e-3
    return 1.0


def eh_coluna_zim(nome_col: str) -> bool:
    low = nome_col.lower().strip()
    if "cap" in low:
        return False
    return any(
        tok in low
        for tok in (
            "z''",
            'z"',
            "z''(b)",
            "-z''",
            '-z"',
            "zim",
            "z_im",
            "z_imag",
            "zimag",
            "minus_z_imag",
            "neg_zim",
            "im(z)",
            "imag",
            "z2",
        )
    )


def eh_coluna_zre(nome_col: str) -> bool:
    low = nome_col.lower().strip()
    if "cap" in low or eh_coluna_zim(nome_col):
        return False
    if any(
        tok in low
        for tok in ("z'(a)", "z'", "zre", "z_re", "z_real", "zreal", "re(z)", "impedance real", "real", "z1")
    ):
        return True
    return low in {"zr", "z_r"}


def eh_coluna_freq(nome_col: str) -> bool:
    low = nome_col.lower().strip()
    if any(tok in low for tok in ("freq", "frequ", "hz")):
        return True
    return bool(re.match(r"^f(?:\s*[\(\[].*[\)\]])?$", low))


def eh_coluna_zmod(nome_col: str) -> bool:
    low = nome_col.lower().strip()
    if eh_coluna_zim(nome_col) or eh_coluna_zre(nome_col):
        return False
    if any(tok in low for tok in ("|z|", "zmod", "z_mod", "zmag", "z_mag", "abs(z)", "mod", "mag")):
        return True
    return low in {"z", "z (ohm)", "z (ω)", "impedance"}


def eh_coluna_phase(nome_col: str) -> bool:
    low = nome_col.lower().strip()
    return any(tok in low for tok in ("phase", "theta", "fase", "phi", "ang", "θ"))


_recuperar_colunas_brutas = recuperar_colunas_brutas
_escala_frequencia_header = escala_frequencia_header
_escala_impedancia_header = escala_impedancia_header
_eh_coluna_zim = eh_coluna_zim
_eh_coluna_zre = eh_coluna_zre
_eh_coluna_freq = eh_coluna_freq
_eh_coluna_zmod = eh_coluna_zmod
_eh_coluna_phase = eh_coluna_phase


def _mapear_colunas_eis(
    cols: Sequence[str],
    df_num: pd.DataFrame,
    mapeamento_manual: Optional[Dict[str, Optional[str]]] = None,
) -> Dict[str, Optional[str]]:
    """Mapeia colunas de frequência, Z', Z'', |Z| e fase em um DataFrame EIS."""
    manual = mapeamento_manual or {}
    col_f = manual.get("Freq") if manual.get("Freq") in cols else None
    col_zr = manual.get("Z_real") if manual.get("Z_real") in cols else None
    col_zi = manual.get("Z_imag") if manual.get("Z_imag") in cols else None
    col_mod = manual.get("Z_mod") if manual.get("Z_mod") in cols else None
    col_phase = manual.get("Phase") if manual.get("Phase") in cols else None

    for c in cols:
        if col_f is None and _eh_coluna_freq(c):
            col_f = c
        if col_zi is None and _eh_coluna_zim(c):
            col_zi = c
        if col_zr is None and _eh_coluna_zre(c):
            col_zr = c
        if col_mod is None and _eh_coluna_zmod(c):
            col_mod = c
        if col_phase is None and _eh_coluna_phase(c):
            col_phase = c

    # Garante que Z' e Z'' nunca apontem para a mesma coluna.
    if col_zr is not None and col_zr == col_zi:
        col_zr = None

    # Fallback para arquivos sem cabeçalho explícito ou com nomes genéricos (Col_1, ...).
    if col_f is None and len(cols) >= 3:
        if len(cols) >= 12 and df_num[cols[4]].notna().sum() >= 3:
            col_f = cols[4]
        else:
            for cand in cols:
                s_c = df_num[cand].dropna().to_numpy(dtype=float)
                if len(s_c) >= 4 and np.all(s_c > 0):
                    diffs = np.diff(np.log10(s_c))
                    monotona = (np.mean(diffs <= 1e-6) >= 0.90) or (np.mean(diffs >= -1e-6) >= 0.90)
                    span_dec = float(np.log10(np.max(s_c) / np.min(s_c)))
                    if monotona and span_dec >= 1.0:
                        col_f = cand
                        break
            if col_f is None:
                col_f = cols[0]

    if col_zr is None and col_zi is None and (col_mod is None or col_phase is None):
        if len(cols) >= 12:
            col_zr, col_zi = cols[10], cols[11]
        elif len(cols) >= 6 and col_f == cols[0]:
            rest = [c for c in cols if c != col_f and df_num[c].notna().sum() >= 3]
            if len(rest) >= 2:
                col_zr, col_zi = rest[0], rest[1]
        elif len(cols) >= 6:
            col_zr, col_zi = cols[4], cols[5]
        elif len(cols) >= 3:
            rest = [c for c in cols if c != col_f and df_num[c].notna().sum() >= 3]
            if len(rest) >= 2:
                col_zr, col_zi = rest[0], rest[1]

    return {
        "Freq": col_f,
        "Z_real": col_zr,
        "Z_imag": col_zi,
        "Z_mod": col_mod,
        "Phase": col_phase,
    }


def ler_csv_eis(
    conteudo_bytes: bytes,
    nome_arquivo: str = "espectro.csv",
    *,
    opcoes: Optional[OpcoesParser] = None,
    inverter_sinal_zim: Optional[bool] = None,
    mapeamento_manual: Optional[Dict[str, Optional[str]]] = None,
) -> EspectroEIS:
    """
    Lê um arquivo CSV/tabular de EIS em memória, normaliza unidades (Hz, Ω),
    aplica convenção consistente de -Z'' (quadrante capacitivo em -Z'' > 0)
    e infere metadados do nome do arquivo.
    """
    if not conteudo_bytes or not conteudo_bytes.strip():
        raise ValueError(f"Arquivo '{nome_arquivo}' está vazio.")

    res = ler_arquivo_cientifico(conteudo_bytes, opcoes=opcoes)
    if res.df.empty:
        raise ValueError(f"Arquivo '{nome_arquivo}' não contém tabela numérica reconhecível.")

    cols_brutas = _recuperar_colunas_brutas(conteudo_bytes, res, opcoes)
    df_txt = res.df.copy()
    if len(cols_brutas) == len(df_txt.columns):
        df_txt.columns = cols_brutas

    dec = res.decimal_usado
    df_num = pd.DataFrame({c: converter_serie_float(df_txt[c], decimal=dec) for c in df_txt.columns})
    mapa = _mapear_colunas_eis(list(df_txt.columns), df_num, mapeamento_manual=mapeamento_manual)

    col_f = mapa["Freq"]
    col_zr = mapa["Z_real"]
    col_zi = mapa["Z_imag"]
    col_mod = mapa["Z_mod"]
    col_phase = mapa["Phase"]

    if col_f is None:
        raise ValueError(f"Coluna de frequência (Hz) não identificada em '{nome_arquivo}'.")

    freq_vals = df_num[col_f].to_numpy(dtype=float) * _escala_frequencia_header(col_f)
    avisos: List[str] = []
    sinal_invertido = False

    if col_zr is not None and col_zi is not None:
        zr_vals = df_num[col_zr].to_numpy(dtype=float) * _escala_impedancia_header(col_zr)
        zi_vals = df_num[col_zi].to_numpy(dtype=float) * _escala_impedancia_header(col_zi)

        col_zi_low = col_zi.strip().lower()
        header_negativo = (
            col_zi_low.startswith("-")
            or "minus_z_imag" in col_zi_low
            or "neg_zim" in col_zi_low
        )
        validos_zi = zi_vals[np.isfinite(zi_vals)]
        maioria_positiva = bool(len(validos_zi) > 0 and float(np.median(validos_zi)) > 0.0)

        if inverter_sinal_zim is True:
            zi_vals = -zi_vals
            sinal_invertido = True
        elif inverter_sinal_zim is None and (header_negativo or maioria_positiva):
            zi_vals = -zi_vals
            sinal_invertido = True
            if maioria_positiva and not header_negativo:
                avisos.append(
                    f"Sinal de '{col_zi}' invertido automaticamente para manter -Z'' > 0 no quadrante capacitivo."
                )
    elif col_mod is not None and col_phase is not None:
        mod_vals = df_num[col_mod].to_numpy(dtype=float) * _escala_impedancia_header(col_mod)
        phase_raw = df_num[col_phase].to_numpy(dtype=float)
        if re.search(r"(?<![a-zA-Z])rad(?:ianos?|ians?)?(?![a-zA-Z])", col_phase.lower()):
            rad_vals = phase_raw
        else:
            rad_vals = np.deg2rad(phase_raw)
        header_negativo = col_phase.strip().startswith("-")
        if header_negativo:
            rad_vals = -rad_vals
            sinal_invertido = True

        zr_vals = mod_vals * np.cos(rad_vals)
        zi_vals = mod_vals * np.sin(rad_vals)
        validos_zi = zi_vals[np.isfinite(zi_vals)]
        maioria_positiva = bool(len(validos_zi) > 0 and float(np.median(validos_zi)) > 0.0)
        if inverter_sinal_zim is True:
            zi_vals = -zi_vals
            sinal_invertido = True
        elif inverter_sinal_zim is None and maioria_positiva and not header_negativo:
            zi_vals = -zi_vals
            sinal_invertido = True
    else:
        raise ValueError(
            f"Colunas de impedância (Z' e Z'', ou |Z| e Fase) não identificadas em '{nome_arquivo}'."
        )

    out = pd.DataFrame(
        {
            "Freq": freq_vals,
            "Z_real": zr_vals,
            "Z_imag": zi_vals,
        }
    )
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["Freq", "Z_real", "Z_imag"])
    out = out[out["Freq"] > 0.0]

    # Remove frequências exatamente duplicadas mantendo a ordem de aquisição antes de ordenar.
    if out["Freq"].duplicated().any():
        n_dup = int(out["Freq"].duplicated().sum())
        out = out.drop_duplicates(subset=["Freq"], keep="first")
        avisos.append(f"{n_dup} frequência(s) duplicada(s) removida(s) durante a normalização.")

    out = out.sort_values("Freq", ascending=False).reset_index(drop=True)
    if len(out) < 3:
        raise ValueError(
            f"Apenas {len(out)} ponto(s) válido(s) com Freq > 0 em '{nome_arquivo}' (mínimo: 3)."
        )

    out["minus_Z_imag"] = -out["Z_imag"]
    out["Z_mod"] = np.hypot(out["Z_real"], out["Z_imag"])
    out["Phase_deg"] = np.rad2deg(np.arctan2(out["Z_imag"], out["Z_real"]))

    metadados = inferir_metadados_arquivo(nome_arquivo)
    return EspectroEIS(
        df=out,
        metadados=metadados,
        leitura_meta=res,
        colunas_mapeadas=mapa,
        sinal_zim_invertido=sinal_invertido,
        avisos=avisos,
    )


# ==============================================================================
# 2. VALIDAÇÃO KRAMERS-KRONIG LINEAR (CIRCUITO VOIGT LINEARIZADO)
# ==============================================================================
def _resolver_voigt_linear(
    w: np.ndarray,
    z_exp: np.ndarray,
    taus: np.ndarray,
    pesos: np.ndarray,
    incluir_indutancia: bool,
    incluir_capacitancia: bool,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    Resolve o problema linear ponderado do circuito Voigt:
      Z(w) = R0 + j*w*L + 1/(j*w*C0) + sum_k R_k / (1 + j*w*tau_k)
    Retorna (z_kk, mu_schonleber, coefs_R_voigt).
    """
    n_pts = len(w)
    m = len(taus)
    w_min = float(np.min(w))
    w_max = float(np.max(w))

    cols_re: List[np.ndarray] = [np.ones(n_pts, dtype=float)]
    cols_im: List[np.ndarray] = [np.zeros(n_pts, dtype=float)]

    if incluir_indutancia:
        cols_re.append(np.zeros(n_pts, dtype=float))
        cols_im.append(w / w_max)
    if incluir_capacitancia:
        cols_re.append(np.zeros(n_pts, dtype=float))
        cols_im.append(-w_min / w)

    idx_voigt_ini = len(cols_re)
    log_w = np.log(w)
    for tau in taus:
        if tau > 0.0 and np.isfinite(tau):
            log_wt = log_w + float(np.log(tau))
            re_col = np.ones_like(w)
            im_col = np.zeros_like(w)
            mask_mid = np.abs(log_wt) <= 100.0
            mask_hi = log_wt > 100.0
            mask_lo = log_wt < -100.0
            if np.any(mask_mid):
                wt_m = np.exp(log_wt[mask_mid])
                denom_m = 1.0 + wt_m * wt_m
                re_col[mask_mid] = 1.0 / denom_m
                im_col[mask_mid] = -wt_m / denom_m
            if np.any(mask_hi):
                inv_wt_h = np.exp(-np.minimum(log_wt[mask_hi], 700.0))
                re_col[mask_hi] = inv_wt_h * inv_wt_h
                im_col[mask_hi] = -inv_wt_h
            if np.any(mask_lo):
                wt_l = np.exp(np.maximum(log_wt[mask_lo], -700.0))
                im_col[mask_lo] = -wt_l
        else:
            wt = w * tau
            denom = 1.0 + wt * wt
            re_col = 1.0 / denom
            im_col = -wt / denom
        cols_re.append(re_col)
        cols_im.append(im_col)

    a_re = np.column_stack(cols_re) / pesos[:, None]
    a_im = np.column_stack(cols_im) / pesos[:, None]
    a_mat = np.vstack([a_re, a_im])
    b_vec = np.concatenate([z_exp.real / pesos, z_exp.imag / pesos])

    x, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=1e-12)
    z_re_kk = np.column_stack(cols_re) @ x
    z_im_kk = np.column_stack(cols_im) @ x
    z_kk = z_re_kk + 1j * z_im_kk

    r_voigt = x[idx_voigt_ini : idx_voigt_ini + m]
    soma_pos = float(np.sum(np.abs(r_voigt[r_voigt >= 0.0])))
    soma_neg = float(np.sum(np.abs(r_voigt[r_voigt < 0.0])))
    if soma_pos <= 1e-15:
        mu = 0.0
    else:
        mu = float(1.0 - (soma_neg / soma_pos))
    return z_kk, mu, r_voigt


def validar_kramers_kronig(
    freq: Sequence[float],
    z_real: Sequence[float],
    z_imag: Sequence[float],
    *,
    tolerancia_pct: float = 2.0,
    n_elementos: Optional[int] = None,
    mu_limite: float = 0.85,
    incluir_indutancia: bool = True,
    incluir_capacitancia: bool = True,
) -> ResultadoKK:
    """
    Executa a validação de consistência espectral Kramers-Kronig (Linear KK / Boukamp-Schönleber)
    utilizando elementos R-C Voigt com constantes de tempo distribuídas logaritmicamente.
    """
    tol = float(tolerancia_pct)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("`tolerancia_pct` deve ser um número finito e maior que zero.")

    f = np.asarray(freq, dtype=float)
    zr = np.asarray(z_real, dtype=float)
    zi = np.asarray(z_imag, dtype=float)

    mask = np.isfinite(f) & (f > 0.0) & np.isfinite(2.0 * np.pi * f) & np.isfinite(zr) & np.isfinite(zi)
    f, zr, zi = f[mask], zr[mask], zi[mask]
    if len(f) < 4:
        raise ValueError("São necessários pelo menos 4 pontos válidos para validação Kramers-Kronig.")
    n_unicas = int(len(np.unique(f)))
    if n_unicas < 4:
        raise ValueError("São necessárias pelo menos 4 frequências distintas para validação Kramers-Kronig.")

    ordem = np.argsort(f)[::-1]
    f, zr, zi = f[ordem], zr[ordem], zi[ordem]
    w = 2.0 * np.pi * f
    z_exp = zr + 1j * zi
    z_mod = np.hypot(zr, zi)
    z_max_bruto = float(np.max(z_mod))
    if z_max_bruto <= 1e-15:
        raise ValueError("Impedância identicamente nula: não é possível validar Kramers-Kronig.")
    z_max = max(1e-15, z_max_bruto)
    pesos = np.maximum(z_mod, 1e-12 * z_max)

    w_min, w_max = float(np.min(w)), float(np.max(w))
    log_tau_min = -float(np.log10(w_max))
    log_tau_max = -float(np.log10(w_min))
    avisos: List[str] = []

    n_extra = 1 + int(incluir_indutancia) + int(incluir_capacitancia)
    m_max = max(2, min(n_unicas - 1, 2 * n_unicas - n_extra - 1, 45))

    def _grade_taus(m_elem: int) -> np.ndarray:
        if m_elem <= 1:
            return np.array([10.0 ** (0.5 * (log_tau_min + log_tau_max))], dtype=float)
        return np.logspace(log_tau_min, log_tau_max, int(m_elem))

    if n_elementos is not None:
        m_escolhido = max(2, min(int(n_elementos), m_max))
        taus = _grade_taus(m_escolhido)
        z_kk, mu, _ = _resolver_voigt_linear(w, z_exp, taus, pesos, incluir_indutancia, incluir_capacitancia)
    else:
        decadas = max(0.5, float(np.log10(w_max) - np.log10(w_min)))
        m_min = min(max(3, int(round(1.5 * decadas))), m_max)
        melhor_valido: Optional[Tuple[int, np.ndarray, np.ndarray, float, float]] = None
        melhor_geral: Optional[Tuple[int, np.ndarray, np.ndarray, float, float]] = None

        for m_cand in range(m_min, m_max + 1):
            taus_c = _grade_taus(m_cand)
            z_c, mu_c, _ = _resolver_voigt_linear(w, z_exp, taus_c, pesos, incluir_indutancia, incluir_capacitancia)
            res_c = np.concatenate([(z_exp.real - z_c.real) / pesos, (z_exp.imag - z_c.imag) / pesos])
            rms_c = float(np.sqrt(np.mean(res_c ** 2)) * 100.0)

            if melhor_geral is None or (mu_c > melhor_geral[3] and rms_c <= melhor_geral[4] * 1.5):
                melhor_geral = (m_cand, taus_c, z_c, mu_c, rms_c)

            if mu_c >= mu_limite:
                melhor_valido = (m_cand, taus_c, z_c, mu_c, rms_c)
            elif melhor_valido is not None and m_cand >= max(m_min + 2, int(round(3.0 * decadas))):
                break

        escolhido = melhor_valido if melhor_valido is not None else melhor_geral
        assert escolhido is not None
        m_escolhido, taus, z_kk, mu, _ = escolhido
        if melhor_valido is None:
            avisos.append(
                f"Critério μ de Schönleber ({mu:.2f} < {mu_limite:.2f}) sugere possível sobre-parametrização ou dados ruidosos/não lineares."
            )

    residuo_re_pct = ((z_exp.real - z_kk.real) / pesos) * 100.0
    residuo_im_pct = ((z_exp.imag - z_kk.imag) / pesos) * 100.0

    mascara_fora = (np.abs(residuo_re_pct) > tol) | (np.abs(residuo_im_pct) > tol)
    n_fora = int(np.sum(mascara_fora))
    frac_fora = float((n_fora / len(f)) * 100.0)

    rms_re = float(np.sqrt(np.mean(residuo_re_pct ** 2)))
    rms_im = float(np.sqrt(np.mean(residuo_im_pct ** 2)))
    rms_total = float(np.sqrt(0.5 * (rms_re ** 2 + rms_im ** 2)))
    max_abs = float(max(np.max(np.abs(residuo_re_pct)), np.max(np.abs(residuo_im_pct))))
    pseudo_chi2 = float(
        np.sum(((z_exp.real - z_kk.real) / pesos) ** 2 + ((z_exp.imag - z_kk.imag) / pesos) ** 2)
    )
    valido = n_fora == 0

    if not valido:
        avisos.append(
            f"KK: {n_fora}/{len(f)} ponto(s) ({frac_fora:.1f}%) excedem a tolerância de ±{tol:.2f}%."
        )

    return ResultadoKK(
        freq=f,
        z_kk=z_kk,
        residuo_re_pct=residuo_re_pct,
        residuo_im_pct=residuo_im_pct,
        tolerancia_pct=tol,
        mascara_fora_tolerancia=mascara_fora,
        n_pontos_fora=n_fora,
        frac_fora_pct=frac_fora,
        rms_re_pct=rms_re,
        rms_im_pct=rms_im,
        rms_total_pct=rms_total,
        max_abs_residuo_pct=max_abs,
        pseudo_chi2=pseudo_chi2,
        n_elementos_voigt=int(m_escolhido),
        mu=float(mu),
        valido=valido,
        taus=taus,
        avisos=avisos,
    )


# ==============================================================================
# 3. CIRCUITOS EQUIVALENTES (EEC), CHUTES INICIAIS E AJUSTE CNLS
# ==============================================================================
def _jw_potencia(w: np.ndarray, n: float) -> np.ndarray:
    """Calcula (j*w)^n de forma numericamente estável para w > 0 e 0 < n <= 1."""
    angulo = 0.5 * np.pi * n
    return (w ** n) * (np.cos(angulo) + 1j * np.sin(angulo))


def calcular_impedancia_modelo(
    freq: Sequence[float],
    modelo: str,
    params: Mapping[str, float],
) -> np.ndarray:
    """Avalia a impedância complexa Z(f) em Ohms para uma das topologias EEC suportadas."""
    if modelo not in MODELOS_EEC:
        raise ValueError(f"Modelo EEC desconhecido: '{modelo}'. Opções: {list(MODELOS_EEC)}.")

    f = np.asarray(freq, dtype=float)
    w = 2.0 * np.pi * f

    if modelo == "randles_c":
        rs = float(params["R_s"])
        r1 = float(params["R_1"])
        c1 = float(params["C_1"])
        return rs + r1 / (1.0 + 1j * w * r1 * c1)

    if modelo == "randles_cpe":
        rs = float(params["R_s"])
        r1 = float(params["R_1"])
        q1 = float(params["Q_1"])
        n1 = float(params["n_1"])
        return rs + r1 / (1.0 + r1 * q1 * _jw_potencia(w, n1))

    # two_arcs_cpe: R_s + (R_1 || CPE_1) + (R_2 || CPE_2)
    rs = float(params["R_s"])
    r1 = float(params["R_1"])
    q1 = float(params["Q_1"])
    n1 = float(params["n_1"])
    r2 = float(params["R_2"])
    q2 = float(params["Q_2"])
    n2 = float(params["n_2"])
    z1 = r1 / (1.0 + r1 * q1 * _jw_potencia(w, n1))
    z2 = r2 / (1.0 + r2 * q2 * _jw_potencia(w, n2))
    return rs + z1 + z2


def calcular_capacitancia_efetiva(
    r: float,
    q: float,
    n: float,
    rs: float = 0.0,
) -> Tuple[float, float]:
    """
    Calcula a capacitância efetiva (Farads) a partir de um elemento (R || CPE):
      - Hsu-Mansfeld: C_HM = Q^(1/n) * R^((1 - n)/n)
      - Brug:         C_Brug = Q^(1/n) * (R_s^-1 + R^-1)^((n - 1)/n)
    """
    if r <= 0.0 or q <= 0.0 or n <= 0.0 or not (np.isfinite(r) and np.isfinite(q) and np.isfinite(n)):
        return float("nan"), float("nan")
    if abs(n - 1.0) < 1e-12:
        return float(q), float(q)
    c_hm = float((q ** (1.0 / n)) * (r ** ((1.0 - n) / n)))
    if rs > 1e-12 and np.isfinite(rs):
        inv_r = (1.0 / rs) + (1.0 / r)
        c_brug = float((q ** (1.0 / n)) * (inv_r ** ((n - 1.0) / n)))
    else:
        c_brug = float("nan")
    return c_hm, c_brug


def calcular_freq_relaxacao(r: float, q: float, n: float) -> float:
    """Frequência característica de relaxação f_c = 1 / (2π (R·Q)^(1/n)) em Hz."""
    if r <= 0.0 or q <= 0.0 or n <= 0.0 or not (np.isfinite(r) and np.isfinite(q) and np.isfinite(n)):
        return float("nan")
    rq = r * q
    if rq <= 0.0:
        return float("nan")
    return float(1.0 / (2.0 * np.pi * (rq ** (1.0 / n))))


def estimar_chutes_iniciais(
    freq: Sequence[float],
    z_real: Sequence[float],
    z_imag: Sequence[float],
    modelo: str,
) -> Dict[str, float]:
    """
    Calcula chutes iniciais fisicamente consistentes a partir das características do espectro:
      - R_s: Z' em alta frequência
      - R_i: diâmetro(s) estimado(s) no plano complexo
      - Q_i / C_i: posição de pico de -Z'' (e -Fase)
    """
    if modelo not in MODELOS_EEC:
        raise ValueError(f"Modelo EEC desconhecido: '{modelo}'.")

    f = np.asarray(freq, dtype=float)
    zr = np.asarray(z_real, dtype=float)
    zi = np.asarray(z_imag, dtype=float)

    ordem = np.argsort(f)  # crescente em f para find_peaks
    f_asc, zr_asc, zi_asc = f[ordem], zr[ordem], zi[ordem]
    mzi_asc = -zi_asc
    phase_asc = -np.rad2deg(np.arctan2(zi_asc, zr_asc))
    n_pts = len(f_asc)

    # R_s pela mediana dos pontos de maior frequência (final do array crescente)
    n_hf = min(3, max(1, n_pts // 10))
    rs_cand = float(np.median(zr_asc[-n_hf:]))
    rs_seed = max(1e-3, rs_cand)

    zr_lf = float(np.percentile(zr_asc[: max(2, min(4, n_pts))], 90))
    mzi_pos = np.maximum(0.0, mzi_asc)
    max_mzi = float(np.max(mzi_pos))
    r_diam = max(1e-2, zr_lf - rs_seed, 2.0 * max_mzi)

    win = min(9, n_pts if n_pts % 2 == 1 else n_pts - 1)
    if win >= 5:
        mzi_smooth = savgol_filter(mzi_pos, window_length=win, polyorder=2)
        ph_smooth = savgol_filter(np.maximum(0.0, phase_asc), window_length=win, polyorder=2)
    else:
        mzi_smooth = mzi_pos
        ph_smooth = np.maximum(0.0, phase_asc)

    idx_pk_main = int(np.argmax(mzi_smooth))
    f_pk = float(f_asc[idx_pk_main])

    # Depressão geométrica do arco: razão 2*(-Z''_max) / R_diam -> expoente n
    razao_dep = np.clip((2.0 * max(1e-12, float(mzi_smooth[idx_pk_main]))) / r_diam, 0.25, 0.995)
    n_est = float(np.clip((4.0 / np.pi) * np.arctan(razao_dep), 0.55, 0.96))

    if modelo == "randles_c":
        c1 = max(1e-15, 1.0 / (2.0 * np.pi * f_pk * r_diam))
        return {"R_s": rs_seed, "R_1": r_diam, "C_1": c1}

    if modelo == "randles_cpe":
        q1 = max(1e-15, 1.0 / (r_diam * ((2.0 * np.pi * f_pk) ** n_est)))
        return {"R_s": rs_seed, "R_1": r_diam, "Q_1": q1, "n_1": n_est}

    # two_arcs_cpe: procura até 2 picos no espectro suavizado
    dist_min = max(2, n_pts // 10)
    pks_mzi, _ = find_peaks(mzi_smooth, prominence=max(1e-12, 0.025 * max_mzi), distance=dist_min)
    pks_ph, _ = find_peaks(ph_smooth, prominence=2.5, distance=dist_min)

    if len(pks_mzi) >= 2:
        # Pega os dois picos mais proeminentes ordenados por frequência (índice maior = maior freq)
        pks_ord = sorted(pks_mzi.tolist(), key=lambda i: mzi_smooth[i], reverse=True)[:2]
        idx_lo, idx_hi = sorted(pks_ord)
        f_lo = float(f_asc[idx_lo])
        f_hi = float(f_asc[idx_hi])
        # Vale entre os dois picos divide aproximadamente R_1 (alta f) e R_2 (baixa f)
        if idx_hi - idx_lo >= 2:
            idx_vale = idx_lo + int(np.argmin(mzi_smooth[idx_lo : idx_hi + 1]))
            zr_vale = float(zr_asc[idx_vale])
            r1 = max(0.08 * r_diam, zr_vale - rs_seed)
            r2 = max(0.08 * r_diam, (rs_seed + r_diam) - zr_vale)
        else:
            r1 = 0.45 * r_diam
            r2 = 0.55 * r_diam
    elif len(pks_ph) >= 2:
        pks_ord = sorted(pks_ph.tolist(), key=lambda i: ph_smooth[i], reverse=True)[:2]
        idx_lo, idx_hi = sorted(pks_ord)
        f_lo = float(f_asc[idx_lo])
        f_hi = float(f_asc[idx_hi])
        r1 = 0.40 * r_diam
        r2 = 0.60 * r_diam
    else:
        f_hi = min(float(f_asc[-1]) * 0.4, f_pk * 4.0)
        f_lo = max(float(f_asc[0]) * 2.5, f_pk * 0.20)
        if f_hi <= f_lo:
            f_lo = float(np.percentile(f_asc, 25))
            f_hi = float(np.percentile(f_asc, 75))
        r1 = 0.40 * r_diam
        r2 = 0.60 * r_diam

    n1 = 0.85
    n2 = 0.85
    q1 = max(1e-15, 1.0 / (r1 * ((2.0 * np.pi * f_hi) ** n1)))
    q2 = max(1e-15, 1.0 / (r2 * ((2.0 * np.pi * f_lo) ** n2)))
    return {
        "R_s": rs_seed,
        "R_1": r1,
        "Q_1": q1,
        "n_1": n1,
        "R_2": r2,
        "Q_2": q2,
        "n_2": n2,
    }


def _empacotar_vetor_otimizacao(
    modelo: str,
    chutes: Mapping[str, float],
    *,
    z_max: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[bool]]:
    """Converte parâmetros físicos para espaço de otimização (ln para positivos, linear para n)."""
    nomes = list(MODELOS_EEC[modelo]["parametros"])
    u0: List[float] = []
    lb: List[float] = []
    ub: List[float] = []
    eh_log: List[bool] = []

    r_seeds = [
        float(chutes[nm])
        for nm in nomes
        if not (nm.startswith("n_") or nm.startswith("C_") or nm.startswith("Q_"))
        and np.isfinite(float(chutes[nm]))
        and float(chutes[nm]) > 0.0
    ]
    r_ref = max(r_seeds, default=0.0)
    if z_max is not None and np.isfinite(float(z_max)) and float(z_max) > 0.0:
        r_ref = max(r_ref, float(z_max))
    r_ub = max(1e11, 1e4 * r_ref)
    r_clip_hi = max(1e10, 0.5 * r_ub)

    for nome in nomes:
        val = float(chutes[nome])
        if nome.startswith("n_"):
            u0.append(float(np.clip(val, 0.25, 0.999)))
            lb.append(0.20)
            ub.append(1.00)
            eh_log.append(False)
        elif nome.startswith("C_") or nome.startswith("Q_"):
            v_clip = float(np.clip(val, 1e-15, 1.0))
            u0.append(float(np.log(v_clip)))
            lb.append(float(np.log(1e-16)))
            ub.append(float(np.log(10.0)))
            eh_log.append(True)
        else:  # R_s, R_1, R_2
            v_clip = float(np.clip(val, 1e-4, r_clip_hi))
            u0.append(float(np.log(v_clip)))
            lb.append(float(np.log(1e-6)))
            ub.append(float(np.log(r_ub)))
            eh_log.append(True)

    return np.asarray(u0, dtype=float), np.asarray(lb, dtype=float), np.asarray(ub, dtype=float), nomes, eh_log


def _desempacotar_vetor_otimizacao(
    u: np.ndarray,
    nomes: Sequence[str],
    eh_log: Sequence[bool],
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for val, nome, log_flag in zip(u, nomes, eh_log):
        out[nome] = float(np.exp(val)) if log_flag else float(val)
    return out


def _estimar_erros_jacobiana(
    jac: np.ndarray,
    u_opt: np.ndarray,
    nomes: Sequence[str],
    eh_log: Sequence[bool],
    params_opt: Mapping[str, float],
    chi2_red: float,
) -> Tuple[Dict[str, float], Dict[str, float], bool, float, List[str]]:
    """
    Calcula erros padrão a partir da matriz Jacobiana via SVD, detectando posto
    deficiente ou matriz singular sem lançar exceções.
    """
    n_p = len(nomes)
    erros_nan = {nome: float("nan") for nome in nomes}
    avisos: List[str] = []

    if jac is None or jac.ndim != 2 or jac.shape[1] != n_p or not np.all(np.isfinite(jac)):
        avisos.append("Matriz Jacobiana inválida ou não finita; erros padrão indisponíveis.")
        return dict(erros_nan), dict(erros_nan), True, float("inf"), avisos

    try:
        _, s, vt = np.linalg.svd(jac, full_matrices=False)
    except np.linalg.LinAlgError:
        avisos.append("Decomposição SVD da Jacobiana falhou; erros padrão indisponíveis.")
        return dict(erros_nan), dict(erros_nan), True, float("inf"), avisos

    s_max = float(s[0]) if len(s) else 0.0
    if s_max <= 0.0:
        avisos.append("Matriz Jacobiana nula (singular); parâmetros não identificáveis neste espectro.")
        return dict(erros_nan), dict(erros_nan), True, float("inf"), avisos

    tol = max(jac.shape) * np.finfo(float).eps * s_max
    s_min = float(s[-1]) if len(s) else 0.0
    cond = float(s_max / s_min) if s_min > 0.0 else float("inf")
    mascara_nulos = s <= tol
    posto_deficiente = bool(np.any(mascara_nulos))
    mal_condicionada = bool((not np.isfinite(cond)) or cond > 1e10)
    singular = posto_deficiente or mal_condicionada

    inv_s2 = np.where(~mascara_nulos, 1.0 / (s ** 2), 0.0)
    cov_u = (vt.T * inv_s2) @ vt * max(0.0, float(chi2_red))

    erros_padrao: Dict[str, float] = {}
    erros_rel_pct: Dict[str, float] = {}
    for j, (nome, log_flag) in enumerate(zip(nomes, eh_log)):
        no_espaco_nulo = posto_deficiente and bool(np.sum(vt[mascara_nulos, j] ** 2) > 1e-6)
        if no_espaco_nulo or not np.isfinite(cov_u[j, j]) or cov_u[j, j] < 0.0:
            se_theta = float("nan")
            rel = float("nan")
        else:
            se_u = float(np.sqrt(cov_u[j, j]))
            val = float(params_opt[nome])
            se_theta = float(val * se_u) if log_flag else se_u
            rel = float((se_theta / abs(val)) * 100.0) if abs(val) > 1e-30 else float("nan")
        erros_padrao[nome] = se_theta
        erros_rel_pct[nome] = rel

    if posto_deficiente:
        avisos.append(
            f"Matriz Jacobiana singular/posto deficiente (cond={cond:.2e}): erro padrão omitido para parâmetro(s) não identificável(is)."
        )
    elif mal_condicionada:
        avisos.append(
            f"Matriz Jacobiana mal condicionada (cond={cond:.2e}); incertezas dos parâmetros podem estar superestimadas."
        )

    return erros_padrao, erros_rel_pct, singular, cond, avisos


def _canonicalizar_dois_arcos(
    params: Dict[str, float],
    erros: Dict[str, float],
    erros_rel: Dict[str, float],
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """Garante ordenação canônica Arco 1 = alta frequência (f_c1 >= f_c2) no modelo de dois arcos."""
    fc1 = calcular_freq_relaxacao(params["R_1"], params["Q_1"], params["n_1"])
    fc2 = calcular_freq_relaxacao(params["R_2"], params["Q_2"], params["n_2"])
    if np.isfinite(fc1) and np.isfinite(fc2) and fc2 > fc1:
        p_out = dict(params)
        e_out = dict(erros)
        er_out = dict(erros_rel)
        for suf in ("R", "Q", "n"):
            k1, k2 = f"{suf}_1", f"{suf}_2"
            p_out[k1], p_out[k2] = p_out[k2], p_out[k1]
            e_out[k1], e_out[k2] = e_out[k2], e_out[k1]
            er_out[k1], er_out[k2] = er_out[k2], er_out[k1]
        return p_out, e_out, er_out
    return params, erros, erros_rel


def ajustar_circuito_equivalente(
    freq: Sequence[float],
    z_real: Sequence[float],
    z_imag: Sequence[float],
    modelo: str = "randles_cpe",
    *,
    modo_peso: str = "modulus",
    chutes_iniciais: Optional[Mapping[str, float]] = None,
    max_nfev: int = 4000,
) -> ResultadoAjusteEEC:
    """
    Ajusta um circuito equivalente aos dados experimentais via `scipy.optimize.least_squares` (TRF).
    Calcula automaticamente os chutes iniciais quando omitidos e extrai incertezas pela Jacobiana.
    """
    if modelo not in MODELOS_EEC:
        raise ValueError(f"Modelo EEC desconhecido: '{modelo}'. Opções: {list(MODELOS_EEC)}.")
    if modo_peso not in MODOS_PESO_EEC:
        raise ValueError(f"Modo de ponderação inválido: '{modo_peso}'. Opções: {MODOS_PESO_EEC}.")

    f = np.asarray(freq, dtype=float)
    zr = np.asarray(z_real, dtype=float)
    zi = np.asarray(z_imag, dtype=float)
    mask = np.isfinite(f) & (f > 0.0) & np.isfinite(zr) & np.isfinite(zi)
    f, zr, zi = f[mask], zr[mask], zi[mask]

    nomes = list(MODELOS_EEC[modelo]["parametros"])
    n_p = len(nomes)
    if len(f) < max(4, n_p) or (2 * len(f)) <= n_p:
        raise ValueError(
            f"Número insuficiente de pontos válidos ({len(f)}) para ajustar '{modelo}' ({n_p} parâmetros)."
        )
    if len(np.unique(f)) < 3:
        raise ValueError("São necessárias pelo menos 3 frequências distintas para ajustar o circuito equivalente.")

    ordem = np.argsort(f)[::-1]
    f, zr, zi = f[ordem], zr[ordem], zi[ordem]
    z_exp = zr + 1j * zi
    z_mod = np.hypot(zr, zi)
    z_max_bruto = float(np.max(z_mod))
    if z_max_bruto <= 1e-15:
        raise ValueError("Impedância identicamente nula: não é possível ajustar circuito equivalente.")
    z_max = max(1e-15, z_max_bruto)

    if chutes_iniciais is not None:
        for nm in nomes:
            if nm not in chutes_iniciais:
                raise ValueError(f"Chute inicial ausente para o parâmetro '{nm}'.")
            val_c = float(chutes_iniciais[nm])
            if not np.isfinite(val_c) or val_c <= 0.0:
                raise ValueError(f"Chute inicial inválido para '{nm}': {chutes_iniciais[nm]} (deve ser finito e > 0).")

    if modo_peso == "modulus":
        pesos = np.maximum(z_mod, 1e-9 * z_max)
    elif modo_peso == "escala_max":
        pesos = np.full(len(f), z_max, dtype=float)
    else:
        pesos = np.ones(len(f), dtype=float)

    chute_base = dict(chutes_iniciais) if chutes_iniciais is not None else estimar_chutes_iniciais(f, zr, zi, modelo)
    candidatos_chutes: List[Dict[str, float]] = [chute_base]

    if modelo == "two_arcs_cpe" and chutes_iniciais is None:
        f_min_v = float(np.min(f))
        f_max_v = float(np.max(f))
        lo1 = f_min_v * 1.5
        hi1 = f_max_v * 0.8
        if lo1 >= hi1:
            lo1, hi1 = f_min_v, f_max_v
        r_tot = chute_base["R_1"] + chute_base["R_2"]
        fc_a = calcular_freq_relaxacao(chute_base["R_1"], chute_base["Q_1"], chute_base["n_1"])
        fc_b = calcular_freq_relaxacao(chute_base["R_2"], chute_base["Q_2"], chute_base["n_2"])
        f_hi = max(fc_a, fc_b) if np.isfinite(fc_a) and np.isfinite(fc_b) else float(np.percentile(f, 75))
        f_lo = min(fc_a, fc_b) if np.isfinite(fc_a) and np.isfinite(fc_b) else float(np.percentile(f, 25))
        for frac1, mult_hi, mult_lo in ((0.25, 2.5, 0.4), (0.70, 0.5, 1.8)):
            r1_alt = max(1e-3, frac1 * r_tot)
            r2_alt = max(1e-3, (1.0 - frac1) * r_tot)
            f1_alt = float(np.clip(f_hi * mult_hi, lo1, hi1))
            lo2 = f_min_v * 1.2
            hi2 = f1_alt * 0.5
            if lo2 >= hi2:
                lo2 = f_min_v
                hi2 = max(f_min_v, min(f_max_v, f1_alt))
            f2_alt = float(np.clip(f_lo * mult_lo, lo2, hi2))
            candidatos_chutes.append(
                {
                    "R_s": chute_base["R_s"],
                    "R_1": r1_alt,
                    "Q_1": 1.0 / (r1_alt * ((2.0 * np.pi * f1_alt) ** 0.85)),
                    "n_1": 0.85,
                    "R_2": r2_alt,
                    "Q_2": 1.0 / (r2_alt * ((2.0 * np.pi * f2_alt) ** 0.85)),
                    "n_2": 0.85,
                }
            )

    def _empacotar_com_escala(mod_nome: str, ch: Mapping[str, float]):
        try:
            return _empacotar_vetor_otimizacao(mod_nome, ch, z_max=z_max)
        except TypeError:
            return _empacotar_vetor_otimizacao(mod_nome, ch)

    melhor_res = None
    melhor_chute = chute_base
    melhor_nomes: List[str] = nomes
    melhor_log: List[bool] = []
    ultimo_erro: Optional[BaseException] = None

    for idx_seed, chute in enumerate(candidatos_chutes):
        u0, lb, ub, nomes_u, eh_log = _empacotar_com_escala(modelo, chute)

        def _residuo(u: np.ndarray, _nomes=nomes_u, _log=eh_log) -> np.ndarray:
            p = _desempacotar_vetor_otimizacao(u, _nomes, _log)
            zc = calcular_impedancia_modelo(f, modelo, p)
            return np.concatenate([(zc.real - zr) / pesos, (zc.imag - zi) / pesos])

        try:
            res = least_squares(
                _residuo,
                u0,
                bounds=(lb, ub),
                method="trf",
                x_scale="jac",
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
                max_nfev=int(max_nfev),
            )
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            ultimo_erro = exc
            continue

        if melhor_res is None or res.cost < melhor_res.cost:
            melhor_res = res
            melhor_chute = chute
            melhor_nomes = nomes_u
            melhor_log = eh_log

        dof_tmp = max(1, 2 * len(f) - n_p)
        chi2_tmp = float(2.0 * res.cost / dof_tmp)
        if idx_seed == 0 and res.success and chi2_tmp <= 1e-4:
            break

    if melhor_res is None:
        raise RuntimeError(f"Ajuste CNLS falhou para todas as sementes iniciais: {ultimo_erro}")

    u_opt = melhor_res.x
    params_opt = _desempacotar_vetor_otimizacao(u_opt, melhor_nomes, melhor_log)
    z_calc = calcular_impedancia_modelo(f, modelo, params_opt)

    dof = max(1, 2 * len(f) - n_p)
    chi2_red = float(np.sum(melhor_res.fun ** 2) / dof)

    erros_padrao, erros_rel, singular, cond_jac, avisos = _estimar_erros_jacobiana(
        melhor_res.jac, u_opt, melhor_nomes, melhor_log, params_opt, chi2_red
    )

    convergiu = bool(melhor_res.success)
    if not np.all(np.isfinite(z_calc)) or not np.isfinite(chi2_red):
        convergiu = False
        avisos.append("Impedância calculada ou χ² contém valores não finitos.")
    elif not convergiu:
        avisos.append(f"Otimizador não atingiu critério completo de convergência: {melhor_res.message}")

    # Checa parâmetros encostados nos limites
    _, lb_chk, ub_chk, _, _ = _empacotar_com_escala(modelo, melhor_chute)
    no_limite = [
        nm
        for nm, val_u, lo, hi in zip(melhor_nomes, u_opt, lb_chk, ub_chk)
        if np.isclose(val_u, lo, atol=1e-5) or np.isclose(val_u, hi, atol=1e-5)
    ]
    if no_limite:
        avisos.append(f"Parâmetro(s) próximo(s) do limite numérico: {', '.join(no_limite)}.")

    if modelo == "two_arcs_cpe":
        params_opt, erros_padrao, erros_rel = _canonicalizar_dois_arcos(params_opt, erros_padrao, erros_rel)

    # Capacitância efetiva e frequência característica de relaxação
    c_eff_hm: Dict[str, float] = {}
    c_eff_brug: Dict[str, float] = {}
    freq_relax: Dict[str, float] = {}
    rs_val = float(params_opt["R_s"])

    if modelo == "randles_c":
        c1 = float(params_opt["C_1"])
        r1 = float(params_opt["R_1"])
        c_eff_hm["1"] = c1
        c_eff_brug["1"] = c1
        freq_relax["1"] = calcular_freq_relaxacao(r1, c1, 1.0)
    elif modelo == "randles_cpe":
        r1 = float(params_opt["R_1"])
        q1 = float(params_opt["Q_1"])
        n1 = float(params_opt["n_1"])
        hm1, br1 = calcular_capacitancia_efetiva(r1, q1, n1, rs=rs_val)
        c_eff_hm["1"] = hm1
        c_eff_brug["1"] = br1
        freq_relax["1"] = calcular_freq_relaxacao(r1, q1, n1)
    else:
        r1, q1, n1 = float(params_opt["R_1"]), float(params_opt["Q_1"]), float(params_opt["n_1"])
        r2, q2, n2 = float(params_opt["R_2"]), float(params_opt["Q_2"]), float(params_opt["n_2"])
        hm1, br1 = calcular_capacitancia_efetiva(r1, q1, n1, rs=rs_val)
        hm2, br2 = calcular_capacitancia_efetiva(r2, q2, n2, rs=rs_val + r1)
        c_eff_hm["1"], c_eff_brug["1"] = hm1, br1
        c_eff_hm["2"], c_eff_brug["2"] = hm2, br2
        freq_relax["1"] = calcular_freq_relaxacao(r1, q1, n1)
        freq_relax["2"] = calcular_freq_relaxacao(r2, q2, n2)

    denom_pct = np.maximum(z_mod, 1e-12 * z_max)
    res_re_pct = ((z_exp.real - z_calc.real) / denom_pct) * 100.0
    res_im_pct = ((z_exp.imag - z_calc.imag) / denom_pct) * 100.0
    erro_rms_pct = float(np.sqrt(0.5 * (np.mean(res_re_pct ** 2) + np.mean(res_im_pct ** 2))))

    return ResultadoAjusteEEC(
        modelo=modelo,
        rotulo_modelo=str(MODELOS_EEC[modelo]["rotulo"]),
        modo_peso=modo_peso,
        convergiu=convergiu,
        mensagem_otimizador=str(melhor_res.message),
        parametros=params_opt,
        erros_padrao=erros_padrao,
        erros_rel_pct=erros_rel,
        chi2_red=chi2_red,
        erro_rms_pct=erro_rms_pct,
        dof=dof,
        jacobiana_singular=singular,
        cond_jacobiana=cond_jac,
        c_eff_hm=c_eff_hm,
        c_eff_brug=c_eff_brug,
        freq_relaxacao=freq_relax,
        freq=f,
        z_calc=z_calc,
        residuo_re_pct=res_re_pct,
        residuo_im_pct=res_im_pct,
        chutes_iniciais=dict(melhor_chute),
        avisos=avisos,
    )


def analisar_espectro_eis(
    espectro: EspectroEIS,
    *,
    modelo: str = "randles_cpe",
    tolerancia_kk_pct: float = 2.0,
    modo_peso: str = "modulus",
    faixa_log_f: Optional[Tuple[float, float]] = None,
    incluir_indutancia_kk: bool = True,
    incluir_capacitancia_kk: bool = True,
) -> AnaliseEspectroEIS:
    """
    Executa o fluxo completo para um espectro: recorte opcional de frequência,
    métricas espectrais diretas, validação Kramers-Kronig e ajuste EEC com isolamento de erro.
    """
    df = espectro.df
    if not df["Freq"].is_monotonic_decreasing:
        df_ord = df.sort_values("Freq", ascending=False, kind="mergesort").reset_index(drop=True)
    else:
        df_ord = df

    if faixa_log_f is not None:
        lf = np.log10(df_ord["Freq"].to_numpy(dtype=float))
        lo, hi = float(min(faixa_log_f)), float(max(faixa_log_f))
        df_uso = df_ord[(lf >= lo - 1e-6) & (lf <= hi + 1e-6)].reset_index(drop=True)
        if len(df_uso) < 4:
            raise ValueError(
                f"Faixa log10(f) [{lo:.2f}, {hi:.2f}] deixou apenas {len(df_uso)} ponto(s) (mínimo: 4)."
            )
        espectro_uso = EspectroEIS(
            df=df_uso,
            metadados=espectro.metadados,
            leitura_meta=espectro.leitura_meta,
            colunas_mapeadas=dict(espectro.colunas_mapeadas),
            sinal_zim_invertido=espectro.sinal_zim_invertido,
            avisos=list(espectro.avisos),
        )
    else:
        df_uso = df_ord
        espectro_uso = (
            espectro
            if df_ord is df
            else EspectroEIS(
                df=df_uso,
                metadados=espectro.metadados,
                leitura_meta=espectro.leitura_meta,
                colunas_mapeadas=dict(espectro.colunas_mapeadas),
                sinal_zim_invertido=espectro.sinal_zim_invertido,
                avisos=list(espectro.avisos),
            )
        )

    idx_hf = int(df_uso["Freq"].idxmax())
    idx_pk = int(df_uso["minus_Z_imag"].idxmax())
    metricas_espectrais = {
        "Z_real_alta_freq": float(df_uso.loc[idx_hf, "Z_real"]),
        "Z_real_max": float(df_uso["Z_real"].max()),
        "minus_Z_imag_pico": float(df_uso.loc[idx_pk, "minus_Z_imag"]),
        "f_pico": float(df_uso.loc[idx_pk, "Freq"]),
    }

    f_arr = df_uso["Freq"].to_numpy(dtype=float)
    zr_arr = df_uso["Z_real"].to_numpy(dtype=float)
    zi_arr = df_uso["Z_imag"].to_numpy(dtype=float)

    kk = validar_kramers_kronig(
        f_arr,
        zr_arr,
        zi_arr,
        tolerancia_pct=tolerancia_kk_pct,
        incluir_indutancia=incluir_indutancia_kk,
        incluir_capacitancia=incluir_capacitancia_kk,
    )

    avisos = list(espectro_uso.avisos) + list(kk.avisos)
    ajuste: Optional[ResultadoAjusteEEC] = None
    try:
        ajuste = ajustar_circuito_equivalente(
            f_arr,
            zr_arr,
            zi_arr,
            modelo=modelo,
            modo_peso=modo_peso,
        )
        avisos.extend(ajuste.avisos)
    except Exception as exc:  # noqa: BLE001 - falha no ajuste não aborta KK nem o lote inteiro
        avisos.append(f"Ajuste EEC ({modelo}) falhou: {type(exc).__name__}: {exc}")

    return AnaliseEspectroEIS(
        espectro=espectro_uso,
        kk=kk,
        ajuste=ajuste,
        metricas_espectrais=metricas_espectrais,
        avisos=avisos,
    )


def _sanear_escalar_registro(valor: Any) -> Any:
    """Converte floats não-finitos (NaN/inf) em None antes de publicar no registro central."""
    if isinstance(valor, bool) or valor is None or isinstance(valor, str):
        return valor
    if isinstance(valor, (int, np.integer)):
        return int(valor)
    if isinstance(valor, (float, np.floating)):
        fval = float(valor)
        return fval if np.isfinite(fval) else None
    return valor


def metricas_para_registro(analise: AnaliseEspectroEIS) -> Dict[str, Any]:
    """Extrai dicionário plano de escalares compatível com `core/resultados.py`."""
    m: Dict[str, Any] = dict(analise.metricas_espectrais)
    kk = analise.kk
    m.update(
        {
            "kk_valido": bool(kk.valido),
            "kk_n_fora": int(kk.n_pontos_fora),
            "kk_frac_fora_pct": float(kk.frac_fora_pct),
            "kk_rms_re_pct": float(kk.rms_re_pct),
            "kk_rms_im_pct": float(kk.rms_im_pct),
            "kk_rms_total_pct": float(kk.rms_total_pct),
            "kk_max_residuo_pct": float(kk.max_abs_residuo_pct),
            "kk_mu": float(kk.mu),
            "kk_n_voigt": int(kk.n_elementos_voigt),
        }
    )
    aj = analise.ajuste
    if aj is not None:
        m["modelo_eec"] = aj.modelo
        m["eec_convergiu"] = bool(aj.convergiu)
        m["eec_jacobiana_singular"] = bool(aj.jacobiana_singular)
        m["chi2_red"] = float(aj.chi2_red)
        m["erro_rms_fit_pct"] = float(aj.erro_rms_pct)
        for nome, val in aj.parametros.items():
            m[nome] = float(val)
        r_tot = float(aj.parametros.get("R_s", 0.0)) + float(aj.parametros.get("R_1", 0.0)) + float(aj.parametros.get("R_2", 0.0))
        m["R_total_DC"] = r_tot
        if "1" in aj.c_eff_hm:
            m["C_eff_HM_1"] = float(aj.c_eff_hm["1"])
            m["C_eff_Brug_1"] = float(aj.c_eff_brug["1"])
            m["f_c_1"] = float(aj.freq_relaxacao["1"])
        if "2" in aj.c_eff_hm:
            m["C_eff_HM_2"] = float(aj.c_eff_hm["2"])
            m["C_eff_Brug_2"] = float(aj.c_eff_brug["2"])
            m["f_c_2"] = float(aj.freq_relaxacao["2"])
    return {k: _sanear_escalar_registro(v) for k, v in m.items()}


# ==============================================================================
# 4. VISUALIZAÇÃO ORIGINPRO (NYQUIST POR AMOSTRA, BODE E RESÍDUOS)
# ==============================================================================
def _cor(idx: int, cfg_plot: Optional[Mapping[str, Any]] = None) -> str:
    return cor_da_paleta(idx, cfg_plot)


def _marcador(idx: int) -> str:
    return MARCADORES_EIS[idx % len(MARCADORES_EIS)]


def rotulo_unico_condicoes(analises: Sequence[AnaliseEspectroEIS], incluir_amostra: bool = False) -> List[str]:
    """Gera rótulos únicos sem duplicidade na legenda."""
    bases: List[str] = []
    for a in analises:
        meta = a.espectro.metadados
        cond = meta.condicao.strip() or "Padrão"
        if meta.tensao_amplitude.strip():
            cond_full = f"{cond} ({meta.tensao_amplitude.strip()})"
        else:
            cond_full = cond
        if incluir_amostra:
            bases.append(f"{meta.amostra} — {cond_full}")
        else:
            bases.append(cond_full)

    contagem = Counter(bases)
    finais: List[str] = []
    usados: Dict[str, int] = {}
    for base, a in zip(bases, analises):
        cand = base
        if contagem[base] > 1:
            cand = f"{base} [{a.espectro.metadados.arquivo}]"
        if cand in usados:
            usados[cand] += 1
            cand = f"{cand} ({usados[cand]})"
        else:
            usados[cand] = 1
        finais.append(cand)
    return finais


_rotulo_unico_condicoes = rotulo_unico_condicoes


def calcular_limites_nyquist(
    analises: Sequence[AnaliseEspectroEIS],
    *,
    margem: float = 0.08,
    incluir_zero: bool = True,
    aspecto_1_1: bool = True,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Calcula limites consistentes (xlim, ylim) cobrindo dados experimentais e ajustes."""
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for a in analises:
        df = a.espectro.df
        xs.append(df["Z_real"].to_numpy(dtype=float))
        ys.append(df["minus_Z_imag"].to_numpy(dtype=float))
        if a.ajuste is not None:
            xs.append(a.ajuste.z_calc.real)
            ys.append(-a.ajuste.z_calc.imag)

    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)
    x_min = float(np.nanmin(x_all))
    x_max = float(np.nanmax(x_all))
    y_min = float(np.nanmin(y_all))
    y_max = float(np.nanmax(y_all))

    if incluir_zero:
        x_min = min(0.0, x_min)
        y_min = min(0.0, y_min)

    dx = max(1e-6, x_max - x_min)
    dy = max(1e-6, y_max - y_min)

    x_lo = x_min - (0.04 * dx if x_min < 0.0 else 0.0)
    x_hi = x_max + margem * dx
    y_lo = y_min - (0.04 * dy if y_min < 0.0 else 0.0)
    y_hi = y_max + margem * dy

    if aspecto_1_1:
        span = max(x_hi - x_lo, y_hi - y_lo)
        x_hi = x_lo + span
        y_hi = y_lo + span

    return (x_lo, x_hi), (y_lo, y_hi)


def plotar_nyquist_por_amostra(
    amostra: str,
    analises_da_amostra: Sequence[AnaliseEspectroEIS],
    cfg_plot: dict,
    *,
    aspecto_1_1: bool = True,
    limites_eixos: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
    mostrar_ajuste: bool = True,
    titulo: Optional[str] = None,
    rotulos_custom: Optional[Sequence[str]] = None,
    cores_custom: Optional[Sequence[str]] = None,
) -> Figure:
    """
    Gera gráfico de Nyquist exclusivo para UMA amostra, sobrepondo apenas suas condições
    (dados experimentais em marcadores + ajuste EEC em linha contínua, sem duplicar legenda).
    """
    if not analises_da_amostra:
        raise ValueError(f"Nenhum espectro disponível para a amostra '{amostra}'.")

    fig, ax = nova_figura_origin(cfg_plot, "Z' (Ω)", "-Z'' (Ω)", labelpad=7)
    try:
        rotulos = _rotulo_unico_condicoes(analises_da_amostra, incluir_amostra=False)
        handles_legenda: List[Line2D] = []
        lw_fit, ms_exp = estilo_serie_cfg(cfg_plot)

        for idx, (analise, rotulo) in enumerate(zip(analises_da_amostra, rotulos)):
            rotulo_eff = (
                str(rotulos_custom[idx]).strip()
                if (rotulos_custom is not None and idx < len(rotulos_custom) and str(rotulos_custom[idx]).strip())
                else rotulo
            )
            cor = (
                str(cores_custom[idx]).strip()
                if (cores_custom is not None and idx < len(cores_custom) and str(cores_custom[idx]).strip())
                else _cor(idx, cfg_plot)
            )
            mk = _marcador(idx)
            df = analise.espectro.df
            ax.plot(
                df["Z_real"].to_numpy(dtype=float),
                df["minus_Z_imag"].to_numpy(dtype=float),
                linestyle="none",
                marker=mk,
                markersize=ms_exp,
                markerfacecolor=cor,
                markeredgecolor=cor,
                zorder=3,
                label="_nolegend_",
            )

            tem_curva_fit = False
            if mostrar_ajuste and analise.ajuste is not None:
                f_arr = analise.ajuste.freq
                f_denso = np.logspace(np.log10(float(np.min(f_arr))), np.log10(float(np.max(f_arr))), 200)
                z_denso = calcular_impedancia_modelo(f_denso, analise.ajuste.modelo, analise.ajuste.parametros)
                ax.plot(
                    z_denso.real,
                    -z_denso.imag,
                    linestyle="-",
                    color=cor,
                    linewidth=lw_fit,
                    zorder=4,
                    label="_nolegend_",
                )
                tem_curva_fit = True

            handles_legenda.append(
                Line2D(
                    [0],
                    [0],
                    color=cor,
                    marker=mk,
                    markersize=ms_exp,
                    linestyle="-" if tem_curva_fit else "none",
                    linewidth=lw_fit if tem_curva_fit else 0.0,
                    label=rotulo_eff,
                )
            )

        xlim, ylim = limites_eixos or calcular_limites_nyquist(
            analises_da_amostra, aspecto_1_1=aspecto_1_1
        )
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        if ylim[0] < 0.0:
            ax.axhline(0.0, color="black", linewidth=0.75, linestyle="--", zorder=1)
        if aspecto_1_1:
            ax.set_aspect("equal", adjustable="box")

        ax.set_title(
            titulo.strip() if (titulo and titulo.strip()) else f"Nyquist — {amostra}",
            fontsize=int(cfg_plot.get("font_labels", 12)),
            pad=8,
        )
        legenda_origin(ax, cfg_plot, loc="best", handles=handles_legenda)
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def gerar_figuras_nyquist_por_amostra(
    analises: Sequence[AnaliseEspectroEIS],
    cfg_plot: dict,
    *,
    aspecto_1_1: bool = True,
    unificar_limites: bool = False,
    mostrar_ajuste: bool = True,
    rotulos_custom: Optional[Mapping[str, str]] = None,
    cores_custom: Optional[Mapping[str, str]] = None,
) -> "OrderedDict[str, Figure]":
    """Agrupa espectros estritamente por amostra e gera um Nyquist separado por amostra."""
    chaves_todas = _rotulo_unico_condicoes(analises, incluir_amostra=True)
    por_amostra: "OrderedDict[str, List[Tuple[str, AnaliseEspectroEIS]]]" = OrderedDict()
    for ch, a in zip(chaves_todas, analises):
        am = a.espectro.metadados.amostra.strip() or "Amostra"
        por_amostra.setdefault(am, []).append((ch, a))

    limites_globais = (
        calcular_limites_nyquist(analises, aspecto_1_1=aspecto_1_1)
        if unificar_limites and analises
        else None
    )
    figuras: "OrderedDict[str, Figure]" = OrderedDict()
    try:
        for am, pares_grupo in por_amostra.items():
            chaves_gr = [ch for ch, _ in pares_grupo]
            grupo = [a for _, a in pares_grupo]
            rot_gr = [str(rotulos_custom.get(ch, "")).strip() for ch in chaves_gr] if rotulos_custom else None
            cor_gr = [str(cores_custom.get(ch, "")).strip() for ch in chaves_gr] if cores_custom else None
            figuras[am] = plotar_nyquist_por_amostra(
                am,
                grupo,
                cfg_plot,
                aspecto_1_1=aspecto_1_1,
                limites_eixos=limites_globais,
                mostrar_ajuste=mostrar_ajuste,
                rotulos_custom=rot_gr,
                cores_custom=cor_gr,
            )
        return figuras
    except Exception:
        for fig_aberta in figuras.values():
            plt.close(fig_aberta)
        raise


def plotar_bode_comparativo(
    analises: Sequence[AnaliseEspectroEIS],
    cfg_plot: dict,
    *,
    mostrar_ajuste: bool = True,
    notacao_potencia_freq: bool = True,
    titulo: Optional[str] = None,
    rotulos_custom: Optional[Sequence[str]] = None,
    cores_custom: Optional[Sequence[str]] = None,
) -> Figure:
    """
    Gera diagrama de Bode comparativo (|Z| e -Fase vs. log f) para múltiplas
    amostras/condições selecionadas, com formatação numérica homogênea nos ticks.
    """
    if not analises:
        raise ValueError("Nenhum espectro selecionado para o diagrama de Bode.")

    fig_w = float(cfg_plot.get("fig_w", 7.8))
    fig_h = float(cfg_plot.get("fig_h", 5.5)) * 1.25
    fig, (ax_mod, ax_ph) = plt.subplots(2, 1, figsize=(fig_w, fig_h), dpi=150, sharex=True)
    try:
        rotulos = _rotulo_unico_condicoes(analises, incluir_amostra=True)
        handles_legenda: List[Line2D] = []
        lw_fit, ms_exp = estilo_serie_cfg(cfg_plot)

        for idx, (analise, rotulo) in enumerate(zip(analises, rotulos)):
            rotulo_eff = (
                str(rotulos_custom[idx]).strip()
                if (rotulos_custom is not None and idx < len(rotulos_custom) and str(rotulos_custom[idx]).strip())
                else rotulo
            )
            cor = (
                str(cores_custom[idx]).strip()
                if (cores_custom is not None and idx < len(cores_custom) and str(cores_custom[idx]).strip())
                else _cor(idx, cfg_plot)
            )
            mk = _marcador(idx)
            df = analise.espectro.df
            f_exp = df["Freq"].to_numpy(dtype=float)

            ax_mod.plot(
                f_exp,
                df["Z_mod"].to_numpy(dtype=float),
                linestyle="none",
                marker=mk,
                markersize=max(3.2, ms_exp - 0.5),
                color=cor,
                zorder=3,
                label="_nolegend_",
            )
            ax_ph.plot(
                f_exp,
                -df["Phase_deg"].to_numpy(dtype=float),
                linestyle="none",
                marker=mk,
                markersize=max(3.2, ms_exp - 0.5),
                color=cor,
                zorder=3,
                label="_nolegend_",
            )

            tem_fit = False
            if mostrar_ajuste and analise.ajuste is not None:
                f_arr = analise.ajuste.freq
                f_denso = np.logspace(np.log10(float(np.min(f_arr))), np.log10(float(np.max(f_arr))), 200)
                z_denso = calcular_impedancia_modelo(f_denso, analise.ajuste.modelo, analise.ajuste.parametros)
                ax_mod.plot(f_denso, np.abs(z_denso), "-", color=cor, linewidth=lw_fit, zorder=4, label="_nolegend_")
                ax_ph.plot(
                    f_denso,
                    -np.rad2deg(np.angle(z_denso)),
                    "-",
                    color=cor,
                    linewidth=lw_fit,
                    zorder=4,
                    label="_nolegend_",
                )
                tem_fit = True

            handles_legenda.append(
                Line2D(
                    [0],
                    [0],
                    color=cor,
                    marker=mk,
                    markersize=max(3.5, ms_exp - 0.3),
                    linestyle="-" if tem_fit else "none",
                    linewidth=lw_fit if tem_fit else 0.0,
                    label=rotulo_eff,
                )
            )

        font_labels = int(cfg_plot.get("font_labels", 12))
        usar_virgula = bool(cfg_plot.get("usar_virgula", True))

        ax_mod.set_yscale("log")
        ax_mod.set_ylabel("|Z| (Ω)", fontsize=font_labels, labelpad=6)
        ax_ph.set_ylabel("-Fase (°)", fontsize=font_labels, labelpad=6)
        ax_ph.set_xlabel("Frequência (Hz)", fontsize=font_labels, labelpad=6)

        aplicar_estilo_origin(ax_mod, cfg_plot, log_x=True, log_y=True)
        ax_mod.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=10))
        ax_mod.yaxis.set_major_formatter(ticker.LogFormatterMathtext(base=10.0))

        aplicar_estilo_origin(ax_ph, cfg_plot, log_x=True, log_y=False)
        formatar_eixo_freq_bode(ax_ph, usar_virgula=usar_virgula, notacao_potencia=notacao_potencia_freq)
        formatar_eixo_freq_bode(ax_mod, usar_virgula=usar_virgula, notacao_potencia=notacao_potencia_freq)
        ax_mod.tick_params(axis="x", labelbottom=False)

        if titulo and titulo.strip():
            ax_mod.set_title(titulo.strip(), fontsize=font_labels, pad=8)

        legenda_origin(ax_mod, cfg_plot, loc="best", handles=handles_legenda)
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def _plotar_painel_residuos(
    ax: plt.Axes,
    freq: np.ndarray,
    res_re: np.ndarray,
    res_im: np.ndarray,
    tolerancia_pct: float,
    mascara_fora: Optional[np.ndarray],
    subtitulo: str,
    cfg_plot: dict,
    notacao_potencia_freq: bool,
) -> None:
    font_labels = int(cfg_plot.get("font_labels", 12))
    usar_virgula = bool(cfg_plot.get("usar_virgula", True))
    lw_fit, ms_exp = estilo_serie_cfg(cfg_plot)
    cor_re = _cor(1, cfg_plot)
    cor_im = _cor(2, cfg_plot)

    ax.axhline(0.0, color="#222222", linewidth=0.9, zorder=1)
    ax.axhspan(-tolerancia_pct, tolerancia_pct, color="#D5F5E3", alpha=0.35, zorder=0)
    ax.axhline(tolerancia_pct, color="#1E8449", linestyle="--", linewidth=0.95, zorder=2)
    ax.axhline(-tolerancia_pct, color="#1E8449", linestyle="--", linewidth=0.95, zorder=2)

    ax.plot(
        freq,
        res_re,
        "o-",
        color=cor_re,
        markersize=max(3.5, ms_exp - 0.3),
        linewidth=max(0.9, lw_fit * 0.7),
        label="ΔRe (%)",
        zorder=3,
    )
    ax.plot(
        freq,
        res_im,
        "s--",
        color=cor_im,
        markersize=max(3.3, ms_exp - 0.5),
        linewidth=max(0.9, lw_fit * 0.7),
        label="ΔIm (%)",
        zorder=3,
    )

    if mascara_fora is not None and np.any(mascara_fora):
        ax.plot(
            freq[mascara_fora],
            res_re[mascara_fora],
            "o",
            markerfacecolor="none",
            markeredgecolor="#C0392B",
            markeredgewidth=1.5,
            markersize=7.5,
            label=f"Fora ±{tolerancia_pct:g}%",
            zorder=5,
        )
        ax.plot(
            freq[mascara_fora],
            res_im[mascara_fora],
            "s",
            markerfacecolor="none",
            markeredgecolor="#C0392B",
            markeredgewidth=1.5,
            markersize=7.5,
            label="_nolegend_",
            zorder=5,
        )

    max_res = max(float(tolerancia_pct) * 1.4, float(np.max(np.abs(res_re))), float(np.max(np.abs(res_im))), 0.5)
    ax.set_ylim(-1.18 * max_res, 1.18 * max_res)
    ax.set_ylabel("Resíduo (%)", fontsize=font_labels, labelpad=6)
    ax.set_title(subtitulo, fontsize=max(9, font_labels - 1), pad=6)

    aplicar_estilo_origin(ax, cfg_plot, log_x=True, log_y=False)
    formatar_eixo_freq_bode(ax, usar_virgula=usar_virgula, notacao_potencia=notacao_potencia_freq)
    legenda_origin(ax, cfg_plot, loc="best")


def plotar_residuos_kk_ajuste(
    analise: AnaliseEspectroEIS,
    cfg_plot: dict,
    *,
    modo: str = "ambos",
    notacao_potencia_freq: bool = True,
    titulo: Optional[str] = None,
) -> Figure:
    """
    Plota resíduos relativos ΔRe e ΔIm (%) vs. frequência para diagnóstico visual imediato
    da consistência Kramers-Kronig e/ou da qualidade do ajuste EEC.
    """
    if modo not in ("ambos", "kk", "ajuste"):
        raise ValueError("Modo de gráfico de resíduos inválido. Use 'ambos', 'kk' ou 'ajuste'.")

    tem_ajuste = analise.ajuste is not None
    mostrar_ambos = modo == "ambos" and tem_ajuste
    mostrar_apenas_ajuste = modo == "ajuste"
    if mostrar_apenas_ajuste and not tem_ajuste:
        raise ValueError("Não há ajuste EEC disponível para plotar os resíduos de ajuste.")

    meta = analise.espectro.metadados
    ident = f"{meta.amostra} — {meta.condicao}"
    fig_w = float(cfg_plot.get("fig_w", 7.8))
    fig_h = float(cfg_plot.get("fig_h", 5.5)) * (1.25 if mostrar_ambos else 0.92)
    font_labels = int(cfg_plot.get("font_labels", 12))

    if mostrar_ambos:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(fig_w, fig_h), dpi=150, sharex=True)
        try:
            kk = analise.kk
            aj = analise.ajuste
            assert aj is not None
            _plotar_painel_residuos(
                ax1,
                kk.freq,
                kk.residuo_re_pct,
                kk.residuo_im_pct,
                kk.tolerancia_pct,
                kk.mascara_fora_tolerancia,
                f"Kramers-Kronig (M={kk.n_elementos_voigt}, μ={kk.mu:.2f}, RMS={kk.rms_total_pct:.2f}%)",
                cfg_plot,
                notacao_potencia_freq,
            )
            ax1.tick_params(axis="x", labelbottom=False)
            _plotar_painel_residuos(
                ax2,
                aj.freq,
                aj.residuo_re_pct,
                aj.residuo_im_pct,
                kk.tolerancia_pct,
                None,
                f"Ajuste EEC: {aj.modelo} (χ²_red={aj.chi2_red:.3e}, RMS={aj.erro_rms_pct:.2f}%)",
                cfg_plot,
                notacao_potencia_freq,
            )
            ax2.set_xlabel("Frequência (Hz)", fontsize=font_labels, labelpad=6)
            if titulo and titulo.strip():
                fig.suptitle(titulo.strip(), fontsize=font_labels, y=0.995)
            else:
                fig.suptitle(f"Diagnóstico de Resíduos — {ident}", fontsize=font_labels, y=0.995)
            fig.tight_layout()
            return fig
        except Exception:
            plt.close(fig)
            raise
    elif mostrar_apenas_ajuste:
        aj = analise.ajuste
        assert aj is not None
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
        try:
            _plotar_painel_residuos(
                ax,
                aj.freq,
                aj.residuo_re_pct,
                aj.residuo_im_pct,
                analise.kk.tolerancia_pct,
                None,
                titulo.strip() if (titulo and titulo.strip()) else f"Resíduos Ajuste EEC ({aj.modelo}) — {ident}",
                cfg_plot,
                notacao_potencia_freq,
            )
            ax.set_xlabel("Frequência (Hz)", fontsize=font_labels, labelpad=6)
            fig.tight_layout()
            return fig
        except Exception:
            plt.close(fig)
            raise
    else:
        kk = analise.kk
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
        try:
            _plotar_painel_residuos(
                ax,
                kk.freq,
                kk.residuo_re_pct,
                kk.residuo_im_pct,
                kk.tolerancia_pct,
                kk.mascara_fora_tolerancia,
                titulo.strip()
                if (titulo and titulo.strip())
                else f"Resíduos Kramers-Kronig — {ident} (RMS={kk.rms_total_pct:.2f}%)",
                cfg_plot,
                notacao_potencia_freq,
            )
            ax.set_xlabel("Frequência (Hz)", fontsize=font_labels, labelpad=6)
            fig.tight_layout()
            return fig
        except Exception:
            plt.close(fig)
            raise


# ==============================================================================
# 5. TABELAS CONSOLIDADAS E EXPORTAÇÃO EM .ZIP
# ==============================================================================
def tabela_parametros_consolidados(analises: Sequence[AnaliseEspectroEIS]) -> pd.DataFrame:
    """Constrói tabela consolidada de parâmetros ajustados, incertezas, métricas KK e espectrais."""
    linhas: List[Dict[str, Any]] = []
    for a in analises:
        meta = a.espectro.metadados
        kk = a.kk
        aj = a.ajuste
        reg: Dict[str, Any] = {
            "Amostra": meta.amostra,
            "Condicao": meta.condicao,
            "Tensao_Amplitude": meta.tensao_amplitude,
            "Arquivo": meta.arquivo,
            "f_min_Hz": float(a.espectro.df["Freq"].min()),
            "f_max_Hz": float(a.espectro.df["Freq"].max()),
            "n_pontos": int(len(a.espectro.df)),
            "Z_real_alta_freq_Ohm": a.metricas_espectrais.get("Z_real_alta_freq", float("nan")),
            "Z_real_max_Ohm": a.metricas_espectrais.get("Z_real_max", float("nan")),
            "minus_Z_imag_pico_Ohm": a.metricas_espectrais.get("minus_Z_imag_pico", float("nan")),
            "f_pico_Hz": a.metricas_espectrais.get("f_pico", float("nan")),
            "KK_valido": bool(kk.valido),
            "KK_tolerancia_pct": float(kk.tolerancia_pct),
            "KK_n_fora": int(kk.n_pontos_fora),
            "KK_frac_fora_pct": float(kk.frac_fora_pct),
            "KK_RMS_Re_pct": float(kk.rms_re_pct),
            "KK_RMS_Im_pct": float(kk.rms_im_pct),
            "KK_RMS_total_pct": float(kk.rms_total_pct),
            "KK_max_residuo_pct": float(kk.max_abs_residuo_pct),
            "KK_n_Voigt": int(kk.n_elementos_voigt),
            "KK_mu": float(kk.mu),
        }
        if aj is not None:
            reg.update(
                {
                    "Modelo_EEC": aj.modelo,
                    "Modo_peso": aj.modo_peso,
                    "Convergiu": bool(aj.convergiu),
                    "Jacobiana_singular": bool(aj.jacobiana_singular),
                    "Cond_Jacobiana": float(aj.cond_jacobiana),
                    "Chi2_red": float(aj.chi2_red),
                    "Erro_RMS_fit_pct": float(aj.erro_rms_pct),
                    "R_s_Ohm": aj.parametros.get("R_s", float("nan")),
                    "SE_R_s_Ohm": aj.erros_padrao.get("R_s", float("nan")),
                    "R_1_Ohm": aj.parametros.get("R_1", float("nan")),
                    "SE_R_1_Ohm": aj.erros_padrao.get("R_1", float("nan")),
                    "C_1_F": aj.parametros.get("C_1", float("nan")),
                    "SE_C_1_F": aj.erros_padrao.get("C_1", float("nan")),
                    "Q_1_S_sn": aj.parametros.get("Q_1", float("nan")),
                    "SE_Q_1_S_sn": aj.erros_padrao.get("Q_1", float("nan")),
                    "n_1": aj.parametros.get("n_1", float("nan")),
                    "SE_n_1": aj.erros_padrao.get("n_1", float("nan")),
                    "C_eff_HM_1_F": aj.c_eff_hm.get("1", float("nan")),
                    "C_eff_Brug_1_F": aj.c_eff_brug.get("1", float("nan")),
                    "f_c_1_Hz": aj.freq_relaxacao.get("1", float("nan")),
                    "R_2_Ohm": aj.parametros.get("R_2", float("nan")),
                    "SE_R_2_Ohm": aj.erros_padrao.get("R_2", float("nan")),
                    "Q_2_S_sn": aj.parametros.get("Q_2", float("nan")),
                    "SE_Q_2_S_sn": aj.erros_padrao.get("Q_2", float("nan")),
                    "n_2": aj.parametros.get("n_2", float("nan")),
                    "SE_n_2": aj.erros_padrao.get("n_2", float("nan")),
                    "C_eff_HM_2_F": aj.c_eff_hm.get("2", float("nan")),
                    "C_eff_Brug_2_F": aj.c_eff_brug.get("2", float("nan")),
                    "f_c_2_Hz": aj.freq_relaxacao.get("2", float("nan")),
                }
            )
        else:
            reg.update(
                {
                    "Modelo_EEC": "falha",
                    "Modo_peso": "",
                    "Convergiu": False,
                    "Jacobiana_singular": False,
                    "Cond_Jacobiana": float("nan"),
                    "Chi2_red": float("nan"),
                    "Erro_RMS_fit_pct": float("nan"),
                    "R_s_Ohm": float("nan"),
                    "SE_R_s_Ohm": float("nan"),
                    "R_1_Ohm": float("nan"),
                    "SE_R_1_Ohm": float("nan"),
                    "C_1_F": float("nan"),
                    "SE_C_1_F": float("nan"),
                    "Q_1_S_sn": float("nan"),
                    "SE_Q_1_S_sn": float("nan"),
                    "n_1": float("nan"),
                    "SE_n_1": float("nan"),
                    "C_eff_HM_1_F": float("nan"),
                    "C_eff_Brug_1_F": float("nan"),
                    "f_c_1_Hz": float("nan"),
                    "R_2_Ohm": float("nan"),
                    "SE_R_2_Ohm": float("nan"),
                    "Q_2_S_sn": float("nan"),
                    "SE_Q_2_S_sn": float("nan"),
                    "n_2": float("nan"),
                    "SE_n_2": float("nan"),
                    "C_eff_HM_2_F": float("nan"),
                    "C_eff_Brug_2_F": float("nan"),
                    "f_c_2_Hz": float("nan"),
                }
            )
        reg["Avisos"] = " | ".join(a.avisos)
        linhas.append(reg)
    return pd.DataFrame(linhas)


def tabela_curvas_experimentais_e_ajustes(analises: Sequence[AnaliseEspectroEIS]) -> pd.DataFrame:
    """Exporta pontos normalizados experimentais, ajuste KK e ajuste EEC por frequência."""
    blocos: List[pd.DataFrame] = []
    for a in analises:
        meta = a.espectro.metadados
        df = a.espectro.df
        df_exp = (
            df
            if df["Freq"].is_monotonic_decreasing
            else df.sort_values("Freq", ascending=False, kind="mergesort").reset_index(drop=True)
        )
        kk = a.kk
        aj = a.ajuste
        n_pts = len(df_exp)
        bloco = pd.DataFrame(
            {
                "Amostra": meta.amostra,
                "Condicao": meta.condicao,
                "Tensao_Amplitude": meta.tensao_amplitude,
                "Arquivo": meta.arquivo,
                "Freq_Hz": df_exp["Freq"].to_numpy(dtype=float),
                "Z_real_exp_Ohm": df_exp["Z_real"].to_numpy(dtype=float),
                "Z_imag_exp_Ohm": df_exp["Z_imag"].to_numpy(dtype=float),
                "minus_Z_imag_exp_Ohm": df_exp["minus_Z_imag"].to_numpy(dtype=float),
                "Z_mod_exp_Ohm": df_exp["Z_mod"].to_numpy(dtype=float),
                "Phase_exp_deg": df_exp["Phase_deg"].to_numpy(dtype=float),
                "Z_real_KK_Ohm": kk.z_kk.real,
                "minus_Z_imag_KK_Ohm": -kk.z_kk.imag,
                "KK_residuo_Re_pct": kk.residuo_re_pct,
                "KK_residuo_Im_pct": kk.residuo_im_pct,
                "KK_fora_tolerancia": kk.mascara_fora_tolerancia,
            }
        )
        if aj is not None and len(aj.z_calc) == n_pts:
            bloco["Modelo_EEC"] = aj.modelo
            bloco["Z_real_fit_Ohm"] = aj.z_calc.real
            bloco["Z_imag_fit_Ohm"] = aj.z_calc.imag
            bloco["minus_Z_imag_fit_Ohm"] = -aj.z_calc.imag
            bloco["Z_mod_fit_Ohm"] = np.abs(aj.z_calc)
            bloco["Phase_fit_deg"] = np.rad2deg(np.angle(aj.z_calc))
            bloco["Fit_residuo_Re_pct"] = aj.residuo_re_pct
            bloco["Fit_residuo_Im_pct"] = aj.residuo_im_pct
        else:
            bloco["Modelo_EEC"] = ""
            for col in (
                "Z_real_fit_Ohm",
                "Z_imag_fit_Ohm",
                "minus_Z_imag_fit_Ohm",
                "Z_mod_fit_Ohm",
                "Phase_fit_deg",
                "Fit_residuo_Re_pct",
                "Fit_residuo_Im_pct",
            ):
                bloco[col] = np.nan
        blocos.append(bloco)
    return pd.concat(blocos, ignore_index=True) if blocos else pd.DataFrame()


def tabela_curvas_ajustadas_densas(
    analises: Sequence[AnaliseEspectroEIS],
    n_pontos_densos: int = 200,
) -> pd.DataFrame:
    """Gera grade densa log-espaçada das curvas ajustadas para reprodução suave em artigos/Origin."""
    blocos: List[pd.DataFrame] = []
    for a in analises:
        if a.ajuste is None:
            continue
        meta = a.espectro.metadados
        aj = a.ajuste
        f_denso = np.logspace(np.log10(float(np.min(aj.freq))), np.log10(float(np.max(aj.freq))), int(n_pontos_densos))[::-1]
        z_denso = calcular_impedancia_modelo(f_denso, aj.modelo, aj.parametros)
        blocos.append(
            pd.DataFrame(
                {
                    "Amostra": meta.amostra,
                    "Condicao": meta.condicao,
                    "Tensao_Amplitude": meta.tensao_amplitude,
                    "Arquivo": meta.arquivo,
                    "Modelo_EEC": aj.modelo,
                    "Freq_Hz": f_denso,
                    "Z_real_fit_Ohm": z_denso.real,
                    "Z_imag_fit_Ohm": z_denso.imag,
                    "minus_Z_imag_fit_Ohm": -z_denso.imag,
                    "Z_mod_fit_Ohm": np.abs(z_denso),
                    "Phase_fit_deg": np.rad2deg(np.angle(z_denso)),
                }
            )
        )
    return pd.concat(blocos, ignore_index=True) if blocos else pd.DataFrame()


def _nome_seguro_arquivo(texto: str) -> str:
    return nome_seguro_arquivo(texto)


def _df_para_csv_bytes(df: pd.DataFrame, cfg_plot: dict) -> bytes:
    return dataframe_para_csv_bytes(df, cfg_plot)


def _fig_para_bytes(fig: Figure, cfg_plot: dict) -> Tuple[bytes, str]:
    return figura_para_bytes(fig, cfg_plot)


def escrever_pacote_eis_no_zip(
    zf: zipfile.ZipFile,
    analises: Sequence[AnaliseEspectroEIS],
    cfg_plot: dict,
    *,
    prefixo_pasta: str = "",
    aspecto_1_1: bool = True,
    unificar_limites_nyquist: bool = False,
    notacao_potencia_freq: bool = True,
    incluir_nyquist: bool = True,
    incluir_bode: bool = True,
    incluir_residuos: bool = True,
    preset_id: Optional[str] = None,
    palette_override: Optional[str] = None,
    pacote_rastreador: Optional[PacoteExportacaoZip] = None,
    rotulos_custom: Optional[Mapping[str, str]] = None,
    cores_custom: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """
    Escreve em um `ZipFile` aberto:
      - tabela consolidada de parâmetros ajustados e métricas espectrais (.csv)
      - dados experimentais normalizados + curvas ajustadas (.csv)
      - figuras de Nyquist por amostra, Bode comparativo e resíduos KK/ajuste
        no formato, DPI e preset definidos em `cfg_plot` / `preset_id`.
    """
    if not analises:
        raise ValueError("Nenhuma análise EIS disponível para exportar.")

    cfg_efetivo = (
        aplicar_preset_cfg(cfg_plot, preset_id, palette_override=palette_override)
        if (preset_id or palette_override)
        else dict(cfg_plot or {})
    )
    pref = prefixo_pasta.strip("/")
    pref = f"{pref}/" if pref else ""
    falhas: List[str] = []

    def _gravar_bytes(caminho_rel: str, dados: bytes) -> None:
        zf.writestr(caminho_rel, dados)
        if pacote_rastreador is not None:
            pacote_rastreador.registrar_arquivo_externo(caminho_rel)

    df_params = tabela_parametros_consolidados(analises)
    df_dados = tabela_curvas_experimentais_e_ajustes(analises)
    df_densas = tabela_curvas_ajustadas_densas(analises)

    _gravar_bytes(f"{pref}tabelas/parametros_consolidados_eis.csv", _df_para_csv_bytes(df_params, cfg_efetivo))
    _gravar_bytes(f"{pref}dados/dados_experimentais_e_ajustes.csv", _df_para_csv_bytes(df_dados, cfg_efetivo))
    if not df_densas.empty:
        _gravar_bytes(f"{pref}dados/curvas_ajustadas_continuas.csv", _df_para_csv_bytes(df_densas, cfg_efetivo))

    if incluir_nyquist:
        figs_nyq = gerar_figuras_nyquist_por_amostra(
            analises,
            cfg_efetivo,
            aspecto_1_1=aspecto_1_1,
            unificar_limites=unificar_limites_nyquist,
            mostrar_ajuste=True,
            rotulos_custom=rotulos_custom,
            cores_custom=cores_custom,
        )
        vistos_nyq: Dict[str, int] = {}
        try:
            for am, fig in figs_nyq.items():
                try:
                    base_nyq = f"nyquist_{_nome_seguro_arquivo(am)}"
                    vistos_nyq[base_nyq] = vistos_nyq.get(base_nyq, 0) + 1
                    nome_nyq = base_nyq if vistos_nyq[base_nyq] == 1 else f"{base_nyq}_{vistos_nyq[base_nyq]}"
                    raw, ext = _fig_para_bytes(fig, cfg_efetivo)
                    _gravar_bytes(f"{pref}figuras/nyquist/{nome_nyq}.{ext}", raw)
                except Exception as exc:  # noqa: BLE001
                    falhas.append(f"Nyquist ({am}): {type(exc).__name__}: {exc}")
        finally:
            for fig in figs_nyq.values():
                plt.close(fig)

    if incluir_bode:
        fig_bode: Optional[Figure] = None
        try:
            chaves_bode = _rotulo_unico_condicoes(analises, incluir_amostra=True)
            rot_bode = [str(rotulos_custom.get(ch, "")).strip() for ch in chaves_bode] if rotulos_custom else None
            cor_bode = [str(cores_custom.get(ch, "")).strip() for ch in chaves_bode] if cores_custom else None
            fig_bode = plotar_bode_comparativo(
                analises,
                cfg_efetivo,
                mostrar_ajuste=True,
                notacao_potencia_freq=notacao_potencia_freq,
                rotulos_custom=rot_bode,
                cores_custom=cor_bode,
            )
            raw, ext = _fig_para_bytes(fig_bode, cfg_efetivo)
            _gravar_bytes(f"{pref}figuras/bode/bode_comparativo.{ext}", raw)
        except Exception as exc:  # noqa: BLE001
            falhas.append(f"Bode comparativo: {type(exc).__name__}: {exc}")
        finally:
            if fig_bode is not None:
                plt.close(fig_bode)

    if incluir_residuos:
        vistos_res: Dict[str, int] = {}
        for a in analises:
            meta = a.espectro.metadados
            base = f"residuos_{_nome_seguro_arquivo(meta.amostra)}_{_nome_seguro_arquivo(meta.condicao)}"
            vistos_res[base] = vistos_res.get(base, 0) + 1
            nome_res = base if vistos_res[base] == 1 else f"{base}_{vistos_res[base]}"
            fig_res: Optional[Figure] = None
            try:
                fig_res = plotar_residuos_kk_ajuste(
                    a,
                    cfg_efetivo,
                    modo="ambos" if a.ajuste is not None else "kk",
                    notacao_potencia_freq=notacao_potencia_freq,
                )
                raw, ext = _fig_para_bytes(fig_res, cfg_efetivo)
                _gravar_bytes(f"{pref}figuras/residuos/{nome_res}.{ext}", raw)
            except Exception as exc:  # noqa: BLE001
                falhas.append(f"Resíduos ({meta.amostra} - {meta.condicao}): {type(exc).__name__}: {exc}")
            finally:
                if fig_res is not None:
                    plt.close(fig_res)

    if falhas:
        _gravar_bytes(f"{pref}AVISOS_EXPORTACAO.txt", "\n".join(falhas).encode("utf-8"))
    return falhas


def exportar_pacote_zip_eis(
    analises: Sequence[AnaliseEspectroEIS],
    cfg_plot: dict,
    *,
    aspecto_1_1: bool = True,
    unificar_limites_nyquist: bool = False,
    notacao_potencia_freq: bool = True,
    incluir_nyquist: bool = True,
    incluir_bode: bool = True,
    incluir_residuos: bool = True,
    preset_id: Optional[str] = None,
    palette_override: Optional[str] = None,
    rotulos_custom: Optional[Mapping[str, str]] = None,
    cores_custom: Optional[Mapping[str, str]] = None,
) -> bytes:
    """Empacota tabelas CSV, curvas experimentais/ajustadas, figuras e MANIFEST.json em um único .zip em memória."""
    cfg_efetivo = (
        aplicar_preset_cfg(cfg_plot, preset_id, palette_override=palette_override)
        if (preset_id or palette_override)
        else dict(cfg_plot or {})
    )
    with PacoteExportacaoZip(
        cfg_efetivo,
        metadados={
            "origem": "eis_quantitativo",
            "n_espectros": len(analises),
            "amostras": sorted({a.espectro.metadados.amostra for a in analises}),
        },
    ) as pacote:
        falhas = escrever_pacote_eis_no_zip(
            pacote.zipfile,
            analises,
            cfg_efetivo,
            aspecto_1_1=aspecto_1_1,
            unificar_limites_nyquist=unificar_limites_nyquist,
            notacao_potencia_freq=notacao_potencia_freq,
            incluir_nyquist=incluir_nyquist,
            incluir_bode=incluir_bode,
            incluir_residuos=incluir_residuos,
            pacote_rastreador=pacote,
            rotulos_custom=rotulos_custom,
            cores_custom=cores_custom,
        )
        for f_msg in falhas:
            pacote.registrar_aviso(f_msg)
        return pacote.finalizar(incluir_manifesto=True)
