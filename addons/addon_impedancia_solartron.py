# -*- coding: utf-8 -*-
"""
addons/addon_impedancia_solartron.py
Add-on Principal: Impedância, Admitância & Capacitância (Solartron / SMaRT e equivalentes)
  - Leitura resiliente de exportações Solartron/SMaRT, ZPlot e tabelas EIS/dielétricas
    (.csv, .txt, .dat, .z, .tsv, sem extensão e .xlsx) com metadados de topo, `;`, vírgula decimal
    e colunas extras opcionais (tempo, temperatura, nível AC/DC, capacitância nativa)
  - Cálculo de grandezas físicas derivadas: Z', -Z'', |Z|, fase, admitância Y = G + jB,
    capacitância complexa (C', C'', tan δ) e normalizações geométricas opcionais (C'/A, Z·A, ε', ε'', σ_AC)
  - Detecção não destrutiva de qualidade e artefatos (-Z'' ≤ 0, Z' ≤ 0, ruído extremo)
  - Métricas de relaxação (f_pico de -Z'', τ_RC, f_pico de C'', f_-45°), pontos em frequências
    de referência (baixa/média/alta) e comparativo relativo entre múltiplas condições/amostras
  - Gráficos no padrão OriginPro (Nyquist, Bode, Capacitância/Dielétrico e Admitância/σ_AC),
    exportação `.csv`/`.zip` e integração opcional ao Relatório Consolidado (`core/resultados.py`)
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from core.addon_utils import (
    MetadadosArquivo,
    aplicar_estilo_figura,
    dict_para_meta_leitura,
    editar_metadados_ui,
    executar_com_aviso_ui,
    exportar_resultados_zip,
    extrair_metadados_nome,
    extrair_stem_e_extensao,
    ler_tabela_flexivel,
    meta_leitura_para_dict,
    namespace_estado,
    render_botao_exportacao_zip,
    seletor_preset_ui,
    tentar_leitura_mista,
)
from core.eis_core import (
    eh_coluna_freq,
    eh_coluna_phase,
    eh_coluna_zim,
    eh_coluna_zmod,
    eh_coluna_zre,
    escala_frequencia_header,
    escala_impedancia_header,
    recuperar_colunas_brutas,
)
from core.estilo import normalizar_cor_hex
from core.i18n import DEFAULT_LOCALE, t
from core.eis_share import (
    aplicar_sincronia_series_se_necessario,
    arquivos_efemeros_do_pacote,
    normalizar_item_compartilhado,
    publicar_espectros_eis_ui,
    render_seletor_vinculo_eis,
)
from core.parsers import (
    OpcoesParser,
    ResultadoLeituraTabela,
    converter_serie_float,
    decodificar_bytes_seguro,
    exibir_diagnostico_leitura,
)
from core.plotting import (
    aplicar_estilo_origin,
    botao_download_csv,
    botao_download_figura,
    fmt_cientifico,
    fmt_num,
    formatar_eixo_freq_bode,
)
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
    render_controle_series,
    limpar_estado_controle_series,
    seletor_abas_lazy,
    sessao_resultados,
)
from core.upload_store import (
    obter_bool_sessao,
    obter_indice_opcao_sessao,
    obter_numero_sessao,
    salvar_param_sessao,
)

# ==============================================================================
# CONTRATO OBRIGATÓRIO DO ADD-ON
# ==============================================================================
TITLE = "Impedância & Capacitância (Solartron)"
ICON = "〰️"
ORDER = 80

TEC_IMPEDANCIA = "Impedância-Solartron"
ORIGEM_REGISTRO = "addon_impedancia_solartron"
_ID_SHARE_IMPSOL = "impedancia_solartron"

EPSILON_0_F_M = 8.8541878128e-12
_MARCADORES = ("o", "s", "^", "D", "v", "P", "X", "<", ">")
_ROTULOS_MARCADORES: Dict[str, str] = {
    "o": "o — Círculo",
    "s": "s — Quadrado",
    "^": "^ — Triângulo ↑",
    "D": "D — Losango",
    "v": "v — Triângulo ↓",
    "P": "P — Cruz",
    "X": "X — X cheio",
    "<": "< — Triângulo ←",
    ">": "> — Triângulo →",
}
_TOKENS_CONDICAO_EIS = (
    "antes",
    "durante",
    "apos",
    "após",
    "seco",
    "umido",
    "úmido",
    "umidade",
    "ar",
    "n2",
    "nh3",
    "vds",
    "vgs",
    "bias",
    "ciclo",
    "etapa",
    "relaxado",
    "inicial",
    "final",
)

UNIDADES_IMPEDANCIA_REGISTRO: Dict[str, str] = {
    "R_HF_Ohm": "Ω",
    "Z_mod_LF_Ohm": "Ω",
    "Z_mod_BF_Ohm": "Ω",
    "Z_mod_MF_Ohm": "Ω",
    "Z_mod_AF_Ohm": "Ω",
    "C_real_BF_F": "F",
    "C_real_MF_F": "F",
    "C_real_AF_F": "F",
    "C_esp_BF_F_cm2": "F/cm²",
    "C_esp_AF_F_cm2": "F/cm²",
    "eps_real_MF": "adim.",
    "f_pico_zim_Hz": "Hz",
    "minus_Z_imag_pico_Ohm": "Ω",
    "tau_RC_s": "s",
    "f_pico_cim_Hz": "Hz",
    "tau_C_s": "s",
    "f_45deg_Hz": "Hz",
    "Phase_BF_deg": "°",
    "Phase_AF_deg": "°",
    "n_duvidosos": "pts",
    "frac_duvidosos_pct": "%",
}


# ==============================================================================
# CAMADA 1: DATACLASSES E FUNÇÕES PURAS (zero `st.*`)
# ==============================================================================
@dataclass(frozen=True)
class GeometriaDispositivo:
    """Parâmetros geométricos opcionais para filmes finos e dispositivos (área em cm², espessura em nm)."""

    area_cm2: Optional[float] = None
    espessura_nm: Optional[float] = None

    @property
    def tem_area(self) -> bool:
        return self.area_cm2 is not None and math.isfinite(float(self.area_cm2)) and float(self.area_cm2) > 0.0

    @property
    def tem_espessura(self) -> bool:
        return (
            self.espessura_nm is not None
            and math.isfinite(float(self.espessura_nm))
            and float(self.espessura_nm) > 0.0
        )

    @property
    def permite_dieletrico(self) -> bool:
        return self.tem_area and self.tem_espessura


@dataclass(frozen=True)
class DiagnosticoQualidadeEIS:
    """Resumo não destrutivo de qualidade espectral e eventuais artefatos."""

    n_total: int
    n_indutivos: int
    n_zre_negativos: int
    n_ruido_extremo: int
    n_duvidosos: int
    frac_duvidosos_pct: float
    avisos: Tuple[str, ...] = ()


@dataclass
class EspectroImpedanciaCarregado:
    """Espectro Solartron/SMaRT padronizado com impedância, admitância, capacitância e flags de qualidade."""

    nome_arquivo: str
    df: pd.DataFrame
    metadados: MetadadosArquivo
    metadados_cabecalho: Dict[str, str]
    leitura_meta: ResultadoLeituraTabela
    colunas_mapeadas: Dict[str, Optional[str]]
    sinal_zim_invertido: bool
    qualidade: DiagnosticoQualidadeEIS
    avisos: List[str] = field(default_factory=list)


def _escala_capacitancia_header(nome_col: str) -> float:
    low = str(nome_col or "")
    if re.search(r"(?<![a-zA-Z])ff(?![a-zA-Z])", low, re.IGNORECASE):
        return 1e-15
    if re.search(r"(?<![a-zA-Z])pf(?![a-zA-Z])", low, re.IGNORECASE):
        return 1e-12
    if re.search(r"(?<![a-zA-Z])nf(?![a-zA-Z])", low, re.IGNORECASE):
        return 1e-9
    if re.search(r"(?<![a-zA-Z])[µuμ]f(?![a-zA-Z])", low, re.IGNORECASE):
        return 1e-6
    if re.search(r"(?<![a-zA-Z])mf(?![a-zA-Z])", low, re.IGNORECASE):
        return 1e-3
    return 1.0


def _eh_coluna_nao_impedancia(nome_col: str) -> bool:
    low = str(nome_col or "").lower().strip()
    if any(
        tok in low
        for tok in (
            "cap",
            "eps",
            "perm",
            "admit",
            "cond",
            "suscept",
            "loss",
            "tan",
            "c'",
            "c''",
            "temp",
            "time",
            "tempo",
            "ac ",
            "dc ",
            "bias",
        )
    ):
        return True
    return bool(re.search(r"(?<![a-z])c[ps](?![a-z])", low))


def mapear_colunas_impedancia(
    cols: Sequence[str],
    df_num: pd.DataFrame,
    mapeamento_manual: Optional[Mapping[str, Optional[str]]] = None,
) -> Dict[str, Optional[str]]:
    """
    Mapeia colunas principais (`Freq`, `Z_real`, `Z_imag`, `Z_mod`, `Phase`) e colunas extras
    (`C_real_arq`, `C_imag_arq`, `Time`, `Temperature`, `AC_Level`, `DC_Bias`), evitando colisão
    entre componentes reais/imaginários de capacitância ou permissividade e de impedância.
    """
    manual = mapeamento_manual or {}
    cols_list = [str(c) for c in cols]
    mapa: Dict[str, Optional[str]] = {
        "Freq": manual.get("Freq") if manual.get("Freq") in cols_list else None,
        "Z_real": manual.get("Z_real") if manual.get("Z_real") in cols_list else None,
        "Z_imag": manual.get("Z_imag") if manual.get("Z_imag") in cols_list else None,
        "Z_mod": manual.get("Z_mod") if manual.get("Z_mod") in cols_list else None,
        "Phase": manual.get("Phase") if manual.get("Phase") in cols_list else None,
        "C_real_arq": None,
        "C_imag_arq": None,
        "Time": None,
        "Temperature": None,
        "AC_Level": None,
        "DC_Bias": None,
    }

    for col in cols_list:
        low = col.lower().strip()
        if mapa["Freq"] is None and eh_coluna_freq(col):
            mapa["Freq"] = col
            continue

        nao_z = _eh_coluna_nao_impedancia(col)
        if not nao_z:
            if mapa["Z_imag"] is None and eh_coluna_zim(col):
                mapa["Z_imag"] = col
                continue
            if mapa["Z_real"] is None and eh_coluna_zre(col):
                mapa["Z_real"] = col
                continue
            if mapa["Z_mod"] is None and eh_coluna_zmod(col):
                mapa["Z_mod"] = col
                continue
            if mapa["Phase"] is None and eh_coluna_phase(col):
                mapa["Phase"] = col
                continue

        if mapa["C_imag_arq"] is None and any(tok in low for tok in ("c''", 'c"', "c_imag", "cimag", "cap imag", "capacitance imag")):
            mapa["C_imag_arq"] = col
        elif mapa["C_real_arq"] is None and (
            any(tok in low for tok in ("c'", "c_real", "creal", "cap real", "capacitance", "capacit"))
            or bool(re.search(r"(?<![a-z])c[ps](?![a-z])", low))
        ):
            mapa["C_real_arq"] = col
        elif mapa["Time"] is None and (
            any(tok in low for tok in ("time", "tempo"))
            or low == "t"
            or bool(re.search(r"(?<![a-z])sec(?![a-z])", low))
        ):
            mapa["Time"] = col
        elif mapa["Temperature"] is None and any(tok in low for tok in ("temp", "celsius", "kelvin")):
            mapa["Temperature"] = col
        elif mapa["AC_Level"] is None and any(tok in low for tok in ("ac level", "ac_level", "vac", "osc", "amplitude")):
            mapa["AC_Level"] = col
        elif mapa["DC_Bias"] is None and any(tok in low for tok in ("dc level", "dc_level", "dc bias", "dc_bias", "vdc", "bias")):
            mapa["DC_Bias"] = col

    if mapa["Z_real"] is not None and mapa["Z_real"] == mapa["Z_imag"]:
        mapa["Z_real"] = None

    # Fallback posicional / monotônico quando o arquivo vem sem cabeçalho claro
    if mapa["Freq"] is None and len(cols_list) >= 3:
        if len(cols_list) >= 12 and df_num[cols_list[4]].notna().sum() >= 3:
            mapa["Freq"] = cols_list[4]
        else:
            for cand in cols_list:
                s_c = df_num[cand].dropna().to_numpy(dtype=float)
                if len(s_c) >= 4 and np.all(s_c > 0.0):
                    diffs = np.diff(np.log10(s_c))
                    monotona = (np.mean(diffs <= 1e-6) >= 0.90) or (np.mean(diffs >= -1e-6) >= 0.90)
                    span_dec = float(np.log10(np.max(s_c) / np.min(s_c)))
                    if monotona and span_dec >= 1.0:
                        mapa["Freq"] = cand
                        break
            if mapa["Freq"] is None:
                mapa["Freq"] = cols_list[0]

    if mapa["Z_real"] is None and mapa["Z_imag"] is None and (mapa["Z_mod"] is None or mapa["Phase"] is None):
        if (
            len(cols_list) >= 12
            and df_num[cols_list[10]].notna().sum() >= 3
            and df_num[cols_list[11]].notna().sum() >= 3
        ):
            mapa["Z_real"], mapa["Z_imag"] = cols_list[10], cols_list[11]
        elif len(cols_list) >= 3:
            restantes = [
                c
                for c in cols_list
                if c != mapa["Freq"]
                and not _eh_coluna_nao_impedancia(c)
                and df_num[c].notna().sum() >= 3
            ]
            if len(restantes) >= 2:
                mapa["Z_real"], mapa["Z_imag"] = restantes[0], restantes[1]

    return mapa


def _extrair_metadados_cabecalho_solartron(
    conteudo_bytes: bytes,
    res: ResultadoLeituraTabela,
    opcoes: Optional[OpcoesParser],
) -> Dict[str, str]:
    """Extrai pares `Chave: Valor` / `Chave=Valor` / `Chave;Valor` das linhas acima da tabela."""
    if res.encoding_usado == "excel" or res.linha_inicio_dados <= 0:
        return {}
    opts = opcoes or OpcoesParser()
    texto, _ = decodificar_bytes_seguro(conteudo_bytes, opts.encoding)
    linhas = texto.splitlines()
    limite = min(int(res.linha_inicio_dados), len(linhas))
    meta_hdr: Dict[str, str] = {}
    for ln in linhas[:limite]:
        s = ln.strip()
        if not s or s.startswith("["):
            continue
        for sep in ("=", ":", "\t", ";", ","):
            if sep in s:
                k, v = s.split(sep, 1)
                k_limpo = k.strip().strip('"').strip("'")
                v_limpo = v.strip().strip('"').strip("'")
                if k_limpo and v_limpo and len(k_limpo) <= 60:
                    meta_hdr[k_limpo] = v_limpo
                break
    return meta_hdr


_COLUNAS_AREA_IMPSOL: Tuple[str, ...] = (
    "C_esp_F_cm2",
    "C_imag_esp_F_cm2",
    "Z_real_Ohm_cm2",
    "minus_Z_imag_Ohm_cm2",
    "G_esp_S_cm2",
    "B_esp_S_cm2",
)
_COLUNAS_DIELETRICAS_IMPSOL: Tuple[str, ...] = (
    "eps_real",
    "eps_imag",
    "sigma_ac_S_m",
)


def calcular_grandezas_impedancia(
    df_base: pd.DataFrame,
    geometria: Optional[GeometriaDispositivo] = None,
) -> pd.DataFrame:
    """
    Calcula admitância complexa `Y = G + jB`, capacitância complexa `C'`, `C''`, `tan δ`
    e (quando geometria for informada) grandezas normalizadas por área e permissividade/condutividade AC.
    """
    out = df_base.copy()
    f = out["Freq"].to_numpy(dtype=float)
    zr = out["Z_real"].to_numpy(dtype=float)
    zi = out["Z_imag"].to_numpy(dtype=float)

    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        w = 2.0 * np.pi * f
        minus_zi = -zi
        z2 = zr * zr + zi * zi
        ok_z = np.isfinite(z2) & (z2 > 1e-30)
        ok_w = np.isfinite(w) & (w > 0.0) & ok_z

        z_mod = np.sqrt(np.where(ok_z, z2, np.nan))
        phase_deg = np.rad2deg(np.arctan2(zi, zr))

        z2_seg = np.where(ok_z, z2, 1.0)
        z_mod_seg = np.where(ok_z & np.isfinite(z_mod) & (z_mod > 0.0), z_mod, 1.0)
        g_raw = np.where(ok_z, zr / z2_seg, np.nan)
        b_raw = np.where(ok_z, -zi / z2_seg, np.nan)
        y_raw = np.where(ok_z & np.isfinite(z_mod) & (z_mod > 0.0), 1.0 / z_mod_seg, np.nan)
        g_s = np.where(np.isfinite(g_raw), g_raw, np.nan)
        b_s = np.where(np.isfinite(b_raw), b_raw, np.nan)
        y_mod_s = np.where(np.isfinite(y_raw), y_raw, np.nan)

        wz2 = np.where(ok_w, w * z2, np.nan)
        ok_wc = ok_w & np.isfinite(wz2) & (wz2 > 0.0)
        denom_wc = np.where(ok_wc, wz2, 1.0)
        c_real_raw = np.where(ok_wc, (-zi) / denom_wc, np.nan)
        c_imag_raw = np.where(ok_wc, zr / denom_wc, np.nan)
        c_real_f = np.where(np.isfinite(c_real_raw), c_real_raw, np.nan)
        c_imag_f = np.where(np.isfinite(c_imag_raw), c_imag_raw, np.nan)
        c_mod_raw = np.hypot(c_real_f, c_imag_f)
        c_mod_f = np.where(np.isfinite(c_mod_raw), c_mod_raw, np.nan)

        piso_tan = np.where(np.isfinite(z_mod), np.maximum(1e-30, 1e-12 * z_mod), 1e-30)
        ok_tan = np.isfinite(zr) & np.isfinite(minus_zi) & (minus_zi > piso_tan)
        tan_raw = np.where(ok_tan, zr / np.where(ok_tan, minus_zi, 1.0), np.nan)
        tan_delta = np.where(np.isfinite(tan_raw), tan_raw, np.nan)

    out["minus_Z_imag"] = minus_zi
    out["Z_mod"] = z_mod
    out["Phase_deg"] = phase_deg
    out["G_S"] = g_s
    out["B_S"] = b_s
    out["Y_mod_S"] = y_mod_s
    out["C_real_F"] = c_real_f
    out["C_imag_F"] = c_imag_f
    out["C_mod_F"] = c_mod_f
    out["tan_delta"] = tan_delta

    tem_area = bool(geometria is not None and geometria.tem_area)
    permite_diel = bool(geometria is not None and geometria.permite_dieletrico)

    if tem_area and geometria is not None:
        area_cm2 = float(geometria.area_cm2)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            c_esp = c_real_f / area_cm2
            ci_esp = c_imag_f / area_cm2
            zr_esp = zr * area_cm2
            zi_esp = minus_zi * area_cm2
            g_esp = g_s / area_cm2
            b_esp = b_s / area_cm2
            out["C_esp_F_cm2"] = np.where(np.isfinite(c_esp), c_esp, np.nan)
            out["C_imag_esp_F_cm2"] = np.where(np.isfinite(ci_esp), ci_esp, np.nan)
            out["Z_real_Ohm_cm2"] = np.where(np.isfinite(zr_esp), zr_esp, np.nan)
            out["minus_Z_imag_Ohm_cm2"] = np.where(np.isfinite(zi_esp), zi_esp, np.nan)
            out["G_esp_S_cm2"] = np.where(np.isfinite(g_esp), g_esp, np.nan)
            out["B_esp_S_cm2"] = np.where(np.isfinite(b_esp), b_esp, np.nan)

        if permite_diel:
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                area_m2 = area_cm2 * 1e-4
                d_m = float(geometria.espessura_nm) * 1e-9
                c0_f = EPSILON_0_F_M * area_m2 / d_m
                fator_geom = d_m / area_m2
            if math.isfinite(c0_f) and c0_f > 0.0:
                with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                    eps_r = c_real_f / c0_f
                    eps_i = c_imag_f / c0_f
                out["eps_real"] = np.where(np.isfinite(eps_r), eps_r, np.nan)
                out["eps_imag"] = np.where(np.isfinite(eps_i), eps_i, np.nan)
            else:
                out["eps_real"] = np.full(len(out), np.nan, dtype=float)
                out["eps_imag"] = np.full(len(out), np.nan, dtype=float)

            if math.isfinite(fator_geom) and fator_geom > 0.0 and math.isfinite(c0_f) and c0_f > 0.0:
                with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                    sig_ac = g_s * fator_geom
                out["sigma_ac_S_m"] = np.where(np.isfinite(sig_ac), sig_ac, np.nan)
            else:
                out["sigma_ac_S_m"] = np.full(len(out), np.nan, dtype=float)
    else:
        cols_area_drop = [c for c in _COLUNAS_AREA_IMPSOL if c in out.columns]
        if cols_area_drop:
            out = out.drop(columns=cols_area_drop)

    if not permite_diel:
        cols_diel_drop = [c for c in _COLUNAS_DIELETRICAS_IMPSOL if c in out.columns]
        if cols_diel_drop:
            out = out.drop(columns=cols_diel_drop)

    return out


def _gerar_avisos_qualidade(n_ind: int, n_zre: int, n_ruido: int) -> Tuple[str, ...]:
    avisos: List[str] = []
    if n_ind > 0:
        avisos.append(f"{n_ind} ponto(s) no quadrante indutivo (-Z'' ≤ 0).")
    if n_zre > 0:
        avisos.append(f"{n_zre} ponto(s) com parte real não positiva (Z' ≤ 0).")
    if n_ruido > 0:
        avisos.append(f"{n_ruido} ponto(s) com desvio/ruído extremo detectado.")
    return tuple(avisos)


def avaliar_qualidade_espectro(df: pd.DataFrame) -> Tuple[pd.DataFrame, DiagnosticoQualidadeEIS]:
    """
    Avalia pontos de qualidade duvidosa ou artefatos sem remover dados brutos:
      - `flag_indutivo`: `-Z'' <= 0`
      - `flag_zre_negativo`: `Z' <= 0`
      - `flag_ruido_extremo`: desvio isolado severo em `log10|Z|` ou `Phase_deg`
    """
    out = df.copy()
    n = len(out)
    m_zi = out["minus_Z_imag"].to_numpy(dtype=float)
    zr = out["Z_real"].to_numpy(dtype=float)
    z_mod = out["Z_mod"].to_numpy(dtype=float)
    phase = out["Phase_deg"].to_numpy(dtype=float)

    flag_ind = np.isfinite(m_zi) & (m_zi <= 0.0)
    flag_zre = np.isfinite(zr) & (zr <= 0.0)
    flag_ruido = np.zeros(n, dtype=bool)

    if n >= 5:
        logz = np.log10(np.maximum(np.where(np.isfinite(z_mod) & (z_mod > 0.0), z_mod, np.nan), 1e-30))
        res_logz = np.zeros(n, dtype=float)
        res_ph = np.zeros(n, dtype=float)
        for idx in range(1, n - 1):
            if np.isfinite(logz[idx - 1]) and np.isfinite(logz[idx]) and np.isfinite(logz[idx + 1]):
                res_logz[idx] = abs(logz[idx] - 0.5 * (logz[idx - 1] + logz[idx + 1]))
            if np.isfinite(phase[idx - 1]) and np.isfinite(phase[idx]) and np.isfinite(phase[idx + 1]):
                d02 = ((phase[idx + 1] - phase[idx - 1] + 180.0) % 360.0) - 180.0
                mid_ph = phase[idx - 1] + 0.5 * d02
                res_ph[idx] = abs(((phase[idx] - mid_ph + 180.0) % 360.0) - 180.0)

        mad_logz = float(np.median(res_logz[1:-1])) * 1.4826
        mad_ph = float(np.median(res_ph[1:-1])) * 1.4826
        lim_logz = max(0.35, 6.0 * mad_logz)
        lim_ph = max(20.0, 6.0 * mad_ph)
        flag_ruido = (res_logz > lim_logz) | (res_ph > lim_ph)

    flag_duv = flag_ind | flag_zre | flag_ruido
    out["flag_indutivo"] = flag_ind
    out["flag_zre_negativo"] = flag_zre
    out["flag_ruido_extremo"] = flag_ruido
    out["flag_qualidade_duvidosa"] = flag_duv

    n_ind = int(np.sum(flag_ind))
    n_zre = int(np.sum(flag_zre))
    n_ruido = int(np.sum(flag_ruido))
    n_duv = int(np.sum(flag_duv))
    frac = (100.0 * n_duv / n) if n > 0 else 0.0

    avisos = _gerar_avisos_qualidade(n_ind, n_zre, n_ruido)

    diag = DiagnosticoQualidadeEIS(
        n_total=n,
        n_indutivos=n_ind,
        n_zre_negativos=n_zre,
        n_ruido_extremo=n_ruido,
        n_duvidosos=n_duv,
        frac_duvidosos_pct=frac,
        avisos=avisos,
    )
    return out, diag


def ler_espectro_impedancia(
    conteudo_bytes: bytes,
    nome_arquivo: str = "espectro.csv",
    *,
    opcoes: Optional[OpcoesParser] = None,
    inverter_sinal_zim: Optional[bool] = None,
    mapeamento_manual: Optional[Mapping[str, Optional[str]]] = None,
    geometria: Optional[GeometriaDispositivo] = None,
) -> EspectroImpedanciaCarregado:
    """
    Lê espectro Solartron / SMaRT / ZPlot ou planilha equivalente em memória,
    preservando colunas extras e sinalizando pontos atípicos sem descartar dados brutos.
    """
    if not conteudo_bytes or not conteudo_bytes.strip():
        raise ValueError(f"Arquivo '{nome_arquivo}' está vazio.")

    _, ext = extrair_stem_e_extensao(nome_arquivo)
    opts = opcoes or OpcoesParser()

    res: ResultadoLeituraTabela
    df_txt: pd.DataFrame
    avisos: List[str] = []

    def _deduplicar_colunas(df_in: pd.DataFrame) -> pd.DataFrame:
        nomes_orig = [str(c).strip() or f"col_{i}" for i, c in enumerate(df_in.columns)]
        vistos: Dict[str, int] = {}
        nomes_unicos: List[str] = []
        for nome in nomes_orig:
            cnt = vistos.get(nome, 0) + 1
            vistos[nome] = cnt
            nomes_unicos.append(nome if cnt == 1 else f"{nome}_{cnt}")
        if list(df_in.columns) != nomes_unicos:
            df_copia = df_in.copy()
            df_copia.columns = nomes_unicos
            return df_copia
        return df_in

    def _carregar_via_mista() -> Optional[Tuple[pd.DataFrame, ResultadoLeituraTabela]]:
        if ext in ("xlsx", "xls"):
            return None
        misto = tentar_leitura_mista(conteudo_bytes, opts)
        if misto is None:
            return None
        df_m, meta_m = misto
        if len(df_m) < 3 or df_m.shape[1] < 2:
            return None
        if opts.decimal == "auto" and meta_m.sep_usado != ",":
            n_virg, n_ponto = 0, 0
            re_virg = re.compile(r"^[+-]?\d+,\d+(?:[eE][+-]?\d+)?$")
            re_ponto = re.compile(r"^[+-]?\d+\.\d+(?:[eE][+-]?\d+)?$")
            for i_col in range(df_m.shape[1]):
                for val in df_m.iloc[:20, i_col].tolist():
                    s_val = str(val).strip()
                    if re_virg.match(s_val):
                        n_virg += 1
                    elif re_ponto.match(s_val):
                        n_ponto += 1
            if n_virg > n_ponto:
                meta_m.decimal_usado = ","
        return df_m, meta_m

    try:
        tab = ler_tabela_flexivel(
            conteudo_bytes,
            nome_arquivo=nome_arquivo,
            opcoes=opcoes,
            converter_numericas=False,
            min_linhas=3,
            min_colunas_numericas=2,
        )
        res = tab.meta_leitura
        df_txt = tab.df_bruto.copy()
        avisos.extend(tab.avisos)
        if res.encoding_usado != "excel":
            cols_brutas = recuperar_colunas_brutas(conteudo_bytes, res, opcoes)
            if len(cols_brutas) == len(df_txt.columns):
                df_txt.columns = cols_brutas
    except ValueError:
        misto = _carregar_via_mista()
        if misto is None:
            raise
        df_txt, res = misto

    df_txt = _deduplicar_colunas(df_txt)
    dec = res.decimal_usado
    df_num = pd.DataFrame({str(c): converter_serie_float(df_txt.iloc[:, i], decimal=dec) for i, c in enumerate(df_txt.columns)})
    mapa = mapear_colunas_impedancia(list(df_txt.columns), df_num, mapeamento_manual=mapeamento_manual)

    if mapa["Freq"] is None or ((mapa["Z_real"] is None or mapa["Z_imag"] is None) and (mapa["Z_mod"] is None or mapa["Phase"] is None)):
        misto = _carregar_via_mista()
        if misto is not None:
            df_m, meta_m = misto
            df_m = _deduplicar_colunas(df_m)
            df_num_m = pd.DataFrame(
                {str(c): converter_serie_float(df_m.iloc[:, i], decimal=meta_m.decimal_usado) for i, c in enumerate(df_m.columns)}
            )
            mapa_m = mapear_colunas_impedancia(list(df_m.columns), df_num_m, mapeamento_manual=mapeamento_manual)
            if mapa_m["Freq"] is not None and ((mapa_m["Z_real"] is not None and mapa_m["Z_imag"] is not None) or (mapa_m["Z_mod"] is not None and mapa_m["Phase"] is not None)):
                df_txt, res, dec, df_num, mapa = df_m, meta_m, meta_m.decimal_usado, df_num_m, mapa_m

    col_f = mapa["Freq"]
    if col_f is None:
        raise ValueError(f"Coluna de frequência (Hz) não identificada em '{nome_arquivo}'.")

    freq_vals = df_num[col_f].to_numpy(dtype=float) * escala_frequencia_header(col_f)
    sinal_invertido = False

    col_zr, col_zi = mapa["Z_real"], mapa["Z_imag"]
    col_mod, col_ph = mapa["Z_mod"], mapa["Phase"]

    if col_zr is not None and col_zi is not None:
        zr_vals = df_num[col_zr].to_numpy(dtype=float) * escala_impedancia_header(col_zr)
        zi_vals = df_num[col_zi].to_numpy(dtype=float) * escala_impedancia_header(col_zi)
        col_zi_low = col_zi.strip().lower()
        hdr_neg = col_zi_low.startswith("-") or "minus_z_imag" in col_zi_low or "neg_zim" in col_zi_low
        val_zi = zi_vals[np.isfinite(zi_vals)]
        maioria_pos = bool(len(val_zi) > 0 and float(np.median(val_zi)) > 0.0)
        if inverter_sinal_zim is True:
            zi_vals = -zi_vals
            sinal_invertido = True
        elif inverter_sinal_zim is None and (hdr_neg or maioria_pos):
            zi_vals = -zi_vals
            sinal_invertido = True
            if maioria_pos and not hdr_neg:
                avisos.append(f"Sinal de '{col_zi}' invertido automaticamente para manter -Z'' > 0.")
    elif col_mod is not None and col_ph is not None:
        mod_vals = df_num[col_mod].to_numpy(dtype=float) * escala_impedancia_header(col_mod)
        ph_raw = df_num[col_ph].to_numpy(dtype=float)
        eh_rad = bool(re.search(r"\brad(?:ianos?|ians?)?\b", col_ph, re.IGNORECASE))
        rad_vals = ph_raw if eh_rad else np.deg2rad(ph_raw)
        hdr_neg = col_ph.strip().startswith("-")
        if hdr_neg:
            rad_vals = -rad_vals
            sinal_invertido = True
        zr_vals = mod_vals * np.cos(rad_vals)
        zi_vals = mod_vals * np.sin(rad_vals)
        val_zi = zi_vals[np.isfinite(zi_vals)]
        maioria_pos = bool(len(val_zi) > 0 and float(np.median(val_zi)) > 0.0)
        if inverter_sinal_zim is True:
            zi_vals = -zi_vals
            sinal_invertido = True
        elif inverter_sinal_zim is None and maioria_pos and not hdr_neg:
            zi_vals = -zi_vals
            sinal_invertido = True
            avisos.append(f"Sinal da componente imaginária polar ('{col_ph}') ajustado automaticamente para manter -Z'' > 0.")
    else:
        raise ValueError(
            f"Colunas de impedância (Z' e Z'', ou |Z| e Fase) não identificadas em '{nome_arquivo}'."
        )

    df_base = pd.DataFrame({"Freq": freq_vals, "Z_real": zr_vals, "Z_imag": zi_vals})

    if mapa["C_real_arq"] is not None:
        df_base["C_real_arquivo_F"] = (
            df_num[mapa["C_real_arq"]].to_numpy(dtype=float) * _escala_capacitancia_header(mapa["C_real_arq"])
        )
    if mapa["C_imag_arq"] is not None:
        df_base["C_imag_arquivo_F"] = (
            df_num[mapa["C_imag_arq"]].to_numpy(dtype=float) * _escala_capacitancia_header(mapa["C_imag_arq"])
        )
    if mapa["Time"] is not None:
        df_base["Time_arq"] = df_num[mapa["Time"]].to_numpy(dtype=float)
    if mapa["Temperature"] is not None:
        df_base["Temperature_arq"] = df_num[mapa["Temperature"]].to_numpy(dtype=float)

    df_base = df_base.replace([np.inf, -np.inf], np.nan).dropna(subset=["Freq", "Z_real", "Z_imag"])
    df_base = df_base[df_base["Freq"] > 0.0]

    if df_base["Freq"].duplicated().any():
        n_dup = int(df_base["Freq"].duplicated().sum())
        df_base = df_base.drop_duplicates(subset=["Freq"], keep="first")
        avisos.append(f"{n_dup} frequência(s) duplicada(s) removida(s) na normalização.")

    df_base = df_base.sort_values("Freq", ascending=False).reset_index(drop=True)
    if len(df_base) < 3:
        raise ValueError(
            f"Apenas {len(df_base)} ponto(s) válido(s) com Freq > 0 em '{nome_arquivo}' (mínimo: 3)."
        )

    df_calc = calcular_grandezas_impedancia(df_base, geometria=geometria)
    df_final, qualidade = avaliar_qualidade_espectro(df_calc)
    avisos.extend(qualidade.avisos)

    meta_arq = extrair_metadados_nome(nome_arquivo, tokens_condicao=_TOKENS_CONDICAO_EIS)
    meta_hdr = _extrair_metadados_cabecalho_solartron(conteudo_bytes, res, opcoes)

    return EspectroImpedanciaCarregado(
        nome_arquivo=str(nome_arquivo),
        df=df_final,
        metadados=meta_arq,
        metadados_cabecalho=meta_hdr,
        leitura_meta=res,
        colunas_mapeadas=mapa,
        sinal_zim_invertido=sinal_invertido,
        qualidade=qualidade,
        avisos=avisos,
    )


def _sugerir_frequencias_referencia(f_min: float, f_max: float) -> Tuple[float, float, float]:
    """Sugere frequências de referência (baixa, média, alta) contidas dentro da faixa medida."""
    if f_max <= f_min:
        return (f_min, f_min, f_min)
    f_bf = 1.0 if f_min <= 1.0 <= f_max else f_min
    f_af = 1e4 if f_min <= 1e4 <= f_max else f_max
    f_mf_ideal = 100.0 if f_min <= 100.0 <= f_max else float(np.sqrt(f_bf * f_af))
    if not (f_bf <= f_mf_ideal <= f_af):
        f_mf_ideal = float(np.sqrt(f_min * f_max))
    return (float(f_bf), float(f_mf_ideal), float(f_af))


def _interpolar_em_log_freq(df_ord: pd.DataFrame, freq_alvo: float) -> Tuple[float, Dict[str, float]]:
    """Interpola em `log10(f)` crescente (clampando aos extremos se fora da banda medida)."""
    if df_ord.empty or "Freq" not in df_ord.columns:
        return float("nan"), {}
    f_arr = df_ord["Freq"].to_numpy(dtype=float)
    idx_valid = np.flatnonzero(np.isfinite(f_arr) & (f_arr > 0.0))
    if len(idx_valid) == 0:
        return float("nan"), {}
    ordem = idx_valid[np.argsort(f_arr[idx_valid], kind="mergesort")]
    f_cresc = f_arr[ordem]
    lf_cresc = np.log10(f_cresc)
    try:
        freq_num = float(freq_alvo)
    except (TypeError, ValueError):
        freq_num = float("nan")
    if not np.isfinite(freq_num) or freq_num <= 0.0:
        freq_num = float(f_cresc[0])
    f_clamped = float(np.clip(freq_num, float(f_cresc[0]), float(f_cresc[-1])))
    lf_alvo = float(np.log10(f_clamped))

    valores: Dict[str, float] = {}
    for col in ("Z_mod", "Z_real", "minus_Z_imag", "Phase_deg", "C_real_F", "C_esp_F_cm2", "eps_real"):
        if col in df_ord.columns:
            arr = df_ord[col].to_numpy(dtype=float)[ordem]
            if np.all(np.isfinite(arr)):
                valores[col] = float(np.interp(lf_alvo, lf_cresc, arr))
            else:
                ok = np.isfinite(arr)
                valores[col] = float(np.interp(lf_alvo, lf_cresc[ok], arr[ok])) if np.sum(ok) >= 1 else float("nan")
    return f_clamped, valores


def _encontrar_freq_pico_parabolico(f_desc: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Localiza pico máximo em `y(log10 f)` com refinamento parabólico local de 3 pontos quando interior."""
    ok = np.isfinite(f_desc) & (f_desc > 0.0) & np.isfinite(y)
    if int(np.sum(ok)) < 3:
        return float("nan"), float("nan")

    f_ok = f_desc[ok]
    y_ok = y[ok]
    ordem = np.argsort(f_ok, kind="mergesort")
    f_cresc = f_ok[ordem]
    y_cresc = y_ok[ordem]
    y_max = float(np.max(y_cresc))
    y_min = float(np.min(y_cresc))
    if y_max <= 0.0 or y_max <= y_min:
        return float("nan"), float("nan")

    idx = int(np.argmax(y_cresc))
    # Se o máximo está estritamente na borda (curva monotônica sem máximo interno real),
    # não reporta falso pico ou τ_RC artificial na extremidade da banda medida.
    if idx == 0 or idx == len(y_cresc) - 1:
        return float("nan"), float("nan")

    lf = np.log10(f_cresc)
    x0, x1, x2 = float(lf[idx - 1]), float(lf[idx]), float(lf[idx + 1])
    y0, y1, y2 = float(y_cresc[idx - 1]), float(y_cresc[idx]), float(y_cresc[idx + 1])
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if abs(denom) > 1e-18:
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
        b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
        if a < -1e-18:
            x_v = float(np.clip(-b / (2.0 * a), min(x0, x2), max(x0, x2)))
            c = y1 - a * x1 * x1 - b * x1
            y_v = float(a * x_v * x_v + b * x_v + c)
            return float(10.0 ** x_v), y_v
    return float(f_cresc[idx]), float(y_cresc[idx])


def _encontrar_freq_fase_45(f_desc: np.ndarray, phase_deg: np.ndarray) -> float:
    """Encontra frequência onde a fase cruza -45° (transição capacitivo/resistivo) em `log10(f)`."""
    ok = np.isfinite(f_desc) & (f_desc > 0.0) & np.isfinite(phase_deg)
    if int(np.sum(ok)) < 2:
        return float("nan")

    f_ok = f_desc[ok]
    ph_ok = phase_deg[ok]
    ordem = np.argsort(f_ok, kind="mergesort")
    f_c = f_ok[ordem]
    ph_c = ph_ok[ordem] + 45.0
    for idx in range(len(ph_c) - 1):
        y0, y1 = float(ph_c[idx]), float(ph_c[idx + 1])
        if y0 == 0.0:
            return float(f_c[idx])
        if y0 * y1 < 0.0:
            lf0, lf1 = math.log10(float(f_c[idx])), math.log10(float(f_c[idx + 1]))
            frac = abs(y0) / (abs(y0) + abs(y1))
            return float(10.0 ** (lf0 + frac * (lf1 - lf0)))
    if float(ph_c[-1]) == 0.0:
        return float(f_c[-1])
    return float("nan")


def extrair_metricas_impedancia(
    espectro: EspectroImpedanciaCarregado,
    *,
    freq_refs: Optional[Tuple[float, float, float]] = None,
    geometria: Optional[GeometriaDispositivo] = None,
    excluir_duvidosos: bool = False,
) -> Dict[str, Any]:
    """
    Extrai métricas-chave físicas, capacitivas e de relaxação de um espectro Solartron/SMaRT:
      - `R_HF_Ohm`, `Z_mod_LF_Ohm`
      - Valores em frequências de referência (BF, MF, AF): `|Z|`, `Z'`, `-Z''`, `Phase`, `C'`, `C'_esp`, `eps_real`
      - Pico de `-Z''` (`f_pico_zim_Hz`, `minus_Z_imag_pico_Ohm`, `tau_RC_s`) e pico de `C''` (`f_pico_cim_Hz`, `tau_C_s`)
      - Frequência de transição `f_45deg_Hz` e `tau_45deg_s`
      - Contadores de qualidade (`n_pontos`, `n_duvidosos`, `n_indutivos`, `frac_duvidosos_pct`)
    """
    if espectro.df.empty:
        df_calc = espectro.df.copy()
    else:
        df_calc = calcular_grandezas_impedancia(espectro.df, geometria=geometria)
    if excluir_duvidosos and "flag_qualidade_duvidosa" in df_calc.columns:
        df_uso = df_calc[~df_calc["flag_qualidade_duvidosa"]].reset_index(drop=True)
        if len(df_uso) < 3:
            df_uso = df_calc
    else:
        df_uso = df_calc

    f_arr = df_uso["Freq"].to_numpy(dtype=float) if (not df_uso.empty and "Freq" in df_uso.columns) else np.array([], dtype=float)
    idx_valid = np.flatnonzero(np.isfinite(f_arr) & (f_arr > 0.0))

    if len(idx_valid) == 0:
        f_min = f_max = r_hf = z_mod_lf = float("nan")
        f_bf_ef = f_mf_ef = f_af_ef = float("nan")
        vals_bf: Dict[str, float] = {}
        vals_mf: Dict[str, float] = {}
        vals_af: Dict[str, float] = {}
        f_pk_zim = minus_zim_pk = tau_rc = zr_no_pico = float("nan")
        f_pk_cim = c_imag_pk = tau_c = f_45 = tau_45 = float("nan")
    else:
        f_valid = f_arr[idx_valid]
        f_min, f_max = float(np.min(f_valid)), float(np.max(f_valid))
        idx_hf = int(idx_valid[int(np.argmax(f_valid))])
        idx_lf = int(idx_valid[int(np.argmin(f_valid))])
        r_hf = float(df_uso["Z_real"].iloc[idx_hf]) if "Z_real" in df_uso.columns else float("nan")
        z_mod_lf = float(df_uso["Z_mod"].iloc[idx_lf]) if "Z_mod" in df_uso.columns else float("nan")

        f_bf_req, f_mf_req, f_af_req = freq_refs or _sugerir_frequencias_referencia(f_min, f_max)

        f_bf_ef, vals_bf = _interpolar_em_log_freq(df_uso, f_bf_req)
        f_mf_ef, vals_mf = _interpolar_em_log_freq(df_uso, f_mf_req)
        f_af_ef, vals_af = _interpolar_em_log_freq(df_uso, f_af_req)

        f_pk_zim, minus_zim_pk = _encontrar_freq_pico_parabolico(
            f_arr, df_uso["minus_Z_imag"].to_numpy(dtype=float)
        )
        tau_rc = (1.0 / (2.0 * math.pi * f_pk_zim)) if (np.isfinite(f_pk_zim) and f_pk_zim > 0.0) else float("nan")
        zr_no_pico = (
            _interpolar_em_log_freq(df_uso, f_pk_zim)[1].get("Z_real", float("nan"))
            if np.isfinite(f_pk_zim)
            else float("nan")
        )

        f_pk_cim, c_imag_pk = _encontrar_freq_pico_parabolico(
            f_arr, df_uso["C_imag_F"].to_numpy(dtype=float)
        )
        tau_c = (1.0 / (2.0 * math.pi * f_pk_cim)) if (np.isfinite(f_pk_cim) and f_pk_cim > 0.0) else float("nan")

        f_45 = _encontrar_freq_fase_45(f_arr, df_uso["Phase_deg"].to_numpy(dtype=float))
        tau_45 = (1.0 / (2.0 * math.pi * f_45)) if (np.isfinite(f_45) and f_45 > 0.0) else float("nan")

    metricas: Dict[str, Any] = {
        "n_pontos": int(len(df_calc)),
        "n_pontos_analisados": int(len(df_uso)),
        "n_duvidosos": int(espectro.qualidade.n_duvidosos),
        "n_indutivos": int(espectro.qualidade.n_indutivos),
        "frac_duvidosos_pct": float(espectro.qualidade.frac_duvidosos_pct),
        "f_min_Hz": f_min,
        "f_max_Hz": f_max,
        "R_HF_Ohm": r_hf,
        "Z_mod_LF_Ohm": z_mod_lf,
        "f_ref_BF_Hz": f_bf_ef,
        "f_ref_MF_Hz": f_mf_ef,
        "f_ref_AF_Hz": f_af_ef,
        "Z_mod_BF_Ohm": vals_bf.get("Z_mod", float("nan")),
        "Z_mod_MF_Ohm": vals_mf.get("Z_mod", float("nan")),
        "Z_mod_AF_Ohm": vals_af.get("Z_mod", float("nan")),
        "Z_real_BF_Ohm": vals_bf.get("Z_real", float("nan")),
        "Z_real_AF_Ohm": vals_af.get("Z_real", float("nan")),
        "minus_Z_imag_BF_Ohm": vals_bf.get("minus_Z_imag", float("nan")),
        "Phase_BF_deg": vals_bf.get("Phase_deg", float("nan")),
        "Phase_MF_deg": vals_mf.get("Phase_deg", float("nan")),
        "Phase_AF_deg": vals_af.get("Phase_deg", float("nan")),
        "C_real_BF_F": vals_bf.get("C_real_F", float("nan")),
        "C_real_MF_F": vals_mf.get("C_real_F", float("nan")),
        "C_real_AF_F": vals_af.get("C_real_F", float("nan")),
        "f_pico_zim_Hz": f_pk_zim,
        "minus_Z_imag_pico_Ohm": minus_zim_pk,
        "Z_real_no_pico_Ohm": zr_no_pico,
        "tau_RC_s": tau_rc,
        "f_pico_cim_Hz": f_pk_cim,
        "C_imag_pico_F": c_imag_pk,
        "tau_C_s": tau_c,
        "f_45deg_Hz": f_45,
        "tau_45deg_s": tau_45,
    }

    if geometria is not None and geometria.tem_area:
        metricas["C_esp_BF_F_cm2"] = vals_bf.get("C_esp_F_cm2", float("nan"))
        metricas["C_esp_MF_F_cm2"] = vals_mf.get("C_esp_F_cm2", float("nan"))
        metricas["C_esp_AF_F_cm2"] = vals_af.get("C_esp_F_cm2", float("nan"))
        if geometria.tem_espessura:
            metricas["eps_real_BF"] = vals_bf.get("eps_real", float("nan"))
            metricas["eps_real_MF"] = vals_mf.get("eps_real", float("nan"))
            metricas["eps_real_AF"] = vals_af.get("eps_real", float("nan"))

    return metricas


def comparar_espectros_impedancia(
    linhas_resumo: Sequence[Mapping[str, Any]],
    *,
    indice_referencia: int = 0,
) -> pd.DataFrame:
    """
    Calcula variações relativas (`%`) e diferenças absolutas de cada espectro em relação ao
    espectro de referência selecionado (ex.: estado inicial / antes da exposição).
    """
    if not linhas_resumo:
        return pd.DataFrame()
    idx_ref = max(0, min(int(indice_referencia), len(linhas_resumo) - 1))
    ref = linhas_resumo[idx_ref]

    def _rel_pct(val: Any, val_ref: Any) -> float:
        try:
            fv, fr = float(val), float(val_ref)
        except (TypeError, ValueError):
            return float("nan")
        if not (np.isfinite(fv) and np.isfinite(fr)) or abs(fr) <= 1e-30:
            return float("nan")
        return float(((fv - fr) / abs(fr)) * 100.0)

    def _razao(val: Any, val_ref: Any) -> float:
        try:
            fv, fr = float(val), float(val_ref)
        except (TypeError, ValueError):
            return float("nan")
        if not (np.isfinite(fv) and np.isfinite(fr)) or abs(fr) <= 1e-30:
            return float("nan")
        return float(fv / fr)

    def _dif_abs(val: Any, val_ref: Any) -> float:
        try:
            fv, fr = float(val), float(val_ref)
        except (TypeError, ValueError):
            return float("nan")
        if not (np.isfinite(fv) and np.isfinite(fr)):
            return float("nan")
        return float(fv - fr)

    linhas_comp: List[Dict[str, Any]] = []
    for pos, row in enumerate(linhas_resumo):
        delta_ph = _dif_abs(row.get("Phase_BF_deg"), ref.get("Phase_BF_deg"))
        linhas_comp.append(
            {
                "Curva": row.get("Rotulo", f"Curva #{pos + 1}"),
                "Referência": "Ref." if pos == idx_ref else "",
                "Δ|Z|_BF (%)": _rel_pct(row.get("Z_mod_BF_Ohm"), ref.get("Z_mod_BF_Ohm")),
                "Δ|Z|_MF (%)": _rel_pct(row.get("Z_mod_MF_Ohm"), ref.get("Z_mod_MF_Ohm")),
                "Δ|Z|_AF (%)": _rel_pct(row.get("Z_mod_AF_Ohm"), ref.get("Z_mod_AF_Ohm")),
                "ΔC'_BF (%)": _rel_pct(row.get("C_real_BF_F"), ref.get("C_real_BF_F")),
                "ΔC'_AF (%)": _rel_pct(row.get("C_real_AF_F"), ref.get("C_real_AF_F")),
                "ΔR_HF (%)": _rel_pct(row.get("R_HF_Ohm"), ref.get("R_HF_Ohm")),
                "Δτ_RC (%)": _rel_pct(row.get("tau_RC_s"), ref.get("tau_RC_s")),
                "Razão τ_RC / τ_ref": _razao(row.get("tau_RC_s"), ref.get("tau_RC_s")),
                "ΔFase_BF (°)": delta_ph,
            }
        )
    return pd.DataFrame(linhas_comp)


def metricas_para_registro_impedancia(metricas: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Filtra métricas escalares finitas e suas unidades para envio seguro ao `core/resultados.py`."""
    payload: Dict[str, Any] = {}
    unidades: Dict[str, str] = {}
    for chave_m, unid in UNIDADES_IMPEDANCIA_REGISTRO.items():
        if chave_m not in metricas:
            continue
        val = metricas[chave_m]
        if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
            fv = float(val)
            if np.isfinite(fv):
                payload[chave_m] = int(round(fv)) if chave_m == "n_duvidosos" else fv
                unidades[chave_m] = unid
    return payload, unidades


def formatar_tabela_resumo_impedancia(
    df_tabela: pd.DataFrame,
    usar_virgula: bool = True,
) -> pd.DataFrame:
    """
    Formata uma tabela numérica de resumo ou comparação apenas para exibição na UI,
    respeitando `usar_virgula` sem modificar o DataFrame numérico original.
    """
    if df_tabela.empty:
        return df_tabela.copy()

    df_out = df_tabela.copy()
    colunas_int = {"n_pontos", "n_pontos_analisados", "n_duvidosos", "n_indutivos"}
    colunas_fixas_2 = {
        "frac_duvidosos_pct",
        "Phase_BF_deg",
        "Phase_MF_deg",
        "Phase_AF_deg",
        "eps_real_BF",
        "eps_real_MF",
        "eps_real_AF",
        "ΔFase_BF (°)",
        "Δ|Z|_BF (%)",
        "Δ|Z|_MF (%)",
        "Δ|Z|_AF (%)",
        "ΔC'_BF (%)",
        "ΔC'_AF (%)",
        "ΔR_HF (%)",
        "Δτ_RC (%)",
        "Razão τ_RC / τ_ref",
    }

    for col in df_out.columns:
        if pd.api.types.is_bool_dtype(df_out[col]) or not pd.api.types.is_numeric_dtype(df_out[col]):
            continue
        if col in colunas_int:
            df_out[col] = df_out[col].apply(
                lambda v: "—" if pd.isna(v) or not np.isfinite(float(v)) else f"{int(round(float(v)))}"
            )
        elif col in colunas_fixas_2:
            df_out[col] = df_out[col].apply(
                lambda v: "—" if pd.isna(v) or not np.isfinite(float(v)) else fmt_num(float(v), 2, usar_virgula)
            )
        else:
            df_out[col] = df_out[col].apply(
                lambda v: "—"
                if pd.isna(v) or not np.isfinite(float(v))
                else fmt_cientifico(float(v), 3, None, usar_virgula)
            )
    return df_out


COLUNAS_IDENTIFICACAO_RESUMO: Tuple[str, ...] = ("Rotulo", "Amostra", "Condicao", "Arquivo")

GRUPOS_METRICAS_RESUMO: Dict[str, Tuple[str, ...]] = {
    "Relaxação & τ_RC": (
        "R_HF_Ohm",
        "Z_mod_LF_Ohm",
        "f_pico_zim_Hz",
        "minus_Z_imag_pico_Ohm",
        "Z_real_no_pico_Ohm",
        "tau_RC_s",
        "f_pico_cim_Hz",
        "C_imag_pico_F",
        "tau_C_s",
        "f_45deg_Hz",
        "tau_45deg_s",
    ),
    "Referências BF / MF / AF": (
        "f_ref_BF_Hz",
        "f_ref_MF_Hz",
        "f_ref_AF_Hz",
        "Z_mod_BF_Ohm",
        "Z_mod_MF_Ohm",
        "Z_mod_AF_Ohm",
        "Z_real_BF_Ohm",
        "Z_real_AF_Ohm",
        "minus_Z_imag_BF_Ohm",
        "Phase_BF_deg",
        "Phase_MF_deg",
        "Phase_AF_deg",
    ),
    "Capacitância & Dielétrico": (
        "C_real_BF_F",
        "C_real_MF_F",
        "C_real_AF_F",
        "C_esp_BF_F_cm2",
        "C_esp_MF_F_cm2",
        "C_esp_AF_F_cm2",
        "eps_real_BF",
        "eps_real_MF",
        "eps_real_AF",
    ),
    "Qualidade & Faixa": (
        "n_pontos",
        "n_pontos_analisados",
        "n_duvidosos",
        "n_indutivos",
        "frac_duvidosos_pct",
        "f_min_Hz",
        "f_max_Hz",
    ),
}


def filtrar_e_ordenar_resumo_impedancia(
    df_resumo: pd.DataFrame,
    *,
    grupos_ativos: Optional[Sequence[str]] = None,
    ordenar_por: Optional[str] = None,
    ascendente: bool = True,
) -> pd.DataFrame:
    """
    Filtra grupos de métricas e ordena a tabela resumo sem mutar o DataFrame original.
    """
    if df_resumo.empty:
        return df_resumo.copy()

    df_out = df_resumo.copy()
    if ordenar_por and ordenar_por in df_out.columns:
        df_out = df_out.sort_values(
            by=ordenar_por,
            ascending=bool(ascendente),
            na_position="last",
            kind="mergesort",
        )

    if grupos_ativos is not None:
        colunas_sel: List[str] = [c for c in COLUNAS_IDENTIFICACAO_RESUMO if c in df_out.columns]
        for grupo in grupos_ativos:
            for col in GRUPOS_METRICAS_RESUMO.get(grupo, ()):
                if col in df_out.columns and col not in colunas_sel:
                    colunas_sel.append(col)
        if colunas_sel:
            df_out = df_out[colunas_sel]

    return df_out.reset_index(drop=True)


def resumo_admitancia_impedancia(
    espectros_proc: Sequence[Mapping[str, Any]],
    *,
    incluir_sigma: bool = False,
) -> pd.DataFrame:
    """
    Extrai resumo rápido de admitância (`G`, `|B|`, `|Y|`) e opcionalmente condutividade AC (`σ'_AC`)
    em baixa frequência (BF) e alta frequência (AF) para a sub-aba `Admitância & σ_AC`.
    """
    linhas: List[Dict[str, Any]] = []
    for idx, item in enumerate(espectros_proc):
        df = item["df"]
        if df.empty:
            continue
        if "Freq" in df.columns:
            f_arr = df["Freq"].to_numpy(dtype=float)
            idx_valid = np.flatnonzero(np.isfinite(f_arr) & (f_arr > 0.0))
            if len(idx_valid) == 0:
                continue
            f_valid = f_arr[idx_valid]
            idx_af = int(idx_valid[int(np.argmax(f_valid))])
            idx_bf = int(idx_valid[int(np.argmin(f_valid))])
        else:
            idx_af = 0
            idx_bf = len(df) - 1

        lbl = str(item.get("label") or f"Espectro {idx + 1}")
        g = df["G_S"].to_numpy(dtype=float)
        b_abs = np.abs(df["B_S"].to_numpy(dtype=float))
        y_mod = df["Y_mod_S"].to_numpy(dtype=float)
        g_fin = g[np.isfinite(g)]

        row: Dict[str, Any] = {
            "Espectro": lbl,
            "G_BF_S": float(g[idx_bf]) if np.isfinite(g[idx_bf]) else float("nan"),
            "G_AF_S": float(g[idx_af]) if np.isfinite(g[idx_af]) else float("nan"),
            "G_max_S": float(np.max(g_fin)) if len(g_fin) else float("nan"),
            "B_abs_BF_S": float(b_abs[idx_bf]) if np.isfinite(b_abs[idx_bf]) else float("nan"),
            "B_abs_AF_S": float(b_abs[idx_af]) if np.isfinite(b_abs[idx_af]) else float("nan"),
            "Y_mod_BF_S": float(y_mod[idx_bf]) if np.isfinite(y_mod[idx_bf]) else float("nan"),
            "Y_mod_AF_S": float(y_mod[idx_af]) if np.isfinite(y_mod[idx_af]) else float("nan"),
        }
        if incluir_sigma and "sigma_ac_S_m" in df.columns:
            sig = df["sigma_ac_S_m"].to_numpy(dtype=float)
            sig_fin = sig[np.isfinite(sig)]
            row["sigma_ac_BF_S_m"] = float(sig[idx_bf]) if np.isfinite(sig[idx_bf]) else float("nan")
            row["sigma_ac_AF_S_m"] = float(sig[idx_af]) if np.isfinite(sig[idx_af]) else float("nan")
            row["sigma_ac_max_S_m"] = float(np.max(sig_fin)) if len(sig_fin) else float("nan")
        linhas.append(row)
    return pd.DataFrame(linhas)


def _normalizar_cor_hex(cor: Any, fallback: str = "#1F618D") -> str:
    """Garante uma string hexadecimal `#RRGGBB` válida para widgets e gráficos."""
    return normalizar_cor_hex(cor, fallback=fallback, maiusculas=True)


def calcular_limites_log_frequencia(
    espectros: Sequence[EspectroImpedanciaCarregado],
) -> Tuple[float, float]:
    """Calcula `(log_min, log_max)` em `log10(f / Hz)` sobre todos os espectros carregados."""
    f_mins: List[float] = []
    f_maxs: List[float] = []
    for esp in espectros:
        f_vals = esp.df["Freq"].to_numpy(dtype=float)
        f_pos = f_vals[np.isfinite(f_vals) & (f_vals > 0.0)]
        if len(f_pos):
            f_mins.append(float(np.min(f_pos)))
            f_maxs.append(float(np.max(f_pos)))
    if not f_mins or not f_maxs:
        return (0.0, 0.0)
    f_min_all = min(f_mins)
    f_max_all = max(f_maxs)
    log_min = float(np.floor(np.log10(max(1e-6, f_min_all)) * 10.0) / 10.0)
    log_max = float(np.ceil(np.log10(max(1e-5, f_max_all)) * 10.0) / 10.0)
    return (log_min, log_max)


def recortar_espectro_por_frequencia(
    espectro: EspectroImpedanciaCarregado,
    faixa_log_f: Optional[Tuple[float, float]],
) -> Optional[EspectroImpedanciaCarregado]:
    """
    Recorta o espectro para a janela `[10**lo, 10**hi]` Hz sem mutar o espectro original.
    Retorna `None` se nenhum ponto permanecer na janela selecionada.
    """
    if faixa_log_f is None:
        return espectro

    lo = float(min(faixa_log_f[0], faixa_log_f[1]))
    hi = float(max(faixa_log_f[0], faixa_log_f[1]))
    f_vals = espectro.df["Freq"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lf = np.where(np.isfinite(f_vals) & (f_vals > 0.0), np.log10(f_vals), np.nan)
    mask = np.isfinite(lf) & (lf >= lo - 1e-6) & (lf <= hi + 1e-6)
    df_rec = espectro.df.loc[mask].reset_index(drop=True)
    if df_rec.empty:
        return None

    n_total = int(len(df_rec))
    n_ind = int(df_rec["flag_indutivo"].sum()) if "flag_indutivo" in df_rec.columns else 0
    n_zre = int(df_rec["flag_zre_negativo"].sum()) if "flag_zre_negativo" in df_rec.columns else 0
    n_rui = int(df_rec["flag_ruido_extremo"].sum()) if "flag_ruido_extremo" in df_rec.columns else 0
    n_duv = int(df_rec["flag_qualidade_duvidosa"].sum()) if "flag_qualidade_duvidosa" in df_rec.columns else 0
    frac_duv = (100.0 * n_duv / n_total) if n_total > 0 else 0.0

    avisos_qual_rec = _gerar_avisos_qualidade(n_ind, n_zre, n_rui)
    avisos_qual_antigos = set(espectro.qualidade.avisos)
    avisos_rec = [av for av in espectro.avisos if av not in avisos_qual_antigos] + list(avisos_qual_rec)

    qual_rec = DiagnosticoQualidadeEIS(
        n_total=n_total,
        n_indutivos=n_ind,
        n_zre_negativos=n_zre,
        n_ruido_extremo=n_rui,
        n_duvidosos=n_duv,
        frac_duvidosos_pct=frac_duv,
        avisos=avisos_qual_rec,
    )
    return EspectroImpedanciaCarregado(
        nome_arquivo=espectro.nome_arquivo,
        df=df_rec,
        metadados=espectro.metadados,
        metadados_cabecalho=dict(espectro.metadados_cabecalho),
        leitura_meta=espectro.leitura_meta,
        colunas_mapeadas=dict(espectro.colunas_mapeadas),
        sinal_zim_invertido=espectro.sinal_zim_invertido,
        qualidade=qual_rec,
        avisos=avisos_rec,
    )


def sugerir_rotulo_curva(meta: MetadadosArquivo, nome_arquivo: str) -> str:
    """Sugere rótulo padrão para a curva a partir dos metadados editados e do nome do arquivo."""
    amostra = str(meta.amostra or "").strip()
    condicao = str(meta.condicao or "").strip()
    if amostra and condicao and condicao != "Padrão":
        return f"{amostra} ({condicao})"
    if amostra:
        return amostra
    stem, _ = extrair_stem_e_extensao(str(nome_arquivo))
    return stem or str(nome_arquivo)


def _identificador_unico_espectro(
    espectro: EspectroImpedanciaCarregado,
    ocorrencia: int = 0,
) -> str:
    """
    Gera identificador curto estável baseado no arquivo e no conteúdo numérico
    (independente da ordem de upload), garantindo chaves únicas sem colisão.
    """
    df = espectro.df
    partes = [
        str(espectro.nome_arquivo),
        str(len(df)),
        f"{float(df['Freq'].iloc[0]):.8g}" if not df.empty else "",
        f"{float(df['Freq'].iloc[-1]):.8g}" if not df.empty else "",
        f"{float(df['Z_real'].iloc[0]):.8g}" if not df.empty else "",
        f"{float(df['Z_imag'].iloc[0]):.8g}" if not df.empty else "",
        str(int(ocorrencia)),
    ]
    return hashlib.sha1("|".join(partes).encode("utf-8")).hexdigest()[:10]


def aplicar_personalizacao_curvas(
    pares_base: Sequence[Tuple[EspectroImpedanciaCarregado, MetadadosArquivo]],
    configuracoes: Sequence[Mapping[str, Any]],
    cfg_plot: Mapping[str, Any],
    *,
    faixa_log_f: Optional[Tuple[float, float]] = None,
) -> List[Dict[str, Any]]:
    """
    Aplica visibilidade individual (`Exibir #N`), legenda editada, cor, marcador e recorte
    de frequência sobre os espectros carregados, garantindo unicidade estrita de rótulos.
    """
    curvas_ativas: List[Dict[str, Any]] = []
    usados: set[str] = set()
    for idx, (esp, meta_ed) in enumerate(pares_base):
        cfg_c = configuracoes[idx] if idx < len(configuracoes) else {}
        if not bool(cfg_c.get("ativa", True)):
            continue

        esp_rec = recortar_espectro_por_frequencia(esp, faixa_log_f)
        if esp_rec is None:
            continue

        rotulo_sug = sugerir_rotulo_curva(meta_ed, esp.nome_arquivo)
        rotulo_raw = str(cfg_c.get("label") if cfg_c.get("label") is not None else "").strip()
        rotulo = rotulo_raw or rotulo_sug
        if rotulo in usados:
            rotulo_arq = f"{rotulo} [{esp.nome_arquivo}]"
            if rotulo_arq not in usados:
                rotulo = rotulo_arq
            else:
                k = 2
                while f"{rotulo_arq} (#{k})" in usados:
                    k += 1
                rotulo = f"{rotulo_arq} (#{k})"
        usados.add(rotulo)

        cor_default = _normalizar_cor_hex(cor_da_paleta(idx, cfg_plot))
        cor = _normalizar_cor_hex(cfg_c.get("color"), fallback=cor_default)
        mk_req = str(cfg_c.get("marker") or "").strip()
        marker = mk_req if mk_req else _MARCADORES[idx % len(_MARCADORES)]

        curvas_ativas.append(
            {
                "indice_original": idx,
                "nome_canonico": str(cfg_c.get("nome_canonico") or rotulo_sug),
                "label": rotulo,
                "color": cor,
                "marker": marker,
                "espectro": esp_rec,
                "meta": meta_ed,
            }
        )
    return curvas_ativas


def _resolver_escala_z(
    series: Sequence[Mapping[str, Any]],
    col_ref: str,
    *,
    unidade_z: str = "auto",
    normalizado_area: bool = False,
) -> Tuple[float, str]:
    """Resolve divisor e rótulo de unidade de impedância (`Ω`, `kΩ`, `MΩ` e sufixo `·cm²`)."""
    mapa_unidades = {"Ω": 1.0, "kΩ": 1e3, "MΩ": 1e6}
    unid_norm = str(unidade_z or "auto").strip()
    if unid_norm in mapa_unidades:
        escala, base_unid = mapa_unidades[unid_norm], unid_norm
    else:
        vals_ref = np.concatenate([np.abs(s["df"][col_ref].to_numpy(dtype=float)) for s in series])
        vals_fin = vals_ref[np.isfinite(vals_ref)]
        med_ref = float(np.nanmedian(vals_fin)) if len(vals_fin) else 0.0
        if med_ref >= 1e6:
            escala, base_unid = 1e6, "MΩ"
        elif med_ref >= 1e3:
            escala, base_unid = 1e3, "kΩ"
        else:
            escala, base_unid = 1.0, "Ω"
    return escala, (f"{base_unid}·cm²" if normalizado_area else base_unid)


def _calcular_limites_z(
    series: Sequence[Mapping[str, Any]],
    col_x: str,
    col_y: str,
    escala: float,
    *,
    modo_escala: str,
    z_min_manual: float,
    z_max_manual: float,
    exibir_cauda_indutiva: bool,
) -> Optional[Tuple[float, float]]:
    """Calcula limites compartilhados ou manuais para eixos de impedância (`Z'` / `-Z''`)."""
    modo = str(modo_escala or "auto_independente").strip().lower()
    if modo == "igualada_auto":
        vals_x = np.concatenate([s["df"][col_x].to_numpy(dtype=float) / escala for s in series])
        vals_y = np.concatenate([s["df"][col_y].to_numpy(dtype=float) / escala for s in series])
        fx = vals_x[np.isfinite(vals_x)]
        fy = vals_y[np.isfinite(vals_y)]
        if not len(fx) and not len(fy):
            return None
        max_auto = max(float(np.max(fx)) if len(fx) else 0.0, float(np.max(fy)) if len(fy) else 0.0, 0.0)
        min_auto = min(float(np.min(fx)) if len(fx) else 0.0, float(np.min(fy)) if len(fy) else 0.0, 0.0)
        if exibir_cauda_indutiva:
            span = max(max_auto - min_auto, 1e-12)
            return (min_auto - 0.04 * span, max_auto + 0.06 * span)
        return (0.0, max(max_auto * 1.06, 1e-12))
    if modo == "manual":
        z_lo = float(z_min_manual)
        z_hi = max(float(z_max_manual), z_lo + 1e-9)
        return (z_lo, z_hi)
    return None


# ==============================================================================
# FUNÇÕES PURAS DE PLOTAGEM (padrão OriginPro + `cfg_plot`)
# ==============================================================================
def plotar_nyquist_impedancia(
    series: Sequence[Mapping[str, Any]],
    cfg_plot: Mapping[str, Any],
    *,
    normalizado_area: bool = False,
    aspecto_1_1: bool = True,
    marcar_duvidosos: bool = True,
    conectar_linhas: bool = False,
    marcar_decadas: bool = False,
    exibir_cauda_indutiva: bool = False,
    unidade_z: str = "auto",
    modo_escala: str = "auto_independente",
    z_min_manual: float = 0.0,
    z_max_manual: float = 800.0,
    anotacao_interna: str = "",
    legenda_loc: str = "upper right",
    titulo: Optional[str] = None,
    rotulo_duvidoso: str = "Ponto sinalizado (-Z'' ≤ 0 / ruído)",
) -> Figure:
    """
    Plota Nyquist (`-Z''` vs. `Z'`) absoluto ou normalizado por área no estilo OriginPro/add-on 3,
    com suporte a décadas `10ⁿ Hz`, cauda indutiva, anotação interna, escala igualada/manual
    e sinalização não destrutiva de pontos atípicos.
    """
    if not series:
        raise ValueError("Nenhuma série disponível para o diagrama de Nyquist.")

    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.6)), float(cfg_plot.get("fig_h", 5.6))),
        dpi=150,
    )
    try:
        lw, ms = estilo_serie_cfg(cfg_plot)
        font_labels = int(cfg_plot.get("font_labels", 12))
        font_ticks = int(cfg_plot.get("font_ticks", 10))

        usar_norm = bool(normalizado_area) and all(
            "Z_real_Ohm_cm2" in s["df"].columns and "minus_Z_imag_Ohm_cm2" in s["df"].columns
            for s in series
        )
        if usar_norm:
            col_x, col_y = "Z_real_Ohm_cm2", "minus_Z_imag_Ohm_cm2"
            escala, unid_str = _resolver_escala_z(series, col_x, unidade_z=unidade_z, normalizado_area=True)
            xlabel, ylabel = f"Z' · A ({unid_str})", f"-Z'' · A ({unid_str})"
        else:
            col_x, col_y = "Z_real", "minus_Z_imag"
            escala, unid_str = _resolver_escala_z(series, col_x, unidade_z=unidade_z, normalizado_area=False)
            xlabel, ylabel = f"Z' ({unid_str})", f"-Z'' ({unid_str})"

        ls = "-" if conectar_linhas else "none"
        marcou_duv = False

        for idx, item in enumerate(series):
            df = item["df"]
            cor = str(item.get("color") or cor_da_paleta(idx, cfg_plot))
            mk = str(item.get("marker") or _MARCADORES[idx % len(_MARCADORES)])
            x = df[col_x].to_numpy(dtype=float) / escala
            y = df[col_y].to_numpy(dtype=float) / escala
            f_p = df["Freq"].to_numpy(dtype=float)

            ax.plot(
                x,
                y,
                linestyle=ls,
                linewidth=max(1.0, lw * 0.8) if conectar_linhas else 0.0,
                marker=mk,
                color=cor,
                markersize=max(4.5, ms),
                label=str(item.get("label") or f"Espectro {idx + 1}"),
                zorder=3 + idx,
            )

            if marcar_decadas and len(f_p) >= 3:
                mask_f_pos = np.isfinite(f_p) & (f_p > 0.0)
                f_pos = f_p[mask_f_pos]
                if len(f_pos) >= 3:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        lf_p = np.where(mask_f_pos, np.log10(np.where(mask_f_pos, f_p, 1.0)), np.nan)
                    decs_int = range(
                        int(np.ceil(np.log10(float(np.min(f_pos))))),
                        int(np.floor(np.log10(float(np.max(f_pos))))) + 1,
                    )
                    for d_exp in decs_int:
                        alvo_f = 10.0 ** d_exp
                        dist_dec = np.where(mask_f_pos, np.abs(lf_p - d_exp), np.inf)
                        idx_d = int(np.argmin(dist_dec))
                        if (
                            dist_dec[idx_d] <= 0.15
                            and np.isfinite(x[idx_d])
                            and np.isfinite(y[idx_d])
                        ):
                            ax.plot(
                                x[idx_d],
                                y[idx_d],
                                marker="o",
                                linestyle="none",
                                markersize=6.2,
                                markerfacecolor="none",
                                markeredgecolor="black",
                                markeredgewidth=1.1,
                                zorder=6 + idx,
                            )
                            ax.annotate(
                                f"10$^{{{d_exp}}}$" if d_exp >= 3 or d_exp < 0 else f"{int(alvo_f)}",
                                (x[idx_d], y[idx_d]),
                                textcoords="offset points",
                                xytext=(4, 5),
                                fontsize=max(7, font_ticks - 2),
                                color="#111111",
                                zorder=7 + idx,
                            )

            if marcar_duvidosos and "flag_qualidade_duvidosa" in df.columns:
                m_duv = df["flag_qualidade_duvidosa"].to_numpy(dtype=bool)
                if np.any(m_duv):
                    ax.plot(
                        x[m_duv],
                        y[m_duv],
                        linestyle="none",
                        marker="x",
                        color="#C0392B",
                        markersize=max(6.0, ms * 1.4),
                        markeredgewidth=1.4,
                        label=rotulo_duvidoso if not marcou_duv else "",
                        zorder=10,
                    )
                    marcou_duv = True

        lim_nyq = _calcular_limites_z(
            series,
            col_x,
            col_y,
            escala,
            modo_escala=modo_escala,
            z_min_manual=z_min_manual,
            z_max_manual=z_max_manual,
            exibir_cauda_indutiva=exibir_cauda_indutiva,
        )
        if lim_nyq is not None:
            ax.set_xlim(lim_nyq)
            ax.set_ylim(lim_nyq)
            if lim_nyq[0] < 0.0:
                ax.axhline(0.0, color="black", lw=0.75, ls="--", zorder=1)
        else:
            vals_x_all = np.concatenate([s["df"][col_x].to_numpy(dtype=float) / escala for s in series])
            if not (exibir_cauda_indutiva and np.any(vals_x_all < 0.0)) and float(ax.get_xlim()[1]) > 0.0:
                ax.set_xlim(left=0.0)
            if not exibir_cauda_indutiva:
                if float(ax.get_ylim()[1]) > 0.0:
                    ax.set_ylim(bottom=0.0)
            else:
                ax.axhline(0.0, color="black", lw=0.75, ls="--", zorder=1)

        if aspecto_1_1:
            ax.set_aspect("equal", adjustable="box")

        if anotacao_interna and str(anotacao_interna).strip():
            ax.text(
                0.62,
                0.48,
                str(anotacao_interna).replace("\\n", "\n"),
                transform=ax.transAxes,
                fontsize=font_labels,
            )

        aplicar_estilo_figura(
            fig,
            ax,
            cfg_plot,
            xlabel=xlabel,
            ylabel=ylabel,
            titulo=titulo,
            legenda_loc=legenda_loc,
        )
        return fig
    except Exception:
        plt.close(fig)
        raise


def plotar_bode_impedancia(
    series: Sequence[Mapping[str, Any]],
    cfg_plot: Mapping[str, Any],
    *,
    modo: str = "modulo_fase",
    log_y_principal: Optional[bool] = None,
    fase_invertida: bool = True,
    notacao_potencia: bool = True,
    unidade_z: str = "auto",
    modo_escala: str = "igualada_auto",
    z_min_manual: float = 0.0,
    z_max_manual: float = 800.0,
    exibir_cauda_indutiva: bool = False,
    marcar_duvidosos: bool = False,
    legenda_loc: str = "best",
    titulo: Optional[str] = None,
    rotulo_freq: str = "Frequência, f (Hz)",
    rotulo_fase_inv: str = "-Fase, -θ (°)",
    rotulo_fase_bruta: str = "Fase, θ (°)",
    rotulo_grupo_fase_inv: str = "-Fase (°)",
    rotulo_grupo_fase_bruta: str = "Fase (°)",
    rotulo_duvidoso: str = "Ponto sinalizado",
) -> Figure:
    """
    Plota Diagrama de Bode em eixo duplo no estilo OriginPro / add-on 3:
      - `re_im`: `Z'` (marcador cheio) no eixo esquerdo e `-Z''` (marcador vazado) no direito
      - `modulo_fase`: `|Z|` (marcador cheio) no eixo esquerdo e `-θ` ou `θ` (marcador vazado) no direito
    """
    if not series:
        raise ValueError("Nenhuma série disponível para o diagrama de Bode.")

    fig, ax1 = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.4))),
        dpi=150,
    )
    try:
        ax2 = ax1.twinx()
        lw, ms = estilo_serie_cfg(cfg_plot)
        usar_virgula = bool(cfg_plot.get("usar_virgula", True))
        font_labels = int(cfg_plot.get("font_labels", 12))
        font_legend = int(cfg_plot.get("font_legend", 10))

        eh_re_im = str(modo).strip().lower() == "re_im"
        usar_log_y1 = (not eh_re_im) if log_y_principal is None else bool(log_y_principal)
        col_ref = "Z_real" if eh_re_im else "Z_mod"
        escala, unid_str = _resolver_escala_z(series, col_ref, unidade_z=unidade_z, normalizado_area=False)

        if usar_log_y1:
            tem_y1_pos = any(
                bool(
                    np.any(
                        np.isfinite(s["df"]["Freq"].to_numpy(dtype=float))
                        & (s["df"]["Freq"].to_numpy(dtype=float) > 0.0)
                        & np.isfinite(s["df"][col_ref].to_numpy(dtype=float) / escala)
                        & ((s["df"][col_ref].to_numpy(dtype=float) / escala) > 0.0)
                    )
                )
                for s in series
            )
            if not tem_y1_pos:
                usar_log_y1 = False

        handles_esq: List[Line2D] = []
        handles_dir: List[Line2D] = []
        handle_duv: Optional[Line2D] = None
        f_pos_globais: List[float] = []

        for idx, item in enumerate(series):
            df = item["df"]
            f = df["Freq"].to_numpy(dtype=float)
            cor = str(item.get("color") or cor_da_paleta(idx, cfg_plot))
            mk = str(item.get("marker") or _MARCADORES[idx % len(_MARCADORES)])
            lbl = str(item.get("label") or f"Espectro {idx + 1}")

            if eh_re_im:
                y1 = df["Z_real"].to_numpy(dtype=float) / escala
                y2 = df["minus_Z_imag"].to_numpy(dtype=float) / escala
                ls2 = "-"
            else:
                y1 = df["Z_mod"].to_numpy(dtype=float) / escala
                ph_raw = df["Phase_deg"].to_numpy(dtype=float)
                y2 = -ph_raw if fase_invertida else ph_raw
                ls2 = "--"

            f_ok = f[np.isfinite(f) & (f > 0.0)]
            if len(f_ok):
                f_pos_globais.extend([float(np.min(f_ok)), float(np.max(f_ok))])

            m1 = np.isfinite(f) & (f > 0.0) & np.isfinite(y1)
            if usar_log_y1:
                m1 = m1 & (y1 > 0.0)
            m2 = np.isfinite(f) & (f > 0.0) & np.isfinite(y2)

            if np.any(m1):
                (l1,) = ax1.plot(
                    f[m1],
                    y1[m1],
                    linestyle="-",
                    marker=mk,
                    color=cor,
                    markerfacecolor=cor,
                    markeredgecolor=cor,
                    linewidth=max(1.0, lw),
                    markersize=max(3.8, ms * 0.9),
                    label=lbl,
                    zorder=4,
                )
                handles_esq.append(l1)

            if np.any(m2):
                (l2,) = ax2.plot(
                    f[m2],
                    y2[m2],
                    linestyle=ls2,
                    marker=mk,
                    color=cor,
                    markerfacecolor="white",
                    markeredgecolor=cor,
                    markeredgewidth=1.1,
                    linewidth=max(0.9, lw * 0.8),
                    markersize=max(3.8, ms * 0.9),
                    label=lbl,
                    zorder=3,
                )
                handles_dir.append(l2)

            if marcar_duvidosos and "flag_qualidade_duvidosa" in df.columns:
                m_duv = df["flag_qualidade_duvidosa"].to_numpy(dtype=bool) & m1
                if np.any(m_duv):
                    (ld,) = ax1.plot(
                        f[m_duv],
                        y1[m_duv],
                        linestyle="none",
                        marker="x",
                        color="#C0392B",
                        markersize=max(5.5, ms * 1.3),
                        markeredgewidth=1.3,
                        label=rotulo_duvidoso if handle_duv is None else "",
                        zorder=8,
                    )
                    if handle_duv is None:
                        handle_duv = ld

        if not handles_esq and f_pos_globais:
            f_lo_g, f_hi_g = min(f_pos_globais), max(f_pos_globais)
            if f_hi_g <= f_lo_g:
                ax1.set_xlim(f_lo_g * 0.5, f_hi_g * 2.0)
            else:
                ax1.set_xlim(f_lo_g, f_hi_g)
        elif not f_pos_globais:
            ax1.set_xlim(0.1, 1e5)

        ax1.set_xscale("log")
        if usar_log_y1:
            ax1.set_yscale("log")

        if eh_re_im:
            ylabel1 = f"Z' ({unid_str})"
            ylabel2 = f"-Z'' ({unid_str})"
            titulo_grupo_1, titulo_grupo_2 = "Z'", "-Z''"
            if not usar_log_y1:
                lim_bode = _calcular_limites_z(
                    series,
                    "Z_real",
                    "minus_Z_imag",
                    escala,
                    modo_escala=modo_escala,
                    z_min_manual=z_min_manual,
                    z_max_manual=z_max_manual,
                    exibir_cauda_indutiva=exibir_cauda_indutiva,
                )
                if lim_bode is not None:
                    ax1.set_ylim(lim_bode)
                    ax2.set_ylim(lim_bode)
                else:
                    if not handles_esq:
                        ax1.set_ylim(0.0, 1.0)
                    else:
                        y1_min_atual, y1_max_atual = ax1.get_ylim()
                        if float(y1_min_atual) >= 0.0 and float(y1_max_atual) > 0.0:
                            ax1.set_ylim(bottom=0.0)
                    if not exibir_cauda_indutiva and float(ax2.get_ylim()[1]) > 0.0:
                        ax2.set_ylim(bottom=0.0)
            else:
                if str(modo_escala).strip().lower() == "manual" and z_min_manual > 0.0 and z_max_manual > z_min_manual:
                    ax1.set_ylim(float(z_min_manual), float(z_max_manual))
                if not exibir_cauda_indutiva and float(ax2.get_ylim()[1]) > 0.0:
                    ax2.set_ylim(bottom=0.0)
        else:
            ylabel1 = f"|Z| ({unid_str})"
            ylabel2 = rotulo_fase_inv if fase_invertida else rotulo_fase_bruta
            titulo_grupo_1 = "|Z|"
            titulo_grupo_2 = rotulo_grupo_fase_inv if fase_invertida else rotulo_grupo_fase_bruta
            if not usar_log_y1:
                if str(modo_escala).strip().lower() == "manual":
                    z_hi = max(float(z_max_manual), float(z_min_manual) + 1e-9)
                    ax1.set_ylim(float(z_min_manual), z_hi)
                elif not handles_esq:
                    ax1.set_ylim(0.0, 1.0)
                elif float(ax1.get_ylim()[1]) > 0.0:
                    ax1.set_ylim(bottom=0.0)
            elif str(modo_escala).strip().lower() == "manual" and z_min_manual > 0.0 and z_max_manual > z_min_manual:
                ax1.set_ylim(float(z_min_manual), float(z_max_manual))

        ax1.set_xlabel(rotulo_freq, fontsize=font_labels, labelpad=6)
        ax1.set_ylabel(ylabel1, fontsize=font_labels, labelpad=6)
        ax2.set_ylabel(ylabel2, fontsize=font_labels, labelpad=8)

        formatar_eixo_freq_bode(ax1, usar_virgula=usar_virgula, notacao_potencia=notacao_potencia)
        aplicar_estilo_origin(ax1, dict(cfg_plot), log_x=True, log_y=usar_log_y1, right_spine=False)
        aplicar_estilo_origin(ax2, dict(cfg_plot), log_x=True, log_y=False, top_spine=False)
        ax2.grid(False)

        if titulo and str(titulo).strip():
            ax1.set_title(str(titulo).strip(), fontsize=font_labels, pad=8)

        itens_leg: List[Line2D] = []
        if handles_esq:
            itens_leg.append(Line2D([0], [0], color="none", label=titulo_grupo_1))
            itens_leg.extend(handles_esq)
        if handles_dir:
            itens_leg.append(Line2D([0], [0], color="none", label=titulo_grupo_2))
            itens_leg.extend(handles_dir)
        if handle_duv is not None:
            itens_leg.append(handle_duv)
        if itens_leg:
            legenda_origin(
                ax1,
                dict(cfg_plot),
                loc=legenda_loc,
                handles=itens_leg,
                frameon=False,
                fontsize=max(7, font_legend - 1),
            )

        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def plotar_capacitancia_impedancia(
    series: Sequence[Mapping[str, Any]],
    cfg_plot: Mapping[str, Any],
    *,
    modo: str = "absoluta",
    log_x: bool = True,
    log_y: bool = True,
    notacao_potencia: bool = True,
    legenda_loc: str = "best",
    titulo: Optional[str] = None,
    rotulo_freq: str = "Frequência, f (Hz)",
    rotulo_c_esp: str = "Capacitância Específica, C'/A (µF/cm²)",
    rotulo_eps_real: str = "Permissividade Relativa, ε'",
    rotulo_tan_delta: str = "Fator de Perda, tan δ",
    rotulo_c_real: str = "Capacitância Real, C' (F)",
    rotulo_c_imag: str = "Capacitância Imaginária, C'' (F)",
) -> Figure:
    """
    Plota espectro capacitivo / dielétrico:
      - `absoluta`: `C'` e `C''` (F) em eixos duplos
      - `c_real`: apenas `C'` (F)
      - `c_imag`: apenas `C''` (F)
      - `tan_delta`: apenas `tan δ`
      - `especifica`: `C'/A` (µF/cm²) — requer área ativa
      - `dieletrica`: `ε'` e `tan δ` — requer área ativa e espessura
      - `eps_real`: apenas `ε'` — requer área ativa e espessura
    """
    if not series:
        raise ValueError("Nenhuma série disponível para o gráfico capacitivo.")

    modo_norm = str(modo or "absoluta").strip().lower()
    if modo_norm == "especifica" and not all("C_esp_F_cm2" in s["df"].columns for s in series):
        raise ValueError("Informe a área ativa A (cm²) para calcular/plotar C'/A.")
    if modo_norm in ("dieletrica", "eps_real") and not all("eps_real" in s["df"].columns for s in series):
        raise ValueError("Informe a área ativa A (cm²) e a espessura d (nm) para calcular/plotar ε'.")

    fig, ax1 = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.4))),
        dpi=150,
    )
    try:
        ax2 = ax1.twinx() if modo_norm in ("absoluta", "dieletrica") else None
        lw, ms = estilo_serie_cfg(cfg_plot)
        usar_virgula = bool(cfg_plot.get("usar_virgula", True))
        font_labels = int(cfg_plot.get("font_labels", 12))
        font_legend = int(cfg_plot.get("font_legend", 10))

        def _extrair_y1_y2(df_item: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray], str, str, str, str]:
            if modo_norm == "especifica":
                return (df_item["C_esp_F_cm2"].to_numpy(dtype=float) * 1e6, None, rotulo_c_esp, "", "", "")
            if modo_norm == "dieletrica":
                return (df_item["eps_real"].to_numpy(dtype=float), df_item["tan_delta"].to_numpy(dtype=float), rotulo_eps_real, rotulo_tan_delta, "ε'", "tan δ")
            if modo_norm == "eps_real":
                return (df_item["eps_real"].to_numpy(dtype=float), None, rotulo_eps_real, "", "", "")
            if modo_norm == "c_real":
                return (df_item["C_real_F"].to_numpy(dtype=float), None, rotulo_c_real, "", "", "")
            if modo_norm == "c_imag":
                return (df_item["C_imag_F"].to_numpy(dtype=float), None, rotulo_c_imag, "", "", "")
            if modo_norm == "tan_delta":
                return (df_item["tan_delta"].to_numpy(dtype=float), None, rotulo_tan_delta, "", "", "")
            return (
                df_item["C_real_F"].to_numpy(dtype=float),
                df_item["C_imag_F"].to_numpy(dtype=float),
                rotulo_c_real,
                rotulo_c_imag,
                "C' (F)",
                "C'' (F)",
            )

        y1_lista: List[np.ndarray] = []
        y2_lista: List[Optional[np.ndarray]] = []
        f_pos_globais: List[float] = []
        ylabel1 = ylabel2 = grp1 = grp2 = ""
        for item in series:
            f_arr = item["df"]["Freq"].to_numpy(dtype=float)
            f_ok = f_arr[np.isfinite(f_arr) & (f_arr > 0.0)]
            if len(f_ok):
                f_pos_globais.extend([float(np.min(f_ok)), float(np.max(f_ok))])
            y1_i, y2_i, ylabel1, ylabel2, grp1, grp2 = _extrair_y1_y2(item["df"])
            y1_lista.append(y1_i)
            y2_lista.append(y2_i)

        log_y1 = bool(log_y)
        if log_y1:
            tem_fin_y1 = any(bool(np.any(np.isfinite(y))) for y in y1_lista)
            tem_pos_y1 = any(bool(np.any(np.isfinite(y) & (y > 0.0))) for y in y1_lista)
            if tem_fin_y1 and not tem_pos_y1:
                log_y1 = False

        log_y2 = bool(log_y) and ax2 is not None
        if log_y2:
            tem_fin_y2 = any(y is not None and bool(np.any(np.isfinite(y))) for y in y2_lista)
            tem_pos_y2 = any(y is not None and bool(np.any(np.isfinite(y) & (y > 0.0))) for y in y2_lista)
            if tem_fin_y2 and not tem_pos_y2:
                log_y2 = False

        handles_esq: List[Line2D] = []
        handles_dir: List[Line2D] = []

        for idx, item in enumerate(series):
            df = item["df"]
            f = df["Freq"].to_numpy(dtype=float)
            cor = str(item.get("color") or cor_da_paleta(idx, cfg_plot))
            mk = str(item.get("marker") or _MARCADORES[idx % len(_MARCADORES)])
            lbl = str(item.get("label") or f"Espectro {idx + 1}")
            y1 = y1_lista[idx]
            y2 = y2_lista[idx]

            m1 = np.isfinite(f) & np.isfinite(y1)
            if log_x:
                m1 = m1 & (f > 0.0)
            if log_y1:
                m1 = m1 & (y1 > 0.0)
            if np.any(m1):
                (l1,) = ax1.plot(
                    f[m1],
                    y1[m1],
                    linestyle="-",
                    marker=mk,
                    color=cor,
                    markerfacecolor=cor,
                    markeredgecolor=cor,
                    linewidth=lw,
                    markersize=max(3.6, ms * 0.9),
                    label=lbl,
                    zorder=4,
                )
                handles_esq.append(l1)

            if ax2 is not None and y2 is not None:
                m2 = np.isfinite(f) & np.isfinite(y2)
                if log_x:
                    m2 = m2 & (f > 0.0)
                if log_y2:
                    m2 = m2 & (y2 > 0.0)
                if np.any(m2):
                    (l2,) = ax2.plot(
                        f[m2],
                        y2[m2],
                        linestyle=":",
                        marker=mk,
                        color=cor,
                        markerfacecolor="white",
                        markeredgecolor=cor,
                        markeredgewidth=1.1,
                        linewidth=max(0.9, lw * 0.8),
                        markersize=max(3.4, ms * 0.8),
                        label=lbl,
                        zorder=3,
                    )
                    handles_dir.append(l2)

        if not handles_esq and not handles_dir:
            if f_pos_globais:
                f_lo_g, f_hi_g = min(f_pos_globais), max(f_pos_globais)
                ax1.set_xlim((f_lo_g * 0.5, f_hi_g * 2.0) if f_hi_g <= f_lo_g else (f_lo_g, f_hi_g))
            else:
                ax1.set_xlim(0.1, 1e5)
            ax1.set_ylim(0.1, 1.0)
            if ax2 is not None:
                ax2.set_ylim(0.1, 1.0)
        elif not handles_esq and handles_dir:
            ax1.set_ylim(0.1, 1.0)
        elif ax2 is not None and not handles_dir:
            ax2.set_ylim(0.1, 1.0)

        if log_x:
            ax1.set_xscale("log")
        if log_y1:
            ax1.set_yscale("log")

        ax1.set_xlabel(rotulo_freq, fontsize=font_labels, labelpad=6)
        ax1.set_ylabel(ylabel1, fontsize=font_labels, labelpad=6)

        if log_x:
            formatar_eixo_freq_bode(ax1, usar_virgula=usar_virgula, notacao_potencia=notacao_potencia)

        if ax2 is not None:
            if log_y2:
                ax2.set_yscale("log")
            ax2.set_ylabel(ylabel2, fontsize=font_labels, labelpad=6)
            aplicar_estilo_origin(ax1, dict(cfg_plot), log_x=log_x, log_y=log_y1, right_spine=False)
            aplicar_estilo_origin(ax2, dict(cfg_plot), log_x=log_x, log_y=log_y2, top_spine=False)
            ax2.grid(False)
            itens_leg: List[Line2D] = []
            if handles_esq:
                itens_leg.append(Line2D([0], [0], color="none", label=grp1))
                itens_leg.extend(handles_esq)
            if handles_dir:
                itens_leg.append(Line2D([0], [0], color="none", label=grp2))
                itens_leg.extend(handles_dir)
            if itens_leg:
                legenda_origin(
                    ax1,
                    dict(cfg_plot),
                    loc=legenda_loc,
                    handles=itens_leg,
                    frameon=False,
                    fontsize=max(7, font_legend - 1),
                )
        else:
            aplicar_estilo_origin(ax1, dict(cfg_plot), log_x=log_x, log_y=log_y1)
            if handles_esq:
                legenda_origin(ax1, dict(cfg_plot), loc=legenda_loc)

        if titulo and str(titulo).strip():
            ax1.set_title(str(titulo).strip(), fontsize=font_labels, pad=8)
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def plotar_admitancia_impedancia(
    series: Sequence[Mapping[str, Any]],
    cfg_plot: Mapping[str, Any],
    *,
    modo: str = "admitancia",
    log_x: bool = True,
    log_y: bool = True,
    notacao_potencia: bool = True,
    legenda_loc: str = "best",
    titulo: Optional[str] = None,
    rotulo_freq: str = "Frequência, f (Hz)",
    rotulo_sigma_ac: str = "Condutividade AC, σ' (S/m)",
    rotulo_condutancia: str = "Condutância, G (S)",
    rotulo_susceptancia: str = "Susceptância, |B| (S)",
    rotulo_admitancia: str = "Admitância, G & |B| (S)",
) -> Figure:
    """
    Plota Admitância (`G` e `|B|` em S, somente `G`, ou somente `|B|`) ou
    Condutividade AC (`σ'_AC` em S/m) vs. Frequência.
    """
    if not series:
        raise ValueError("Nenhuma série disponível para o gráfico de admitância.")

    modo_norm = str(modo or "admitancia").strip().lower()
    if modo_norm == "sigma_ac" and not all("sigma_ac_S_m" in s["df"].columns for s in series):
        raise ValueError("Informe a área ativa A (cm²) e a espessura d (nm) para calcular/plotar σ_AC.")

    fig, ax1 = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.4))),
        dpi=150,
    )
    try:
        lw, ms = estilo_serie_cfg(cfg_plot)
        usar_virgula = bool(cfg_plot.get("usar_virgula", True))
        font_labels = int(cfg_plot.get("font_labels", 12))

        log_y_ef = bool(log_y)
        f_pos_globais: List[float] = []
        if log_y_ef:
            tem_fin = False
            tem_pos = False
            for item in series:
                df = item["df"]
                if modo_norm == "sigma_ac":
                    arrs = [df["sigma_ac_S_m"].to_numpy(dtype=float)]
                elif modo_norm == "condutancia":
                    arrs = [df["G_S"].to_numpy(dtype=float)]
                elif modo_norm == "susceptancia":
                    arrs = [np.abs(df["B_S"].to_numpy(dtype=float))]
                else:
                    arrs = [df["G_S"].to_numpy(dtype=float), np.abs(df["B_S"].to_numpy(dtype=float))]
                for arr in arrs:
                    if np.any(np.isfinite(arr)):
                        tem_fin = True
                    if np.any(np.isfinite(arr) & (arr > 0.0)):
                        tem_pos = True
            if tem_fin and not tem_pos:
                log_y_ef = False

        plotou_algo = False
        for idx, item in enumerate(series):
            df = item["df"]
            f = df["Freq"].to_numpy(dtype=float)
            f_ok = f[np.isfinite(f) & (f > 0.0)]
            if len(f_ok):
                f_pos_globais.extend([float(np.min(f_ok)), float(np.max(f_ok))])

            cor = str(item.get("color") or cor_da_paleta(idx, cfg_plot))
            mk = str(item.get("marker") or _MARCADORES[idx % len(_MARCADORES)])
            lbl = str(item.get("label") or f"Espectro {idx + 1}")

            m_x = np.isfinite(f) & (f > 0.0) if log_x else np.isfinite(f)

            if modo_norm == "sigma_ac":
                y = df["sigma_ac_S_m"].to_numpy(dtype=float)
                m = m_x & np.isfinite(y) & ((y > 0.0) if log_y_ef else True)
                if np.any(m):
                    ax1.plot(f[m], y[m], "-", marker=mk, color=cor, linewidth=lw, markersize=max(3.6, ms * 0.9), label=lbl)
                    plotou_algo = True
            elif modo_norm == "condutancia":
                y = df["G_S"].to_numpy(dtype=float)
                m = m_x & np.isfinite(y) & ((y > 0.0) if log_y_ef else True)
                if np.any(m):
                    ax1.plot(f[m], y[m], "-", marker=mk, color=cor, linewidth=lw, markersize=max(3.6, ms * 0.9), label=lbl)
                    plotou_algo = True
            elif modo_norm == "susceptancia":
                b_arr = np.abs(df["B_S"].to_numpy(dtype=float))
                m = m_x & np.isfinite(b_arr) & ((b_arr > 0.0) if log_y_ef else True)
                if np.any(m):
                    ax1.plot(
                        f[m],
                        b_arr[m],
                        "--",
                        marker=mk,
                        color=cor,
                        markerfacecolor="white",
                        markeredgecolor=cor,
                        linewidth=max(0.9, lw * 0.8),
                        markersize=max(3.6, ms * 0.9),
                        label=lbl,
                    )
                    plotou_algo = True
            else:
                g_arr = df["G_S"].to_numpy(dtype=float)
                b_arr = np.abs(df["B_S"].to_numpy(dtype=float))
                mg = m_x & np.isfinite(g_arr) & ((g_arr > 0.0) if log_y_ef else True)
                mb = m_x & np.isfinite(b_arr) & ((b_arr > 0.0) if log_y_ef else True)
                if np.any(mg):
                    ax1.plot(f[mg], g_arr[mg], "-", marker=mk, color=cor, linewidth=lw, markersize=max(3.6, ms * 0.9), label=f"{lbl} (G)")
                    plotou_algo = True
                if np.any(mb):
                    ax1.plot(
                        f[mb],
                        b_arr[mb],
                        "--",
                        marker=mk,
                        color=cor,
                        markerfacecolor="white",
                        markeredgecolor=cor,
                        linewidth=max(0.9, lw * 0.8),
                        markersize=max(3.4, ms * 0.8),
                        label=f"{lbl} (|B|)",
                    )
                    plotou_algo = True

        if not plotou_algo:
            if f_pos_globais:
                f_lo_g, f_hi_g = min(f_pos_globais), max(f_pos_globais)
                ax1.set_xlim((f_lo_g * 0.5, f_hi_g * 2.0) if f_hi_g <= f_lo_g else (f_lo_g, f_hi_g))
            else:
                ax1.set_xlim(0.1, 1e5)
            ax1.set_ylim(0.1, 1.0)

        if log_x:
            ax1.set_xscale("log")
        if log_y_ef:
            ax1.set_yscale("log")

        mapa_ylabel = {
            "sigma_ac": rotulo_sigma_ac,
            "condutancia": rotulo_condutancia,
            "susceptancia": rotulo_susceptancia,
            "admitancia": rotulo_admitancia,
        }
        ax1.set_xlabel(rotulo_freq, fontsize=font_labels, labelpad=6)
        ax1.set_ylabel(mapa_ylabel.get(modo_norm, rotulo_admitancia), fontsize=font_labels, labelpad=6)
        aplicar_estilo_origin(ax1, dict(cfg_plot), log_x=log_x, log_y=log_y_ef)
        if log_x:
            formatar_eixo_freq_bode(ax1, usar_virgula=usar_virgula, notacao_potencia=notacao_potencia)
        if titulo and str(titulo).strip():
            ax1.set_title(str(titulo).strip(), fontsize=font_labels, pad=8)
        if plotou_algo:
            legenda_origin(ax1, dict(cfg_plot), loc=legenda_loc)
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def construir_pacote_zip_impedancia(
    cfg_plot: Mapping[str, Any],
    *,
    df_resumo: pd.DataFrame,
    df_comparacao: Optional[pd.DataFrame],
    espectros_proc: Sequence[Mapping[str, Any]],
    figuras: Mapping[str, Figure],
    df_admitancia: Optional[pd.DataFrame] = None,
    metadados: Optional[Mapping[str, Any]] = None,
    avisos: Optional[Sequence[str]] = None,
) -> bytes:
    """Empacota resumo, comparativo, admitância, espectros completos, figuras e `MANIFEST.json` em `.zip`."""
    try:
        tabelas: Dict[str, pd.DataFrame] = {
            "tabelas/resumo_impedancia_solartron.csv": df_resumo,
        }
        if df_comparacao is not None and not df_comparacao.empty:
            tabelas["tabelas/comparacao_condicoes.csv"] = df_comparacao
        if df_admitancia is not None and not df_admitancia.empty:
            tabelas["tabelas/resumo_admitancia.csv"] = df_admitancia

        nomes_usados: set[str] = set()
        for item in espectros_proc:
            nome_safe = nome_seguro_arquivo(str(item["label"]))
            caminho_csv = f"dados/espectro_{nome_safe}.csv"
            if caminho_csv.casefold() in nomes_usados:
                k = 2
                while f"dados/espectro_{nome_safe}_{k}.csv".casefold() in nomes_usados:
                    k += 1
                caminho_csv = f"dados/espectro_{nome_safe}_{k}.csv"
            nomes_usados.add(caminho_csv.casefold())
            tabelas[caminho_csv] = item["df"]
    except Exception:
        for fig_aberta in (figuras or {}).values():
            if fig_aberta is not None:
                plt.close(fig_aberta)
        raise

    return exportar_resultados_zip(
        cfg_plot,
        tabelas=tabelas,
        figuras=figuras,
        metadados=metadados,
        avisos=avisos,
        fechar_figuras=True,
    )


# ==============================================================================
# INTEGRAÇÃO COM PROCESSAMENTO EM LOTE (CAMADA 1 PURA — SEM CHAMADAS st.*)
# ==============================================================================
IMPEDANCIA_LOTE_PARAMETROS: Dict[str, Any] = {
    "inverter_sinal_zim": None,
    "excluir_duvidosos": False,
    "aspecto_1_1": True,
    "marcar_duvidosos": True,
    "faixa_log_f": None,
    "usar_area": False,
    "area_cm2": 1.0,
    "usar_espessura": False,
    "espessura_nm": 100.0,
    "usar_freq_refs": False,
    "f_ref_bf_hz": 1.0,
    "f_ref_mf_hz": 100.0,
    "f_ref_af_hz": 10000.0,
}


def _valor_positivo_finito(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) and fv > 0.0 else None


def _imp_resolver_geometria(params: Mapping[str, Any]) -> GeometriaDispositivo:
    if not bool(params.get("usar_area", False)):
        return GeometriaDispositivo(area_cm2=None, espessura_nm=None)
    area_val = _valor_positivo_finito(params.get("area_cm2"))
    if area_val is None:
        return GeometriaDispositivo(area_cm2=None, espessura_nm=None)
    if bool(params.get("usar_espessura", False)):
        esp_val = _valor_positivo_finito(params.get("espessura_nm"))
    else:
        esp_val = None
    return GeometriaDispositivo(area_cm2=area_val, espessura_nm=esp_val)


def _imp_lote_parsear(
    conteudo: bytes,
    nome: str,
    opcoes: OpcoesParser,
    params: Dict[str, Any],
) -> EspectroImpedanciaCarregado:
    return ler_espectro_impedancia(
        conteudo,
        nome,
        opcoes=opcoes,
        inverter_sinal_zim=params.get("inverter_sinal_zim"),
        geometria=_imp_resolver_geometria(params),
    )


def _imp_lote_calcular_um(arq: Any, params: Dict[str, Any]) -> List[Any]:
    from core.lote import SubResultado  # noqa: PLC0415

    esp: EspectroImpedanciaCarregado = arq.dados
    geom = _imp_resolver_geometria(params)
    faixa = params.get("faixa_log_f")
    if isinstance(faixa, (list, tuple)) and len(faixa) == 2:
        esp_uso = recortar_espectro_por_frequencia(esp, (float(faixa[0]), float(faixa[1])))
        if esp_uso is None or len(esp_uso.df) < 3:
            raise ValueError("A faixa log₁₀(f) selecionada deixou menos de 3 pontos.")
    else:
        esp_uso = esp

    freq_refs: Optional[Tuple[float, float, float]] = None
    if bool(params.get("usar_freq_refs", False)):
        refs_ord = sorted(
            [
                max(1e-6, float(params.get("f_ref_bf_hz", 1.0))),
                max(1e-6, float(params.get("f_ref_mf_hz", 100.0))),
                max(1e-6, float(params.get("f_ref_af_hz", 10000.0))),
            ]
        )
        freq_refs = (refs_ord[0], refs_ord[1], refs_ord[2])

    excluir_duv = bool(params.get("excluir_duvidosos", False))
    met = extrair_metricas_impedancia(
        esp_uso,
        freq_refs=freq_refs,
        geometria=geom,
        excluir_duvidosos=excluir_duv,
    )
    payload_reg, unid_reg = metricas_para_registro_impedancia(met)
    if not payload_reg:
        raise ValueError(f"Nenhuma métrica escalar válida extraída de '{arq.nome}'.")

    avisos = list(esp_uso.avisos)
    if esp_uso.qualidade.n_duvidosos > 0:
        avisos.append(
            f"{arq.nome}: {esp_uso.qualidade.n_duvidosos} ponto(s) sinalizado(s) com qualidade duvidosa "
            f"({esp_uso.qualidade.frac_duvidosos_pct:.1f}%)."
        )

    meta = {
        "arquivo": arq.nome,
        "condicao": esp_uso.metadados.condicao,
        "f_min_Hz": float(met.get("f_min_Hz", esp_uso.df["Freq"].min())),
        "f_max_Hz": float(met.get("f_max_Hz", esp_uso.df["Freq"].max())),
        "n_pontos": int(met.get("n_pontos", len(esp_uso.df))),
        "excluir_duvidosos": excluir_duv,
        "area_cm2": geom.area_cm2,
        "espessura_nm": geom.espessura_nm,
    }
    df_lote = calcular_grandezas_impedancia(esp_uso.df, geometria=geom)
    dados = {
        "df": df_lote,
        "arquivo": arq.nome,
        "aspecto_1_1": bool(params.get("aspecto_1_1", True)),
        "marcar_duvidosos": bool(params.get("marcar_duvidosos", True)),
    }
    return [
        SubResultado(
            metricas=payload_reg,
            unidades=unid_reg,
            meta=meta,
            dados=dados,
            avisos=avisos,
        )
    ]


def _imp_lote_calcular(grupo: List[Any], params: Dict[str, Any]) -> List[Any]:
    from core.lote import por_arquivo_e_media  # noqa: PLC0415

    return por_arquivo_e_media(grupo, lambda a: _imp_lote_calcular_um(a, params))


def _imp_lote_plotar_series(
    series_plot: Sequence[Mapping[str, Any]],
    id_saida: str,
    cfg_plot: dict,
    *,
    aspecto_1_1: bool = True,
    marcar_duvidosos: bool = True,
    titulo: Optional[str] = None,
) -> Figure:
    if id_saida == "nyquist_imp":
        fig = plotar_nyquist_impedancia(
            series_plot,
            cfg_plot,
            aspecto_1_1=aspecto_1_1,
            marcar_duvidosos=marcar_duvidosos,
            titulo=titulo,
        )
    elif id_saida == "bode_mod_fase_imp":
        fig = plotar_bode_impedancia(
            series_plot,
            cfg_plot,
            modo="modulo_fase",
            marcar_duvidosos=marcar_duvidosos,
            titulo=titulo,
        )
    elif id_saida == "bode_re_im_imp":
        fig = plotar_bode_impedancia(
            series_plot,
            cfg_plot,
            modo="re_im",
            marcar_duvidosos=marcar_duvidosos,
            titulo=titulo,
        )
    elif id_saida == "capacitancia_imp":
        fig = plotar_capacitancia_impedancia(
            series_plot,
            cfg_plot,
            modo="absoluta",
            titulo=titulo,
        )
    elif id_saida == "admitancia_imp":
        fig = plotar_admitancia_impedancia(
            series_plot,
            cfg_plot,
            modo="admitancia",
            titulo=titulo,
        )
    else:
        raise ValueError(f"Saída desconhecida para Impedância-Solartron: '{id_saida}'.")
    fig.patch.set_facecolor("white")
    return fig


def _imp_lote_figura(sub: Any, id_saida: str, cfg_plot: dict) -> Figure:
    replicas = sub.dados.get("replicas")
    if isinstance(replicas, list) and len(replicas) > 1:
        series_plot = [
            {
                "df": rep["df"],
                "label": str(rep.get("arquivo") or f"Réplica {idx + 1}"),
                "color": cor_da_paleta(idx, cfg_plot),
                "marker": _MARCADORES[idx % len(_MARCADORES)],
            }
            for idx, rep in enumerate(replicas)
        ]
    else:
        series_plot = [
            {
                "df": sub.dados["df"],
                "label": str(sub.dados.get("arquivo") or "Espectro"),
                "color": cor_da_paleta(0, cfg_plot),
                "marker": _MARCADORES[0],
            }
        ]
    return _imp_lote_plotar_series(
        series_plot,
        id_saida,
        cfg_plot,
        aspecto_1_1=bool(sub.dados.get("aspecto_1_1", True)),
        marcar_duvidosos=bool(sub.dados.get("marcar_duvidosos", True)),
    )


def _imp_lote_figura_grupo(
    series: List[Tuple[str, Any]],
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Figure:
    if not series:
        raise ValueError("Nenhuma série disponível para gerar figura de grupo de impedância.")
    from core.lote import rotulo_serie_grupo  # noqa: PLC0415

    series_plot = [
        {
            "df": sub.dados["df"],
            "label": rotulo_serie_grupo(amostra, sub, idx, rotulos_custom),
            "color": cor_da_paleta(idx, cfg_plot),
            "marker": _MARCADORES[idx % len(_MARCADORES)],
        }
        for idx, (amostra, sub) in enumerate(series)
    ]
    aspecto_1_1 = bool(series[0][1].dados.get("aspecto_1_1", True))
    marcar_duvidosos = bool(series[0][1].dados.get("marcar_duvidosos", True))
    return _imp_lote_plotar_series(
        series_plot,
        id_saida,
        cfg_plot,
        aspecto_1_1=aspecto_1_1,
        marcar_duvidosos=marcar_duvidosos,
        titulo=titulo_custom,
    )


def get_batch_spec() -> Any:
    """Especificação plug-and-play para processamento em lote de Impedância & Capacitância (Solartron)."""
    from core.lote import ParametroLote, SaidaLote, TecnicaLote  # noqa: PLC0415

    return TecnicaLote(
        id="impedancia_solartron",
        rotulo="Impedância & Capacitância (Solartron)",
        tecnica_resultados=TEC_IMPEDANCIA,
        extensoes=(".csv", ".txt", ".dat", ".z"),
        palavras_chave=("capacitancia", "admitancia", "dieletrico", "smart"),
        saidas=(
            SaidaLote("nyquist_imp", "Nyquist (-Z'' vs. Z')"),
            SaidaLote("bode_mod_fase_imp", "Bode (|Z| e Fase vs. f)"),
            SaidaLote("bode_re_im_imp", "Bode (Z' e -Z'' vs. f)"),
            SaidaLote("capacitancia_imp", "Capacitância Complexa (C' e C'')"),
            SaidaLote("admitancia_imp", "Admitância (G e |B|)"),
        ),
        saidas_padrao=("nyquist_imp", "bode_mod_fase_imp", "capacitancia_imp"),
        parametros_padrao=dict(IMPEDANCIA_LOTE_PARAMETROS),
        parsear=_imp_lote_parsear,
        calcular=_imp_lote_calcular,
        gerar_saida=_imp_lote_figura,
        permite_replicas=True,
        descricao="Métricas de impedância, admitância, capacitância complexa e relaxação (τ_RC, f_-45°); réplicas pela média.",
        gerar_figura_grupo=_imp_lote_figura_grupo,
        parametros_schema=(
            ParametroLote(
                chave="inverter_sinal_zim",
                rotulo="Convenção do sinal de Z''",
                tipo="select",
                padrao=None,
                opcoes=(None, True, False),
                rotulos_opcoes={
                    None: "Automático (detectar pelo sinal predominante de Z'')",
                    True: "Forçar inversão (-Z'')",
                    False: "Manter sinal original",
                },
            ),
            ParametroLote(
                chave="excluir_duvidosos",
                rotulo="Excluir pontos duvidosos (-Z'' ≤ 0 / ruído) dos cálculos",
                tipo="bool",
                padrao=False,
            ),
            ParametroLote(
                chave="aspecto_1_1",
                rotulo="Nyquist aspect ratio 1:1",
                tipo="bool",
                padrao=True,
            ),
            ParametroLote(
                chave="marcar_duvidosos",
                rotulo="Sinalizar pontos duvidosos nos gráficos",
                tipo="bool",
                padrao=True,
            ),
            ParametroLote(
                chave="faixa_log_f",
                rotulo="faixa de frequência (log₁₀ f)",
                tipo="range_optional",
                padrao=None,
                min_val=-2.0,
                max_val=6.0,
                step=0.25,
            ),
            ParametroLote(
                chave="usar_area",
                rotulo="Informar área ativa A (calcula C'/A)",
                tipo="bool",
                padrao=False,
            ),
            ParametroLote(
                chave="area_cm2",
                rotulo="Área ativa A (cm²)",
                tipo="float",
                padrao=1.0,
                min_val=1e-6,
                step=0.05,
                formato="%.4f",
                visivel_se=("usar_area", True),
            ),
            ParametroLote(
                chave="usar_espessura",
                rotulo="Informar espessura d (calcula ε' e σ_AC)",
                tipo="bool",
                padrao=False,
                visivel_se=("usar_area", True),
            ),
            ParametroLote(
                chave="espessura_nm",
                rotulo="Espessura d (nm)",
                tipo="float",
                padrao=100.0,
                min_val=0.1,
                step=10.0,
                formato="%.1f",
                visivel_se=("usar_espessura", True),
            ),
            ParametroLote(
                chave="usar_freq_refs",
                rotulo="Definir frequências de referência manuais (BF/MF/AF)",
                tipo="bool",
                padrao=False,
            ),
            ParametroLote(
                chave="f_ref_bf_hz",
                rotulo="Frequência BF (Hz)",
                tipo="float",
                padrao=1.0,
                min_val=1e-4,
                step=1.0,
                visivel_se=("usar_freq_refs", True),
            ),
            ParametroLote(
                chave="f_ref_mf_hz",
                rotulo="Frequência MF (Hz)",
                tipo="float",
                padrao=100.0,
                min_val=1e-4,
                step=10.0,
                visivel_se=("usar_freq_refs", True),
            ),
            ParametroLote(
                chave="f_ref_af_hz",
                rotulo="Frequência AF (Hz)",
                tipo="float",
                padrao=10000.0,
                min_val=1e-4,
                step=100.0,
                visivel_se=("usar_freq_refs", True),
            ),
        ),
        ordem=float(ORDER),
    )


# ==============================================================================
# CAMADA 2: INTERFACE STREAMLIT (compatível com @st.fragment, sem st.sidebar)
# ==============================================================================
def _digest_df_impedancia(df: pd.DataFrame) -> str:
    """Hash rápido do DataFrame de espectro para indexar caches da Camada 2."""
    cols = "|".join(str(c) for c in df.columns)
    try:
        bruto = pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()
    except Exception:
        bruto = df.to_csv(index=False).encode("utf-8", errors="ignore")
    return hashlib.sha1(cols.encode("utf-8") + b"\x00" + bruto).hexdigest()[:16]


def _assinatura_pacote_zip_impedancia(
    espectros_proc: Sequence[Mapping[str, Any]],
    *,
    faixa_log_efetiva: Optional[Tuple[float, float]],
    area_cm2: Optional[float],
    espessura_nm: Optional[float],
    excluir_duv: bool,
    f_refs: Tuple[float, float, float],
    flag_zim: Optional[bool],
    opcoes_parser: Optional[OpcoesParser],
    opts: Mapping[str, Any],
    cfg_efetivo: Mapping[str, Any],
    idioma: str = DEFAULT_LOCALE,
) -> str:
    """Calcula assinatura determinística completa para invalidar o cache `.zip` quando dados ou opções mudam."""
    partes: List[str] = []
    for p in espectros_proc:
        esp = p.get("espectro")
        meta = p.get("meta")
        df_p = p.get("df")
        digest_df = _digest_df_impedancia(df_p) if isinstance(df_p, pd.DataFrame) else ""
        nome_arq = str(getattr(esp, "nome_arquivo", "") or "")
        amostra = str(getattr(meta, "amostra", "") or "")
        condicao = str(getattr(meta, "condicao", "") or "")
        partes.append(
            f"{p.get('label')}:{p.get('color')}:{p.get('marker')}:{digest_df}:{nome_arq}:{amostra}:{condicao}"
        )

    opts_parser_tup = (opcoes_parser or OpcoesParser()).to_cache_tuple()
    partes.extend(
        [
            str(faixa_log_efetiva),
            str(area_cm2),
            str(espessura_nm),
            str(excluir_duv),
            str(f_refs[0]),
            str(f_refs[1]),
            str(f_refs[2]),
            repr(flag_zim),
            repr(opts_parser_tup),
            str(opts.get("res_grupos")),
            str(opts.get("res_ord")),
            str(opts.get("res_asc")),
            str(opts.get("ref_comp_lbl")),
            str(opts.get("comp_ord")),
            str(opts.get("comp_asc")),
            str(opts.get("nyq_tit")),
            str(opts.get("nyq_unid_lbl")),
            str(opts.get("nyq_asp_lbl")),
            str(opts.get("nyq_leg")),
            str(opts.get("nyq_lin")),
            str(opts.get("nyq_dec")),
            str(opts.get("nyq_ind")),
            str(opts.get("nyq_duv")),
            str(opts.get("nyq_area")),
            str(opts.get("nyq_esc_lbl")),
            str(opts.get("nyq_min")),
            str(opts.get("nyq_max")),
            str(opts.get("nyq_anot")),
            str(opts.get("bode_modo_lbl")),
            str(opts.get("bode_fase_lbl")),
            str(opts.get("bode_unid_lbl")),
            str(opts.get("bode_leg")),
            str(opts.get("bode_tit")),
            str(opts.get("bode_logy_lbl")),
            str(opts.get("bode_pot")),
            str(opts.get("bode_ind")),
            str(opts.get("bode_esc_lbl")),
            str(opts.get("bode_min")),
            str(opts.get("bode_max")),
            str(opts.get("bode_duv")),
            str(opts.get("cap_modo")),
            str(opts.get("cap_tit")),
            str(opts.get("cap_leg")),
            str(opts.get("cap_logx")),
            str(opts.get("cap_logy")),
            str(opts.get("cap_pot")),
            str(opts.get("adm_modo")),
            str(opts.get("adm_tit")),
            str(opts.get("adm_leg")),
            str(opts.get("adm_logx")),
            str(opts.get("adm_logy")),
            str(opts.get("adm_pot")),
            str(cfg_efetivo.get("preset_id")),
            str(cfg_efetivo.get("palette_id")),
            str(cfg_efetivo.get("export_fmt")),
            str(cfg_efetivo.get("export_dpi")),
            str(cfg_efetivo.get("csv_br")),
            str(idioma),
        ]
    )
    return hashlib.sha1("|".join(partes).encode("utf-8")).hexdigest()[:12]


@st.cache_data(show_spinner=False, max_entries=64)
def _ler_espectro_impedancia_cached(
    sha1_bytes: str,
    nome_arquivo: str,
    opcoes_tup: Tuple[str, str, str, int],
    inverter_sinal_zim: Optional[bool],
    area_cm2: Optional[float],
    espessura_nm: Optional[float],
    _conteudo_bytes: bytes,
) -> Dict[str, Any]:
    """Lê espectro de impedância retornando apenas `DataFrame` e primitivos (Camada 2)."""
    del sha1_bytes
    esp = ler_espectro_impedancia(
        _conteudo_bytes,
        nome_arquivo=nome_arquivo,
        opcoes=OpcoesParser(*opcoes_tup),
        inverter_sinal_zim=inverter_sinal_zim,
        geometria=GeometriaDispositivo(area_cm2=area_cm2, espessura_nm=espessura_nm),
    )
    qual_d = asdict(esp.qualidade)
    qual_d["avisos"] = list(qual_d.get("avisos") or ())
    return {
        "nome_arquivo": str(esp.nome_arquivo),
        "df": esp.df,
        "metadados": asdict(esp.metadados),
        "metadados_cabecalho": dict(esp.metadados_cabecalho),
        "leitura_meta": meta_leitura_para_dict(esp.leitura_meta),
        "colunas_mapeadas": dict(esp.colunas_mapeadas),
        "sinal_zim_invertido": bool(esp.sinal_zim_invertido),
        "qualidade": qual_d,
        "avisos": list(esp.avisos),
    }


def _ler_espectro_impedancia_ui(
    conteudo_bytes: bytes,
    *,
    nome_arquivo: str,
    opcoes: OpcoesParser,
    inverter_sinal_zim: Optional[bool],
    geometria: Optional[GeometriaDispositivo],
) -> Tuple[EspectroImpedanciaCarregado, str]:
    sha1 = hashlib.sha1(conteudo_bytes).hexdigest()
    area = geometria.area_cm2 if geometria is not None else None
    esp_nm = geometria.espessura_nm if geometria is not None else None
    dados = _ler_espectro_impedancia_cached(
        sha1,
        str(nome_arquivo),
        opcoes.to_cache_tuple(),
        inverter_sinal_zim,
        area,
        esp_nm,
        conteudo_bytes,
    )
    qual_d = dict(dados["qualidade"])
    qual_d["avisos"] = tuple(qual_d.get("avisos") or ())
    esp = EspectroImpedanciaCarregado(
        nome_arquivo=str(dados["nome_arquivo"]),
        df=dados["df"].copy(),
        metadados=MetadadosArquivo(**dados["metadados"]),
        metadados_cabecalho=dict(dados["metadados_cabecalho"]),
        leitura_meta=dict_para_meta_leitura(dados["leitura_meta"]),
        colunas_mapeadas=dict(dados["colunas_mapeadas"]),
        sinal_zim_invertido=bool(dados["sinal_zim_invertido"]),
        qualidade=DiagnosticoQualidadeEIS(**qual_d),
        avisos=list(dados["avisos"]),
    )
    return esp, f"{len(conteudo_bytes)}:{sha1[:16]}"


@st.cache_data(show_spinner=False, max_entries=128)
def _calcular_grandezas_impedancia_cached(
    assinatura_df: str,
    area_cm2: Optional[float],
    espessura_nm: Optional[float],
    _df_in: pd.DataFrame,
) -> pd.DataFrame:
    del assinatura_df
    return calcular_grandezas_impedancia(
        _df_in,
        geometria=GeometriaDispositivo(area_cm2=area_cm2, espessura_nm=espessura_nm),
    )


def _calcular_grandezas_impedancia_ui(
    df_in: pd.DataFrame,
    *,
    geometria: Optional[GeometriaDispositivo] = None,
) -> pd.DataFrame:
    area = geometria.area_cm2 if geometria is not None else None
    esp_nm = geometria.espessura_nm if geometria is not None else None
    sig = _digest_df_impedancia(df_in)
    return _calcular_grandezas_impedancia_cached(sig, area, esp_nm, df_in).copy()


@st.cache_data(show_spinner=False, max_entries=128)
def _extrair_metricas_impedancia_cached(
    assinatura_df: str,
    nome_arquivo: str,
    freq_refs: Tuple[float, float, float],
    area_cm2: Optional[float],
    espessura_nm: Optional[float],
    excluir_duvidosos: bool,
    qual_tup: Tuple[int, int, int, int, int, float],
    _df_in: pd.DataFrame,
) -> Dict[str, Any]:
    del assinatura_df
    esp_stub = EspectroImpedanciaCarregado(
        nome_arquivo=nome_arquivo,
        df=_df_in,
        metadados=MetadadosArquivo(arquivo=nome_arquivo, amostra="tmp"),
        metadados_cabecalho={},
        leitura_meta=ResultadoLeituraTabela(df=pd.DataFrame()),
        colunas_mapeadas={},
        sinal_zim_invertido=False,
        qualidade=DiagnosticoQualidadeEIS(*qual_tup),
        avisos=[],
    )
    return extrair_metricas_impedancia(
        esp_stub,
        freq_refs=freq_refs,
        geometria=GeometriaDispositivo(area_cm2=area_cm2, espessura_nm=espessura_nm),
        excluir_duvidosos=excluir_duvidosos,
    )


def _extrair_metricas_impedancia_ui(
    espectro: EspectroImpedanciaCarregado,
    *,
    freq_refs: Tuple[float, float, float],
    geometria: Optional[GeometriaDispositivo],
    excluir_duvidosos: bool,
) -> Dict[str, Any]:
    area = geometria.area_cm2 if geometria is not None else None
    esp_nm = geometria.espessura_nm if geometria is not None else None
    q = espectro.qualidade
    qual_tup = (
        int(q.n_total),
        int(q.n_indutivos),
        int(q.n_zre_negativos),
        int(q.n_ruido_extremo),
        int(q.n_duvidosos),
        float(q.frac_duvidosos_pct),
    )
    sig = _digest_df_impedancia(espectro.df)
    return dict(
        _extrair_metricas_impedancia_cached(
            sig,
            espectro.nome_arquivo,
            tuple(float(x) for x in freq_refs),
            area,
            esp_nm,
            bool(excluir_duvidosos),
            qual_tup,
            espectro.df,
        )
    )


def _podar_estado_impsol(
    estado: Any,
    *,
    tags_ativas: Optional[set[str]] = None,
    chave_slider_ativa: Optional[str] = None,
    rotulos_ativos: Optional[Sequence[str]] = None,
    sig_banda_ativa: Optional[str] = None,
    colunas_resumo_ativas: Optional[Sequence[str]] = None,
    preservar_meta_editor: bool = False,
    limpar_tudo: bool = False,
    store: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Remove chaves órfãs de curvas, sliders, referências e cache .zip no add-on de impedância."""
    alvo = st.session_state if store is None else store
    removidas = 0
    pref_on = f"{estado.key('curva_on')}_"
    pref_mk = f"{estado.key('curva_mk')}_"
    pref_ed = f"{estado.key('meta_editor')}_"
    pref_sl = f"{estado.key('freq_slider')}_"
    pref_bf = f"{estado.key('f_bf')}_"
    pref_mf = f"{estado.key('f_mf')}_"
    pref_af = f"{estado.key('f_af')}_"
    pref_nyq_area = f"{estado.key('nyq_area')}_"
    key_ref = estado.key("ref_comp_lbl")
    key_res_ord = estado.key("res_ord")

    if limpar_tudo:
        removidas += limpar_estado_controle_series(estado.key("series"), estado=alvo)
        for k_fixa in (estado.key("cache_zip"), estado.key("zip_cache"), key_ref, key_res_ord):
            if k_fixa in alvo:
                del alvo[k_fixa]
                removidas += 1
        for k in list(alvo.keys()):
            if not isinstance(k, str):
                continue
            if (
                k.startswith(pref_on)
                or k.startswith(pref_mk)
                or (not preservar_meta_editor and k.startswith(pref_ed))
                or k.startswith(pref_sl)
                or k.startswith(pref_bf)
                or k.startswith(pref_mf)
                or k.startswith(pref_af)
                or k.startswith(pref_nyq_area)
            ):
                del alvo[k]
                removidas += 1
        return removidas

    chave_bf_at = estado.key("f_bf", sig_banda_ativa) if sig_banda_ativa is not None else None
    chave_mf_at = estado.key("f_mf", sig_banda_ativa) if sig_banda_ativa is not None else None
    chave_af_at = estado.key("f_af", sig_banda_ativa) if sig_banda_ativa is not None else None

    for k in list(alvo.keys()):
        if not isinstance(k, str):
            continue
        if tags_ativas is not None and k.startswith(pref_on):
            if k[len(pref_on):] not in tags_ativas:
                del alvo[k]
                removidas += 1
        elif tags_ativas is not None and k.startswith(pref_mk):
            if k[len(pref_mk):] not in tags_ativas:
                del alvo[k]
                removidas += 1
        elif chave_slider_ativa is not None and k.startswith(pref_sl) and k != chave_slider_ativa:
            del alvo[k]
            removidas += 1
        elif chave_bf_at is not None and k.startswith(pref_bf) and k != chave_bf_at:
            del alvo[k]
            removidas += 1
        elif chave_mf_at is not None and k.startswith(pref_mf) and k != chave_mf_at:
            del alvo[k]
            removidas += 1
        elif chave_af_at is not None and k.startswith(pref_af) and k != chave_af_at:
            del alvo[k]
            removidas += 1

    if rotulos_ativos is not None and key_ref in alvo and alvo.get(key_ref) not in rotulos_ativos:
        del alvo[key_ref]
        removidas += 1
    if colunas_resumo_ativas is not None and key_res_ord in alvo and alvo.get(key_res_ord) not in colunas_resumo_ativas:
        del alvo[key_res_ord]
        removidas += 1
    return removidas


def _fmt_metrica_unid(val: Any, unid: str, usar_virgula: bool) -> str:
    """Formata métrica científica com unidade sem exibir unidade órfã quando `NaN`."""
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(fv):
        return "—"
    txt = fmt_cientifico(fv, 2, None, usar_virgula)
    return f"{txt} {unid}" if unid else txt


def _tr(chave: str, **kwargs: Any) -> str:
    idioma = st.session_state.get("idioma", DEFAULT_LOCALE)
    return t(f"addons.impedancia_solartron.{chave}", lang=idioma, **kwargs)


def _rotulos_colunas_resumo_ui() -> Dict[str, str]:
    return {
        "Rotulo": _tr("col_rotulo"),
        "Amostra": _tr("col_amostra"),
        "Condicao": _tr("col_condicao"),
        "Arquivo": _tr("col_arquivo"),
        "R_HF_Ohm": _tr("col_r_hf_ohm"),
        "Z_mod_LF_Ohm": _tr("col_z_mod_lf_ohm"),
        "f_pico_zim_Hz": _tr("col_f_pico_zim_hz"),
        "minus_Z_imag_pico_Ohm": _tr("col_minus_z_imag_pico_ohm"),
        "Z_real_no_pico_Ohm": _tr("col_z_real_no_pico_ohm"),
        "tau_RC_s": _tr("col_tau_rc_s"),
        "f_pico_cim_Hz": _tr("col_f_pico_cim_hz"),
        "C_imag_pico_F": _tr("col_c_imag_pico_f"),
        "tau_C_s": _tr("col_tau_c_s"),
        "f_45deg_Hz": _tr("col_f_45deg_hz"),
        "tau_45deg_s": _tr("col_tau_45deg_s"),
        "f_ref_BF_Hz": _tr("col_f_ref_bf_hz"),
        "f_ref_MF_Hz": _tr("col_f_ref_mf_hz"),
        "f_ref_AF_Hz": _tr("col_f_ref_af_hz"),
        "Z_mod_BF_Ohm": _tr("col_z_mod_bf_ohm"),
        "Z_mod_MF_Ohm": _tr("col_z_mod_mf_ohm"),
        "Z_mod_AF_Ohm": _tr("col_z_mod_af_ohm"),
        "Z_real_BF_Ohm": _tr("col_z_real_bf_ohm"),
        "Z_real_AF_Ohm": _tr("col_z_real_af_ohm"),
        "minus_Z_imag_BF_Ohm": _tr("col_minus_z_imag_bf_ohm"),
        "Phase_BF_deg": _tr("col_phase_bf_deg"),
        "Phase_MF_deg": _tr("col_phase_mf_deg"),
        "Phase_AF_deg": _tr("col_phase_af_deg"),
        "C_real_BF_F": _tr("col_c_real_bf_f"),
        "C_real_MF_F": _tr("col_c_real_mf_f"),
        "C_real_AF_F": _tr("col_c_real_af_f"),
        "C_esp_BF_F_cm2": _tr("col_c_esp_bf_f_cm2"),
        "C_esp_MF_F_cm2": _tr("col_c_esp_mf_f_cm2"),
        "C_esp_AF_F_cm2": _tr("col_c_esp_af_f_cm2"),
        "eps_real_BF": _tr("col_eps_real_bf"),
        "eps_real_MF": _tr("col_eps_real_mf"),
        "eps_real_AF": _tr("col_eps_real_af"),
        "n_pontos": _tr("col_n_pontos"),
        "n_pontos_analisados": _tr("col_n_pontos_analisados"),
        "n_duvidosos": _tr("col_n_duvidosos"),
        "n_indutivos": _tr("col_n_indutivos"),
        "frac_duvidosos_pct": _tr("col_frac_duvidosos_pct"),
        "f_min_Hz": _tr("col_f_min_hz"),
        "f_max_Hz": _tr("col_f_max_hz"),
    }


def _rotulos_colunas_comp_ui() -> Dict[str, str]:
    return {
        "Curva": _tr("col_comp_curva"),
        "Referência": _tr("col_comp_referencia"),
        "Δ|Z|_BF (%)": _tr("col_comp_dz_bf"),
        "Δ|Z|_MF (%)": _tr("col_comp_dz_mf"),
        "Δ|Z|_AF (%)": _tr("col_comp_dz_af"),
        "ΔC'_BF (%)": _tr("col_comp_dc_bf"),
        "ΔC'_AF (%)": _tr("col_comp_dc_af"),
        "ΔR_HF (%)": _tr("col_comp_dr_hf"),
        "Δτ_RC (%)": _tr("col_comp_dtau_rc"),
        "Razão τ_RC / τ_ref": _tr("col_comp_razao_tau"),
        "ΔFase_BF (°)": _tr("col_comp_dfase_bf"),
    }


def _rotulos_colunas_adm_ui() -> Dict[str, str]:
    return {
        "Espectro": _tr("col_adm_espectro"),
        "G_BF_S": _tr("col_adm_g_bf"),
        "G_AF_S": _tr("col_adm_g_af"),
        "G_max_S": _tr("col_adm_g_max"),
        "B_abs_BF_S": _tr("col_adm_b_bf"),
        "B_abs_AF_S": _tr("col_adm_b_af"),
        "Y_mod_BF_S": _tr("col_adm_y_bf"),
        "Y_mod_AF_S": _tr("col_adm_y_af"),
        "sigma_ac_BF_S_m": _tr("col_adm_sigma_bf"),
        "sigma_ac_AF_S_m": _tr("col_adm_sigma_af"),
        "sigma_ac_max_S_m": _tr("col_adm_sigma_max"),
    }


def _render_corpo(cfg_plot: dict, coletor: ColetorResultados) -> None:
    estado = namespace_estado("impsol")

    cabecalho_secao(
        _tr("cabecalho_titulo"),
        _tr("cabecalho_descricao"),
        icone=ICON,
    )

    entrada = painel_entrada(
        "impsol",
        _tr("uploader_label"),
        tipos=None,
        multiplos=True,
        key_uploader=estado.key("uploader"),
    )
    pacote_vinc, forcar_sync = render_seletor_vinculo_eis(
        _ID_SHARE_IMPSOL,
        estado.key("link"),
        tem_upload_proprio=not entrada.vazia,
        exigir_bytes=True,
        on_desvincular=lambda: _podar_estado_impsol(estado, limpar_tudo=True),
    )
    pares_vinc = (
        arquivos_efemeros_do_pacote(pacote_vinc)
        if pacote_vinc is not None
        else [(arq, None) for arq in entrada.arquivos]
    )
    if not pares_vinc:
        _podar_estado_impsol(estado, limpar_tudo=True)
        publicar_espectros_eis_ui(_ID_SHARE_IMPSOL, f"{ICON} {TITLE}", [])
        msg_sem_dados(_tr("sem_dados_msg"))
        return

    with st.expander(_tr("expander_config"), expanded=True):
        c1, c2 = st.columns([1.2, 1.0])
        sinal_opcoes = {
            "auto": _tr("sinal_auto"),
            "inverter": _tr("sinal_inverter"),
            "manter": _tr("sinal_manter"),
        }
        chaves_sinal_imp = list(sinal_opcoes.keys())
        sinal_sel = c1.selectbox(
            _tr("convencao_zim_label"),
            options=chaves_sinal_imp,
            index=obter_indice_opcao_sessao(st.session_state, "impsol", "sinal_zim", chaves_sinal_imp, 0),
            format_func=lambda k: sinal_opcoes[k],
            key=estado.key("sinal_zim"),
        )
        flag_zim = {"auto": None, "inverter": True, "manter": False}[sinal_sel]
        excluir_duv = bool(
            c2.checkbox(
                _tr("chk_excluir_duv"),
                value=obter_bool_sessao(st.session_state, "impsol", "exc_duv", False),
                help=_tr("help_excluir_duv"),
                key=estado.key("exc_duv"),
            )
        )
        salvar_param_sessao(st.session_state, "impsol", "sinal_zim", str(sinal_sel))
        salvar_param_sessao(st.session_state, "impsol", "exc_duv", bool(excluir_duv))

        g1, g2, g3, g4 = st.columns([1.0, 1.0, 1.0, 1.0])
        usar_area = bool(
            g1.checkbox(
                _tr("chk_usar_area"),
                value=obter_bool_sessao(st.session_state, "impsol", "use_area", False),
                key=estado.key("use_area"),
            )
        )
        salvar_param_sessao(st.session_state, "impsol", "use_area", bool(usar_area))
        area_cm2 = (
            float(
                g2.number_input(
                    _tr("area_label"),
                    min_value=1e-8,
                    max_value=1e4,
                    value=float(
                        obter_numero_sessao(
                            st.session_state,
                            "impsol",
                            "area_cm2",
                            0.10,
                            min_val=1e-8,
                            max_val=1e4,
                            tipo=float,
                        )
                    ),
                    format="%.5f",
                    key=estado.key("area_cm2"),
                )
            )
            if usar_area
            else None
        )
        if area_cm2 is not None:
            salvar_param_sessao(st.session_state, "impsol", "area_cm2", float(area_cm2))
        usar_esp = bool(
            g3.checkbox(
                _tr("chk_usar_esp"),
                value=obter_bool_sessao(st.session_state, "impsol", "use_esp", False),
                disabled=not usar_area,
                key=estado.key("use_esp"),
            )
        )
        salvar_param_sessao(st.session_state, "impsol", "use_esp", bool(usar_esp))
        espessura_nm = (
            float(
                g4.number_input(
                    _tr("espessura_label"),
                    min_value=1.0,
                    max_value=1e7,
                    value=float(
                        obter_numero_sessao(
                            st.session_state,
                            "impsol",
                            "esp_nm",
                            150.0,
                            min_val=1.0,
                            max_val=1e7,
                            tipo=float,
                        )
                    ),
                    step=10.0,
                    key=estado.key("esp_nm"),
                )
            )
            if (usar_area and usar_esp)
            else None
        )
        if espessura_nm is not None:
            salvar_param_sessao(st.session_state, "impsol", "esp_nm", float(espessura_nm))
        geometria = GeometriaDispositivo(area_cm2=area_cm2, espessura_nm=espessura_nm)

        cfg_efetivo = seletor_preset_ui(cfg_plot, estado, mostrar_paleta=True)

    usar_virgula = bool(cfg_efetivo.get("usar_virgula", True))

    espectros: List[EspectroImpedanciaCarregado] = []
    assinaturas_arqs: List[str] = []
    raws_espectros: List[bytes] = []
    itens_vinc_espectros: List[Optional[Dict[str, Any]]] = []
    diag_mostrado = False
    for arq, item_vinc in pares_vinc:
        raw_b = arq.getvalue()
        res_esp = executar_com_aviso_ui(
            _ler_espectro_impedancia_ui,
            raw_b,
            nome_arquivo=str(arq.name),
            opcoes=entrada.opcoes,
            inverter_sinal_zim=flag_zim,
            geometria=geometria,
            contexto=_tr("ctx_leitura_arquivo", arquivo=str(arq.name)),
            fallback=None,
        )
        if res_esp is not None:
            esp, sig_arq = res_esp
            espectros.append(esp)
            assinaturas_arqs.append(sig_arq)
            raws_espectros.append(raw_b)
            itens_vinc_espectros.append(item_vinc)
            if not diag_mostrado and entrada.slot_diag is not None:
                exibir_diagnostico_leitura(entrada.slot_diag, esp.leitura_meta, str(arq.name))
                diag_mostrado = True

    if not espectros:
        _podar_estado_impsol(estado, limpar_tudo=True)
        publicar_espectros_eis_ui(_ID_SHARE_IMPSOL, f"{ICON} {TITLE}", [])
        return

    extra_cols = [
        {
            _tr("col_pontos"): e.qualidade.n_total,
            _tr("col_sinalizados"): e.qualidade.n_duvidosos,
            _tr("col_colunas"): f"f={e.colunas_mapeadas.get('Freq')}",
        }
        for e in espectros
    ]
    meta_editados, ativos = editar_metadados_ui(
        [e.metadados for e in espectros],
        estado,
        titulo=_tr("expander_metadados"),
        extra_colunas_leitura=extra_cols,
        expanded=False,
        assinaturas_arquivos=assinaturas_arqs,
    )

    pares_ativos = [
        (esp, meta_ed, raw_b, item_vinc)
        for esp, meta_ed, raw_b, item_vinc, ok in zip(
            espectros, meta_editados, raws_espectros, itens_vinc_espectros, ativos
        )
        if ok
    ]
    if not pares_ativos:
        _podar_estado_impsol(estado, limpar_tudo=True, preservar_meta_editor=True)
        publicar_espectros_eis_ui(_ID_SHARE_IMPSOL, f"{ICON} {TITLE}", [])
        msg_sem_dados(_tr("sem_dados_ativos"))
        return

    log_min, log_max = calcular_limites_log_frequencia([e for e, _, _, _ in pares_ativos])
    faixa_log_efetiva: Optional[Tuple[float, float]] = None

    cont_espectros: Dict[str, int] = {}
    nomes_usados_imp: set[str] = set()
    mapa_itens_imp: Dict[str, Tuple[EspectroImpedanciaCarregado, MetadadosArquivo, str]] = {}
    raw_por_nome_can: Dict[str, bytes] = {}
    item_vinc_por_nome_can: Dict[str, Optional[Dict[str, Any]]] = {}
    nomes_canonicos_imp: List[str] = []

    for esp, meta_ed, raw_b, item_vinc in pares_ativos:
        sig_base = _identificador_unico_espectro(esp, 0)
        ocorr = cont_espectros.get(sig_base, 0)
        cont_espectros[sig_base] = ocorr + 1
        tag_arq = sig_base if ocorr == 0 else _identificador_unico_espectro(esp, ocorr)

        base_can = sugerir_rotulo_curva(meta_ed, esp.nome_arquivo)
        nome_can = base_can
        if nome_can in nomes_usados_imp:
            nome_can = f"{base_can} [{esp.nome_arquivo}]"
            k_dup = 2
            while nome_can in nomes_usados_imp:
                nome_can = f"{base_can} [{esp.nome_arquivo}] (#{k_dup})"
                k_dup += 1
        nomes_usados_imp.add(nome_can)
        nomes_canonicos_imp.append(nome_can)
        mapa_itens_imp[nome_can] = (esp, meta_ed, tag_arq)
        raw_por_nome_can[nome_can] = raw_b
        item_vinc_por_nome_can[nome_can] = item_vinc

    if pacote_vinc is not None:
        itens_alinhados = [
            item_vinc_por_nome_can[nc]
            for nc in nomes_canonicos_imp
            if item_vinc_por_nome_can.get(nc) is not None
        ]
        aplicar_sincronia_series_se_necessario(
            estado.key("series"),
            estado.key("link"),
            pacote_vinc["origem_id"],
            pacote_vinc["versao"],
            itens_alinhados,
            nomes_canonicos_imp,
            cfg_efetivo,
            forcar=forcar_sync,
            estado=st.session_state,
        )

    cfg_series_imp = render_controle_series(
        nomes_canonicos_imp,
        cfg_efetivo,
        estado.key("series"),
    )
    sig_banda = f"{log_min:.2f}_{log_max:.2f}"
    chave_slider_imp = estado.key("freq_slider", sig_banda) if log_max > log_min else None
    tags_ativas_imp = {
        mapa_itens_imp[serie_cfg["nome_original"]][2]
        for serie_cfg in cfg_series_imp
    }
    _podar_estado_impsol(
        estado,
        tags_ativas=tags_ativas_imp,
        chave_slider_ativa=chave_slider_imp,
        sig_banda_ativa=sig_banda,
    )

    pares_ordenados: List[Tuple[EspectroImpedanciaCarregado, MetadadosArquivo]] = []
    configs_curvas: List[Dict[str, Any]] = []
    rotulos_marcadores_ui = {
        "o": _tr("mk_o"),
        "s": _tr("mk_s"),
        "^": _tr("mk_up"),
        "D": _tr("mk_d"),
        "v": _tr("mk_v"),
        "P": _tr("mk_p"),
        "X": _tr("mk_x"),
        "<": _tr("mk_lt"),
        ">": _tr("mk_gt"),
    }

    with st.expander(_tr("expander_curvas"), expanded=True):
        if chave_slider_imp is not None:
            faixa_log = st.slider(
                _tr("slider_freq_label"),
                min_value=log_min,
                max_value=log_max,
                value=(log_min, log_max),
                step=0.1,
                key=chave_slider_imp,
            )
            if abs(float(faixa_log[0]) - log_min) > 1e-9 or abs(float(faixa_log[1]) - log_max) > 1e-9:
                faixa_log_efetiva = (float(faixa_log[0]), float(faixa_log[1]))
                f_lo_hz = 10.0 ** faixa_log_efetiva[0]
                f_hi_hz = 10.0 ** faixa_log_efetiva[1]
                st.caption(
                    _tr(
                        "caption_recorte_ativo",
                        f_lo=fmt_cientifico(f_lo_hz, 2, None, usar_virgula),
                        f_hi=fmt_cientifico(f_hi_hz, 2, None, usar_virgula),
                    )
                )

        st.markdown(f"##### {_tr('titulo_visib_marcadores')}")
        cols_cfg_curvas = st.columns(min(len(cfg_series_imp), 4))
        for idx_f, serie_cfg in enumerate(cfg_series_imp):
            nome_can = serie_cfg["nome_original"]
            esp, meta_ed, tag_arq = mapa_itens_imp[nome_can]
            col_ui = cols_cfg_curvas[idx_f % len(cols_cfg_curvas)]
            with col_ui:
                st.caption(f"**#{idx_f + 1}: {serie_cfg['rotulo']}**")
                ativa_c = bool(st.checkbox(_tr("chk_exibir"), value=True, key=estado.key("curva_on", tag_arq)))
                mk_c = st.selectbox(
                    _tr("marcador_label"),
                    options=list(_MARCADORES),
                    index=idx_f % len(_MARCADORES),
                    format_func=lambda m: rotulos_marcadores_ui.get(m, _ROTULOS_MARCADORES.get(m, m)),
                    key=estado.key("curva_mk", tag_arq),
                )
            pares_ordenados.append((esp, meta_ed))
            configs_curvas.append(
                {
                    "ativa": ativa_c,
                    "nome_canonico": nome_can,
                    "label": serie_cfg["rotulo"],
                    "color": serie_cfg["cor"],
                    "marker": mk_c,
                }
            )

    curvas_ativas = aplicar_personalizacao_curvas(
        pares_ordenados,
        configs_curvas,
        cfg_efetivo,
        faixa_log_f=faixa_log_efetiva,
    )
    if not curvas_ativas:
        publicar_espectros_eis_ui(_ID_SHARE_IMPSOL, f"{ICON} {TITLE}", [])
        msg_sem_dados(_tr("sem_dados_janela"))
        return

    if pacote_vinc is None:
        itens_pool_imp = [
            normalizar_item_compartilhado(
                item["espectro"].nome_arquivo,
                conteudo_bytes=raw_por_nome_can.get(str(item["nome_canonico"])),
                df=mapa_itens_imp[str(item["nome_canonico"])][0].df,
                nome_canonico=str(item["nome_canonico"]),
                rotulo=str(item["label"]),
                cor=str(item["color"]),
            )
            for item in curvas_ativas
        ]
        publicar_espectros_eis_ui(_ID_SHARE_IMPSOL, f"{ICON} {TITLE}", itens_pool_imp)
    else:
        publicar_espectros_eis_ui(_ID_SHARE_IMPSOL, f"{ICON} {TITLE}", [])

    # Faixa de frequência compartilhada e frequências de referência configuráveis
    f_min_global = float(min(item["espectro"].df["Freq"].min() for item in curvas_ativas))
    f_max_global = float(max(item["espectro"].df["Freq"].max() for item in curvas_ativas))
    f_bf_sug, f_mf_sug, f_af_sug = _sugerir_frequencias_referencia(f_min_global, f_max_global)
    f_bf_sug = float(np.clip(f_bf_sug, 1e-7, 1e12))
    f_mf_sug = float(np.clip(f_mf_sug, 1e-7, 1e12))
    f_af_sug = float(np.clip(f_af_sug, 1e-7, 1e12))

    with st.expander(_tr("expander_freq_refs"), expanded=False):
        fr1, fr2, fr3 = st.columns(3)
        f_ref_bf = float(
            fr1.number_input(_tr("freq_bf_label"), min_value=1e-7, max_value=1e12, value=f_bf_sug, format="%.4g", key=estado.key("f_bf", sig_banda))
        )
        f_ref_mf = float(
            fr2.number_input(_tr("freq_mf_label"), min_value=1e-7, max_value=1e12, value=f_mf_sug, format="%.4g", key=estado.key("f_mf", sig_banda))
        )
        f_ref_af = float(
            fr3.number_input(_tr("freq_af_label"), min_value=1e-7, max_value=1e12, value=f_af_sug, format="%.4g", key=estado.key("f_af", sig_banda))
        )

    espectros_proc: List[Dict[str, Any]] = []
    linhas_resumo: List[Dict[str, Any]] = []
    avisos_gerais: List[str] = []

    for item in curvas_ativas:
        esp = item["espectro"]
        meta_ed = item["meta"]
        rotulo = str(item["label"])

        met = _extrair_metricas_impedancia_ui(
            esp,
            freq_refs=(f_ref_bf, f_ref_mf, f_ref_af),
            geometria=geometria,
            excluir_duvidosos=excluir_duv,
        )
        df_proc = _calcular_grandezas_impedancia_ui(esp.df, geometria=geometria)
        for col_f in ("flag_indutivo", "flag_zre_negativo", "flag_ruido_extremo", "flag_qualidade_duvidosa"):
            if col_f in esp.df.columns:
                df_proc[col_f] = esp.df[col_f]

        espectros_proc.append(
            {
                "label": rotulo,
                "color": item["color"],
                "marker": item["marker"],
                "df": df_proc,
                "espectro": esp,
                "meta": meta_ed,
                "metricas": met,
            }
        )
        row = {"Rotulo": rotulo, "Arquivo": esp.nome_arquivo, "Amostra": meta_ed.amostra, "Condicao": meta_ed.condicao}
        row.update(met)
        linhas_resumo.append(row)
        for av in esp.avisos:
            avisos_gerais.append(f"[{rotulo}] {av}")

        payload_reg, unid_reg = metricas_para_registro_impedancia(met)
        if payload_reg:
            coletor.adicionar(
                str(item.get("nome_canonico") or rotulo),
                payload_reg,
                unidades=unid_reg,
                meta={
                    "arquivo": esp.nome_arquivo,
                    "condicao": meta_ed.condicao,
                    "rotulo_legenda": rotulo,
                    "area_cm2": area_cm2,
                    "espessura_nm": espessura_nm,
                    "excluir_duvidosos": excluir_duv,
                    "faixa_log_f": faixa_log_efetiva,
                },
            )

    df_resumo_num = pd.DataFrame(linhas_resumo)

    m0 = espectros_proc[0]["metricas"]
    linha_metricas(
        [
            (_tr("metrica_espectros_ativos"), len(espectros_proc)),
            (_tr("metrica_r_hf"), _fmt_metrica_unid(m0["R_HF_Ohm"], "Ω", usar_virgula)),
            (_tr("metrica_zmod_bf"), _fmt_metrica_unid(m0["Z_mod_BF_Ohm"], "Ω", usar_virgula)),
            (_tr("metrica_creal_bf"), _fmt_metrica_unid(m0["C_real_BF_F"], "F", usar_virgula)),
            (_tr("metrica_tau_rc"), _fmt_metrica_unid(m0["tau_RC_s"], "s", usar_virgula)),
        ],
        usar_virgula=usar_virgula,
    )

    if avisos_gerais:
        with st.expander(_tr("expander_avisos_qualidade", qtd=len(avisos_gerais)), expanded=False):
            for av in avisos_gerais:
                st.caption(f"• {av}")

    _SUBABAS_IMPSOL = (
        "📊 Resumo & Comparação",
        "🌀 Nyquist",
        "📈 Bode",
        "🔋 Capacitância & Dielétrico",
        "⚡ Admitância & σ_AC",
    )
    rotulos_subabas_imp = {
        _SUBABAS_IMPSOL[0]: _tr("subaba_resumo"),
        _SUBABAS_IMPSOL[1]: _tr("subaba_nyquist"),
        _SUBABAS_IMPSOL[2]: _tr("subaba_bode"),
        _SUBABAS_IMPSOL[3]: _tr("subaba_capacitancia"),
        _SUBABAS_IMPSOL[4]: _tr("subaba_admitancia"),
    }
    grupos_disp = list(GRUPOS_METRICAS_RESUMO.keys())
    rotulos_grupos_imp = {
        "Relaxação & τ_RC": _tr("grupo_relaxacao"),
        "Referências BF / MF / AF": _tr("grupo_referencias"),
        "Capacitância & Dielétrico": _tr("grupo_capacitancia"),
        "Qualidade & Faixa": _tr("grupo_qualidade"),
    }
    opts_default: Dict[str, Any] = {
        "res_grupos": list(grupos_disp),
        "res_ord": "",
        "res_asc": True,
        "ref_comp_lbl": "",
        "comp_ord": "",
        "comp_asc": True,
        "nyq_tit": _tr("nyq_tit_padrao"),
        "nyq_unid_lbl": "Automática",
        "nyq_asp_lbl": "Isométrica 1:1 (Ortonormal)",
        "nyq_leg": "upper right",
        "nyq_lin": False,
        "nyq_dec": False,
        "nyq_ind": False,
        "nyq_duv": True,
        "nyq_area": None,
        "nyq_esc_lbl": "Igualada Automática",
        "nyq_min": 0.0,
        "nyq_max": 800.0,
        "nyq_anot": "",
        "bode_modo_lbl": "Z' (cheio) e -Z'' (vazado) — Padrão Lab",
        "bode_fase_lbl": "-θ (capacitivo positivo)",
        "bode_unid_lbl": "Automática",
        "bode_leg": "center left",
        "bode_tit": _tr("bode_tit_padrao"),
        "bode_logy_lbl": "Automática (log em |Z|, linear em Z')",
        "bode_pot": True,
        "bode_ind": False,
        "bode_esc_lbl": "Igualada Automática (Z' e -Z'')",
        "bode_min": 0.0,
        "bode_max": 800.0,
        "bode_duv": False,
        "cap_modo": "absoluta",
        "cap_tit": _tr("cap_tit_padrao"),
        "cap_leg": "best",
        "cap_logx": True,
        "cap_logy": True,
        "cap_pot": True,
        "adm_modo": "admitancia",
        "adm_tit": _tr("adm_tit_padrao"),
        "adm_leg": "best",
        "adm_logx": True,
        "adm_logy": True,
        "adm_pot": True,
    }
    opts_salvas = estado.get("opts_subabas")
    opts: Dict[str, Any] = dict(opts_default)
    if isinstance(opts_salvas, Mapping):
        for k_opt in opts_default:
            if k_opt in opts_salvas:
                opts[k_opt] = opts_salvas[k_opt]
    for k_tit_opt, k_tit_tr in (
        ("nyq_tit", "nyq_tit_padrao"),
        ("bode_tit", "bode_tit_padrao"),
        ("cap_tit", "cap_tit_padrao"),
        ("adm_tit", "adm_tit_padrao"),
    ):
        if str(opts.get(k_tit_opt, "")) in (
            t(f"addons.impedancia_solartron.{k_tit_tr}", lang="pt_br"),
            t(f"addons.impedancia_solartron.{k_tit_tr}", lang="en"),
        ):
            opts[k_tit_opt] = opts_default[k_tit_opt]
    estado.set("opts_subabas", opts)

    rotulos_ativos_imp = [p["label"] for p in espectros_proc]
    _podar_estado_impsol(estado, rotulos_ativos=rotulos_ativos_imp)
    if opts.get("ref_comp_lbl") not in rotulos_ativos_imp:
        opts["ref_comp_lbl"] = ""

    subaba_ativa = seletor_abas_lazy(
        _SUBABAS_IMPSOL,
        key=estado.key("subaba_vis"),
        label=_tr("label_subabas"),
        format_func=lambda s: rotulos_subabas_imp.get(s, s),
    )

    def _derivar_nyquist() -> Tuple[str, bool, str, bool]:
        unid_n = "auto" if opts["nyq_unid_lbl"] == "Automática" else str(opts["nyq_unid_lbl"])
        asp_n = str(opts["nyq_asp_lbl"]).startswith("Isométrica")
        esc_map = {
            "Igualada Automática": "igualada_auto",
            "Automática Independente": "auto_independente",
            "Manual": "manual",
        }
        modo_e = esc_map.get(str(opts["nyq_esc_lbl"]), "igualada_auto")
        area_val = geometria.tem_area if opts["nyq_area"] is None else bool(opts["nyq_area"])
        norm_a = bool(area_val and geometria.tem_area)
        return unid_n, asp_n, modo_e, norm_a

    def _derivar_bode() -> Tuple[str, bool, str, Optional[bool], str]:
        m_bode = "re_im" if str(opts["bode_modo_lbl"]).startswith("Z'") else "modulo_fase"
        f_inv = str(opts["bode_fase_lbl"]).startswith("-θ")
        unid_b = "auto" if opts["bode_unid_lbl"] == "Automática" else str(opts["bode_unid_lbl"])
        logy_lbl = str(opts["bode_logy_lbl"])
        log_y_b: Optional[bool] = (
            None if logy_lbl.startswith("Automática") else (logy_lbl == "Logarítmica")
        )
        esc_b_map = {
            "Igualada Automática (Z' e -Z'')": "igualada_auto",
            "Automática Independente": "auto_independente",
            "Manual": "manual",
        }
        modo_e_b = esc_b_map.get(str(opts["bode_esc_lbl"]), "igualada_auto")
        return m_bode, f_inv, unid_b, log_y_b, modo_e_b

    def _fig_nyq() -> Figure:
        unid_nyq, aspecto_1_1, modo_esc_nyq, norm_area_nyq = _derivar_nyquist()
        return plotar_nyquist_impedancia(
            espectros_proc,
            cfg_efetivo,
            normalizado_area=norm_area_nyq,
            aspecto_1_1=aspecto_1_1,
            marcar_duvidosos=bool(opts["nyq_duv"]),
            conectar_linhas=bool(opts["nyq_lin"]),
            marcar_decadas=bool(opts["nyq_dec"]),
            exibir_cauda_indutiva=bool(opts["nyq_ind"]),
            unidade_z=unid_nyq,
            modo_escala=modo_esc_nyq,
            z_min_manual=float(opts["nyq_min"]),
            z_max_manual=float(opts["nyq_max"]),
            anotacao_interna=str(opts["nyq_anot"]),
            legenda_loc=str(opts["nyq_leg"]),
            titulo=str(opts["nyq_tit"]).strip() or None,
            rotulo_duvidoso=_tr("plot_duvidoso_nyq"),
        )

    def _fig_bode() -> Figure:
        modo_bode, fase_inv_bode, unid_bode, log_y_bode, modo_esc_bode = _derivar_bode()
        return plotar_bode_impedancia(
            espectros_proc,
            cfg_efetivo,
            modo=modo_bode,
            log_y_principal=log_y_bode,
            fase_invertida=fase_inv_bode,
            notacao_potencia=bool(opts["bode_pot"]),
            unidade_z=unid_bode,
            modo_escala=modo_esc_bode,
            z_min_manual=float(opts["bode_min"]),
            z_max_manual=float(opts["bode_max"]),
            exibir_cauda_indutiva=bool(opts["bode_ind"]),
            marcar_duvidosos=bool(opts["bode_duv"]),
            legenda_loc=str(opts["bode_leg"]),
            titulo=str(opts["bode_tit"]).strip() or None,
            rotulo_freq=_tr("plot_freq_hz"),
            rotulo_fase_inv=_tr("plot_fase_inv"),
            rotulo_fase_bruta=_tr("plot_fase_bruta"),
            rotulo_grupo_fase_inv=_tr("plot_grupo_fase_inv"),
            rotulo_grupo_fase_bruta=_tr("plot_grupo_fase_bruta"),
            rotulo_duvidoso=_tr("plot_duvidoso_bode"),
        )

    def _fig_cap(modo_override: Optional[str] = None) -> Figure:
        return plotar_capacitancia_impedancia(
            espectros_proc,
            cfg_efetivo,
            modo=modo_override or str(opts["cap_modo"]),
            log_x=bool(opts["cap_logx"]),
            log_y=bool(opts["cap_logy"]),
            notacao_potencia=bool(opts["cap_pot"]),
            legenda_loc=str(opts["cap_leg"]),
            titulo=str(opts["cap_tit"]).strip() or None,
            rotulo_freq=_tr("plot_freq_hz"),
            rotulo_c_esp=_tr("plot_c_esp"),
            rotulo_eps_real=_tr("plot_eps_real"),
            rotulo_tan_delta=_tr("plot_tan_delta"),
            rotulo_c_real=_tr("plot_c_real"),
            rotulo_c_imag=_tr("plot_c_imag"),
        )

    def _fig_adm(modo_override: Optional[str] = None) -> Figure:
        return plotar_admitancia_impedancia(
            espectros_proc,
            cfg_efetivo,
            modo=modo_override or str(opts["adm_modo"]),
            log_x=bool(opts["adm_logx"]),
            log_y=bool(opts["adm_logy"]),
            notacao_potencia=bool(opts["adm_pot"]),
            legenda_loc=str(opts["adm_leg"]),
            titulo=str(opts["adm_tit"]).strip() or None,
            rotulo_freq=_tr("plot_freq_hz"),
            rotulo_sigma_ac=_tr("plot_sigma_ac"),
            rotulo_condutancia=_tr("plot_condutancia"),
            rotulo_susceptancia=_tr("plot_susceptancia"),
            rotulo_admitancia=_tr("plot_admitancia"),
        )

    cap_disponivel = not (
        (opts["cap_modo"] == "especifica" and not geometria.tem_area)
        or (opts["cap_modo"] in ("dieletrica", "eps_real") and not geometria.permite_dieletrico)
    )
    adm_disponivel = not (opts["adm_modo"] == "sigma_ac" and not geometria.permite_dieletrico)

    if subaba_ativa == _SUBABAS_IMPSOL[0]:
        st.markdown(f"#### {_tr('titulo_tabela_resumo')}")
        r1, r2, r3 = st.columns([2.0, 1.2, 0.8])
        grupos_default = [g for g in (opts.get("res_grupos") or grupos_disp) if g in grupos_disp] or list(grupos_disp)
        grupos_sel = r1.multiselect(
            _tr("grupos_metricas_label"),
            options=grupos_disp,
            default=grupos_default,
            format_func=lambda g: rotulos_grupos_imp.get(g, g),
            key=estado.key("res_grupos"),
        )
        opts["res_grupos"] = list(grupos_sel)
        df_resumo_cols = filtrar_e_ordenar_resumo_impedancia(df_resumo_num, grupos_ativos=grupos_sel)
        cols_ord_disp = list(df_resumo_cols.columns)
        rotulos_cols_res = _rotulos_colunas_resumo_ui()
        _podar_estado_impsol(estado, colunas_resumo_ativas=cols_ord_disp)
        if opts.get("res_ord") not in cols_ord_disp:
            opts["res_ord"] = cols_ord_disp[0] if cols_ord_disp else ""
        idx_res_ord = cols_ord_disp.index(opts["res_ord"]) if opts["res_ord"] in cols_ord_disp else 0
        col_ord_res = str(
            r2.selectbox(
                _tr("ordenar_resumo_label"),
                options=cols_ord_disp,
                index=idx_res_ord,
                format_func=lambda c: rotulos_cols_res.get(c, c),
                key=estado.key("res_ord"),
            )
        )
        opts["res_ord"] = col_ord_res
        ord_cres_res = bool(r3.checkbox(_tr("chk_ordem_crescente"), value=bool(opts["res_asc"]), key=estado.key("res_asc")))
        opts["res_asc"] = ord_cres_res

        df_resumo_vis = filtrar_e_ordenar_resumo_impedancia(
            df_resumo_num,
            grupos_ativos=grupos_sel,
            ordenar_por=col_ord_res,
            ascendente=ord_cres_res,
        )
        st.dataframe(
            formatar_tabela_resumo_impedancia(df_resumo_vis, usar_virgula),
            use_container_width=True,
            hide_index=True,
            column_config={c: rotulos_cols_res[c] for c in df_resumo_vis.columns if c in rotulos_cols_res},
        )

        if len(grupos_sel) < len(grupos_disp):
            dl1, dl2 = st.columns(2)
            with dl1:
                botao_download_csv(
                    df_resumo_vis,
                    "Resumo_Filtrado_Impedancia_Solartron",
                    cfg_efetivo,
                    estado.key("csv_resumo"),
                    label=_tr("btn_dl_resumo_filtrado"),
                )
            with dl2:
                botao_download_csv(
                    df_resumo_num,
                    "Resumo_Completo_Impedancia_Solartron",
                    cfg_efetivo,
                    estado.key("csv_resumo_completo"),
                    label=_tr("btn_dl_resumo_completo"),
                )
        else:
            botao_download_csv(
                df_resumo_vis,
                "Resumo_Impedancia_Solartron",
                cfg_efetivo,
                estado.key("csv_resumo"),
            )

        if len(linhas_resumo) >= 2:
            st.markdown(f"#### {_tr('titulo_comparacao')}")
            cm1, cm2, cm3 = st.columns([1.6, 1.2, 0.8])
            rotulos_disp = [p["label"] for p in espectros_proc]
            idx_ref_def = rotulos_disp.index(opts["ref_comp_lbl"]) if opts["ref_comp_lbl"] in rotulos_disp else 0
            ref_lbl_comp = str(
                cm1.selectbox(
                    _tr("sel_ref_comp_label"),
                    options=rotulos_disp,
                    index=idx_ref_def,
                    key=estado.key("ref_comp_lbl"),
                )
            )
            opts["ref_comp_lbl"] = ref_lbl_comp
            idx_ref = rotulos_disp.index(ref_lbl_comp) if ref_lbl_comp in rotulos_disp else 0
            df_comp = comparar_espectros_impedancia(linhas_resumo, indice_referencia=idx_ref)
            cols_comp = list(df_comp.columns)
            rotulos_cols_comp = _rotulos_colunas_comp_ui()
            idx_comp_ord = cols_comp.index(opts["comp_ord"]) if opts["comp_ord"] in cols_comp else 0
            col_ord_comp = str(
                cm2.selectbox(
                    _tr("ordenar_comp_label"),
                    options=cols_comp,
                    index=idx_comp_ord,
                    format_func=lambda c: rotulos_cols_comp.get(c, c),
                    key=estado.key("comp_ord"),
                )
            )
            opts["comp_ord"] = col_ord_comp
            ord_cres_comp = bool(cm3.checkbox(_tr("chk_crescente"), value=bool(opts["comp_asc"]), key=estado.key("comp_asc")))
            opts["comp_asc"] = ord_cres_comp
            df_comp_vis = filtrar_e_ordenar_resumo_impedancia(
                df_comp,
                grupos_ativos=None,
                ordenar_por=col_ord_comp,
                ascendente=ord_cres_comp,
            )
            st.dataframe(
                formatar_tabela_resumo_impedancia(df_comp_vis, usar_virgula),
                use_container_width=True,
                hide_index=True,
                column_config={c: rotulos_cols_comp[c] for c in df_comp_vis.columns if c in rotulos_cols_comp},
            )
            botao_download_csv(
                df_comp_vis,
                "Comparacao_Condicoes_Impedancia",
                cfg_efetivo,
                estado.key("csv_comp"),
                label=_tr("btn_dl_comp"),
            )
        else:
            st.caption(_tr("caption_habilitar_comp"))
        estado.set("opts_subabas", opts)

    elif subaba_ativa == _SUBABAS_IMPSOL[1]:
        opcoes_unid_nyq = ["Automática", "Ω", "kΩ", "MΩ"]
        opcoes_asp_nyq = ["Isométrica 1:1 (Ortonormal)", "Livre (Estilo Origin)"]
        rotulos_asp_nyq = {
            opcoes_asp_nyq[0]: _tr("asp_isometrica"),
            opcoes_asp_nyq[1]: _tr("asp_livre"),
        }
        opcoes_leg_nyq = ["upper right", "upper left", "lower right", "lower left", "best"]
        opcoes_esc_nyq = ["Igualada Automática", "Automática Independente", "Manual"]
        rotulos_esc_nyq = {
            opcoes_esc_nyq[0]: _tr("esc_igualada_auto"),
            opcoes_esc_nyq[1]: _tr("esc_auto_indep"),
            opcoes_esc_nyq[2]: _tr("esc_manual"),
        }

        ny1, ny2, ny3, ny4 = st.columns([1.4, 0.8, 1.1, 1.0])
        opts["nyq_tit"] = ny1.text_input(_tr("nyq_tit_label"), value=str(opts["nyq_tit"]), key=estado.key("nyq_tit"))
        opts["nyq_unid_lbl"] = ny2.selectbox(
            _tr("unid_z_label"),
            opcoes_unid_nyq,
            index=opcoes_unid_nyq.index(opts["nyq_unid_lbl"]) if opts["nyq_unid_lbl"] in opcoes_unid_nyq else 0,
            format_func=lambda u: _tr("opcao_automatica") if u == "Automática" else u,
            key=estado.key("nyq_unid"),
        )
        opts["nyq_asp_lbl"] = ny3.selectbox(
            _tr("nyq_asp_label"),
            opcoes_asp_nyq,
            index=opcoes_asp_nyq.index(opts["nyq_asp_lbl"]) if opts["nyq_asp_lbl"] in opcoes_asp_nyq else 0,
            format_func=lambda o: rotulos_asp_nyq.get(o, o),
            key=estado.key("nyq_asp"),
        )
        opts["nyq_leg"] = ny4.selectbox(
            _tr("pos_legenda_label"),
            opcoes_leg_nyq,
            index=opcoes_leg_nyq.index(opts["nyq_leg"]) if opts["nyq_leg"] in opcoes_leg_nyq else 0,
            key=estado.key("nyq_leg"),
        )

        ny5, ny6, ny7, ny8 = st.columns(4)
        opts["nyq_lin"] = bool(ny5.checkbox(_tr("chk_nyq_linhas"), value=bool(opts["nyq_lin"]), key=estado.key("nyq_lin")))
        opts["nyq_dec"] = bool(ny6.checkbox(_tr("chk_nyq_decadas"), value=bool(opts["nyq_dec"]), key=estado.key("nyq_dec")))
        opts["nyq_ind"] = bool(ny7.checkbox(_tr("chk_nyq_indutiva"), value=bool(opts["nyq_ind"]), key=estado.key("nyq_ind")))
        opts["nyq_duv"] = bool(ny8.checkbox(_tr("chk_nyq_duvidosos"), value=bool(opts["nyq_duv"]), key=estado.key("nyq_duv")))

        ny9, ny10, ny11, ny12 = st.columns([1.0, 1.4, 0.8, 0.8])
        val_area_ini = geometria.tem_area if opts["nyq_area"] is None else bool(opts["nyq_area"])
        norm_area_ui = bool(
            ny9.checkbox(
                _tr("chk_nyq_norm_area"),
                value=val_area_ini if geometria.tem_area else False,
                disabled=not geometria.tem_area,
                key=estado.key("nyq_area", "com_area" if geometria.tem_area else "sem_area"),
            )
        )
        if geometria.tem_area:
            opts["nyq_area"] = norm_area_ui
        opts["nyq_esc_lbl"] = ny10.selectbox(
            _tr("nyq_esc_label"),
            opcoes_esc_nyq,
            index=opcoes_esc_nyq.index(opts["nyq_esc_lbl"]) if opts["nyq_esc_lbl"] in opcoes_esc_nyq else 0,
            format_func=lambda o: rotulos_esc_nyq.get(o, o),
            key=estado.key("nyq_esc"),
        )
        _, _, modo_esc_nyq, _ = _derivar_nyquist()
        opts["nyq_min"] = float(
            ny11.number_input(
                _tr("minimo_label"),
                value=float(opts["nyq_min"]),
                step=10.0,
                format="%.2f",
                disabled=(modo_esc_nyq != "manual"),
                key=estado.key("nyq_min"),
            )
        )
        opts["nyq_max"] = float(
            ny12.number_input(
                _tr("maximo_label"),
                value=float(opts["nyq_max"]),
                min_value=0.0001,
                step=50.0,
                format="%.2f",
                disabled=(modo_esc_nyq != "manual"),
                key=estado.key("nyq_max"),
            )
        )
        opts["nyq_anot"] = st.text_input(
            _tr("nyq_anot_label"),
            value=str(opts["nyq_anot"]),
            placeholder=_tr("nyq_anot_placeholder"),
            key=estado.key("nyq_anot"),
        )
        estado.set("opts_subabas", opts)

        fig_n = executar_com_aviso_ui(_fig_nyq, contexto=_tr("ctx_fig_nyquist"), fallback=None)
        if fig_n is not None:
            try:
                st.pyplot(fig_n)
                botao_download_figura(fig_n, str(opts["nyq_tit"]).strip() or "Nyquist_Solartron", cfg_efetivo, estado.key("fig_nyq"))
            finally:
                plt.close(fig_n)

    elif subaba_ativa == _SUBABAS_IMPSOL[2]:
        opcoes_modo_bode = [
            "Z' (cheio) e -Z'' (vazado) — Padrão Lab",
            "|Z| (cheio) e Fase (vazado)",
        ]
        rotulos_modo_bode = {
            opcoes_modo_bode[0]: _tr("bode_modo_re_im"),
            opcoes_modo_bode[1]: _tr("bode_modo_mod_fase"),
        }
        opcoes_fase_bode = ["-θ (capacitivo positivo)", "θ (sinal bruto)"]
        rotulos_fase_bode = {
            opcoes_fase_bode[0]: _tr("bode_fase_inv"),
            opcoes_fase_bode[1]: _tr("bode_fase_bruta"),
        }
        opcoes_unid_bode = ["Automática", "Ω", "kΩ", "MΩ"]
        opcoes_leg_bode = ["center left", "upper right", "upper left", "center right", "lower left", "lower right", "best"]
        opcoes_logy_bode = ["Automática (log em |Z|, linear em Z')", "Logarítmica", "Linear"]
        rotulos_logy_bode = {
            opcoes_logy_bode[0]: _tr("bode_logy_auto"),
            opcoes_logy_bode[1]: _tr("bode_logy_log"),
            opcoes_logy_bode[2]: _tr("bode_logy_lin"),
        }
        opcoes_esc_bode = ["Igualada Automática (Z' e -Z'')", "Automática Independente", "Manual"]
        rotulos_esc_bode = {
            opcoes_esc_bode[0]: _tr("bode_esc_igualada"),
            opcoes_esc_bode[1]: _tr("esc_auto_indep"),
            opcoes_esc_bode[2]: _tr("esc_manual"),
        }

        bd1, bd2, bd3, bd4 = st.columns([1.4, 1.0, 0.8, 0.9])
        opts["bode_modo_lbl"] = bd1.selectbox(
            _tr("bode_modo_label"),
            opcoes_modo_bode,
            index=opcoes_modo_bode.index(opts["bode_modo_lbl"]) if opts["bode_modo_lbl"] in opcoes_modo_bode else 0,
            format_func=lambda o: rotulos_modo_bode.get(o, o),
            key=estado.key("bode_modo"),
        )
        modo_bode_ui = "re_im" if str(opts["bode_modo_lbl"]).startswith("Z'") else "modulo_fase"
        opts["bode_fase_lbl"] = bd2.selectbox(
            _tr("bode_fase_label"),
            opcoes_fase_bode,
            index=opcoes_fase_bode.index(opts["bode_fase_lbl"]) if opts["bode_fase_lbl"] in opcoes_fase_bode else 0,
            format_func=lambda o: rotulos_fase_bode.get(o, o),
            disabled=(modo_bode_ui == "re_im"),
            key=estado.key("bode_fase"),
        )
        opts["bode_unid_lbl"] = bd3.selectbox(
            _tr("unid_z_label"),
            opcoes_unid_bode,
            index=opcoes_unid_bode.index(opts["bode_unid_lbl"]) if opts["bode_unid_lbl"] in opcoes_unid_bode else 0,
            format_func=lambda u: _tr("opcao_automatica") if u == "Automática" else u,
            key=estado.key("bode_unid"),
        )
        opts["bode_leg"] = bd4.selectbox(
            _tr("pos_legenda_label"),
            opcoes_leg_bode,
            index=opcoes_leg_bode.index(opts["bode_leg"]) if opts["bode_leg"] in opcoes_leg_bode else 0,
            key=estado.key("bode_leg"),
        )

        bd5, bd6, bd7, bd8 = st.columns([1.4, 1.1, 0.8, 0.8])
        opts["bode_tit"] = bd5.text_input(_tr("bode_tit_label"), value=str(opts["bode_tit"]), key=estado.key("bode_tit"))
        opts["bode_logy_lbl"] = bd6.selectbox(
            _tr("bode_logy_label"),
            opcoes_logy_bode,
            index=opcoes_logy_bode.index(opts["bode_logy_lbl"]) if opts["bode_logy_lbl"] in opcoes_logy_bode else 0,
            format_func=lambda o: rotulos_logy_bode.get(o, o),
            key=estado.key("bode_logy"),
        )
        opts["bode_pot"] = bool(bd7.checkbox(_tr("chk_freq_pot10"), value=bool(opts["bode_pot"]), key=estado.key("bode_pot")))
        opts["bode_ind"] = bool(bd8.checkbox(_tr("chk_bode_indutiva"), value=bool(opts["bode_ind"]), key=estado.key("bode_ind")))

        bd9, bd10, bd11, bd12 = st.columns([1.4, 0.8, 0.8, 1.0])
        opts["bode_esc_lbl"] = bd9.selectbox(
            _tr("bode_esc_label"),
            opcoes_esc_bode,
            index=opcoes_esc_bode.index(opts["bode_esc_lbl"]) if opts["bode_esc_lbl"] in opcoes_esc_bode else 0,
            format_func=lambda o: rotulos_esc_bode.get(o, o),
            key=estado.key("bode_esc"),
        )
        _, _, _, _, modo_esc_bode = _derivar_bode()
        opts["bode_min"] = float(
            bd10.number_input(
                _tr("bode_min_label"),
                value=float(opts["bode_min"]),
                step=10.0,
                format="%.2f",
                disabled=(modo_esc_bode != "manual"),
                key=estado.key("bode_min"),
            )
        )
        opts["bode_max"] = float(
            bd11.number_input(
                _tr("bode_max_label"),
                value=float(opts["bode_max"]),
                min_value=0.0001,
                step=50.0,
                format="%.2f",
                disabled=(modo_esc_bode != "manual"),
                key=estado.key("bode_max"),
            )
        )
        opts["bode_duv"] = bool(bd12.checkbox(_tr("chk_bode_duvidosos"), value=bool(opts["bode_duv"]), key=estado.key("bode_duv")))
        estado.set("opts_subabas", opts)

        fig_b = executar_com_aviso_ui(_fig_bode, contexto=_tr("ctx_fig_bode"), fallback=None)
        if fig_b is not None:
            try:
                st.pyplot(fig_b)
                botao_download_figura(fig_b, str(opts["bode_tit"]).strip() or "Bode_Solartron", cfg_efetivo, estado.key("fig_bode"))
            finally:
                plt.close(fig_b)

    elif subaba_ativa == _SUBABAS_IMPSOL[3]:
        cp1, cp2, cp3 = st.columns([1.5, 1.3, 0.9])
        opcoes_cap = {
            "absoluta": _tr("cap_modo_absoluta"),
            "c_real": _tr("cap_modo_c_real"),
            "c_imag": _tr("cap_modo_c_imag"),
            "tan_delta": _tr("cap_modo_tan_delta"),
            "especifica": _tr("cap_modo_especifica"),
            "dieletrica": _tr("cap_modo_dieletrica"),
            "eps_real": _tr("cap_modo_eps_real"),
        }
        chaves_cap = list(opcoes_cap.keys())
        opcoes_leg_cap = ["best", "upper right", "upper left", "lower right", "lower left", "center left", "center right"]
        opts["cap_modo"] = cp1.selectbox(
            _tr("cap_modo_label"),
            options=chaves_cap,
            index=chaves_cap.index(opts["cap_modo"]) if opts["cap_modo"] in chaves_cap else 0,
            format_func=lambda k: opcoes_cap[k],
            key=estado.key("cap_modo"),
        )
        opts["cap_tit"] = cp2.text_input(
            _tr("cap_tit_label"),
            value=str(opts["cap_tit"]),
            key=estado.key("cap_tit"),
        )
        opts["cap_leg"] = cp3.selectbox(
            _tr("pos_legenda_label"),
            opcoes_leg_cap,
            index=opcoes_leg_cap.index(opts["cap_leg"]) if opts["cap_leg"] in opcoes_leg_cap else 0,
            key=estado.key("cap_leg"),
        )

        cp4, cp5, cp6 = st.columns(3)
        opts["cap_logx"] = bool(cp4.checkbox(_tr("chk_logx_freq"), value=bool(opts["cap_logx"]), key=estado.key("cap_logx")))
        opts["cap_logy"] = bool(cp5.checkbox(_tr("chk_logy"), value=bool(opts["cap_logy"]), key=estado.key("cap_logy")))
        opts["cap_pot"] = bool(
            cp6.checkbox(_tr("chk_freq_pot10"), value=bool(opts["cap_pot"]), disabled=not opts["cap_logx"], key=estado.key("cap_pot"))
        )
        estado.set("opts_subabas", opts)

        cap_disponivel = True
        if opts["cap_modo"] == "especifica" and not geometria.tem_area:
            cap_disponivel = False
            st.info(_tr("info_cap_sem_area"))
        elif opts["cap_modo"] in ("dieletrica", "eps_real") and not geometria.permite_dieletrico:
            cap_disponivel = False
            st.info(_tr("info_cap_sem_diel"))
        elif not geometria.tem_area or not geometria.permite_dieletrico:
            st.caption(_tr("caption_dica_geometria"))

        if cap_disponivel:
            fig_c = executar_com_aviso_ui(_fig_cap, contexto=_tr("ctx_fig_cap"), fallback=None)
            if fig_c is not None:
                try:
                    st.pyplot(fig_c)
                    botao_download_figura(fig_c, str(opts["cap_tit"]).strip() or "Capacitancia_Solartron", cfg_efetivo, estado.key("fig_cap"))
                finally:
                    plt.close(fig_c)

    else:
        ad1, ad2, ad3 = st.columns([1.5, 1.3, 0.9])
        opcoes_adm = {
            "admitancia": _tr("adm_modo_admitancia"),
            "condutancia": _tr("adm_modo_condutancia"),
            "susceptancia": _tr("adm_modo_susceptancia"),
            "sigma_ac": _tr("adm_modo_sigma_ac"),
        }
        chaves_adm = list(opcoes_adm.keys())
        opcoes_leg_adm = ["best", "upper left", "upper right", "lower left", "lower right", "center left", "center right"]
        opts["adm_modo"] = ad1.selectbox(
            _tr("adm_modo_label"),
            options=chaves_adm,
            index=chaves_adm.index(opts["adm_modo"]) if opts["adm_modo"] in chaves_adm else 0,
            format_func=lambda k: opcoes_adm[k],
            key=estado.key("adm_modo"),
        )
        opts["adm_tit"] = ad2.text_input(
            _tr("adm_tit_label"),
            value=str(opts["adm_tit"]),
            key=estado.key("adm_tit"),
        )
        opts["adm_leg"] = ad3.selectbox(
            _tr("pos_legenda_label"),
            opcoes_leg_adm,
            index=opcoes_leg_adm.index(opts["adm_leg"]) if opts["adm_leg"] in opcoes_leg_adm else 0,
            key=estado.key("adm_leg"),
        )

        ad4, ad5, ad6 = st.columns(3)
        opts["adm_logx"] = bool(ad4.checkbox(_tr("chk_logx_freq"), value=bool(opts["adm_logx"]), key=estado.key("adm_logx")))
        opts["adm_logy"] = bool(ad5.checkbox(_tr("chk_logy"), value=bool(opts["adm_logy"]), key=estado.key("adm_logy")))
        opts["adm_pot"] = bool(
            ad6.checkbox(_tr("chk_freq_pot10"), value=bool(opts["adm_pot"]), disabled=not opts["adm_logx"], key=estado.key("adm_pot"))
        )
        estado.set("opts_subabas", opts)

        adm_disponivel = not (opts["adm_modo"] == "sigma_ac" and not geometria.permite_dieletrico)
        if not adm_disponivel:
            st.info(_tr("info_adm_sem_diel"))

        if adm_disponivel:
            fig_a = executar_com_aviso_ui(_fig_adm, contexto=_tr("ctx_fig_adm"), fallback=None)
            if fig_a is not None:
                try:
                    st.pyplot(fig_a)
                    botao_download_figura(fig_a, str(opts["adm_tit"]).strip() or "Admitancia_Solartron", cfg_efetivo, estado.key("fig_adm"))
                finally:
                    plt.close(fig_a)

        df_adm_resumo = resumo_admitancia_impedancia(espectros_proc, incluir_sigma=geometria.permite_dieletrico)
        if not df_adm_resumo.empty:
            st.markdown(f"#### {_tr('titulo_resumo_adm')}")
            adm0 = df_adm_resumo.iloc[0]
            cards_adm: List[Tuple[str, Any]] = [
                (_tr("metrica_g_bf"), _fmt_metrica_unid(adm0["G_BF_S"], "S", usar_virgula)),
                (_tr("metrica_g_af"), _fmt_metrica_unid(adm0["G_AF_S"], "S", usar_virgula)),
                (_tr("metrica_b_af"), _fmt_metrica_unid(adm0["B_abs_AF_S"], "S", usar_virgula)),
            ]
            if geometria.permite_dieletrico and "sigma_ac_BF_S_m" in df_adm_resumo.columns:
                cards_adm.append(
                    (_tr("metrica_sigma_bf"), _fmt_metrica_unid(adm0["sigma_ac_BF_S_m"], "S/m", usar_virgula))
                )
            linha_metricas(cards_adm, usar_virgula=usar_virgula)
            rotulos_cols_adm = _rotulos_colunas_adm_ui()
            st.dataframe(
                formatar_tabela_resumo_impedancia(df_adm_resumo, usar_virgula),
                use_container_width=True,
                hide_index=True,
                column_config={c: rotulos_cols_adm[c] for c in df_adm_resumo.columns if c in rotulos_cols_adm},
            )
            botao_download_csv(
                df_adm_resumo,
                "Resumo_Admitancia_Solartron",
                cfg_efetivo,
                estado.key("csv_adm"),
                label=_tr("btn_dl_adm"),
            )

    # Exportação consolidada `.zip` em memória
    st.divider()
    assinatura = _assinatura_pacote_zip_impedancia(
        espectros_proc,
        faixa_log_efetiva=faixa_log_efetiva,
        area_cm2=area_cm2,
        espessura_nm=espessura_nm,
        excluir_duv=excluir_duv,
        f_refs=(f_ref_bf, f_ref_mf, f_ref_af),
        flag_zim=flag_zim,
        opcoes_parser=entrada.opcoes,
        opts=opts,
        cfg_efetivo=cfg_efetivo,
        idioma=str(st.session_state.get("idioma", DEFAULT_LOCALE)),
    )

    def _construir_zip() -> bytes:
        modo_cap_zip = str(opts["cap_modo"]) if cap_disponivel else "absoluta"
        modo_adm_zip = str(opts["adm_modo"]) if adm_disponivel else "admitancia"
        df_comp_zip: Optional[pd.DataFrame] = None
        if len(linhas_resumo) >= 2:
            rotulos_disp_zip = [p["label"] for p in espectros_proc]
            idx_ref_zip = (
                rotulos_disp_zip.index(opts["ref_comp_lbl"])
                if opts["ref_comp_lbl"] in rotulos_disp_zip
                else 0
            )
            df_comp_bruto = comparar_espectros_impedancia(linhas_resumo, indice_referencia=idx_ref_zip)
            col_ord_zip = opts["comp_ord"] if opts["comp_ord"] in df_comp_bruto.columns else None
            df_comp_zip = filtrar_e_ordenar_resumo_impedancia(
                df_comp_bruto,
                grupos_ativos=None,
                ordenar_por=col_ord_zip,
                ascendente=bool(opts["comp_asc"]),
            )
        df_adm_zip = resumo_admitancia_impedancia(espectros_proc, incluir_sigma=geometria.permite_dieletrico)

        figuras_zip: Dict[str, Figure] = {}
        try:
            figuras_zip["figuras/nyquist"] = _fig_nyq()
            figuras_zip["figuras/bode"] = _fig_bode()
            figuras_zip["figuras/capacitancia"] = _fig_cap(modo_cap_zip)
            figuras_zip["figuras/admitancia"] = _fig_adm(modo_adm_zip)
        except Exception:
            for fig_aberta in figuras_zip.values():
                plt.close(fig_aberta)
            raise
        return construir_pacote_zip_impedancia(
            cfg_efetivo,
            df_resumo=df_resumo_num,
            df_comparacao=df_comp_zip,
            espectros_proc=espectros_proc,
            figuras=figuras_zip,
            df_admitancia=df_adm_zip,
            metadados={
                "modulo": TITLE,
                "espectros": [p["label"] for p in espectros_proc],
                "area_cm2": area_cm2,
                "espessura_nm": espessura_nm,
                "freq_refs_Hz": [f_ref_bf, f_ref_mf, f_ref_af],
            },
            avisos=avisos_gerais,
        )

    render_botao_exportacao_zip(
        estado,
        cfg_efetivo,
        _construir_zip,
        assinatura=assinatura,
        nome_arquivo=f"Pacote_Impedancia_{nome_seguro_arquivo(espectros_proc[0]['label'])}.zip",
        label_gerar=_tr("btn_gerar_zip"),
        label_baixar=_tr("btn_dl_zip"),
    )


def render(cfg_plot: dict) -> None:
    """Ponto de entrada obrigatório para o carregador modular do `app.py`."""
    with sessao_resultados(TEC_IMPEDANCIA, ORIGEM_REGISTRO, cfg_plot, "impsol_reg") as coletor:
        _render_corpo(cfg_plot, coletor)
