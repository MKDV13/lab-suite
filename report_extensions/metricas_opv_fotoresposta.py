# -*- coding: utf-8 -*-
"""
report_extensions/metricas_opv_fotoresposta.py
Extensão modular do Relatório Consolidado para cálculo de métricas derivadas e
cruzadas entre OPV (I×V Modo 2) e Fotoresposta (I×t Modo 2).

Arquitetura em duas camadas (`AGENTS.md`):
  - Camada 1: funções puras (zero chamadas `st.*`), testáveis via `pytest`.
  - Camada 2: `render_extensao(contexto, cfg_plot)` sem `st.sidebar` e sem `st.rerun()`,
    com chaves de widget isoladas por `ext_opv_foto_`.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from core.plotting import botao_download_csv, fmt_num

TITLE = "Métricas Derivadas e Cruzadas — OPV (I×V) & Fotoresposta (I×t)"
DESCRIPTION = (
    "Calcula indicadores derivados de OPV (J_sc × V_oc, R_s/R_sh, frações MPP e perda por FF) "
    "e Fotoresposta (contrastes |ΔI|/|I_ON| e |ΔI|/|I_OFF|, log10 ON/OFF e índices de retenção), "
    "além do cruzamento por amostra quando ambas as técnicas estão presentes."
)
ORDER = 20

_TOL_DIV: float = 1e-12
_TOL_CORRENTE_A: float = 1e-12  # 1 pA: consistente com core/it_core.py

METRICAS_OPV: Tuple[str, ...] = (
    "J_sc",
    "V_oc",
    "J_max_pv",
    "V_max_pv",
    "P_max",
    "FF",
    "eta",
    "R_s_pv",
    "R_sh_pv",
)

METRICAS_FOTORESPOSTA: Tuple[str, ...] = (
    "foto_n_ciclos",
    "foto_i_escuro",
    "foto_i_luz",
    "foto_delta_i",
    "foto_ganho_pct",
    "foto_razao_on_off",
    "foto_retencao_pct",
    "foto_decaimento_pct",
    "foto_cov_delta_i_pct",
    "foto_deriva_pct_min",
    "foto_var_acumulada_pct",
)

_RE_UNIDADE_FINAL = re.compile(r"\s*\([^()]*\)\s*$")


# ==============================================================================
# CAMADA 1 PURA (zero chamadas `st.*`)
# ==============================================================================
def extrair_tecnica_metrica(nome_coluna: str) -> Tuple[str, str]:
    """Extrai `(tecnica, metrica_base)` de um cabeçalho do `df_consolidado`."""
    texto = str(nome_coluna or "").strip()
    if " · " in texto:
        tecnica, restante = texto.split(" · ", 1)
        tecnica = tecnica.strip()
        restante = restante.strip()
    else:
        tecnica, restante = "", texto

    metrica_base = _RE_UNIDADE_FINAL.sub("", restante).strip()
    return tecnica, metrica_base


def _encontrar_coluna_metrica(
    info_colunas: Sequence[Tuple[str, str, str]],
    nome_metrica: str,
    tecnica_preferida: str,
) -> Optional[str]:
    """Localiza coluna exata sem colisão de substring, priorizando técnica esperada e case exato."""
    alvo_low = nome_metrica.lower()
    candidatos_exatos = [
        (col, tec) for col, tec, base in info_colunas if base == nome_metrica
    ]
    if candidatos_exatos:
        for col, tec in candidatos_exatos:
            if tec == tecnica_preferida:
                return col
        for col, tec in candidatos_exatos:
            if not tec:
                return col
        return candidatos_exatos[0][0]

    candidatos_ci = [
        (col, tec) for col, tec, base in info_colunas if base.lower() == alvo_low
    ]
    if candidatos_ci:
        for col, tec in candidatos_ci:
            if tec.lower() == tecnica_preferida.lower():
                return col
        for col, tec in candidatos_ci:
            if not tec:
                return col
        return candidatos_ci[0][0]

    return None


def mapear_colunas_opv_fotoresposta(
    df_consolidado: Optional[pd.DataFrame],
) -> Dict[str, Optional[str]]:
    """Mapeia métricas reais de OPV (`I×V`) e Fotoresposta (`I×t`) no `df_consolidado`."""
    chaves = METRICAS_OPV + METRICAS_FOTORESPOSTA
    mapa: Dict[str, Optional[str]] = {k: None for k in chaves}
    if df_consolidado is None or len(df_consolidado.columns) == 0:
        return mapa

    info_colunas: List[Tuple[str, str, str]] = []
    for col in df_consolidado.columns:
        nome_col = str(col)
        if nome_col == "Amostra":
            continue
        tec, base = extrair_tecnica_metrica(nome_col)
        info_colunas.append((nome_col, tec, base))

    for met in METRICAS_OPV:
        mapa[met] = _encontrar_coluna_metrica(info_colunas, met, "I×V")
    for met in METRICAS_FOTORESPOSTA:
        mapa[met] = _encontrar_coluna_metrica(info_colunas, met, "I×t")
    return mapa


def _para_float_finito(valor: Any) -> float:
    """Converte escalar numérico finito para `float`, rejeitando `bool`, strings inválidas e não-finitos."""
    if valor is None or isinstance(valor, (bool, np.bool_)):
        return float("nan")
    if isinstance(valor, (int, float, np.integer, np.floating)):
        fval = float(valor)
        return fval if math.isfinite(fval) else float("nan")
    if isinstance(valor, str):
        txt = valor.strip().replace(",", ".")
        if not txt:
            return float("nan")
        try:
            fval = float(txt)
            return fval if math.isfinite(fval) else float("nan")
        except ValueError:
            return float("nan")
    return float("nan")


def _serie_numerica_estrita(serie: pd.Series) -> pd.Series:
    """Converte série pandas para `float64` rejeitando booleanos e não-finitos."""
    valores = [_para_float_finito(v) for v in serie.tolist()]
    return pd.Series(valores, index=serie.index, dtype=float)


def razao_segura(
    numerador: pd.Series,
    denominador: pd.Series,
    *,
    tol_den: float = _TOL_DIV,
    exigir_den_positivo: bool = False,
    exigir_num_nao_negativo: bool = False,
    valor_abs_num: bool = False,
    valor_abs_den: bool = False,
) -> pd.Series:
    """Calcula `numerador / denominador` com proteção contra NaN, zero e ruído residual."""
    num = _serie_numerica_estrita(numerador)
    den = _serie_numerica_estrita(denominador)
    if valor_abs_num:
        num = num.abs()
    if valor_abs_den:
        den = den.abs()

    valido = num.notna() & den.notna()
    if exigir_den_positivo:
        valido &= den > float(tol_den)
    else:
        valido &= den.abs() > float(tol_den)
    if exigir_num_nao_negativo:
        valido &= num >= 0.0

    out = pd.Series(np.nan, index=num.index, dtype=float)
    out[valido] = num[valido] / den[valido]
    return out


def produto_seguro(
    a: pd.Series,
    b: pd.Series,
    *,
    exigir_a_positivo: bool = False,
    exigir_b_positivo: bool = False,
    exigir_nao_negativos: bool = False,
    tol: float = _TOL_DIV,
) -> pd.Series:
    """Calcula `a * b` apenas onde ambos os operandos são finitos e válidos."""
    sa = _serie_numerica_estrita(a)
    sb = _serie_numerica_estrita(b)
    valido = sa.notna() & sb.notna()
    if exigir_a_positivo:
        valido &= sa > float(tol)
    elif exigir_nao_negativos:
        valido &= sa >= 0.0
    if exigir_b_positivo:
        valido &= sb > float(tol)
    elif exigir_nao_negativos:
        valido &= sb >= 0.0

    out = pd.Series(np.nan, index=sa.index, dtype=float)
    out[valido] = sa[valido] * sb[valido]
    return out


def log10_seguro(serie: pd.Series, *, tol: float = _TOL_DIV) -> pd.Series:
    """Calcula `log10(x)` apenas onde `x` é finito e estritamente maior que `tol`."""
    s = _serie_numerica_estrita(serie)
    valido = s.notna() & (s > float(tol))
    out = pd.Series(np.nan, index=s.index, dtype=float)
    if bool(valido.any()):
        out[valido] = np.log10(s[valido].to_numpy(dtype=float))
    return out


def extrair_areas_opv_registros(registros: Optional[Sequence[Any]]) -> Dict[str, float]:
    """Extrai `area_cm2` válida dos metadados dos registros de `I×V` / OPV por amostra."""
    areas: Dict[str, float] = {}
    for rec in registros or ():
        if isinstance(rec, Mapping):
            amostra = str(rec.get("amostra") or "").strip()
            tecnica = str(rec.get("tecnica") or "").strip()
            meta = rec.get("meta")
        else:
            amostra = str(getattr(rec, "amostra", "") or "").strip()
            tecnica = str(getattr(rec, "tecnica", "") or "").strip()
            meta = getattr(rec, "meta", None)

        if not amostra or not isinstance(meta, Mapping):
            continue
        eh_opv = tecnica == "I×V" or str(meta.get("modo", "")).strip().lower() == "opv"
        if not eh_opv:
            continue
        area_val = _para_float_finito(meta.get("area_cm2"))
        if math.isfinite(area_val) and area_val > _TOL_DIV:
            areas[amostra] = float(area_val)
    return areas


def _extrair_serie_mapeada(
    df: pd.DataFrame,
    mapa: Mapping[str, Optional[str]],
    chave: str,
) -> Optional[pd.Series]:
    col = mapa.get(chave)
    if col is None or col not in df.columns:
        return None
    return _serie_numerica_estrita(df[col])


def calcular_metricas_opv_fotoresposta(
    df_consolidado: Optional[pd.DataFrame],
    *,
    registros: Optional[Sequence[Any]] = None,
    apenas_cruzadas: bool = False,
) -> Dict[str, Any]:
    """
    Calcula métricas derivadas de OPV (`I×V` Modo 2) e Fotoresposta (`I×t` Modo 2),
    além de cruzamentos por amostra quando ambas as técnicas estão presentes.
    """
    if df_consolidado is None or df_consolidado.empty:
        return {
            "df_resultado": pd.DataFrame(columns=["Amostra", "Cobertura"]),
            "mapa_colunas": mapear_colunas_opv_fotoresposta(df_consolidado),
            "n_amostras": 0,
            "n_opv": 0,
            "n_foto": 0,
            "n_cruzadas": 0,
            "tem_opv": False,
            "tem_foto": False,
            "avisos": [],
        }

    mapa = mapear_colunas_opv_fotoresposta(df_consolidado)
    amostras = (
        df_consolidado["Amostra"].astype(str)
        if "Amostra" in df_consolidado.columns
        else pd.Series([str(idx) for idx in df_consolidado.index], index=df_consolidado.index)
    )

    series_opv: Dict[str, pd.Series] = {}
    for met in METRICAS_OPV:
        s = _extrair_serie_mapeada(df_consolidado, mapa, met)
        if s is not None:
            series_opv[met] = s

    series_foto: Dict[str, pd.Series] = {}
    for met in METRICAS_FOTORESPOSTA:
        s = _extrair_serie_mapeada(df_consolidado, mapa, met)
        if s is not None:
            series_foto[met] = s

    tem_opv = any(bool(s.notna().any()) for s in series_opv.values())
    tem_foto = any(bool(s.notna().any()) for s in series_foto.values())

    mask_opv_row = pd.Series(False, index=df_consolidado.index, dtype=bool)
    for s in series_opv.values():
        mask_opv_row |= s.notna()

    mask_foto_row = pd.Series(False, index=df_consolidado.index, dtype=bool)
    for s in series_foto.values():
        mask_foto_row |= s.notna()

    cobertura_vals: List[str] = []
    for has_o, has_f in zip(mask_opv_row.tolist(), mask_foto_row.tolist()):
        if has_o and has_f:
            cobertura_vals.append("OPV + Fotoresposta")
        elif has_o:
            cobertura_vals.append("Apenas OPV")
        elif has_f:
            cobertura_vals.append("Apenas Fotoresposta")
        else:
            cobertura_vals.append("Sem dados OPV/Foto")

    n_amostras = int(len(df_consolidado))
    n_opv = int(mask_opv_row.sum())
    n_foto = int(mask_foto_row.sum())
    n_cruzadas = int((mask_opv_row & mask_foto_row).sum())

    dados_out: Dict[str, Any] = {
        "Amostra": amostras,
        "Cobertura": pd.Series(cobertura_vals, index=df_consolidado.index, dtype=object),
    }

    # --- Bloco OPV ---
    j_sc = series_opv.get("J_sc")
    v_oc = series_opv.get("V_oc")
    j_max_pv = series_opv.get("J_max_pv")
    v_max_pv = series_opv.get("V_max_pv")
    p_max = series_opv.get("P_max")
    ff_pct = series_opv.get("FF")
    eta_pct = series_opv.get("eta")
    r_s = series_opv.get("R_s_pv")
    r_sh = series_opv.get("R_sh_pv")

    if j_sc is not None:
        dados_out["OPV · J_sc (mA/cm²)"] = j_sc
    if v_oc is not None:
        dados_out["OPV · V_oc (V)"] = v_oc
    if ff_pct is not None:
        dados_out["OPV · FF (%)"] = ff_pct
    if eta_pct is not None:
        dados_out["OPV · η (%)"] = eta_pct
    if p_max is not None:
        dados_out["OPV · P_máx (mW/cm²)"] = p_max
    if r_s is not None:
        dados_out["OPV · R_s (Ω·cm²)"] = r_s
    if r_sh is not None:
        dados_out["OPV · R_sh (Ω·cm²)"] = r_sh

    p_ideal: Optional[pd.Series] = None
    if j_sc is not None and v_oc is not None:
        p_ideal = produto_seguro(j_sc, v_oc, exigir_a_positivo=True, exigir_b_positivo=True)
        dados_out["OPV · J_sc × V_oc (mW/cm²)"] = p_ideal
        if p_max is not None:
            perda_ff = pd.Series(np.nan, index=df_consolidado.index, dtype=float)
            val_perda = p_ideal.notna() & p_max.notna() & (p_max >= 0.0)
            perda_ff[val_perda] = p_ideal[val_perda] - p_max[val_perda]
            dados_out["OPV · Perda por FF (mW/cm²)"] = perda_ff

    if r_s is not None and r_sh is not None:
        dados_out["OPV · Razão R_s / R_sh"] = razao_segura(
            r_s,
            r_sh,
            tol_den=_TOL_DIV,
            exigir_den_positivo=True,
            exigir_num_nao_negativo=True,
        )
        dados_out["OPV · Razão R_sh / R_s"] = razao_segura(
            r_sh,
            r_s,
            tol_den=_TOL_DIV,
            exigir_den_positivo=True,
            exigir_num_nao_negativo=True,
        )

    if v_max_pv is not None and v_oc is not None:
        dados_out["OPV · V_mpp / V_oc"] = razao_segura(
            v_max_pv,
            v_oc,
            tol_den=_TOL_DIV,
            exigir_den_positivo=True,
            exigir_num_nao_negativo=True,
        )

    if j_max_pv is not None and j_sc is not None:
        dados_out["OPV · J_mpp / J_sc"] = razao_segura(
            j_max_pv,
            j_sc,
            tol_den=_TOL_DIV,
            exigir_den_positivo=True,
            exigir_num_nao_negativo=True,
        )

    # --- Bloco Fotoresposta ---
    foto_n_ciclos = series_foto.get("foto_n_ciclos")
    foto_i_escuro = series_foto.get("foto_i_escuro")
    foto_i_luz = series_foto.get("foto_i_luz")
    foto_delta_i = series_foto.get("foto_delta_i")
    foto_ganho = series_foto.get("foto_ganho_pct")
    foto_razao = series_foto.get("foto_razao_on_off")
    foto_retencao = series_foto.get("foto_retencao_pct")
    foto_cov = series_foto.get("foto_cov_delta_i_pct")

    if foto_n_ciclos is not None:
        dados_out["Foto · Ciclos ON/OFF"] = foto_n_ciclos
    if foto_i_escuro is not None:
        dados_out["Foto · I_OFF (A)"] = foto_i_escuro
    if foto_i_luz is not None:
        dados_out["Foto · I_ON (A)"] = foto_i_luz
    if foto_delta_i is not None:
        dados_out["Foto · ΔI (A)"] = foto_delta_i
    if foto_ganho is not None:
        dados_out["Foto · Ganho (%)"] = foto_ganho
    if foto_razao is not None:
        dados_out["Foto · Razão I_ON/I_OFF"] = foto_razao
    if foto_retencao is not None:
        dados_out["Foto · Retenção (%)"] = foto_retencao
    if foto_cov is not None:
        dados_out["Foto · CoV ΔI (%)"] = foto_cov

    if foto_delta_i is not None and foto_i_luz is not None:
        dados_out["Foto · Contraste |ΔI|/|I_ON|"] = razao_segura(
            foto_delta_i,
            foto_i_luz,
            tol_den=_TOL_CORRENTE_A,
            valor_abs_num=True,
            valor_abs_den=True,
        )

    if foto_delta_i is not None and foto_i_escuro is not None:
        dados_out["Foto · Contraste |ΔI|/|I_OFF|"] = razao_segura(
            foto_delta_i,
            foto_i_escuro,
            tol_den=_TOL_CORRENTE_A,
            valor_abs_num=True,
            valor_abs_den=True,
        )

    log_razao: Optional[pd.Series] = None
    if foto_razao is not None:
        log_razao = log10_seguro(foto_razao, tol=_TOL_DIV)
        dados_out["Foto · log₁₀(I_ON/I_OFF)"] = log_razao

    if foto_razao is not None and foto_retencao is not None:
        dados_out["Foto · Índice Foto-Estabilidade"] = produto_seguro(
            foto_razao,
            foto_retencao / 100.0,
            exigir_a_positivo=True,
            exigir_nao_negativos=True,
        )

    if foto_retencao is not None and foto_cov is not None:
        dados_out["Foto · Retenção / CoV ΔI"] = razao_segura(
            foto_retencao,
            foto_cov,
            tol_den=_TOL_DIV,
            exigir_den_positivo=True,
            exigir_num_nao_negativo=True,
        )

    # --- Bloco Cruzado OPV × Fotoresposta ---
    areas_opv = extrair_areas_opv_registros(registros)
    if tem_opv and tem_foto:
        if foto_delta_i is not None and j_sc is not None:
            delta_i_ma = foto_delta_i.abs() * 1e3
            dados_out["Cruzado · |ΔI| / J_sc (cm² eq.)"] = razao_segura(
                delta_i_ma,
                j_sc,
                tol_den=_TOL_DIV,
                exigir_den_positivo=True,
            )

            area_ser = pd.Series(
                [areas_opv.get(am, float("nan")) for am in amostras.tolist()],
                index=df_consolidado.index,
                dtype=float,
            )
            if bool(area_ser.notna().any()):
                delta_j_foto = razao_segura(
                    delta_i_ma,
                    area_ser,
                    tol_den=_TOL_DIV,
                    exigir_den_positivo=True,
                )
                dados_out["Cruzado · ΔJ_foto / J_sc"] = razao_segura(
                    delta_j_foto,
                    j_sc,
                    tol_den=_TOL_DIV,
                    exigir_den_positivo=True,
                )

        if eta_pct is not None and foto_retencao is not None:
            dados_out["Cruzado · η Retida (%)"] = produto_seguro(
                eta_pct,
                foto_retencao / 100.0,
                exigir_nao_negativos=True,
            )

        if eta_pct is not None and log_razao is not None:
            ind_opv_foto = pd.Series(np.nan, index=df_consolidado.index, dtype=float)
            val_cruz = eta_pct.notna() & (eta_pct >= 0.0) & log_razao.notna()
            ind_opv_foto[val_cruz] = eta_pct[val_cruz] * log_razao[val_cruz]
            dados_out["Cruzado · η × log₁₀(I_ON/I_OFF)"] = ind_opv_foto

    df_resultado = pd.DataFrame(dados_out)
    if apenas_cruzadas:
        df_resultado = df_resultado[df_resultado["Cobertura"] == "OPV + Fotoresposta"].reset_index(
            drop=True
        )

    avisos: List[str] = []
    if tem_opv and not tem_foto:
        avisos.append(
            "Apenas métricas de OPV (I×V Modo 2) estão presentes no momento; "
            "registre curvas no modo Fotoresposta (I×t Modo 2) para habilitar o cruzamento."
        )
    elif tem_foto and not tem_opv:
        avisos.append(
            "Apenas métricas de Fotoresposta (I×t Modo 2) estão presentes no momento; "
            "registre curvas no modo OPV (I×V Modo 2) para habilitar o cruzamento."
        )
    elif tem_opv and tem_foto and n_cruzadas == 0:
        avisos.append(
            "OPV e Fotoresposta estão presentes, mas nenhuma amostra possui ambas as técnicas com o mesmo nome canônico."
        )

    return {
        "df_resultado": df_resultado,
        "mapa_colunas": mapa,
        "n_amostras": n_amostras,
        "n_opv": n_opv,
        "n_foto": n_foto,
        "n_cruzadas": n_cruzadas,
        "tem_opv": tem_opv,
        "tem_foto": tem_foto,
        "avisos": avisos,
    }


def _formatar_valor_exibicao(valor: Any, *, usar_virgula: bool, inteiro: bool = False) -> str:
    fval = _para_float_finito(valor)
    if not math.isfinite(fval):
        return "—"
    if inteiro:
        return str(int(round(fval)))
    if fval != 0.0 and (abs(fval) < 1e-3 or abs(fval) >= 1e5):
        txt = f"{fval:.3e}"
        return txt.replace(".", ",") if usar_virgula else txt
    return fmt_num(float(fval), 3, usar_virgula)


def formatar_tabela_exibicao(df: pd.DataFrame, usar_virgula: bool) -> pd.DataFrame:
    """Formata tabela de saída para UI respeitando `usar_virgula` e tratando NaN com `—`."""
    df_fmt = df.copy()
    for col in df_fmt.columns:
        nome_col = str(col)
        if nome_col in ("Amostra", "Cobertura"):
            continue
        if pd.api.types.is_bool_dtype(df_fmt[col]):
            df_fmt[col] = df_fmt[col].map(lambda v: "Sim" if v else "Não")
        elif pd.api.types.is_numeric_dtype(df_fmt[col]):
            eh_ciclos = nome_col == "Foto · Ciclos ON/OFF"
            df_fmt[col] = df_fmt[col].map(
                lambda v, _int=eh_ciclos: _formatar_valor_exibicao(
                    v, usar_virgula=usar_virgula, inteiro=_int
                )
            )
    return df_fmt


# ==============================================================================
# CAMADA 2: INTERFACE DA EXTENSÃO (sem st.sidebar e sem st.rerun)
# ==============================================================================
def render_extensao(contexto: dict, cfg_plot: dict) -> None:
    """Renderiza a seção de métricas derivadas e cruzadas OPV × Fotoresposta."""
    df_cons = contexto.get("df_consolidado")
    if df_cons is None or df_cons.empty:
        st.info("Sem amostras registradas para calcular métricas derivadas de OPV e Fotoresposta.")
        return

    usar_virgula = bool(cfg_plot.get("usar_virgula", True))
    registros = contexto.get("registros")

    res_base = calcular_metricas_opv_fotoresposta(
        df_cons,
        registros=registros,
        apenas_cruzadas=False,
    )
    if not res_base["tem_opv"] and not res_base["tem_foto"]:
        st.info(
            "Nenhuma métrica de OPV (I×V Modo 2) ou Fotoresposta (I×t Modo 2) foi encontrada "
            "no relatório consolidado atual."
        )
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Amostras no Relatório", str(res_base["n_amostras"]))
    m2.metric("Com OPV (I×V)", str(res_base["n_opv"]))
    m3.metric("Com Fotoresposta (I×t)", str(res_base["n_foto"]))
    m4.metric("Cruzadas (OPV + Foto)", str(res_base["n_cruzadas"]))

    sem_cruzadas = res_base["n_cruzadas"] == 0
    if sem_cruzadas and st.session_state.get("ext_opv_foto_apenas_cruzadas", False):
        st.session_state["ext_opv_foto_apenas_cruzadas"] = False

    apenas_cruzadas = st.checkbox(
        "Mostrar apenas amostras com OPV e Fotoresposta (cruzamento completo)",
        value=False,
        disabled=sem_cruzadas,
        key="ext_opv_foto_apenas_cruzadas",
    )
    apenas_cruzadas_efetivo = bool(apenas_cruzadas) and not sem_cruzadas

    res_exib = (
        calcular_metricas_opv_fotoresposta(
            df_cons,
            registros=registros,
            apenas_cruzadas=True,
        )
        if apenas_cruzadas_efetivo
        else res_base
    )

    for aviso in res_exib["avisos"]:
        st.info(f"ℹ️ {aviso}")

    df_exib = res_exib["df_resultado"]
    if df_exib.empty:
        st.info("Nenhuma amostra atende ao filtro selecionado.")
        return

    st.dataframe(
        formatar_tabela_exibicao(df_exib, usar_virgula),
        use_container_width=True,
        hide_index=True,
    )
    botao_download_csv(
        df_exib,
        "Metricas_Derivadas_OPV_Fotoresposta",
        cfg_plot,
        "ext_opv_foto_csv",
        label="📥 Baixar Métricas OPV & Fotoresposta (.CSV)",
    )
