# -*- coding: utf-8 -*-
"""
addons/addon_uvvis.py
Módulo 5: Espectroscopia de Absorção UV-Vis e Tauc Plot (Cary 100 WinUV — P3HT & P3DT)
  - Leitura nativa de planilhas multi-amostra pareadas do Cary WinUV, matrizes e arquivos individuais
  - Extração automática de λ_máx, razão vibrônica A0-0 / A0-1 e Largura de Banda de Éxcitons Livres W
    (Modelo de Agregados-H Fracamente Acoplados de Spano para politiofenos regiorregulares)
  - Painel dedicado de Tauc Plot [(αhν)^(1/n) vs. hν] com ajuste automático ou manual da reta tangente
    (e opção de interseção com linha de base sub-gap de Makuła) para extrair o Bandgap Óptico Eg (eV)
"""

from __future__ import annotations

import hashlib
import io
import re
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from core import resultados as registro_central
from core.addon_utils import (
    executar_com_aviso_ui,
    exportar_resultados_zip,
    namespace_estado,
    render_botao_exportacao_zip,
    seletor_preset_ui,
)
from core.estilo import normalizar_cor_hex
from core.i18n import DEFAULT_LOCALE, t
from core.parsers import (
    OpcoesParser,
    ResultadoLeituraTabela,
    col_eh_transmitancia_uvvis,
    col_eh_wl_uvvis,
    converter_ordenada_uvvis,
    converter_serie_float,
    decodificar_bytes_seguro,
    escala_wl_uvvis_para_nm,
    extrair_cary_uvvis,
    ler_arquivo_cientifico,
    sanitizar_df_uvvis,
)
from core.plotting import (
    botao_download_csv,
    botao_download_figura,
    fmt_cientifico,
    fmt_num,
)
from core.presets_export import cor_da_paleta, estilo_serie_cfg, nome_seguro_arquivo
from core.ui import (
    ColetorResultados,
    cabecalho_secao,
    legenda_origin,
    ler_arquivos,
    limpar_estado_controle_series,
    msg_aviso,
    msg_sem_dados,
    nova_figura_origin,
    painel_entrada,
    render_controle_series,
    sessao_resultados,
)
from core.upload_store import (
    obter_bool_sessao,
    obter_indice_opcao_sessao,
    obter_numero_sessao,
    salvar_param_sessao,
)
from core.uvvis_core import (
    analisar_beer_lambert,
    calcular_derivada_espectral,
    detectar_saturacao_uvvis,
    inferir_valor_serie_uvvis,
    normalizar_espectro_uvvis,
    plotar_beer_lambert,
    plotar_derivada_uvvis,
)

TITLE = "Espectroscopia UV-Vis & Tauc"
ICON = "🌈"
ORDER = 50

HC_EV_NM = 1239.841984  # Constante h·c em eV·nm

# Registro central de resultados (core/resultados.py): a amostra usa o nome canônico imutável.
_ORIGEM_REGISTRO = "addon_uvvis"
_KEY_SERIES_UV = "uvvis"
_UNIDADES_UVVIS = {"lambda_max": "nm", "E_max": "eV", "W_Spano": "meV", "Eg": "eV", "lambda_onset": "nm"}


def _calcular_w_spano_mev(razao_00_01: float, ep_ev: float = 0.180) -> Tuple[float, str]:
    """
    Calcula a largura de banda de éxcitons livres W (em meV) pelo modelo de Spano
    (Clark, Silva, Friend, Spano, Phys. Rev. Lett. 98, 206406, 2007; fator de Huang-Rhys S = 1,0):
        A_0-0 / A_0-1 = [ (1 - 0,24 * W / Ep) / (1 + 0,073 * W / Ep) ]^2
    Retorna (W_meV, status_regime).
    """
    if not np.isfinite(razao_00_01) or razao_00_01 <= 0.0:
        return np.nan, "Sinal insuficiente"
    if razao_00_01 >= 1.0:
        return np.nan, "Regime J-dominante (A₀₋₀ ≥ A₀₋₁)"

    r_sqrt = float(np.sqrt(razao_00_01))
    w_ev = ep_ev * (1.0 - r_sqrt) / (0.24 + 0.073 * r_sqrt)
    return float(w_ev * 1000.0), "Agregado-H (Spano)"


def _encontrar_janela_linear_tauc(
    e_ev: np.ndarray,
    y_tauc: np.ndarray,
    e_min_busca: float,
    e_max_busca: float,
    largura_ev: float = 0.10,
) -> Tuple[float, float]:
    """
    Localiza automaticamente o segmento retilíneo mais íngreme (ponto de inflexão da borda de absorção)
    dentro de [e_min_busca, e_max_busca] maximizando inclinação positiva com alta linearidade (R²).
    """
    e_arr = np.asarray(e_ev, dtype=float)
    y_arr = np.asarray(y_tauc, dtype=float)
    mask_fin = np.isfinite(e_arr) & np.isfinite(y_arr)
    e_min_v = float(min(e_min_busca, e_max_busca))
    e_max_v = float(max(e_min_busca, e_max_busca))

    if not np.any(mask_fin):
        return e_min_v, e_max_v

    e_val = e_arr[mask_fin]
    y_val = y_arr[mask_fin]
    ord_e = np.argsort(e_val, kind="mergesort")
    e_val = e_val[ord_e]
    y_val = y_val[ord_e]

    mask_b = (e_val >= e_min_v) & (e_val <= e_max_v)
    eb = e_val[mask_b]
    yb = y_val[mask_b]
    if len(eb) < 6 or float(np.ptp(eb)) <= 1e-12:
        return e_min_v, e_max_v

    y_min_b = float(np.min(yb))
    y_amp = float(np.max(yb) - y_min_b)
    if not np.isfinite(y_amp) or y_amp <= 1e-15:
        return float(eb[0]), float(eb[-1])

    y_piso = y_min_b + 0.08 * y_amp
    y_teto = y_min_b + 0.90 * y_amp

    melhor_score = -1.0
    melhor_par = (float(eb[0]), float(eb[-1]))

    larg_ef = max(float(largura_ev), 1e-4)
    e_ini_cands = np.linspace(float(eb[0]), max(float(eb[0]), float(eb[-1]) - larg_ef), 45)
    for e_a in e_ini_cands:
        e_b = e_a + larg_ef
        m_seg = (eb >= e_a) & (eb <= e_b)
        if int(np.sum(m_seg)) < 5:
            continue
        es = eb[m_seg]
        ys = yb[m_seg]
        if np.unique(es).size < 3 or float(np.ptp(es)) <= 1e-12 or float(np.ptp(ys)) <= 1e-15:
            continue
        y_med = float(np.mean(ys))
        if not (y_piso <= y_med <= y_teto):
            continue

        slope, intercept = np.polyfit(es, ys, 1)
        if not np.isfinite(slope) or not np.isfinite(intercept) or slope <= 0.0:
            continue

        y_hat = slope * es + intercept
        ss_res = float(np.sum((ys - y_hat) ** 2))
        ss_tot = float(np.sum((ys - y_med) ** 2))
        if ss_tot <= 1e-15:
            continue
        r2 = 1.0 - (ss_res / ss_tot)

        # Priorizar alta linearidade (R² >= 0,985) combinada à máxima inclinação da borda fundamental
        penal_r2 = (r2 ** 8) if r2 > 0 else 0.0
        score = float(slope) * penal_r2
        if np.isfinite(score) and score > melhor_score:
            melhor_score = score
            melhor_par = (float(es[0]), float(es[-1]))

    return melhor_par


_OPCOES_NORM_UV = {
    "Nenhuma (Absorbância Bruta)": "nenhuma",
    "Pico Máximo (Abs / Abs_máx)": "pico",
    "Min–Max (0 a 1)": "minmax",
}


def _extrair_stem_arquivo(nome_arquivo: str) -> str:
    stem = re.sub(r"\.[^.]+$", "", str(nome_arquivo or "").strip())
    return stem or "Espectro"


_col_eh_wl = col_eh_wl_uvvis
_escala_wl_para_nm = escala_wl_uvvis_para_nm
_col_eh_transmitancia = col_eh_transmitancia_uvvis


def _col_eh_ignorar_uvvis(nome: str) -> bool:
    s = str(nome or "").strip().lower()
    tokens_ignorar = {
        "index",
        "idx",
        "id",
        "sample",
        "amostra",
        "status",
        "note",
        "nota",
        "obs",
        "flag",
        "time",
        "tempo",
        "point",
        "ponto",
        "row",
        "linha",
    }
    return s in tokens_ignorar or any(s.startswith(t + "_") or s.startswith(t + " ") for t in tokens_ignorar)


def _col_eh_absorbancia(nome: str) -> bool:
    s = str(nome or "").strip().lower()
    return bool(
        s in {"abs", "od", "a", "a.u.", "a.u"}
        or any(tok in s for tok in ["absorb", "abs(", "abs ", "densidade"])
        or bool(re.search(r"\bod\b", s))
    )


def preparar_espectro_uvvis(
    df: pd.DataFrame,
    *,
    wl_min: Optional[float] = None,
    wl_max: Optional[float] = None,
    subtrair_offset: bool = False,
) -> Tuple[pd.DataFrame, float]:
    """
    Ordena λ de forma crescente, preserva leituras negativas pequenas perto de zero,
    aplica subtração opcional de linha de base na cauda de maior λ e recorta a janela [wl_min, wl_max].
    """
    df_ord = sanitizar_df_uvvis(df)
    if df_ord.empty:
        return pd.DataFrame(columns=["wl", "abs", "abs_corr"]), 0.0

    wl_full = df_ord["wl"].to_numpy(dtype=float)
    y_full = df_ord["abs"].to_numpy(dtype=float)
    offset_val = 0.0
    if subtrair_offset and len(y_full) > 0:
        mask_tail = (wl_full >= 780.0) & (wl_full <= 880.0)
        if np.any(mask_tail):
            cand_off = float(np.median(y_full[mask_tail]))
        else:
            n_tail = max(3, len(y_full) // 20)
            cand_off = float(np.median(y_full[-n_tail:]))
        if np.isfinite(cand_off):
            offset_val = cand_off
            y_full = y_full - offset_val

    df_ord["abs_corr"] = y_full
    if (
        wl_min is not None
        and wl_max is not None
        and np.isfinite(float(wl_min))
        and np.isfinite(float(wl_max))
    ):
        w_lo, w_hi = min(float(wl_min), float(wl_max)), max(float(wl_min), float(wl_max))
        df_win = df_ord[(df_ord["wl"] >= w_lo) & (df_ord["wl"] <= w_hi)].reset_index(drop=True)
    else:
        df_win = df_ord
    return df_win, offset_val


def _extrair_espectros_tabela_nomeada(
    df_tab: pd.DataFrame,
    *,
    decimal: str,
    nome_arquivo: str,
) -> Optional[List[Dict[str, Any]]]:
    cols = [str(c) for c in df_tab.columns]
    if len(cols) < 2:
        return None
    wl_cols = [c for c in cols if _col_eh_wl(c)]
    if len(wl_cols) != 1:
        return None

    col_wl = wl_cols[0]
    s_wl = converter_serie_float(df_tab[col_wl], decimal=decimal) * _escala_wl_para_nm(col_wl)
    stem = _extrair_stem_arquivo(nome_arquivo)

    cand_cols = [c for c in cols if c != col_wl and not _col_eh_ignorar_uvvis(c)]
    # Priorizar colunas explicitamente rotuladas como absorbância ou transmitância quando presentes
    cand_rotuladas = [c for c in cand_cols if _col_eh_absorbancia(c) or _col_eh_transmitancia(c)]
    if cand_rotuladas:
        cand_cols = cand_rotuladas

    espectros: List[Dict[str, Any]] = []
    for col_y in cand_cols:
        s_y = converter_serie_float(df_tab[col_y], decimal=decimal)
        if int(np.sum(np.isfinite(s_y))) < 3:
            continue
        s_abs = converter_ordenada_uvvis(s_y, col_y)

        df_clean = sanitizar_df_uvvis(pd.DataFrame({"wl": s_wl, "abs": s_abs}))
        if len(df_clean) >= 3:
            rotulo = stem if len(cand_cols) == 1 else (
                f"{stem}_{col_y}" if col_y.startswith("Col_") else col_y
            )
            espectros.append({"nome": rotulo, "df": df_clean, "origem": nome_arquivo})

    return espectros if espectros else None


_RE_DEC_VIRGULA_UV = re.compile(r"^[+-]?(?:\d*,\d+(?:[eE][+-]?\d+)?|\d{1,3}(?:\.\d{3})+,\d+)$")
_RE_DEC_PONTO_UV = re.compile(r"^[+-]?(?:\d*\.\d+(?:[eE][+-]?\d+)?|\d{1,3}(?:,\d{3})+\.\d+)$")


def _inferir_decimal_tabela_uvvis(df_tab: pd.DataFrame) -> str:
    """Infere o separador decimal dominante ('.' ou ',') a partir das primeiras linhas."""
    n_virgs = 0
    n_pts = 0
    amostra = df_tab.head(30)
    for j in range(amostra.shape[1]):
        for val in amostra.iloc[:, j]:
            tok = str(val).strip()
            if not tok:
                continue
            if _RE_DEC_VIRGULA_UV.match(tok):
                n_virgs += 1
            elif _RE_DEC_PONTO_UV.match(tok):
                n_pts += 1
    return "," if n_virgs > n_pts else "."


def _tentar_tabela_uvvis_cabecalho_explicito(
    conteudo_bytes: bytes,
    *,
    nome_arquivo: str,
    opcoes: Optional[OpcoesParser],
) -> Optional[Tuple[List[Dict[str, Any]], ResultadoLeituraTabela]]:
    opts = opcoes or OpcoesParser()
    texto, enc_usado = decodificar_bytes_seguro(conteudo_bytes, opts.encoding)
    linhas = texto.splitlines()
    if opts.skip_extra > 0:
        linhas_proc = linhas[opts.skip_extra:]
        if not linhas_proc:
            return None
    else:
        linhas_proc = linhas

    seps = (opts.sep,) if (opts.sep and opts.sep != "auto") else (";", "\t", ",")
    nao_vazias = [(i, ln) for i, ln in enumerate(linhas_proc[:80]) if ln.strip()]

    for sep_cand in seps:
        for idx_h, linha_h in nao_vazias:
            if sep_cand == r"\s+":
                toks = [t.strip().strip('"').strip("'") for t in re.split(r"\s+", linha_h.strip()) if t.strip()]
            else:
                toks = [t.strip().strip('"').strip("'") for t in linha_h.split(sep_cand)]
            if len(toks) < 2:
                continue
            if sum(1 for t in toks if _col_eh_wl(t)) != 1:
                continue

            bloco = "\n".join(linhas_proc[idx_h:])
            try:
                df_cand = pd.read_csv(
                    io.StringIO(bloco),
                    sep=sep_cand,
                    dtype=str,
                    engine="python",
                    on_bad_lines="skip",
                    keep_default_na=False,
                )
            except Exception:
                continue
            if df_cand.empty or df_cand.shape[1] < 2:
                continue

            df_cand.columns = [str(c).strip().strip('"').strip("'") for c in df_cand.columns]
            dec_cand = opts.decimal if opts.decimal in {".", ","} else ("auto" if sep_cand in {";", "\t"} else ".")
            esp_cand = _extrair_espectros_tabela_nomeada(
                df_cand,
                decimal=dec_cand,
                nome_arquivo=nome_arquivo,
            )
            if esp_cand:
                dec_efetivo = dec_cand if dec_cand != "auto" else _inferir_decimal_tabela_uvvis(df_cand)
                meta_cand = ResultadoLeituraTabela(
                    df=df_cand,
                    encoding_usado=enc_usado,
                    sep_usado=sep_cand,
                    decimal_usado=dec_efetivo,
                    linha_inicio_dados=idx_h + 1 + opts.skip_extra,
                    tem_cabecalho=True,
                    linhas_brutas_topo=linhas[:15],
                )
                return esp_cand, meta_cand
    return None


def carregar_espectros_uvvis_seguro(
    conteudo_bytes: bytes,
    nome_arquivo: str = "Espectro",
    opcoes: Optional[OpcoesParser] = None,
) -> Tuple[List[Dict[str, Any]], ResultadoLeituraTabela]:
    """
    Carrega espectros UV-Vis suportando Cary multi-par, tabelas com colunas invertidas/extras,
    transmitância (%T -> A = -log10(T)), remoção de λ <= 0 e consolidação de λ duplicados.
    """
    espectros_brutos: List[Dict[str, Any]] = []
    meta_res: Optional[ResultadoLeituraTabela] = None
    erro_cary: Optional[Exception] = None

    try:
        espectros_brutos, meta_res = extrair_cary_uvvis(
            conteudo_bytes, nome_arquivo=nome_arquivo, opcoes=opcoes
        )
    except Exception as exc:
        erro_cary = exc

    eh_cary_multipair = bool(
        meta_res is not None
        and not meta_res.df.empty
        and all(isinstance(c, int) for c in meta_res.df.columns)
    )

    if meta_res is not None and not eh_cary_multipair and meta_res.tem_cabecalho and not meta_res.df.empty:
        tem_nomes_reais = any(
            isinstance(c, str) and not str(c).startswith("Col_") for c in meta_res.df.columns
        )
        if tem_nomes_reais:
            esp_nomeados = _extrair_espectros_tabela_nomeada(
                meta_res.df,
                decimal=meta_res.decimal_usado,
                nome_arquivo=nome_arquivo,
            )
            if esp_nomeados:
                return esp_nomeados, meta_res

    if not eh_cary_multipair:
        res_explicito = _tentar_tabela_uvvis_cabecalho_explicito(
            conteudo_bytes,
            nome_arquivo=nome_arquivo,
            opcoes=opcoes,
        )
        if res_explicito is not None:
            return res_explicito

    if meta_res is None:
        res_tab = ler_arquivo_cientifico(conteudo_bytes, opcoes=opcoes)
        if res_tab.tem_cabecalho and not res_tab.df.empty:
            esp_nomeados = _extrair_espectros_tabela_nomeada(
                res_tab.df,
                decimal=res_tab.decimal_usado,
                nome_arquivo=nome_arquivo,
            )
            if esp_nomeados:
                return esp_nomeados, res_tab
        if erro_cary is not None:
            raise erro_cary

    espectros_limpos: List[Dict[str, Any]] = []
    for sp in espectros_brutos:
        df_s = sanitizar_df_uvvis(sp["df"])
        if len(df_s) >= 3:
            espectros_limpos.append({
                "nome": str(sp.get("nome") or _extrair_stem_arquivo(nome_arquivo)),
                "df": df_s,
                "origem": str(sp.get("origem") or nome_arquivo),
            })

    if not espectros_limpos:
        raise ValueError(
            f"Nenhum espectro UV-Vis válido (λ > 0 nm e ≥ 3 pontos finitos) encontrado em '{nome_arquivo}'."
        )
    assert meta_res is not None
    return espectros_limpos, meta_res


def extrair_metricas_vibronicas_uvvis(
    wl_arr: np.ndarray,
    abs_real_arr: np.ndarray,
    *,
    wl_00: float = 605.0,
    wl_01: float = 555.0,
    busca_local: bool = False,
    tol_nm: float = 6.0,
    ep_ev: float = 0.180,
) -> Dict[str, Any]:
    """
    Extrai A_0-0, A_0-1, razão A_0-0/A_0-1 e largura de banda de excíton (W de Spano)
    validando cobertura espectral e positividade dos picos para evitar falsos regimes J.
    """
    wl = np.asarray(wl_arr, dtype=float)
    ab = np.asarray(abs_real_arr, dtype=float)
    mask = np.isfinite(wl) & np.isfinite(ab) & (wl > 0.0)
    if int(np.sum(mask)) < 3:
        return {
            "a_00": np.nan,
            "a_01": np.nan,
            "wl_00_ef": float(wl_00),
            "wl_01_ef": float(wl_01),
            "razao_00_01": np.nan,
            "w_spano": np.nan,
            "regime": "Sinal insuficiente",
        }

    wl = wl[mask]
    ab = ab[mask]
    ord_wl = np.argsort(wl, kind="mergesort")
    wl = wl[ord_wl]
    ab = ab[ord_wl]
    wl_min_med, wl_max_med = float(wl[0]), float(wl[-1])

    if busca_local:
        tol = max(float(tol_nm), 0.5)
        m00 = (wl >= wl_00 - tol) & (wl <= wl_00 + tol)
        m01 = (wl >= wl_01 - tol) & (wl <= wl_01 + tol)
        if not np.any(m00) or not np.any(m01):
            return {
                "a_00": np.nan,
                "a_01": np.nan,
                "wl_00_ef": float(wl_00),
                "wl_01_ef": float(wl_01),
                "razao_00_01": np.nan,
                "w_spano": np.nan,
                "regime": "Fora da faixa espectral",
            }
        idx00 = int(np.argmax(ab[m00]))
        a_00 = float(ab[m00][idx00])
        wl_00_ef = float(wl[m00][idx00])
        idx01 = int(np.argmax(ab[m01]))
        a_01 = float(ab[m01][idx01])
        wl_01_ef = float(wl[m01][idx01])
    else:
        if (
            wl_00 < wl_min_med
            or wl_00 > wl_max_med
            or wl_01 < wl_min_med
            or wl_01 > wl_max_med
        ):
            return {
                "a_00": np.nan,
                "a_01": np.nan,
                "wl_00_ef": float(wl_00),
                "wl_01_ef": float(wl_01),
                "razao_00_01": np.nan,
                "w_spano": np.nan,
                "regime": "Fora da faixa espectral",
            }
        a_00 = float(np.interp(wl_00, wl, ab))
        a_01 = float(np.interp(wl_01, wl, ab))
        wl_00_ef = float(wl_00)
        wl_01_ef = float(wl_01)

    if not (np.isfinite(a_00) and np.isfinite(a_01) and a_00 > 0.0 and a_01 > 1e-9):
        return {
            "a_00": a_00,
            "a_01": a_01,
            "wl_00_ef": wl_00_ef,
            "wl_01_ef": wl_01_ef,
            "razao_00_01": np.nan,
            "w_spano": np.nan,
            "regime": "Sinal insuficiente",
        }

    razao = float(a_00 / a_01)
    w_spano, regime = _calcular_w_spano_mev(razao, ep_ev=ep_ev)
    return {
        "a_00": a_00,
        "a_01": a_01,
        "wl_00_ef": wl_00_ef,
        "wl_01_ef": wl_01_ef,
        "razao_00_01": razao,
        "w_spano": w_spano,
        "regime": regime,
    }


def _espessura_nm_valida_uv(espessura_nm: Any) -> Optional[float]:
    """Retorna espessura em nm finita e > 0, ou None se ausente/inválida."""
    if espessura_nm is None or isinstance(espessura_nm, bool):
        return None
    try:
        d_val = float(espessura_nm)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(d_val) or d_val <= 0.0:
        return None
    return d_val


def converter_para_tauc_uvvis(
    wl_arr: np.ndarray,
    abs_arr: np.ndarray,
    *,
    gamma_exp: float = 2.0,
    espessura_nm: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Converte (λ, Absorbância) em eixos de Tauc ((α·hν)^γ ou (A·hν)^γ) ordenados por hν crescente."""
    if isinstance(gamma_exp, bool):
        raise ValueError("O expoente de Tauc (gamma_exp) deve ser finito e positivo.")
    try:
        g_val = float(gamma_exp)
    except (TypeError, ValueError) as exc:
        raise ValueError("O expoente de Tauc (gamma_exp) deve ser finito e positivo.") from exc
    if not np.isfinite(g_val) or g_val <= 0.0:
        raise ValueError("O expoente de Tauc (gamma_exp) deve ser finito e positivo.")

    wl = np.asarray(wl_arr, dtype=float)
    ab = np.asarray(abs_arr, dtype=float)
    mask = np.isfinite(wl) & np.isfinite(ab) & (wl > 0.0)
    if not np.any(mask):
        return np.array([], dtype=float), np.array([], dtype=float)

    wl = wl[mask]
    ab = ab[mask]
    e_ev = HC_EV_NM / wl
    ord_e = np.argsort(e_ev, kind="mergesort")
    e_ord = e_ev[ord_e]
    a_pos = np.maximum(0.0, ab[ord_e])
    d_nm = _espessura_nm_valida_uv(espessura_nm)

    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        if d_nm is not None:
            d_cm = d_nm * 1e-7
            alpha = (2.302585093 * a_pos) / d_cm
            base = alpha if np.isclose(g_val, 1.0) else (alpha * e_ord)
        else:
            base = a_pos if np.isclose(g_val, 1.0) else (a_pos * e_ord)

        y_tauc = np.power(base, g_val)

    mask_y = np.isfinite(e_ord) & np.isfinite(y_tauc)
    return e_ord[mask_y], y_tauc[mask_y]


def ajustar_eg_tauc_uvvis(
    e_arr: np.ndarray,
    y_arr: np.ndarray,
    *,
    usar_auto: bool,
    e_busca_min: float,
    e_busca_max: float,
    e_fit_1: float,
    e_fit_2: float,
    usar_makula: bool = False,
    e_base_1: float = 0.0,
    e_base_2: float = 0.0,
) -> Dict[str, Any]:
    """Executa regressão linear de Tauc (clássica ou interseção com reta de base Makuła)."""
    e_ev = np.asarray(e_arr, dtype=float)
    y_val = np.asarray(y_arr, dtype=float)
    mask = np.isfinite(e_ev) & np.isfinite(y_val)
    if not np.any(mask):
        return {
            "eg": np.nan,
            "lambda_onset": np.nan,
            "r2": np.nan,
            "slope": np.nan,
            "intercept": np.nan,
            "ef1": float(min(e_fit_1, e_fit_2)),
            "ef2": float(max(e_fit_1, e_fit_2)),
            "m0": 0.0,
            "b0": 0.0,
            "y_int": 0.0,
            "makula_aplicada": False,
            "e_arr": np.array([], dtype=float),
            "y_efetivo": np.array([], dtype=float),
            "valido": False,
        }

    e_ev = e_ev[mask]
    y_val = y_val[mask]
    ord_e = np.argsort(e_ev, kind="mergesort")
    e_ev = e_ev[ord_e]
    y_val = y_val[ord_e]

    if usar_auto:
        ef1, ef2 = _encontrar_janela_linear_tauc(e_ev, y_val, e_busca_min, e_busca_max)
    else:
        ef1, ef2 = float(min(e_fit_1, e_fit_2)), float(max(e_fit_1, e_fit_2))

    m_fit = (e_ev >= ef1) & (e_ev <= ef2)
    n_fit = int(np.sum(m_fit))
    if n_fit < 2 or np.unique(e_ev[m_fit]).size < 2 or float(np.ptp(e_ev[m_fit])) <= 1e-12:
        return {
            "eg": np.nan,
            "lambda_onset": np.nan,
            "r2": np.nan,
            "slope": np.nan,
            "intercept": np.nan,
            "ef1": float(ef1),
            "ef2": float(ef2),
            "m0": 0.0,
            "b0": 0.0,
            "y_int": 0.0,
            "makula_aplicada": False,
            "e_arr": e_ev,
            "y_efetivo": y_val,
            "valido": False,
        }

    ef = e_ev[m_fit]
    yf = y_val[m_fit]
    slope, intercept = np.polyfit(ef, yf, 1)
    slope = float(slope)
    intercept = float(intercept)
    y_hat = slope * ef + intercept
    ss_res = float(np.sum((yf - y_hat) ** 2))
    ss_tot = float(np.sum((yf - float(np.mean(yf))) ** 2))
    r2 = (1.0 - (ss_res / ss_tot)) if ss_tot > 1e-15 else np.nan

    if not np.isfinite(slope) or slope <= 1e-12 or not np.isfinite(intercept) or ss_tot <= 1e-15:
        return {
            "eg": np.nan,
            "lambda_onset": np.nan,
            "r2": np.nan,
            "slope": slope,
            "intercept": intercept,
            "ef1": float(ef1),
            "ef2": float(ef2),
            "m0": 0.0,
            "b0": 0.0,
            "y_int": 0.0,
            "makula_aplicada": False,
            "e_arr": e_ev,
            "y_efetivo": y_val,
            "valido": False,
        }

    m0, b0 = 0.0, 0.0
    makula_aplicada = False
    if usar_makula:
        eb1, eb2 = float(min(e_base_1, e_base_2)), float(max(e_base_1, e_base_2))
        m_bs = (e_ev >= eb1) & (e_ev <= eb2)
        if int(np.sum(m_bs)) >= 2 and np.unique(e_ev[m_bs]).size >= 2 and float(np.ptp(e_ev[m_bs])) > 1e-12:
            m0_raw, b0_raw = np.polyfit(e_ev[m_bs], y_val[m_bs], 1)
            m0_f, b0_f = float(m0_raw), float(b0_raw)
            if np.isfinite(m0_f) and np.isfinite(b0_f):
                m0, b0 = m0_f, b0_f
                makula_aplicada = True
        eg = float((b0 - intercept) / (slope - m0)) if (slope - m0) > 1e-12 else np.nan
        y_int = float(m0 * eg + b0) if np.isfinite(eg) else 0.0
    else:
        eg = float(-intercept / slope)
        y_int = 0.0

    e_dom_min, e_dom_max = float(e_ev[0]), float(e_ev[-1])
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        lambda_onset = (HC_EV_NM / eg) if (np.isfinite(eg) and eg > 0.0) else np.nan
    eg_valido = bool(
        np.isfinite(eg)
        and eg > 0.0
        and np.isfinite(lambda_onset)
        and lambda_onset > 0.0
        and (e_dom_min - 0.5 <= eg <= e_dom_max + 0.5)
    )
    return {
        "eg": float(eg) if eg_valido else np.nan,
        "lambda_onset": float(lambda_onset) if eg_valido else np.nan,
        "r2": float(r2) if (eg_valido and np.isfinite(r2)) else np.nan,
        "slope": slope,
        "intercept": intercept,
        "ef1": float(ef1),
        "ef2": float(ef2),
        "m0": float(m0),
        "b0": float(b0),
        "y_int": float(y_int) if (eg_valido and np.isfinite(y_int)) else 0.0,
        "makula_aplicada": makula_aplicada,
        "e_arr": e_ev,
        "y_efetivo": y_val,
        "valido": eg_valido,
    }


def desambiguar_rotulos_uvvis(rotulos: Sequence[str], origens: Sequence[str]) -> List[str]:
    """Garante rótulos únicos preservando nomes já distintos para evitar sobrescrita no relatório."""
    bases: List[str] = []
    stems: List[str] = []
    for i, r in enumerate(rotulos):
        orig = origens[i] if i < len(origens) else f"Espectro {i + 1}"
        stem = _extrair_stem_arquivo(orig)
        stems.append(stem)
        txt = str(r or "").strip()
        bases.append(txt or stem)

    contagem_base: Dict[str, int] = {}
    for b in bases:
        contagem_base[b] = contagem_base.get(b, 0) + 1

    candidatos: List[str] = []
    for b, st_nome in zip(bases, stems):
        if contagem_base[b] > 1 and st_nome and st_nome != b:
            candidatos.append(f"{b} ({st_nome})")
        else:
            candidatos.append(b)

    contagem_cand: Dict[str, int] = {}
    for c in candidatos:
        contagem_cand[c] = contagem_cand.get(c, 0) + 1

    vistos: Dict[str, int] = {}
    unicos: List[str] = []
    for c in candidatos:
        if contagem_cand[c] == 1:
            unicos.append(c)
        else:
            k = vistos.get(c, 0) + 1
            vistos[c] = k
            unicos.append(f"{c} (#{k})")
    return unicos


def _plotar_espectros_uv(
    espectros_proc: List[Dict[str, Any]],
    cfg_efetivo: Dict[str, Any],
    *,
    ylabel_abs: str,
    wl_min: float,
    wl_max: float,
    wl_00: float,
    wl_01: float,
    marcar_vibronicas: bool,
    xlabel: str = "Comprimento de Onda, λ (nm)",
) -> Figure:
    fig_uv, ax_uv = nova_figura_origin(
        cfg_efetivo,
        xlabel,
        ylabel_abs,
    )
    try:
        lw, _ = estilo_serie_cfg(cfg_efetivo)
        for sp in espectros_proc:
            ax_uv.plot(
                sp["wl"],
                sp["abs_plot"],
                linewidth=max(1.4, lw),
                color=sp["color"],
                label=sp["label"],
                zorder=3,
            )

        x_lo = float(min(wl_min, wl_max))
        x_hi = float(max(wl_min, wl_max))
        if x_hi <= x_lo:
            x_hi = x_lo + 1.0

        if marcar_vibronicas:
            if x_lo <= wl_00 <= x_hi:
                ax_uv.axvline(wl_00, color="#555555", lw=0.9, ls="--", zorder=2)
                ax_uv.text(
                    wl_00 + 3.0,
                    0.92,
                    "A$_{0-0}$",
                    transform=ax_uv.get_xaxis_transform(),
                    fontsize=max(8, cfg_efetivo["font_ticks"] - 1),
                    color="#333333",
                )
            if x_lo <= wl_01 <= x_hi:
                ax_uv.axvline(wl_01, color="#555555", lw=0.9, ls=":", zorder=2)
                ax_uv.text(
                    wl_01 + 3.0,
                    0.92,
                    "A$_{0-1}$",
                    transform=ax_uv.get_xaxis_transform(),
                    fontsize=max(8, cfg_efetivo["font_ticks"] - 1),
                    color="#333333",
                )

        ax_uv.set_xlim(x_lo, x_hi)
        legenda_origin(ax_uv, cfg_efetivo, loc="upper right")
        fig_uv.tight_layout()
        return fig_uv
    except Exception:
        plt.close(fig_uv)
        raise


def _plotar_tauc_uvvis(
    e_arr: np.ndarray,
    y_efetivo: np.ndarray,
    res_eg: Dict[str, Any],
    cfg_efetivo: Dict[str, Any],
    *,
    rotulo_alvo: str,
    cor_alvo: str,
    gamma_exp: float,
    usar_espessura: bool,
    e_plot_min: float,
    e_plot_max: float,
    sobrepor_todas_tauc: bool = False,
    curvas_sobrepostas: Optional[List[Dict[str, Any]]] = None,
    usar_makula: bool = False,
    e_base_1: float = 0.0,
    e_base_2: float = 0.0,
    usar_virgula: bool = False,
    xlabel: str = r"Energia do Fóton, $h\nu$ (eV)",
    ylabel: Optional[str] = None,
    label_curva_prefixo: str = "Curva Tauc",
    label_trecho_ajustado: str = "Trecho Ajustado",
    label_tangente: str = "Tangente",
    label_linha_base: str = "Linha de Base Sub-gap",
) -> Figure:
    if ylabel is not None:
        lbl_y_tauc = ylabel
    elif np.isclose(gamma_exp, 2.0):
        lbl_y_tauc = (
            r"$(\alpha h\nu)^2$ $(\mathrm{cm}^{-1}\cdot\mathrm{eV})^2$"
            if usar_espessura
            else r"$(A \cdot h\nu)^2$ $(\mathrm{u.a.}\cdot\mathrm{eV})^2$"
        )
    elif np.isclose(gamma_exp, 0.5):
        lbl_y_tauc = (
            r"$(\alpha h\nu)^{1/2}$ $(\mathrm{cm}^{-1}\cdot\mathrm{eV})^{1/2}$"
            if usar_espessura
            else r"$(A \cdot h\nu)^{1/2}$ $(\mathrm{u.a.}\cdot\mathrm{eV})^{1/2}$"
        )
    elif np.isclose(gamma_exp, 1.0):
        lbl_y_tauc = r"Coeficiente $\alpha$ $(\mathrm{cm}^{-1})$" if usar_espessura else "Absorbância, A (u.a.)"
    else:
        lbl_y_tauc = r"$(\alpha h\nu)^{2/3}$" if usar_espessura else r"$(A \cdot h\nu)^{2/3}$"

    fig_t, ax_t = nova_figura_origin(cfg_efetivo, xlabel, lbl_y_tauc)
    try:
        lw_t, _ = estilo_serie_cfg(cfg_efetivo)
        x_lo = float(min(e_plot_min, e_plot_max))
        x_hi = float(max(e_plot_min, e_plot_max))
        if x_hi <= x_lo:
            x_hi = x_lo + 0.1

        ax_t.axhline(0.0, color="black", lw=0.8, zorder=1)

        m_vis = (e_arr >= x_lo) & (e_arr <= x_hi) & np.isfinite(y_efetivo)
        e_vis = e_arr[m_vis]
        y_vis = y_efetivo[m_vis]

        if sobrepor_todas_tauc and curvas_sobrepostas:
            for item in curvas_sobrepostas:
                ei = np.asarray(item.get("e", []), dtype=float)
                yi = np.asarray(item.get("y", []), dtype=float)
                mi = (ei >= x_lo) & (ei <= x_hi) & np.isfinite(yi)
                if not np.any(mi):
                    continue
                ax_t.plot(
                    ei[mi],
                    yi[mi],
                    "-",
                    linewidth=max(1.6, lw_t) if item.get("is_alvo") else 1.2,
                    color=item["color"],
                    alpha=1.0 if item.get("is_alvo") else 0.72,
                    label=item["label"],
                    zorder=4 if item.get("is_alvo") else 2,
                )
        else:
            ax_t.plot(
                e_vis,
                y_vis,
                "-",
                linewidth=max(1.6, lw_t),
                color=cor_alvo,
                label=f"{label_curva_prefixo} — {rotulo_alvo}",
                zorder=3,
            )

        ef1 = float(res_eg.get("ef1", x_lo))
        ef2 = float(res_eg.get("ef2", x_hi))
        m_fit_pts = (e_arr >= ef1) & (e_arr <= ef2) & np.isfinite(y_efetivo)
        if np.any(m_fit_pts):
            ax_t.plot(
                e_arr[m_fit_pts],
                y_efetivo[m_fit_pts],
                "o",
                color="#E60000",
                markersize=4.5,
                label=f"{label_trecho_ajustado} ({fmt_num(ef1, 2, usar_virgula)}–{fmt_num(ef2, 2, usar_virgula)} eV)",
                zorder=5,
            )

        y_vals_vis: List[float] = []
        if np.any(m_vis):
            y_vals_vis.append(float(np.max(y_vis)))
        elif len(y_efetivo) > 0 and np.any(np.isfinite(y_efetivo)):
            y_vals_vis.append(float(np.nanmax(y_efetivo)))
        if sobrepor_todas_tauc and curvas_sobrepostas:
            for item in curvas_sobrepostas:
                ei = np.asarray(item.get("e", []), dtype=float)
                yi = np.asarray(item.get("y", []), dtype=float)
                mi = (ei >= x_lo) & (ei <= x_hi) & np.isfinite(yi)
                if np.any(mi):
                    y_vals_vis.append(float(np.max(yi[mi])))

        y_max_vis = max(y_vals_vis) if y_vals_vis else 1.0
        if not np.isfinite(y_max_vis) or y_max_vis <= 1e-15:
            y_max_vis = 1.0

        eg_f = res_eg.get("eg", np.nan)
        slope_f = res_eg.get("slope", np.nan)
        inter_f = res_eg.get("intercept", np.nan)
        m0_f = float(res_eg.get("m0", 0.0))
        b0_f = float(res_eg.get("b0", 0.0))
        y_int_f = float(res_eg.get("y_int", 0.0))

        e_min_all = float(np.min(e_arr)) if len(e_arr) > 0 else x_lo
        e_max_all = float(np.max(e_arr)) if len(e_arr) > 0 else x_hi

        if (
            res_eg.get("valido")
            and np.isfinite(eg_f)
            and eg_f > 0.0
            and (e_min_all - 0.5 <= eg_f <= e_max_all + 0.5)
            and np.isfinite(slope_f)
            and np.isfinite(inter_f)
        ):
            e_tan_ini = min(float(eg_f), ef1)
            e_tan_fim = ef2 + 0.05 * (x_hi - x_lo)
            if e_tan_fim > e_tan_ini:
                e_reta = np.linspace(e_tan_ini, e_tan_fim, 100)
                y_reta = slope_f * e_reta + inter_f
                ax_t.plot(
                    e_reta,
                    y_reta,
                    "--",
                    color="#E60000",
                    linewidth=1.8,
                    label=f"{label_tangente} ($E_g$ = {fmt_num(eg_f, 3, usar_virgula)} eV)",
                    zorder=5,
                )

            if usar_makula and res_eg.get("makula_aplicada"):
                e_b_fim = min(x_hi, max(x_lo + 0.05, ef2))
                if e_b_fim > x_lo:
                    e_b_reta = np.linspace(x_lo, e_b_fim, 100)
                    y_b_reta = m0_f * e_b_reta + b0_f
                    ax_t.plot(
                        e_b_reta,
                        y_b_reta,
                        ":",
                        color="#1F618D",
                        lw=1.5,
                        label=label_linha_base,
                        zorder=4,
                    )

            ax_t.plot(
                eg_f,
                y_int_f,
                marker="D",
                markersize=6.5,
                color="#E60000",
                markeredgecolor="black",
                zorder=6,
            )

            lambda_onset = HC_EV_NM / eg_f
            r2_val = res_eg.get("r2", np.nan)
            txt_eg_box = (
                f"$E_g$ = {fmt_num(eg_f, 3, usar_virgula)} eV\n"
                f"$\\lambda_{{onset}}$ = {fmt_num(lambda_onset, 1, usar_virgula)} nm\n"
                f"$R^2$ = {fmt_num(r2_val, 4, usar_virgula) if np.isfinite(r2_val) else '—'}"
            )
            ax_t.text(
                0.05,
                0.92,
                txt_eg_box,
                transform=ax_t.transAxes,
                fontsize=max(8, cfg_efetivo["font_labels"] - 1),
                verticalalignment="top",
            )

        if usar_makula and res_eg.get("makula_aplicada"):
            ax_t.axvspan(min(e_base_1, e_base_2), max(e_base_1, e_base_2), color="#E5E7EB", alpha=0.35, zorder=1)

        ax_t.axvspan(ef1, ef2, color="#FEF3C7", alpha=0.4, zorder=1)
        ax_t.set_xlim(x_lo, x_hi)
        ax_t.set_ylim(-0.04 * y_max_vis, 1.12 * y_max_vis)
        loc_leg = "upper left" if (np.isfinite(eg_f) and eg_f > (x_lo + x_hi) / 2.0) else "lower right"
        legenda_origin(ax_t, cfg_efetivo, loc=loc_leg)
        fig_t.tight_layout()
        return fig_t
    except Exception:
        plt.close(fig_t)
        raise


# ==============================================================================
# INTEGRAÇÃO COM PROCESSAMENTO EM LOTE (CAMADA 1 PURA — SEM CHAMADAS st.*)
# ==============================================================================
UV_TRANSICOES: Dict[str, float] = {
    "direta_permitida": 2.0,
    "indireta_permitida": 0.5,
    "direta_proibida": 2.0 / 3.0,
    "onset_linear": 1.0,
}
UV_ROTULO_TRANSICAO: Dict[str, str] = {
    "direta_permitida": "Direta Permitida — (αhν)² [Padrão P3HT/P3DT]",
    "indireta_permitida": "Indireta Permitida — (αhν)¹/²",
    "direta_proibida": "Direta Proibida — (αhν)²/³",
    "onset_linear": "Onset Linear Direto — Absorbância (γ = 1)",
}
UV_ROTULO_AJUSTE: Dict[str, str] = {
    "automatico": "Automático (Máxima Inflexão na Borda)",
    "manual": "Janela Manual de Energia [E₁, E₂]",
}
UV_ROTULO_BASE: Dict[str, str] = {
    "classico": "Interseção com eixo Y = 0 (Tauc Clássico)",
    "makula": "Interseção com Reta de Base Sub-gap (Makuła)",
}
UV_PARAMETROS: Dict[str, Any] = {
    "wl_min": 350.0,
    "wl_max": 900.0,
    "subtrair_offset": False,
    "wl_00": 605.0,
    "wl_01": 555.0,
    "leitura_a0": "exato",
    "ep_ev": 0.180,
    "transicao": "direta_permitida",
    "modo_ajuste": "automatico",
    "modo_base": "classico",
    "usar_espessura": None,
    "espessura_nm": None,
}


def _sanitizar_metricas_uv_registro(
    metricas: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Filtra métricas escalares finitas e suas unidades para envio seguro ao registro e ao lote."""
    payload: Dict[str, Any] = {}
    for chave, valor in metricas.items():
        if valor is None:
            continue
        if isinstance(valor, bool):
            payload[str(chave)] = valor
        elif isinstance(valor, (int, float, np.number)):
            fv = float(valor)
            if np.isfinite(fv):
                payload[str(chave)] = int(valor) if isinstance(valor, (int, np.integer)) else fv
        elif isinstance(valor, str):
            txt = valor.strip()
            if txt:
                payload[str(chave)] = txt
    unidades = {k: u for k, u in _UNIDADES_UVVIS.items() if k in payload}
    return payload, unidades


def _resolver_xlim_tauc_lote(
    e_arrays: Sequence[np.ndarray],
    *,
    egs_validos: Sequence[Tuple[float, float]] = (),
) -> Tuple[float, float]:
    mins: List[float] = []
    maxs: List[float] = []
    for arr in e_arrays:
        a = np.asarray(arr, dtype=float)
        fin = a[np.isfinite(a)]
        if len(fin):
            mins.append(float(np.min(fin)))
            maxs.append(float(np.max(fin)))
    if not mins or not maxs:
        return (1.45, 3.20)
    e_min = min(mins)
    e_max = max(maxs)
    x_lo = max(e_min, 1.45)
    x_hi = min(e_max, 3.20)
    for eg_v, ef2_v in egs_validos:
        if np.isfinite(eg_v) and np.isfinite(ef2_v):
            x_lo = min(x_lo, max(e_min, float(eg_v) - 0.2))
            x_hi = max(x_hi, min(e_max, float(ef2_v) + 0.2))
    if x_hi <= x_lo + 1e-6:
        x_lo, x_hi = e_min, e_max
    if x_hi <= x_lo:
        x_hi = x_lo + 0.1
    return (float(x_lo), float(x_hi))


def _uv_lote_parsear(conteudo: bytes, nome: str, opcoes: OpcoesParser, params: Dict[str, Any]) -> Any:
    del params
    return carregar_espectros_uvvis_seguro(conteudo, nome_arquivo=nome, opcoes=opcoes)


def _uv_lote_eg(e_arr: np.ndarray, y_arr: np.ndarray, params: Dict[str, Any]) -> Dict[str, Any]:
    e_min_disp, e_max_disp = float(np.round(np.min(e_arr), 2)), float(np.round(np.max(e_arr), 2))
    v_min, v_max = max(e_min_disp, 1.45), min(e_max_disp, 3.20)
    if v_max <= v_min:
        v_min, v_max = e_min_disp, e_max_disp
    e_plot_min, e_plot_max = round(v_min, 2), round(v_max, 2)

    modo_ajuste = str(params.get("modo_ajuste", "automatico"))
    eb_min, eb_max = max(e_plot_min, 1.75), min(e_plot_max, 2.25)
    if eb_max <= eb_min + 0.08:
        eb_min, eb_max = e_plot_min, e_plot_max

    em1, em2 = max(e_plot_min, 1.92), min(e_plot_max, 2.06)
    if em2 <= em1 + 0.02:
        em1 = e_plot_min + 0.3 * (e_plot_max - e_plot_min)
        em2 = e_plot_min + 0.5 * (e_plot_max - e_plot_min)

    usar_auto = modo_ajuste == "automatico"
    if usar_auto:
        ef1_est, ef2_est = _encontrar_janela_linear_tauc(e_arr, y_arr, round(eb_min, 2), round(eb_max, 2))
    else:
        ef1_est, ef2_est = round(em1, 3), round(em2, 3)

    usar_makula = str(params.get("modo_base", "classico")) == "makula"
    if usar_makula:
        b1 = max(e_plot_min, min(ef1_est - 0.28, e_plot_max - 0.15))
        b2 = max(b1 + 0.05, ef1_est - 0.05)
        e_base_1, e_base_2 = round(b1, 2), round(b2, 2)
    else:
        e_base_1 = e_base_2 = e_plot_min

    return ajustar_eg_tauc_uvvis(
        e_arr,
        y_arr,
        usar_auto=usar_auto,
        e_busca_min=round(eb_min, 2),
        e_busca_max=round(eb_max, 2),
        e_fit_1=round(em1, 3),
        e_fit_2=round(em2, 3),
        usar_makula=usar_makula,
        e_base_1=e_base_1,
        e_base_2=e_base_2,
    )


def _uv_lote_calcular_arquivo(arq: Any, params: Dict[str, Any]) -> List[Any]:
    from core.lote import SubResultado  # noqa: PLC0415

    lista_esp = arq.dados[0]
    transicao = str(params.get("transicao", "direta_permitida"))
    if transicao not in UV_TRANSICOES:
        raise ValueError(f"Transição de Tauc desconhecida: '{transicao}'.")
    gamma = UV_TRANSICOES[transicao]

    usar_esp = params.get("usar_espessura")
    esp_raw = params.get("espessura_nm")
    esp_nm: Optional[float] = None if usar_esp is False else _espessura_nm_valida_uv(esp_raw)

    wl_min_raw = float(params.get("wl_min", 350.0))
    wl_max_raw = float(params.get("wl_max", 900.0))
    if np.isfinite(wl_min_raw) and np.isfinite(wl_max_raw):
        wl_min, wl_max = min(wl_min_raw, wl_max_raw), max(wl_min_raw, wl_max_raw)
    else:
        wl_min, wl_max = wl_min_raw, wl_max_raw
    wl_00, wl_01, ep = float(params.get("wl_00", 605.0)), float(params.get("wl_01", 555.0)), float(params.get("ep_ev", 0.180))
    leitura_a0 = str(params.get("leitura_a0", "exato"))
    subtrair_offset = bool(params.get("subtrair_offset", False))

    subs: List[Any] = []
    for esp in lista_esp:
        df_win, _offset = preparar_espectro_uvvis(
            esp["df"],
            wl_min=wl_min,
            wl_max=wl_max,
            subtrair_offset=subtrair_offset,
        )
        if df_win.empty:
            continue

        x_w = df_win["wl"].to_numpy(dtype=float)
        y_real = df_win["abs_corr"].to_numpy(dtype=float)
        if not np.any(np.isfinite(y_real)):
            continue
        l_max = float(x_w[int(np.argmax(y_real))])
        e_pico = HC_EV_NM / l_max if (np.isfinite(l_max) and l_max > 0.0) else float("nan")
        diag_sat = detectar_saturacao_uvvis(x_w, y_real)
        avisos_sub = [diag_sat["aviso"]] if diag_sat.get("saturado") and diag_sat.get("aviso") else []

        vib = extrair_metricas_vibronicas_uvvis(
            x_w,
            y_real,
            wl_00=wl_00,
            wl_01=wl_01,
            busca_local=(leitura_a0 == "maximo_local"),
            ep_ev=ep,
        )
        e_tauc, y_tauc = converter_para_tauc_uvvis(
            x_w,
            y_real,
            gamma_exp=gamma,
            espessura_nm=esp_nm,
        )
        if e_tauc.size < 3:
            continue

        res_eg = _uv_lote_eg(e_tauc, y_tauc, params)
        eg_val = float(res_eg.get("eg", float("nan")))
        l_onset = float(res_eg.get("lambda_onset", float("nan")))
        r2_val = float(res_eg.get("r2", float("nan")))
        eg_ok = bool(
            res_eg.get("valido")
            and np.isfinite(eg_val)
            and eg_val > 0.0
            and np.isfinite(l_onset)
            and l_onset > 0.0
        )
        metricas_brutas: Dict[str, Any] = {
            "lambda_max": l_max,
            "E_max": e_pico,
            "A00": vib["a_00"],
            "A01": vib["a_01"],
            "razao_A00_A01": vib["razao_00_01"],
            "W_Spano": vib["w_spano"],
            "regime": vib["regime"],
        }
        if eg_ok:
            metricas_brutas["Eg"] = eg_val
            metricas_brutas["lambda_onset"] = l_onset
            if np.isfinite(r2_val):
                metricas_brutas["R2_tauc"] = r2_val
        metricas, unids_metricas = _sanitizar_metricas_uv_registro(metricas_brutas)
        if not metricas:
            continue
        meta = {
            "arquivo": esp["origem"],
            "janela_lambda_nm": [wl_min, wl_max],
            "posicao_A00_nm": wl_00,
            "posicao_A01_nm": wl_01,
            "Ep_eV": ep,
            "leitura_A0": (
                "Máximo local (±6 nm) em torno de λ"
                if leitura_a0 == "maximo_local"
                else "Valor exato nos λ informados"
            ),
            "zerar_espalhamento": subtrair_offset,
            "normalizado": False,
            "transicao_tauc": UV_ROTULO_TRANSICAO[transicao],
            "ajuste_tauc": UV_ROTULO_AJUSTE.get(str(params.get("modo_ajuste", "automatico")), str(params.get("modo_ajuste", "automatico"))),
            "extrapolacao_eg": UV_ROTULO_BASE.get(str(params.get("modo_base", "classico")), str(params.get("modo_base", "classico"))),
            "espessura_nm": esp_nm,
            "pico_saturado": bool(diag_sat.get("saturado", False)),
        }
        sufixo = "" if len(lista_esp) == 1 else str(esp["nome"])
        subs.append(
            SubResultado(
                sufixo=sufixo,
                metricas=metricas,
                unidades=unids_metricas,
                meta=meta,
                avisos=avisos_sub,
                dados={
                    "wl": x_w,
                    "abs": y_real,
                    "e_tauc": e_tauc,
                    "y_tauc": y_tauc,
                    "eg": res_eg,
                    "wl_00": wl_00,
                    "wl_01": wl_01,
                    "nome": esp["nome"],
                },
            )
        )
    if not subs:
        raise ValueError("Nenhum dado numérico válido dentro da janela de comprimento de onda selecionada.")
    return subs


def _uv_lote_calcular(grupo: List[Any], params: Dict[str, Any]) -> List[Any]:
    from core.lote import por_arquivo_e_media  # noqa: PLC0415

    return por_arquivo_e_media(grupo, lambda a: _uv_lote_calcular_arquivo(a, params))


def _uv_lote_figura(sub: Any, id_saida: str, cfg_plot: dict) -> Figure:
    d = sub.dados
    if id_saida == "tauc":
        fig, ax = nova_figura_origin(cfg_plot, r"Energia do Fóton, $h\nu$ (eV)", "Tauc (u.a.)")
        try:
            fig.patch.set_facecolor("white")
            ax.plot(d["e_tauc"], d["y_tauc"], "-", color="#1F618D", linewidth=1.8, label="Curva Tauc")
            eg = d.get("eg") or {}
            eg_val = float(eg.get("eg", np.nan)) if isinstance(eg, Mapping) else np.nan
            ef2_val = float(eg.get("ef2", np.nan)) if isinstance(eg, Mapping) else np.nan
            slope = float(eg.get("slope", eg.get("m", np.nan))) if isinstance(eg, Mapping) else np.nan
            intercept = float(eg.get("intercept", eg.get("b", np.nan))) if isinstance(eg, Mapping) else np.nan
            tangente_ok = (
                isinstance(eg, Mapping)
                and bool(eg.get("valido"))
                and np.isfinite(eg_val)
                and eg_val > 0.0
                and np.isfinite(ef2_val)
                and np.isfinite(slope)
                and np.isfinite(intercept)
            )
            if tangente_ok:
                xs = np.array([eg_val, ef2_val])
                ax.plot(xs, slope * xs + intercept, "--", color="#E60000", linewidth=1.5, label=f"Eg = {eg_val:.3f} eV")
            x_lo, x_hi = _resolver_xlim_tauc_lote(
                [d["e_tauc"]],
                egs_validos=[(eg_val, ef2_val)] if tangente_ok else (),
            )
            ax.set_xlim(x_lo, x_hi)
            legenda_origin(ax, cfg_plot, loc="upper left")
            fig.tight_layout()
            return fig
        except Exception:
            plt.close(fig)
            raise

    fig, ax = nova_figura_origin(cfg_plot, "Comprimento de Onda, λ (nm)", "Absorbância (u.a.)")
    try:
        fig.patch.set_facecolor("white")
        ax.plot(d["wl"], d["abs"], "-", color="#111111", linewidth=1.8, label=str(d["nome"]))
        ax.axvline(d["wl_00"], color="#E60000", linestyle=":", linewidth=1.0)
        ax.axvline(d["wl_01"], color="#1F618D", linestyle=":", linewidth=1.0)
        legenda_origin(ax, cfg_plot, loc="upper right")
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def _uv_lote_figura_grupo(
    series: List[Tuple[str, Any]],
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Figure:
    if not series:
        raise ValueError("Nenhuma série disponível para gerar figura de grupo UV-Vis.")
    from core.lote import aplicar_titulo_se_houver, rotulo_serie_grupo  # noqa: PLC0415

    lw, _ms = estilo_serie_cfg(cfg_plot)
    if id_saida == "tauc":
        fig, ax = nova_figura_origin(cfg_plot, r"Energia do Fóton, $h\nu$ (eV)", "Tauc (u.a.)")
        try:
            fig.patch.set_facecolor("white")
            e_arrays: List[np.ndarray] = []
            egs_validos: List[Tuple[float, float]] = []
            for idx, (amostra, sub) in enumerate(series):
                d = sub.dados
                e_arr_i = np.asarray(d["e_tauc"], dtype=float)
                e_arrays.append(e_arr_i)
                eg_i = d.get("eg")
                if isinstance(eg_i, Mapping) and bool(eg_i.get("valido")):
                    eg_v = float(eg_i.get("eg", np.nan))
                    ef2_v = float(eg_i.get("ef2", np.nan))
                    if np.isfinite(eg_v) and eg_v > 0.0 and np.isfinite(ef2_v):
                        egs_validos.append((eg_v, ef2_v))
                ax.plot(
                    e_arr_i,
                    d["y_tauc"],
                    "-",
                    color=cor_da_paleta(idx, cfg_plot),
                    linewidth=max(1.2, lw * 1.1),
                    label=rotulo_serie_grupo(amostra, sub, idx, rotulos_custom),
                )
            x_lo, x_hi = _resolver_xlim_tauc_lote(e_arrays, egs_validos=egs_validos)
            ax.set_xlim(x_lo, x_hi)
            aplicar_titulo_se_houver(ax, titulo_custom, cfg_plot)
            legenda_origin(ax, cfg_plot, loc="upper left")
            fig.tight_layout()
            return fig
        except Exception:
            plt.close(fig)
            raise

    fig, ax = nova_figura_origin(cfg_plot, "Comprimento de Onda, λ (nm)", "Absorbância (u.a.)")
    try:
        fig.patch.set_facecolor("white")
        prim_d = series[0][1].dados
        for idx, (amostra, sub) in enumerate(series):
            d = sub.dados
            ax.plot(
                d["wl"],
                d["abs"],
                "-",
                color=cor_da_paleta(idx, cfg_plot),
                linewidth=max(1.2, lw * 1.1),
                label=rotulo_serie_grupo(amostra, sub, idx, rotulos_custom),
            )
        ax.axvline(prim_d["wl_00"], color="#E60000", linestyle=":", linewidth=1.0)
        ax.axvline(prim_d["wl_01"], color="#1F618D", linestyle=":", linewidth=1.0)
        aplicar_titulo_se_houver(ax, titulo_custom, cfg_plot)
        legenda_origin(ax, cfg_plot, loc="upper right")
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def get_batch_spec() -> Any:
    """Especificação plug-and-play para processamento em lote de UV-Vis (Cary)."""
    from core.lote import ParametroLote, SaidaLote, TecnicaLote  # noqa: PLC0415

    return TecnicaLote(
        id="uvvis",
        rotulo="UV-Vis (Cary)",
        tecnica_resultados=registro_central.TEC_UVVIS,
        extensoes=(".csv", ".txt", ".dat", ".dsp"),
        palavras_chave=("uv", "uvvis", "vis", "cary", "abs", "absorbancia"),
        saidas=(
            SaidaLote("espectro", "Espectro de absorção"),
            SaidaLote("tauc", "Tauc plot (Eg)"),
        ),
        saidas_padrao=("espectro",),
        parametros_padrao=dict(UV_PARAMETROS),
        parsear=_uv_lote_parsear,
        calcular=_uv_lote_calcular,
        gerar_saida=_uv_lote_figura,
        permite_replicas=True,
        descricao="λ_max, A0-0/A0-1, W de Spano e Eg (Tauc). Arquivo multi-espectro gera '<amostra> · <espectro>'.",
        gerar_figura_grupo=_uv_lote_figura_grupo,
        parametros_schema=(
            ParametroLote(
                chave="wl_min",
                rotulo="λ mínimo (nm)",
                tipo="float",
                padrao=350.0,
                step=10.0,
            ),
            ParametroLote(
                chave="wl_max",
                rotulo="λ máximo (nm)",
                tipo="float",
                padrao=900.0,
                step=10.0,
            ),
            ParametroLote(
                chave="subtrair_offset",
                rotulo="Zerar o espalhamento (offset em 780–880 nm)",
                tipo="bool",
                padrao=False,
            ),
            ParametroLote(
                chave="wl_00",
                rotulo="Posição A₀₋₀ (nm)",
                tipo="float",
                padrao=605.0,
                step=1.0,
            ),
            ParametroLote(
                chave="wl_01",
                rotulo="Posição A₀₋₁ (nm)",
                tipo="float",
                padrao=555.0,
                step=1.0,
            ),
            ParametroLote(
                chave="ep_ev",
                rotulo="Ep de Spano (eV)",
                tipo="float",
                padrao=0.18,
                min_val=0.01,
                step=0.01,
                formato="%.3f",
            ),
            ParametroLote(
                chave="leitura_a0",
                rotulo="Leitura de A₀₋₀ e A₀₋₁",
                tipo="select",
                padrao="exato",
                opcoes=("exato", "maximo_local"),
                rotulos_opcoes={
                    "exato": "Valor exato nos λ informados",
                    "maximo_local": "Máximo local (±6 nm)",
                },
            ),
            ParametroLote(
                chave="transicao",
                rotulo="Transição do Tauc plot",
                tipo="select",
                padrao="direta_permitida",
                opcoes=tuple(UV_ROTULO_TRANSICAO.keys()),
                rotulos_opcoes=UV_ROTULO_TRANSICAO,
            ),
            ParametroLote(
                chave="modo_ajuste",
                rotulo="Janela do ajuste linear",
                tipo="select",
                padrao="automatico",
                opcoes=tuple(UV_ROTULO_AJUSTE.keys()),
                rotulos_opcoes=UV_ROTULO_AJUSTE,
            ),
            ParametroLote(
                chave="modo_base",
                rotulo="Extrapolação do Eg",
                tipo="select",
                padrao="classico",
                opcoes=tuple(UV_ROTULO_BASE.keys()),
                rotulos_opcoes=UV_ROTULO_BASE,
            ),
            ParametroLote(
                chave="usar_espessura",
                rotulo="Informar a espessura do filme (α em cm⁻¹)",
                tipo="bool",
                padrao=False,
            ),
            ParametroLote(
                chave="espessura_nm",
                rotulo="Espessura (nm)",
                tipo="float",
                padrao=100.0,
                min_val=1.0,
                step=5.0,
                visivel_se=("usar_espessura", True),
            ),
        ),
        ordem=float(ORDER),
    )


def aplicar_config_series_uv(
    catalogo_espectros: Sequence[Mapping[str, Any]],
    nomes_canonicos_cat: Sequence[str],
    indices_sel: Sequence[int],
    cfg_series: Sequence[Mapping[str, str]],
) -> List[Dict[str, Any]]:
    """
    Aplica ordem, rótulos de legenda e cores sobre os espectros selecionados do catálogo
    sem mutar os nomes canônicos nem os nomes dos arquivos originais (`origem`).
    """
    por_nome: Dict[str, Tuple[int, Mapping[str, Any]]] = {}
    for idx_esp in indices_sel:
        if 0 <= int(idx_esp) < len(catalogo_espectros) and int(idx_esp) < len(nomes_canonicos_cat):
            idx_int = int(idx_esp)
            nome_can = str(nomes_canonicos_cat[idx_int])
            if nome_can and nome_can not in por_nome:
                por_nome[nome_can] = (idx_int, catalogo_espectros[idx_int])

    resultado: List[Dict[str, Any]] = []
    for serie_cfg in cfg_series or ():
        nome_can = str(serie_cfg.get("nome_original") or "")
        if nome_can not in por_nome:
            continue
        idx_int, esp = por_nome[nome_can]
        resultado.append(
            {
                "idx_catalogo": idx_int,
                "nome_canonico": nome_can,
                "nome_original": str(esp.get("nome", nome_can)),
                "origem": str(esp.get("origem", "")),
                "label": str(serie_cfg.get("rotulo") or nome_can),
                "color": str(serie_cfg.get("cor") or "#000000"),
                "esp": esp,
            }
        )
    return resultado


def _normalizar_cor_hex(cor: Any, fallback: str = "#1f77b4") -> str:
    return normalizar_cor_hex(cor, fallback=fallback, maiusculas=False)


def _id_espectro_uv(esp: Dict[str, Any], ocorr: int) -> str:
    df_e = esp["df"]
    wl0 = float(df_e["wl"].iloc[0]) if not df_e.empty else 0.0
    wl1 = float(df_e["wl"].iloc[-1]) if not df_e.empty else 0.0
    raw = f"{esp.get('origem', '')}|{esp.get('nome', '')}|{len(df_e)}|{wl0:.4f}|{wl1:.4f}|{ocorr}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def _digest_espectro_uv(wl: Sequence[float], abs_real: Sequence[float]) -> str:
    """Hash determinístico dos vetores numéricos (λ, A) de um espectro UV-Vis."""
    wl_arr = np.ascontiguousarray(np.asarray(wl, dtype=np.float64))
    abs_arr = np.ascontiguousarray(np.asarray(abs_real, dtype=np.float64))
    return hashlib.sha1(wl_arr.tobytes() + b"\x00" + abs_arr.tobytes()).hexdigest()[:12]


def _assinatura_editor_bl_uv(
    espectros_proc: Sequence[Mapping[str, Any]],
    *,
    modo_wl_bl: str,
    wl_ref_bl: float,
    wl_min: float,
    wl_max: float,
    subtrair_offset: bool,
) -> str:
    """Assinatura determinística para recriar o editor Beer–Lambert quando espectros ou offset mudam."""
    partes = [
        f"{sp.get('nome_canonico', sp['label'])}:{sp['label']}:{_digest_espectro_uv(sp['wl'], sp['abs_real'])}"
        for sp in espectros_proc
    ] + [modo_wl_bl, f"{wl_ref_bl:.3f}", f"{wl_min:.2f}", f"{wl_max:.2f}", str(bool(subtrair_offset))]
    return hashlib.sha1("|".join(partes).encode("utf-8")).hexdigest()[:10]


def _assinatura_pacote_zip_uv(
    espectros_proc: Sequence[Mapping[str, Any]],
    *,
    wl_min: float,
    wl_max: float,
    subtrair_offset: bool,
    modo_norm_id: str,
    marcar_vibronicas: bool,
    busca_local_vib: str,
    wl_00: float,
    wl_01: float,
    ep_spano_ev: float,
    sp_alvo: Mapping[str, Any],
    tipo_transicao: str,
    modo_ajuste_eg: str,
    modo_base_tauc: str,
    usar_espessura: bool,
    espessura_nm: Optional[float],
    sobrepor_todas_tauc: bool,
    e_plot_min: float,
    e_plot_max: float,
    e_busca_min: float,
    e_busca_max: float,
    e_fit_1: float,
    e_fit_2: float,
    e_base_1: float,
    e_base_2: float,
    ativar_derivada: bool,
    suav_janela: Any,
    ativar_beer_lambert: bool,
    assinatura_bl: Any,
    opcoes_parser: Optional[OpcoesParser],
    cfg_efetivo: Mapping[str, Any],
    idioma: str = DEFAULT_LOCALE,
) -> str:
    """Calcula assinatura completa do pacote `.zip` UV-Vis, incluindo dados, origem e parser."""
    opts_parser_tup = (opcoes_parser or OpcoesParser()).to_cache_tuple()
    partes = [
        "|".join(
            [
                str(sp.get("nome_canonico", "")),
                str(sp.get("label", "")),
                str(sp.get("color", "")),
                str(sp.get("origem", "")),
                _digest_espectro_uv(sp["wl"], sp["abs_real"]),
            ]
        )
        for sp in espectros_proc
    ] + [
        repr(opts_parser_tup),
        str(wl_min),
        str(wl_max),
        str(bool(subtrair_offset)),
        str(modo_norm_id),
        str(bool(marcar_vibronicas)),
        str(busca_local_vib),
        str(wl_00),
        str(wl_01),
        str(ep_spano_ev),
        str(sp_alvo.get("nome_canonico", "")),
        str(sp_alvo.get("label", "")),
        str(tipo_transicao),
        str(modo_ajuste_eg),
        str(modo_base_tauc),
        str(bool(usar_espessura)),
        str(espessura_nm),
        str(bool(sobrepor_todas_tauc)),
        f"{e_plot_min:.3f}_{e_plot_max:.3f}",
        f"{e_busca_min:.3f}_{e_busca_max:.3f}",
        f"{e_fit_1:.3f}_{e_fit_2:.3f}",
        f"{e_base_1:.3f}_{e_base_2:.3f}",
        str(bool(ativar_derivada)),
        str(suav_janela),
        str(bool(ativar_beer_lambert)),
        str(assinatura_bl),
        str(cfg_efetivo.get("preset_id")),
        str(cfg_efetivo.get("palette_id")),
        str(cfg_efetivo.get("export_fmt")),
        str(cfg_efetivo.get("export_dpi")),
        str(cfg_efetivo.get("csv_br")),
        str(cfg_efetivo.get("usar_virgula")),
        str(cfg_efetivo.get("fig_w")),
        str(cfg_efetivo.get("fig_h")),
        str(cfg_efetivo.get("font_family")),
        str(cfg_efetivo.get("font_labels")),
        str(cfg_efetivo.get("font_ticks")),
        str(cfg_efetivo.get("font_legend")),
        str(cfg_efetivo.get("spine_lw")),
        str(cfg_efetivo.get("tick_dir")),
        str(cfg_efetivo.get("ticks_top_right")),
        str(cfg_efetivo.get("minor_ticks")),
        str(cfg_efetivo.get("grid_style")),
        str(cfg_efetivo.get("transparent_bg")),
        str(cfg_efetivo.get("line_width")),
        str(cfg_efetivo.get("marker_size")),
        str(idioma),
    ]
    return hashlib.sha1("|".join(partes).encode("utf-8")).hexdigest()[:12]


def _podar_estado_uv(
    estado: Any,
    *,
    sig_cat_ativa: Optional[str] = None,
    sig_bl_ativa: Optional[str] = None,
    podar_cat: bool = False,
    podar_bl: bool = False,
    limpar_series: bool = False,
    store: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Remove chaves órfãs de seleção/editor/legado UV-Vis e limpa o controle de séries quando vazio."""
    st_state = st.session_state if store is None else store
    removidas = 0

    chave_sel_atual = estado.key("sel_specs", sig_cat_ativa) if sig_cat_ativa else None
    chave_bl_atual = estado.key("bl_editor", sig_bl_ativa) if sig_bl_ativa else None
    pref_sel = estado.key("sel_specs") + "_"
    pref_bl = estado.key("bl_editor") + "_"
    pref_lbl = estado.key("lbl") + "_"
    pref_cor = estado.key("cor") + "_"
    chave_tauc_leg = estado.key("tauc_sample_lbl")
    chave_tauc_can = estado.key("tauc_sample_can")

    for k in list(st_state.keys()):
        if not isinstance(k, str):
            continue
        if (podar_cat or limpar_series) and k.startswith(pref_sel):
            if chave_sel_atual is None or k != chave_sel_atual:
                del st_state[k]
                removidas += 1
        elif (podar_bl or limpar_series) and k.startswith(pref_bl):
            if limpar_series or chave_bl_atual is None or k != chave_bl_atual:
                del st_state[k]
                removidas += 1
        elif k.startswith(pref_lbl) or k.startswith(pref_cor) or k == chave_tauc_leg:
            del st_state[k]
            removidas += 1

    if limpar_series:
        removidas += limpar_estado_controle_series(_KEY_SERIES_UV, estado=st_state)
        for k_limpa in (
            chave_tauc_can,
            estado.key("cache_zip"),
            estado.key("zip_cache"),
            estado.key("bl_unid"),
        ):
            if k_limpa in st_state:
                del st_state[k_limpa]
                removidas += 1
    return removidas


def _slider_intervalo_seguro(
    container: Any,
    label: str,
    *,
    min_value: float,
    max_value: float,
    default_value: Tuple[float, float],
    step: float,
    key: str,
    tol_min: float = 1e-3,
) -> Tuple[float, float]:
    lo = float(min_value)
    hi = float(max_value)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + tol_min:
        container.caption(f"{label}: {lo:.2f}")
        return lo, max(lo, hi)

    step_ef = min(float(step), max((hi - lo) / 2.0, tol_min))
    d0 = float(min(max(default_value[0], lo), hi))
    d1 = float(min(max(default_value[1], lo), hi))
    if d1 <= d0 + step_ef * 0.5:
        d0, d1 = lo, hi

    if key in st.session_state:
        prev = st.session_state[key]
        val_clamped = (d0, d1)
        if isinstance(prev, (tuple, list)) and len(prev) == 2:
            try:
                p0, p1 = float(prev[0]), float(prev[1])
                if np.isfinite(p0) and np.isfinite(p1):
                    c0 = float(min(max(p0, lo), hi))
                    c1 = float(min(max(p1, lo), hi))
                    if c1 > c0 + step_ef * 0.5:
                        val_clamped = (c0, c1)
            except (TypeError, ValueError):
                pass
        st.session_state[key] = val_clamped
        val = container.slider(
            label,
            min_value=lo,
            max_value=hi,
            step=step_ef,
            key=key,
        )
    else:
        val = container.slider(
            label,
            min_value=lo,
            max_value=hi,
            value=(d0, d1),
            step=step_ef,
            key=key,
        )
    return float(val[0]), float(val[1])


def _number_input_seguro(
    container: Any,
    label: str,
    *,
    min_value: float,
    max_value: float,
    default_value: float,
    step: float,
    key: str,
    format: Optional[str] = None,
    help: Optional[str] = None,
    disabled: bool = False,
) -> float:
    lo = float(min_value)
    hi = float(max_value)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        hi = lo + max(float(step), 1.0)
        disabled = True

    val_def = float(min(max(default_value, lo), hi))
    kwargs_ni: Dict[str, Any] = {
        "min_value": lo,
        "max_value": hi,
        "step": float(step),
        "key": key,
        "disabled": disabled,
    }
    if format is not None:
        kwargs_ni["format"] = format
    if help is not None:
        kwargs_ni["help"] = help

    if key in st.session_state:
        try:
            prev = float(st.session_state[key])
            st.session_state[key] = float(min(max(prev, lo), hi)) if np.isfinite(prev) else val_def
        except (TypeError, ValueError):
            st.session_state[key] = val_def
    else:
        kwargs_ni["value"] = val_def

    return float(container.number_input(label, **kwargs_ni))


def _tr(chave_tr: str, **kwargs: Any) -> str:
    idioma = st.session_state.get("idioma", DEFAULT_LOCALE)
    return t(f"addons.uvvis.{chave_tr}", lang=idioma, **kwargs)


def _render_aba_derivada_uv(
    *,
    estado: Any,
    espectros_proc: List[Dict[str, Any]],
    cfg_efetivo: Dict[str, Any],
    wl_min: float,
    wl_max: float,
    usar_virgula: bool,
) -> Optional[Dict[str, Any]]:
    st.markdown(f"#### {_tr('titulo_aba_derivada')}")
    dc1, dc2 = st.columns([1.2, 1.8])
    suav_janela = int(
        dc1.select_slider(
            _tr("slider_suavizacao_sg"),
            options=[0, 5, 7, 9, 11, 15, 21],
            value=0,
            key=estado.key("deriv_win"),
        )
    )
    dc2.caption(_tr("caption_derivada"))

    series_deriv: List[Dict[str, Any]] = []
    linhas_resumo: List[Dict[str, Any]] = []
    frames_csv: List[pd.DataFrame] = []

    for sp in espectros_proc:
        res_d = executar_com_aviso_ui(
            calcular_derivada_espectral,
            sp["wl"],
            sp["abs_real"],
            suavizar_janela=suav_janela,
            contexto=_tr("ctx_derivada_espectro", amostra=sp["label"]),
            fallback=None,
        )
        if res_d is None:
            continue
        series_deriv.append(
            {
                "label": sp["label"],
                "color": sp["color"],
                "wl": res_d["wl"],
                "da_dl": res_d["da_dl"],
            }
        )
        picos_fin = [float(v) for v in res_d["cruzamentos_pico_nm"] if np.isfinite(v)]
        picos_txt = ", ".join(f"{v:.1f}" for v in picos_fin[:5]) or "—"
        wl_inf_pos = float(res_d["wl_inflexao_pos_nm"])
        wl_inf_neg = float(res_d["wl_inflexao_neg_nm"])
        max_d_v = float(res_d["max_derivada"])
        min_d_v = float(res_d["min_derivada"])
        linhas_resumo.append(
            {
                "Amostra": sp["label"],
                "λ inflexão + (nm)": round(wl_inf_pos, 1) if np.isfinite(wl_inf_pos) else np.nan,
                "máx dA/dλ (nm⁻¹)": round(max_d_v, 5) if np.isfinite(max_d_v) else np.nan,
                "λ inflexão - (nm)": round(wl_inf_neg, 1) if np.isfinite(wl_inf_neg) else np.nan,
                "mín dA/dλ (nm⁻¹)": round(min_d_v, 5) if np.isfinite(min_d_v) else np.nan,
                "Cruzamentos 0 (+→-) (nm)": picos_txt,
            }
        )
        frames_csv.append(
            pd.DataFrame(
                {
                    "Amostra": sp["label"],
                    "Wavelength_nm": res_d["wl"],
                    "Abs_suavizada": res_d["abs_suavizada"],
                    "dA_dlambda_nm_inv": res_d["da_dl"],
                }
            )
        )

    if not series_deriv:
        msg_aviso(_tr("aviso_derivada_indisponivel"))
        return None

    def _gerar_fig_deriv() -> Figure:
        fig_loc = plotar_derivada_uvvis(
            series_deriv,
            cfg_efetivo,
            wl_min=wl_min,
            wl_max=wl_max,
        )
        if fig_loc.axes:
            ax_loc = fig_loc.axes[0]
            ax_loc.set_xlabel(_tr("plot_wl_xlabel"), fontsize=ax_loc.xaxis.label.get_fontsize(), labelpad=6)
            ax_loc.set_ylabel(_tr("plot_deriv_ylabel"), fontsize=ax_loc.yaxis.label.get_fontsize(), labelpad=6)
            fig_loc.tight_layout()
        return fig_loc

    fig_d = executar_com_aviso_ui(
        _gerar_fig_deriv,
        contexto=_tr("ctx_fig_derivada"),
        fallback=None,
    )
    if fig_d is None:
        return None

    df_res_d = pd.DataFrame(linhas_resumo)
    df_csv_d = pd.concat(frames_csv, ignore_index=True)

    try:
        cg, cm = st.columns([1.95, 1.35])
        with cg:
            st.pyplot(fig_d)
            botao_download_figura(fig_d, "Derivada_Espectral_UVVis", cfg_efetivo, estado.key("deriv_fig"))
        with cm:
            st.dataframe(
                df_res_d,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Amostra": _tr("col_amostra"),
                    "λ inflexão + (nm)": _tr("col_wl_inflexao_pos"),
                    "máx dA/dλ (nm⁻¹)": _tr("col_max_deriv"),
                    "λ inflexão - (nm)": _tr("col_wl_inflexao_neg"),
                    "mín dA/dλ (nm⁻¹)": _tr("col_min_deriv"),
                    "Cruzamentos 0 (+→-) (nm)": _tr("col_cruzamentos_zero"),
                },
            )
            if series_deriv and linhas_resumo:
                r0 = linhas_resumo[0]
                v_inf_p = float(r0["λ inflexão + (nm)"])
                v_inf_n = float(r0["λ inflexão - (nm)"])
                txt_p = fmt_num(v_inf_p, 1, usar_virgula) if np.isfinite(v_inf_p) else "—"
                txt_n = fmt_num(v_inf_n, 1, usar_virgula) if np.isfinite(v_inf_n) else "—"
                st.caption(
                    _tr(
                        "caption_primeiro_espectro_deriv",
                        amostra=r0["Amostra"],
                        wl_pos=txt_p,
                        wl_neg=txt_n,
                    )
                )
            botao_download_csv(
                df_csv_d,
                "Derivada_Espectral_dA_dlambda",
                cfg_efetivo,
                estado.key("deriv_csv"),
                label=_tr("btn_dl_deriv_csv"),
            )
    finally:
        plt.close(fig_d)

    return {
        "construtor_fig": _gerar_fig_deriv,
        "df_curva": df_csv_d,
        "df_resumo": df_res_d,
        "suav_janela": suav_janela,
    }


def _render_aba_beer_lambert_uv(
    *,
    estado: Any,
    espectros_proc: List[Dict[str, Any]],
    cfg_efetivo: Dict[str, Any],
    wl_min: float,
    wl_max: float,
    usar_virgula: bool,
    subtrair_offset: bool = False,
) -> Optional[Dict[str, Any]]:
    st.markdown(f"#### {_tr('titulo_aba_beer_lambert')}")
    st.caption(_tr("caption_beer_lambert"))

    bc1, bc2, bc3, bc4 = st.columns([1.25, 1.0, 0.9, 1.0])
    opcoes_bl_modo = ["Comprimento de onda fixo λ_ref (nm)", "Pico máximo individual (A_máx)"]
    rotulos_bl_modo = {
        opcoes_bl_modo[0]: _tr("bl_modo_fixo"),
        opcoes_bl_modo[1]: _tr("bl_modo_pico"),
    }
    modo_wl_bl = bc1.selectbox(
        _tr("bl_criterio_label"),
        opcoes_bl_modo,
        index=obter_indice_opcao_sessao(st.session_state, "uvvis", "bl_modo_wl", opcoes_bl_modo, 0),
        format_func=lambda k: rotulos_bl_modo.get(k, k),
        key=estado.key("bl_modo_wl"),
    )
    wl_ref_cand = float(espectros_proc[0]["metricas_registro"]["lambda_max"])
    wl_ref_default = wl_ref_cand if np.isfinite(wl_ref_cand) else float(0.5 * (wl_min + wl_max))
    wl_ref_bl = _number_input_seguro(
        bc2,
        "λ_ref (nm)",
        min_value=float(wl_min),
        max_value=float(wl_max),
        default_value=wl_ref_default,
        step=1.0,
        disabled=modo_wl_bl.startswith("Pico máximo"),
        key=estado.key("bl_wl_ref"),
    )
    caminho_cm = float(
        bc3.number_input(
            _tr("bl_caminho_optico_label"),
            min_value=1e-4,
            max_value=100.0,
            value=float(
                obter_numero_sessao(
                    st.session_state,
                    "uvvis",
                    "bl_ell",
                    1.0,
                    min_val=1e-4,
                    max_val=100.0,
                    tipo=float,
                )
            ),
            step=0.1,
            key=estado.key("bl_ell"),
        )
    )
    forcar_orig = bc4.checkbox(
        _tr("bl_forcar_origem_label"),
        value=obter_bool_sessao(st.session_state, "uvvis", "bl_orig", False),
        key=estado.key("bl_orig"),
    )
    salvar_param_sessao(st.session_state, "uvvis", "bl_modo_wl", str(modo_wl_bl))
    salvar_param_sessao(st.session_state, "uvvis", "bl_ell", caminho_cm)
    salvar_param_sessao(st.session_state, "uvvis", "bl_orig", bool(forcar_orig))

    unidades_inf = [
        inferir_valor_serie_uvvis(sp["label"])[1]
        or inferir_valor_serie_uvvis(sp.get("nome_canonico") or sp.get("nome_original") or "")[1]
        for sp in espectros_proc
    ]
    unid_ua_atual = _tr("unidade_ua")
    unid_sug = next((u for u in unidades_inf if u), unid_ua_atual)
    chave_bl_unid = estado.key("bl_unid")
    if chave_bl_unid in st.session_state and str(st.session_state[chave_bl_unid]) in (
        t("addons.uvvis.unidade_ua", lang="pt_br"),
        t("addons.uvvis.unidade_ua", lang="en"),
    ):
        st.session_state[chave_bl_unid] = unid_ua_atual
    unid_conc = st.text_input(
        _tr("bl_unid_label"),
        value=unid_sug,
        key=chave_bl_unid,
    )

    linhas_iniciais = []
    for sp in espectros_proc:
        val_inf, _ = inferir_valor_serie_uvvis(sp["label"])
        if val_inf is None:
            val_inf, _ = inferir_valor_serie_uvvis(
                sp.get("nome_canonico") or sp.get("nome_original") or ""
            )
        wl_sp_raw = np.asarray(sp["wl"], dtype=float)
        ab_sp_raw = np.asarray(sp["abs_real"], dtype=float)
        mask_sp = np.isfinite(wl_sp_raw) & np.isfinite(ab_sp_raw)
        wl_sp = wl_sp_raw[mask_sp]
        ab_sp = ab_sp_raw[mask_sp]
        if len(wl_sp) >= 2 and np.any(np.diff(wl_sp) < 0.0):
            ord_sp = np.argsort(wl_sp, kind="mergesort")
            wl_sp = wl_sp[ord_sp]
            ab_sp = ab_sp[ord_sp]
        if modo_wl_bl.startswith("Pico máximo"):
            abs_val = float(np.max(ab_sp)) if len(ab_sp) >= 1 else np.nan
        elif len(wl_sp) >= 1 and float(wl_sp[0]) <= wl_ref_bl <= float(wl_sp[-1]):
            abs_val = float(np.interp(wl_ref_bl, wl_sp, ab_sp))
        else:
            abs_val = np.nan
        linhas_iniciais.append(
            {
                "Incluir": True,
                "Amostra": sp["label"],
                "Valor_Serie": float(val_inf) if val_inf is not None else np.nan,
                "Absorbancia": round(abs_val, 5) if np.isfinite(abs_val) else np.nan,
            }
        )

    sig_bl = _assinatura_editor_bl_uv(
        espectros_proc,
        modo_wl_bl=modo_wl_bl,
        wl_ref_bl=wl_ref_bl,
        wl_min=wl_min,
        wl_max=wl_max,
        subtrair_offset=subtrair_offset,
    )
    _podar_estado_uv(estado, sig_bl_ativa=sig_bl, podar_bl=True)

    df_bl_edit = st.data_editor(
        pd.DataFrame(linhas_iniciais),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Incluir": st.column_config.CheckboxColumn(_tr("col_bl_incluir")),
            "Amostra": st.column_config.TextColumn(_tr("col_amostra"), disabled=True),
            "Valor_Serie": st.column_config.NumberColumn(_tr("col_bl_valor_serie"), format="%.6g"),
            "Absorbancia": st.column_config.NumberColumn(_tr("col_bl_absorbancia"), format="%.5f"),
        },
        key=estado.key("bl_editor", sig_bl),
    )

    df_validos = df_bl_edit[df_bl_edit["Incluir"]].copy()
    df_validos["Valor_Serie"] = pd.to_numeric(df_validos["Valor_Serie"], errors="coerce")
    df_validos["Absorbancia"] = pd.to_numeric(df_validos["Absorbancia"], errors="coerce")
    df_validos = df_validos.dropna(subset=["Valor_Serie", "Absorbancia"])

    if len(df_validos) < 2 or float(np.ptp(df_validos["Valor_Serie"].to_numpy(dtype=float))) <= 1e-15:
        st.info(_tr("info_bl_min_pontos"))
        return None

    res_bl = executar_com_aviso_ui(
        analisar_beer_lambert,
        df_validos["Valor_Serie"].to_numpy(dtype=float),
        df_validos["Absorbancia"].to_numpy(dtype=float),
        caminho_optico_cm=caminho_cm,
        forcar_origem=forcar_orig,
        contexto=_tr("ctx_regressao_bl"),
        fallback=None,
    )
    if res_bl is None:
        return None

    wl_rot = _tr("bl_wl_max_individual") if modo_wl_bl.startswith("Pico máximo") else f"{wl_ref_bl:.0f} nm"

    def _gerar_fig_bl() -> Figure:
        fig_loc = plotar_beer_lambert(
            res_bl,
            cfg_efetivo,
            unidade_conc=unid_conc,
            wl_ref_label=wl_rot,
        )
        if fig_loc.axes:
            ax_loc = fig_loc.axes[0]
            unid_limpa = str(unid_conc or "").strip()
            xlabel_bl = (
                _tr("plot_bl_xlabel_unid", unid=unid_limpa)
                if unid_limpa
                else _tr("plot_bl_xlabel_sem_unid")
            )
            ax_loc.set_xlabel(xlabel_bl, fontsize=ax_loc.xaxis.label.get_fontsize(), labelpad=6)
            ax_loc.set_ylabel(_tr("plot_abs_ylabel"), fontsize=ax_loc.yaxis.label.get_fontsize(), labelpad=6)
            if len(ax_loc.lines) >= 2:
                ax_loc.lines[0].set_label(_tr("plot_bl_label_pts", wl_ref=wl_rot))
                ax_loc.lines[1].set_label(_tr("plot_bl_label_fit"))
            legenda_origin(ax_loc, cfg_efetivo, loc="lower right")
            fig_loc.tight_layout()
        return fig_loc

    fig_bl = executar_com_aviso_ui(
        _gerar_fig_bl,
        contexto=_tr("ctx_fig_bl"),
        fallback=None,
    )
    if fig_bl is None:
        return None

    col_serie_csv = f"Valor_Serie ({unid_conc or unid_ua_atual})"
    df_bl_csv = pd.DataFrame(
        {
            col_serie_csv: res_bl["c_ordenado"],
            "Absorbancia_Medida": res_bl["a_ordenado"],
            "Absorbancia_Ajustada": res_bl["a_fit_ordenado"],
            "Residuo": res_bl["residuos"],
        }
    )

    try:
        cg, cm = st.columns([1.85, 1.35])
        with cg:
            st.pyplot(fig_bl)
            botao_download_figura(fig_bl, "Beer_Lambert_UVVis", cfg_efetivo, estado.key("bl_fig"))
        with cm:
            sl_bl = float(res_bl["slope"])
            ep_bl = float(res_bl["eps_efetivo"])
            r2_bl = float(res_bl["r2"])
            rm_bl = float(res_bl["rmse"])
            st.metric(_tr("metrica_bl_inclinacao"), fmt_cientifico(sl_bl, 3, None, usar_virgula) if np.isfinite(sl_bl) else "—")
            st.metric(_tr("metrica_bl_eps_efetivo"), fmt_cientifico(ep_bl, 3, None, usar_virgula) if np.isfinite(ep_bl) else "—")
            st.metric(_tr("metrica_bl_r2"), fmt_num(r2_bl, 5, usar_virgula) if np.isfinite(r2_bl) else "—")
            st.metric(_tr("metrica_bl_rmse"), fmt_cientifico(rm_bl, 3, None, usar_virgula) if np.isfinite(rm_bl) else "—")
            st.dataframe(
                df_bl_csv,
                use_container_width=True,
                hide_index=True,
                column_config={
                    col_serie_csv: _tr("col_bl_serie_csv", unid=unid_conc or unid_ua_atual),
                    "Absorbancia_Medida": _tr("col_bl_abs_medida"),
                    "Absorbancia_Ajustada": _tr("col_bl_abs_ajustada"),
                    "Residuo": _tr("col_bl_residuo"),
                },
            )
            botao_download_csv(
                df_bl_csv,
                "Beer_Lambert_UVVis",
                cfg_efetivo,
                estado.key("bl_csv"),
                label=_tr("btn_dl_bl_csv"),
            )
    finally:
        plt.close(fig_bl)

    assinatura_bl = f"{sig_bl}|{caminho_cm:.4f}|{forcar_orig}|{unid_conc}|{res_bl['slope']:.6g}|{res_bl['r2']:.6g}"
    return {
        "construtor_fig": _gerar_fig_bl,
        "df_curva": df_bl_csv,
        "res_bl": res_bl,
        "assinatura_bl": assinatura_bl,
    }


def _render_corpo(cfg_plot: dict, coletor: ColetorResultados) -> None:
    estado = namespace_estado("uv")

    cabecalho_secao(_tr("cabecalho_titulo"))

    entrada = painel_entrada(
        "uv",
        _tr("uploader_label"),
        tipos=None,
        multiplos=True,
        key_uploader="uv_uploader",
    )

    if entrada.vazia:
        _podar_estado_uv(estado, limpar_series=True)
        msg_sem_dados(_tr("sem_dados_msg"))
        return

    catalogo_espectros: List[Dict[str, Any]] = []
    for lido in ler_arquivos(entrada, carregar_espectros_uvvis_seguro, nome_kwarg="nome_arquivo"):
        lista_esp, _meta_uv = lido.resultado
        catalogo_espectros.extend(lista_esp)

    if not catalogo_espectros:
        _podar_estado_uv(estado, limpar_series=True)
        return

    nomes_canonicos_cat = desambiguar_rotulos_uvvis(
        [str(e["nome"]) for e in catalogo_espectros],
        [str(e["origem"]) for e in catalogo_espectros],
    )

    vistos_cat: Dict[Tuple[str, str], int] = {}
    ids_catalogo: List[str] = []
    for esp_raw in catalogo_espectros:
        chave_cat = (str(esp_raw.get("origem", "")), str(esp_raw.get("nome", "")))
        ocorr = vistos_cat.get(chave_cat, 0) + 1
        vistos_cat[chave_cat] = ocorr
        ids_catalogo.append(_id_espectro_uv(esp_raw, ocorr))
    sig_cat = hashlib.sha1("|".join(ids_catalogo).encode("utf-8")).hexdigest()[:10]

    wl_cat_min = float(np.floor(min(float(e["df"]["wl"].min()) for e in catalogo_espectros)))
    wl_cat_max = float(np.ceil(max(float(e["df"]["wl"].max()) for e in catalogo_espectros)))
    wl_def_min = max(wl_cat_min, 350.0)
    wl_def_max = min(wl_cat_max, 900.0)
    if wl_def_max <= wl_def_min + 1.0:
        wl_def_min, wl_def_max = wl_cat_min, wl_cat_max

    with st.expander(_tr("expander_config"), expanded=True):
        nomes_originais = [
            f"{i + 1}. {e['nome']} ({e['origem']})" for i, e in enumerate(catalogo_espectros)
        ]
        indices_sel = st.multiselect(
            _tr("sel_espectros_label"),
            options=list(range(len(catalogo_espectros))),
            default=list(range(len(catalogo_espectros))),
            format_func=lambda i: nomes_originais[i],
            key=estado.key("sel_specs", sig_cat),
        )

        u1, u2, u3, u4 = st.columns(4)
        wl_min, wl_max = _slider_intervalo_seguro(
            u1,
            _tr("slider_wl_label"),
            min_value=wl_cat_min,
            max_value=wl_cat_max,
            default_value=(wl_def_min, wl_def_max),
            step=1.0,
            key=estado.key("wl_range"),
        )
        subtrair_offset = u2.checkbox(
            _tr("chk_subtrair_offset"),
            value=obter_bool_sessao(st.session_state, "uvvis", "sub_off", False),
            help=_tr("help_subtrair_offset"),
            key=estado.key("sub_off"),
        )
        opcoes_norm_uv = list(_OPCOES_NORM_UV.keys())
        rotulos_norm_uv = {
            "Nenhuma (Absorbância Bruta)": _tr("norm_nenhuma"),
            "Pico Máximo (Abs / Abs_máx)": _tr("norm_pico"),
            "Min–Max (0 a 1)": _tr("norm_minmax"),
        }
        modo_norm_label = u3.selectbox(
            _tr("modo_norm_label"),
            options=opcoes_norm_uv,
            index=obter_indice_opcao_sessao(st.session_state, "uvvis", "modo_norm", opcoes_norm_uv, 0),
            format_func=lambda k: rotulos_norm_uv.get(k, k),
            key=estado.key("modo_norm"),
        )
        modo_norm_id = _OPCOES_NORM_UV[modo_norm_label]
        marcar_vibronicas = u4.checkbox(
            _tr("chk_marcar_vibronicas"),
            value=True,
            key=estado.key("mk_vib"),
        )

        u5, u6, u7, u8 = st.columns(4)
        wl_00 = float(
            u5.number_input(
                _tr("wl_00_label"),
                400.0,
                1200.0,
                float(obter_numero_sessao(st.session_state, "uvvis", "wl00", 605.0, min_val=400.0, max_val=1200.0, tipo=float)),
                step=1.0,
                help=_tr("help_wl_00"),
                key=estado.key("wl00"),
            )
        )
        wl_01 = float(
            u6.number_input(
                _tr("wl_01_label"),
                350.0,
                1100.0,
                float(obter_numero_sessao(st.session_state, "uvvis", "wl01", 555.0, min_val=350.0, max_val=1100.0, tipo=float)),
                step=1.0,
                help=_tr("help_wl_01"),
                key=estado.key("wl01"),
            )
        )
        opcoes_modo_vib = ["Valor exato nos λ informados", "Máximo local (±6 nm) em torno de λ"]
        rotulos_modo_vib = {
            opcoes_modo_vib[0]: _tr("vib_exato"),
            opcoes_modo_vib[1]: _tr("vib_maximo_local"),
        }
        busca_local_vib = u7.selectbox(
            _tr("modo_vib_label"),
            opcoes_modo_vib,
            index=obter_indice_opcao_sessao(st.session_state, "uvvis", "modo_vib", opcoes_modo_vib, 0),
            format_func=lambda k: rotulos_modo_vib.get(k, k),
            key=estado.key("modo_vib"),
        )
        ep_spano_ev = float(
            u8.number_input(
                _tr("ep_spano_label"),
                0.140,
                0.220,
                float(obter_numero_sessao(st.session_state, "uvvis", "ep_ev", 0.180, min_val=0.140, max_val=0.220, tipo=float)),
                step=0.005,
                format="%.3f",
                help=_tr("help_ep_spano"),
                key=estado.key("ep_ev"),
            )
        )
        salvar_param_sessao(st.session_state, "uvvis", "sub_off", bool(subtrair_offset))
        salvar_param_sessao(st.session_state, "uvvis", "modo_norm", str(modo_norm_label))
        salvar_param_sessao(st.session_state, "uvvis", "wl00", wl_00)
        salvar_param_sessao(st.session_state, "uvvis", "wl01", wl_01)
        salvar_param_sessao(st.session_state, "uvvis", "modo_vib", str(busca_local_vib))
        salvar_param_sessao(st.session_state, "uvvis", "ep_ev", ep_spano_ev)

        st.markdown(f"**{_tr('titulo_analises_opcionais')}**")
        op_uv1, op_uv2 = st.columns(2)
        ativar_derivada = op_uv1.checkbox(
            _tr("chk_ativar_derivada"),
            value=False,
            key=estado.key("ativ_deriv"),
        )
        ativar_beer_lambert = op_uv2.checkbox(
            _tr("chk_ativar_beer_lambert"),
            value=False,
            key=estado.key("ativ_bl"),
        )

        cfg_efetivo = seletor_preset_ui(cfg_plot, estado, mostrar_paleta=True)

    _podar_estado_uv(estado, sig_cat_ativa=sig_cat, podar_cat=True, limpar_series=False)
    usar_virgula = bool(cfg_efetivo.get("usar_virgula", True))

    if not indices_sel:
        _podar_estado_uv(estado, sig_cat_ativa=sig_cat, podar_cat=True, limpar_series=True)
        msg_sem_dados(_tr("sem_espectro_sel"))
        return

    nomes_sel_uv = [nomes_canonicos_cat[i] for i in indices_sel]
    cfg_series_uv = render_controle_series(
        nomes_sel_uv,
        cfg_efetivo,
        _KEY_SERIES_UV,
        titulo=_tr("titulo_controle_series"),
    )
    itens_uv_ord = aplicar_config_series_uv(
        catalogo_espectros,
        nomes_canonicos_cat,
        indices_sel,
        cfg_series_uv,
    )

    # Processar espectros selecionados na ordem configurada
    espectros_proc: List[Dict[str, Any]] = []
    resumo_uv = []
    avisos_saturacao: List[str] = []
    mapa_ylabel_norm = {
        "nenhuma": _tr("plot_abs_ylabel"),
        "pico": _tr("plot_abs_norm_pico_ylabel"),
        "minmax": _tr("plot_abs_norm_minmax_ylabel"),
    }
    ylabel_abs = mapa_ylabel_norm.get(modo_norm_id, _tr("plot_abs_ylabel"))

    for item_uv in itens_uv_ord:
        esp_raw = item_uv["esp"]
        df_win, _offset = preparar_espectro_uvvis(
            esp_raw["df"],
            wl_min=wl_min,
            wl_max=wl_max,
            subtrair_offset=subtrair_offset,
        )
        if len(df_win) < 2:
            continue

        x_w = df_win["wl"].to_numpy(dtype=float)
        y_abs_real = df_win["abs_corr"].to_numpy(dtype=float).copy()
        if not np.any(np.isfinite(y_abs_real)):
            continue
        y_plot, _ylabel_core = normalizar_espectro_uvvis(y_abs_real, modo_norm_id)

        # Extrair λ_máx, A0-0, A0-1 e largura de banda de éxcitons W de Spano sobre absorbância física real
        idx_max = int(np.argmax(y_abs_real))
        l_max = float(x_w[idx_max])
        e_pico_ev = HC_EV_NM / l_max if (np.isfinite(l_max) and l_max > 0.0) else np.nan
        diag_sat = detectar_saturacao_uvvis(x_w, y_abs_real)
        if diag_sat.get("saturado") and diag_sat.get("aviso"):
            avisos_saturacao.append(
                _tr(
                    "aviso_saturacao",
                    amostra=item_uv["label"],
                    n_pontos=int(diag_sat["n_pontos"]),
                    wl_ini=f"{float(diag_sat['wl_inicio_nm']):.1f}",
                    wl_fim=f"{float(diag_sat['wl_fim_nm']):.1f}",
                    abs_max=f"{float(diag_sat['abs_max']):.3f}",
                )
            )

        met_vib = extrair_metricas_vibronicas_uvvis(
            x_w,
            y_abs_real,
            wl_00=wl_00,
            wl_01=wl_01,
            busca_local=busca_local_vib.startswith("Máximo local"),
            tol_nm=6.0,
            ep_ev=ep_spano_ev,
        )
        a_00 = float(met_vib["a_00"])
        a_01 = float(met_vib["a_01"])
        razao_vib = float(met_vib["razao_00_01"])
        w_spano_mev = float(met_vib["w_spano"])
        status_spano = str(met_vib["regime"])

        lbl_curva = item_uv["label"]
        cor_curva = item_uv["color"]

        espectros_proc.append(
            {
                "nome_canonico": item_uv["nome_canonico"],
                "nome_original": item_uv["nome_original"],
                "label": lbl_curva,
                "color": cor_curva,
                "wl": x_w,
                "abs_real": y_abs_real,
                "abs_plot": y_plot,
                "origem": item_uv["origem"],
                "saturacao": diag_sat,
                "metricas_registro": {
                    "lambda_max": l_max,
                    "E_max": e_pico_ev,
                    "A00": a_00,
                    "A01": a_01,
                    "razao_A00_A01": razao_vib,
                    "W_Spano": w_spano_mev,
                    "regime": status_spano,
                },
            }
        )

        resumo_uv.append(
            {
                "Amostra": lbl_curva,
                "Arquivo": item_uv["origem"],
                "λ_máx (nm)": round(l_max, 1) if np.isfinite(l_max) else np.nan,
                "E_máx (eV)": round(e_pico_ev, 3) if np.isfinite(e_pico_ev) else np.nan,
                f"A₀₋₀ ({wl_00:.0f} nm)": round(a_00, 4) if np.isfinite(a_00) else np.nan,
                f"A₀₋₁ ({wl_01:.0f} nm)": round(a_01, 4) if np.isfinite(a_01) else np.nan,
                "Razão A₀₋₀ / A₀₋₁": round(razao_vib, 3) if np.isfinite(razao_vib) else np.nan,
                "W Spano (meV)": round(w_spano_mev, 1) if np.isfinite(w_spano_mev) else np.nan,
                "Regime Excitônico": status_spano,
            }
        )

    if not espectros_proc:
        estado.pop("cache_zip", None)
        estado.pop("bl_unid", None)
        msg_aviso(_tr("aviso_sem_dados_janela"))
        return

    tab_abs_lbl = _tr("aba_espectros_spano")
    tab_tauc_lbl = _tr("aba_tauc_eg")
    tab_deriv_lbl = _tr("aba_derivada")
    tab_bl_lbl = _tr("aba_beer_lambert")

    titulos_abas = [tab_abs_lbl, tab_tauc_lbl]
    if ativar_derivada:
        titulos_abas.append(tab_deriv_lbl)
    if ativar_beer_lambert:
        titulos_abas.append(tab_bl_lbl)

    abas = st.tabs(titulos_abas)
    sub_abs = abas[0]
    sub_tauc = abas[1]
    mapa_abas = dict(zip(titulos_abas, abas))

    # ==========================================================================
    # SUB-ABA 1: ESPECTRO UV-VIS + PARÂMETROS VIBRÔNICOS E W DE SPANO
    # ==========================================================================
    with sub_abs:
        def _gerar_fig_abs() -> Figure:
            return _plotar_espectros_uv(
                espectros_proc,
                cfg_efetivo,
                ylabel_abs=ylabel_abs,
                wl_min=wl_min,
                wl_max=wl_max,
                wl_00=wl_00,
                wl_01=wl_01,
                marcar_vibronicas=marcar_vibronicas,
                xlabel=_tr("plot_wl_xlabel"),
            )

        fig_uv = executar_com_aviso_ui(
            _gerar_fig_abs,
            contexto=_tr("ctx_fig_espectros"),
            fallback=None,
        )
        df_res_uv = pd.DataFrame(resumo_uv)
        mapa_regimes_ui = {
            "Agregado-H (Spano)": _tr("regime_agregado_h"),
            "Regime J-dominante (A₀₋₀ ≥ A₀₋₁)": _tr("regime_j_dominante"),
            "Fora da faixa espectral": _tr("regime_fora_faixa"),
            "Sinal insuficiente": _tr("regime_sinal_insuficiente"),
        }
        df_res_uv_vis = df_res_uv.copy()
        if "Regime Excitônico" in df_res_uv_vis.columns:
            df_res_uv_vis["Regime Excitônico"] = df_res_uv_vis["Regime Excitônico"].map(
                lambda x: mapa_regimes_ui.get(x, x)
            )
        cu1, cu2 = st.columns([1.95, 1.35])
        if fig_uv is not None:
            try:
                with cu1:
                    st.pyplot(fig_uv)
                    botao_download_figura(
                        fig_uv,
                        "Espectro_UV_Vis_Politiofenos",
                        cfg_efetivo,
                        estado.key("spec_fig"),
                    )
            finally:
                plt.close(fig_uv)
        with cu2:
            st.markdown(f"#### {_tr('titulo_ordem_cristalina')}")
            for av_sat in avisos_saturacao:
                msg_aviso(av_sat)
            st.dataframe(
                df_res_uv_vis,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Amostra": _tr("col_amostra"),
                    "Arquivo": _tr("col_arquivo"),
                    "λ_máx (nm)": _tr("col_lambda_max"),
                    "E_máx (eV)": _tr("col_e_max"),
                    "Razão A₀₋₀ / A₀₋₁": _tr("col_razao_vibronica"),
                    "W Spano (meV)": _tr("col_w_spano"),
                    "Regime Excitônico": _tr("col_regime_excitonico"),
                },
            )
            st.caption(_tr("caption_interpretacao_spano"))
            botao_download_csv(
                df_res_uv,
                "Parametros_Vibronicos_Spano_UVVis",
                cfg_efetivo,
                estado.key("vib_csv"),
                label=_tr("btn_dl_vib_csv"),
            )

    # ==========================================================================
    # SUB-ABA 2: TAUC PLOT COMPLETO E AJUSTE DE RETA TANGENTE PARA Eg (eV)
    # ==========================================================================
    opcoes_tauc_can = [sp["nome_canonico"] for sp in espectros_proc]
    mapa_tauc_sp = {sp["nome_canonico"]: sp for sp in espectros_proc}
    contagem_lbl_tauc: Dict[str, int] = {}
    for sp_t in espectros_proc:
        contagem_lbl_tauc[sp_t["label"]] = contagem_lbl_tauc.get(sp_t["label"], 0) + 1
    tipo_transicao = "Direta Permitida — (αhν)² [Padrão P3HT/P3DT]"
    modo_ajuste_eg = "Automático (Máxima Inflexão na Borda)"
    modo_base_tauc = "Interseção com eixo Y = 0 (Tauc Clássico)"
    usar_espessura = False
    espessura_nm: Optional[float] = None
    sobrepor_todas_tauc = len(espectros_proc) > 1
    gamma_exp = 2.0
    e_plot_min, e_plot_max = 1.45, 3.20
    e_busca_min, e_busca_max = 1.75, 2.25
    e_fit_1, e_fit_2 = 1.92, 2.06
    e_base_1, e_base_2 = 1.45, 1.45
    df_tauc_csv = pd.DataFrame(columns=["Wavelength_nm", "Photon_Energy_eV", "Tauc_Y"])
    df_eg_all: Optional[pd.DataFrame] = None
    sp_alvo = espectros_proc[0]
    _gerar_fig_tauc: Optional[Any] = None

    with sub_tauc:
        st.markdown(f"#### {_tr('titulo_tauc_eg')}")

        tc1, tc2, tc3, tc4 = st.columns(4)
        chave_tauc_can = estado.key("tauc_sample_can")
        if chave_tauc_can in st.session_state and st.session_state[chave_tauc_can] not in mapa_tauc_sp:
            st.session_state.pop(chave_tauc_can, None)
        can_alvo_sel = tc1.selectbox(
            _tr("sel_amostra_tauc"),
            options=opcoes_tauc_can,
            index=0,
            format_func=lambda k: (
                f"{mapa_tauc_sp[k]['label']} ({k})"
                if contagem_lbl_tauc.get(mapa_tauc_sp[k]["label"], 0) > 1 and mapa_tauc_sp[k]["label"] != k
                else mapa_tauc_sp[k]["label"]
            ),
            key=chave_tauc_can,
        )
        sp_alvo = mapa_tauc_sp[can_alvo_sel]

        opcoes_tauc_trans = [
            "Direta Permitida — (αhν)² [Padrão P3HT/P3DT]",
            "Indireta Permitida — (αhν)¹/²",
            "Direta Proibida — (αhν)²/³",
            "Onset Linear Direto — Absorbância (γ = 1)",
        ]
        rotulos_tauc_trans = {
            opcoes_tauc_trans[0]: _tr("tauc_trans_direta_perm"),
            opcoes_tauc_trans[1]: _tr("tauc_trans_indireta_perm"),
            opcoes_tauc_trans[2]: _tr("tauc_trans_direta_proib"),
            opcoes_tauc_trans[3]: _tr("tauc_trans_onset_linear"),
        }
        tipo_transicao = tc2.selectbox(
            _tr("tauc_trans_label"),
            options=opcoes_tauc_trans,
            index=obter_indice_opcao_sessao(st.session_state, "uvvis", "tauc_trans_type", opcoes_tauc_trans, 0),
            format_func=lambda k: rotulos_tauc_trans.get(k, k),
            key=estado.key("tauc_trans_type"),
        )
        opcoes_tauc_fit = [
            "Automático (Máxima Inflexão na Borda)",
            "Janela Manual de Energia [E₁, E₂]",
        ]
        rotulos_tauc_fit = {
            opcoes_tauc_fit[0]: _tr("tauc_fit_auto"),
            opcoes_tauc_fit[1]: _tr("tauc_fit_manual"),
        }
        modo_ajuste_eg = tc3.selectbox(
            _tr("tauc_fit_label"),
            options=opcoes_tauc_fit,
            index=obter_indice_opcao_sessao(st.session_state, "uvvis", "tauc_fit_mode", opcoes_tauc_fit, 0),
            format_func=lambda k: rotulos_tauc_fit.get(k, k),
            key=estado.key("tauc_fit_mode"),
        )
        opcoes_tauc_base = [
            "Interseção com eixo Y = 0 (Tauc Clássico)",
            "Interseção com Reta de Base Sub-gap (Makuła)",
        ]
        rotulos_tauc_base = {
            opcoes_tauc_base[0]: _tr("tauc_base_classico"),
            opcoes_tauc_base[1]: _tr("tauc_base_makula"),
        }
        modo_base_tauc = tc4.selectbox(
            _tr("tauc_base_label"),
            options=opcoes_tauc_base,
            index=obter_indice_opcao_sessao(st.session_state, "uvvis", "tauc_base_mode", opcoes_tauc_base, 0),
            format_func=lambda k: rotulos_tauc_base.get(k, k),
            help=_tr("help_base_tauc"),
            key=estado.key("tauc_base_mode"),
        )

        tc5, tc6, tc7 = st.columns([1.4, 1.3, 1.3])
        usar_espessura = tc5.checkbox(
            _tr("chk_usar_espessura"),
            value=obter_bool_sessao(st.session_state, "uvvis", "tauc_use_d", False),
            key=estado.key("tauc_use_d"),
        )
        espessura_nm = (
            _number_input_seguro(
                tc6,
                _tr("espessura_d_label"),
                min_value=5.0,
                max_value=50000.0,
                default_value=float(
                    obter_numero_sessao(
                        st.session_state,
                        "uvvis",
                        "tauc_d_nm",
                        150.0,
                        min_val=5.0,
                        max_val=50000.0,
                        tipo=float,
                    )
                ),
                step=10.0,
                key=estado.key("tauc_d_nm"),
            )
            if usar_espessura
            else None
        )
        salvar_param_sessao(st.session_state, "uvvis", "tauc_trans_type", str(tipo_transicao))
        salvar_param_sessao(st.session_state, "uvvis", "tauc_fit_mode", str(modo_ajuste_eg))
        salvar_param_sessao(st.session_state, "uvvis", "tauc_base_mode", str(modo_base_tauc))
        salvar_param_sessao(st.session_state, "uvvis", "tauc_use_d", bool(usar_espessura))
        if espessura_nm is not None:
            salvar_param_sessao(st.session_state, "uvvis", "tauc_d_nm", float(espessura_nm))
        sobrepor_todas_tauc = tc7.checkbox(
            _tr("chk_comparar_eg_todas"),
            value=len(espectros_proc) > 1,
            key=estado.key("tauc_all_tbl"),
        )

        if "Direta Permitida" in tipo_transicao:
            gamma_exp = 2.0
        elif "Indireta Permitida" in tipo_transicao:
            gamma_exp = 0.5
        elif "Direta Proibida" in tipo_transicao:
            gamma_exp = 2.0 / 3.0
        else:
            gamma_exp = 1.0

        e_alvo, y_alvo = converter_para_tauc_uvvis(
            sp_alvo["wl"],
            sp_alvo["abs_real"],
            gamma_exp=gamma_exp,
            espessura_nm=espessura_nm,
        )

        if len(e_alvo) < 2 or float(np.ptp(e_alvo)) <= 1e-6:
            msg_aviso(_tr("aviso_tauc_faixa_insuficiente"))
        else:
            e_min_disp = float(np.round(np.min(e_alvo), 2))
            e_max_disp = float(np.round(np.max(e_alvo), 2))
            e_view_min_def = max(e_min_disp, 1.45)
            e_view_max_def = min(e_max_disp, 3.20)
            if e_view_max_def <= e_view_min_def + 0.02:
                e_view_min_def, e_view_max_def = e_min_disp, e_max_disp

            sc1, sc2 = st.columns(2)
            e_plot_min, e_plot_max = _slider_intervalo_seguro(
                sc1,
                _tr("slider_tauc_e_view"),
                min_value=e_min_disp,
                max_value=e_max_disp,
                default_value=(round(e_view_min_def, 2), round(e_view_max_def, 2)),
                step=0.02,
                key=estado.key("tauc_e_view"),
            )

            usar_auto_tauc = modo_ajuste_eg.startswith("Automático")
            if usar_auto_tauc:
                eb_min_def = max(e_plot_min, 1.75)
                eb_max_def = min(e_plot_max, 2.25)
                if eb_max_def <= eb_min_def + 0.08:
                    eb_min_def, eb_max_def = e_plot_min, e_plot_max
                e_busca_min, e_busca_max = _slider_intervalo_seguro(
                    sc2,
                    _tr("slider_tauc_auto_win"),
                    min_value=e_plot_min,
                    max_value=e_plot_max,
                    default_value=(round(eb_min_def, 2), round(eb_max_def, 2)),
                    step=0.01,
                    key=estado.key("tauc_auto_win"),
                )
                e_fit_1, e_fit_2 = _encontrar_janela_linear_tauc(e_alvo, y_alvo, e_busca_min, e_busca_max)
            else:
                em_1 = max(e_plot_min, 1.92)
                em_2 = min(e_plot_max, 2.06)
                if em_2 <= em_1 + 0.02:
                    em_1 = e_plot_min + 0.3 * (e_plot_max - e_plot_min)
                    em_2 = e_plot_min + 0.5 * (e_plot_max - e_plot_min)
                e_fit_1, e_fit_2 = _slider_intervalo_seguro(
                    sc2,
                    _tr("slider_tauc_man_win"),
                    min_value=e_plot_min,
                    max_value=e_plot_max,
                    default_value=(round(em_1, 3), round(em_2, 3)),
                    step=0.005,
                    key=estado.key("tauc_man_win"),
                )
                e_busca_min, e_busca_max = e_fit_1, e_fit_2

            usar_makula_tauc = modo_base_tauc.startswith("Interseção com Reta de Base")
            if usar_makula_tauc:
                lim_mak_sup = max(e_plot_min + 0.05, min(e_plot_max, round(e_fit_1, 2)))
                b_def1 = max(e_plot_min, min(e_fit_1 - 0.28, lim_mak_sup - 0.08))
                b_def2 = min(lim_mak_sup, max(b_def1 + 0.05, e_fit_1 - 0.05))
                e_base_1, e_base_2 = _slider_intervalo_seguro(
                    st,
                    _tr("slider_tauc_makula_win"),
                    min_value=e_plot_min,
                    max_value=lim_mak_sup,
                    default_value=(round(b_def1, 2), round(b_def2, 2)),
                    step=0.01,
                    key=estado.key("tauc_makula_win"),
                )
            else:
                e_base_1, e_base_2 = (e_plot_min, e_plot_min)

            res_eg_alvo = ajustar_eg_tauc_uvvis(
                e_alvo,
                y_alvo,
                usar_auto=usar_auto_tauc,
                e_busca_min=e_busca_min,
                e_busca_max=e_busca_max,
                e_fit_1=e_fit_1,
                e_fit_2=e_fit_2,
                usar_makula=usar_makula_tauc,
                e_base_1=e_base_1,
                e_base_2=e_base_2,
            )

            mask_vis = (e_alvo >= e_plot_min) & (e_alvo <= e_plot_max)
            e_vis = e_alvo[mask_vis]
            y_vis = y_alvo[mask_vis]
            eg_f = float(res_eg_alvo["eg"])

            if np.isclose(gamma_exp, 2.0):
                lbl_y_tauc_ui = _tr("plot_tauc_y_dir_alpha") if usar_espessura else _tr("plot_tauc_y_dir_abs", ua=_tr("unidade_ua"))
            elif np.isclose(gamma_exp, 0.5):
                lbl_y_tauc_ui = _tr("plot_tauc_y_ind_alpha") if usar_espessura else _tr("plot_tauc_y_ind_abs", ua=_tr("unidade_ua"))
            elif np.isclose(gamma_exp, 1.0):
                lbl_y_tauc_ui = _tr("plot_tauc_y_lin_alpha") if usar_espessura else _tr("plot_tauc_y_lin_abs")
            else:
                lbl_y_tauc_ui = r"$(\alpha h\nu)^{2/3}$" if usar_espessura else r"$(A \cdot h\nu)^{2/3}$"

            def _gerar_fig_tauc_impl() -> Figure:
                return _plotar_tauc_uvvis(
                    e_alvo,
                    y_alvo,
                    res_eg_alvo,
                    cfg_efetivo,
                    rotulo_alvo=sp_alvo["label"],
                    cor_alvo=sp_alvo["color"],
                    gamma_exp=gamma_exp,
                    usar_espessura=usar_espessura,
                    e_plot_min=e_plot_min,
                    e_plot_max=e_plot_max,
                    sobrepor_todas_tauc=False,
                    usar_makula=usar_makula_tauc,
                    e_base_1=e_base_1,
                    e_base_2=e_base_2,
                    usar_virgula=usar_virgula,
                    xlabel=_tr("plot_tauc_xlabel"),
                    ylabel=lbl_y_tauc_ui,
                    label_curva_prefixo=_tr("plot_tauc_label_curva"),
                    label_trecho_ajustado=_tr("plot_tauc_label_trecho"),
                    label_tangente=_tr("plot_tauc_label_tangente"),
                    label_linha_base=_tr("plot_tauc_label_base"),
                )

            _gerar_fig_tauc = _gerar_fig_tauc_impl
            fig_tauc = executar_com_aviso_ui(
                _gerar_fig_tauc_impl,
                contexto=_tr("ctx_fig_tauc"),
                fallback=None,
            )

            df_tauc_csv = pd.DataFrame(
                {
                    "Wavelength_nm": HC_EV_NM / e_vis,
                    "Photon_Energy_eV": e_vis,
                    "Tauc_Y": y_vis,
                }
            )

            ct_g, ct_m = st.columns([2.05, 1.25])
            if fig_tauc is not None:
                try:
                    with ct_g:
                        st.pyplot(fig_tauc)
                    with ct_m:
                        st.markdown(f"#### {_tr('titulo_bandgap_extraido', amostra=sp_alvo['label'])}")
                        if res_eg_alvo["valido"] and np.isfinite(eg_f) and eg_f > 0.0:
                            l_on_alvo = float(res_eg_alvo.get("lambda_onset", np.nan))
                            st.metric(_tr("metrica_bandgap_eg"), f"{fmt_num(eg_f, 3, usar_virgula)} eV")
                            st.metric(
                                _tr("metrica_borda_onset"),
                                f"{fmt_num(l_on_alvo, 1, usar_virgula)} nm" if np.isfinite(l_on_alvo) else "—",
                            )
                            r2_disp = res_eg_alvo["r2"]
                            st.metric(
                                _tr("metrica_linearidade_r2"),
                                fmt_num(r2_disp, 5, usar_virgula) if np.isfinite(r2_disp) else "—",
                            )
                        else:
                            msg_aviso(_tr("aviso_tauc_ajuste_janela"))

                        botao_download_figura(
                            fig_tauc,
                            f"Tauc_Plot_{sp_alvo['label']}",
                            cfg_efetivo,
                            estado.key("tauc_fig"),
                        )
                        botao_download_csv(
                            df_tauc_csv,
                            f"Dados_Tauc_{sp_alvo['label']}",
                            cfg_efetivo,
                            estado.key("tauc_csv"),
                            label=_tr("btn_dl_tauc_csv"),
                        )
                finally:
                    plt.close(fig_tauc)
            else:
                with ct_m:
                    botao_download_csv(
                        df_tauc_csv,
                        f"Dados_Tauc_{sp_alvo['label']}",
                        cfg_efetivo,
                        estado.key("tauc_csv"),
                        label=_tr("btn_dl_tauc_csv"),
                    )

            if sobrepor_todas_tauc and len(espectros_proc) >= 1:
                linhas_eg_lote = []
                for sp_item in espectros_proc:
                    e_it, y_it = converter_para_tauc_uvvis(
                        sp_item["wl"],
                        sp_item["abs_real"],
                        gamma_exp=gamma_exp,
                        espessura_nm=espessura_nm,
                    )
                    r_it = ajustar_eg_tauc_uvvis(
                        e_it,
                        y_it,
                        usar_auto=usar_auto_tauc,
                        e_busca_min=e_busca_min,
                        e_busca_max=e_busca_max,
                        e_fit_1=e_fit_1,
                        e_fit_2=e_fit_2,
                        usar_makula=usar_makula_tauc,
                        e_base_1=e_base_1,
                        e_base_2=e_base_2,
                    )
                    eg_i = float(r_it["eg"])
                    r2_i = float(r_it["r2"])
                    l_on_i = float(r_it.get("lambda_onset", np.nan))
                    eg_ok = bool(r_it["valido"] and np.isfinite(eg_i) and eg_i > 0.0 and np.isfinite(l_on_i))
                    ef1_i = float(r_it.get("ef1", np.nan))
                    ef2_i = float(r_it.get("ef2", np.nan))
                    jan_txt = f"{ef1_i:.2f} – {ef2_i:.2f}" if (np.isfinite(ef1_i) and np.isfinite(ef2_i)) else "—"
                    linhas_eg_lote.append(
                        {
                            "Amostra": sp_item["label"],
                            "Arquivo": sp_item["origem"],
                            "Bandgap Eg (eV)": round(eg_i, 3) if eg_ok else np.nan,
                            "λ_onset (nm)": round(l_on_i, 1) if eg_ok else np.nan,
                            "Janela Ajustada (eV)": jan_txt,
                            "R² Tangente": round(r2_i, 5) if (eg_ok and np.isfinite(r2_i)) else np.nan,
                        }
                    )
                st.markdown(f"##### {_tr('titulo_comparativo_eg')}")
                df_eg_all = pd.DataFrame(linhas_eg_lote)
                st.dataframe(
                    df_eg_all,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Amostra": _tr("col_amostra"),
                        "Arquivo": _tr("col_arquivo"),
                        "Bandgap Eg (eV)": _tr("col_bandgap_eg"),
                        "Janela Ajustada (eV)": _tr("col_janela_ajustada"),
                        "R² Tangente": _tr("col_r2_tangente"),
                    },
                )
                botao_download_csv(
                    df_eg_all,
                    "Comparativo_Bandgap_Tauc_Politiofenos",
                    cfg_efetivo,
                    estado.key("tauc_all_csv"),
                    label=_tr("btn_dl_tauc_all_csv"),
                )

    res_deriv: Optional[Dict[str, Any]] = None
    if ativar_derivada:
        with mapa_abas[tab_deriv_lbl]:
            res_deriv = _render_aba_derivada_uv(
                estado=estado,
                espectros_proc=espectros_proc,
                cfg_efetivo=cfg_efetivo,
                wl_min=wl_min,
                wl_max=wl_max,
                usar_virgula=usar_virgula,
            )

    res_bl_aba: Optional[Dict[str, Any]] = None
    if ativar_beer_lambert:
        with mapa_abas[tab_bl_lbl]:
            res_bl_aba = _render_aba_beer_lambert_uv(
                estado=estado,
                espectros_proc=espectros_proc,
                cfg_efetivo=cfg_efetivo,
                wl_min=wl_min,
                wl_max=wl_max,
                usar_virgula=usar_virgula,
                subtrair_offset=subtrair_offset,
            )

    # Registro central: métricas vibrônicas/Spano de cada espectro ativo + Eg pelo Tauc na configuração atual da tela
    nan = float("nan")
    usar_auto_reg = modo_ajuste_eg.startswith("Automático")
    usar_makula_reg = modo_base_tauc.startswith("Interseção com Reta de Base")
    for sp_item in espectros_proc:
        eg_i, l_onset_i, r2_i = nan, nan, nan
        try:
            e_it, y_it = converter_para_tauc_uvvis(
                sp_item["wl"],
                sp_item["abs_real"],
                gamma_exp=gamma_exp,
                espessura_nm=espessura_nm,
            )
            r_it = ajustar_eg_tauc_uvvis(
                e_it,
                y_it,
                usar_auto=usar_auto_reg,
                e_busca_min=e_busca_min,
                e_busca_max=e_busca_max,
                e_fit_1=e_fit_1,
                e_fit_2=e_fit_2,
                usar_makula=usar_makula_reg,
                e_base_1=e_base_1,
                e_base_2=e_base_2,
            )
            if r_it["valido"]:
                eg_i = float(r_it["eg"])
                l_onset_i = float(r_it.get("lambda_onset", nan))
                if np.isfinite(r_it["r2"]):
                    r2_i = float(r_it["r2"])
        except Exception:
            pass  # o registro nunca derruba a aba: Eg fica indefinido (NaN) para esta amostra

        eg_valido = bool(np.isfinite(eg_i) and eg_i > 0.0 and np.isfinite(l_onset_i) and l_onset_i > 0.0)
        metricas_uv = dict(sp_item["metricas_registro"])
        if eg_valido:
            metricas_uv["Eg"] = eg_i
            metricas_uv["lambda_onset"] = l_onset_i
            if np.isfinite(r2_i):
                metricas_uv["R2_tauc"] = r2_i
        payload_uv, unids_uv = _sanitizar_metricas_uv_registro(metricas_uv)
        if payload_uv:
            coletor.adicionar(
                sp_item["nome_canonico"],
                payload_uv,
                unidades=unids_uv,
                meta={
                    "arquivo": sp_item["origem"],
                    "rotulo_legenda": sp_item["label"],
                    "cor_serie": sp_item["color"],
                    "janela_lambda_nm": [float(wl_min), float(wl_max)],
                    "posicao_A00_nm": float(wl_00),
                    "posicao_A01_nm": float(wl_01),
                    "Ep_eV": float(ep_spano_ev),
                    "leitura_A0": busca_local_vib,
                    "zerar_espalhamento": bool(subtrair_offset),
                    "normalizado": bool(modo_norm_id != "nenhuma"),
                    "modo_normalizacao": modo_norm_id,
                    "transicao_tauc": tipo_transicao,
                    "ajuste_tauc": modo_ajuste_eg,
                    "extrapolacao_eg": modo_base_tauc,
                    "espessura_nm": float(espessura_nm) if espessura_nm is not None else None,
                },
                desambiguar=sp_item["origem"],
            )

    # Exportação consolidada em `.zip` em memória
    st.divider()
    assinatura_zip = _assinatura_pacote_zip_uv(
        espectros_proc,
        wl_min=wl_min,
        wl_max=wl_max,
        subtrair_offset=subtrair_offset,
        modo_norm_id=modo_norm_id,
        marcar_vibronicas=marcar_vibronicas,
        busca_local_vib=busca_local_vib,
        wl_00=wl_00,
        wl_01=wl_01,
        ep_spano_ev=ep_spano_ev,
        sp_alvo=sp_alvo,
        tipo_transicao=tipo_transicao,
        modo_ajuste_eg=modo_ajuste_eg,
        modo_base_tauc=modo_base_tauc,
        usar_espessura=usar_espessura,
        espessura_nm=espessura_nm,
        sobrepor_todas_tauc=sobrepor_todas_tauc,
        e_plot_min=e_plot_min,
        e_plot_max=e_plot_max,
        e_busca_min=e_busca_min,
        e_busca_max=e_busca_max,
        e_fit_1=e_fit_1,
        e_fit_2=e_fit_2,
        e_base_1=e_base_1,
        e_base_2=e_base_2,
        ativar_derivada=ativar_derivada,
        suav_janela=res_deriv["suav_janela"] if res_deriv is not None else "none",
        ativar_beer_lambert=ativar_beer_lambert,
        assinatura_bl=res_bl_aba["assinatura_bl"] if res_bl_aba is not None else "none",
        opcoes_parser=entrada.opcoes,
        cfg_efetivo=cfg_efetivo,
        idioma=str(st.session_state.get("idioma", DEFAULT_LOCALE)),
    )

    def _construir_zip_uv() -> bytes:
        df_espectros = pd.concat(
            [
                pd.DataFrame(
                    {
                        "Amostra": sp["label"],
                        "Arquivo": sp["origem"],
                        "Wavelength_nm": sp["wl"],
                        "Absorbancia_Real": sp["abs_real"],
                        "Absorbancia_Plot": sp["abs_plot"],
                    }
                )
                for sp in espectros_proc
            ],
            ignore_index=True,
        )
        tabelas_zip: Dict[str, pd.DataFrame] = {
            "tabelas/resumo_vibronico_spano.csv": pd.DataFrame(resumo_uv),
            "dados/espectros_processados.csv": df_espectros,
        }
        if not df_tauc_csv.empty:
            tabelas_zip["dados/curva_tauc_principal.csv"] = df_tauc_csv
        if df_eg_all is not None and not df_eg_all.empty:
            tabelas_zip["tabelas/comparativo_eg_tauc.csv"] = df_eg_all

        figuras_zip: Dict[str, Figure] = {}
        try:
            figuras_zip["figuras/espectros_uvvis"] = _gerar_fig_abs()
            if _gerar_fig_tauc is not None:
                figuras_zip[f"figuras/tauc_{nome_seguro_arquivo(sp_alvo['label'])}"] = _gerar_fig_tauc()
            if res_deriv is not None:
                figuras_zip["figuras/derivada_espectral_dA_dl"] = res_deriv["construtor_fig"]()
                tabelas_zip["dados/derivada_espectral_dA_dl.csv"] = res_deriv["df_curva"]
                tabelas_zip["tabelas/resumo_derivada_dA_dl.csv"] = res_deriv["df_resumo"]
            if res_bl_aba is not None:
                figuras_zip["figuras/beer_lambert"] = res_bl_aba["construtor_fig"]()
                tabelas_zip["tabelas/beer_lambert.csv"] = res_bl_aba["df_curva"]

            return exportar_resultados_zip(
                cfg_efetivo,
                tabelas=tabelas_zip,
                figuras=figuras_zip,
                metadados={
                    "modulo": TITLE,
                    "amostras": [sp["label"] for sp in espectros_proc],
                    "nomes_canonicos": [sp["nome_canonico"] for sp in espectros_proc],
                    "arquivos": [sp["origem"] for sp in espectros_proc],
                    "cores_series": {sp["nome_canonico"]: sp["color"] for sp in espectros_proc},
                    "modo_normalizacao": modo_norm_id,
                    "janela_nm": [float(wl_min), float(wl_max)],
                    "derivada_ativa": bool(ativar_derivada),
                    "beer_lambert_ativo": bool(ativar_beer_lambert),
                },
                avisos=avisos_saturacao,
                fechar_figuras=True,
            )
        finally:
            for fg in figuras_zip.values():
                plt.close(fg)

    render_botao_exportacao_zip(
        estado,
        cfg_efetivo,
        _construir_zip_uv,
        assinatura=assinatura_zip,
        nome_arquivo=f"Pacote_UVVis_{nome_seguro_arquivo(espectros_proc[0]['label'])}.zip",
        label_gerar=_tr("btn_gerar_zip"),
        label_baixar=_tr("btn_dl_zip"),
    )


def render(cfg_plot: dict) -> None:
    """Ponto de entrada do app.py: o corpo roda dentro da sessão de registro central de resultados."""
    with sessao_resultados(registro_central.TEC_UVVIS, _ORIGEM_REGISTRO, cfg_plot, "uv_reg") as coletor:
        _render_corpo(cfg_plot, coletor)
