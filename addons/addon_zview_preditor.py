# -*- coding: utf-8 -*-
"""
addons/addon_zview_preditor.py
Módulo 4: Preditor e Pré-Ajuste de Circuito Equivalente para o ZView 2.9c (Solartron)
  - Cache reativo (@st.cache_data) no teste causal Boukamp Lin-KK e na otimização CNLS,
    tornando instantânea qualquer troca de unidades, cores, modelos do ranking ou formato decimal
  - Suporte automático ou manual ao indutor parasita L1 em série (j·ω·L1) quando há indutância
    de cabos/ponteiras em alta frequência (Z'' > 0 / -Z'' < 0)
  - Seleção estatística AIC/BIC com penalização contra sobre-parametrização
  - Diagrama elétrico modular em estágios + exportação limpa de parâmetros e arquivo .z para o ZView
"""

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, MutableMapping, Optional, Tuple
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np
import pandas as pd
import streamlit as st

try:
    from scipy.optimize import least_squares
    from scipy.signal import find_peaks, savgol_filter
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

from core import resultados as registro_central
from core.addon_utils import dict_para_meta_leitura, meta_leitura_para_dict
from core.i18n import DEFAULT_LOCALE, t
from core.eis_share import (
    listar_origens_eis_disponiveis,
    normalizar_item_compartilhado,
    obter_espectros_compartilhados,
    publicar_espectros_eis_ui,
)
from core.parsers import (
    OpcoesParser,
    ResultadoLeituraTabela,
    extrair_solartron_eis,
    render_painel_override_parser,
)
from core.plotting import (
    aplicar_estilo_origin,
    botao_download_csv,
    botao_download_figura,
    fmt_eng_zview,
    fmt_num,
    formatar_eixo_freq_bode,
)
from core.presets_export import cor_da_paleta, estilo_serie_cfg
from core.ui import (
    ColetorResultados,
    EntradaArquivos,
    cabecalho_secao,
    legenda_origin,
    ler_arquivos,
    msg_aviso,
    msg_sem_dados,
    nova_figura_origin,
    render_controle_series,
    sessao_resultados,
    uploader_arquivos,
)
from core.upload_store import (
    obter_indice_opcao_sessao,
    salvar_param_sessao,
)

TITLE = "Preditor Circuito ZView"
ICON = "🧠"
ORDER = 40
_ID_SHARE_ZVIEW = "zview_preditor"

# Registro central de resultados (core/resultados.py). A amostra usa a MESMA regra de nome da Aba 3
# (legenda = nome do arquivo sem extensão), para o EIS e o ajuste ZView da mesma amostra se encontrarem.
_ORIGEM_REGISTRO = "addon_zview_preditor"


# ==============================================================================
# ELEMENTOS ELETROQUÍMICOS ELEMENTARES E ESTRUTURA DE RESULTADO
# ==============================================================================
def z_rc(w: np.ndarray, r: float, c: float) -> np.ndarray:
    return r / (1.0 + 1j * w * r * c)


def z_rcpe(w: np.ndarray, r: float, t: float, p: float) -> np.ndarray:
    return r / (1.0 + r * t * ((1j * w) ** p))


def z_warburg_semi(w: np.ndarray, aw: float) -> np.ndarray:
    """Impedância de Warburg semi-infinita: Aw * (1 - j) / sqrt(w)."""
    return aw * (1.0 - 1j) / np.sqrt(w)


def calc_c_efetiva_brug(r: float, t: float, p: float, rs: float = 0.0) -> Tuple[float, float]:
    """
    Converte parâmetros CPE (T, P) em capacitância efetiva física real (Farads):
      - Hsu-Mansfeld (relaxação volumétrica / contornos de grão): C_hm = T^(1/P) * R^((1-P)/P)
      - Brug (interface bloqueante/faradaica acoplada a Rs): C_brug = T^(1/P) * (Rs^-1 + R^-1)^((P-1)/P)
    """
    if r <= 0 or t <= 0 or p <= 0 or not (np.isfinite(r) and np.isfinite(t) and np.isfinite(p)):
        return float("nan"), float("nan")
    if abs(p - 1.0) < 1e-12:
        return float(t), float(t)
    c_hm = float((t ** (1.0 / p)) * (r ** ((1.0 - p) / p)))
    if rs > 1e-12 and np.isfinite(rs):
        inv_r = (1.0 / rs) + (1.0 / r)
        c_brug = float((t ** (1.0 / p)) * (inv_r ** ((p - 1.0) / p)))
    else:
        c_brug = float("nan")
    return c_hm, c_brug


@dataclass
class ResultadoCircuito:
    id_modelo: str
    tem_l1: bool
    codigo_zview: str
    nome_curto: str
    interpretacao_fisica: str
    param_nomes: List[str]
    param_valores: Dict[str, float]
    param_erros_pct: Dict[str, float]
    derivados: Dict[str, float]
    z_calc_real: np.ndarray
    z_calc_imag: np.ndarray
    chi2_red: float
    erro_medio_pct: float
    aic: float
    bic: float
    score_selecao: float
    penalidade_motivo: str
    passos_zview: List[str]


# ==============================================================================
# NÚCLEO MATEMÁTICO PURO (CAMADA 1) + WRAPPERS CACHEADOS (@st.cache_data)
# ==============================================================================
def _calcular_residuo_linkk_puro(
    f_tup: Tuple[float, ...],
    zr_tup: Tuple[float, ...],
    zi_tup: Tuple[float, ...],
) -> float:
    """
    Teste causal de Kramers-Kronig (Linear KK via `core.eis_core.validar_kramers_kronig`)
    em Camada 1 pura, respeitando `n_unicas`, `f > 0` e escala relativa sem piso artificial.
    """
    try:
        from core.eis_core import validar_kramers_kronig  # noqa: PLC0415

        kk = validar_kramers_kronig(
            f_tup,
            zr_tup,
            zi_tup,
            tolerancia_pct=2.0,
            incluir_indutancia=True,
            incluir_capacitancia=True,
        )
        rms = float(kk.rms_total_pct)
        return rms if np.isfinite(rms) else np.nan
    except Exception:
        return np.nan


@st.cache_data(show_spinner=False, max_entries=64)
def calcular_residuo_linkk_cached(
    f_tup: Tuple[float, ...],
    zr_tup: Tuple[float, ...],
    zi_tup: Tuple[float, ...],
) -> float:
    """Wrapper cacheado de Camada 2 para validação causal Lin-KK."""
    return _calcular_residuo_linkk_puro(f_tup, zr_tup, zi_tup)


def _diagnosticar_topologia_espectro(
    f: np.ndarray,
    zr: np.ndarray,
    zi: np.ndarray,
) -> Dict[str, Any]:
    """Inspeciona picos de relaxação, Rs, indutância de alta frequência e cauda de Warburg."""
    f = np.asarray(f, dtype=float)
    zr = np.asarray(zr, dtype=float)
    zi = np.asarray(zi, dtype=float)
    mask = np.isfinite(f) & (f > 0.0) & np.isfinite(zr) & np.isfinite(zi)
    f, zr, zi = f[mask], zr[mask], zi[mask]
    if len(f) == 0:
        raise ValueError("Nenhum ponto válido (Freq > 0 e impedância finita) para diagnosticar o espectro.")

    ord_desc = np.argsort(f)[::-1]
    f, zr, zi = f[ord_desc], zr[ord_desc], zi[ord_desc]

    mzi = -zi
    n_pts = len(f)
    phase_deg = np.rad2deg(np.arctan2(zi, zr))
    z_max = float(np.max(np.hypot(zr, zi)))

    idx_asc = np.argsort(f)
    f_asc = f[idx_asc]
    mzi_asc = mzi[idx_asc]
    zr_asc = zr[idx_asc]
    ph_asc = -phase_deg[idx_asc]

    # Descartar cauda puramente indutiva (mzi < 0) ao procurar picos capacitivos
    mzi_pos_asc = np.maximum(0.0, mzi_asc)
    win = min(11, n_pts if n_pts % 2 == 1 else n_pts - 1)
    if SCIPY_AVAILABLE and win >= 5:
        mzi_smooth = savgol_filter(mzi_pos_asc, window_length=win, polyorder=2)
        ph_smooth = savgol_filter(np.maximum(0.0, ph_asc), window_length=win, polyorder=2)
    else:
        mzi_smooth = mzi_pos_asc
        ph_smooth = np.maximum(0.0, ph_asc)

    max_mzi = max(1e-15, float(np.max(mzi_smooth)))
    zr_span = max(1e-12, 0.01 * z_max, float(np.max(zr) - np.min(zr)))

    picos_freq: List[float] = []
    if SCIPY_AVAILABLE and n_pts >= 8:
        dist_min = max(3, int(n_pts * 0.10))
        pk_idx, _ = find_peaks(mzi_smooth, prominence=0.035 * max_mzi, distance=dist_min)
        pk_ph, _ = find_peaks(ph_smooth, prominence=3.5, distance=dist_min)
        if len(pk_idx) == 1 and len(pk_ph) >= 2:
            todos = sorted(list(set(pk_idx.tolist() + pk_ph.tolist())))
            filtrados = []
            for idx_p in todos:
                if not filtrados or abs(np.log10(f_asc[idx_p]) - np.log10(f_asc[filtrados[-1]])) >= 0.65:
                    if mzi_smooth[idx_p] > 0.08 * max_mzi:
                        filtrados.append(idx_p)
            pk_idx = np.array(filtrados, dtype=int)

        for i in pk_idx:
            picos_freq.append(float(f_asc[i]))

    if not picos_freq:
        idx_max = int(np.argmax(mzi_pos_asc))
        picos_freq = [float(f_asc[idx_max])]

    # Verificar Rs e artefato indutivo nas maiores frequências (já ordenado em f decrescente)
    zr_hf = float(np.median(zr[: min(3, n_pts)]))
    zr_lf = float(np.max(zr))
    razao_rs = zr_hf / max(1e-15, zr_lf, z_max)
    rs_relevante = razao_rs > 0.008 and zr_hf > max(1e-12, 1e-4 * z_max)

    n_hf = max(2, int(n_pts * 0.15))
    zi_hf = zi[: min(n_hf, n_pts)]
    f_hf = f[: min(n_hf, n_pts)]
    tem_indutancia_hf = bool(np.any(zi_hf > max(1e-12, 0.012 * max(max_mzi, 0.1 * z_max))))
    if tem_indutancia_hf:
        idx_l_max = int(np.argmax(zi_hf))
        l1_seed = max(1e-12, float(zi_hf[idx_l_max] / (2.0 * np.pi * f_hf[idx_l_max])))
    else:
        l1_seed = 1e-6

    # Verificar cauda difusional de Warburg nas menores frequências
    n_lf = max(4, int(n_pts * 0.15))
    zr_tail = zr_asc[:n_lf]
    mzi_tail = mzi_asc[:n_lf]
    tem_warburg = False
    slope_tail = 0.0
    if len(zr_tail) >= 4 and len(mzi_asc) > n_lf:
        dzr = float(zr_tail[0] - zr_tail[-1])
        dmzi = float(mzi_tail[0] - mzi_tail[-1])
        if dzr > 0.06 * zr_span and dmzi > 0.05 * max_mzi:
            coefs = np.polyfit(zr_tail, mzi_tail, 1)
            slope_tail = float(coefs[0])
            tem_minimo_interm = mzi_tail[0] > mzi_tail[-1] and float(np.max(mzi_asc[n_lf:])) > mzi_tail[-1] * 1.15
            if 0.35 <= slope_tail <= 1.85 and tem_minimo_interm:
                tem_warburg = True

    kk_erro_pct = _calcular_residuo_linkk_puro(
        tuple(float(x) for x in f),
        tuple(float(x) for x in zr),
        tuple(float(x) for x in zi),
    )

    return {
        "n_picos": len(picos_freq),
        "picos_freq": sorted(picos_freq, reverse=True),
        "zr_hf": max(0.0, zr_hf),
        "zr_lf": zr_lf,
        "zr_span": zr_span,
        "rs_relevante": rs_relevante,
        "tem_indutancia_hf": tem_indutancia_hf,
        "l1_seed": float(np.clip(l1_seed, 1e-12, 5e-2)),
        "tem_warburg": tem_warburg,
        "slope_tail": slope_tail,
        "kk_erro_pct": kk_erro_pct,
    }


def _executar_predicao_cnls_puro(
    f_tup: Tuple[float, ...],
    zr_tup: Tuple[float, ...],
    zi_tup: Tuple[float, ...],
    modo_peso: str,
    modo_indutor: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Ajusta a biblioteca de circuitos ZView via CNLS (Camada 1 pura, sem decorators `st.*`).
    Retorna dicionários puros com tipos nativos/arrays.
    """
    if not SCIPY_AVAILABLE:
        raise RuntimeError("A biblioteca 'scipy' é necessária para o ajuste CNLS.")

    f = np.asarray(f_tup, dtype=float)
    zr_exp = np.asarray(zr_tup, dtype=float)
    zi_exp = np.asarray(zi_tup, dtype=float)
    if not (len(f) == len(zr_exp) == len(zi_exp)):
        raise ValueError("Os vetores Freq, Z_real e Z_imag devem ter o mesmo comprimento.")

    mask = np.isfinite(f) & (f > 0.0) & np.isfinite(zr_exp) & np.isfinite(zi_exp)
    f, zr_exp, zi_exp = f[mask], zr_exp[mask], zi_exp[mask]
    if len(f) < 4:
        raise ValueError("São necessários pelo menos 4 pontos válidos (Freq > 0 e impedância finita) para predição ZView.")

    ord_desc = np.argsort(f)[::-1]
    f, zr_exp, zi_exp = f[ord_desc], zr_exp[ord_desc], zi_exp[ord_desc]

    w = 2.0 * np.pi * f
    z_exp = zr_exp + 1j * zi_exp
    n_pts = len(f)
    z_max = float(np.max(np.abs(z_exp)))
    if not np.isfinite(z_max) or z_max <= 1e-15:
        raise ValueError("Impedância identicamente nula ou não finita: não é possível ajustar circuito equivalente.")

    diag = _diagnosticar_topologia_espectro(f, zr_exp, zi_exp)
    if modo_peso.startswith("Modulus"):
        escala_peso = np.maximum(np.abs(z_exp), 0.015 * z_max)
    else:
        escala_peso = np.full(n_pts, z_max * 0.35)

    r_span = max(1e-9, 0.05 * z_max, diag["zr_span"])
    r_min_bound = min(1.0, max(1e-9, 1e-4 * z_max))
    r_max_bound = max(1e11, 1e4 * z_max)
    rs_min_bound = min(1e-2, max(1e-10, 1e-5 * z_max))
    rs_max_bound = max(1e9, 1e3 * z_max)
    rs_seed = (
        max(rs_min_bound * 10.0, diag["zr_hf"] * 0.85)
        if diag["zr_hf"] > rs_min_bound * 5.0
        else max(rs_min_bound * 10.0, 0.01 * z_max)
    )
    l1_seed = diag["l1_seed"]

    f_picos = diag["picos_freq"]
    f_med = float(np.sqrt(np.min(f) * np.max(f)))
    f_p1 = f_picos[0] if len(f_picos) >= 1 else f_med
    if len(f_picos) >= 2:
        f_hi, f_lo = max(f_picos[0], f_picos[1]), min(f_picos[0], f_picos[1])
    else:
        f_hi = min(float(np.max(f)) * 0.35, f_p1 * 4.0)
        f_lo = max(float(np.min(f)) * 2.5, f_p1 * 0.15)
        if f_hi <= f_lo:
            f_hi = max(float(np.min(f)) * 1.1, f_p1 * 1.5)
            f_lo = min(float(np.max(f)) * 0.9, f_p1 * 0.5)

    p_seed = 0.88
    c1_seed = max(1e-13, 1.0 / max(1e-30, 2.0 * np.pi * f_p1 * r_span))
    t1_seed = (c1_seed ** p_seed) * (r_span ** (p_seed - 1.0))

    r_hi_seed = max(r_min_bound * 5.0, 0.45 * r_span)
    r_lo_seed = max(r_min_bound * 5.0, 0.55 * r_span)
    c_hi_seed = max(1e-13, 1.0 / max(1e-30, 2.0 * np.pi * f_hi * r_hi_seed))
    c_lo_seed = max(1e-13, 1.0 / max(1e-30, 2.0 * np.pi * f_lo * r_lo_seed))
    t_hi_seed = (c_hi_seed ** p_seed) * (r_hi_seed ** (p_seed - 1.0))
    t_lo_seed = (c_lo_seed ** p_seed) * (r_lo_seed ** (p_seed - 1.0))

    c_seeds_pos = [v for v in (c1_seed, t1_seed, c_hi_seed, c_lo_seed, t_hi_seed, t_lo_seed) if np.isfinite(v) and v > 0.0]
    c_min_bound = min(1e-15, max(1e-20, 1e-3 * min(c_seeds_pos))) if c_seeds_pos else 1e-15
    c_max_bound = min(1e6, max(1e-2, 100.0 * max(c_seeds_pos))) if c_seeds_pos else 1e-2

    aw_min_bound = min(1e-2, max(1e-10, 1e-5 * z_max))
    aw_max_bound = max(1e11, 1e4 * z_max)
    aw_seed = max(aw_min_bound * 10.0, 0.15 * r_span * np.sqrt(2.0 * np.pi * float(np.min(f))))

    modelos_base = [
        {
            "id": "R_CPE_NO_RS",
            "codigo": "(R1 || CPE1)",
            "nome": "1 Semicírculo sem Rs (Filme Homogêneo em IDE)",
            "fisica": (
                "Transporte dominado por uma única constante de tempo (volume do filme homogêneo, típico do P3HT em pó), "
                "onde a resistência ôhmica dos contatos metálicos de ouro (Rs) é desprezível frente à resistência do polímero."
            ),
            "params": [
                ("R1", True, r_span, r_min_bound, r_max_bound),
                ("CPE1-T", True, t1_seed, c_min_bound, c_max_bound),
                ("CPE1-P", False, p_seed, 0.40, 1.00),
            ],
            "func": lambda w_, p: z_rcpe(w_, p["R1"], p["CPE1-T"], p["CPE1-P"]),
            "passos": [
                "No ZView 2.9c, abra Tools -> Equivalent Circuits.",
                "Clique com o botão direito na linha -> New Parallel -> adicione o resistor R1 e, em paralelo, o elemento CPE1.",
                "Omitir Rs evita incertezas acima de 500% quando o arco parte praticamente da origem em alta frequência.",
                "Cole os chutes iniciais abaixo com Mode = 'Calc-Modulus', rode 1 ajuste com CPE1-P em 'Fixed' e depois libere tudo em 'Free (+)'.",
            ],
        },
        {
            "id": "RS_R_CPE",
            "codigo": "Rs - (R1 || CPE1)",
            "nome": "Randles Simples com CPE (Rs + 1 Constante de Tempo)",
            "fisica": (
                "Circuito clássico de 1 constante de tempo com resistência ôhmica em série (Rs de contatos/cabos) "
                "seguida do paralelo entre a resistência do filme (R1) e a capacitância distribuída (CPE1)."
            ),
            "params": [
                ("Rs", True, rs_seed, rs_min_bound, rs_max_bound),
                ("R1", True, r_span, r_min_bound, r_max_bound),
                ("CPE1-T", True, t1_seed, c_min_bound, c_max_bound),
                ("CPE1-P", False, p_seed, 0.40, 1.00),
            ],
            "func": lambda w_, p: p["Rs"] + z_rcpe(w_, p["R1"], p["CPE1-T"], p["CPE1-P"]),
            "passos": [
                "No ZView 2.9c, abra Tools -> Equivalent Circuits.",
                "Adicione um resistor em série (Rs) -> à direita crie um bloco paralelo com R1 e CPE1.",
                "Cole os chutes iniciais abaixo. Se o erro % de Rs ficar >35%, marque Rs como 'Fixed' ou use o modelo sem Rs.",
            ],
        },
        {
            "id": "RS_R_C",
            "codigo": "Rs - (R1 || C1)",
            "nome": "Debye Ideal (Rs + Resistor/Capacitor Puro)",
            "fisica": (
                "Semicírculo ideal sem dispersão de frequência (expoente P = 1 exato). "
                "Adequado apenas para filmes sem rugosidade superficial ou heterogeneidade energética."
            ),
            "params": [
                ("Rs", True, rs_seed, rs_min_bound, rs_max_bound),
                ("R1", True, r_span, r_min_bound, r_max_bound),
                ("C1", True, c1_seed, c_min_bound, c_max_bound),
            ],
            "func": lambda w_, p: p["Rs"] + z_rc(w_, p["R1"], p["C1"]),
            "passos": [
                "No ZView 2.9c, abra Tools -> Equivalent Circuits.",
                "Adicione Rs em série seguido de um paralelo entre o resistor R1 e um capacitor ideal C1.",
                "Cole os valores iniciais abaixo em 'Free (+)' e execute Fit.",
            ],
        },
        {
            "id": "VOIGT_2_NO_RS",
            "codigo": "(R1 || CPE1) - (R2 || CPE2)",
            "nome": "Duplo Voigt sem Rs (2 Semicírculos: Bulk + Interface/Grão)",
            "fisica": (
                "Dois processos físicos distintos em série (2 picos no Bode / 2 semicírculos no Nyquist, típico do P3HT em 'palha'): "
                "(R1 || CPE1) em alta frequência modela o transporte intrínseco nos domínios poliméricos (bulk) e "
                "(R2 || CPE2) em baixa frequência modela contornos de agregados ou a interface filme/eletrodo (Rs desprezível)."
            ),
            "params": [
                ("R1", True, r_hi_seed, r_min_bound, r_max_bound),
                ("CPE1-T", True, t_hi_seed, c_min_bound, c_max_bound),
                ("CPE1-P", False, p_seed, 0.40, 1.00),
                ("R2", True, r_lo_seed, r_min_bound, r_max_bound),
                ("CPE2-T", True, t_lo_seed, c_min_bound, c_max_bound),
                ("CPE2-P", False, p_seed, 0.40, 1.00),
            ],
            "func": lambda w_, p: (
                z_rcpe(w_, p["R1"], p["CPE1-T"], p["CPE1-P"])
                + z_rcpe(w_, p["R2"], p["CPE2-T"], p["CPE2-P"])
            ),
            "passos": [
                "No ZView 2.9c, abra Tools -> Equivalent Circuits.",
                "Crie o 1º bloco paralelo (R1 || CPE1) para a região de alta frequência.",
                "Em série logo à direita, adicione o 2º bloco paralelo (R2 || CPE2) para a região de baixa frequência.",
                "Cole todos os chutes iniciais abaixo, deixe CPE1-P e CPE2-P como 'Fixed' na 1ª rodada de Fit e depois passe tudo para 'Free (+)'.",
            ],
        },
        {
            "id": "RS_VOIGT_2",
            "codigo": "Rs - (R1 || CPE1) - (R2 || CPE2)",
            "nome": "Duplo Voigt Completo (Rs + 2 Semicírculos em Série)",
            "fisica": (
                "Modelo completo de duas constantes de tempo com resistência ôhmica série (Rs): "
                "separa Rs, transporte volumétrico (R1 || CPE1, alta frequência) e barreira interfacial/grãos (R2 || CPE2, baixa frequência)."
            ),
            "params": [
                ("Rs", True, rs_seed, rs_min_bound, rs_max_bound),
                ("R1", True, r_hi_seed, r_min_bound, r_max_bound),
                ("CPE1-T", True, t_hi_seed, c_min_bound, c_max_bound),
                ("CPE1-P", False, p_seed, 0.40, 1.00),
                ("R2", True, r_lo_seed, r_min_bound, r_max_bound),
                ("CPE2-T", True, t_lo_seed, c_min_bound, c_max_bound),
                ("CPE2-P", False, p_seed, 0.40, 1.00),
            ],
            "func": lambda w_, p: (
                p["Rs"]
                + z_rcpe(w_, p["R1"], p["CPE1-T"], p["CPE1-P"])
                + z_rcpe(w_, p["R2"], p["CPE2-T"], p["CPE2-P"])
            ),
            "passos": [
                "No ZView 2.9c, abra Tools -> Equivalent Circuits.",
                "Monte em série: Rs -> 1º paralelo (R1 || CPE1) -> 2º paralelo (R2 || CPE2).",
                "Cole os chutes iniciais abaixo. Se Rs apresentar incerteza alta, fixe Rs ou utilize o Duplo Voigt sem Rs.",
            ],
        },
        {
            "id": "LADDER_NESTED_2",
            "codigo": "Rs - (CPE1 || [R1 - (R2 || CPE2)])",
            "nome": "Circuito Escada / Aninhado (Filme Poroso sobre Eletrodo)",
            "fisica": (
                "Arquitetura aninhada para filmes porosos permeáveis a vapor de água/analito: a capacitância geométrica do filme (CPE1) "
                "envolve o caminho resistivo nos poros (R1) até a interface eletroativa com os dedos de ouro (R2 || CPE2)."
            ),
            "params": [
                ("Rs", True, rs_seed, rs_min_bound, rs_max_bound),
                ("CPE1-T", True, t_hi_seed, c_min_bound, c_max_bound),
                ("CPE1-P", False, p_seed, 0.45, 1.00),
                ("R1", True, r_hi_seed, r_min_bound, r_max_bound),
                ("R2", True, r_lo_seed, r_min_bound, r_max_bound),
                ("CPE2-T", True, t_lo_seed, c_min_bound, c_max_bound),
                ("CPE2-P", False, p_seed, 0.40, 1.00),
            ],
            "func": lambda w_, p: (
                p["Rs"]
                + 1.0
                / (
                    p["CPE1-T"] * ((1j * w_) ** p["CPE1-P"])
                    + 1.0 / (p["R1"] + z_rcpe(w_, p["R2"], p["CPE2-T"], p["CPE2-P"]))
                )
            ),
            "passos": [
                "No ZView 2.9c, adicione Rs em série.",
                "Crie um bloco paralelo externo: no ramo superior coloque CPE1; no ramo inferior coloque R1 em série com um sub-paralelo (R2 || CPE2).",
                "Cole os chutes iniciais da tabela abaixo e ajuste inicialmente com CPE1-P e CPE2-P fixos.",
            ],
        },
        {
            "id": "RANDLES_WARBURG",
            "codigo": "Rs - (CPE1 || [R1 - W1])",
            "nome": "Randles com Difusão de Warburg (1 Arco + Cauda 45°)",
            "fisica": (
                "Semicírculo em média/alta frequência acoplado a transporte difusional semi-infinito de moléculas de umidade "
                "ou portadores iônicos em baixa frequência (reta inclinada próxima a 45° no Nyquist)."
            ),
            "params": [
                ("Rs", True, rs_seed, rs_min_bound, rs_max_bound),
                ("CPE1-T", True, t1_seed, c_min_bound, c_max_bound),
                ("CPE1-P", False, p_seed, 0.45, 1.00),
                ("R1", True, r_span * 0.75, r_min_bound, r_max_bound),
                ("W1-Aw", True, aw_seed, aw_min_bound, aw_max_bound),
            ],
            "func": lambda w_, p: (
                p["Rs"]
                + 1.0
                / (
                    p["CPE1-T"] * ((1j * w_) ** p["CPE1-P"])
                    + 1.0 / (p["R1"] + z_warburg_semi(w_, p["W1-Aw"]))
                )
            ),
            "passos": [
                "No ZView 2.9c, adicione Rs em série.",
                "Crie um bloco paralelo: no ramo superior adicione CPE1; no ramo inferior coloque R1 em série com um elemento Warburg (Wo1 ou Ws1 com P = 0.5 fixo).",
                "Ajuste primeiro o semicírculo mantendo Warburg fixo e em seguida libere todos os parâmetros.",
            ],
        },
        {
            "id": "VOIGT2_WARBURG",
            "codigo": "Rs - (R1 || CPE1) - (CPE2 || [R2 - W1])",
            "nome": "2 Semicírculos + Difusão de Warburg em Baixa Frequência",
            "fisica": (
                "Combina transporte no volume do filme (R1 || CPE1), transferência interfacial (R2 || CPE2) "
                "e difusão lenta de espécies em baixíssima frequência (W1)."
            ),
            "params": [
                ("Rs", True, rs_seed, rs_min_bound, rs_max_bound),
                ("R1", True, r_hi_seed, r_min_bound, r_max_bound),
                ("CPE1-T", True, t_hi_seed, c_min_bound, c_max_bound),
                ("CPE1-P", False, p_seed, 0.45, 1.00),
                ("CPE2-T", True, t_lo_seed, c_min_bound, c_max_bound),
                ("CPE2-P", False, p_seed, 0.45, 1.00),
                ("R2", True, r_lo_seed * 0.8, r_min_bound, r_max_bound),
                ("W1-Aw", True, aw_seed, aw_min_bound, aw_max_bound),
            ],
            "func": lambda w_, p: (
                p["Rs"]
                + z_rcpe(w_, p["R1"], p["CPE1-T"], p["CPE1-P"])
                + 1.0
                / (
                    p["CPE2-T"] * ((1j * w_) ** p["CPE2-P"])
                    + 1.0 / (p["R2"] + z_warburg_semi(w_, p["W1-Aw"]))
                )
            ),
            "passos": [
                "No ZView 2.9c, monte Rs -> paralelo (R1 || CPE1) -> paralelo onde o ramo superior é CPE2 e o inferior tem R2 em série com Warburg.",
                "Ajuste em etapas: mantenha o Warburg fixo na 1ª rodada e libere ao final.",
            ],
        },
    ]

    # Construir lista efetiva de especificações conforme o modo de indutor L1 em série
    def _criar_variante_com_l1(spec_orig: dict) -> dict:
        fn_orig = spec_orig["func"]
        passo_l1 = (
            "Indutor de Alta Frequência: Adicione um indutor em série no início da linha "
            "(New Series Element -> L -> renomeie para L1) para compensar a indutância parasita dos cabos acima de ~100 kHz."
        )
        return {
            "id": spec_orig["id"],
            "tem_l1": True,
            "codigo": f"L1 - {spec_orig['codigo']}",
            "nome": f"{spec_orig['nome']} + Indutor L1",
            "fisica": spec_orig["fisica"] + " Inclui indutor série L1 para modelar a reatância indutiva (Z'' > 0) dos cabos em alta frequência.",
            "params": [("L1", True, l1_seed, 1e-12, 1e-1)] + list(spec_orig["params"]),
            "func": lambda w_, p, _f=fn_orig: 1j * w_ * p["L1"] + _f(w_, p),
            "passos": [passo_l1] + list(spec_orig["passos"]),
        }

    modelos_para_testar = []
    if modo_indutor.startswith("Forçar"):
        for mb in modelos_base:
            modelos_para_testar.append(_criar_variante_com_l1(mb))
    elif modo_indutor.startswith("Sem indutor"):
        for mb in modelos_base:
            m_copy = dict(mb)
            m_copy["tem_l1"] = False
            modelos_para_testar.append(m_copy)
    else:
        # Modo Automático: avalia sem L1 e, se houver indutância detectada em alta frequência, compete também com L1
        for mb in modelos_base:
            m_copy = dict(mb)
            m_copy["tem_l1"] = False
            modelos_para_testar.append(m_copy)
            if diag["tem_indutancia_hf"]:
                modelos_para_testar.append(_criar_variante_com_l1(mb))

    resultados_dict: List[Dict[str, Any]] = []
    n_obs = 2 * n_pts

    for spec in modelos_para_testar:
        p_defs = spec["params"]
        k_params = len(p_defs)
        if n_obs <= k_params + 2:
            continue

        x0, lb, ub = [], [], []
        for _, is_log, seed_v, min_v, max_v in p_defs:
            val_c = float(np.clip(seed_v, min_v * 1.001, max_v * 0.999))
            if is_log:
                x0.append(np.log10(val_c))
                lb.append(np.log10(min_v))
                ub.append(np.log10(max_v))
            else:
                x0.append(val_c)
                lb.append(min_v)
                ub.append(max_v)

        def _unpack(vec, _defs=p_defs):
            d = {}
            for idx_p, (nome_p, is_log, _, _, _) in enumerate(_defs):
                d[nome_p] = float(10.0 ** vec[idx_p]) if is_log else float(vec[idx_p])
            return d

        def _residuos(vec, _spec=spec):
            d = _unpack(vec)
            zc = _spec["func"](w, d)
            r_re = (zc.real - zr_exp) / escala_peso
            r_im = (zc.imag - zi_exp) / escala_peso
            return np.concatenate([r_re, r_im])

        try:
            opt = least_squares(
                _residuos,
                x0=np.array(x0, dtype=float),
                bounds=(np.array(lb, dtype=float), np.array(ub, dtype=float)),
                method="trf",
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
                max_nfev=1200,
            )
        except Exception:
            continue

        p_vals = _unpack(opt.x)
        rss_w = float(np.sum(opt.fun ** 2))
        dof = max(1, n_obs - k_params)
        chi2_red = rss_w / dof

        erros_pct: Dict[str, float] = {}
        try:
            jac = opt.jac
            cov = chi2_red * np.linalg.pinv(jac.T @ jac + 1e-13 * np.eye(k_params))
            diag_cov = np.maximum(0.0, np.diag(cov))
            for idx_p, (nome_p, is_log, _, _, _) in enumerate(p_defs):
                sigma_theta = float(np.sqrt(diag_cov[idx_p]))
                if is_log:
                    erros_pct[nome_p] = float(min(999.9, 100.0 * np.log(10.0) * sigma_theta))
                else:
                    erros_pct[nome_p] = float(min(999.9, 100.0 * sigma_theta / max(1e-9, abs(opt.x[idx_p]))))
        except Exception:
            for nome_p, _, _, _, _ in p_defs:
                erros_pct[nome_p] = np.nan

        # Garantir ordenação R1/CPE1 = alta frequência e R2/CPE2 = baixa frequência nos modelos Duplo Voigt
        # mantendo `erros_pct` alinhado à mesma troca canônica.
        if spec["id"] in ("VOIGT_2_NO_RS", "RS_VOIGT_2"):
            c_eff1, _ = calc_c_efetiva_brug(p_vals["R1"], p_vals["CPE1-T"], p_vals["CPE1-P"])
            c_eff2, _ = calc_c_efetiva_brug(p_vals["R2"], p_vals["CPE2-T"], p_vals["CPE2-P"])
            tau1 = p_vals["R1"] * c_eff1
            tau2 = p_vals["R2"] * c_eff2
            if np.isfinite(tau1) and np.isfinite(tau2) and tau1 > tau2:
                p_vals["R1"], p_vals["R2"] = p_vals["R2"], p_vals["R1"]
                p_vals["CPE1-T"], p_vals["CPE2-T"] = p_vals["CPE2-T"], p_vals["CPE1-T"]
                p_vals["CPE1-P"], p_vals["CPE2-P"] = p_vals["CPE2-P"], p_vals["CPE1-P"]
                erros_pct["R1"], erros_pct["R2"] = erros_pct["R2"], erros_pct["R1"]
                erros_pct["CPE1-T"], erros_pct["CPE2-T"] = erros_pct["CPE2-T"], erros_pct["CPE1-T"]
                erros_pct["CPE1-P"], erros_pct["CPE2-P"] = erros_pct["CPE2-P"], erros_pct["CPE1-P"]

        z_calc = spec["func"](w, p_vals)
        erro_mod_pct = float(np.mean(np.abs(z_calc - z_exp) / np.maximum(np.abs(z_exp), 1e-12 * z_max)) * 100.0)

        rss_safe = max(rss_w, 1e-24)
        aic = float(n_obs * np.log(rss_safe / n_obs) + 2.0 * k_params)
        bic = float(n_obs * np.log(rss_safe / n_obs) + k_params * np.log(n_obs))

        derivados: Dict[str, float] = {}
        rs_val = p_vals.get("Rs", 0.0)
        if "C1" in p_vals:
            derivados["C1_eff (F)"] = float(p_vals["C1"])
            derivados["C1_brug (F)"] = float(p_vals["C1"])
            derivados["tau1 (s)"] = float(p_vals["R1"] * p_vals["C1"])
            derivados["f_pico1 (Hz)"] = float(1.0 / max(1e-18, 2.0 * np.pi * derivados["tau1 (s)"]))
        if "CPE1-T" in p_vals and "R1" in p_vals:
            c_hm1, c_br1 = calc_c_efetiva_brug(p_vals["R1"], p_vals["CPE1-T"], p_vals["CPE1-P"], rs_val)
            derivados["C1_eff (F)"] = c_hm1
            derivados["C1_brug (F)"] = c_br1
            derivados["tau1 (s)"] = float(p_vals["R1"] * c_hm1)
            derivados["f_pico1 (Hz)"] = float(1.0 / max(1e-18, 2.0 * np.pi * derivados["tau1 (s)"]))
        if "CPE2-T" in p_vals and "R2" in p_vals:
            c_hm2, c_br2 = calc_c_efetiva_brug(
                p_vals["R2"],
                p_vals["CPE2-T"],
                p_vals["CPE2-P"],
                rs_val + p_vals.get("R1", 0.0),
            )
            derivados["C2_eff (F)"] = c_hm2
            derivados["C2_brug (F)"] = c_br2
            derivados["tau2 (s)"] = float(p_vals["R2"] * c_hm2)
            derivados["f_pico2 (Hz)"] = float(1.0 / max(1e-18, 2.0 * np.pi * derivados["tau2 (s)"]))

        # Penalizações físicas contra parâmetros fantasmas ou mal condicionados
        penalidade = 0.0
        motivos = []

        if "Rs" in p_vals:
            r_tot_mod = p_vals.get("R1", 0.0) + p_vals.get("R2", 0.0)
            if p_vals["Rs"] < 0.0015 * r_tot_mod or erros_pct.get("Rs", 0.0) > 55.0:
                penalidade += 18.0
                motivos.append("Rs desprezível / erro alto")

        if "L1" in p_vals:
            if erros_pct.get("L1", 0.0) > 55.0:
                penalidade += 22.0
                motivos.append("L1 mal condicionado (erro >55%)")

        if "tau1 (s)" in derivados and "tau2 (s)" in derivados:
            ratio_tau = max(derivados["tau1 (s)"], derivados["tau2 (s)"]) / max(
                1e-18, min(derivados["tau1 (s)"], derivados["tau2 (s)"])
            )
            r_min_frac = min(p_vals["R1"], p_vals["R2"]) / max(1e-15, p_vals["R1"] + p_vals["R2"])
            if ratio_tau < 2.2:
                penalidade += 45.0
                motivos.append("Constantes τ1 e τ2 sobrepostas/redundantes")
            if r_min_frac < 0.025:
                penalidade += 40.0
                motivos.append("2º arco <2,5% da resistência total")

        if spec["id"] == "LADDER_NESTED_2":
            penalidade += 4.0

        if "W1-Aw" in p_vals and not diag["tem_warburg"] and erros_pct.get("W1-Aw", 0.0) > 25.0:
            penalidade += 35.0
            motivos.append("Sem cauda difusional clara")

        erros_principais = [
            v for k_n, v in erros_pct.items() if k_n not in ("Rs", "L1") and np.isfinite(v)
        ]
        if any(e > 65.0 for e in erros_principais):
            penalidade += 30.0
            motivos.append("Parâmetros mal condicionados (erro >65%)")

        score_selecao = float(bic + penalidade)
        if not (
            all(np.isfinite(v) for v in p_vals.values())
            and np.all(np.isfinite(z_calc.real))
            and np.all(np.isfinite(z_calc.imag))
            and np.isfinite(rss_w)
            and np.isfinite(chi2_red)
            and np.isfinite(erro_mod_pct)
            and np.isfinite(aic)
            and np.isfinite(bic)
            and np.isfinite(score_selecao)
        ):
            continue

        resultados_dict.append(
            {
                "id_modelo": spec["id"],
                "tem_l1": bool(spec["tem_l1"]),
                "codigo_zview": spec["codigo"],
                "nome_curto": spec["nome"],
                "interpretacao_fisica": spec["fisica"],
                "param_nomes": [p[0] for p in p_defs],
                "param_valores": p_vals,
                "param_erros_pct": erros_pct,
                "derivados": derivados,
                "z_calc_real": z_calc.real,
                "z_calc_imag": z_calc.imag,
                "chi2_red": chi2_red,
                "erro_medio_pct": erro_mod_pct,
                "aic": aic,
                "bic": bic,
                "score_selecao": score_selecao,
                "penalidade_motivo": "; ".join(motivos) if motivos else "Ajuste bem condicionado",
                "passos_zview": spec["passos"],
            }
        )

    resultados_dict.sort(key=lambda d: d["score_selecao"])
    return resultados_dict, diag


@st.cache_data(show_spinner=False, max_entries=32)
def executar_predicao_cnls_cached(
    f_tup: Tuple[float, ...],
    zr_tup: Tuple[float, ...],
    zi_tup: Tuple[float, ...],
    modo_peso: str,
    modo_indutor: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Wrapper cacheado (@st.cache_data) para a interface do Preditor ZView.
    Retorna apenas dicionários/arrays nativos serializáveis.
    """
    return _executar_predicao_cnls_puro(f_tup, zr_tup, zi_tup, modo_peso, modo_indutor)


# ==============================================================================
# MOTOR MODULAR DE DESENHO DO DIAGRAMA ELÉTRICO (COM OU SEM L1 E Rs)
# ==============================================================================
def _draw_box_elem(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    label_top: str,
    label_val: str,
    cor_borda: str = "#1B4F72",
    cor_fundo: str = "#EBF5FB",
) -> None:
    box = FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        linewidth=1.8,
        edgecolor=cor_borda,
        facecolor=cor_fundo,
        zorder=4,
    )
    ax.add_patch(box)
    ax.text(
        cx,
        cy + 0.03,
        label_top,
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color="#111111",
        zorder=5,
    )
    if label_val:
        ax.text(
            cx,
            cy - h / 2.0 - 0.18,
            label_val,
            ha="center",
            va="top",
            fontsize=8.3,
            color="#333333",
            zorder=5,
        )


def desenhar_esquema_zview(
    res: ResultadoCircuito,
    usar_virgula: bool = True,
    *,
    titulo_prefixo: str = "Topologia Recomendada ZView:",
    rotulo_r1_hf: str = "R1 (Alta f)",
    rotulo_r2_lf: str = "R2 (Baixa f)",
    rotulo_cpe1_filme: str = "CPE1 (Filme)",
) -> plt.Figure:
    """
    Desenha dinamicamente a cadeia de estágios em série/paralelo/escada do circuito recomendado,
    adaptando automaticamente o comprimento caso L1 e/ou Rs estejam presentes.
    """
    pv = res.param_valores

    def _f_ohm(v: float) -> str:
        if v >= 1e6:
            return f"{fmt_num(v / 1e6, 2, usar_virgula)} MΩ"
        if v >= 1e3:
            return f"{fmt_num(v / 1e3, 2, usar_virgula)} kΩ"
        return f"{fmt_num(v, 1, usar_virgula)} Ω"

    def _f_ind(v: float) -> str:
        if v >= 1e-3:
            return f"{fmt_num(v * 1e3, 2, usar_virgula)} mH"
        if v >= 1e-6:
            return f"{fmt_num(v * 1e6, 2, usar_virgula)} µH"
        return f"{v:.2e} H"

    def _f_cpe(t_key: str, p_key: str) -> str:
        return f"T={pv[t_key]:.2e}\nP={fmt_num(pv[p_key], 3, usar_virgula)}"

    # Montar lista sequencial de estágios topológicos
    estagios: List[Tuple] = []
    if res.tem_l1 and "L1" in pv:
        estagios.append(("series", ("L1", _f_ind(pv["L1"]), "#0E6251", "#E8F8F5")))
    if "Rs" in pv:
        estagios.append(("series", ("Rs", _f_ohm(pv["Rs"]), "#1E8449", "#EAFAF1")))

    mid = res.id_modelo
    if mid in ("R_CPE_NO_RS", "RS_R_CPE"):
        estagios.append(
            (
                "parallel",
                ("R1", _f_ohm(pv["R1"]), "#1B4F72", "#EBF5FB"),
                ("CPE1", _f_cpe("CPE1-T", "CPE1-P"), "#7D3C98", "#F5EEF8"),
            )
        )
    elif mid == "RS_R_C":
        estagios.append(
            (
                "parallel",
                ("R1", _f_ohm(pv["R1"]), "#1B4F72", "#EBF5FB"),
                ("C1", f"C={pv['C1']:.2e} F", "#B9770E", "#FEF9E7"),
            )
        )
    elif mid in ("VOIGT_2_NO_RS", "RS_VOIGT_2"):
        estagios.append(
            (
                "parallel",
                (rotulo_r1_hf, _f_ohm(pv["R1"]), "#1B4F72", "#EBF5FB"),
                ("CPE1", _f_cpe("CPE1-T", "CPE1-P"), "#7D3C98", "#F5EEF8"),
            )
        )
        estagios.append(
            (
                "parallel",
                (rotulo_r2_lf, _f_ohm(pv["R2"]), "#922B21", "#FDEDEC"),
                ("CPE2", _f_cpe("CPE2-T", "CPE2-P"), "#7D3C98", "#F5EEF8"),
            )
        )
    elif mid == "LADDER_NESTED_2":
        estagios.append(
            (
                "ladder",
                (rotulo_cpe1_filme, _f_cpe("CPE1-T", "CPE1-P"), "#7D3C98", "#F5EEF8"),
                ("R1", _f_ohm(pv["R1"]), "#1B4F72", "#EBF5FB"),
                ("R2", _f_ohm(pv["R2"]), "#922B21", "#FDEDEC"),
                ("CPE2", _f_cpe("CPE2-T", "CPE2-P"), "#7D3C98", "#F5EEF8"),
            )
        )
    elif mid == "RANDLES_WARBURG":
        estagios.append(
            (
                "randles_w",
                ("CPE1", _f_cpe("CPE1-T", "CPE1-P"), "#7D3C98", "#F5EEF8"),
                ("R1", _f_ohm(pv["R1"]), "#1B4F72", "#EBF5FB"),
                ("W1 (Warburg)", f"Aw={pv['W1-Aw']:.2e}", "#B9770E", "#FEF9E7"),
            )
        )
    else:  # VOIGT2_WARBURG
        estagios.append(
            (
                "parallel",
                (rotulo_r1_hf, _f_ohm(pv["R1"]), "#1B4F72", "#EBF5FB"),
                ("CPE1", _f_cpe("CPE1-T", "CPE1-P"), "#7D3C98", "#F5EEF8"),
            )
        )
        estagios.append(
            (
                "randles_w",
                ("CPE2", _f_cpe("CPE2-T", "CPE2-P"), "#7D3C98", "#F5EEF8"),
                ("R2", _f_ohm(pv["R2"]), "#922B21", "#FDEDEC"),
                ("W1 (Warburg)", f"Aw={pv['W1-Aw']:.2e}", "#B9770E", "#FEF9E7"),
            )
        )

    larguras_map = {"series": 1.85, "parallel": 2.90, "randles_w": 4.20, "ladder": 5.10}
    largura_total = 0.90 + sum(larguras_map[st_item[0]] for st_item in estagios)

    fig, ax = plt.subplots(figsize=(max(9.2, min(13.0, largura_total * 1.15)), 3.2), dpi=150)
    try:
        ax.set_xlim(0.0, largura_total)
        ax.set_ylim(-1.85, 1.95)
        ax.axis("off")

        lw = 2.0
        col_wire = "#222222"

        x_cur = 0.45
        ax.add_patch(Circle((x_cur - 0.08, 0.0), 0.08, facecolor="white", edgecolor=col_wire, linewidth=2.0, zorder=5))

        for item in estagios:
            tipo = item[0]
            if tipo == "series":
                lbl, val_s, cb, cf = item[1]
                ax.plot([x_cur, x_cur + 0.30], [0, 0], color=col_wire, lw=lw)
                _draw_box_elem(ax, x_cur + 0.925, 0.0, 1.25, 0.48, lbl, val_s, cb, cf)
                ax.plot([x_cur + 1.55, x_cur + 1.85], [0, 0], color=col_wire, lw=lw)
                x_cur += 1.85

            elif tipo == "parallel":
                top_el, bot_el = item[1], item[2]
                ax.plot([x_cur, x_cur + 0.35], [0, 0], color=col_wire, lw=lw)
                x_l, x_r = x_cur + 0.35, x_cur + 2.55
                ax.plot([x_l, x_l], [-0.75, 0.75], color=col_wire, lw=lw)
                ax.plot([x_r, x_r], [-0.75, 0.75], color=col_wire, lw=lw)
                ax.plot([x_l, x_r], [0.75, 0.75], color=col_wire, lw=lw)
                ax.plot([x_l, x_r], [-0.75, -0.75], color=col_wire, lw=lw)
                _draw_box_elem(ax, (x_l + x_r) / 2.0, 0.75, 1.45, 0.48, top_el[0], top_el[1], top_el[2], top_el[3])
                _draw_box_elem(ax, (x_l + x_r) / 2.0, -0.75, 1.45, 0.48, bot_el[0], bot_el[1], bot_el[2], bot_el[3])
                ax.plot([x_r, x_cur + 2.90], [0, 0], color=col_wire, lw=lw)
                x_cur += 2.90

            elif tipo == "randles_w":
                cpe_el, r_el, w_el = item[1], item[2], item[3]
                ax.plot([x_cur, x_cur + 0.35], [0, 0], color=col_wire, lw=lw)
                x_l, x_r = x_cur + 0.35, x_cur + 3.85
                ax.plot([x_l, x_l], [-0.75, 0.75], color=col_wire, lw=lw)
                ax.plot([x_r, x_r], [-0.75, 0.75], color=col_wire, lw=lw)
                ax.plot([x_l, x_r], [0.75, 0.75], color=col_wire, lw=lw)
                ax.plot([x_l, x_r], [-0.75, -0.75], color=col_wire, lw=lw)
                _draw_box_elem(ax, (x_l + x_r) / 2.0, 0.75, 1.50, 0.48, cpe_el[0], cpe_el[1], cpe_el[2], cpe_el[3])
                _draw_box_elem(ax, x_l + 0.95, -0.75, 1.30, 0.48, r_el[0], r_el[1], r_el[2], r_el[3])
                _draw_box_elem(ax, x_l + 2.55, -0.75, 1.45, 0.48, w_el[0], w_el[1], w_el[2], w_el[3])
                ax.plot([x_r, x_cur + 4.20], [0, 0], color=col_wire, lw=lw)
                x_cur += 4.20

            elif tipo == "ladder":
                cpe1_el, r1_el, r2_el, cpe2_el = item[1], item[2], item[3], item[4]
                ax.plot([x_cur, x_cur + 0.35], [0, 0], color=col_wire, lw=lw)
                x_l, x_r = x_cur + 0.35, x_cur + 4.75
                ax.plot([x_l, x_l], [-0.65, 1.05], color=col_wire, lw=lw)
                ax.plot([x_r, x_r], [-0.65, 1.05], color=col_wire, lw=lw)
                ax.plot([x_l, x_r], [1.05, 1.05], color=col_wire, lw=lw)
                _draw_box_elem(ax, (x_l + x_r) / 2.0, 1.05, 1.55, 0.46, cpe1_el[0], cpe1_el[1], cpe1_el[2], cpe1_el[3])

                # Ramo inferior com R1 em série com sub-bloco (R2 || CPE2)
                ax.plot([x_l, x_l + 0.35], [-0.65, -0.65], color=col_wire, lw=lw)
                _draw_box_elem(ax, x_l + 0.95, -0.65, 1.20, 0.46, r1_el[0], r1_el[1], r1_el[2], r1_el[3])
                ax.plot([x_l + 1.55, x_l + 1.95], [-0.65, -0.65], color=col_wire, lw=lw)
                xs_l, xs_r = x_l + 1.95, x_r - 0.35
                ax.plot([xs_l, xs_l], [-1.25, -0.05], color=col_wire, lw=lw)
                ax.plot([xs_r, xs_r], [-1.25, -0.05], color=col_wire, lw=lw)
                ax.plot([xs_l, xs_r], [-0.05, -0.05], color=col_wire, lw=lw)
                ax.plot([xs_l, xs_r], [-1.25, -1.25], color=col_wire, lw=lw)
                _draw_box_elem(ax, (xs_l + xs_r) / 2.0, -0.05, 1.30, 0.42, r2_el[0], r2_el[1], r2_el[2], r2_el[3])
                _draw_box_elem(ax, (xs_l + xs_r) / 2.0, -1.25, 1.30, 0.42, cpe2_el[0], cpe2_el[1], cpe2_el[2], cpe2_el[3])
                ax.plot([xs_r, x_r], [-0.65, -0.65], color=col_wire, lw=lw)
                ax.plot([x_r, x_cur + 5.10], [0, 0], color=col_wire, lw=lw)
                x_cur += 5.10

        ax.add_patch(Circle((x_cur + 0.08, 0.0), 0.08, facecolor="white", edgecolor=col_wire, linewidth=2.0, zorder=5))
        ax.set_title(
            f"{titulo_prefixo}  {res.codigo_zview}",
            fontsize=12.5,
            fontweight="bold",
            pad=8,
            color="#111111",
        )
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def gerar_espectro_sintetico_solartron(tipo: str) -> bytes:
    """Gera arquivo .z no padrão Solartron ZPlot para calibração imediata da interface."""
    f = np.logspace(6, -1, 65)
    w = 2.0 * np.pi * f
    rng = np.random.default_rng(42)

    if tipo == "1_arco_po":
        z = 45.0 + z_rcpe(w, 130e3, 1.6e-10, 0.94)
    elif tipo == "2_arcos_palha":
        z = 60.0 + z_rcpe(w, 480e3, 1.3e-10, 0.91) + z_rcpe(w, 360e3, 1.4e-8, 0.84)
    elif tipo == "2_arcos_indutor":
        z = 1j * w * 4.5e-6 + 85.0 + z_rcpe(w, 18e3, 2.2e-9, 0.91) + z_rcpe(w, 24e3, 1.8e-7, 0.86)
    else:
        z = 120.0 + 1.0 / (2.5e-10 * ((1j * w) ** 0.90) + 1.0 / (95e3 + z_warburg_semi(w, 42e3)))

    ruido = rng.normal(0, 0.004 * np.abs(z), size=(2, len(f)))
    z_noisy = (z.real + ruido[0]) + 1j * (z.imag + ruido[1])

    linhas = [
        "ZPLOT2 ASCII",
        "Instrument: Solartron 1260 Impedance Gain-Phase Analyzer",
        "End Comments",
        "Freq(Hz)\tAmpl\tBias\tTime(Sec)\tZ'(a)\tZ''(b)",
    ]
    for idx, freq in enumerate(f):
        linhas.append(
            f"{freq:.5e}\t0.1000\t0.0000\t{idx * 1.5:.2f}\t{z_noisy[idx].real:.5e}\t{z_noisy[idx].imag:.5e}"
        )
    return ("\n".join(linhas)).encode("utf-8")


def _exportar_formato_zplot_ascii(df_eis: pd.DataFrame) -> bytes:
    """Exporta o espectro filtrado em formato .z nativo compatível com abertura direta no ZView 2.9c."""
    linhas = [
        "ZPLOT2 ASCII",
        "Exported by Suite Analitica Modular (Filtered Spectrum for ZView 2.9c)",
        "End Comments",
        "Freq(Hz)\tAmpl\tBias\tTime(Sec)\tZ'(a)\tZ''(b)",
    ]
    if df_eis is None or df_eis.empty:
        return ("\n".join(linhas)).encode("utf-8")

    df_num = pd.DataFrame(
        {
            "Freq": pd.to_numeric(df_eis["Freq"], errors="coerce"),
            "Z_real": pd.to_numeric(df_eis["Z_real"], errors="coerce"),
            "Z_imag": pd.to_numeric(df_eis["Z_imag"], errors="coerce"),
        }
    )
    vals = df_num.to_numpy(dtype=float)
    mask = np.isfinite(vals).all(axis=1) & (df_num["Freq"].to_numpy(dtype=float) > 0.0)
    df_clean = df_num.loc[mask].sort_values("Freq", ascending=False).reset_index(drop=True)
    for idx_seq, row in enumerate(df_clean.itertuples(index=False)):
        linhas.append(
            f"{row.Freq:.6e}\t0.1000\t0.0000\t{float(idx_seq):.2f}\t{row.Z_real:.6e}\t{row.Z_imag:.6e}"
        )
    return ("\n".join(linhas)).encode("utf-8")


# ==============================================================================
# INTERFACE PRINCIPAL DO ADD-ON
# ==============================================================================
def _unidade_param_zview(nome_param: str) -> str:
    """Unidade do elemento ZView pelo nome (mesma convenção da tabela de chutes iniciais; '' = adimensional)."""
    if nome_param == "L1":
        return "H"
    if nome_param.startswith("R"):
        return "Ω"
    if nome_param.startswith("C1"):
        return "F"
    if nome_param.endswith("-T"):
        return "S·s^P"
    if nome_param.endswith("-P"):
        return ""
    return "Ω·s^-0.5"


def _amostra_da_chave_aba3(chave: str) -> str:
    """A Aba 3 publica 'legenda [arquivo]' (ou só o arquivo, se a legenda for igual a ele): devolve a legenda."""
    if chave.endswith("]") and " [" in chave:
        return chave[: chave.rindex(" [")]
    return chave


def _float_finito_ou_none(val: Any) -> Optional[float]:
    fval = float(val)
    return fval if np.isfinite(fval) else None


def _formatar_derivados_zview_markdown(
    derivados: Mapping[str, Any],
    *,
    rotulo_arco1: str = "Arco 1 (Alta f)",
    rotulo_arco2: str = "Arco 2 (Baixa f)",
    sem_rs_texto: str = "sem Rs",
) -> List[str]:
    """Formata capacitâncias efetivas, τ e f_pico em LaTeX omitindo valores não finitos."""
    def _fmt_sci_tex(chave: str, unid: str, texto_fallback: str = r"\text{—}") -> str:
        val = derivados.get(chave, float("nan"))
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return texto_fallback
        return f"{fv:.3e}\\text{{ {unid}}}" if np.isfinite(fv) else texto_fallback

    def _fmt_freq_tex(chave: str, casas: int) -> str:
        val = derivados.get(chave, float("nan"))
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return r"\text{—}"
        if not np.isfinite(fv):
            return r"\text{—}"
        if abs(fv) < 0.01 or abs(fv) >= 1e5:
            return f"{fv:.3e}\\text{{ Hz}}"
        return f"{fv:.{casas}f}\\text{{ Hz}}"

    partes: List[str] = []
    if "C1_eff (F)" in derivados:
        c1_hm_txt = _fmt_sci_tex("C1_eff (F)", "F")
        c1_br_txt = _fmt_sci_tex("C1_brug (F)", "F", texto_fallback=rf"\text{{— ({sem_rs_texto})}}")
        tau1_txt = _fmt_sci_tex("tau1 (s)", "s")
        fp1_txt = _fmt_freq_tex("f_pico1 (Hz)", 1)
        partes.append(
            f"- **{rotulo_arco1}:** $C_{{1,\\text{{HM}}}} = {c1_hm_txt}$ "
            f"| $C_{{1,\\text{{Brug}}}} = {c1_br_txt}$ "
            f"| $\\tau_1 = {tau1_txt}$ "
            f"($f_{{pico,1}} \\approx {fp1_txt}$)"
        )
    if "C2_eff (F)" in derivados:
        c2_hm_txt = _fmt_sci_tex("C2_eff (F)", "F")
        tau2_txt = _fmt_sci_tex("tau2 (s)", "s")
        fp2_txt = _fmt_freq_tex("f_pico2 (Hz)", 2)
        partes.append(
            f"- **{rotulo_arco2}:** $C_{{2,\\text{{HM}}}} = {c2_hm_txt}$ "
            f"| $\\tau_2 = {tau2_txt}$ "
            f"($f_{{pico,2}} \\approx {fp2_txt}$)"
        )
    return partes


def _montar_payload_registro_zview(
    ranking: List[ResultadoCircuito],
    diag_info: Dict[str, Any],
    meta_extra: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, Any]]:
    """Monta métricas escalares, unidades e metadados do modelo recomendado para registro/lote."""
    melhor = ranking[0]
    metricas: Dict[str, Any] = {
        "modelo": melhor.codigo_zview,
        "n_parametros": int(len(melhor.param_nomes)),
        "erro_medio": _float_finito_ou_none(melhor.erro_medio_pct),
        "chi2_red": _float_finito_ou_none(melhor.chi2_red),
        "AIC": _float_finito_ou_none(melhor.aic),
        "BIC": _float_finito_ou_none(melhor.bic),
        "Z_real_alta_freq": _float_finito_ou_none(diag_info["zr_hf"]),
        "KK_erro": _float_finito_ou_none(diag_info["kk_erro_pct"]),
        "n_picos": int(diag_info["n_picos"]),
    }
    unidades: Dict[str, str] = {"erro_medio": "%", "Z_real_alta_freq": "Ω", "KK_erro": "%"}

    for nome_param in melhor.param_nomes:
        metricas[nome_param] = _float_finito_ou_none(melhor.param_valores[nome_param])
        unidades[nome_param] = _unidade_param_zview(nome_param)
    for chave_deriv, valor_deriv in melhor.derivados.items():
        nome_deriv = chave_deriv.split(" (")[0]
        metricas[nome_deriv] = _float_finito_ou_none(valor_deriv)
        if "(" in chave_deriv:
            unidades[nome_deriv] = chave_deriv.split("(")[-1].rstrip(")")

    meta = dict(meta_extra)
    meta["ranking_top3"] = [m.codigo_zview for m in ranking[:3]]
    meta["incertezas_pct"] = {k: _float_finito_ou_none(v) for k, v in melhor.param_erros_pct.items()}
    return metricas, {k: v for k, v in unidades.items() if v and k in metricas}, meta


def _registrar_resultado_zview(
    coletor: ColetorResultados,
    amostra: str,
    ranking: List[ResultadoCircuito],
    diag_info: Dict[str, Any],
    meta_extra: Dict[str, Any],
) -> None:
    """Registra o modelo RECOMENDADO (1º do ranking): qualidade do ajuste, parâmetros ZView, derivados e diagnóstico."""
    metricas, unidades, meta = _montar_payload_registro_zview(ranking, diag_info, meta_extra)
    coletor.adicionar(amostra, metricas, unidades=unidades, meta=meta)


# ==============================================================================
# INTEGRAÇÃO COM PROCESSAMENTO EM LOTE (CAMADA 1 PURA — SEM CHAMADAS st.*)
# ==============================================================================
ZV_PESOS = ("Modulus (Padrão ZView)", "Proporcional à Escala Máxima")
ZV_INDUTORES = (
    "Automático (Se Z'' > 0 em alta f)",
    "Forçar inclusão de L1 em série",
    "Sem indutor L1 (Apenas R/C/CPE/W)",
)
ZV_PARAMETROS: Dict[str, Any] = {
    "faixa_log_f": None,
    "modo_peso": ZV_PESOS[0],
    "modo_indutor": ZV_INDUTORES[0],
}


def _zv_lote_parsear(conteudo: bytes, nome: str, opcoes: OpcoesParser, params: Dict[str, Any]) -> Any:
    del nome, params
    return extrair_solartron_eis(conteudo, opcoes=opcoes)


def _zv_lote_calcular(grupo: List[Any], params: Dict[str, Any]) -> List[Any]:
    from core.lote import SubResultado  # noqa: PLC0415

    if not SCIPY_AVAILABLE:
        raise RuntimeError("A biblioteca scipy não está instalada (pip install scipy): ZView indisponível.")

    arq = grupo[0]
    df_alvo = arq.dados[0]
    faixa = params.get("faixa_log_f")
    if faixa:
        faixa_log = (float(faixa[0]), float(faixa[1]))
    else:
        faixa_log = (
            float(np.floor(np.log10(df_alvo["Freq"].min()) * 10.0) / 10.0),
            float(np.ceil(np.log10(df_alvo["Freq"].max()) * 10.0) / 10.0),
        )
    lf = np.log10(df_alvo["Freq"])
    df_fit = (
        df_alvo[(lf >= faixa_log[0] - 1e-6) & (lf <= faixa_log[1] + 1e-6)]
        .sort_values("Freq", ascending=False)
        .reset_index(drop=True)
    )
    if len(df_fit) < 8:
        raise ValueError("A janela de frequência tem menos de 8 pontos experimentais.")

    modo_peso = str(params.get("modo_peso", ZV_PESOS[0]))
    modo_indutor = str(params.get("modo_indutor", ZV_INDUTORES[0]))
    ranking_raw, diag_info = _executar_predicao_cnls_puro(
        tuple(float(x) for x in df_fit["Freq"].values),
        tuple(float(x) for x in df_fit["Z_real"].values),
        tuple(float(x) for x in df_fit["Z_imag"].values),
        modo_peso=modo_peso,
        modo_indutor=modo_indutor,
    )
    ranking = [ResultadoCircuito(**d) for d in ranking_raw]
    if not ranking:
        raise ValueError("Não foi possível convergir nenhum modelo sobre os dados fornecidos.")

    metricas, unidades, meta = _montar_payload_registro_zview(
        ranking,
        diag_info,
        {
            "arquivo": arq.nome,
            "janela_log_f": [faixa_log[0], faixa_log[1]],
            "n_pontos": int(len(df_fit)),
            "ponderacao": modo_peso,
            "indutor": modo_indutor,
        },
    )
    return [SubResultado(metricas=metricas, unidades=unidades, meta=meta, dados={"df": df_fit, "melhor": ranking[0]})]


def _zv_lote_figura(sub: Any, id_saida: str, cfg_plot: dict) -> Any:
    melhor = sub.dados["melhor"]
    if id_saida == "esquema":
        fig = desenhar_esquema_zview(melhor, bool(cfg_plot.get("usar_virgula", True)))
        try:
            fig.patch.set_facecolor("white")
            return fig
        except Exception:
            plt.close(fig)
            raise
    df = sub.dados["df"]
    fig, ax = nova_figura_origin(cfg_plot, "Z' (Ω)", "-Z'' (Ω)", labelpad=7)
    try:
        fig.patch.set_facecolor("white")
        ax.plot(df["Z_real"], df["minus_Z_imag"], "o", color="#000000", markersize=4, label="Dados")
        ax.plot(melhor.z_calc_real, -melhor.z_calc_imag, "-", color="#E60000", linewidth=1.6, label=f"Modelo: {melhor.codigo_zview}")
        ax.set_aspect("equal", adjustable="datalim")
        legenda_origin(ax, cfg_plot, loc="best")
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def _zv_lote_figura_grupo(
    series: List[Tuple[str, Any]],
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Any:
    if id_saida == "esquema":
        return _zv_lote_figura(series[0][1], id_saida, cfg_plot)
    from core.lote import MARCADORES_CONJUNTA, aplicar_titulo_se_houver, rotulo_serie_grupo  # noqa: PLC0415

    lw, ms = estilo_serie_cfg(cfg_plot)
    fig, ax = nova_figura_origin(cfg_plot, "Z' (Ω)", "-Z'' (Ω)", labelpad=7)
    try:
        fig.patch.set_facecolor("white")
        for idx, (amostra, sub) in enumerate(series):
            df = sub.dados["df"]
            melhor = sub.dados["melhor"]
            cor = cor_da_paleta(idx, cfg_plot)
            mk = MARCADORES_CONJUNTA[idx % len(MARCADORES_CONJUNTA)]
            rot = rotulo_serie_grupo(amostra, sub, idx, rotulos_custom)
            ax.plot(
                df["Z_real"],
                df["minus_Z_imag"],
                mk,
                color=cor,
                markersize=max(3.2, ms - 0.4),
                label=f"{rot} ({melhor.codigo_zview})",
                zorder=3,
            )
            ax.plot(melhor.z_calc_real, -melhor.z_calc_imag, "-", color=cor, linewidth=max(1.1, lw), zorder=4)
        ax.set_aspect("equal", adjustable="datalim")
        aplicar_titulo_se_houver(ax, titulo_custom, cfg_plot)
        legenda_origin(ax, cfg_plot, loc="best")
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def get_batch_spec() -> Any:
    """Especificação plug-and-play para processamento em lote do Preditor ZView."""
    from core.lote import ParametroLote, SaidaLote, TecnicaLote  # noqa: PLC0415

    return TecnicaLote(
        id="zview",
        rotulo="Circuito equivalente (ZView)",
        tecnica_resultados=registro_central.TEC_ZVIEW,
        extensoes=(".z", ".dat", ".txt", ".csv"),
        palavras_chave=("zview", "circuito", "cnls", "fit"),
        saidas=(
            SaidaLote("nyquist_ajuste", "Nyquist: dados × modelo recomendado"),
            SaidaLote("esquema", "Esquema do circuito"),
        ),
        saidas_padrao=("nyquist_ajuste",),
        parametros_padrao=dict(ZV_PARAMETROS),
        parsear=_zv_lote_parsear,
        calcular=_zv_lote_calcular,
        gerar_saida=_zv_lote_figura,
        permite_replicas=False,
        descricao="Ajusta a biblioteca de circuitos e registra o modelo recomendado (1 arquivo por amostra).",
        gerar_figura_grupo=_zv_lote_figura_grupo,
        parametros_schema=(
            ParametroLote(
                chave="modo_peso",
                rotulo="Ponderação do CNLS",
                tipo="select",
                padrao=ZV_PESOS[0],
                opcoes=ZV_PESOS,
            ),
            ParametroLote(
                chave="modo_indutor",
                rotulo="Indutor L1 em série",
                tipo="select",
                padrao=ZV_INDUTORES[0],
                opcoes=ZV_INDUTORES,
            ),
            ParametroLote(
                chave="faixa_log_f",
                rotulo="faixa de frequência do ajuste (log₁₀ f)",
                tipo="range_optional",
                padrao=None,
                min_val=-1.0,
                max_val=6.0,
                step=0.25,
            ),
        ),
        ordem=float(ORDER),
    )


@st.cache_data(show_spinner=False, max_entries=64)
def _extrair_solartron_zview_cached(
    sha1_bytes: str,
    nome_arquivo: str,
    opcoes_tup: Tuple[str, str, str, int],
    _conteudo_bytes: bytes,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Extrai espectro Solartron com cache apenas em `DataFrame` e dict primitivo (Camada 2)."""
    del sha1_bytes, nome_arquivo
    df_s, meta_s = extrair_solartron_eis(
        _conteudo_bytes,
        opcoes=OpcoesParser(*opcoes_tup),
    )
    return df_s, meta_leitura_para_dict(meta_s)


def _extrair_solartron_zview_ui(
    conteudo_bytes: bytes,
    *,
    nome_arquivo: str = "",
    opcoes: Optional[OpcoesParser] = None,
) -> Tuple[pd.DataFrame, ResultadoLeituraTabela]:
    op = opcoes if opcoes is not None else OpcoesParser()
    sha1 = hashlib.sha1(conteudo_bytes).hexdigest()
    df_s, meta_d = _extrair_solartron_zview_cached(
        sha1,
        str(nome_arquivo),
        op.to_cache_tuple(),
        conteudo_bytes,
    )
    return df_s.copy(), dict_para_meta_leitura(meta_d)


def _construir_opcoes_fonte_zview(
    origens_eis: Sequence[Mapping[str, Any]],
    pacotes_por_origem: Mapping[str, Mapping[str, Any]],
    arqs_aba3_legado: Sequence[str],
    *,
    rotulo_nenhum: str = "Nenhum (usar arquivo enviado acima)",
    prefixo_aba3: str = "📂 Reutilizar da Aba 3:",
    rotulos_demos: Optional[Mapping[str, str]] = None,
) -> Tuple[List[str], Dict[str, str], Dict[str, Tuple[str, str, int, int, Dict[str, Any]]], int]:
    """
    Constrói opções de origem compartilhada/demo usando IDs estáveis `(origem_id, nome_arquivo/sha1)`
    separados dos rótulos exibidos em `format_func`, preservando seleção ao renomear legendas.
    """
    opcoes_ids: List[str] = ["__none__"]
    rotulos_por_id: Dict[str, str] = {"__none__": rotulo_nenhum}
    mapa_opcoes_share: Dict[str, Tuple[str, str, int, int, Dict[str, Any]]] = {}

    vistos_id_share: set[str] = set()
    vistos_lbl_share: set[str] = set()
    n_compartilhados = 0

    for orig in origens_eis:
        oid = str(orig.get("origem_id") or "")
        pac = pacotes_por_origem.get(oid)
        if pac is None:
            continue
        itens_pac = list(pac.get("itens") or [])
        n_it_pac = len(itens_pac)
        for idx_it, it in enumerate(itens_pac):
            nome_arq_it = str(it.get("nome_arquivo") or "")
            rot_it = str(it.get("rotulo") or nome_arq_it)
            sha_it = str(it.get("sha1") or "")
            id_base = nome_arq_it or str(it.get("nome_canonico") or "") or sha_it[:16] or f"item_{idx_it}"
            opt_id = f"share::{oid}::{id_base}"
            if opt_id in vistos_id_share:
                suf = sha_it[:10] if sha_it else f"#{idx_it + 1}"
                cand_id = f"{opt_id}::{suf}"
                if cand_id in vistos_id_share:
                    cand_id = f"{cand_id}::#{idx_it + 1}"
                opt_id = cand_id
            vistos_id_share.add(opt_id)

            if rot_it and nome_arq_it and rot_it != nome_arq_it:
                base_lbl = f"📂 [{pac['origem_rotulo']}] {rot_it} ({nome_arq_it})"
            else:
                base_lbl = f"📂 [{pac['origem_rotulo']}] {nome_arq_it or rot_it}"
            lbl_opt = base_lbl
            if lbl_opt in vistos_lbl_share:
                lbl_opt = f"{base_lbl} (#{idx_it + 1})"
            vistos_lbl_share.add(lbl_opt)

            opcoes_ids.append(opt_id)
            rotulos_por_id[opt_id] = lbl_opt
            mapa_opcoes_share[opt_id] = (
                str(pac.get("origem_id") or oid),
                str(pac.get("origem_rotulo") or oid),
                int(pac.get("versao", 1)),
                n_it_pac,
                dict(it),
            )
            n_compartilhados += 1

    for k_a in arqs_aba3_legado:
        opt_id_a3 = f"aba3::{k_a}"
        opcoes_ids.append(opt_id_a3)
        rotulos_por_id[opt_id_a3] = f"{prefixo_aba3} {k_a}"
        n_compartilhados += 1

    demos_padrao = (
        ("demo::1_arco_po", "🧪 Exemplo 1: P3HT Pó (1 Semicírculo Homogêneo)"),
        ("demo::2_arcos_palha", "🧪 Exemplo 2: P3HT 'Palha' (2 Semicírculos / 2 Picos no Bode)"),
        ("demo::warburg", "🧪 Exemplo 3: Filme com Difusão de Umidade (Warburg)"),
        ("demo::2_arcos_indutor", "🧪 Exemplo 4: Alta Frequência com Indutância de Cabo (L1)"),
    )
    for d_id, d_lbl_padrao in demos_padrao:
        opcoes_ids.append(d_id)
        rotulos_por_id[d_id] = rotulos_demos.get(d_id, d_lbl_padrao) if rotulos_demos else d_lbl_padrao

    return opcoes_ids, rotulos_por_id, mapa_opcoes_share, n_compartilhados


def _podar_sliders_zview(
    chave_ativa: Optional[str] = None,
    store: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Remove chaves antigas `zv_f_slider` / `zv_f_slider_*` quando a faixa muda ou não há espectro."""
    alvo = st.session_state if store is None else store
    removidas = 0
    for k in list(alvo.keys()):
        if not isinstance(k, str):
            continue
        if k == "zv_f_slider" or k.startswith("zv_f_slider_"):
            if chave_ativa is None or k != chave_ativa:
                del alvo[k]
                removidas += 1
    return removidas


def _tr(chave: str, **kwargs: Any) -> str:
    idioma = st.session_state.get("idioma", DEFAULT_LOCALE)
    return t(f"addons.zview_preditor.{chave}", lang=idioma, **kwargs)


def _nome_curto_modelo_ui(res: ResultadoCircuito) -> str:
    mapa = {
        "R_CPE_NO_RS": _tr("modelo_r_cpe_no_rs_nome"),
        "RS_R_CPE": _tr("modelo_rs_r_cpe_nome"),
        "RS_R_C": _tr("modelo_rs_r_c_nome"),
        "VOIGT_2_NO_RS": _tr("modelo_voigt_2_no_rs_nome"),
        "RS_VOIGT_2": _tr("modelo_rs_voigt_2_nome"),
        "LADDER_NESTED_2": _tr("modelo_ladder_nested_2_nome"),
        "RANDLES_WARBURG": _tr("modelo_randles_warburg_nome"),
        "VOIGT2_WARBURG": _tr("modelo_voigt2_warburg_nome"),
    }
    base = mapa.get(res.id_modelo, res.nome_curto)
    return f"{base}{_tr('sufixo_indutor_l1')}" if res.tem_l1 else base


def _interpretacao_fisica_ui(res: ResultadoCircuito) -> str:
    mapa = {
        "R_CPE_NO_RS": _tr("modelo_r_cpe_no_rs_fisica"),
        "RS_R_CPE": _tr("modelo_rs_r_cpe_fisica"),
        "RS_R_C": _tr("modelo_rs_r_c_fisica"),
        "VOIGT_2_NO_RS": _tr("modelo_voigt_2_no_rs_fisica"),
        "RS_VOIGT_2": _tr("modelo_rs_voigt_2_fisica"),
        "LADDER_NESTED_2": _tr("modelo_ladder_nested_2_fisica"),
        "RANDLES_WARBURG": _tr("modelo_randles_warburg_fisica"),
        "VOIGT2_WARBURG": _tr("modelo_voigt2_warburg_fisica"),
    }
    base = mapa.get(res.id_modelo, res.interpretacao_fisica)
    return f"{base} {_tr('fisica_sufixo_l1')}" if res.tem_l1 else base


def _passos_zview_ui(res: ResultadoCircuito) -> List[str]:
    mapa: Dict[str, List[str]] = {
        "R_CPE_NO_RS": [
            _tr("modelo_r_cpe_no_rs_passo_1"),
            _tr("modelo_r_cpe_no_rs_passo_2"),
            _tr("modelo_r_cpe_no_rs_passo_3"),
            _tr("modelo_r_cpe_no_rs_passo_4"),
        ],
        "RS_R_CPE": [
            _tr("modelo_rs_r_cpe_passo_1"),
            _tr("modelo_rs_r_cpe_passo_2"),
            _tr("modelo_rs_r_cpe_passo_3"),
        ],
        "RS_R_C": [
            _tr("modelo_rs_r_c_passo_1"),
            _tr("modelo_rs_r_c_passo_2"),
            _tr("modelo_rs_r_c_passo_3"),
        ],
        "VOIGT_2_NO_RS": [
            _tr("modelo_voigt_2_no_rs_passo_1"),
            _tr("modelo_voigt_2_no_rs_passo_2"),
            _tr("modelo_voigt_2_no_rs_passo_3"),
            _tr("modelo_voigt_2_no_rs_passo_4"),
        ],
        "RS_VOIGT_2": [
            _tr("modelo_rs_voigt_2_passo_1"),
            _tr("modelo_rs_voigt_2_passo_2"),
            _tr("modelo_rs_voigt_2_passo_3"),
        ],
        "LADDER_NESTED_2": [
            _tr("modelo_ladder_nested_2_passo_1"),
            _tr("modelo_ladder_nested_2_passo_2"),
            _tr("modelo_ladder_nested_2_passo_3"),
        ],
        "RANDLES_WARBURG": [
            _tr("modelo_randles_warburg_passo_1"),
            _tr("modelo_randles_warburg_passo_2"),
            _tr("modelo_randles_warburg_passo_3"),
        ],
        "VOIGT2_WARBURG": [
            _tr("modelo_voigt2_warburg_passo_1"),
            _tr("modelo_voigt2_warburg_passo_2"),
        ],
    }
    passos = list(mapa.get(res.id_modelo, res.passos_zview))
    return ([_tr("passo_indutor_l1")] + passos) if res.tem_l1 else passos


def _traduzir_penalidade_motivo_ui(motivo_bruto: str) -> str:
    mapa = {
        "Ajuste bem condicionado": _tr("motivo_bem_condicionado"),
        "Rs desprezível / erro alto": _tr("motivo_rs_desprezivel"),
        "L1 mal condicionado (erro >55%)": _tr("motivo_l1_mal_cond"),
        "Constantes τ1 e τ2 sobrepostas/redundantes": _tr("motivo_tau_sobrepostas"),
        "2º arco <2,5% da resistência total": _tr("motivo_arco2_pequeno"),
        "Sem cauda difusional clara": _tr("motivo_sem_warburg"),
        "Parâmetros mal condicionados (erro >65%)": _tr("motivo_params_mal_cond"),
    }
    partes = [p.strip() for p in str(motivo_bruto or "").split(";") if p.strip()]
    return "; ".join(mapa.get(p, p) for p in partes) if partes else str(motivo_bruto or "")


def _render_corpo(cfg_plot: dict, coletor: ColetorResultados) -> None:
    usar_virgula = bool(cfg_plot.get("usar_virgula", True))

    cabecalho_secao(
        _tr("cabecalho_titulo"),
        _tr("cabecalho_descricao"),
    )

    if not SCIPY_AVAILABLE:
        st.error(_tr("erro_scipy_ausente"))
        return

    col_src1, col_src2 = st.columns([1.9, 1.3])
    with col_src1:
        arquivos_zv = uploader_arquivos(
            "zv",
            _tr("uploader_label"),
            tipos=("z", "dat", "txt", "csv"),
            key_uploader="zv_uploader",
        )
    with col_src2:
        origens_eis = listar_origens_eis_disponiveis(
            _ID_SHARE_ZVIEW,
            estado=st.session_state,
            exigir_bytes=False,
        )
        ids_origens_eis = {o["origem_id"] for o in origens_eis}
        pacotes_por_origem: Dict[str, Dict[str, Any]] = {}
        for orig in origens_eis:
            pac = obter_espectros_compartilhados(orig["origem_id"], estado=st.session_state)
            if pac is not None:
                pacotes_por_origem[orig["origem_id"]] = pac

        arqs_aba3 = (
            []
            if "eis_solartron" in ids_origens_eis
            else list(st.session_state.get("eis_carregados_aba3", {}).keys())
        )
        rotulos_demos_ui = {
            "demo::1_arco_po": _tr("demo_1_arco_po"),
            "demo::2_arcos_palha": _tr("demo_2_arcos_palha"),
            "demo::warburg": _tr("demo_warburg"),
            "demo::2_arcos_indutor": _tr("demo_2_arcos_indutor"),
        }
        opcoes_ids, rotulos_por_id, mapa_opcoes_share, n_disp_share = _construir_opcoes_fonte_zview(
            origens_eis,
            pacotes_por_origem,
            arqs_aba3,
            rotulo_nenhum=_tr("fonte_nenhum"),
            prefixo_aba3=_tr("fonte_prefixo_aba3"),
            rotulos_demos=rotulos_demos_ui,
        )

        sel_atual_zv = st.session_state.get("zv_src_sel")
        if sel_atual_zv is not None and sel_atual_zv not in opcoes_ids:
            lbl_para_id = {v: k for k, v in rotulos_por_id.items()}
            if sel_atual_zv in lbl_para_id:
                st.session_state["zv_src_sel"] = lbl_para_id[sel_atual_zv]
            else:
                st.session_state.pop("zv_src_sel", None)

        fonte_aux = st.selectbox(
            _tr("fonte_aux_label"),
            options=opcoes_ids,
            index=0,
            format_func=lambda oid: rotulos_por_id.get(oid, str(oid)),
            key="zv_src_sel",
        )

        if fonte_aux in mapa_opcoes_share and not arquivos_zv:
            _, orot_sel, over_sel, n_ativos_sel, _ = mapa_opcoes_share[fonte_aux]
            st.info(
                _tr(
                    "info_origem_compartilhada",
                    origem=orot_sel,
                    qtd=n_ativos_sel,
                    versao=over_sel,
                )
            )
            c_zv_s, c_zv_d = st.columns(2)
            c_zv_s.button(
                _tr("btn_sincronizar"),
                key="zv_btn_sync_aba3",
                use_container_width=True,
                help=_tr("help_btn_sincronizar"),
            )

            def _desvincular_zv_cb() -> None:
                st.session_state.pop("zv_src_sel", None)
                _podar_sliders_zview(None)

            c_zv_d.button(
                _tr("btn_desvincular"),
                key="zv_btn_desv_share",
                on_click=_desvincular_zv_cb,
                use_container_width=True,
                help=_tr("help_btn_desvincular"),
            )
        else:
            versao_aba3 = int(st.session_state.get("eis_aba3_versao", 0))
            st.caption(
                _tr("caption_compartilhados", qtd=n_disp_share, versao=versao_aba3)
            )
            st.button(
                _tr("btn_sync_compartilhados"),
                key="zv_btn_sync_aba3",
                use_container_width=True,
                help=_tr("help_btn_sync_compartilhados"),
            )

    opcoes_parser, slot_diag = render_painel_override_parser("zv")
    entrada = EntradaArquivos(arquivos_zv, opcoes_parser, slot_diag, "zv")

    df_alvo_zv: Optional[pd.DataFrame] = None
    nome_alvo_zv = ""
    amostra_registro: Optional[str] = None  # None = não registrar (exemplos sintéticos não são medições)

    if not entrada.vazia:
        lidos = ler_arquivos(
            entrada,
            _extrair_solartron_zview_ui,
            nome_kwarg="nome_arquivo",
            contexto_erro=_tr("ctx_arquivo_solartron"),
        )
        if not lidos:
            _podar_sliders_zview(None)
            publicar_espectros_eis_ui(_ID_SHARE_ZVIEW, f"{ICON} {TITLE}", [])
            return
        df_alvo_zv, _meta_zv = lidos[0].resultado
        nome_alvo_zv = lidos[0].nome
        amostra_registro = registro_central.amostra_de_arquivo(nome_alvo_zv)
        raw_zv = arquivos_zv[0].getvalue()
        can_zv = amostra_registro or nome_alvo_zv
        publicar_espectros_eis_ui(
            _ID_SHARE_ZVIEW,
            f"{ICON} {TITLE}",
            [
                normalizar_item_compartilhado(
                    nome_alvo_zv,
                    conteudo_bytes=raw_zv,
                    df=df_alvo_zv,
                    nome_canonico=can_zv,
                    rotulo=can_zv,
                )
            ],
        )
    elif fonte_aux in mapa_opcoes_share:
        publicar_espectros_eis_ui(_ID_SHARE_ZVIEW, f"{ICON} {TITLE}", [])
        _, _, _, _, item_sel = mapa_opcoes_share[fonte_aux]
        nome_alvo_zv = str(item_sel.get("nome_arquivo") or item_sel.get("nome_canonico") or "espectro.z")
        if isinstance(item_sel.get("df"), pd.DataFrame) and not item_sel["df"].empty:
            df_alvo_zv = item_sel["df"].copy()
        elif item_sel.get("conteudo_bytes"):
            df_alvo_zv, _ = _extrair_solartron_zview_ui(
                bytes(item_sel["conteudo_bytes"]),
                nome_arquivo=nome_alvo_zv,
                opcoes=opcoes_parser,
            )
        amostra_registro = registro_central.amostra_de_arquivo(nome_alvo_zv)
    elif fonte_aux.startswith("aba3::"):
        publicar_espectros_eis_ui(_ID_SHARE_ZVIEW, f"{ICON} {TITLE}", [])
        chave = fonte_aux[len("aba3::"):]
        mapa_aba3 = st.session_state.get("eis_carregados_aba3", {})
        if chave in mapa_aba3:
            df_alvo_zv = mapa_aba3[chave].copy()
            nome_alvo_zv = chave
            amostra_registro = _amostra_da_chave_aba3(chave)
    elif fonte_aux == "demo::1_arco_po":
        publicar_espectros_eis_ui(_ID_SHARE_ZVIEW, f"{ICON} {TITLE}", [])
        nome_alvo_zv = "Simulacao_P3HT_Po_1Arco.z"
        df_alvo_zv, _ = _extrair_solartron_zview_ui(
            gerar_espectro_sintetico_solartron("1_arco_po"),
            nome_arquivo=nome_alvo_zv,
        )
    elif fonte_aux == "demo::2_arcos_palha":
        publicar_espectros_eis_ui(_ID_SHARE_ZVIEW, f"{ICON} {TITLE}", [])
        nome_alvo_zv = "Simulacao_P3HT_Palha_2Arcos.z"
        df_alvo_zv, _ = _extrair_solartron_zview_ui(
            gerar_espectro_sintetico_solartron("2_arcos_palha"),
            nome_arquivo=nome_alvo_zv,
        )
    elif fonte_aux == "demo::warburg":
        publicar_espectros_eis_ui(_ID_SHARE_ZVIEW, f"{ICON} {TITLE}", [])
        nome_alvo_zv = "Simulacao_Randles_Warburg.z"
        df_alvo_zv, _ = _extrair_solartron_zview_ui(
            gerar_espectro_sintetico_solartron("warburg"),
            nome_arquivo=nome_alvo_zv,
        )
    elif fonte_aux == "demo::2_arcos_indutor":
        publicar_espectros_eis_ui(_ID_SHARE_ZVIEW, f"{ICON} {TITLE}", [])
        nome_alvo_zv = "Simulacao_Indutor_L1_AltaFreq.z"
        df_alvo_zv, _ = _extrair_solartron_zview_ui(
            gerar_espectro_sintetico_solartron("2_arcos_indutor"),
            nome_arquivo=nome_alvo_zv,
        )
    else:
        publicar_espectros_eis_ui(_ID_SHARE_ZVIEW, f"{ICON} {TITLE}", [])

    if df_alvo_zv is None or df_alvo_zv.empty:
        _podar_sliders_zview(None)
        msg_sem_dados(_tr("sem_dados_msg"))
        return

    zc1, zc2, zc3, zc4 = st.columns([1.6, 1.2, 1.3, 0.9])
    log_f_min = float(np.floor(np.log10(max(1e-9, df_alvo_zv["Freq"].min())) * 10.0) / 10.0)
    log_f_max = float(np.ceil(np.log10(max(1e-8, df_alvo_zv["Freq"].max())) * 10.0) / 10.0)
    chave_slider_zv = f"zv_f_slider_{log_f_min:.2f}_{log_f_max:.2f}" if log_f_max > log_f_min else None
    _podar_sliders_zview(chave_slider_zv)
    if chave_slider_zv is not None:
        faixa_log_f = zc1.slider(
            _tr("slider_freq_label"),
            min_value=log_f_min,
            max_value=log_f_max,
            value=(log_f_min, log_f_max),
            step=0.1,
            help=_tr("slider_freq_help"),
            key=chave_slider_zv,
        )
    else:
        faixa_log_f = (log_f_min, log_f_max)
    opcoes_peso_zv = ["Modulus (Padrão ZView)", "Proporcional à Escala Máxima"]
    rotulos_peso_zv = {
        "Modulus (Padrão ZView)": _tr("peso_modulus"),
        "Proporcional à Escala Máxima": _tr("peso_proporcional"),
    }
    opcoes_l1_zv = [
        "Automático (Se Z'' > 0 em alta f)",
        "Forçar inclusão de L1 em série",
        "Sem indutor L1 (Apenas R/C/CPE/W)",
    ]
    rotulos_l1_zv = {
        "Automático (Se Z'' > 0 em alta f)": _tr("l1_auto"),
        "Forçar inclusão de L1 em série": _tr("l1_forcar"),
        "Sem indutor L1 (Apenas R/C/CPE/W)": _tr("l1_sem"),
    }
    opcoes_unid_zv = ["kΩ", "Ω", "MΩ"]
    modo_peso_zv = zc2.selectbox(
        _tr("ponderacao_cnls_label"),
        opcoes_peso_zv,
        index=obter_indice_opcao_sessao(st.session_state, "zview", "zv_peso", opcoes_peso_zv, 0),
        format_func=lambda opt: rotulos_peso_zv.get(opt, opt),
        key="zv_peso",
    )
    modo_indutor_zv = zc3.selectbox(
        _tr("indutor_l1_label"),
        opcoes_l1_zv,
        index=obter_indice_opcao_sessao(st.session_state, "zview", "zv_l1_mode", opcoes_l1_zv, 0),
        format_func=lambda opt: rotulos_l1_zv.get(opt, opt),
        help=_tr("indutor_l1_help"),
        key="zv_l1_mode",
    )
    unid_zv_plot = zc4.selectbox(
        _tr("unidade_grafica_label"),
        opcoes_unid_zv,
        index=obter_indice_opcao_sessao(st.session_state, "zview", "zv_unid_p", opcoes_unid_zv, 0),
        key="zv_unid_p",
    )
    salvar_param_sessao(st.session_state, "zview", "zv_peso", str(modo_peso_zv))
    salvar_param_sessao(st.session_state, "zview", "zv_l1_mode", str(modo_indutor_zv))
    salvar_param_sessao(st.session_state, "zview", "zv_unid_p", str(unid_zv_plot))

    df_fit = (
        df_alvo_zv[
            (np.log10(df_alvo_zv["Freq"]) >= faixa_log_f[0] - 1e-6)
            & (np.log10(df_alvo_zv["Freq"]) <= faixa_log_f[1] + 1e-6)
        ]
        .sort_values("Freq", ascending=False)
        .reset_index(drop=True)
    )

    if len(df_fit) < 8:
        msg_aviso(_tr("aviso_min_8_pontos"))
        return

    f_tup = tuple(float(x) for x in df_fit["Freq"].values)
    zr_tup = tuple(float(x) for x in df_fit["Z_real"].values)
    zi_tup = tuple(float(x) for x in df_fit["Z_imag"].values)

    try:
        with st.spinner(_tr("spinner_ajustando")):
            ranking_raw, diag_info = executar_predicao_cnls_cached(
                f_tup,
                zr_tup,
                zi_tup,
                modo_peso=modo_peso_zv,
                modo_indutor=modo_indutor_zv,
            )
    except ValueError as exc:
        st.error(str(exc))
        return

    ranking_modelos = [ResultadoCircuito(**d) for d in ranking_raw]
    if not ranking_modelos:
        st.error(_tr("erro_convergencia"))
        return

    if amostra_registro is not None:
        _registrar_resultado_zview(
            coletor,
            amostra_registro,
            ranking_modelos,
            diag_info,
            {
                "arquivo": nome_alvo_zv,
                "janela_log_f": [float(faixa_log_f[0]), float(faixa_log_f[1])],
                "n_pontos": int(len(df_fit)),
                "ponderacao": modo_peso_zv,
                "indutor": modo_indutor_zv,
            },
        )

    # 1. DIAGNÓSTICO AUTOMÁTICO DO ESPECTRO
    st.markdown(f"#### {_tr('sec1_titulo')}")
    d1, d2, d3, d4 = st.columns(4)
    picos_txt = ", ".join(
        [f"{fp:.1f} Hz" if fp < 1000 else f"{fp / 1e3:.1f} kHz" for fp in diag_info["picos_freq"]]
    )
    d1.metric(
        _tr("metrica_constantes_cap"),
        _tr("metrica_n_picos", qtd=diag_info["n_picos"]),
        _tr("metrica_fpico_delta", picos=picos_txt),
    )
    d2.metric(
        _tr("metrica_rs_hf"),
        f"{diag_info['zr_hf']:.1f} Ω",
        _tr("metrica_rs_relevante") if diag_info["rs_relevante"] else _tr("metrica_rs_desprezivel"),
    )
    sim_txt = _tr("sim")
    nao_txt = _tr("nao")
    d3.metric(
        _tr("metrica_ind_warburg"),
        f"L1: {sim_txt if diag_info['tem_indutancia_hf'] else nao_txt} | W: {sim_txt if diag_info['tem_warburg'] else nao_txt}",
        _tr("metrica_l_est", valor=f"{diag_info['l1_seed'] * 1e6:.2f}") if diag_info["tem_indutancia_hf"] else _tr("metrica_sem_cauda_ind"),
    )
    kk_val = diag_info["kk_erro_pct"]
    kk_status = _tr("metrica_linkk_ok") if (np.isfinite(kk_val) and kk_val < 1.5) else _tr("metrica_linkk_verificar")
    d4.metric(_tr("metrica_linkk"), f"{kk_val:.2f} %" if np.isfinite(kk_val) else "—", kk_status)

    if diag_info["tem_indutancia_hf"]:
        st.info(_tr("info_indutancia_hf"))

    # 2. RANKING ESTATÍSTICO
    st.markdown(f"#### {_tr('sec2_titulo')}")
    linhas_rank = []
    for idx_r, r_mod in enumerate(ranking_modelos):
        status_str = (
            _tr("rank_recomendado")
            if idx_r == 0
            else (_tr("rank_alternativa") if idx_r == 1 else _tr("rank_secundario"))
        )
        linhas_rank.append(
            {
                "Posição": status_str,
                "Circuito ZView": r_mod.codigo_zview,
                "Modelo Físico": _nome_curto_modelo_ui(r_mod),
                "Nº Parâm.": len(r_mod.param_nomes),
                "Erro Médio |ΔZ| (%)": round(r_mod.erro_medio_pct, 2),
                "χ² Reduzido": f"{r_mod.chi2_red:.3e}",
                "BIC (Menor = Melhor)": round(r_mod.bic, 1),
                "Diagnóstico Numérico": _traduzir_penalidade_motivo_ui(r_mod.penalidade_motivo),
            }
        )
    colunas_rank = {
        "Posição": _tr("col_posicao"),
        "Circuito ZView": _tr("col_circuito_zview"),
        "Modelo Físico": _tr("col_modelo_fisico"),
        "Nº Parâm.": _tr("col_n_params"),
        "Erro Médio |ΔZ| (%)": _tr("col_erro_medio"),
        "χ² Reduzido": _tr("col_chi2_red"),
        "BIC (Menor = Melhor)": _tr("col_bic"),
        "Diagnóstico Numérico": _tr("col_diag_numerico"),
    }
    st.dataframe(
        pd.DataFrame(linhas_rank),
        use_container_width=True,
        hide_index=True,
        column_config=colunas_rank,
    )

    opcoes_inspecao = [
        f"{'🏆 ' if i == 0 else ''}{m.codigo_zview} — {_nome_curto_modelo_ui(m)} ({_tr('label_erro_curto', valor=f'{m.erro_medio_pct:.2f}')})"
        for i, m in enumerate(ranking_modelos)
    ]
    idx_escolhido = st.selectbox(
        _tr("sel_inspecionar_modelo"),
        options=range(len(opcoes_inspecao)),
        format_func=lambda i: opcoes_inspecao[i],
        index=0,
        key="zv_sel_model",
    )
    modelo_ativo = ranking_modelos[idx_escolhido]

    # 3. DIAGRAMA ELÉTRICO + TABELA E EXPORTAÇÃO LIMPA PARA O ZVIEW
    st.markdown(f"#### {_tr('sec3_titulo')}")
    fig_circ = desenhar_esquema_zview(
        modelo_ativo,
        usar_virgula=usar_virgula,
        titulo_prefixo=_tr("esquema_titulo_prefixo"),
        rotulo_r1_hf=_tr("esquema_r1_hf"),
        rotulo_r2_lf=_tr("esquema_r2_lf"),
        rotulo_cpe1_filme=_tr("esquema_cpe1_filme"),
    )
    try:
        st.pyplot(fig_circ)
        botao_download_figura(fig_circ, f"Esquema_ZView_{modelo_ativo.id_modelo}", cfg_plot, "zv_schem")
    finally:
        plt.close(fig_circ)

    col_guia, col_chutes = st.columns([1.1, 1.4])
    with col_guia:
        st.success(_tr("interpretacao_fisica_box", texto=_interpretacao_fisica_ui(modelo_ativo)))
        st.markdown(_tr("passos_zview_titulo"))
        for num_p, texto_passo in enumerate(_passos_zview_ui(modelo_ativo), start=1):
            st.markdown(f"{num_p}. {texto_passo}")

        # Bloco copiável direto (sempre com ponto decimal padrão ZView)
        linhas_clip = [_tr("clip_cabecalho", codigo=modelo_ativo.codigo_zview)]
        for p_nome in modelo_ativo.param_nomes:
            linhas_clip.append(f"{p_nome:<10} = {fmt_eng_zview(modelo_ativo.param_valores[p_nome])}")
        st.markdown(_tr("cola_rapida_titulo"))
        st.code("\n".join(linhas_clip), language="ini")

    with col_chutes:
        st.markdown(_tr("tabela_chutes_titulo"))
        linhas_params = []
        for p_nome in modelo_ativo.param_nomes:
            val_p = modelo_ativo.param_valores[p_nome]
            err_p = modelo_ativo.param_erros_pct.get(p_nome, np.nan)
            if p_nome == "L1":
                unid_p = "H (Henry)"
            elif p_nome.startswith("R"):
                unid_p = "Ω"
            elif p_nome.startswith("C1"):
                unid_p = "F"
            elif p_nome.endswith("-T"):
                unid_p = "S·s^P"
            elif p_nome.endswith("-P"):
                unid_p = "adim. (0–1)"
            else:
                unid_p = "Ω·s^-0.5"

            modo_sug = "Fixed (1ª rodada) -> Free (+)" if p_nome.endswith("-P") else "Free (+)"
            linhas_params.append(
                {
                    "Elemento ZView": p_nome,
                    "Valor Inicial (ZView)": fmt_eng_zview(val_p),
                    "Unidade": unid_p,
                    "Modo Sugerido": modo_sug,
                    "Incerteza (%)": round(err_p, 2) if np.isfinite(err_p) else np.nan,
                }
            )
        df_chutes = pd.DataFrame(linhas_params)
        df_chutes_exib = df_chutes.copy()
        df_chutes_exib["Unidade"] = df_chutes_exib["Unidade"].replace("adim. (0–1)", _tr("unid_adimensional"))
        df_chutes_exib["Modo Sugerido"] = df_chutes_exib["Modo Sugerido"].replace(
            "Fixed (1ª rodada) -> Free (+)",
            _tr("modo_sug_fixed_free"),
        )
        colunas_chutes = {
            "Elemento ZView": _tr("col_elemento_zview"),
            "Valor Inicial (ZView)": _tr("col_valor_inicial"),
            "Unidade": _tr("col_unidade"),
            "Modo Sugerido": _tr("col_modo_sugerido"),
            "Incerteza (%)": _tr("col_incerteza"),
        }
        st.dataframe(
            df_chutes_exib,
            use_container_width=True,
            hide_index=True,
            column_config=colunas_chutes,
        )

        if modelo_ativo.derivados:
            st.markdown(_tr("cap_efetivas_titulo"))
            partes_deriv = _formatar_derivados_zview_markdown(
                modelo_ativo.derivados,
                rotulo_arco1=_tr("deriv_arco1"),
                rotulo_arco2=_tr("deriv_arco2"),
                sem_rs_texto=_tr("deriv_sem_rs"),
            )
            if partes_deriv:
                st.markdown("\n".join(partes_deriv))

        # Adicionar grandezas derivadas como linhas informativas extras na exportação CSV de parâmetros
        df_params_export = df_chutes.copy()
        for k_d, v_d in modelo_ativo.derivados.items():
            df_params_export = pd.concat(
                [
                    df_params_export,
                    pd.DataFrame(
                        [
                            {
                                "Elemento ZView": f"[Derivado] {k_d}",
                                "Valor Inicial (ZView)": fmt_eng_zview(v_d),
                                "Unidade": k_d.split("(")[-1].rstrip(")") if "(" in k_d else "",
                                "Modo Sugerido": "Cálculo Físico",
                                "Incerteza (%)": np.nan,
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )

        c_exp1, c_exp2 = st.columns(2)
        with c_exp1:
            botao_download_csv(
                df_params_export,
                f"Parametros_ZView_{nome_alvo_zv}",
                cfg_plot,
                "zv_params",
                label=_tr("btn_baixar_params_csv"),
            )
        with c_exp2:
            nome_z_limpo = re.sub(r"[^\w\-]+", "_", nome_alvo_zv.rsplit(".", 1)[0]).strip("_") or "espectro"
            st.download_button(
                label=_tr("btn_exportar_zplot"),
                data=_exportar_formato_zplot_ascii(df_fit),
                file_name=f"{nome_z_limpo}_filtrado.z",
                mime="text/plain",
                key="zv_dl_zplot",
                use_container_width=True,
            )

    # 4. GRÁFICOS DE CONFERÊNCIA DO AJUSTE (NYQUIST, BODE E RESÍDUOS)
    st.markdown(f"#### {_tr('sec4_titulo')}")
    c_es1, c_es2, c_es3, c_es4, c_es5 = st.columns([1.45, 0.85, 0.85, 1.0, 0.95])
    opcoes_esc_v4 = [
        "Igualada Automática (Z' e -Z'' na mesma escala)",
        "Manual (definir mín. e máx.)",
        "Automática Independente",
    ]
    rotulos_esc_v4 = {
        "Igualada Automática (Z' e -Z'' na mesma escala)": _tr("escala_v4_igualada"),
        "Manual (definir mín. e máx.)": _tr("escala_v4_manual"),
        "Automática Independente": _tr("escala_v4_auto_indep"),
    }
    modo_esc_v4 = c_es1.selectbox(
        _tr("escala_v4_label"),
        opcoes_esc_v4,
        index=0,
        format_func=lambda opt: rotulos_esc_v4.get(opt, opt),
        key="zv_v4_modo_escala",
    )
    min_esc_v4 = c_es2.number_input(
        _tr("min_v4_label", unidade=unid_zv_plot),
        value=0.0,
        step=10.0,
        format="%.2f",
        disabled=(modo_esc_v4 != "Manual (definir mín. e máx.)"),
        key="zv_v4_min_escala",
    )
    max_esc_v4 = c_es3.number_input(
        _tr("max_v4_label", unidade=unid_zv_plot),
        value=1400.0,
        min_value=0.0001,
        step=50.0,
        format="%.2f",
        disabled=(modo_esc_v4 != "Manual (definir mín. e máx.)"),
        key="zv_v4_max_escala",
    )
    notacao_pot_v4 = c_es4.checkbox(
        _tr("chk_freq_pot10_v4"),
        value=True,
        key="zv_v4_pot10",
    )
    opcoes_layout_v4 = ["Separados (2 linhas)", "Lado a lado (3 painéis)"]
    rotulos_layout_v4 = {
        "Separados (2 linhas)": _tr("layout_separados"),
        "Lado a lado (3 painéis)": _tr("layout_lado_a_lado"),
    }
    layout_v4 = c_es5.selectbox(
        _tr("layout_v4_label"),
        opcoes_layout_v4,
        index=0,
        format_func=lambda opt: rotulos_layout_v4.get(opt, opt),
        key="zv_v4_layout",
    )

    div_zv = {"Ω": 1.0, "kΩ": 1e3, "MΩ": 1e6}[unid_zv_plot]
    f_fit = df_fit["Freq"].values
    zr_e = df_fit["Z_real"].values / div_zv
    mzi_e = df_fit["minus_Z_imag"].values / div_zv
    zr_c = modelo_ativo.z_calc_real / div_zv
    mzi_c = -modelo_ativo.z_calc_imag / div_zv

    mod_e = np.maximum(np.hypot(zr_e, mzi_e), 1e-9)
    res_re_pct = ((zr_c - zr_e) / mod_e) * 100.0
    res_im_pct = ((mzi_c - mzi_e) / mod_e) * 100.0

    _zv_ser_exp = "Solartron (Exp.)"
    _zv_ser_fit = "Ajuste ZView (Fit)"
    _zv_ser_zre = "Z' Fit / Resíduo ΔZ'"
    _zv_ser_zim = "-Z'' Exp. / Eixo -Z''"
    cfg_series_zv = render_controle_series(
        [_zv_ser_exp, _zv_ser_fit, _zv_ser_zre, _zv_ser_zim],
        cfg_plot,
        "zv_series",
        titulo=_tr("titulo_series_zv"),
        paleta_padrao=("#222222", "#E60000", "#1F618D", "#C0392B"),
    )
    zv_mapa = {s["nome_original"]: s for s in cfg_series_zv}
    zv_ordem = [s["nome_original"] for s in cfg_series_zv]

    cor_exp = zv_mapa[_zv_ser_exp]["cor"]
    lbl_exp = zv_mapa[_zv_ser_exp]["rotulo"]
    cor_fit = zv_mapa[_zv_ser_fit]["cor"]
    rot_fit_raw = zv_mapa[_zv_ser_fit]["rotulo"]
    lbl_fit_nyq = f"Fit: {modelo_ativo.codigo_zview}" if rot_fit_raw == _zv_ser_fit else rot_fit_raw
    lbl_fit_zim = "-Z'' Fit" if rot_fit_raw == _zv_ser_fit else rot_fit_raw
    cor_zre = zv_mapa[_zv_ser_zre]["cor"]
    rot_zre_raw = zv_mapa[_zv_ser_zre]["rotulo"]
    lbl_zre_bode = "Z' Fit" if rot_zre_raw == _zv_ser_zre else rot_zre_raw
    lbl_zre_res = _tr("legenda_residuo_re") if rot_zre_raw == _zv_ser_zre else rot_zre_raw
    cor_zim = zv_mapa[_zv_ser_zim]["cor"]
    rot_zim_raw = zv_mapa[_zv_ser_zim]["rotulo"]
    lbl_zim_bode = "-Z'' Exp." if rot_zim_raw == _zv_ser_zim else rot_zim_raw
    lbl_zim_res = _tr("legenda_residuo_im") if rot_zim_raw == _zv_ser_zim else rot_zim_raw

    def _aplicar_escala_v4(ax_n, ax_b_left, ax_b_right) -> None:
        if modo_esc_v4.startswith("Igualada"):
            min_v4 = min(
                float(np.min(zr_e)),
                float(np.min(mzi_e)),
                float(np.min(zr_c)),
                float(np.min(mzi_c)),
                0.0,
            )
            max_v4 = max(
                float(np.max(zr_e)),
                float(np.max(mzi_e)),
                float(np.max(zr_c)),
                float(np.max(mzi_c)),
                0.0,
            )
            if min_v4 < 0.0:
                span_v4 = max(max_v4 - min_v4, 1e-12)
                lim_v4 = (min_v4 - 0.04 * span_v4, max_v4 + 0.06 * span_v4)
            else:
                lim_v4 = (0.0, max(max_v4 * 1.06, 1e-12))
            ax_n.set_xlim(lim_v4)
            ax_n.set_ylim(lim_v4)
            ax_b_left.set_ylim(lim_v4)
            ax_b_right.set_ylim(lim_v4)
        elif modo_esc_v4.startswith("Manual"):
            lo_v4 = float(min_esc_v4)
            hi_v4 = max(float(max_esc_v4), lo_v4 + 1e-9)
            ax_n.set_xlim(lo_v4, hi_v4)
            ax_n.set_ylim(lo_v4, hi_v4)
            ax_b_left.set_ylim(lo_v4, hi_v4)
            ax_b_right.set_ylim(lo_v4, hi_v4)

    def _popular_nyquist(ax_n) -> None:
        ax_n.axhline(0, color="#666666", lw=0.7, ls=":")
        for idx_ord, nome_s in enumerate(zv_ordem):
            if nome_s == _zv_ser_exp:
                ax_n.plot(zr_e, mzi_e, "o", color=cor_exp, markersize=5.0, label=lbl_exp, zorder=3 + idx_ord)
            elif nome_s == _zv_ser_fit:
                ax_n.plot(zr_c, mzi_c, "-", color=cor_fit, linewidth=2.0, label=lbl_fit_nyq, zorder=3 + idx_ord)
        ax_n.set_xlabel(f"Z' ({unid_zv_plot})", fontsize=cfg_plot["font_labels"])
        ax_n.set_ylabel(f"-Z'' ({unid_zv_plot})", fontsize=cfg_plot["font_labels"])
        ax_n.set_title(_tr("titulo_plot_nyquist"), fontsize=cfg_plot["font_labels"])
        legenda_origin(ax_n, cfg_plot, loc="best", fontsize=max(8, cfg_plot["font_legend"] - 1))
        aplicar_estilo_origin(ax_n, cfg_plot)

    def _popular_bode(ax_b_left):
        ax_b_right = ax_b_left.twinx()
        handles_bode = []
        for idx_ord, nome_s in enumerate(zv_ordem):
            z_ord = 3 + idx_ord
            if nome_s == _zv_ser_exp:
                (h_exp,) = ax_b_left.plot(
                    f_fit, zr_e, "s", color=cor_exp, markersize=4.5,
                    label="Z' Exp." if lbl_exp == _zv_ser_exp else lbl_exp, zorder=z_ord,
                )
                handles_bode.append(h_exp)
            elif nome_s == _zv_ser_zre:
                (h_zre,) = ax_b_left.plot(
                    f_fit, zr_c, "-", color=cor_zre, linewidth=1.8, label=lbl_zre_bode, zorder=z_ord,
                )
                handles_bode.append(h_zre)
            elif nome_s == _zv_ser_zim:
                (h_zim,) = ax_b_right.plot(
                    f_fit, mzi_e, "o", markerfacecolor="white", markeredgecolor=cor_zim,
                    markersize=4.8, label=lbl_zim_bode, zorder=z_ord,
                )
                handles_bode.append(h_zim)
            elif nome_s == _zv_ser_fit:
                (h_fit,) = ax_b_right.plot(
                    f_fit, mzi_c, "--", color=cor_fit, linewidth=1.8, label=lbl_fit_zim, zorder=z_ord,
                )
                handles_bode.append(h_fit)
        formatar_eixo_freq_bode(ax_b_left, usar_virgula=usar_virgula, notacao_potencia=notacao_pot_v4)
        ax_b_left.set_xlabel(_tr("eixo_freq_hz"), fontsize=cfg_plot["font_labels"])
        ax_b_left.set_ylabel(f"Z' ({unid_zv_plot})", fontsize=cfg_plot["font_labels"], color=cor_zre)
        ax_b_right.set_ylabel(f"-Z'' ({unid_zv_plot})", fontsize=cfg_plot["font_labels"], color=cor_zim)
        ax_b_left.set_title(_tr("titulo_plot_bode"), fontsize=cfg_plot["font_labels"])
        aplicar_estilo_origin(ax_b_left, cfg_plot, log_x=True, right_spine=False)
        aplicar_estilo_origin(ax_b_right, cfg_plot, log_x=True, top_spine=False)
        ax_b_right.grid(False)
        legenda_origin(
            ax_b_left,
            cfg_plot,
            loc="best",
            handles=handles_bode,
            fontsize=max(7, cfg_plot["font_legend"] - 1),
        )
        return ax_b_right

    def _popular_residuos(ax_r) -> None:
        ax_r.axhline(0, color="black", lw=0.9, ls="--")
        for idx_ord, nome_s in enumerate(zv_ordem):
            if nome_s == _zv_ser_zre:
                ax_r.plot(f_fit, res_re_pct, "o-", color=cor_zre, markersize=3.8, lw=1.0, label=lbl_zre_res, zorder=3 + idx_ord)
            elif nome_s == _zv_ser_zim:
                ax_r.plot(f_fit, res_im_pct, "s-", color=cor_zim, markersize=3.8, lw=1.0, label=lbl_zim_res, zorder=3 + idx_ord)
        formatar_eixo_freq_bode(ax_r, usar_virgula=usar_virgula, notacao_potencia=notacao_pot_v4)
        ax_r.set_xlabel(_tr("eixo_freq_hz"), fontsize=cfg_plot["font_labels"])
        ax_r.set_ylabel(_tr("eixo_residuo_rel"), fontsize=cfg_plot["font_labels"])
        ax_r.set_title(_tr("titulo_plot_residuos"), fontsize=cfg_plot["font_labels"])
        legenda_origin(ax_r, cfg_plot, loc="best", fontsize=max(8, cfg_plot["font_legend"] - 1))
        aplicar_estilo_origin(ax_r, cfg_plot, log_x=True)

    df_fit_csv = pd.DataFrame(
        {
            "Freq_Hz": f_fit,
            "Z_real_exp_Ohm": df_fit["Z_real"].values,
            "Z_imag_exp_Ohm": df_fit["Z_imag"].values,
            "Z_real_fit_Ohm": modelo_ativo.z_calc_real,
            "Z_imag_fit_Ohm": modelo_ativo.z_calc_imag,
            "Residuo_Re_pct": res_re_pct,
            "Residuo_Im_pct": res_im_pct,
        }
    )
    if layout_v4.startswith("Separados"):
        fig_nyq_v4: Optional[plt.Figure] = None
        fig_bode_v4: Optional[plt.Figure] = None
        fig_res_v4: Optional[plt.Figure] = None
        try:
            fig_nyq_v4, ax_vn_s = plt.subplots(figsize=(cfg_plot["fig_w"], cfg_plot["fig_h"]), dpi=150)
            fig_bode_v4, ax_vb_s = plt.subplots(figsize=(cfg_plot["fig_w"], cfg_plot["fig_h"]), dpi=150)
            fig_res_v4, ax_vr_s = plt.subplots(figsize=(cfg_plot["fig_w"], cfg_plot["fig_h"]), dpi=150)

            _popular_nyquist(ax_vn_s)
            ax_vb2_s = _popular_bode(ax_vb_s)
            _aplicar_escala_v4(ax_vn_s, ax_vb_s, ax_vb2_s)
            fig_nyq_v4.tight_layout()
            fig_bode_v4.tight_layout()

            _popular_residuos(ax_vr_s)
            fig_res_v4.tight_layout()

            c_s1, c_s2 = st.columns(2)
            with c_s1:
                st.pyplot(fig_nyq_v4)
                botao_download_figura(fig_nyq_v4, f"Nyquist_Fit_ZView_{nome_alvo_zv}", cfg_plot, "zv_nyq_s")
            with c_s2:
                st.pyplot(fig_bode_v4)
                botao_download_figura(fig_bode_v4, f"Bode_Fit_ZView_{nome_alvo_zv}", cfg_plot, "zv_bode_s")

            st.pyplot(fig_res_v4)
            botao_download_figura(fig_res_v4, f"Residuos_Fit_ZView_{nome_alvo_zv}", cfg_plot, "zv_res_s")
        finally:
            if fig_nyq_v4 is not None:
                plt.close(fig_nyq_v4)
            if fig_bode_v4 is not None:
                plt.close(fig_bode_v4)
            if fig_res_v4 is not None:
                plt.close(fig_res_v4)
        botao_download_csv(
            df_fit_csv,
            f"Curvas_CNLS_{nome_alvo_zv}",
            cfg_plot,
            "zv_curves",
            label=_tr("btn_baixar_curvas_csv"),
        )
    else:
        fig_ver, (ax_vn, ax_vb, ax_vr) = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=140)
        try:
            _popular_nyquist(ax_vn)
            ax_vb2 = _popular_bode(ax_vb)
            _popular_residuos(ax_vr)
            _aplicar_escala_v4(ax_vn, ax_vb, ax_vb2)
            fig_ver.tight_layout()
            st.pyplot(fig_ver)
            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                botao_download_figura(fig_ver, f"Conferencia_Fit_ZView_{nome_alvo_zv}", cfg_plot, "zv_ver")
            with col_dl2:
                botao_download_csv(
                    df_fit_csv,
                    f"Curvas_CNLS_{nome_alvo_zv}",
                    cfg_plot,
                    "zv_curves",
                    label=_tr("btn_baixar_curvas_csv"),
                )
        finally:
            plt.close(fig_ver)


def render(cfg_plot: dict) -> None:
    """Ponto de entrada do app.py: o corpo roda dentro da sessão de registro central de resultados."""
    with sessao_resultados(registro_central.TEC_ZVIEW, _ORIGEM_REGISTRO, cfg_plot, "zv_reg") as coletor:
        _render_corpo(cfg_plot, coletor)
