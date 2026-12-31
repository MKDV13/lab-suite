# -*- coding: utf-8 -*-
"""
addons/addon_eis_quantitativo.py
Módulo 6: Análise Quantitativa de EIS (CSV) — Validação Kramers-Kronig (Linear KK)
e Ajuste de Circuito Equivalente (CNLS via scipy.optimize.least_squares).
  - Leitura tolerante de múltiplos dialetos CSV/encodings com normalização automática de colunas
  - Inferência de metadados pelo nome do arquivo com edição na interface
  - Validação causal Kramers-Kronig (Voigt linearizado) com tolerância configurável (padrão 2%)
  - Ajuste EEC nas topologias R_s+(R_1||C_1), R_s+(R_1||CPE_1) e R_s+(R_1||CPE_1)+(R_2||CPE_2)
  - Nyquist separado por amostra (apenas condições daquela amostra), Bode comparativo e Resíduos
  - Exportação única em .zip (parâmetros consolidados, dados/curvas e figuras em alta resolução)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from core import resultados as registro_central
from core.addon_utils import dict_para_meta_leitura, meta_leitura_para_dict
from core.eis_share import (
    aplicar_sincronia_series_se_necessario,
    arquivos_efemeros_do_pacote,
    normalizar_item_compartilhado,
    publicar_espectros_eis_ui,
    render_seletor_vinculo_eis,
)
from core.eis_core import (
    MODELOS_EEC,
    MODOS_PESO_EEC,
    ROTULOS_PESO_EEC,
    UNIDADES_EIS_EEC,
    AnaliseEspectroEIS,
    EspectroEIS,
    MetadadosEIS,
    ResultadoAjusteEEC,
    ResultadoKK,
    ajustar_circuito_equivalente,
    analisar_espectro_eis,
    escrever_pacote_eis_no_zip,
    exportar_pacote_zip_eis,
    gerar_figuras_nyquist_por_amostra,
    rotulo_unico_condicoes,
    ler_csv_eis,
    metricas_para_registro,
    plotar_bode_comparativo,
    plotar_nyquist_por_amostra,
    plotar_residuos_kk_ajuste,
    tabela_parametros_consolidados,
    validar_kramers_kronig,
)
from core.parsers import OpcoesParser, exibir_diagnostico_leitura
from core.i18n import DEFAULT_LOCALE, t
from core.upload_store import (
    obter_bool_sessao,
    obter_indice_opcao_sessao,
    obter_numero_sessao,
    salvar_param_sessao,
)
from core.plotting import botao_download_csv, botao_download_figura, fmt_num
from core.presets_export import (
    PALETAS_CORES,
    PRESETS_VISUALIZACAO,
    ROTULOS_PALETAS,
    aplicar_preset_cfg,
)
from core.ui import (
    ColetorResultados,
    cabecalho_secao,
    chave,
    linha_metricas,
    limpar_estado_controle_series,
    msg_aviso,
    msg_erro_leitura,
    msg_sem_dados,
    painel_entrada,
    render_controle_series,
    seletor_abas_lazy,
    sessao_resultados,
)

TITLE = "EIS Quantitativo (EEC & KK)"
ICON = "🔬"
ORDER = 60

_KEY = "eisq"
_ORIGEM_REGISTRO = "addon_eis_quantitativo"
_ID_SHARE_EISQ = "eis_quantitativo"


@st.cache_data(show_spinner=False, max_entries=64)
def _ler_csv_eis_cached(
    sha1_bytes: str,
    nome_arquivo: str,
    opcoes_tup: Tuple[str, str, str, int],
    inverter_sinal_zim: Optional[bool],
    _conteudo_bytes: bytes,
) -> Dict[str, Any]:
    """Lê espectro EIS (Camada 2) retornando apenas `DataFrame` e tipos primitivos."""
    del sha1_bytes
    esp = ler_csv_eis(
        _conteudo_bytes,
        nome_arquivo=nome_arquivo,
        opcoes=OpcoesParser(*opcoes_tup),
        inverter_sinal_zim=inverter_sinal_zim,
    )
    return {
        "df": esp.df,
        "metadados": asdict(esp.metadados),
        "leitura_meta": meta_leitura_para_dict(esp.leitura_meta),
        "colunas_mapeadas": dict(esp.colunas_mapeadas),
        "sinal_zim_invertido": bool(esp.sinal_zim_invertido),
        "avisos": list(esp.avisos),
    }


def _ler_csv_eis_ui(
    conteudo_bytes: bytes,
    *,
    nome_arquivo: str,
    opcoes: OpcoesParser,
    inverter_sinal_zim: Optional[bool],
) -> Tuple[EspectroEIS, str]:
    sha1 = hashlib.sha1(conteudo_bytes).hexdigest()
    dados = _ler_csv_eis_cached(
        sha1,
        nome_arquivo,
        opcoes.to_cache_tuple(),
        inverter_sinal_zim,
        conteudo_bytes,
    )
    esp = EspectroEIS(
        df=dados["df"].copy(),
        metadados=MetadadosEIS(**dados["metadados"]),
        leitura_meta=dict_para_meta_leitura(dados["leitura_meta"]),
        colunas_mapeadas=dict(dados["colunas_mapeadas"]),
        sinal_zim_invertido=bool(dados["sinal_zim_invertido"]),
        avisos=list(dados["avisos"]),
    )
    return esp, f"{len(conteudo_bytes)}:{sha1[:16]}"


def _assinatura_zip_eisq(
    *,
    analises_ord: Sequence[AnaliseEspectroEIS],
    digests_arqs: Sequence[str],
    cfg_series: Sequence[Mapping[str, Any]],
    cfg_efetivo: Mapping[str, Any],
    modelo_eec: str,
    modo_peso: str,
    tolerancia_kk: float,
    faixa_log_f: Optional[Tuple[float, float]],
    incluir_ind_kk: bool,
    incluir_cap_kk: bool,
    aspecto_1_1: bool,
    unificar_limites: bool,
    notacao_pot: bool,
    flag_zim: Optional[bool],
    opcoes_parser: Optional[Any],
    idioma: str = DEFAULT_LOCALE,
) -> str:
    """Assinatura determinística do pacote .zip (conteúdo, parser, séries e todas as chaves de `cfg_efetivo`)."""
    cfg_ord = {str(k): cfg_efetivo[k] for k in sorted(cfg_efetivo.keys(), key=str)}
    cfg_hash = hashlib.sha1(
        json.dumps(cfg_ord, sort_keys=True, ensure_ascii=False, default=repr).encode("utf-8")
    ).hexdigest()[:16]
    opts_tok = (
        opcoes_parser.to_cache_tuple()
        if hasattr(opcoes_parser, "to_cache_tuple")
        else repr(opcoes_parser)
    )
    assin_raw = "|".join(
        [
            f"{a.espectro.metadados.arquivo}:{a.espectro.metadados.amostra}:{a.espectro.metadados.condicao}:{a.espectro.metadados.tensao_amplitude}:{len(a.espectro.df)}:{dig}"
            for a, dig in zip(analises_ord, digests_arqs)
        ]
        + [
            f"{s['nome_original']}={s['rotulo']}@{s['cor']}"
            for s in cfg_series
        ]
        + [
            modelo_eec,
            modo_peso,
            str(tolerancia_kk),
            str(faixa_log_f),
            str(incluir_ind_kk),
            str(incluir_cap_kk),
            str(aspecto_1_1),
            str(unificar_limites),
            str(notacao_pot),
            repr(flag_zim),
            repr(opts_tok),
            cfg_hash,
            str(idioma),
        ]
    )
    return hashlib.sha1(assin_raw.encode("utf-8")).hexdigest()[:16]


def _sanear_modo_residuos_eisq(
    store: MutableMapping[str, Any],
    key_res_modo: str,
    tem_ajuste: bool,
) -> List[str]:
    """Retorna modos válidos de resíduos e saneia chave persistida ao trocar para espectro sem ajuste."""
    opcoes_modo = ["ambos", "kk", "ajuste"] if tem_ajuste else ["kk"]
    if key_res_modo in store and store[key_res_modo] not in opcoes_modo:
        store[key_res_modo] = opcoes_modo[0]
    return opcoes_modo


def _podar_estado_eisq(
    *,
    manter_editor: Optional[str] = None,
    manter_bode: Optional[str] = None,
    limpar_tudo: bool = False,
    store: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Remove caches e chaves órfãs do módulo EIS Quantitativo ao remover/trocar arquivos."""
    alvo = st.session_state if store is None else store
    pref_ed = f"{chave(_KEY, 'editor_meta')}_"
    pref_bode = chave(_KEY, "bode_sel_ch")
    key_res = chave(_KEY, "res_sel")
    removidas = 0

    if limpar_tudo:
        if alvo.pop("eisq_zip_cache", None) is not None:
            removidas += 1
        removidas += limpar_estado_controle_series(chave(_KEY, "series"), estado=alvo)
        for k in list(alvo.keys()):
            if not isinstance(k, str):
                continue
            if k.startswith(pref_ed) or k == pref_bode or k.startswith(f"{pref_bode}_") or k == key_res:
                del alvo[k]
                removidas += 1
        return removidas

    for k in list(alvo.keys()):
        if not isinstance(k, str):
            continue
        if manter_editor is not None and k.startswith(pref_ed) and k != manter_editor:
            del alvo[k]
            removidas += 1
        elif manter_bode is not None and (k == pref_bode or (k.startswith(f"{pref_bode}_") and k != manter_bode)):
            del alvo[k]
            removidas += 1
    return removidas


@st.cache_data(show_spinner=False, max_entries=128)
def _executar_kk_e_eec_cached(
    f_tup: Tuple[float, ...],
    zr_tup: Tuple[float, ...],
    zi_tup: Tuple[float, ...],
    modelo: str,
    tolerancia_kk_pct: float,
    modo_peso: str,
    incluir_indutancia_kk: bool,
    incluir_capacitancia_kk: bool,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[str]]:
    """
    Executa validação KK e ajuste EEC retornando apenas dicts/arrays nativos serializáveis,
    evitando PicklingError durante recargas dinâmicas do app.py.
    """
    f = np.asarray(f_tup, dtype=float)
    zr = np.asarray(zr_tup, dtype=float)
    zi = np.asarray(zi_tup, dtype=float)

    kk = validar_kramers_kronig(
        f,
        zr,
        zi,
        tolerancia_pct=float(tolerancia_kk_pct),
        incluir_indutancia=bool(incluir_indutancia_kk),
        incluir_capacitancia=bool(incluir_capacitancia_kk),
    )
    kk_dict = asdict(kk)

    ajuste_dict: Optional[Dict[str, Any]] = None
    erro_ajuste: Optional[str] = None
    try:
        aj = ajustar_circuito_equivalente(f, zr, zi, modelo=modelo, modo_peso=modo_peso)
        ajuste_dict = asdict(aj)
    except Exception as exc:  # noqa: BLE001
        erro_ajuste = f"{type(exc).__name__}: {exc}"

    return kk_dict, ajuste_dict, erro_ajuste


def _analisar_com_cache(
    espectro: EspectroEIS,
    *,
    modelo: str,
    tolerancia_kk_pct: float,
    modo_peso: str,
    faixa_log_f: Optional[Tuple[float, float]],
    incluir_indutancia_kk: bool,
    incluir_capacitancia_kk: bool,
) -> AnaliseEspectroEIS:
    df = espectro.df
    if faixa_log_f is not None:
        lf = np.log10(df["Freq"].to_numpy(dtype=float))
        lo, hi = float(min(faixa_log_f)), float(max(faixa_log_f))
        df_uso = df[(lf >= lo - 1e-6) & (lf <= hi + 1e-6)].reset_index(drop=True)
        if len(df_uso) < 4:
            raise ValueError(
                f"Faixa log10(f) [{lo:.2f}, {hi:.2f}] deixou apenas {len(df_uso)} ponto(s) (mínimo: 4)."
            )
        esp_uso = EspectroEIS(
            df=df_uso,
            metadados=espectro.metadados,
            leitura_meta=espectro.leitura_meta,
            colunas_mapeadas=dict(espectro.colunas_mapeadas),
            sinal_zim_invertido=espectro.sinal_zim_invertido,
            avisos=list(espectro.avisos),
        )
    else:
        df_uso = df
        esp_uso = espectro

    idx_pk = int(df_uso["minus_Z_imag"].idxmax())
    metricas_esp = {
        "Z_real_alta_freq": float(df_uso["Z_real"].iloc[0]),
        "Z_real_max": float(df_uso["Z_real"].max()),
        "minus_Z_imag_pico": float(df_uso.loc[idx_pk, "minus_Z_imag"]),
        "f_pico": float(df_uso.loc[idx_pk, "Freq"]),
    }

    kk_dict, aj_dict, err_aj = _executar_kk_e_eec_cached(
        tuple(float(x) for x in df_uso["Freq"].to_numpy(dtype=float)),
        tuple(float(x) for x in df_uso["Z_real"].to_numpy(dtype=float)),
        tuple(float(x) for x in df_uso["Z_imag"].to_numpy(dtype=float)),
        modelo=modelo,
        tolerancia_kk_pct=float(tolerancia_kk_pct),
        modo_peso=modo_peso,
        incluir_indutancia_kk=incluir_indutancia_kk,
        incluir_capacitancia_kk=incluir_capacitancia_kk,
    )

    kk = ResultadoKK(**kk_dict)
    ajuste = ResultadoAjusteEEC(**aj_dict) if aj_dict is not None else None
    avisos = list(esp_uso.avisos) + list(kk.avisos)
    if ajuste is not None:
        avisos.extend(ajuste.avisos)
    elif err_aj:
        avisos.append(f"Ajuste EEC ({modelo}) falhou: {err_aj}")

    return AnaliseEspectroEIS(
        espectro=esp_uso,
        kk=kk,
        ajuste=ajuste,
        metricas_espectrais=metricas_esp,
        avisos=avisos,
    )


def _fmt_sci_seguro(v: Any) -> str:
    if v is None or pd.isna(v):
        return "—"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return "—"
    return f"{fv:.3e}" if np.isfinite(fv) else "—"


def _fmt_num_seguro(v: Any, casas: int, usar_virgula: bool) -> str:
    if v is None or pd.isna(v):
        return "—"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return "—"
    return fmt_num(fv, casas, usar_virgula)


def _formatar_resumo_tabela(
    df_raw: pd.DataFrame,
    usar_virgula: bool,
    *,
    sim_txt: str = "✅ Sim",
    nao_txt: str = "⚠️ Não",
) -> pd.DataFrame:
    """Cria visão legível da tabela consolidada respeitando separador decimal de exibição."""
    if df_raw.empty:
        return df_raw

    def _col(nome: str, padrao: Any = np.nan) -> pd.Series:
        return df_raw[nome] if nome in df_raw.columns else pd.Series([padrao] * len(df_raw), index=df_raw.index)

    out = pd.DataFrame()
    out["Amostra"] = _col("Amostra", "")
    out["Condição"] = _col("Condicao", "")
    out["Tensão/Ampl."] = _col("Tensao_Amplitude", "")
    out["KK Válido"] = _col("KK_valido", False).map(lambda v: sim_txt if bool(v) else nao_txt)
    out["KK RMS (%)"] = _col("KK_RMS_total_pct").map(lambda v: _fmt_num_seguro(v, 2, usar_virgula))
    out["Pts > Tol."] = _col("KK_n_fora", 0)
    out["Modelo EEC"] = _col("Modelo_EEC", "—")
    out["Convergiu"] = _col("Convergiu", False).map(lambda v: "✅" if bool(v) else "❌")
    out["R_s (Ω)"] = _col("R_s_Ohm").map(lambda v: _fmt_num_seguro(v, 2, usar_virgula))
    out["R_1 (Ω)"] = _col("R_1_Ohm").map(lambda v: _fmt_num_seguro(v, 2, usar_virgula))
    if "Q_1_S_sn" in df_raw.columns and df_raw["Q_1_S_sn"].notna().any():
        out["Q_1 (S·sⁿ)"] = _col("Q_1_S_sn").map(_fmt_sci_seguro)
        out["n_1"] = _col("n_1").map(lambda v: _fmt_num_seguro(v, 3, usar_virgula))
    if "C_1_F" in df_raw.columns and df_raw["C_1_F"].notna().any():
        out["C_1 (F)"] = _col("C_1_F").map(_fmt_sci_seguro)
    if "C_eff_HM_1_F" in df_raw.columns and df_raw["C_eff_HM_1_F"].notna().any():
        out["C_eff HM 1 (F)"] = _col("C_eff_HM_1_F").map(_fmt_sci_seguro)
    if "f_c_1_Hz" in df_raw.columns and df_raw["f_c_1_Hz"].notna().any():
        out["f_c1 (Hz)"] = _col("f_c_1_Hz").map(_fmt_sci_seguro)
    if "R_2_Ohm" in df_raw.columns and df_raw["R_2_Ohm"].notna().any():
        out["R_2 (Ω)"] = _col("R_2_Ohm").map(lambda v: _fmt_num_seguro(v, 2, usar_virgula))
        out["Q_2 (S·sⁿ)"] = _col("Q_2_S_sn").map(_fmt_sci_seguro)
        out["n_2"] = _col("n_2").map(lambda v: _fmt_num_seguro(v, 3, usar_virgula))
        out["f_c2 (Hz)"] = _col("f_c_2_Hz").map(_fmt_sci_seguro)
    out["χ² red."] = _col("Chi2_red").map(_fmt_sci_seguro)
    out["RMS Fit (%)"] = _col("Erro_RMS_fit_pct").map(lambda v: _fmt_num_seguro(v, 2, usar_virgula))
    return out


# ==============================================================================
# INTEGRAÇÃO COM PROCESSAMENTO EM LOTE (CAMADA 1 PURA — SEM CHAMADAS st.*)
# ==============================================================================
EIS_EEC_PARAMETROS: Dict[str, Any] = {
    "modelo": "randles_cpe",
    "tolerancia_kk_pct": 2.0,
    "modo_peso": "modulus",
    "inverter_sinal_zim": None,
    "faixa_log_f": None,
    "aspecto_1_1": True,
    "incluir_indutancia_kk": True,
    "incluir_capacitancia_kk": True,
}


def _clonar_analise_com_rotulo(
    an: AnaliseEspectroEIS,
    amostra: str,
    condicao: Optional[str] = None,
) -> AnaliseEspectroEIS:
    meta_orig = an.espectro.metadados
    nova_meta = MetadadosEIS(
        arquivo=meta_orig.arquivo,
        amostra=amostra,
        condicao=condicao if condicao is not None else meta_orig.condicao,
        tensao_amplitude=meta_orig.tensao_amplitude,
        data_iso=meta_orig.data_iso,
    )
    novo_esp = EspectroEIS(
        df=an.espectro.df,
        metadados=nova_meta,
        leitura_meta=an.espectro.leitura_meta,
        colunas_mapeadas=an.espectro.colunas_mapeadas,
        sinal_zim_invertido=an.espectro.sinal_zim_invertido,
        avisos=an.espectro.avisos,
    )
    return AnaliseEspectroEIS(
        espectro=novo_esp,
        kk=an.kk,
        ajuste=an.ajuste,
        metricas_espectrais=an.metricas_espectrais,
        avisos=an.avisos,
    )


def _eis_eec_lote_parsear(conteudo: bytes, nome: str, opcoes: OpcoesParser, params: Dict[str, Any]) -> EspectroEIS:
    return ler_csv_eis(
        conteudo,
        nome_arquivo=nome,
        opcoes=opcoes,
        inverter_sinal_zim=params.get("inverter_sinal_zim"),
    )


def _eis_eec_lote_calcular(grupo: List[Any], params: Dict[str, Any]) -> List[Any]:
    from core.lote import SubResultado  # noqa: PLC0415

    modelo = str(params.get("modelo", "randles_cpe"))
    if modelo not in MODELOS_EEC:
        raise ValueError(f"Modelo EEC desconhecido: '{modelo}'.")
    modo_peso = str(params.get("modo_peso", "modulus"))
    if modo_peso not in MODOS_PESO_EEC:
        raise ValueError(f"Modo de peso desconhecido: '{modo_peso}'.")

    tol_kk = float(params.get("tolerancia_kk_pct", 2.0))
    faixa_raw = params.get("faixa_log_f")
    faixa = (float(faixa_raw[0]), float(faixa_raw[1])) if faixa_raw else None
    ind_kk = bool(params.get("incluir_indutancia_kk", True))
    cap_kk = bool(params.get("incluir_capacitancia_kk", True))
    aspecto_1_1 = bool(params.get("aspecto_1_1", True))

    analises_ok: List[AnaliseEspectroEIS] = []
    erros_arq: List[str] = []
    for arq in grupo:
        esp = arq.dados
        try:
            an = analisar_espectro_eis(
                esp,
                modelo=modelo,
                tolerancia_kk_pct=tol_kk,
                modo_peso=modo_peso,
                faixa_log_f=faixa,
                incluir_indutancia_kk=ind_kk,
                incluir_capacitancia_kk=cap_kk,
            )
            analises_ok.append(an)
        except Exception as exc:  # noqa: BLE001
            erros_arq.append(f"{arq.nome}: {type(exc).__name__}: {exc}")

    if not analises_ok:
        raise ValueError(" | ".join(erros_arq) or "Nenhum espectro EIS pôde ser analisado.")

    conds = [a.espectro.metadados.condicao.strip() or "Padrão" for a in analises_ok]
    vistos_cond: Dict[str, int] = {}
    subs: List[Any] = []

    for idx_a, (an, cond) in enumerate(zip(analises_ok, conds)):
        if len(analises_ok) == 1:
            sufixo = ""
        else:
            cand = cond
            if conds.count(cond) > 1:
                cand = f"{cond} [{an.espectro.metadados.arquivo}]"
            vistos_cond[cand] = vistos_cond.get(cand, 0) + 1
            sufixo = cand if vistos_cond[cand] == 1 else f"{cand} ({vistos_cond[cand]})"

        avisos = list(an.avisos)
        if idx_a == 0 and erros_arq:
            avisos.extend(f"Falha isolada em arquivo do grupo: {e}" for e in erros_arq)

        meta = {
            "arquivo": an.espectro.metadados.arquivo,
            "condicao": an.espectro.metadados.condicao,
            "tensao_amplitude": an.espectro.metadados.tensao_amplitude,
            "modelo_eec": modelo,
            "tolerancia_kk_pct": tol_kk,
            "modo_peso": modo_peso,
            "f_min_Hz": float(an.espectro.df["Freq"].min()),
            "f_max_Hz": float(an.espectro.df["Freq"].max()),
            "n_pontos": int(len(an.espectro.df)),
        }
        subs.append(
            SubResultado(
                sufixo=sufixo,
                metricas=metricas_para_registro(an),
                unidades=dict(UNIDADES_EIS_EEC),
                meta=meta,
                dados={
                    "analise": an,
                    "analises_amostra": analises_ok,
                    "aspecto_1_1": aspecto_1_1,
                },
                avisos=avisos,
            )
        )
    return subs


def _eis_eec_lote_figura(sub: Any, id_saida: str, cfg_plot: dict) -> Any:
    an: AnaliseEspectroEIS = sub.dados["analise"]
    aspecto_1_1 = bool(sub.dados.get("aspecto_1_1", True))
    if id_saida == "nyquist_eec":
        analises_amostra = sub.dados.get("analises_amostra") or [an]
        am = analises_amostra[0].espectro.metadados.amostra
        fig = plotar_nyquist_por_amostra(am, analises_amostra, cfg_plot, aspecto_1_1=aspecto_1_1)
    elif id_saida == "bode_eec":
        fig = plotar_bode_comparativo([an], cfg_plot)
    else:
        fig = plotar_residuos_kk_ajuste(an, cfg_plot, modo="ambos" if an.ajuste is not None else "kk")
    try:
        fig.patch.set_facecolor("white")
        return fig
    except Exception:
        plt.close(fig)
        raise


def _eis_eec_lote_preparar_exibicao(
    amostra: str,
    subs: List[Any],
    ids_saida: Any,
) -> List[Tuple[Any, List[str]]]:
    analises_amostra = [
        _clonar_analise_com_rotulo(s.dados["analise"], amostra)
        for s in subs
    ]
    for s in subs:
        s.dados["analise"] = _clonar_analise_com_rotulo(s.dados["analise"], amostra)
        s.dados["analises_amostra"] = analises_amostra
    return [
        (s, [sid for sid in ids_saida if not (sid == "nyquist_eec" and idx_s > 0)])
        for idx_s, s in enumerate(subs)
    ]


def _eis_eec_lote_exportar_zip(
    pacote: Any,
    itens_subs: Any,
    cfg_plot: dict,
    params: Dict[str, Any],
) -> None:
    analises_eis: List[AnaliseEspectroEIS] = []
    for amostra, subs_eis in itens_subs:
        for sub_eis in subs_eis:
            an_eis = sub_eis.dados["analise"]
            analises_eis.append(_clonar_analise_com_rotulo(an_eis, amostra))
    if not analises_eis:
        return
    aspecto_1_1 = bool(params.get("aspecto_1_1", True))
    falhas_eis = escrever_pacote_eis_no_zip(
        pacote.zipfile,
        analises_eis,
        cfg_plot,
        prefixo_pasta="eis_eec/",
        aspecto_1_1=aspecto_1_1,
        pacote_rastreador=pacote,
    )
    for f_eis in falhas_eis:
        pacote.registrar_aviso(f_eis)


def _eis_eec_lote_figura_grupo(
    series: List[Tuple[str, Any]],
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Any:
    from core.lote import rotulo_serie_grupo  # noqa: PLC0415

    analises_grupo: List[AnaliseEspectroEIS] = []
    for idx, (amostra, sub) in enumerate(series):
        an: AnaliseEspectroEIS = sub.dados["analise"]
        rot = rotulo_serie_grupo(amostra, sub, idx, rotulos_custom)
        cond_orig = an.espectro.metadados.condicao
        if rotulos_custom and amostra in rotulos_custom and str(rotulos_custom[amostra]).strip():
            am_nome = str(rotulos_custom[amostra]).strip()
            analises_grupo.append(_clonar_analise_com_rotulo(an, am_nome, cond_orig))
        elif sub.sufixo:
            analises_grupo.append(_clonar_analise_com_rotulo(an, amostra, sub.sufixo))
        else:
            analises_grupo.append(_clonar_analise_com_rotulo(an, rot, cond_orig))

    aspecto_1_1 = bool(series[0][1].dados.get("aspecto_1_1", True))
    if id_saida == "nyquist_eec":
        amostras_dist = {a.espectro.metadados.amostra for a in analises_grupo}
        if len(amostras_dist) == 1:
            am_unica = next(iter(amostras_dist))
            fig = plotar_nyquist_por_amostra(
                am_unica,
                analises_grupo,
                cfg_plot,
                aspecto_1_1=aspecto_1_1,
                titulo=titulo_custom,
            )
        else:
            clones_rot = [
                _clonar_analise_com_rotulo(
                    a,
                    "Comparativo",
                    f"{a.espectro.metadados.amostra} — {a.espectro.metadados.condicao}",
                )
                for a in analises_grupo
            ]
            fig = plotar_nyquist_por_amostra(
                "Comparativo",
                clones_rot,
                cfg_plot,
                aspecto_1_1=aspecto_1_1,
                titulo=titulo_custom or "Nyquist — Grupo",
            )
    elif id_saida == "bode_eec":
        fig = plotar_bode_comparativo(analises_grupo, cfg_plot, titulo=titulo_custom)
    else:
        fig = plotar_residuos_kk_ajuste(
            analises_grupo[0],
            cfg_plot,
            modo="ambos" if analises_grupo[0].ajuste is not None else "kk",
            titulo=titulo_custom,
        )
    try:
        fig.patch.set_facecolor("white")
        return fig
    except Exception:
        plt.close(fig)
        raise


def get_batch_spec() -> Any:
    """Especificação plug-and-play para processamento em lote de EIS Quantitativo (EEC & KK)."""
    from core.lote import ParametroLote, SaidaLote, TecnicaLote  # noqa: PLC0415

    return TecnicaLote(
        id="eis_eec",
        rotulo="EIS Quantitativo (EEC & KK)",
        tecnica_resultados=registro_central.TEC_EIS_EEC,
        extensoes=(".csv", ".txt", ".dat", ".z"),
        palavras_chave=("eis_eec", "eec", "kk", "randles", "cpe"),
        saidas=(
            SaidaLote("nyquist_eec", "Nyquist por amostra (dados + ajuste EEC)"),
            SaidaLote("bode_eec", "Bode comparativo (|Z| e Fase vs. log f)"),
            SaidaLote("residuos_kk_fit", "Resíduos Kramers-Kronig e Ajuste"),
        ),
        saidas_padrao=("nyquist_eec", "bode_eec", "residuos_kk_fit"),
        parametros_padrao=dict(EIS_EEC_PARAMETROS),
        parsear=_eis_eec_lote_parsear,
        calcular=_eis_eec_lote_calcular,
        gerar_saida=_eis_eec_lote_figura,
        permite_replicas=True,
        descricao=(
            "Validação Linear KK (Voigt) + ajuste EEC (Randles C/CPE ou 2 arcos); "
            "múltiplas condições na mesma amostra são mantidas separadas."
        ),
        gerar_figura_grupo=_eis_eec_lote_figura_grupo,
        parametros_schema=(
            ParametroLote(
                chave="modelo",
                rotulo="Modelo de Circuito Equivalente",
                tipo="select",
                padrao="randles_cpe",
                opcoes=tuple(MODELOS_EEC.keys()),
                rotulos_opcoes={k: MODELOS_EEC[k]["rotulo"] for k in MODELOS_EEC},
            ),
            ParametroLote(
                chave="modo_peso",
                rotulo="Ponderação do ajuste CNLS",
                tipo="select",
                padrao="modulus",
                opcoes=tuple(MODOS_PESO_EEC),
                rotulos_opcoes=dict(ROTULOS_PESO_EEC),
            ),
            ParametroLote(
                chave="tolerancia_kk_pct",
                rotulo="Tolerância KK (%)",
                tipo="float",
                padrao=2.0,
                min_val=0.1,
                max_val=20.0,
                step=0.25,
                formato="%.2f",
            ),
            ParametroLote(
                chave="inverter_sinal_zim",
                rotulo="Sinal de Z''",
                tipo="select",
                padrao=None,
                opcoes=(None, True, False),
                rotulos_opcoes={
                    None: "Automático (-Z'' dominante)",
                    True: "Forçar inversão (-Z'')",
                    False: "Manter sinal do arquivo",
                },
            ),
            ParametroLote(
                chave="aspecto_1_1",
                rotulo="Nyquist aspect ratio 1:1",
                tipo="bool",
                padrao=True,
            ),
            ParametroLote(
                chave="incluir_indutancia_kk",
                rotulo="Termo L no KK",
                tipo="bool",
                padrao=True,
            ),
            ParametroLote(
                chave="incluir_capacitancia_kk",
                rotulo="Termo 1/(jωC) no KK",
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
        ),
        preparar_subs_exibicao=_eis_eec_lote_preparar_exibicao,
        exportar_zip_extra=_eis_eec_lote_exportar_zip,
        substitui_zip_figuras_padrao=True,
        ordem=35.0,
    )


def _tr(chave_tr: str, **kwargs: Any) -> str:
    idioma = st.session_state.get("idioma", DEFAULT_LOCALE)
    return t(f"addons.eis_quantitativo.{chave_tr}", lang=idioma, **kwargs)


def _render_corpo(cfg_plot: dict, coletor: ColetorResultados) -> None:
    usar_virgula = bool(cfg_plot.get("usar_virgula", True))

    cabecalho_secao(
        _tr("cabecalho_titulo"),
        _tr("cabecalho_descricao"),
        icone="🔬",
    )

    entrada = painel_entrada(
        _KEY,
        _tr("uploader_label"),
        tipos=("csv", "txt", "dat", "z"),
        multiplos=True,
        key_uploader=chave(_KEY, "uploader"),
    )
    pacote_vinc, forcar_sync = render_seletor_vinculo_eis(
        _ID_SHARE_EISQ,
        chave(_KEY, "link"),
        tem_upload_proprio=not entrada.vazia,
        exigir_bytes=True,
        on_desvincular=lambda: _podar_estado_eisq(limpar_tudo=True),
    )
    pares_vinc = (
        arquivos_efemeros_do_pacote(pacote_vinc)
        if pacote_vinc is not None
        else [(arq, None) for arq in entrada.arquivos]
    )
    if not pares_vinc:
        _podar_estado_eisq(limpar_tudo=True)
        publicar_espectros_eis_ui(_ID_SHARE_EISQ, f"{ICON} {TITLE}", [])
        msg_sem_dados(_tr("sem_dados_msg"))
        return

    with st.expander(_tr("expander_config"), expanded=True):
        c1, c2, c3 = st.columns([1.6, 1.1, 1.1])
        opcoes_modelos_eec = list(MODELOS_EEC.keys())
        rotulos_modelos_eec = {
            "randles_c": _tr("modelo_randles_c"),
            "randles_cpe": _tr("modelo_randles_cpe"),
            "two_arcs_cpe": _tr("modelo_two_arcs_cpe"),
        }
        opcoes_peso_eec = list(MODOS_PESO_EEC)
        rotulos_peso_eec = {
            "modulus": _tr("peso_modulus"),
            "unitario": _tr("peso_unitario"),
            "escala_max": _tr("peso_escala_max"),
        }
        modelo_eec = c1.selectbox(
            _tr("modelo_eec_label"),
            options=opcoes_modelos_eec,
            index=obter_indice_opcao_sessao(st.session_state, "eisq", "modelo_eec", opcoes_modelos_eec, 1),
            format_func=lambda k: rotulos_modelos_eec.get(k, MODELOS_EEC[k]["rotulo"]),
            key=chave(_KEY, "modelo_eec"),
        )
        modo_peso = c2.selectbox(
            _tr("modo_peso_label"),
            options=opcoes_peso_eec,
            index=obter_indice_opcao_sessao(st.session_state, "eisq", "modo_peso", opcoes_peso_eec, 0),
            format_func=lambda k: rotulos_peso_eec.get(k, ROTULOS_PESO_EEC[k]),
            key=chave(_KEY, "modo_peso"),
        )
        sinal_opcoes = {
            "auto": _tr("sinal_auto"),
            "inverter": _tr("sinal_inverter"),
            "manter": _tr("sinal_manter"),
        }
        opcoes_sinal_eisq = list(sinal_opcoes.keys())
        sinal_sel = c3.selectbox(
            _tr("convencao_zim_label"),
            options=opcoes_sinal_eisq,
            index=obter_indice_opcao_sessao(st.session_state, "eisq", "sinal_zim", opcoes_sinal_eisq, 0),
            format_func=lambda k: sinal_opcoes[k],
            key=chave(_KEY, "sinal_zim"),
        )
        flag_zim = {"auto": None, "inverter": True, "manter": False}[sinal_sel]

        k1, k2, k3, k4 = st.columns(4)
        tolerancia_kk = float(
            k1.number_input(
                _tr("tol_kk_label"),
                min_value=0.1,
                max_value=25.0,
                value=float(obter_numero_sessao(st.session_state, "eisq", "tol_kk", 2.0, min_val=0.1, max_val=25.0, tipo=float)),
                step=0.5,
                format="%.1f",
                key=chave(_KEY, "tol_kk"),
            )
        )
        incluir_ind_kk = bool(
            k2.checkbox(
                _tr("chk_kk_ind"),
                value=obter_bool_sessao(st.session_state, "eisq", "kk_ind", True),
                key=chave(_KEY, "kk_ind"),
            )
        )
        incluir_cap_kk = bool(
            k3.checkbox(
                _tr("chk_kk_cap"),
                value=obter_bool_sessao(st.session_state, "eisq", "kk_cap", True),
                key=chave(_KEY, "kk_cap"),
            )
        )
        salvar_param_sessao(st.session_state, "eisq", "modelo_eec", str(modelo_eec))
        salvar_param_sessao(st.session_state, "eisq", "modo_peso", str(modo_peso))
        salvar_param_sessao(st.session_state, "eisq", "sinal_zim", str(sinal_sel))
        salvar_param_sessao(st.session_state, "eisq", "tol_kk", tolerancia_kk)
        salvar_param_sessao(st.session_state, "eisq", "kk_ind", bool(incluir_ind_kk))
        salvar_param_sessao(st.session_state, "eisq", "kk_cap", bool(incluir_cap_kk))
        restringir_freq = bool(
            k4.checkbox(_tr("chk_restringir_freq"), value=False, key=chave(_KEY, "usar_faixa_f"))
        )

        faixa_log_f: Optional[Tuple[float, float]] = None
        if restringir_freq:
            f_col1, f_col2 = st.columns(2)
            f_lo = float(f_col1.number_input(_tr("f_min_label"), value=-2.0, step=0.2, key=chave(_KEY, "f_min")))
            f_hi = float(f_col2.number_input(_tr("f_max_label"), value=6.0, step=0.2, key=chave(_KEY, "f_max")))
            if f_hi <= f_lo:
                publicar_espectros_eis_ui(_ID_SHARE_EISQ, f"{ICON} {TITLE}", [])
                msg_aviso(_tr("aviso_faixa_invalida"))
                return
            faixa_log_f = (f_lo, f_hi)

        g1, g2, g3, g4 = st.columns(4)
        aspecto_1_1 = bool(g1.checkbox(_tr("chk_aspecto_1_1"), value=True, key=chave(_KEY, "aspect_1_1")))
        unificar_limites = bool(
            g2.checkbox(_tr("chk_unificar_limites"), value=False, key=chave(_KEY, "unif_lim"))
        )
        mostrar_ajuste_plots = bool(
            g3.checkbox(_tr("chk_mostrar_ajuste"), value=True, key=chave(_KEY, "show_fit"))
        )
        notacao_pot = bool(
            g4.checkbox(_tr("chk_notacao_pot"), value=True, key=chave(_KEY, "not_pot"))
        )

        p1, p2 = st.columns([1.4, 1.0])
        opcoes_presets_eisq = list(PRESETS_VISUALIZACAO.keys())
        rotulos_presets_eisq = {
            "sidebar_global": _tr("preset_sidebar_global"),
            "artigo_nature_okabe": _tr("preset_artigo_nature_okabe"),
            "artigo_duplo_tol": _tr("preset_artigo_duplo_tol"),
            "tese_abnt": _tr("preset_tese_abnt"),
            "apresentacao_slides": _tr("preset_apresentacao_slides"),
            "impressao_pb": _tr("preset_impressao_pb"),
        }
        desc_presets_eisq = {
            "sidebar_global": _tr("preset_desc_sidebar_global"),
            "artigo_nature_okabe": _tr("preset_desc_artigo_nature_okabe"),
            "artigo_duplo_tol": _tr("preset_desc_artigo_duplo_tol"),
            "tese_abnt": _tr("preset_desc_tese_abnt"),
            "apresentacao_slides": _tr("preset_desc_apresentacao_slides"),
            "impressao_pb": _tr("preset_desc_impressao_pb"),
        }
        idx_preset_eisq = obter_indice_opcao_sessao(st.session_state, "eisq", "preset_vis", opcoes_presets_eisq, 0)
        preset_help_key = st.session_state.get(chave(_KEY, "preset_vis"), opcoes_presets_eisq[idx_preset_eisq])
        preset_id = p1.selectbox(
            _tr("preset_vis_label"),
            options=opcoes_presets_eisq,
            index=idx_preset_eisq,
            format_func=lambda k: rotulos_presets_eisq.get(k, PRESETS_VISUALIZACAO[k].nome),
            help=desc_presets_eisq.get(preset_help_key, PRESETS_VISUALIZACAO[preset_help_key].descricao)
            if preset_help_key in PRESETS_VISUALIZACAO
            else "",
            key=chave(_KEY, "preset_vis"),
        )
        opcoes_paleta = ["_preset_"] + list(PALETAS_CORES.keys())
        rotulos_paletas_eisq = {
            "_preset_": _tr("paleta_auto_preset"),
            "origin_classico": _tr("paleta_origin_classico"),
            "okabe_ito": _tr("paleta_okabe_ito"),
            "tol_bright": _tr("paleta_tol_bright"),
            "tol_muted": _tr("paleta_tol_muted"),
            "grayscale_pub": _tr("paleta_grayscale_pub"),
        }
        pal_sel = p2.selectbox(
            _tr("paleta_label"),
            options=opcoes_paleta,
            index=obter_indice_opcao_sessao(st.session_state, "eisq", "preset_pal", opcoes_paleta, 0),
            format_func=lambda k: rotulos_paletas_eisq.get(k, ROTULOS_PALETAS.get(k, k)),
            key=chave(_KEY, "preset_pal"),
        )
        salvar_param_sessao(st.session_state, "eisq", "preset_vis", str(preset_id))
        salvar_param_sessao(st.session_state, "eisq", "preset_pal", str(pal_sel))
        pal_override = None if pal_sel == "_preset_" else pal_sel
        cfg_efetivo = aplicar_preset_cfg(cfg_plot, preset_id, palette_override=pal_override)
        usar_virgula = bool(cfg_efetivo.get("usar_virgula", True))

    # Leitura isolada por arquivo (com cache por SHA-1 na Camada 2)
    espectros: List[EspectroEIS] = []
    digests_arqs: List[str] = []
    raws_arqs: List[bytes] = []
    itens_vinc_arqs: List[Optional[Dict[str, Any]]] = []
    diag_mostrado = False
    for arq, item_vinc in pares_vinc:
        try:
            raw_b = arq.getvalue()
            esp, dig_arq = _ler_csv_eis_ui(
                raw_b,
                nome_arquivo=arq.name,
                opcoes=entrada.opcoes,
                inverter_sinal_zim=flag_zim,
            )
            espectros.append(esp)
            digests_arqs.append(dig_arq)
            raws_arqs.append(raw_b)
            itens_vinc_arqs.append(item_vinc)
            if not diag_mostrado and entrada.slot_diag is not None:
                exibir_diagnostico_leitura(entrada.slot_diag, esp.leitura_meta, arq.name)
                diag_mostrado = True
        except Exception as exc:  # noqa: BLE001
            msg_erro_leitura(arq.name, exc, contexto=_tr("ctx_espectro_eis"))

    if not espectros:
        _podar_estado_eisq(limpar_tudo=True)
        publicar_espectros_eis_ui(_ID_SHARE_EISQ, f"{ICON} {TITLE}", [])
        return

    # Edição de metadados inferidos (amostra, condição/gás, tensão/amplitude)
    with st.expander(_tr("expander_metadados"), expanded=True):
        st.caption(_tr("caption_metadados"))
        df_meta_in = pd.DataFrame(
            [
                {
                    "Ativo": True,
                    "Arquivo": e.metadados.arquivo,
                    "Amostra": e.metadados.amostra,
                    "Condição / Gás": e.metadados.condicao,
                    "Tensão / Amplitude": e.metadados.tensao_amplitude,
                    "Pontos": int(len(e.df)),
                    "Colunas mapeadas": (
                        f"f={e.colunas_mapeadas.get('Freq')}, "
                        f"Z'={e.colunas_mapeadas.get('Z_real') or e.colunas_mapeadas.get('Z_mod')}, "
                        f"Z''={e.colunas_mapeadas.get('Z_imag') or e.colunas_mapeadas.get('Phase')}"
                    ),
                }
                for e in espectros
            ]
        )
        assin_arqs = "|".join(
            f"{e.metadados.arquivo}:{len(e.df)}:{dig}" for e, dig in zip(espectros, digests_arqs)
        )
        chave_ed = hashlib.sha1(assin_arqs.encode("utf-8")).hexdigest()[:10]
        chave_ed_atual = chave(_KEY, "editor_meta", chave_ed)
        _podar_estado_eisq(manter_editor=chave_ed_atual)
        df_meta_edit = st.data_editor(
            df_meta_in,
            key=chave_ed_atual,
            hide_index=True,
            use_container_width=True,
            num_rows="fixed",
            disabled=["Arquivo", "Pontos", "Colunas mapeadas"],
            column_config={
                "Ativo": st.column_config.CheckboxColumn(_tr("col_ativo"), default=True),
                "Arquivo": st.column_config.TextColumn(_tr("col_arquivo")),
                "Amostra": st.column_config.TextColumn(_tr("col_amostra")),
                "Condição / Gás": st.column_config.TextColumn(_tr("col_condicao_gas")),
                "Tensão / Amplitude": st.column_config.TextColumn(_tr("col_tensao_amplitude")),
                "Pontos": st.column_config.NumberColumn(_tr("col_pontos"), format="%d"),
                "Colunas mapeadas": st.column_config.TextColumn(_tr("col_colunas_mapeadas")),
            },
        )

    espectros_ativos: List[EspectroEIS] = []
    extras_ativos: List[Tuple[bytes, Optional[Dict[str, Any]]]] = []
    for idx_e, esp in enumerate(espectros):
        if idx_e < len(df_meta_edit):
            row = df_meta_edit.iloc[idx_e]
            if not bool(row["Ativo"]):
                continue
            amostra_ed = str(row["Amostra"] if pd.notna(row["Amostra"]) else "").strip() or esp.metadados.amostra
            cond_ed = str(row["Condição / Gás"] if pd.notna(row["Condição / Gás"]) else "").strip() or "Padrão"
            tensao_ed = str(row["Tensão / Amplitude"] if pd.notna(row["Tensão / Amplitude"]) else "").strip()
            esp.metadados = MetadadosEIS(
                arquivo=esp.metadados.arquivo,
                amostra=amostra_ed,
                condicao=cond_ed,
                tensao_amplitude=tensao_ed,
                data_iso=esp.metadados.data_iso,
            )
        espectros_ativos.append(esp)
        extras_ativos.append((raws_arqs[idx_e], itens_vinc_arqs[idx_e]))

    if not espectros_ativos:
        st.session_state.pop("eisq_zip_cache", None)
        limpar_estado_controle_series(chave(_KEY, "series"))
        publicar_espectros_eis_ui(_ID_SHARE_EISQ, f"{ICON} {TITLE}", [])
        msg_aviso(_tr("aviso_nenhum_ativo"))
        return

    # Execução KK + EEC com isolamento de falhas
    analises: List[AnaliseEspectroEIS] = []
    extras_analises: List[Tuple[bytes, Optional[Dict[str, Any]]]] = []
    for esp, ext_e in zip(espectros_ativos, extras_ativos):
        try:
            an = _analisar_com_cache(
                esp,
                modelo=modelo_eec,
                tolerancia_kk_pct=tolerancia_kk,
                modo_peso=modo_peso,
                faixa_log_f=faixa_log_f,
                incluir_indutancia_kk=incluir_ind_kk,
                incluir_capacitancia_kk=incluir_cap_kk,
            )
            analises.append(an)
            extras_analises.append(ext_e)
        except Exception as exc:  # noqa: BLE001
            msg_erro_leitura(esp.metadados.arquivo, exc, contexto=_tr("ctx_analise_kk_eec"))

    if not analises:
        publicar_espectros_eis_ui(_ID_SHARE_EISQ, f"{ICON} {TITLE}", [])
        return

    # Registro central de resultados (um registro por amostra·condição)
    for an in analises:
        meta = an.espectro.metadados
        nome_reg = f"{meta.amostra} · {meta.condicao}" if meta.condicao and meta.condicao != "Padrão" else meta.amostra
        coletor.adicionar(
            nome_reg,
            metricas_para_registro(an),
            unidades=UNIDADES_EIS_EEC,
            meta={
                "arquivo": meta.arquivo,
                "amostra": meta.amostra,
                "condicao": meta.condicao,
                "tensao_amplitude": meta.tensao_amplitude,
                "modelo_eec": modelo_eec,
            },
            desambiguar=meta.arquivo,
        )

    # Avisos consolidados (KK fora da tolerância, convergência, Jacobiana singular)
    avisos_unicos: List[str] = []
    for an in analises:
        ident = f"{an.espectro.metadados.amostra} ({an.espectro.metadados.condicao})"
        for av in an.avisos:
            avisos_unicos.append(f"**{ident}**: {av}")
    if avisos_unicos:
        with st.expander(_tr("expander_avisos_kk_eec", qtd=len(avisos_unicos)), expanded=True):
            for av in avisos_unicos:
                st.warning(av)

    chaves_orig = rotulo_unico_condicoes(analises, incluir_amostra=True)
    por_chave_eisq = dict(zip(chaves_orig, analises))
    por_chave_extra = dict(zip(chaves_orig, extras_analises))
    if pacote_vinc is not None:
        itens_alinhados = [
            por_chave_extra[ch][1]
            for ch in chaves_orig
            if por_chave_extra[ch][1] is not None
        ]
        aplicar_sincronia_series_se_necessario(
            chave(_KEY, "series"),
            chave(_KEY, "link"),
            pacote_vinc["origem_id"],
            pacote_vinc["versao"],
            itens_alinhados,
            chaves_orig,
            cfg_efetivo,
            forcar=forcar_sync,
            estado=st.session_state,
        )
    cfg_series_eisq = render_controle_series(chaves_orig, cfg_efetivo, chave(_KEY, "series"))
    chaves_ord = [s["nome_original"] for s in cfg_series_eisq]
    analises_ord = [por_chave_eisq[ch] for ch in chaves_ord]
    rotulos_mapa_nyq = {
        s["nome_original"]: s["rotulo"]
        for s in cfg_series_eisq
        if s["rotulo"] != s["nome_original"]
    }
    rotulos_mapa_bode = {s["nome_original"]: s["rotulo"] for s in cfg_series_eisq}
    cores_mapa_eisq = {s["nome_original"]: s["cor"] for s in cfg_series_eisq}

    if pacote_vinc is None:
        itens_pool_eisq = [
            normalizar_item_compartilhado(
                an.espectro.metadados.arquivo,
                conteudo_bytes=por_chave_extra[ch][0],
                df=an.espectro.df,
                nome_canonico=ch,
                rotulo=rotulos_mapa_bode[ch],
                cor=cores_mapa_eisq[ch],
            )
            for ch, an in zip(chaves_ord, analises_ord)
        ]
        publicar_espectros_eis_ui(_ID_SHARE_EISQ, f"{ICON} {TITLE}", itens_pool_eisq)
    else:
        publicar_espectros_eis_ui(_ID_SHARE_EISQ, f"{ICON} {TITLE}", [])

    # Mapear hashes reais dos arquivos ativos (para cache .zip detectar trocas com mesmo tamanho/nome)
    digests_por_chave = {
        ch: hashlib.sha1(por_chave_extra[ch][0] or b"").hexdigest()[:16]
        for ch in chaves_ord
        if ch in por_chave_extra
    }

    # Resumo quantitativo e tabela consolidada
    n_ok_kk = sum(1 for a in analises_ord if a.kk.valido)
    n_conv = sum(1 for a in analises_ord if a.ajuste is not None and a.ajuste.convergiu)
    n_amostras = len({a.espectro.metadados.amostra for a in analises_ord})
    linha_metricas(
        [
            (_tr("metrica_espectros"), len(analises_ord)),
            (_tr("metrica_amostras"), n_amostras),
            (_tr("metrica_kk_ok"), f"{n_ok_kk}/{len(analises_ord)}"),
            (_tr("metrica_eec_conv"), f"{n_conv}/{len(analises_ord)}"),
        ],
        usar_virgula=usar_virgula,
    )

    df_params_raw = tabela_parametros_consolidados(analises_ord)
    st.markdown(f"#### {_tr('titulo_tabela_params')}")
    df_params_vis = _formatar_resumo_tabela(
        df_params_raw,
        usar_virgula,
        sim_txt=_tr("kk_sim"),
        nao_txt=_tr("kk_nao"),
    )
    st.dataframe(
        df_params_vis,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Amostra": _tr("col_amostra"),
            "Condição": _tr("col_condicao"),
            "Tensão/Ampl.": _tr("col_tensao_ampl"),
            "KK Válido": _tr("col_kk_valido"),
            "KK RMS (%)": _tr("col_kk_rms"),
            "Pts > Tol.": _tr("col_pts_fora_tol"),
            "Modelo EEC": _tr("col_modelo_eec"),
            "Convergiu": _tr("col_convergiu"),
            "χ² red.": _tr("col_chi2_red"),
        },
    )

    c_dl1, c_dl2 = st.columns(2)
    with c_dl1:
        botao_download_csv(
            df_params_raw,
            "Parametros_EIS_EEC_KK_Consolidados",
            cfg_efetivo,
            chave(_KEY, "dl_params"),
            label=_tr("btn_dl_params_csv"),
        )
    with c_dl2:
        assin_zip = _assinatura_zip_eisq(
            analises_ord=analises_ord,
            digests_arqs=[digests_por_chave.get(ch, "") for ch in chaves_ord],
            cfg_series=cfg_series_eisq,
            cfg_efetivo=cfg_efetivo,
            modelo_eec=modelo_eec,
            modo_peso=modo_peso,
            tolerancia_kk=tolerancia_kk,
            faixa_log_f=faixa_log_f,
            incluir_ind_kk=incluir_ind_kk,
            incluir_cap_kk=incluir_cap_kk,
            aspecto_1_1=aspecto_1_1,
            unificar_limites=unificar_limites,
            notacao_pot=notacao_pot,
            flag_zim=flag_zim,
            opcoes_parser=entrada.opcoes,
            idioma=str(st.session_state.get("idioma", DEFAULT_LOCALE)),
        )
        cache_zip = st.session_state.get("eisq_zip_cache")
        if cache_zip and cache_zip[0] != assin_zip:
            st.session_state.pop("eisq_zip_cache", None)
            cache_zip = None

        if st.button(_tr("btn_gerar_zip"), key=chave(_KEY, "btn_zip"), use_container_width=True):
            try:
                pacote_bytes = exportar_pacote_zip_eis(
                    analises_ord,
                    cfg_efetivo,
                    aspecto_1_1=aspecto_1_1,
                    unificar_limites_nyquist=unificar_limites,
                    notacao_potencia_freq=notacao_pot,
                    rotulos_custom=rotulos_mapa_nyq,
                    cores_custom=cores_mapa_eisq,
                )
                st.session_state["eisq_zip_cache"] = (
                    assin_zip,
                    pacote_bytes,
                    "Pacote_EIS_Quantitativo.zip",
                )
                cache_zip = st.session_state["eisq_zip_cache"]
            except Exception as exc:  # noqa: BLE001
                msg_aviso(_tr("aviso_erro_zip", erro=f"{type(exc).__name__}: {exc}"))

        if cache_zip:
            st.download_button(
                _tr("btn_dl_zip"),
                data=cache_zip[1],
                file_name=cache_zip[2],
                mime="application/zip",
                key=chave(_KEY, "dl_zip"),
                use_container_width=True,
            )

    # Visualizações em sub-abas lazy dedicadas
    _SUBABAS_EISQ = (
        "📈 Nyquist por Amostra",
        "📉 Bode Comparativo",
        "🧪 Resíduos KK & Ajuste",
    )
    rotulos_subabas_eisq = {
        _SUBABAS_EISQ[0]: _tr("subaba_nyquist"),
        _SUBABAS_EISQ[1]: _tr("subaba_bode"),
        _SUBABAS_EISQ[2]: _tr("subaba_residuos"),
    }
    subaba_eisq = seletor_abas_lazy(
        _SUBABAS_EISQ,
        key=chave(_KEY, "subaba_vis"),
        label=_tr("label_subabas"),
        format_func=lambda s: rotulos_subabas_eisq.get(s, s),
    )

    if subaba_eisq == _SUBABAS_EISQ[0]:
        figs_nyq = gerar_figuras_nyquist_por_amostra(
            analises_ord,
            cfg_efetivo,
            aspecto_1_1=aspecto_1_1,
            unificar_limites=unificar_limites,
            mostrar_ajuste=mostrar_ajuste_plots,
            rotulos_custom=rotulos_mapa_nyq,
            cores_custom=cores_mapa_eisq,
        )
        try:
            for idx_am, (amostra_nome, fig_nyq) in enumerate(figs_nyq.items()):
                st.markdown(_tr("titulo_amostra_nyquist", amostra=amostra_nome))
                st.pyplot(fig_nyq)
                botao_download_figura(
                    fig_nyq,
                    f"Nyquist_{amostra_nome}",
                    cfg_efetivo,
                    chave(_KEY, "nyq", idx_am),
                )
        finally:
            for fig_nyq in figs_nyq.values():
                plt.close(fig_nyq)

    elif subaba_eisq == _SUBABAS_EISQ[1]:
        sig_bode = hashlib.sha1("|".join(chaves_ord).encode("utf-8")).hexdigest()[:10]
        chave_bode = chave(_KEY, "bode_sel_ch", sig_bode)
        _podar_estado_eisq(manter_bode=chave_bode)
        sel_bode = st.multiselect(
            _tr("sel_bode_label"),
            options=chaves_ord,
            default=chaves_ord,
            format_func=lambda ch: f"{rotulos_mapa_bode.get(ch, ch)} [{por_chave_eisq[ch].espectro.metadados.arquivo}]",
            key=chave_bode,
        )
        if not sel_bode:
            msg_aviso(_tr("aviso_bode_vazio"))
        else:
            fig_bode = plotar_bode_comparativo(
                [por_chave_eisq[ch] for ch in sel_bode],
                cfg_efetivo,
                mostrar_ajuste=mostrar_ajuste_plots,
                notacao_potencia_freq=notacao_pot,
                rotulos_custom=[rotulos_mapa_bode[ch] for ch in sel_bode],
                cores_custom=[cores_mapa_eisq[ch] for ch in sel_bode],
            )
            try:
                st.pyplot(fig_bode)
                botao_download_figura(fig_bode, "Bode_Comparativo_EIS", cfg_efetivo, chave(_KEY, "bode_fig"))
            finally:
                plt.close(fig_bode)

    else:
        key_res = chave(_KEY, "res_sel")
        if key_res in st.session_state and st.session_state[key_res] not in chaves_ord:
            st.session_state.pop(key_res, None)
        ch_sel_ui = st.selectbox(
            _tr("sel_residuos_label"),
            options=chaves_ord,
            format_func=lambda ch: (
                f"{rotulos_mapa_bode.get(ch, ch)} "
                f"[{por_chave_eisq[ch].espectro.metadados.arquivo}]"
            ),
            key=key_res,
        )
        ch_sel = str(ch_sel_ui) if ch_sel_ui in por_chave_eisq else chaves_ord[0]
        an_sel = por_chave_eisq[ch_sel]
        rot_sel_custom = rotulos_mapa_nyq.get(ch_sel)
        key_res_modo = chave(_KEY, "res_modo")
        opcoes_modo = _sanear_modo_residuos_eisq(
            st.session_state,
            key_res_modo,
            an_sel.ajuste is not None,
        )
        rot_modo = {
            "ambos": _tr("modo_res_ambos"),
            "kk": _tr("modo_res_kk"),
            "ajuste": _tr("modo_res_ajuste"),
        }
        modo_res = st.radio(
            _tr("radio_residuos_label"),
            options=opcoes_modo,
            horizontal=True,
            format_func=lambda m: rot_modo[m],
            key=key_res_modo,
        )
        fig_res = plotar_residuos_kk_ajuste(
            an_sel,
            cfg_efetivo,
            modo=modo_res,
            notacao_potencia_freq=notacao_pot,
            titulo=_tr("titulo_diag_residuos", rotulo=rot_sel_custom) if rot_sel_custom else None,
        )
        try:
            st.pyplot(fig_res)
            tag_res = hashlib.md5(ch_sel.encode("utf-8")).hexdigest()[:8]
            botao_download_figura(
                fig_res,
                f"Residuos_{an_sel.espectro.metadados.amostra}_{an_sel.espectro.metadados.condicao}",
                cfg_efetivo,
                chave(_KEY, "res_fig", tag_res),
            )
        finally:
            plt.close(fig_res)

        if an_sel.kk.n_pontos_fora > 0:
            st.markdown(_tr("titulo_pts_fora_kk", tol=f"{an_sel.kk.tolerancia_pct:g}"))
            df_pts_fora = pd.DataFrame(
                {
                    "Freq (Hz)": an_sel.kk.freq[an_sel.kk.mascara_fora_tolerancia],
                    "ΔRe (%)": an_sel.kk.residuo_re_pct[an_sel.kk.mascara_fora_tolerancia],
                    "ΔIm (%)": an_sel.kk.residuo_im_pct[an_sel.kk.mascara_fora_tolerancia],
                }
            )
            st.dataframe(df_pts_fora, use_container_width=True, hide_index=True)


def render(cfg_plot: dict) -> None:
    """Ponto de entrada do app.py: executa dentro da sessão do registro central de resultados."""
    with sessao_resultados(registro_central.TEC_EIS_EEC, _ORIGEM_REGISTRO, cfg_plot, "eisq_reg") as coletor:
        _render_corpo(cfg_plot, coletor)
