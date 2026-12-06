# -*- coding: utf-8 -*-
"""
core/lote_tecnicas.py
Adaptadores das técnicas (I×V, I×t, EIS, ZView, UV-Vis) para o Processamento em Lote (core/lote.py).

Princípio: NÃO duplicar regras de cálculo das técnicas. Cada adaptador
  1. usa o parser de core/parsers.py;
  2. reaproveita as funções PURAS que os add-ons já possuem (resolvidas em tempo de execução por
     `_simbolo_addon`, a partir do módulo que o app.py já carregou) — ex.: _interpolar_ramo e _ajustar_reta_ohm
     (I×V), _estimar_curva_drift, _calcular_ciclos e _calcular_covs_bloco (I×t), executar_predicao_cnls_cached e
     _registrar_resultado_zview (ZView), _calcular_w_spano_mev e _encontrar_janela_linear_tauc (UV-Vis);
  3. replica apenas a "cola" que hoje vive dentro do render() de cada add-on (conversão de unidades, janelas
     padrão, escolha do ciclo a registrar). Essa cola é MARCADA com 'ESPELHA' e coberta por testes de paridade
     (o lote deve devolver os mesmos números que o add-on com os mesmos parâmetros).

Suporta também plotagem conjunta (`gerar_figura_grupo`): quando vários itens/arquivos compartilham o mesmo
número de gráfico (`grupo_grafico`), cada técnica desenha todas as curvas no mesmo eixo com estética
consistente aos add-ons individuais, aceitando rótulos de legenda e título personalizados.

Se um add-on mudar a função reaproveitada, o item do lote falha com mensagem clara indicando qual função
procurar — nunca devolve número silenciosamente diferente.

Sem chamadas st.*; os gráficos são criados sob demanda (gerar_saida / gerar_figura_grupo) e devolvidos como Figure.
"""

import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core import resultados as registro_central
from core.eis_core import (
    MODELOS_EEC,
    MODOS_PESO_EEC,
    UNIDADES_EIS_EEC,
    AnaliseEspectroEIS,
    EspectroEIS,
    MetadadosEIS,
    analisar_espectro_eis,
    escrever_pacote_eis_no_zip,
    ler_csv_eis,
    metricas_para_registro,
    plotar_bode_comparativo,
    plotar_nyquist_por_amostra,
    plotar_residuos_kk_ajuste,
)
from core.lote import (
    ArquivoParseado,
    SaidaLote,
    SubResultado,
    TecnicaLote,
    gerar_figura_grupo_tecnica,
)
from core.parsers import (
    OpcoesParser,
    extrair_cary_uvvis,
    extrair_keithley_it,
    extrair_keithley_iv,
    extrair_solartron_eis,
)
from core.plotting import aplicar_estilo_origin, formatar_eixo_freq_bode
from core.presets_export import PALETAS_CORES, cor_da_paleta, estilo_serie_cfg
from core.ui import legenda_origin, nova_figura_origin

BASE_DIR = Path(__file__).resolve().parent.parent
HC_EV_NM = 1239.841984  # h·c em eV·nm (mesmo valor do add-on UV-Vis)

ADDON_IV = "addon_iv_dc"
ADDON_IT = "addon_it_transiente"
ADDON_EIS = "addon_eis_solartron"
ADDON_ZVIEW = "addon_zview_preditor"
ADDON_UVVIS = "addon_uvvis"

PALETA_CONJUNTA = PALETAS_CORES["origin_classico"]

MARCADORES_CONJUNTA = ("o", "s", "^", "D", "v", "P", "X", "<", ">")


# ==============================================================================
# ACESSO ÀS FUNÇÕES PURAS DOS ADD-ONS
# ==============================================================================
_MODULOS_FORA_DO_APP: Dict[str, Any] = {}


def _modulo_addon(stem: str) -> Any:
    """
    Módulo do add-on: o que o app.py já carregou (sys.modules['addons.<stem>']), ou — fora do app, em testes —
    carregado do arquivo addons/<stem>.py.
    """
    mod = sys.modules.get(f"addons.{stem}")
    if mod is not None:
        return mod
    if stem in _MODULOS_FORA_DO_APP:
        return _MODULOS_FORA_DO_APP[stem]
    caminho = BASE_DIR / "addons" / f"{stem}.py"
    if not caminho.exists():
        raise RuntimeError(f"Add-on '{stem}.py' não encontrado em {caminho.parent}; a técnica não pode ser calculada.")
    spec = importlib.util.spec_from_file_location(f"addons.{stem}", str(caminho))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Não foi possível carregar '{stem}.py'.")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _MODULOS_FORA_DO_APP[stem] = mod
    return mod


def _simbolo_addon(stem: str, nome: str) -> Any:
    mod = _modulo_addon(stem)
    obj = getattr(mod, nome, None)
    if obj is None:
        raise RuntimeError(
            f"'{nome}' não foi encontrado em {stem}.py. O add-on foi alterado? "
            f"Ajuste core/lote_tecnicas.py para o novo nome antes de usar esta técnica no lote."
        )
    return obj


# ==============================================================================
# UTILITÁRIOS COMUNS
# ==============================================================================
def _cor(idx: int, cfg_plot: Optional[dict] = None) -> str:
    return cor_da_paleta(idx, cfg_plot)


def _marcador(idx: int) -> str:
    return MARCADORES_CONJUNTA[idx % len(MARCADORES_CONJUNTA)]


def _rotulo_serie(
    amostra: str,
    sub: SubResultado,
    idx: int,
    rotulos_custom: Optional[Dict[str, str]] = None,
) -> str:
    base = amostra.strip() or f"Item {idx + 1}"
    chave_composta = f"{base} · {sub.sufixo}" if sub.sufixo else base
    if rotulos_custom:
        if chave_composta in rotulos_custom and str(rotulos_custom[chave_composta]).strip():
            return str(rotulos_custom[chave_composta]).strip()
        if base in rotulos_custom and str(rotulos_custom[base]).strip():
            custom_base = str(rotulos_custom[base]).strip()
            return f"{custom_base} · {sub.sufixo}" if sub.sufixo else custom_base
    return chave_composta


def _aplicar_titulo_se_houver(ax: Any, titulo: Optional[str], cfg_plot: dict) -> None:
    if titulo and str(titulo).strip():
        ax.set_title(str(titulo).strip(), fontsize=int(cfg_plot.get("font_labels", 12)), pad=8)


def _media_de_subresultados(por_arquivo: List[List[SubResultado]]) -> List[SubResultado]:
    """
    Consolida réplicas (um SubResultado por arquivo e por sufixo): média das métricas numéricas (ignora NaN),
    valor do 1º arquivo para métricas não numéricas, desvio-padrão em meta['desvio_padrao'] e n em meta['n_replicas'].
    Com um único arquivo devolve o próprio resultado, sem alteração.
    """
    if len(por_arquivo) == 1:
        return por_arquivo[0]
    sufixos: List[str] = []
    for subs in por_arquivo:
        for s in subs:
            if s.sufixo not in sufixos:
                sufixos.append(s.sufixo)
    consolidados: List[SubResultado] = []
    for suf in sufixos:
        itens = [s for subs in por_arquivo for s in subs if s.sufixo == suf]
        base = itens[0]
        metricas: Dict[str, Any] = {}
        desvios: Dict[str, float] = {}
        for nome in base.metricas:
            valores = [i.metricas.get(nome) for i in itens]
            numericos = [float(v) for v in valores if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)]
            if numericos and len(numericos) == len([v for v in valores if v is not None]):
                finitos = np.array([v for v in numericos if np.isfinite(v)], dtype=float)
                metricas[nome] = float(np.mean(finitos)) if len(finitos) else float("nan")
                desvios[nome] = float(np.std(finitos, ddof=1)) if len(finitos) > 1 else float("nan")
            else:
                metricas[nome] = base.metricas[nome]
        meta = dict(base.meta)
        meta.update({"n_replicas": len(itens), "desvio_padrao": desvios})
        avisos = [a for i in itens for a in i.avisos]
        consolidados.append(
            SubResultado(sufixo=suf, metricas=metricas, unidades=dict(base.unidades), meta=meta, dados=base.dados, avisos=avisos)
        )
    return consolidados


def _por_arquivo_e_media(
    grupo: List[ArquivoParseado],
    calcular_um: Callable[[ArquivoParseado], List[SubResultado]],
) -> List[SubResultado]:
    """Calcula cada arquivo isoladamente e consolida as réplicas pela média."""
    return _media_de_subresultados([calcular_um(a) for a in grupo])


# ==============================================================================
# I×V (DC / KEITHLEY) — reaproveita addon_iv_dc: _interpolar_ramo, _ajustar_reta_ohm, _integrar_trapezio, _meta_registro_iv
# ==============================================================================
IV_MODOS = ("consolidada", "ida", "volta", "histerese")
IV_ROTULO_MODO = {
    "consolidada": "Consolidado",
    "ida": "Ida",
    "volta": "Volta",
    "histerese": "Histerese (Ida e Volta)",
}
IV_PARAMETROS = {"modo": "consolidada", "fator_geom": 5.1, "n_pontos": 100, "v_min": None, "v_max": None}


def _iv_parsear(conteudo: bytes, nome: str, opcoes: OpcoesParser, params: Dict[str, Any]) -> Any:
    return extrair_keithley_iv(conteudo, opcoes=opcoes)


def _iv_calcular(grupo: List[ArquivoParseado], params: Dict[str, Any]) -> List[SubResultado]:
    interpolar = _simbolo_addon(ADDON_IV, "_interpolar_ramo")
    ajustar = _simbolo_addon(ADDON_IV, "_ajustar_reta_ohm")
    integrar = _simbolo_addon(ADDON_IV, "_integrar_trapezio")
    meta_iv = _simbolo_addon(ADDON_IV, "_meta_registro_iv")
    unidades = dict(_simbolo_addon(ADDON_IV, "_UNIDADES_IV"))

    ativas = [{"nome": a.nome, "df": a.dados[0]} for a in grupo]  # ESPELHA addon_01: amostras_lidas
    v_glob_min = float(min(a["df"]["Voltage"].min() for a in ativas))
    v_glob_max = float(max(a["df"]["Voltage"].max() for a in ativas))
    if v_glob_max <= v_glob_min:
        raise ValueError("O intervalo de tensão nos arquivos é constante (ΔV = 0).")

    v_min = float(params["v_min"]) if params.get("v_min") is not None else round(v_glob_min, 3)
    v_max = float(params["v_max"]) if params.get("v_max") is not None else round(v_glob_max, 3)
    if v_max <= v_min:
        raise ValueError("Faixa de tensão inválida: o máximo deve ser maior que o mínimo.")
    n_pontos = int(params["n_pontos"])
    k = float(params["fator_geom"])
    v_grid = np.linspace(v_min, v_max, n_pontos)
    modo = str(params["modo"])
    if modo not in IV_MODOS:
        raise ValueError(f"Modo I×V desconhecido: '{modo}'.")

    dados_plot: Dict[str, Any] = {"v_grid": v_grid, "modo": modo}
    if modo == "histerese":
        mat_ida = interpolar(ativas, v_grid, v_min, v_max, sinal_ramo=1)
        mat_volta = interpolar(ativas, v_grid, v_min, v_max, sinal_ramo=-1)
        if mat_ida is None and mat_volta is None:
            raise ValueError("Não há pontos suficientes no intervalo de tensão selecionado.")
        metricas: Dict[str, Any] = {"ciclo_fechado": bool(mat_ida is not None and mat_volta is not None)}
        i_ida = i_volta = None
        if mat_ida is not None:
            i_ida = np.mean(mat_ida, axis=0)
            fit = ajustar(v_grid, i_ida, k)
            metricas.update({"R_ida": fit["r_ohms"], "sigma_ida": fit["sigma_sm"], "slope_ida": fit["slope"],
                             "R2_ida": fit["r2"], "n_curvas_ida": int(len(mat_ida))})
            dados_plot["ida"] = (i_ida, fit)
        if mat_volta is not None:
            i_volta = np.mean(mat_volta, axis=0)
            fit = ajustar(v_grid, i_volta, k)
            metricas.update({"R_volta": fit["r_ohms"], "sigma_volta": fit["sigma_sm"], "slope_volta": fit["slope"],
                             "R2_volta": fit["r2"], "n_curvas_volta": int(len(mat_volta))})
            dados_plot["volta"] = (i_volta, fit)
        if i_ida is not None and i_volta is not None:  # ESPELHA addon_01: área e desvio máximo do laço
            diff_abs = np.abs(i_ida - i_volta)
            pico = max(1e-15, float(np.max(np.abs(np.concatenate([i_ida, i_volta])))))
            metricas["area_histerese"] = float(integrar(diff_abs, v_grid))
            metricas["desvio_max_histerese"] = float(np.max(diff_abs) / pico * 100.0)
    else:
        sinal = {"consolidada": None, "ida": 1, "volta": -1}[modo]
        mat = interpolar(ativas, v_grid, v_min, v_max, sinal_ramo=sinal)
        if mat is None:
            raise ValueError("Não há pontos suficientes no intervalo de tensão selecionado.")
        i_mean = np.mean(mat, axis=0)
        fit = ajustar(v_grid, i_mean, k)
        metricas = {"R": fit["r_ohms"], "sigma": fit["sigma_sm"], "slope": fit["slope"], "R2": fit["r2"],
                    "n_curvas": int(len(mat))}
        dados_plot["media"] = (i_mean, fit)

    meta = meta_iv(ativas, IV_ROTULO_MODO[modo], k, v_min, v_max, n_pontos)
    return [SubResultado(metricas=metricas, unidades=unidades, meta=meta, dados=dados_plot)]


def _iv_figura(sub: SubResultado, id_saida: str, cfg_plot: dict) -> Any:
    v = sub.dados["v_grid"]
    fig, ax = nova_figura_origin(cfg_plot, "Voltagem, V (V)", "Corrente, I (µA)", labelpad=7)
    ax.axhline(0, color="black", linewidth=0.85, zorder=1)
    ax.axvline(0, color="black", linewidth=0.85, zorder=1)
    cores = {"media": "#000000", "ida": "#000000", "volta": "#1F618D"}
    rotulos = {"media": "Curva média", "ida": "Ida (ΔV > 0)", "volta": "Volta (ΔV < 0)"}
    for chave in ("media", "ida", "volta"):
        if chave in sub.dados:
            i_med, fit = sub.dados[chave]
            ax.plot(v, i_med * 1e6, "o", color=cores[chave], markersize=3.5, label=rotulos[chave], zorder=3)
            ax.plot(v, (fit["intercept"] + fit["slope"] * v) * 1e6, "--", color="#E60000", linewidth=1.5,
                    label=f"Ajuste (R = {fit['r_ohms']:.3g} Ω)", zorder=4)
    legenda_origin(ax, cfg_plot, loc="lower right")
    fig.tight_layout()
    return fig


def _iv_figura_grupo(
    series: Sequence[Tuple[str, SubResultado]],
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Any:
    """Plota várias séries I×V no mesmo gráfico seguindo exatamente o padrão Origin do add-on 01."""
    fig, ax = nova_figura_origin(cfg_plot, "Voltagem, V (V)", "Corrente, I (µA)", labelpad=7)
    ax.axhline(0, color="black", linewidth=0.85, zorder=1)
    ax.axvline(0, color="black", linewidth=0.85, zorder=1)
    lw, ms = estilo_serie_cfg(cfg_plot)
    for idx, (amostra, sub) in enumerate(series):
        cor = _cor(idx, cfg_plot)
        mk = _marcador(idx)
        rot = _rotulo_serie(amostra, sub, idx, rotulos_custom)
        v = sub.dados["v_grid"]
        if "media" in sub.dados:
            i_med, _ = sub.dados["media"]
            ax.plot(v, i_med * 1e6, f"{mk}-", color=cor, markersize=max(3.0, ms - 0.8), linewidth=max(1.0, lw * 0.9), label=rot, zorder=3)
        else:
            for ramo_chave, ramo_tag, estilo_mk in (("ida", "Ida", f"{mk}-"), ("volta", "Volta", f"{mk}--")):
                if ramo_chave in sub.dados:
                    i_r, _ = sub.dados[ramo_chave]
                    ax.plot(v, i_r * 1e6, estilo_mk, color=cor, markersize=max(3.0, ms - 1.0), linewidth=max(1.0, lw * 0.9), label=f"{rot} ({ramo_tag})", zorder=3)
    _aplicar_titulo_se_houver(ax, titulo_custom, cfg_plot)
    legenda_origin(ax, cfg_plot, loc="lower right")
    fig.tight_layout()
    return fig


# ==============================================================================
# I×t (KEITHLEY) — reaproveita addon_it_transiente: _estimar_curva_drift, _calcular_ciclos, _calcular_covs_bloco, _UNIDADES_IT
# ==============================================================================
IT_DRIFTS = (
    "Desativada (Sinal Original)",
    "Âncoras Pré-Pulso (Interpolação Linear)",
    "Regressão Linear nas Zonas de Purga",
    "Polinomial Grau 2 nas Zonas de Purga",
    "Reta Simples Início–Fim da Janela",
)
IT_CRITERIOS_TREC = ("90% de retorno à base pré-pulso (Padrão)", "90% da amplitude recuperada na purga")
IT_UNIDADES_I = {"A": 1.0, "µA": 1e-6, "mA": 1e-3, "nA": 1e-9}
IT_UNIDADES_T = {"s": 1.0, "min": 60.0, "h": 3600.0}
IT_MODOS_CICLOS = ("lista", "periodico", "sem_faixas")
IT_PARAMETROS = {
    "unid_i_bruta": "A",
    "unid_tempo_entrada": "s",
    "unid_tempo_plot": "min",
    "modo_drift": IT_DRIFTS[0],
    "criterio_trec": IT_CRITERIOS_TREC[0],
    "zerar_t0": True,
    "descartar_ultimo": True,
    "modo_ciclos": "lista",
    "janelas": "2-3, 5-6, 8-9, 11-12, 14-15",
    "periodico_t_ini": 2.0,
    "periodico_dur_gas": 1.0,
    "periodico_dur_purga": 2.0,
    "periodico_n_ciclos": 5,
    "janela_tempo": None,
}


def _it_parsear(conteudo: bytes, nome: str, opcoes: OpcoesParser, params: Dict[str, Any]) -> Any:
    return extrair_keithley_it(conteudo, opcoes=opcoes)


def _it_janelas(params: Dict[str, Any]) -> List[Tuple[float, float]]:
    """ESPELHA addon_02: lista manual 'ini-fim, ini-fim' ou periódico automático."""
    modo = str(params["modo_ciclos"])
    janelas: List[Tuple[float, float]] = []
    if modo == "lista":
        for bloco in str(params["janelas"]).split(","):
            if "-" in bloco:
                partes = bloco.strip().split("-")
                if len(partes) == 2:
                    try:
                        ini, fim = float(partes[0]), float(partes[1])
                        if fim > ini:
                            janelas.append((ini, fim))
                    except ValueError:
                        pass
    elif modo == "periodico":
        t0, gas, purga = float(params["periodico_t_ini"]), float(params["periodico_dur_gas"]), float(params["periodico_dur_purga"])
        for k in range(int(params["periodico_n_ciclos"])):
            ini = t0 + k * (gas + purga)
            janelas.append((ini, ini + gas))
    return janelas


def _it_calcular_arquivo(arq: ArquivoParseado, params: Dict[str, Any]) -> List[SubResultado]:
    estimar_drift = _simbolo_addon(ADDON_IT, "_estimar_curva_drift")
    calcular_ciclos = _simbolo_addon(ADDON_IT, "_calcular_ciclos")
    calcular_covs = getattr(_modulo_addon(ADDON_IT), "_calcular_covs_bloco", None)
    unidades = dict(_simbolo_addon(ADDON_IT, "_UNIDADES_IT"))

    df_it, _meta, info_escala = arq.dados
    unid_i, unid_t_in, unid_t_plot = str(params["unid_i_bruta"]), str(params["unid_tempo_entrada"]), str(params["unid_tempo_plot"])
    if unid_i not in IT_UNIDADES_I or unid_t_in not in IT_UNIDADES_T or unid_t_plot not in IT_UNIDADES_T:
        raise ValueError("Unidade de corrente ou de tempo inválida nos parâmetros de I×t.")

    # ESPELHA addon_02 §1: tempo em segundos, descarte do último ponto, t0 = 0, unidade do eixo X
    t_sec = df_it["Time_raw"].values.astype(float) * IT_UNIDADES_T[unid_t_in]
    i_bruta = df_it["Current_raw"].values.astype(float)
    if bool(params["descartar_ultimo"]) and len(t_sec) > 3:
        t_sec, i_bruta = t_sec[:-1], i_bruta[:-1]
    if bool(params["zerar_t0"]) and len(t_sec) > 0:
        t_sec = t_sec - t_sec[0]
    fator_plot_para_seg = IT_UNIDADES_T[unid_t_plot]
    t_plot_full = t_sec / fator_plot_para_seg
    limite_padrao_x = {"min": 17.0, "h": 17.0 / 60.0, "s": 17.0 * 60.0}[unid_t_plot]
    if float(np.max(t_plot_full)) <= float(np.min(t_plot_full)):
        raise ValueError("O vetor de tempo possui valores constantes.")
    t_min_abs, t_max_abs = float(np.min(t_plot_full)), float(np.max(t_plot_full))
    t_max_padrao = min(t_max_abs, limite_padrao_x) if t_max_abs > t_min_abs else t_max_abs
    janela = params.get("janela_tempo")
    t_min_corte, t_max_corte = (float(janela[0]), float(janela[1])) if janela else (t_min_abs, t_max_padrao)
    mask_t = (t_plot_full >= t_min_corte) & (t_plot_full <= t_max_corte)
    t_plot = t_plot_full[mask_t]
    if len(t_plot) < 3:
        raise ValueError("A janela temporal selecionada tem menos de 3 pontos.")

    # ESPELHA addon_02 §2-3: corrente em A (SI), janelas de gás, correção de deriva, I₀
    i_amp_orig = i_bruta[mask_t] * IT_UNIDADES_I[unid_i]
    janelas_validas = sorted(
        [(a, b) for (a, b) in _it_janelas(params) if b > t_min_corte and a < t_max_corte], key=lambda par: par[0]
    )
    modo_drift = str(params["modo_drift"])
    curva_base = estimar_drift(t_plot, i_amp_orig, janelas_validas, modo_drift)
    i_amp_si = i_amp_orig - (curva_base - curva_base[0]) if curva_base is not None else i_amp_orig.copy()
    if janelas_validas and np.any(t_plot <= janelas_validas[0][0]):
        pts_pre0 = i_amp_si[t_plot <= janelas_validas[0][0]]
        i0_base = float(np.median(pts_pre0[-min(len(pts_pre0), 10):]))
    else:
        i0_base = float(np.median(i_amp_si[: max(3, min(15, len(i_amp_si)))]))
    if abs(i0_base) < 1e-18:
        i0_base = 1e-12

    # ESPELHA addon_02 §4: o registro usa a análise SEM o 1º ciclo quando há >= 2 ciclos
    y_it = i_amp_si * 1e6  # só o eixo plotado; as métricas não dependem dele
    criterio = str(params["criterio_trec"])
    sigla = unid_t_plot
    metricas_todos, pt90, ptrec = calcular_ciclos(t_plot, i_amp_si, y_it, janelas_validas, t_max_corte, sigla, fator_plot_para_seg, criterio)
    janelas_sem_1o = janelas_validas[1:] if len(janelas_validas) > 1 else []
    metricas_sem_1o, _, _ = calcular_ciclos(t_plot, i_amp_si, y_it, janelas_sem_1o, t_max_corte, sigla, fator_plot_para_seg, criterio)

    usar_sem_1o = len(metricas_sem_1o) >= 1
    metricas_reg = metricas_sem_1o if usar_sem_1o else metricas_todos
    janelas_reg = janelas_sem_1o if usar_sem_1o else janelas_validas

    if not metricas_reg:
        raise ValueError("Nenhum ciclo de exposição dentro da janela analisada: revise as janelas de gás.")

    df_ciclos = pd.DataFrame(metricas_reg)

    def _media(coluna: str) -> float:
        if coluna not in df_ciclos.columns:
            return float("nan")
        serie = df_ciclos[coluna].dropna()
        return float(serie.mean()) if len(serie) else float("nan")

    metricas: Dict[str, Any] = {
        "sensibilidade": _media("Sensib. ΔI/I₀ (%)"),
        "t90": _media("t90 (s)"),
        "t_rec90": _media("t_rec90 (s)"),
        "recuperacao": _media("Recuperação (%)"),
        "n_ciclos": int(len(df_ciclos)),
        "I0": float(i0_base),
    }

    if callable(calcular_covs):
        _, covs_chave = calcular_covs(metricas_reg, t_plot, i_amp_si, janelas_reg, t_max_corte)
        for chave_cov, val_cov in covs_chave.items():
            metricas[chave_cov] = float(val_cov) if np.isfinite(val_cov) else float("nan")

    avisos: List[str] = []
    if info_escala is not None and unid_i != str(info_escala["unidade_sugerida"]).split(" ")[0]:
        avisos.append(
            f"{arq.nome}: unidade de corrente escolhida ({unid_i}) difere da sugerida pelo arquivo "
            f"({str(info_escala['unidade_sugerida']).split(' ')[0]})."
        )
    meta = {
        "arquivo": arq.nome,
        "unidade_corrente_bruta": unid_i,
        "correcao_drift": modo_drift,
        "criterio_trec": criterio,
        "janela_tempo": [float(t_min_corte), float(t_max_corte)],
        "unidade_tempo": sigla,
        "n_janelas_gas": int(len(janelas_validas)),
        "excluiu_primeiro_ciclo": len(janelas_validas) > 1,
    }
    dados = {
        "t": t_plot,
        "i": i_amp_si,
        "janelas": janelas_validas,
        "sigla_t": sigla,
        "t_min": t_min_corte,
        "t_max": t_max_corte,
        "pt90": pt90,
        "ptrec": ptrec,
    }
    return [SubResultado(metricas=metricas, unidades=unidades, meta=meta, dados=dados, avisos=avisos)]


def _it_calcular(grupo: List[ArquivoParseado], params: Dict[str, Any]) -> List[SubResultado]:
    return _por_arquivo_e_media(grupo, lambda a: _it_calcular_arquivo(a, params))


def _it_lbl_x(sigla_t: str) -> str:
    if sigla_t == "min":
        return "Tempo em minutos"
    if sigla_t == "h":
        return "Tempo (h)"
    return "Tempo (s)"


def _it_figura(sub: SubResultado, id_saida: str, cfg_plot: dict) -> Any:
    d = sub.dados
    sigla = d["sigla_t"]
    fig, ax = nova_figura_origin(cfg_plot, _it_lbl_x(sigla), "Corrente, I (µA)", labelpad=7)
    y_ua = d["i"] * 1e6
    ax.plot(d["t"], y_ua, "-", color="#000000", linewidth=1.4, label="I × t", zorder=3)
    if d["pt90"]:
        ax.plot([p[0] for p in d["pt90"]], [p[1] for p in d["pt90"]], "o", color="#D35400", markersize=5.5, label="Ponto t$_{90}$", zorder=5)
    y_span = max(1e-12, float(np.max(y_ua) - np.min(y_ua)))
    y_inf = float(np.min(y_ua)) - 0.10 * y_span
    y_sup = float(np.max(y_ua)) + 0.16 * y_span
    ax.set_ylim(y_inf, y_sup)
    t_min_c = float(d.get("t_min", np.min(d["t"])))
    t_max_c = float(d.get("t_max", np.max(d["t"])))
    ax.set_xlim(t_min_c, t_max_c)
    for (ini, fim) in d["janelas"]:
        if fim > t_min_c and ini < t_max_c:
            ax.axvspan(max(t_min_c, ini), min(t_max_c, fim), color="#8CA2FF", alpha=0.55, lw=0, zorder=1)
    legenda_origin(ax, cfg_plot, loc="lower left")
    fig.tight_layout()
    return fig


def _it_figura_grupo(
    series: Sequence[Tuple[str, SubResultado]],
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Any:
    """Plota várias séries I×t no mesmo gráfico seguindo o padrão Origin do add-on 02."""
    prim = series[0][1].dados
    sigla = prim["sigla_t"]
    fig, ax = nova_figura_origin(cfg_plot, _it_lbl_x(sigla), "Corrente, I (µA)", labelpad=7)

    todos_y = []
    t_mins = []
    t_maxs = []
    lw, _ms = estilo_serie_cfg(cfg_plot)
    for idx, (amostra, sub) in enumerate(series):
        d = sub.dados
        y_ua = d["i"] * 1e6
        todos_y.append(y_ua)
        t_mins.append(float(d.get("t_min", np.min(d["t"]))))
        t_maxs.append(float(d.get("t_max", np.max(d["t"]))))
        ax.plot(
            d["t"],
            y_ua,
            "-",
            color=_cor(idx, cfg_plot),
            linewidth=max(1.0, lw * 0.95),
            label=_rotulo_serie(amostra, sub, idx, rotulos_custom),
            zorder=3,
        )

    y_concat = np.concatenate(todos_y)
    y_span = max(1e-12, float(np.max(y_concat) - np.min(y_concat)))
    y_inf = float(np.min(y_concat)) - 0.10 * y_span
    y_sup = float(np.max(y_concat)) + 0.16 * y_span
    t_lim_min = min(t_mins)
    t_lim_max = max(t_maxs)
    ax.set_ylim(y_inf, y_sup)
    ax.set_xlim(t_lim_min, t_lim_max)

    janelas = prim.get("janelas", [])
    for (ini, fim) in janelas:
        if fim > t_lim_min and ini < t_lim_max:
            ax.axvspan(max(t_lim_min, ini), min(t_lim_max, fim), color="#8CA2FF", alpha=0.55, lw=0, zorder=1)

    if janelas:
        y_topo_txt = y_inf + 0.94 * (y_sup - y_inf)
        bordas_purga = [t_lim_min]
        for j_ini, j_fim in janelas:
            bordas_purga.append(j_ini)
            bordas_purga.append(j_fim)
        bordas_purga.append(t_lim_max)
        for k_b in range(0, len(bordas_purga) - 1, 2):
            p_a = max(t_lim_min, bordas_purga[k_b])
            p_b = min(t_lim_max, bordas_purga[k_b + 1])
            if (p_b - p_a) > 0.03 * (t_lim_max - t_lim_min):
                ax.text(
                    (p_a + p_b) / 2.0,
                    y_topo_txt,
                    "N$_2$",
                    ha="center",
                    va="center",
                    fontsize=max(7, int(cfg_plot.get("font_ticks", 11)) - 1),
                )

    _aplicar_titulo_se_houver(ax, titulo_custom, cfg_plot)
    legenda_origin(ax, cfg_plot, loc="lower left")
    fig.tight_layout()
    return fig


# ==============================================================================
# EIS (SOLARTRON) — métricas espelham addon_eis_solartron (4 estatísticas diretas das colunas)
# ==============================================================================
EIS_PARAMETROS = {"inverter_sinal_zim": None, "faixa_log_f": None}


def _eis_parsear(conteudo: bytes, nome: str, opcoes: OpcoesParser, params: Dict[str, Any]) -> Any:
    return extrair_solartron_eis(conteudo, opcoes=opcoes, inverter_sinal_zim=params.get("inverter_sinal_zim"))


def _eis_janela(df: pd.DataFrame, faixa_log: Optional[Any]) -> pd.DataFrame:
    """ESPELHA addon_03/addon_04: janela log10(f) opcional; padrão = espectro inteiro."""
    if not faixa_log:
        return df
    lf = np.log10(df["Freq"])
    return df[(lf >= float(faixa_log[0]) - 1e-6) & (lf <= float(faixa_log[1]) + 1e-6)].reset_index(drop=True)


def _eis_calcular_arquivo(arq: ArquivoParseado, params: Dict[str, Any]) -> List[SubResultado]:
    unidades = dict(_simbolo_addon(ADDON_EIS, "_UNIDADES_EIS"))
    df_c = _eis_janela(arq.dados[0], params.get("faixa_log_f"))
    if df_c.empty:
        raise ValueError("Nenhum ponto de impedância dentro da janela de frequência escolhida.")
    idx_pk = int(df_c["minus_Z_imag"].idxmax())  # ESPELHA addon_03: resumo espectral por curva
    metricas = {
        "Z_real_alta_freq": float(df_c["Z_real"].iloc[0]),
        "Z_real_max": float(df_c["Z_real"].max()),
        "minus_Z_imag_pico": float(df_c.loc[idx_pk, "minus_Z_imag"]),
        "f_pico": float(df_c.loc[idx_pk, "Freq"]),
    }
    meta = {
        "arquivo": arq.nome,
        "f_min_Hz": float(df_c["Freq"].min()),
        "f_max_Hz": float(df_c["Freq"].max()),
        "n_pontos": int(len(df_c)),
    }
    return [SubResultado(metricas=metricas, unidades=unidades, meta=meta, dados={"df": df_c})]


def _eis_calcular(grupo: List[ArquivoParseado], params: Dict[str, Any]) -> List[SubResultado]:
    return _por_arquivo_e_media(grupo, lambda a: _eis_calcular_arquivo(a, params))


def _eis_figura(sub: SubResultado, id_saida: str, cfg_plot: dict) -> Any:
    df = sub.dados["df"]
    if id_saida == "nyquist":
        fig, ax = nova_figura_origin(cfg_plot, "Z' (Ω)", "-Z'' (Ω)", labelpad=7)
        ax.plot(df["Z_real"], df["minus_Z_imag"], "o-", color="#1F618D", markersize=4, linewidth=1.2, label="Dados")
        ax.set_aspect("equal", adjustable="datalim")
        legenda_origin(ax, cfg_plot, loc="best")
        fig.tight_layout()
        return fig
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.5)) * 1.2), dpi=150, sharex=True)
    ax1.plot(df["Freq"], df["Z_mod"], "o-", color="#1F618D", markersize=3.5, linewidth=1.2)
    ax2.plot(df["Freq"], -df["Phase_deg"], "s-", color="#E60000", markersize=3.5, linewidth=1.2)
    ax1.set_yscale("log")
    ax1.set_ylabel("|Z| (Ω)", fontsize=int(cfg_plot.get("font_labels", 12)))
    ax2.set_ylabel("-Fase (°)", fontsize=int(cfg_plot.get("font_labels", 12)))
    ax2.set_xlabel("Frequência (Hz)", fontsize=int(cfg_plot.get("font_labels", 12)))
    aplicar_estilo_origin(ax1, cfg_plot, log_y=True)
    aplicar_estilo_origin(ax2, cfg_plot)
    formatar_eixo_freq_bode(ax2, bool(cfg_plot.get("usar_virgula", True)))
    fig.tight_layout()
    return fig


def _eis_figura_grupo(
    series: Sequence[Tuple[str, SubResultado]],
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Any:
    """Plota várias curvas EIS (Nyquist ou Bode) no mesmo gráfico com legenda e estética Origin do add-on 03."""
    lw, ms = estilo_serie_cfg(cfg_plot)
    if id_saida == "nyquist":
        fig, ax = nova_figura_origin(cfg_plot, "Z' (Ω)", "-Z'' (Ω)", labelpad=7)
        for idx, (amostra, sub) in enumerate(series):
            df = sub.dados["df"]
            ax.plot(
                df["Z_real"],
                df["minus_Z_imag"],
                f"{_marcador(idx)}-",
                color=_cor(idx, cfg_plot),
                markersize=max(3.2, ms - 0.4),
                linewidth=max(1.0, lw * 0.9),
                label=_rotulo_serie(amostra, sub, idx, rotulos_custom),
                zorder=3,
            )
        ax.set_aspect("equal", adjustable="datalim")
        _aplicar_titulo_se_houver(ax, titulo_custom, cfg_plot)
        legenda_origin(ax, cfg_plot, loc="best")
        fig.tight_layout()
        return fig

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.5)) * 1.2),
        dpi=150,
        sharex=True,
    )
    for idx, (amostra, sub) in enumerate(series):
        df = sub.dados["df"]
        cor = _cor(idx, cfg_plot)
        mk = _marcador(idx)
        rot = _rotulo_serie(amostra, sub, idx, rotulos_custom)
        ax1.plot(df["Freq"], df["Z_mod"], f"{mk}-", color=cor, markersize=max(3.0, ms - 0.8), linewidth=max(1.0, lw * 0.85), label=rot)
        ax2.plot(df["Freq"], -df["Phase_deg"], f"{mk}-", color=cor, markersize=max(3.0, ms - 0.8), linewidth=max(1.0, lw * 0.85), label=rot)
    ax1.set_yscale("log")
    ax1.set_ylabel("|Z| (Ω)", fontsize=int(cfg_plot.get("font_labels", 12)))
    ax2.set_ylabel("-Fase (°)", fontsize=int(cfg_plot.get("font_labels", 12)))
    ax2.set_xlabel("Frequência (Hz)", fontsize=int(cfg_plot.get("font_labels", 12)))
    aplicar_estilo_origin(ax1, cfg_plot, log_y=True)
    aplicar_estilo_origin(ax2, cfg_plot)
    formatar_eixo_freq_bode(ax2, bool(cfg_plot.get("usar_virgula", True)))
    _aplicar_titulo_se_houver(ax1, titulo_custom, cfg_plot)
    legenda_origin(ax1, cfg_plot, loc="best")
    fig.tight_layout()
    return fig


# ==============================================================================
# ZVIEW — reaproveita addon_zview_preditor: executar_predicao_cnls_cached (com cache), ResultadoCircuito,
#         _registrar_resultado_zview (via coletor de captura) e desenhar_esquema_zview
# ==============================================================================
ZV_PESOS = ("Modulus (Padrão ZView)", "Proporcional à Escala Máxima")
ZV_INDUTORES = (
    "Automático (Se Z'' > 0 em alta f)",
    "Forçar inclusão de L1 em série",
    "Sem indutor L1 (Apenas R/C/CPE/W)",
)
ZV_PARAMETROS = {"faixa_log_f": None, "modo_peso": ZV_PESOS[0], "modo_indutor": ZV_INDUTORES[0]}


class _CapturaColetor:
    """Imita o ColetorResultados do add-on só para capturar o que _registrar_resultado_zview() produz."""

    def __init__(self) -> None:
        self.itens: List[Tuple[str, Dict[str, Any], Dict[str, str], Dict[str, Any]]] = []

    def adicionar(self, amostra: str, metricas: Dict[str, Any], *, unidades: Optional[Dict[str, str]] = None,
                  meta: Optional[Dict[str, Any]] = None, desambiguar: Optional[str] = None) -> None:
        self.itens.append((amostra, dict(metricas), dict(unidades or {}), dict(meta or {})))


def _zv_calcular_arquivo(arq: ArquivoParseado, params: Dict[str, Any]) -> List[SubResultado]:
    if not bool(getattr(_modulo_addon(ADDON_ZVIEW), "SCIPY_AVAILABLE", True)):
        raise RuntimeError("A biblioteca scipy não está instalada (pip install scipy): ZView indisponível.")
    executar = _simbolo_addon(ADDON_ZVIEW, "executar_predicao_cnls_cached")
    classe = _simbolo_addon(ADDON_ZVIEW, "ResultadoCircuito")
    registrar_zv = _simbolo_addon(ADDON_ZVIEW, "_registrar_resultado_zview")

    df_alvo = arq.dados[0]
    faixa = params.get("faixa_log_f")
    if faixa:
        faixa_log = (float(faixa[0]), float(faixa[1]))
    else:  # ESPELHA addon_04: janela padrão = limites do espectro arredondados em décimos de década
        faixa_log = (
            float(np.floor(np.log10(df_alvo["Freq"].min()) * 10.0) / 10.0),
            float(np.ceil(np.log10(df_alvo["Freq"].max()) * 10.0) / 10.0),
        )
    df_fit = _eis_janela(df_alvo, faixa_log)
    if len(df_fit) < 8:
        raise ValueError("A janela de frequência tem menos de 8 pontos experimentais.")

    ranking_raw, diag_info = executar(
        tuple(float(x) for x in df_fit["Freq"].values),
        tuple(float(x) for x in df_fit["Z_real"].values),
        tuple(float(x) for x in df_fit["Z_imag"].values),
        modo_peso=str(params["modo_peso"]),
        modo_indutor=str(params["modo_indutor"]),
    )
    ranking = [classe(**d) for d in ranking_raw]
    if not ranking:
        raise ValueError("Não foi possível convergir nenhum modelo sobre os dados fornecidos.")

    captura = _CapturaColetor()
    registrar_zv(
        captura, "", ranking, diag_info,
        {"arquivo": arq.nome, "janela_log_f": [faixa_log[0], faixa_log[1]], "n_pontos": int(len(df_fit)),
         "ponderacao": str(params["modo_peso"]), "indutor": str(params["modo_indutor"])},
    )
    _, metricas, unidades, meta = captura.itens[0]
    return [SubResultado(metricas=metricas, unidades=unidades, meta=meta, dados={"df": df_fit, "melhor": ranking[0]})]


def _zv_calcular(grupo: List[ArquivoParseado], params: Dict[str, Any]) -> List[SubResultado]:
    return _zv_calcular_arquivo(grupo[0], params)


def _zv_figura(sub: SubResultado, id_saida: str, cfg_plot: dict) -> Any:
    melhor = sub.dados["melhor"]
    if id_saida == "esquema":
        return _simbolo_addon(ADDON_ZVIEW, "desenhar_esquema_zview")(melhor, bool(cfg_plot.get("usar_virgula", True)))
    df = sub.dados["df"]
    fig, ax = nova_figura_origin(cfg_plot, "Z' (Ω)", "-Z'' (Ω)", labelpad=7)
    ax.plot(df["Z_real"], df["minus_Z_imag"], "o", color="#000000", markersize=4, label="Dados")
    ax.plot(melhor.z_calc_real, -melhor.z_calc_imag, "-", color="#E60000", linewidth=1.6, label=f"Modelo: {melhor.codigo_zview}")
    ax.set_aspect("equal", adjustable="datalim")
    legenda_origin(ax, cfg_plot, loc="best")
    fig.tight_layout()
    return fig


def _zv_figura_grupo(
    series: Sequence[Tuple[str, SubResultado]],
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Any:
    if id_saida == "esquema":
        return _zv_figura(series[0][1], id_saida, cfg_plot)
    lw, ms = estilo_serie_cfg(cfg_plot)
    fig, ax = nova_figura_origin(cfg_plot, "Z' (Ω)", "-Z'' (Ω)", labelpad=7)
    for idx, (amostra, sub) in enumerate(series):
        df = sub.dados["df"]
        melhor = sub.dados["melhor"]
        cor = _cor(idx, cfg_plot)
        mk = _marcador(idx)
        rot = _rotulo_serie(amostra, sub, idx, rotulos_custom)
        ax.plot(df["Z_real"], df["minus_Z_imag"], mk, color=cor, markersize=max(3.2, ms - 0.4), label=f"{rot} ({melhor.codigo_zview})", zorder=3)
        ax.plot(melhor.z_calc_real, -melhor.z_calc_imag, "-", color=cor, linewidth=max(1.1, lw), zorder=4)
    ax.set_aspect("equal", adjustable="datalim")
    _aplicar_titulo_se_houver(ax, titulo_custom, cfg_plot)
    legenda_origin(ax, cfg_plot, loc="best")
    fig.tight_layout()
    return fig


# ==============================================================================
# UV-VIS (CARY) — reaproveita addon_uvvis: _calcular_w_spano_mev, _encontrar_janela_linear_tauc, _UNIDADES_UVVIS
# ==============================================================================
UV_TRANSICOES = {
    "direta_permitida": 2.0,
    "indireta_permitida": 0.5,
    "direta_proibida": 2.0 / 3.0,
    "onset_linear": 1.0,
}
# Rótulos gravados no meta do registro: os MESMOS textos que o add-on UV-Vis grava (o relatório mostra ambos iguais).
UV_ROTULO_TRANSICAO = {
    "direta_permitida": "Direta Permitida — (αhν)² [Padrão P3HT/P3DT]",
    "indireta_permitida": "Indireta Permitida — (αhν)¹/²",
    "direta_proibida": "Direta Proibida — (αhν)²/³",
    "onset_linear": "Onset Linear Direto — Absorbância (γ = 1)",
}
UV_ROTULO_AJUSTE = {"automatico": "Automático (Máxima Inflexão na Borda)", "manual": "Janela Manual de Energia [E₁, E₂]"}
UV_ROTULO_BASE = {"classico": "Interseção com eixo Y = 0 (Tauc Clássico)", "makula": "Interseção com Reta de Base Sub-gap (Makuła)"}
UV_PARAMETROS = {
    "wl_min": 350.0, "wl_max": 900.0, "subtrair_offset": False,
    "wl_00": 605.0, "wl_01": 555.0, "leitura_a0": "exato", "ep_ev": 0.180,
    "transicao": "direta_permitida", "modo_ajuste": "automatico", "modo_base": "classico", "espessura_nm": None,
}


def _uv_parsear(conteudo: bytes, nome: str, opcoes: OpcoesParser, params: Dict[str, Any]) -> Any:
    return extrair_cary_uvvis(conteudo, nome_arquivo=nome, opcoes=opcoes)


def _uv_para_tauc(wl: np.ndarray, absorb: np.ndarray, gamma: float, espessura_nm: Optional[float]) -> Tuple[np.ndarray, np.ndarray]:
    """ESPELHA addon_05._converter_para_tauc."""
    e_arr = HC_EV_NM / wl
    ordem = np.argsort(e_arr)
    e_ord, a_ord = e_arr[ordem], np.maximum(0.0, absorb[ordem])
    if espessura_nm is not None and espessura_nm > 0:
        alpha = (2.302585093 * a_ord) / (espessura_nm * 1e-7)
        base = alpha if gamma == 1.0 else (alpha * e_ord)
    else:
        base = a_ord if gamma == 1.0 else (a_ord * e_ord)
    return e_ord, np.power(base, gamma)


def _uv_eg(e_arr: np.ndarray, y_arr: np.ndarray, params: Dict[str, Any]) -> Dict[str, float]:
    """
    ESPELHA addon_05 (janelas padrão do Tauc + _ajustar_eg_amostra) para UM espectro, derivando as janelas
    padrão da faixa de energia do PRÓPRIO espectro (cada espectro é o seu "alvo"). Na aba UV-Vis as janelas
    padrão vêm do espectro-alvo escolhido e os demais herdam essas janelas; por isso o Eg dos espectros não-alvo
    pode diferir na 4ª casa decimal. Com o espectro como alvo na aba, os valores são idênticos (teste de paridade).
    """
    achar_janela = _simbolo_addon(ADDON_UVVIS, "_encontrar_janela_linear_tauc")
    e_min_disp, e_max_disp = float(np.round(np.min(e_arr), 2)), float(np.round(np.max(e_arr), 2))
    v_min, v_max = max(e_min_disp, 1.45), min(e_max_disp, 3.20)
    if v_max <= v_min:
        v_min, v_max = e_min_disp, e_max_disp
    e_plot_min, e_plot_max = round(v_min, 2), round(v_max, 2)

    if params["modo_ajuste"] == "automatico":
        eb_min, eb_max = max(e_plot_min, 1.75), min(e_plot_max, 2.25)
        if eb_max <= eb_min + 0.08:
            eb_min, eb_max = e_plot_min, e_plot_max
        ef1, ef2 = achar_janela(e_arr, y_arr, round(eb_min, 2), round(eb_max, 2))
    else:
        em1, em2 = max(e_plot_min, 1.92), min(e_plot_max, 2.06)
        if em2 <= em1 + 0.02:
            em1, em2 = e_plot_min + 0.3 * (e_plot_max - e_plot_min), e_plot_min + 0.5 * (e_plot_max - e_plot_min)
        ef1, ef2 = round(em1, 3), round(em2, 3)

    makula = params["modo_base"] == "makula"
    if makula:
        b1 = max(e_plot_min, min(ef1 - 0.28, e_plot_max - 0.15))
        b2 = max(b1 + 0.05, ef1 - 0.05)
        e_base_1, e_base_2 = round(b1, 2), round(b2, 2)
    else:
        e_base_1 = e_base_2 = e_plot_min

    vazio = {"eg": np.nan, "r2": np.nan, "ef1": float(ef1), "ef2": float(ef2), "m": np.nan, "b": np.nan}
    m_seg = (e_arr >= ef1) & (e_arr <= ef2)
    if int(np.sum(m_seg)) < 2:
        return vazio
    es, ys = e_arr[m_seg], y_arr[m_seg]
    m_tan, b_tan = np.polyfit(es, ys, 1)
    y_hat = m_tan * es + b_tan
    ss_r, ss_t = float(np.sum((ys - y_hat) ** 2)), float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 1.0 - (ss_r / ss_t) if ss_t > 0 else 1.0
    if m_tan <= 0:
        return {**vazio, "r2": float(r2), "m": float(m_tan), "b": float(b_tan)}
    if makula:
        m_bs = (e_arr >= e_base_1) & (e_arr <= e_base_2)
        m0, b0 = np.polyfit(e_arr[m_bs], y_arr[m_bs], 1) if int(np.sum(m_bs)) >= 2 else (0.0, 0.0)
        eg = float((b0 - b_tan) / (m_tan - m0)) if abs(m_tan - m0) > 1e-12 else np.nan
    else:
        eg = float(-b_tan / m_tan)
    return {"eg": eg, "r2": float(r2), "ef1": float(ef1), "ef2": float(ef2), "m": float(m_tan), "b": float(b_tan)}


def _uv_calcular_arquivo(arq: ArquivoParseado, params: Dict[str, Any]) -> List[SubResultado]:
    calcular_w = _simbolo_addon(ADDON_UVVIS, "_calcular_w_spano_mev")
    unidades = dict(_simbolo_addon(ADDON_UVVIS, "_UNIDADES_UVVIS"))
    lista_esp = arq.dados[0]
    transicao = str(params["transicao"])
    if transicao not in UV_TRANSICOES:
        raise ValueError(f"Transição de Tauc desconhecida: '{transicao}'.")
    gamma = UV_TRANSICOES[transicao]
    esp_nm = float(params["espessura_nm"]) if params.get("espessura_nm") else None
    wl_min, wl_max = float(params["wl_min"]), float(params["wl_max"])
    wl_00, wl_01, ep = float(params["wl_00"]), float(params["wl_01"]), float(params["ep_ev"])

    subs: List[SubResultado] = []
    for esp in lista_esp:
        df_full = esp["df"].copy()
        y_full = df_full["abs"].values.astype(float)
        wl_full = df_full["wl"].values.astype(float)
        if bool(params["subtrair_offset"]):  # ESPELHA addon_05: zerar espalhamento em λ longo
            mask_tail = (wl_full >= 780.0) & (wl_full <= 880.0)
            offset = float(np.median(y_full[mask_tail])) if np.any(mask_tail) else float(np.min(y_full[-max(3, len(y_full) // 20):]))
            y_full = y_full - offset
        df_full["abs_corr"] = y_full
        df_win = df_full[(df_full["wl"] >= wl_min) & (df_full["wl"] <= wl_max)].sort_values("wl").reset_index(drop=True)
        if df_win.empty:
            continue
        x_w, y_real = df_win["wl"].values, df_win["abs_corr"].values.copy()

        l_max = float(x_w[int(np.argmax(y_real))])  # ESPELHA addon_05: λ_máx, A0-0, A0-1, razão e W de Spano
        e_pico = HC_EV_NM / l_max if l_max > 0 else np.nan
        if params["leitura_a0"] == "maximo_local":
            m00, m01 = (x_w >= wl_00 - 6.0) & (x_w <= wl_00 + 6.0), (x_w >= wl_01 - 6.0) & (x_w <= wl_01 + 6.0)
            a_00 = float(np.max(y_real[m00])) if np.any(m00) else float(np.interp(wl_00, x_w, y_real))
            a_01 = float(np.max(y_real[m01])) if np.any(m01) else float(np.interp(wl_01, x_w, y_real))
        else:
            a_00, a_01 = float(np.interp(wl_00, x_w, y_real)), float(np.interp(wl_01, x_w, y_real))
        razao = (a_00 / a_01) if a_01 > 1e-9 else np.nan
        w_mev, regime = calcular_w(razao, ep_ev=ep)

        e_tauc, y_tauc = _uv_para_tauc(x_w, y_real, gamma, esp_nm)
        res_eg = _uv_eg(e_tauc, y_tauc, params)
        eg_ok = bool(np.isfinite(res_eg["eg"]) and res_eg["eg"] > 0)
        metricas = {
            "lambda_max": l_max, "E_max": e_pico, "A00": a_00, "A01": a_01, "razao_A00_A01": razao,
            "W_Spano": w_mev, "regime": regime,
            "Eg": res_eg["eg"] if eg_ok else float("nan"),
            "lambda_onset": HC_EV_NM / res_eg["eg"] if eg_ok else float("nan"),
            "R2_tauc": res_eg["r2"] if np.isfinite(res_eg["r2"]) else float("nan"),
        }
        meta = {
            "arquivo": esp["origem"],
            "janela_lambda_nm": [wl_min, wl_max],
            "posicao_A00_nm": wl_00, "posicao_A01_nm": wl_01, "Ep_eV": ep,
            "leitura_A0": "Máximo local (±6 nm) em torno de λ" if params["leitura_a0"] == "maximo_local" else "Valor exato nos λ informados",
            "zerar_espalhamento": bool(params["subtrair_offset"]),
            "normalizado": False,
            "transicao_tauc": UV_ROTULO_TRANSICAO[transicao],
            "ajuste_tauc": UV_ROTULO_AJUSTE.get(str(params["modo_ajuste"]), str(params["modo_ajuste"])),
            "extrapolacao_eg": UV_ROTULO_BASE.get(str(params["modo_base"]), str(params["modo_base"])),
            "espessura_nm": esp_nm,
        }
        sufixo = "" if len(lista_esp) == 1 else str(esp["nome"])
        subs.append(SubResultado(
            sufixo=sufixo, metricas=metricas, unidades=unidades, meta=meta,
            dados={"wl": x_w, "abs": y_real, "e_tauc": e_tauc, "y_tauc": y_tauc, "eg": res_eg, "wl_00": wl_00, "wl_01": wl_01, "nome": esp["nome"]},
        ))
    if not subs:
        raise ValueError("Nenhum dado numérico válido dentro da janela de comprimento de onda selecionada.")
    return subs


def _uv_calcular(grupo: List[ArquivoParseado], params: Dict[str, Any]) -> List[SubResultado]:
    return _por_arquivo_e_media(grupo, lambda a: _uv_calcular_arquivo(a, params))


def _uv_figura(sub: SubResultado, id_saida: str, cfg_plot: dict) -> Any:
    d = sub.dados
    if id_saida == "tauc":
        fig, ax = nova_figura_origin(cfg_plot, r"Energia do Fóton, $h\nu$ (eV)", "Tauc (u.a.)")
        ax.plot(d["e_tauc"], d["y_tauc"], "-", color="#1F618D", linewidth=1.8, label="Curva Tauc")
        eg = d["eg"]
        if np.isfinite(eg["eg"]):
            xs = np.array([eg["eg"], eg["ef2"]])
            ax.plot(xs, eg["m"] * xs + eg["b"], "--", color="#E60000", linewidth=1.5, label=f"Eg = {eg['eg']:.3f} eV")
        ax.set_xlim(max(float(np.min(d["e_tauc"])), 1.45), min(float(np.max(d["e_tauc"])), 3.2))
        legenda_origin(ax, cfg_plot, loc="upper left")
        fig.tight_layout()
        return fig
    fig, ax = nova_figura_origin(cfg_plot, "Comprimento de Onda, λ (nm)", "Absorbância (u.a.)")
    ax.plot(d["wl"], d["abs"], "-", color="#111111", linewidth=1.8, label=str(d["nome"]))
    ax.axvline(d["wl_00"], color="#E60000", linestyle=":", linewidth=1.0)
    ax.axvline(d["wl_01"], color="#1F618D", linestyle=":", linewidth=1.0)
    legenda_origin(ax, cfg_plot, loc="upper right")
    fig.tight_layout()
    return fig


def _uv_figura_grupo(
    series: Sequence[Tuple[str, SubResultado]],
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Any:
    lw, _ms = estilo_serie_cfg(cfg_plot)
    if id_saida == "tauc":
        fig, ax = nova_figura_origin(cfg_plot, r"Energia do Fóton, $h\nu$ (eV)", "Tauc (u.a.)")
        for idx, (amostra, sub) in enumerate(series):
            d = sub.dados
            ax.plot(
                d["e_tauc"],
                d["y_tauc"],
                "-",
                color=_cor(idx, cfg_plot),
                linewidth=max(1.2, lw * 1.1),
                label=_rotulo_serie(amostra, sub, idx, rotulos_custom),
            )
        ax.set_xlim(1.45, 3.2)
        _aplicar_titulo_se_houver(ax, titulo_custom, cfg_plot)
        legenda_origin(ax, cfg_plot, loc="upper left")
        fig.tight_layout()
        return fig
    fig, ax = nova_figura_origin(cfg_plot, "Comprimento de Onda, λ (nm)", "Absorbância (u.a.)")
    prim_d = series[0][1].dados
    for idx, (amostra, sub) in enumerate(series):
        d = sub.dados
        ax.plot(
            d["wl"],
            d["abs"],
            "-",
            color=_cor(idx, cfg_plot),
            linewidth=max(1.2, lw * 1.1),
            label=_rotulo_serie(amostra, sub, idx, rotulos_custom),
        )
    ax.axvline(prim_d["wl_00"], color="#E60000", linestyle=":", linewidth=1.0)
    ax.axvline(prim_d["wl_01"], color="#1F618D", linestyle=":", linewidth=1.0)
    _aplicar_titulo_se_houver(ax, titulo_custom, cfg_plot)
    legenda_origin(ax, cfg_plot, loc="upper right")
    fig.tight_layout()
    return fig


# ==============================================================================
# EIS QUANTITATIVO (EEC & KRAMERS-KRONIG) — núcleo em core/eis_core.py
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


def _eis_eec_parsear(conteudo: bytes, nome: str, opcoes: OpcoesParser, params: Dict[str, Any]) -> EspectroEIS:
    return ler_csv_eis(
        conteudo,
        nome_arquivo=nome,
        opcoes=opcoes,
        inverter_sinal_zim=params.get("inverter_sinal_zim"),
    )


def _eis_eec_calcular(grupo: List[ArquivoParseado], params: Dict[str, Any]) -> List[SubResultado]:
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
        except Exception as exc:  # noqa: BLE001 - isolamento por arquivo dentro do grupo
            erros_arq.append(f"{arq.nome}: {type(exc).__name__}: {exc}")

    if not analises_ok:
        raise ValueError(" | ".join(erros_arq) or "Nenhum espectro EIS pôde ser analisado.")

    conds = [a.espectro.metadados.condicao.strip() or "Padrão" for a in analises_ok]
    vistos_cond: Dict[str, int] = {}
    subs: List[SubResultado] = []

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


def _eis_eec_figura(sub: SubResultado, id_saida: str, cfg_plot: dict) -> Any:
    an: AnaliseEspectroEIS = sub.dados["analise"]
    aspecto_1_1 = bool(sub.dados.get("aspecto_1_1", True))
    if id_saida == "nyquist_eec":
        analises_amostra = sub.dados.get("analises_amostra") or [an]
        am = analises_amostra[0].espectro.metadados.amostra
        return plotar_nyquist_por_amostra(am, analises_amostra, cfg_plot, aspecto_1_1=aspecto_1_1)
    if id_saida == "bode_eec":
        return plotar_bode_comparativo([an], cfg_plot)
    return plotar_residuos_kk_ajuste(an, cfg_plot, modo="ambos" if an.ajuste is not None else "kk")


def _eis_eec_preparar_exibicao(
    amostra: str,
    subs: List[SubResultado],
    ids_saida: Sequence[str],
) -> List[Tuple[SubResultado, List[str]]]:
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


def _eis_eec_exportar_zip(
    pacote: Any,
    itens_subs: Sequence[Tuple[str, List[SubResultado]]],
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


def _eis_eec_figura_grupo(
    series: Sequence[Tuple[str, SubResultado]],
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Any:
    analises_grupo: List[AnaliseEspectroEIS] = []
    for idx, (amostra, sub) in enumerate(series):
        an: AnaliseEspectroEIS = sub.dados["analise"]
        rot = _rotulo_serie(amostra, sub, idx, rotulos_custom)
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
            return plotar_nyquist_por_amostra(
                am_unica,
                analises_grupo,
                cfg_plot,
                aspecto_1_1=aspecto_1_1,
                titulo=titulo_custom,
            )
        clones_rot = [
            _clonar_analise_com_rotulo(
                a,
                "Comparativo",
                f"{a.espectro.metadados.amostra} — {a.espectro.metadados.condicao}",
            )
            for a in analises_grupo
        ]
        return plotar_nyquist_por_amostra(
            "Comparativo",
            clones_rot,
            cfg_plot,
            aspecto_1_1=aspecto_1_1,
            titulo=titulo_custom or "Nyquist — Grupo",
        )
    if id_saida == "bode_eec":
        return plotar_bode_comparativo(analises_grupo, cfg_plot, titulo=titulo_custom)
    return plotar_residuos_kk_ajuste(
        analises_grupo[0],
        cfg_plot,
        modo="ambos" if analises_grupo[0].ajuste is not None else "kk",
        titulo=titulo_custom,
    )


# ==============================================================================
# REGISTRO DAS TÉCNICAS DISPONÍVEIS NO LOTE
# ==============================================================================
FIGURAS_GRUPO_POR_TECNICA: Dict[str, Callable[..., Any]] = {
    "iv": _iv_figura_grupo,
    "it": _it_figura_grupo,
    "eis": _eis_figura_grupo,
    "eis_eec": _eis_eec_figura_grupo,
    "zview": _zv_figura_grupo,
    "uvvis": _uv_figura_grupo,
}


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
    """
    Gera uma figura conjunta a partir de várias séries `(amostra, subresultado)` da mesma técnica.
    Aceita `rotulos_custom` (mapa amostra -> legenda) e `titulo_custom` para o gráfico conjunto.
    """
    if not series:
        raise ValueError("Nenhuma série disponível para gerar o gráfico conjunto.")
    if tecnicas and tid in tecnicas and tecnicas[tid].gerar_figura_grupo is not None:
        return gerar_figura_grupo_tecnica(
            tecnicas[tid],
            series,
            id_saida,
            cfg_plot,
            rotulos_custom=rotulos_custom,
            titulo_custom=titulo_custom,
        )
    fn_grupo = FIGURAS_GRUPO_POR_TECNICA.get(tid)
    if fn_grupo is not None:
        return fn_grupo(
            series,
            id_saida,
            cfg_plot,
            rotulos_custom=rotulos_custom,
            titulo_custom=titulo_custom,
        )
    catalogo = tecnicas or construir_tecnicas()
    tec = catalogo[tid]
    return gerar_figura_grupo_tecnica(
        tec,
        series,
        id_saida,
        cfg_plot,
        rotulos_custom=rotulos_custom,
        titulo_custom=titulo_custom,
    )


def construir_tecnicas() -> Dict[str, TecnicaLote]:
    """Catálogo id -> TecnicaLote. Para suportar uma técnica nova, acrescente um adaptador aqui."""
    return {
        "iv": TecnicaLote(
            id="iv", rotulo="I×V (Keithley)", tecnica_resultados=registro_central.TEC_IV,
            extensoes=(".dat", ".txt", ".csv"), palavras_chave=("iv", "ixv", "keithley", "ohm"),
            saidas=(SaidaLote("curva_iv", "Curva I×V + ajuste linear"),), saidas_padrao=("curva_iv",),
            parametros_padrao=dict(IV_PARAMETROS), parsear=_iv_parsear, calcular=_iv_calcular, gerar_saida=_iv_figura,
            permite_replicas=True, descricao="Réplicas viram uma curva média (mesma lógica do add-on I×V).",
            gerar_figura_grupo=_iv_figura_grupo, ordem=10.0,
        ),
        "it": TecnicaLote(
            id="it", rotulo="I×t (Keithley)", tecnica_resultados=registro_central.TEC_IT,
            extensoes=(".dat", ".txt", ".csv"), palavras_chave=("it", "ixt", "sensor", "sensoriamento", "umidade"),
            saidas=(SaidaLote("curva_it", "Corrente × tempo com faixas de gás"),), saidas_padrao=("curva_it",),
            parametros_padrao=dict(IT_PARAMETROS), parsear=_it_parsear, calcular=_it_calcular, gerar_saida=_it_figura,
            permite_replicas=True, descricao="Métricas por ciclo + todos os CoVs (sem o 1º ciclo) como no add-on I×t; réplicas pela média.",
            gerar_figura_grupo=_it_figura_grupo, ordem=20.0,
        ),
        "eis": TecnicaLote(
            id="eis", rotulo="EIS (Solartron)", tecnica_resultados=registro_central.TEC_EIS,
            extensoes=(".z", ".dat", ".txt", ".csv"), palavras_chave=("eis", "solartron", "zplot", "impedancia", "nyquist"),
            saidas=(SaidaLote("nyquist", "Diagrama de Nyquist"), SaidaLote("bode", "Diagrama de Bode")), saidas_padrao=("nyquist",),
            parametros_padrao=dict(EIS_PARAMETROS), parsear=_eis_parsear, calcular=_eis_calcular, gerar_saida=_eis_figura,
            permite_replicas=True, descricao="Resumo espectral (Z' alta f, Z' máx., -Z'' pico, f_pico); réplicas pela média.",
            gerar_figura_grupo=_eis_figura_grupo, ordem=30.0,
        ),
        "eis_eec": TecnicaLote(
            id="eis_eec", rotulo="EIS Quantitativo (EEC & KK)", tecnica_resultados=registro_central.TEC_EIS_EEC,
            extensoes=(".csv", ".txt", ".dat", ".z"), palavras_chave=("eis_eec", "eec", "kk", "randles", "cpe"),
            saidas=(
                SaidaLote("nyquist_eec", "Nyquist por amostra (dados + ajuste EEC)"),
                SaidaLote("bode_eec", "Bode comparativo (|Z| e Fase vs. log f)"),
                SaidaLote("residuos_kk_fit", "Resíduos Kramers-Kronig e Ajuste"),
            ),
            saidas_padrao=("nyquist_eec", "bode_eec", "residuos_kk_fit"),
            parametros_padrao=dict(EIS_EEC_PARAMETROS), parsear=_eis_eec_parsear, calcular=_eis_eec_calcular, gerar_saida=_eis_eec_figura,
            permite_replicas=True,
            descricao="Validação Linear KK (Voigt) + ajuste EEC (Randles C/CPE ou 2 arcos); múltiplas condições na mesma amostra são mantidas separadas.",
            gerar_figura_grupo=_eis_eec_figura_grupo,
            preparar_subs_exibicao=_eis_eec_preparar_exibicao,
            exportar_zip_extra=_eis_eec_exportar_zip,
            substitui_zip_figuras_padrao=True,
            ordem=35.0,
        ),
        "zview": TecnicaLote(
            id="zview", rotulo="Circuito equivalente (ZView)", tecnica_resultados=registro_central.TEC_ZVIEW,
            extensoes=(".z", ".dat", ".txt", ".csv"), palavras_chave=("zview", "circuito", "cnls", "fit"),
            saidas=(SaidaLote("nyquist_ajuste", "Nyquist: dados × modelo recomendado"), SaidaLote("esquema", "Esquema do circuito")),
            saidas_padrao=("nyquist_ajuste",),
            parametros_padrao=dict(ZV_PARAMETROS), parsear=_eis_parsear, calcular=_zv_calcular, gerar_saida=_zv_figura,
            permite_replicas=False, descricao="Ajusta a biblioteca de circuitos e registra o modelo recomendado (1 arquivo por amostra).",
            gerar_figura_grupo=_zv_figura_grupo, ordem=40.0,
        ),
        "uvvis": TecnicaLote(
            id="uvvis", rotulo="UV-Vis (Cary)", tecnica_resultados=registro_central.TEC_UVVIS,
            extensoes=(".csv", ".txt", ".dat", ".dsp"), palavras_chave=("uv", "uvvis", "vis", "cary", "abs", "absorbancia"),
            saidas=(SaidaLote("espectro", "Espectro de absorção"), SaidaLote("tauc", "Tauc plot (Eg)")), saidas_padrao=("espectro",),
            parametros_padrao=dict(UV_PARAMETROS), parsear=_uv_parsear, calcular=_uv_calcular, gerar_saida=_uv_figura,
            permite_replicas=True,
            descricao="λ_max, A0-0/A0-1, W de Spano e Eg (Tauc). Arquivo multi-espectro gera '<amostra> · <espectro>'.",
            gerar_figura_grupo=_uv_figura_grupo, ordem=50.0,
        ),
    }
