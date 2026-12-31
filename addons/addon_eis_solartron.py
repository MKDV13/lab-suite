# -*- coding: utf-8 -*-
"""
addons/addon_eis_solartron.py
Módulo 3: Espectroscopia de Impedância Eletroquímica (EIS — Solartron Bode & Nyquist)
  - Integrado ao extrair_solartron_eis e ao painel retrátil render_painel_override_parser
  - Sobreposição de múltiplos espectros (ex.: Antes, Exposto à Umidade, Após Exposição)
  - Diagrama de Bode duplo (Z' cheio e -Z'' vazado ou |Z| e -Fase) e Nyquist customizável
  - Compartilhamento automático em st.session_state para pré-ajuste direto no Preditor ZView
"""

import hashlib
import re
from collections import Counter
from typing import Any, Dict, List, MutableMapping, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import streamlit as st

from core.addon_utils import dict_para_meta_leitura, meta_leitura_para_dict
from core.i18n import DEFAULT_LOCALE, t
from core.parsers import (
    OpcoesParser,
    ResultadoLeituraTabela,
    exibir_diagnostico_leitura,
    extrair_solartron_eis,
    render_painel_override_parser,
)
from core.plotting import (
    aplicar_estilo_origin,
    botao_download_csv,
    botao_download_figura,
    fmt_num,
    formatar_eixo_freq_bode,
)
from core import resultados as registro_central
from core.eis_share import (
    aplicar_sincronia_series_se_necessario,
    arquivos_efemeros_do_pacote,
    normalizar_item_compartilhado,
    publicar_espectros_eis_ui,
    render_seletor_vinculo_eis,
)
from core.presets_export import cor_da_paleta, estilo_serie_cfg
from core.ui import (
    legenda_origin,
    limpar_estado_controle_series,
    nova_figura_origin,
    render_controle_series,
    uploader_arquivos,
)
from core.upload_store import (
    obter_indice_opcao_sessao,
    salvar_param_sessao,
)

TITLE = "Gráficos EIS (Bode & Nyquist)"
ICON = "📈"
ORDER = 30
_ID_SHARE_EIS = "eis_solartron"


# ==============================================================================
# PUBLICAÇÃO DOS ESPECTROS PARA O ADD-ON 04 (sincronização compatível com @st.fragment)
# ==============================================================================
_CHAVE_MAPA_ABA3 = "eis_carregados_aba3"
_CHAVE_ASSINATURA_ABA3 = "eis_aba3_assinatura"
_CHAVE_VERSAO_ABA3 = "eis_aba3_versao"


def _digest_df(df: pd.DataFrame) -> str:
    """Impressão digital barata do conteúdo de um espectro (detecta troca de dados com mesmo nome/shape)."""
    try:
        bruto = pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()
        return hashlib.md5(bruto).hexdigest()
    except Exception:
        return f"shape={tuple(df.shape)}"


def _publicar_para_aba4(mapa_ref: Dict[str, pd.DataFrame]) -> None:
    """
    Publica em st.session_state o conjunto de espectros desta aba para o Preditor ZView (Add-on 04).

    Quando o conjunto publicado muda de fato (arquivo novo/removido, legenda renomeada,
    conteúdo diferente), atualiza os dados e a versão no `session_state`. Com a navegação
    *lazy* do `app.py` (e o botão de sincronização na Aba 4), a Aba 4 já lê os espectros
    atualizados ao ser aberta sem forçar `st.rerun(scope="app")`.
    """
    assin_nova = tuple((k, tuple(df.shape), _digest_df(df)) for k, df in mapa_ref.items())
    assin_ant = st.session_state.get(_CHAVE_ASSINATURA_ABA3)
    if assin_ant == assin_nova:
        return

    st.session_state[_CHAVE_MAPA_ABA3] = {k: df.copy() for k, df in mapa_ref.items()}
    st.session_state[_CHAVE_ASSINATURA_ABA3] = assin_nova
    st.session_state[_CHAVE_VERSAO_ABA3] = int(st.session_state.get(_CHAVE_VERSAO_ABA3, 0)) + 1


# ==============================================================================
# REGISTRO CENTRAL DE RESULTADOS (core/resultados.py)
# ==============================================================================
_ORIGEM_REGISTRO = "addon_eis_solartron"
_UNIDADES_EIS = {
    "Z_real_alta_freq": "Ω",
    "Z_real_max": "Ω",
    "minus_Z_imag_pico": "Ω",
    "f_pico": "Hz",
}


def _nome_amostra_registro(curva: Dict[str, Any], contagem_legendas: Counter) -> str:
    """Nome canônico da curva; se houver colisão, acrescenta o arquivo para não sobrescrever."""
    base = str(curva.get("nome_canonico") or curva["label"])
    if contagem_legendas[base] > 1:
        return f"{base} [{curva['filename']}]"
    return base


def _tr(chave: str, **kwargs: Any) -> str:
    idioma = st.session_state.get("idioma", DEFAULT_LOCALE)
    return t(f"addons.eis_solartron.{chave}", lang=idioma, **kwargs)


def _registrar_resultados_eis(lote: Dict[str, Tuple[Dict[str, float], Dict[str, Any]]]) -> int:
    """
    Publica no registro central as métricas espectrais (em Ω e Hz, sem a escala de exibição) de cada curva ativa
    e remove as curvas desta aba que deixaram de existir (arquivo removido, curva desativada, legenda renomeada).
    Nunca interrompe o add-on: qualquer falha vira um aviso discreto. Retorna quantas curvas foram registradas.
    """
    try:
        for amostra, (metricas, meta) in lote.items():
            registro_central.registrar(
                amostra,
                registro_central.TEC_EIS,
                metricas,
                unidades=_UNIDADES_EIS,
                meta=meta,
                origem=_ORIGEM_REGISTRO,
            )
        registro_central.sincronizar(registro_central.TEC_EIS, _ORIGEM_REGISTRO, list(lote.keys()))
        return len(lote)
    except Exception as exc:
        st.caption(_tr("erro_registro_central", erro=exc))
        return 0


# ==============================================================================
# INTEGRAÇÃO COM PROCESSAMENTO EM LOTE (CAMADA 1 PURA — SEM CHAMADAS st.*)
# ==============================================================================
EIS_PARAMETROS: Dict[str, Any] = {"inverter_sinal_zim": None, "faixa_log_f": None}


def _eis_lote_parsear(conteudo: bytes, nome: str, opcoes: OpcoesParser, params: Dict[str, Any]) -> Any:
    del nome
    return extrair_solartron_eis(conteudo, opcoes=opcoes, inverter_sinal_zim=params.get("inverter_sinal_zim"))


def _eis_lote_janela(df: pd.DataFrame, faixa_log: Optional[Any]) -> pd.DataFrame:
    if not faixa_log:
        return df
    lf = np.log10(df["Freq"])
    return df[(lf >= float(faixa_log[0]) - 1e-6) & (lf <= float(faixa_log[1]) + 1e-6)].reset_index(drop=True)


def _formatar_freq_pico_eis(f_pk: float) -> str:
    """Formata a frequência de pico protegendo não-finitos e sub-mHz."""
    try:
        fv = float(f_pk)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(fv):
        return "—"
    if abs(fv) < 0.01 or abs(fv) >= 1000.0:
        return f"{fv:.3e}"
    return f"{fv:.2f}"


def _ajustar_origem_eixo_positivo(
    ax: plt.Axes,
    *,
    aplicar_x: bool = False,
    aplicar_y: bool = False,
) -> None:
    """Ajusta o início do eixo para 0 apenas quando o limite superior é > 0 (evita inversão com dados negativos)."""
    if aplicar_x and float(ax.get_xlim()[1]) > 0.0:
        ax.set_xlim(left=0.0)
    if aplicar_y and float(ax.get_ylim()[1]) > 0.0:
        ax.set_ylim(bottom=0.0)


def _eis_lote_calcular_arquivo(arq: Any, params: Dict[str, Any]) -> List[Any]:
    from core.lote import SubResultado  # noqa: PLC0415

    df_c = _eis_lote_janela(arq.dados[0], params.get("faixa_log_f"))
    if df_c.empty:
        raise ValueError("Nenhum ponto de impedância dentro da janela de frequência escolhida.")
    idx_hf = int(df_c["Freq"].idxmax())
    idx_pk = int(df_c["minus_Z_imag"].idxmax())
    metricas = {
        "Z_real_alta_freq": float(df_c.loc[idx_hf, "Z_real"]),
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
    return [SubResultado(metricas=metricas, unidades=dict(_UNIDADES_EIS), meta=meta, dados={"df": df_c})]


def _eis_lote_calcular(grupo: List[Any], params: Dict[str, Any]) -> List[Any]:
    from core.lote import por_arquivo_e_media  # noqa: PLC0415

    return por_arquivo_e_media(grupo, lambda a: _eis_lote_calcular_arquivo(a, params))


def _eis_lote_figura(sub: Any, id_saida: str, cfg_plot: dict) -> Any:
    df = sub.dados["df"]
    if id_saida == "nyquist":
        fig, ax = nova_figura_origin(cfg_plot, "Z' (Ω)", "-Z'' (Ω)", labelpad=7)
        try:
            fig.patch.set_facecolor("white")
            ax.plot(df["Z_real"], df["minus_Z_imag"], "o-", color="#1F618D", markersize=4, linewidth=1.2, label="Dados")
            ax.set_aspect("equal", adjustable="datalim")
            legenda_origin(ax, cfg_plot, loc="best")
            fig.tight_layout()
            return fig
        except Exception:
            plt.close(fig)
            raise
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.5)) * 1.2),
        dpi=150,
        sharex=True,
    )
    try:
        fig.patch.set_facecolor("white")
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
    except Exception:
        plt.close(fig)
        raise


def _eis_lote_figura_grupo(
    series: List[Tuple[str, Any]],
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Any:
    from core.lote import MARCADORES_CONJUNTA, aplicar_titulo_se_houver, rotulo_serie_grupo  # noqa: PLC0415

    lw, ms = estilo_serie_cfg(cfg_plot)
    if id_saida == "nyquist":
        fig, ax = nova_figura_origin(cfg_plot, "Z' (Ω)", "-Z'' (Ω)", labelpad=7)
        try:
            fig.patch.set_facecolor("white")
            for idx, (amostra, sub) in enumerate(series):
                df = sub.dados["df"]
                mk = MARCADORES_CONJUNTA[idx % len(MARCADORES_CONJUNTA)]
                ax.plot(
                    df["Z_real"],
                    df["minus_Z_imag"],
                    f"{mk}-",
                    color=cor_da_paleta(idx, cfg_plot),
                    markersize=max(3.2, ms - 0.4),
                    linewidth=max(1.0, lw * 0.9),
                    label=rotulo_serie_grupo(amostra, sub, idx, rotulos_custom),
                    zorder=3,
                )
            ax.set_aspect("equal", adjustable="datalim")
            aplicar_titulo_se_houver(ax, titulo_custom, cfg_plot)
            legenda_origin(ax, cfg_plot, loc="best")
            fig.tight_layout()
            return fig
        except Exception:
            plt.close(fig)
            raise

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.5)) * 1.2),
        dpi=150,
        sharex=True,
    )
    try:
        fig.patch.set_facecolor("white")
        for idx, (amostra, sub) in enumerate(series):
            df = sub.dados["df"]
            cor = cor_da_paleta(idx, cfg_plot)
            mk = MARCADORES_CONJUNTA[idx % len(MARCADORES_CONJUNTA)]
            rot = rotulo_serie_grupo(amostra, sub, idx, rotulos_custom)
            ax1.plot(df["Freq"], df["Z_mod"], f"{mk}-", color=cor, markersize=max(3.0, ms - 0.8), linewidth=max(1.0, lw * 0.85), label=rot)
            ax2.plot(df["Freq"], -df["Phase_deg"], f"{mk}-", color=cor, markersize=max(3.0, ms - 0.8), linewidth=max(1.0, lw * 0.85), label=rot)
        ax1.set_yscale("log")
        ax1.set_ylabel("|Z| (Ω)", fontsize=int(cfg_plot.get("font_labels", 12)))
        ax2.set_ylabel("-Fase (°)", fontsize=int(cfg_plot.get("font_labels", 12)))
        ax2.set_xlabel("Frequência (Hz)", fontsize=int(cfg_plot.get("font_labels", 12)))
        aplicar_estilo_origin(ax1, cfg_plot, log_y=True)
        aplicar_estilo_origin(ax2, cfg_plot)
        formatar_eixo_freq_bode(ax2, bool(cfg_plot.get("usar_virgula", True)))
        aplicar_titulo_se_houver(ax1, titulo_custom, cfg_plot)
        legenda_origin(ax1, cfg_plot, loc="best")
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def get_batch_spec() -> Any:
    """Especificação plug-and-play para processamento em lote de EIS (Solartron)."""
    from core.lote import ParametroLote, SaidaLote, TecnicaLote  # noqa: PLC0415

    return TecnicaLote(
        id="eis",
        rotulo="EIS (Solartron)",
        tecnica_resultados=registro_central.TEC_EIS,
        extensoes=(".z", ".dat", ".txt", ".csv"),
        palavras_chave=("eis", "solartron", "zplot", "impedancia", "nyquist"),
        saidas=(
            SaidaLote("nyquist", "Diagrama de Nyquist"),
            SaidaLote("bode", "Diagrama de Bode"),
        ),
        saidas_padrao=("nyquist",),
        parametros_padrao=dict(EIS_PARAMETROS),
        parsear=_eis_lote_parsear,
        calcular=_eis_lote_calcular,
        gerar_saida=_eis_lote_figura,
        permite_replicas=True,
        descricao="Resumo espectral (Z' alta f, Z' máx., -Z'' pico, f_pico); réplicas pela média.",
        gerar_figura_grupo=_eis_lote_figura_grupo,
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
                chave="faixa_log_f",
                rotulo="faixa de frequência (log₁₀ f)",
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
def _extrair_solartron_eis_cached(
    sha1_bytes: str,
    nome_arquivo: str,
    opcoes_tup: Tuple[str, str, str, int],
    inverter_sinal_zim: Optional[bool],
    _conteudo_bytes: bytes,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Extrai dados Solartron EIS com cache apenas em `DataFrame` e dict primitivo (Camada 2)."""
    del sha1_bytes, nome_arquivo
    df_s, meta_s = extrair_solartron_eis(
        _conteudo_bytes,
        inverter_sinal_zim=inverter_sinal_zim,
        opcoes=OpcoesParser(*opcoes_tup),
    )
    return df_s, meta_leitura_para_dict(meta_s)


def _ler_solartron_eis_ui(
    conteudo_bytes: bytes,
    nome_arquivo: str,
    inverter_sinal_zim: Optional[bool],
    opcoes: OpcoesParser,
) -> Tuple[pd.DataFrame, ResultadoLeituraTabela]:
    sha1 = hashlib.sha1(conteudo_bytes).hexdigest()
    df_s, meta_d = _extrair_solartron_eis_cached(
        sha1,
        nome_arquivo,
        opcoes.to_cache_tuple(),
        inverter_sinal_zim,
        conteudo_bytes,
    )
    return df_s.copy(), dict_para_meta_leitura(meta_d)


def _podar_estado_curvas_eis(
    tags_ativas: set[str],
    *,
    chave_slider_ativa: Optional[str] = None,
    limpar_series: bool = False,
    store: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Remove chaves órfãs da Aba 3 ao ocultar/remover arquivos ou alterar a faixa de frequência."""
    alvo = st.session_state if store is None else store
    removidas = 0
    for k in list(alvo.keys()):
        if not isinstance(k, str):
            continue
        if k.startswith("eis_on_"):
            if k[len("eis_on_"):] not in tags_ativas:
                del alvo[k]
                removidas += 1
        elif k.startswith("eis_mk_"):
            if k[len("eis_mk_"):] not in tags_ativas:
                del alvo[k]
                removidas += 1
        elif k == "eis_freq_slider" or k.startswith("eis_freq_slider_"):
            if chave_slider_ativa is None or k != chave_slider_ativa:
                del alvo[k]
                removidas += 1
    if limpar_series:
        removidas += limpar_estado_controle_series("eis_sol", estado=alvo)
    return removidas


def render(cfg_plot: dict) -> None:
    usar_virgula = bool(cfg_plot.get("usar_virgula", True))

    st.subheader(_tr("subtitulo_principal"))

    files_eis_plot = uploader_arquivos(
        "eis",
        _tr("uploader_label"),
        tipos=("z", "dat", "txt", "csv"),
        multiplos=True,
        key_uploader="eis_uploader_multi",
    )

    pacote_vinc, forcar_sync = render_seletor_vinculo_eis(
        _ID_SHARE_EIS,
        "eis_sol_link",
        tem_upload_proprio=bool(files_eis_plot),
        exigir_bytes=True,
        on_desvincular=lambda: _podar_estado_curvas_eis(
            set(),
            chave_slider_ativa=None,
            limpar_series=True,
        ),
    )

    opcoes_parser, slot_diag = render_painel_override_parser("eis")

    cores_padrao_eis = ["#8C8C8C", "#29D9EB", "#F79AD3", "#1F618D", "#D35400", "#1E8449", "#7D3C98"]
    marcadores_padrao = ["s", "o", "^", "D", "v", "P", "X"]

    with st.expander(_tr("expander_controles"), expanded=True):
        e1, e2, e3, e4 = st.columns(4)
        opcoes_unid_z_eis = ["kΩ", "Ω", "MΩ"]
        opcoes_modo_bode_eis = [
            "Z' (esq) e -Z'' (dir) — Padrão Lab",
            "|Z| (esq) e Fase -θ (dir) — Bode Clássico",
            "log₁₀|Z| (esq) e Fase -θ (dir)",
        ]
        rotulos_modo_bode_eis = {
            "Z' (esq) e -Z'' (dir) — Padrão Lab": _tr("modo_bode_re_im"),
            "|Z| (esq) e Fase -θ (dir) — Bode Clássico": _tr("modo_bode_classico"),
            "log₁₀|Z| (esq) e Fase -θ (dir)": _tr("modo_bode_log"),
        }
        opcoes_asp_nyq_eis = ["Livre (Estilo Origin)", "Isométrica 1:1 (Ortonormal)"]
        rotulos_asp_nyq_eis = {
            "Livre (Estilo Origin)": _tr("asp_nyq_livre"),
            "Isométrica 1:1 (Ortonormal)": _tr("asp_nyq_isometrica"),
        }
        opcoes_inv_zim_eis = ["Detecção Automática", "Forçar inversão (-Z'')", "Manter bruto"]
        rotulos_inv_zim_eis = {
            "Detecção Automática": _tr("inv_zim_auto"),
            "Forçar inversão (-Z'')": _tr("inv_zim_forcar"),
            "Manter bruto": _tr("inv_zim_manter"),
        }
        unid_z_eis = e1.selectbox(
            _tr("unid_impedancia"),
            opcoes_unid_z_eis,
            index=obter_indice_opcao_sessao(st.session_state, "eis_sol", "eis_unid_z", opcoes_unid_z_eis, 0),
            key="eis_unid_z",
        )
        modo_bode_sel = e2.selectbox(
            _tr("formato_bode"),
            opcoes_modo_bode_eis,
            index=obter_indice_opcao_sessao(st.session_state, "eis_sol", "eis_modo_bode", opcoes_modo_bode_eis, 0),
            format_func=lambda opt: rotulos_modo_bode_eis.get(opt, opt),
            key="eis_modo_bode",
        )
        aspecto_nyq = e3.selectbox(
            _tr("proporcao_nyquist"),
            opcoes_asp_nyq_eis,
            index=obter_indice_opcao_sessao(st.session_state, "eis_sol", "eis_aspect_nyq", opcoes_asp_nyq_eis, 0),
            format_func=lambda opt: rotulos_asp_nyq_eis.get(opt, opt),
            key="eis_aspect_nyq",
        )
        inverter_zim_manual = e4.selectbox(
            _tr("convencao_sinal_zim"),
            opcoes_inv_zim_eis,
            index=obter_indice_opcao_sessao(st.session_state, "eis_sol", "eis_inv_zim", opcoes_inv_zim_eis, 0),
            format_func=lambda opt: rotulos_inv_zim_eis.get(opt, opt),
            key="eis_inv_zim",
        )
        salvar_param_sessao(st.session_state, "eis_sol", "eis_unid_z", str(unid_z_eis))
        salvar_param_sessao(st.session_state, "eis_sol", "eis_modo_bode", str(modo_bode_sel))
        salvar_param_sessao(st.session_state, "eis_sol", "eis_aspect_nyq", str(aspecto_nyq))
        salvar_param_sessao(st.session_state, "eis_sol", "eis_inv_zim", str(inverter_zim_manual))

        e5, e6, e7, e8 = st.columns(4)
        titulo_bode = e5.text_input(_tr("titulo_bode_label"), value=_tr("titulo_bode_padrao"), key="eis_tit_b")
        titulo_nyq = e6.text_input(_tr("titulo_nyq_label"), value=_tr("titulo_nyq_padrao"), key="eis_tit_n")
        anotacao_nyq = e7.text_input(
            _tr("anotacao_nyq_label"),
            value="",
            placeholder=_tr("anotacao_nyq_placeholder"),
            key="eis_anot_nyq",
        )
        pos_leg_bode = e8.selectbox(
            _tr("pos_legenda_bode"),
            ["center left", "upper right", "upper left", "center right", "best"],
            index=0,
            key="eis_pos_leg_b",
        )

        e9, e10, e11, e12 = st.columns(4)
        notacao_pot_freq = e9.checkbox(_tr("chk_pot10_bode"), value=False, key="eis_pot10")
        conectar_linhas_nyq = e10.checkbox(_tr("chk_linhas_nyq"), value=False, key="eis_lin_nyq")
        marcar_decadas_nyq = e11.checkbox(_tr("chk_decadas_nyq"), value=False, key="eis_dec_nyq")
        permitir_neg_zim = e12.checkbox(_tr("chk_cauda_indutiva"), value=False, key="eis_show_ind")

        st.markdown("---")
        es1, es2, es3, es4 = st.columns([1.4, 1.0, 1.0, 1.0])
        opcoes_escala_z = [
            "Igualada Automática (Z' e -Z'' na mesma escala)",
            "Manual Única (definir máx. para Z' e -Z'')",
            "Manual Separada (Bode e Nyquist)",
            "Automática Independente",
        ]
        rotulos_escala_z = {
            "Igualada Automática (Z' e -Z'' na mesma escala)": _tr("escala_z_igualada"),
            "Manual Única (definir máx. para Z' e -Z'')": _tr("escala_z_manual_unica"),
            "Manual Separada (Bode e Nyquist)": _tr("escala_z_manual_sep"),
            "Automática Independente": _tr("escala_z_auto_indep"),
        }
        modo_escala_z = es1.selectbox(
            _tr("escala_eixos_z"),
            opcoes_escala_z,
            index=0,
            format_func=lambda opt: rotulos_escala_z.get(opt, opt),
            key="eis_modo_escala_z",
        )
        escala_z_min_manual = es2.number_input(
            _tr("min_z_label", unidade=unid_z_eis),
            value=0.0,
            step=10.0,
            format="%.2f",
            disabled=modo_escala_z.startswith("Igualada") or modo_escala_z.startswith("Automática"),
            key="eis_z_min_man",
        )
        escala_z_max_manual = es3.number_input(
            _tr("max_z_label", unidade=unid_z_eis),
            value=800.0,
            min_value=0.0001,
            step=50.0,
            format="%.2f",
            disabled=modo_escala_z.startswith("Igualada") or modo_escala_z.startswith("Automática"),
            key="eis_z_max_man",
        )
        escala_nyq_max_manual = es4.number_input(
            _tr("max_nyq_label", unidade=unid_z_eis),
            value=800.0,
            min_value=0.0001,
            step=50.0,
            format="%.2f",
            disabled=(modo_escala_z != "Manual Separada (Bode e Nyquist)"),
            key="eis_nyq_max_man",
        )

    pares_vinc = (
        arquivos_efemeros_do_pacote(pacote_vinc)
        if pacote_vinc is not None
        else [(f, None) for f in (files_eis_plot or [])]
    )

    if not pares_vinc:
        _podar_estado_curvas_eis(set(), chave_slider_ativa=None, limpar_series=True)
        _registrar_resultados_eis({})
        _publicar_para_aba4({})
        publicar_espectros_eis_ui(_ID_SHARE_EIS, f"{ICON} {TITLE}", [])
        return

    if inverter_zim_manual.startswith("Detec"):
        inv_flag: Optional[bool] = None
    elif "Forçar" in inverter_zim_manual:
        inv_flag = True
    else:
        inv_flag = False

    curvas_lidas = []
    meta_primeiro = None
    nome_primeiro = ""
    nomes_usados_eis: set[str] = set()

    for idx_f, (f_obj, item_vinc) in enumerate(pares_vinc):
        try:
            raw_bytes = f_obj.getvalue()
            df_s, meta_s = _ler_solartron_eis_ui(
                raw_bytes,
                str(f_obj.name),
                inv_flag,
                opcoes_parser,
            )
            if idx_f == 0:
                meta_primeiro = meta_s
                nome_primeiro = f_obj.name
            base_can = re.sub(r"\.(z|dat|txt|csv)$", "", f_obj.name, flags=re.IGNORECASE).strip() or f_obj.name
            nome_can = base_can
            if nome_can in nomes_usados_eis:
                nome_can = f"{base_can} [{f_obj.name}]"
                k_dup = 2
                while nome_can in nomes_usados_eis:
                    nome_can = f"{base_can} [{f_obj.name}] (#{k_dup})"
                    k_dup += 1
            nomes_usados_eis.add(nome_can)
            curvas_lidas.append(
                {
                    "filename": f_obj.name,
                    "nome_canonico": nome_can,
                    "df": df_s,
                    "raw_bytes": raw_bytes,
                    "item_vinc": item_vinc,
                }
            )
        except Exception as exc:
            st.error(_tr("erro_leitura_arquivo", arquivo=f_obj.name, erro=exc))

    if meta_primeiro is not None:
        exibir_diagnostico_leitura(slot_diag, meta_primeiro, nome_primeiro)

    if not curvas_lidas:
        _podar_estado_curvas_eis(set(), chave_slider_ativa=None, limpar_series=True)
        _registrar_resultados_eis({})
        _publicar_para_aba4({})
        publicar_espectros_eis_ui(_ID_SHARE_EIS, f"{ICON} {TITLE}", [])
        return

    # Filtro global de faixa de frequência
    f_min_all = float(min(c["df"]["Freq"].min() for c in curvas_lidas))
    f_max_all = float(max(c["df"]["Freq"].max() for c in curvas_lidas))
    log_min = float(np.floor(np.log10(max(1e-6, f_min_all)) * 10.0) / 10.0)
    log_max = float(np.ceil(np.log10(max(1e-5, f_max_all)) * 10.0) / 10.0)
    chave_slider = f"eis_freq_slider_{log_min:.2f}_{log_max:.2f}" if log_max > log_min else None

    if pacote_vinc is not None:
        itens_alinhados = [c["item_vinc"] for c in curvas_lidas if c.get("item_vinc") is not None]
        aplicar_sincronia_series_se_necessario(
            "eis_sol",
            "eis_sol_link",
            pacote_vinc["origem_id"],
            pacote_vinc["versao"],
            itens_alinhados,
            [c["nome_canonico"] for c in curvas_lidas],
            cfg_plot,
            paleta_padrao=cores_padrao_eis,
            forcar=forcar_sync,
            estado=st.session_state,
        )

    por_nome_eis = {c["nome_canonico"]: c for c in curvas_lidas}
    cfg_series_eis = render_controle_series(
        [c["nome_canonico"] for c in curvas_lidas],
        cfg_plot,
        "eis_sol",
        paleta_padrao=cores_padrao_eis,
    )
    tags_ativas_eis = {
        hashlib.md5(serie_cfg["nome_original"].encode("utf-8")).hexdigest()[:8]
        for serie_cfg in cfg_series_eis
    }
    _podar_estado_curvas_eis(tags_ativas_eis, chave_slider_ativa=chave_slider)

    if chave_slider is not None:
        faixa_log = st.slider(
            _tr("slider_freq_label"),
            min_value=log_min,
            max_value=log_max,
            value=(log_min, log_max),
            step=0.1,
            key=chave_slider,
        )
    else:
        faixa_log = (log_min, log_max)

    curvas_eis: List[Dict] = []
    with st.expander(_tr("expander_visibilidade_curvas"), expanded=False):
        cols_cfg_curvas = st.columns(min(len(cfg_series_eis), 4))
        for idx_f, serie_cfg in enumerate(cfg_series_eis):
            nome_can = serie_cfg["nome_original"]
            item = por_nome_eis[nome_can]
            tag_c = hashlib.md5(nome_can.encode("utf-8")).hexdigest()[:8]
            col_ui = cols_cfg_curvas[idx_f % len(cols_cfg_curvas)]
            with col_ui:
                st.caption(f"**#{idx_f + 1}: {serie_cfg['rotulo']}**")
                ativa_c = st.checkbox(_tr("chk_exibir_curva"), value=True, key=f"eis_on_{tag_c}")
                mk_c = st.selectbox(
                    _tr("marcador_label"),
                    options=marcadores_padrao,
                    index=idx_f % len(marcadores_padrao),
                    key=f"eis_mk_{tag_c}",
                )

            df_f = item["df"]
            mask_f = (np.log10(df_f["Freq"]) >= faixa_log[0] - 1e-6) & (np.log10(df_f["Freq"]) <= faixa_log[1] + 1e-6)
            df_filtrado = df_f.loc[mask_f].reset_index(drop=True)

            if not df_filtrado.empty:
                curvas_eis.append(
                    {
                        "ativa": ativa_c,
                        "nome_canonico": nome_can,
                        "label": serie_cfg["rotulo"],
                        "color": serie_cfg["cor"],
                        "marker": mk_c,
                        "df": df_filtrado,
                        "df_full": item["df"],
                        "raw_bytes": item["raw_bytes"],
                        "filename": item["filename"],
                    }
                )

    # Salvar apenas espectros ativos em st.session_state para integração imediata com o Add-on 04 (Preditor ZView)
    curvas_ativas = [c for c in curvas_eis if c["ativa"]]
    if pacote_vinc is None:
        mapa_compartilhado = {}
        itens_pool_eis = []
        for c in curvas_ativas:
            chave_unica = (
                f"{c['nome_canonico']} [{c['filename']}]"
                if c["nome_canonico"] != c["filename"]
                else c["filename"]
            )
            mapa_compartilhado[chave_unica] = c["df_full"]
            itens_pool_eis.append(
                normalizar_item_compartilhado(
                    c["filename"],
                    conteudo_bytes=c["raw_bytes"],
                    df=c["df_full"],
                    nome_canonico=c["nome_canonico"],
                    rotulo=c["label"],
                    cor=c["color"],
                )
            )
        _publicar_para_aba4(mapa_compartilhado)
        publicar_espectros_eis_ui(_ID_SHARE_EIS, f"{ICON} {TITLE}", itens_pool_eis)
    else:
        _publicar_para_aba4({})
        publicar_espectros_eis_ui(_ID_SHARE_EIS, f"{ICON} {TITLE}", [])

    if not curvas_ativas:
        _registrar_resultados_eis({})
        st.info(_tr("info_selecione_curva_ativa"))
        return

    div_z = {"Ω": 1.0, "kΩ": 1e3, "MΩ": 1e6}[unid_z_eis]

    # Calcular limites compartilhados conforme o modo escolhido
    todos_zre_all = np.concatenate([c["df"]["Z_real"].values / div_z for c in curvas_ativas])
    todos_mzi_all = np.concatenate([c["df"]["minus_Z_imag"].values / div_z for c in curvas_ativas])
    max_auto_comum = max(float(np.max(todos_zre_all)), float(np.max(todos_mzi_all)), 0.0)
    min_auto_comum = min(float(np.min(todos_zre_all)), float(np.min(todos_mzi_all)), 0.0)

    if modo_escala_z.startswith("Igualada"):
        if permitir_neg_zim:
            span_c = max(max_auto_comum - min_auto_comum, 1e-12)
            lim_bode_z = (min_auto_comum - 0.04 * span_c, max_auto_comum + 0.06 * span_c)
        else:
            lim_bode_z = (0.0, max(max_auto_comum * 1.06, 1e-12))
        lim_nyq_z = lim_bode_z
    elif modo_escala_z.startswith("Manual Única"):
        z_hi = max(float(escala_z_max_manual), float(escala_z_min_manual) + 1e-9)
        lim_bode_z = (float(escala_z_min_manual), z_hi)
        lim_nyq_z = lim_bode_z
    elif modo_escala_z == "Manual Separada (Bode e Nyquist)":
        z_hi_b = max(float(escala_z_max_manual), float(escala_z_min_manual) + 1e-9)
        z_hi_n = max(float(escala_nyq_max_manual), float(escala_z_min_manual) + 1e-9)
        lim_bode_z = (float(escala_z_min_manual), z_hi_b)
        lim_nyq_z = (float(escala_z_min_manual), z_hi_n)
    else:
        lim_bode_z = None
        lim_nyq_z = None

    # ==========================================================================
    # 1. CONSTRUÇÃO DO DIAGRAMA DE BODE E 2. DIAGRAMA DE NYQUIST
    # ==========================================================================
    fig_bode: Optional[plt.Figure] = None
    fig_nyq: Optional[plt.Figure] = None
    try:
        fig_bode, ax_b1 = plt.subplots(figsize=(cfg_plot["fig_w"], cfg_plot["fig_h"]), dpi=150)
        ax_b2 = ax_b1.twinx()

        handles_esq, handles_dir = [], []
        eh_bode_re_im = modo_bode_sel.startswith("Z'")
        eh_log_mod = modo_bode_sel.startswith("log₁₀")

        for c in curvas_ativas:
            f_arr = c["df"]["Freq"].values
            if eh_bode_re_im:
                y1 = c["df"]["Z_real"].values / div_z
                y2 = c["df"]["minus_Z_imag"].values / div_z
                (l1,) = ax_b1.plot(
                    f_arr,
                    y1,
                    marker=c["marker"],
                    color=c["color"],
                    markerfacecolor=c["color"],
                    markeredgecolor=c["color"],
                    markersize=5.0,
                    linewidth=1.2,
                    label=c["label"],
                )
                (l2,) = ax_b2.plot(
                    f_arr,
                    y2,
                    marker=c["marker"],
                    color=c["color"],
                    markerfacecolor="white",
                    markeredgecolor=c["color"],
                    markeredgewidth=1.1,
                    markersize=5.0,
                    linewidth=1.1,
                    label=c["label"],
                )
            else:
                y1 = c["df"]["Z_mod"].values / div_z
                y2 = -c["df"]["Phase_deg"].values
                (l1,) = ax_b1.plot(
                    f_arr,
                    y1,
                    marker=c["marker"],
                    color=c["color"],
                    markerfacecolor=c["color"],
                    markeredgecolor=c["color"],
                    markersize=4.8,
                    linewidth=1.2,
                    label=c["label"],
                )
                (l2,) = ax_b2.plot(
                    f_arr,
                    y2,
                    marker=c["marker"],
                    color=c["color"],
                    markerfacecolor="white",
                    markeredgecolor=c["color"],
                    markeredgewidth=1.1,
                    markersize=4.8,
                    linestyle="--",
                    linewidth=1.1,
                    label=c["label"],
                )
            handles_esq.append(l1)
            handles_dir.append(l2)

        formatar_eixo_freq_bode(ax_b1, usar_virgula=usar_virgula, notacao_potencia=notacao_pot_freq)
        if eh_log_mod:
            ax_b1.set_yscale("log")

        ax_b1.set_xlabel(_tr("eixo_freq_hz"), fontsize=cfg_plot["font_labels"], labelpad=6)

        if eh_bode_re_im:
            ax_b1.set_ylabel(f"Z' ({unid_z_eis})", fontsize=cfg_plot["font_labels"], labelpad=6)
            ax_b2.set_ylabel(f"-Z'' ({unid_z_eis})", fontsize=cfg_plot["font_labels"], labelpad=8)
            if lim_bode_z is not None:
                ax_b1.set_ylim(lim_bode_z)
                ax_b2.set_ylim(lim_bode_z)
            else:
                _ajustar_origem_eixo_positivo(ax_b1, aplicar_y=True)
                if not permitir_neg_zim:
                    _ajustar_origem_eixo_positivo(ax_b2, aplicar_y=True)
            titulo_grupo_1, titulo_grupo_2 = "Z'", "-Z''"
        else:
            ax_b1.set_ylabel(f"|Z| ({unid_z_eis})", fontsize=cfg_plot["font_labels"], labelpad=6)
            ax_b2.set_ylabel(_tr("eixo_menos_fase_theta"), fontsize=cfg_plot["font_labels"], labelpad=8)
            if not eh_log_mod:
                if lim_bode_z is not None and not modo_escala_z.startswith("Igualada"):
                    ax_b1.set_ylim(lim_bode_z)
                else:
                    _ajustar_origem_eixo_positivo(ax_b1, aplicar_y=True)
            titulo_grupo_1, titulo_grupo_2 = "|Z|", _tr("legenda_menos_fase")

        if titulo_bode.strip():
            ax_b1.set_title(titulo_bode, fontsize=cfg_plot["font_labels"], pad=8)

        itens_leg = [Line2D([0], [0], color="none", label=titulo_grupo_1)]
        itens_leg.extend(handles_esq)
        itens_leg.append(Line2D([0], [0], color="none", label=titulo_grupo_2))
        itens_leg.extend(handles_dir)

        legenda_origin(
            ax_b1,
            cfg_plot,
            loc=pos_leg_bode,
            handles=itens_leg,
            frameon=False,
            fontsize=max(7, cfg_plot["font_legend"] - 1),
        )

        aplicar_estilo_origin(ax_b1, cfg_plot, log_x=True, log_y=eh_log_mod, right_spine=False)
        aplicar_estilo_origin(ax_b2, cfg_plot, log_x=True, log_y=False, top_spine=False)
        ax_b2.grid(False)
        fig_bode.tight_layout()

        fig_nyq, ax_nyq = plt.subplots(figsize=(cfg_plot["fig_w"], cfg_plot["fig_h"]), dpi=150)

        for c in curvas_ativas:
            zr_p = c["df"]["Z_real"].values / div_z
            mzi_p = c["df"]["minus_Z_imag"].values / div_z
            f_p = c["df"]["Freq"].values

            ax_nyq.plot(
                zr_p,
                mzi_p,
                marker=c["marker"],
                linestyle="-" if conectar_linhas_nyq else "none",
                linewidth=1.0 if conectar_linhas_nyq else 0.0,
                color=c["color"],
                markersize=5.2,
                label=c["label"],
                zorder=3,
            )

            if marcar_decadas_nyq and len(f_p) >= 3:
                decs_int = range(int(np.ceil(np.log10(np.min(f_p)))), int(np.floor(np.log10(np.max(f_p)))) + 1)
                for d_exp in decs_int:
                    alvo_f = 10.0 ** d_exp
                    idx_d = int(np.argmin(np.abs(np.log10(f_p) - d_exp)))
                    if abs(np.log10(f_p[idx_d]) - d_exp) <= 0.15:
                        ax_nyq.plot(
                            zr_p[idx_d],
                            mzi_p[idx_d],
                            marker="o",
                            markersize=6.2,
                            markerfacecolor="none",
                            markeredgecolor="black",
                            markeredgewidth=1.1,
                            zorder=5,
                        )
                        ax_nyq.annotate(
                            f"10$^{{{d_exp}}}$" if d_exp >= 3 or d_exp < 0 else f"{int(alvo_f)}",
                            (zr_p[idx_d], mzi_p[idx_d]),
                            textcoords="offset points",
                            xytext=(4, 5),
                            fontsize=max(7, cfg_plot["font_ticks"] - 2),
                            color="#111111",
                            zorder=6,
                        )

        ax_nyq.set_xlabel(f"Z' ({unid_z_eis})", fontsize=cfg_plot["font_labels"], labelpad=6)
        ax_nyq.set_ylabel(f"-Z'' ({unid_z_eis})", fontsize=cfg_plot["font_labels"], labelpad=6)
        if lim_nyq_z is not None:
            ax_nyq.set_xlim(lim_nyq_z)
            ax_nyq.set_ylim(lim_nyq_z)
            if lim_nyq_z[0] < 0:
                ax_nyq.axhline(0, color="black", lw=0.75, ls="--", zorder=1)
        else:
            _ajustar_origem_eixo_positivo(ax_nyq, aplicar_x=True, aplicar_y=not permitir_neg_zim)
            if permitir_neg_zim:
                ax_nyq.axhline(0, color="black", lw=0.75, ls="--", zorder=1)

        if aspecto_nyq.startswith("Isométrica"):
            ax_nyq.set_aspect("equal", adjustable="box")

        if titulo_nyq.strip():
            ax_nyq.set_title(titulo_nyq, fontsize=cfg_plot["font_labels"], pad=8)

        if anotacao_nyq.strip():
            ax_nyq.text(
                0.62,
                0.48,
                anotacao_nyq.replace("\\n", "\n"),
                transform=ax_nyq.transAxes,
                fontsize=cfg_plot["font_labels"],
            )

        legenda_origin(ax_nyq, cfg_plot, loc="upper right", frameon=False, fontsize=cfg_plot["font_legend"])
        aplicar_estilo_origin(ax_nyq, cfg_plot)
        fig_nyq.tight_layout()

        col_b, col_n = st.columns(2)
        with col_b:
            st.pyplot(fig_bode)
            botao_download_figura(fig_bode, titulo_bode or "Diagrama_Bode", cfg_plot, "eis_bode")
        with col_n:
            st.pyplot(fig_nyq)
            botao_download_figura(fig_nyq, titulo_nyq or "Diagrama_Nyquist", cfg_plot, "eis_nyq")
    finally:
        if fig_bode is not None:
            plt.close(fig_bode)
        if fig_nyq is not None:
            plt.close(fig_nyq)

    # ==========================================================================
    # 3. RESUMO QUANTITATIVO RÁPIDO E EXPORTAÇÃO CONSOLIDADA (.CSV)
    # ==========================================================================
    resumo_eis = []
    blocos_csv = []
    lote_resultados: Dict[str, Tuple[Dict[str, float], Dict[str, Any]]] = {}
    contagem_legendas = Counter(str(c.get("nome_canonico") or c["label"]) for c in curvas_ativas)

    for c in curvas_ativas:
        df_c = c["df"]
        idx_hf = int(df_c["Freq"].idxmax())
        idx_pk = int(df_c["minus_Z_imag"].idxmax())
        zre_hf_ohm = float(df_c.loc[idx_hf, "Z_real"])
        zre_hf = zre_hf_ohm / div_z
        zre_lf = float(df_c["Z_real"].max()) / div_z
        mzi_max = float(df_c.loc[idx_pk, "minus_Z_imag"]) / div_z
        f_pk = float(df_c.loc[idx_pk, "Freq"])

        lote_resultados[_nome_amostra_registro(c, contagem_legendas)] = (
            {
                "Z_real_alta_freq": zre_hf_ohm,
                "Z_real_max": float(df_c["Z_real"].max()),
                "minus_Z_imag_pico": float(df_c.loc[idx_pk, "minus_Z_imag"]),
                "f_pico": f_pk,
            },
            {
                "arquivo": c["filename"],
                "rotulo_legenda": c["label"],
                "f_min_Hz": float(df_c["Freq"].min()),
                "f_max_Hz": float(df_c["Freq"].max()),
                "n_pontos": int(len(df_c)),
            },
        )

        resumo_eis.append(
            {
                "Curva": c["label"],
                "Arquivo": c["filename"],
                f"Z' Alta Freq ({unid_z_eis})": fmt_num(zre_hf, 2, usar_virgula),
                f"Z' Máx Baixa Freq ({unid_z_eis})": fmt_num(zre_lf, 2, usar_virgula),
                f"-Z'' Pico ({unid_z_eis})": fmt_num(mzi_max, 2, usar_virgula),
                "f_pico Principal (Hz)": _formatar_freq_pico_eis(f_pk),
            }
        )

        df_exp_c = pd.DataFrame(
            {
                "Amostra": c["label"],
                "Freq_Hz": df_c["Freq"].values,
                f"Z_real_{unid_z_eis}": df_c["Z_real"].values / div_z,
                f"minus_Z_imag_{unid_z_eis}": df_c["minus_Z_imag"].values / div_z,
                f"Z_mod_{unid_z_eis}": df_c["Z_mod"].values / div_z,
                "Phase_deg": df_c["Phase_deg"].values,
            }
        )
        blocos_csv.append(df_exp_c)

    n_registradas = _registrar_resultados_eis(lote_resultados)

    with st.expander(_tr("expander_resumo_espectral"), expanded=False):
        st.caption(_tr("caption_disponivel_zview"))
        if n_registradas:
            st.caption(_tr("caption_registradas_eis", qtd=n_registradas))
        colunas_resumo_eis = {
            "Curva": _tr("col_curva"),
            "Arquivo": _tr("col_arquivo"),
            f"Z' Alta Freq ({unid_z_eis})": _tr("col_z_alta_freq", unidade=unid_z_eis),
            f"Z' Máx Baixa Freq ({unid_z_eis})": _tr("col_z_max_baixa_freq", unidade=unid_z_eis),
            f"-Z'' Pico ({unid_z_eis})": _tr("col_menos_zim_pico", unidade=unid_z_eis),
            "f_pico Principal (Hz)": _tr("col_f_pico_principal"),
        }
        st.dataframe(
            pd.DataFrame(resumo_eis),
            use_container_width=True,
            hide_index=True,
            column_config=colunas_resumo_eis,
        )
        if blocos_csv:
            df_tudo_eis = pd.concat(blocos_csv, ignore_index=True)
            botao_download_csv(df_tudo_eis, "Espectros_EIS_Consolidados", cfg_plot, "eis_all")
