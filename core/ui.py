# -*- coding: utf-8 -*-
"""
core/ui.py
Helpers de interface compartilhados pelos add-ons da Suíte Analítica Modular.

Centraliza os padrões que se repetiam em todos os módulos:
  1. Entrada de arquivos  -> painel_entrada()      uploader (único/múltiplo) + override do parser + slot de diagnóstico
  2. Leitura em lote      -> ler_arquivos()         laço try/except por arquivo + diagnóstico do 1º arquivo lido
  3. Colunas numéricas    -> selecionar_colunas_xy() / selecionar_coluna_numerica() com mensagens claras
  4. Visual recorrente    -> cabecalho_secao(), seletor_amostra(s)(), linha_metricas(), mensagens de estado,
                             nova_figura_origin(), legenda_origin(), bloco_exportacao()
  5. Registro de resultados -> sessao_resultados() / ColetorResultados: publica as métricas da aba em core.resultados
                             (espelhando o estado atual da aba) e mostra o painel padrão de resultados registrados

Nada aqui reimplementa parsing ou estilo gráfico: tudo delega a core.parsers e core.plotting.
Não há chamadas ao Streamlit na importação do módulo, e nenhuma função usa st.sidebar nem st.rerun,
então os helpers funcionam dentro dos @st.fragment criados pelo app.py.

Convenção de chaves de widget: `f"{key_prefix}_<função>"` (ex.: `tpl_uploader`, `tpl_col_x`).
Use um key_prefix exclusivo por add-on para evitar colisão de estado entre abas.
"""

import inspect
import math
import re
import zlib
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from core import resultados as registro_central
from core.parsers import (
    OpcoesParser,
    ResultadoLeituraTabela,
    converter_serie_float,
    exibir_diagnostico_leitura,
    render_painel_override_parser,
)
from core.plotting import (
    aplicar_estilo_origin,
    botao_download_csv,
    botao_download_figura,
    fmt_num,
    normalizar_modo_legenda,
)
from core.presets_export import PALETAS_CORES

# Tipo do objeto devolvido por st.file_uploader (UploadedFile); Any evita depender de caminho interno do Streamlit.
ArquivoUpload = Any

TIPOS_PADRAO: Tuple[str, ...] = ("dat", "txt", "csv")
NOME_AMOSTRA_PADRAO = "Amostra sem nome"

__all__ = [
    "ArquivoLido",
    "ArquivoUpload",
    "ColetorResultados",
    "EntradaArquivos",
    "SelecaoXY",
    "TIPOS_PADRAO",
    "aplicar_preset_series",
    "bloco_exportacao",
    "cabecalho_secao",
    "chave",
    "colunas_numericas",
    "extrair_mapas_preset_series",
    "ler_arquivos",
    "legenda_origin",
    "limpar_estado_controle_series",
    "linha_metricas",
    "mover_serie",
    "msg_aviso",
    "msg_erro_leitura",
    "msg_sem_dados",
    "nova_figura_origin",
    "painel_entrada",
    "render_controle_series",
    "resolver_config_series",
    "sanitizar_preset_series",
    "selecionar_coluna_numerica",
    "selecionar_colunas_xy",
    "seletor_abas_lazy",
    "seletor_amostra",
    "seletor_amostras",
    "sessao_resultados",
    "sincronizar_ordem_series",
    "uploader_arquivos",
]


# ==============================================================================
# 0. UTILITÁRIOS E MENSAGENS DE ESTADO CONSISTENTES
# ==============================================================================
def chave(prefixo: str, *partes: Any) -> str:
    """Monta uma key de widget única: chave('iv', 'leg') -> 'iv_leg'."""
    return "_".join([str(prefixo)] + [str(p) for p in partes])


def cabecalho_secao(titulo: str, descricao: Optional[str] = None, icone: str = "") -> None:
    """Título padrão de uma aba/seção (st.subheader) com legenda opcional logo abaixo."""
    st.subheader(f"{icone} {titulo}".strip())
    if descricao:
        st.caption(descricao)


def msg_sem_dados(texto: str = "Carregue um arquivo acima para visualizar os dados.") -> None:
    """Estado vazio (nenhum arquivo/amostra selecionado): mensagem informativa, não é erro."""
    st.info(texto)


def msg_aviso(texto: str) -> None:
    """Condição que impede o gráfico/cálculo mas pode ser corrigida pelo usuário."""
    st.warning(texto)


def msg_erro_leitura(nome_arquivo: str, exc: BaseException, contexto: str = "") -> None:
    """Falha ao ler um arquivo. `contexto` complementa o texto (ex.: 'arquivo I×t')."""
    prefixo = f"Erro ao ler {contexto}" if contexto else "Erro ao ler"
    st.error(f"{prefixo} `{nome_arquivo}`: {exc}")


# ==============================================================================
# 1. ENTRADA DE ARQUIVOS (UPLOADER + OVERRIDE DO PARSER + SLOT DE DIAGNÓSTICO)
# ==============================================================================
@dataclass
class EntradaArquivos:
    """Resultado de painel_entrada(): sempre traz `arquivos` como lista (vazia se nada foi enviado)."""

    arquivos: List[ArquivoUpload]
    opcoes: OpcoesParser
    slot_diag: Any
    key_prefix: str

    @property
    def vazia(self) -> bool:
        return len(self.arquivos) == 0

    @property
    def primeiro(self) -> Optional[ArquivoUpload]:
        return self.arquivos[0] if self.arquivos else None

    @property
    def nomes(self) -> List[str]:
        return [str(a.name) for a in self.arquivos]


def uploader_arquivos(
    key_prefix: str,
    rotulo: str,
    tipos: Sequence[str] = TIPOS_PADRAO,
    multiplos: bool = False,
    ajuda: Optional[str] = None,
    key_uploader: Optional[str] = None,
) -> List[ArquivoUpload]:
    """
    Só o uploader, já normalizado para LISTA (vazia se nada foi enviado). Use quando o painel de override do
    parser precisa ficar em outra posição da tela (ex.: Add-on 04); caso contrário prefira painel_entrada().
    """
    enviado = st.file_uploader(
        rotulo,
        type=list(tipos) if tipos is not None else None,
        accept_multiple_files=multiplos,
        help=ajuda,
        key=key_uploader or chave(key_prefix, "uploader"),
    )
    if enviado is None:
        return []
    if isinstance(enviado, (list, tuple)):
        return list(enviado)
    return [enviado]


def painel_entrada(
    key_prefix: str,
    rotulo: str,
    tipos: Sequence[str] = TIPOS_PADRAO,
    multiplos: bool = False,
    ajuda: Optional[str] = None,
    mostrar_override: bool = True,
    key_uploader: Optional[str] = None,
) -> EntradaArquivos:
    """
    Renderiza o bloco padrão de entrada de dados:
      uploader (único ou múltiplo) + painel retrátil de override do parser + slot de diagnóstico.

    `key_uploader` permite manter a key já usada por um add-on existente (ex.: 'eis_uploader_multi'),
    preservando o estado do widget ao migrar. Por padrão usa f"{key_prefix}_uploader".
    O `key_prefix` também alimenta as keys do painel de override (p_sep_<prefixo>, p_dec_<prefixo>, ...),
    idênticas às geradas por render_painel_override_parser().
    """
    arquivos = uploader_arquivos(key_prefix, rotulo, tipos, multiplos, ajuda, key_uploader)

    if mostrar_override:
        opcoes, slot_diag = render_painel_override_parser(key_prefix)
    else:
        opcoes, slot_diag = OpcoesParser(), None

    return EntradaArquivos(arquivos=arquivos, opcoes=opcoes, slot_diag=slot_diag, key_prefix=key_prefix)


# ==============================================================================
# 2. LEITURA EM LOTE COM TRATAMENTO DE ERRO E DIAGNÓSTICO
# ==============================================================================
@dataclass
class ArquivoLido:
    """
    Um arquivo lido com sucesso.
    `resultado` é o retorno bruto do extrator (tupla ou objeto), para o add-on desempacotar como já faz hoje;
    `meta` é o ResultadoLeituraTabela localizado nesse retorno (ou None se o extrator não o devolver).
    """

    nome: str
    resultado: Any
    meta: Optional[ResultadoLeituraTabela]


def _parece_meta(obj: Any) -> bool:
    return hasattr(obj, "linhas_brutas_topo") and hasattr(obj, "decimal_usado") and hasattr(obj, "df")


def _extrair_meta(resultado: Any) -> Optional[ResultadoLeituraTabela]:
    if _parece_meta(resultado):
        return resultado
    if isinstance(resultado, (tuple, list)):
        for item in resultado:
            if _parece_meta(item):
                return item
    return None


def ler_arquivos(
    entrada: EntradaArquivos,
    extrator: Callable[..., Any],
    *,
    contexto_erro: str = "",
    nome_kwarg: Optional[str] = None,
    mostrar_diagnostico: bool = True,
    **kwargs_extrator: Any,
) -> List[ArquivoLido]:
    """
    Aplica `extrator(conteudo_bytes, opcoes=<OpcoesParser>, **kwargs_extrator)` a cada arquivo enviado.

    - Falha em um arquivo: mostra st.error (msg_erro_leitura) e segue para os demais.
    - `nome_kwarg`: se informado, passa o nome do arquivo ao extrator com esse nome de parâmetro
      (ex.: nome_kwarg='nome_arquivo' para extrair_cary_uvvis).
    - Diagnóstico: preenche o slot do painel de override com o 1º arquivo lido com sucesso.

    Exemplos:
        lidos = ler_arquivos(entrada, extrair_keithley_iv)                      # (df, meta)
        lidos = ler_arquivos(entrada, extrair_solartron_eis, inverter_sinal_zim=flag)
        lidos = ler_arquivos(entrada, extrair_cary_uvvis, nome_kwarg="nome_arquivo")
        lidos = ler_arquivos(entrada, ler_arquivo_cientifico)                   # ResultadoLeituraTabela
    """
    lidos: List[ArquivoLido] = []
    for arq in entrada.arquivos:
        try:
            kwargs = dict(kwargs_extrator)
            if nome_kwarg:
                kwargs[nome_kwarg] = arq.name
            resultado = extrator(arq.getvalue(), opcoes=entrada.opcoes, **kwargs)
        except Exception as exc:
            msg_erro_leitura(arq.name, exc, contexto_erro)
            continue
        lidos.append(ArquivoLido(nome=str(arq.name), resultado=resultado, meta=_extrair_meta(resultado)))

    if mostrar_diagnostico:
        for item in lidos:
            if item.meta is not None:
                exibir_diagnostico_leitura(entrada.slot_diag, item.meta, item.nome)
                break
    return lidos


# ==============================================================================
# 3. SELEÇÃO E VALIDAÇÃO DE COLUNAS NUMÉRICAS
# ==============================================================================
def colunas_numericas(
    df: pd.DataFrame,
    decimal: str = "auto",
    minimo_validos: int = 2,
) -> Dict[str, pd.Series]:
    """
    Converte cada coluna com converter_serie_float() (mesma regra do parser) e devolve
    {nome: Series float} apenas das colunas com pelo menos `minimo_validos` valores numéricos.
    """
    resultado: Dict[str, pd.Series] = {}
    if df is None or df.empty:
        return resultado
    for col in df.columns:
        serie = converter_serie_float(df[col], decimal=decimal)
        if int(serie.notna().sum()) >= minimo_validos:
            resultado[str(col)] = serie
    return resultado


_RE_CRC32_HEX = re.compile(r"^[0-9a-f]{8}$")


def _chave_por_opcoes(key_prefix: str, nome: str, opcoes: Sequence[str]) -> str:
    """Key que muda quando a lista de colunas muda (novo arquivo), evitando seleção obsoleta no selectbox."""
    assinatura = zlib.crc32("|".join(opcoes).encode("utf-8")) & 0xFFFFFFFF
    return f"{key_prefix}_{nome}_{assinatura:08x}"


def _podar_chaves_opcoes_antigas(
    key_prefix: str,
    nome: str,
    chave_ativa: str,
    estado: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Remove chaves antigas com sufixo CRC32 para `{key_prefix}_{nome}_<hex8>` diferentes da ativa."""
    alvo = st.session_state if estado is None else estado
    pref_alvo = f"{key_prefix}_{nome}_"
    removidas = 0
    for k in list(alvo.keys()):
        if not isinstance(k, str) or not k.startswith(pref_alvo) or k == chave_ativa:
            continue
        sufixo = k[len(pref_alvo) :]
        if _RE_CRC32_HEX.fullmatch(sufixo):
            del alvo[k]
            removidas += 1
    return removidas


def _aviso_sem_colunas(df_bruto: pd.DataFrame, numericas: Dict[str, pd.Series], minimo: int) -> None:
    rejeitadas = [str(c) for c in df_bruto.columns if str(c) not in numericas]
    detalhe = f" Colunas sem valores numéricos suficientes: {', '.join(rejeitadas)}." if rejeitadas else ""
    plural = "pelo menos 2 colunas numéricas" if minimo >= 2 else "pelo menos 1 coluna numérica"
    msg_aviso(
        f"São necessárias {plural} para escolher os eixos, mas o arquivo tem {len(numericas)}.{detalhe} "
        "Se o separador ou o decimal foram detectados errado, ajuste-os no painel de override do parser."
    )


@dataclass
class SelecaoXY:
    """Par de colunas escolhido; `df` tem exatamente [col_x, col_y], float, sem NaN e índice reiniciado."""

    col_x: str
    col_y: str
    df: pd.DataFrame


def selecionar_colunas_xy(
    df_bruto: pd.DataFrame,
    decimal: str,
    key_prefix: str,
    *,
    rotulo_x: str = "Coluna Eixo X",
    rotulo_y: str = "Coluna Eixo Y",
    padrao_x: Optional[str] = None,
    padrao_y: Optional[str] = None,
    minimo_pontos: int = 2,
    container: Any = None,
) -> Optional[SelecaoXY]:
    """
    Dois selectboxes (X e Y) que listam SOMENTE colunas numéricas. Retorna None, já com mensagem clara
    (st.warning), quando: a tabela está vazia, há menos de 2 colunas numéricas, X e Y são a mesma coluna,
    ou há menos de `minimo_pontos` pares válidos. `decimal` deve vir de ResultadoLeituraTabela.decimal_usado.
    """
    if df_bruto is None or df_bruto.empty:
        msg_aviso("O arquivo não contém linhas de dados reconhecíveis. Confira o painel de override do parser.")
        return None

    numericas = colunas_numericas(df_bruto, decimal)
    if len(numericas) < 2:
        _aviso_sem_colunas(df_bruto, numericas, minimo=2)
        return None

    nomes = list(numericas.keys())
    idx_x = nomes.index(padrao_x) if padrao_x in nomes else 0
    if padrao_y in nomes and padrao_y != nomes[idx_x]:
        idx_y = nomes.index(padrao_y)
    else:
        idx_y = [i for i in range(len(nomes)) if i != idx_x][0]

    chave_x = _chave_por_opcoes(key_prefix, "col_x", nomes)
    chave_y = _chave_por_opcoes(key_prefix, "col_y", nomes)
    _podar_chaves_opcoes_antigas(key_prefix, "col_x", chave_x)
    _podar_chaves_opcoes_antigas(key_prefix, "col_y", chave_y)

    alvo = container if container is not None else st
    c1, c2 = alvo.columns(2)
    col_x = c1.selectbox(rotulo_x, nomes, index=idx_x, key=chave_x)
    col_y = c2.selectbox(rotulo_y, nomes, index=idx_y, key=chave_y)

    if col_x == col_y:
        msg_aviso(f"X e Y estão na mesma coluna (`{col_x}`). Escolha colunas diferentes.")
        return None

    df_xy = pd.DataFrame({col_x: numericas[col_x], col_y: numericas[col_y]}).dropna().reset_index(drop=True)
    if len(df_xy) < minimo_pontos:
        msg_aviso(
            f"Apenas {len(df_xy)} par(es) numérico(s) válido(s) entre `{col_x}` e `{col_y}` "
            f"(mínimo: {minimo_pontos}). Escolha outras colunas ou revise o decimal no override do parser."
        )
        return None
    return SelecaoXY(col_x=col_x, col_y=col_y, df=df_xy)


def selecionar_coluna_numerica(
    df_bruto: pd.DataFrame,
    decimal: str,
    key_prefix: str,
    *,
    rotulo: str = "Coluna",
    padrao: Optional[str] = None,
    minimo_pontos: int = 2,
    container: Any = None,
) -> Optional[pd.Series]:
    """Um selectbox de coluna numérica. Retorna a Series float sem NaN (name = coluna) ou None com aviso."""
    if df_bruto is None or df_bruto.empty:
        msg_aviso("O arquivo não contém linhas de dados reconhecíveis. Confira o painel de override do parser.")
        return None

    numericas = colunas_numericas(df_bruto, decimal)
    if len(numericas) < 1:
        _aviso_sem_colunas(df_bruto, numericas, minimo=1)
        return None

    nomes = list(numericas.keys())
    idx = nomes.index(padrao) if padrao in nomes else 0
    chave_col = _chave_por_opcoes(key_prefix, "col", nomes)
    _podar_chaves_opcoes_antigas(key_prefix, "col", chave_col)
    alvo = container if container is not None else st
    col = alvo.selectbox(rotulo, nomes, index=idx, key=chave_col)

    serie = numericas[col].dropna().reset_index(drop=True)
    serie.name = col
    if len(serie) < minimo_pontos:
        msg_aviso(f"A coluna `{col}` tem apenas {len(serie)} valor(es) numérico(s) (mínimo: {minimo_pontos}).")
        return None
    return serie


# ==============================================================================
# 4. HELPERS VISUAIS RECORRENTES
# ==============================================================================
def seletor_amostra(
    nomes: Sequence[str],
    key: str,
    rotulo: str = "Amostra / Curva",
    padrao: Optional[str] = None,
    container: Any = None,
) -> Optional[str]:
    """Selectbox de uma amostra. Retorna None (com mensagem de estado vazio) se a lista estiver vazia."""
    opcoes = [str(n) for n in nomes]
    if not opcoes:
        st.session_state.pop(key, None)
        msg_sem_dados("Nenhuma amostra disponível para seleção.")
        return None
    if key in st.session_state and st.session_state[key] not in opcoes:
        st.session_state.pop(key, None)
    idx = opcoes.index(padrao) if padrao in opcoes else 0
    alvo = container if container is not None else st
    if key in st.session_state:
        return alvo.selectbox(rotulo, opcoes, key=key)
    return alvo.selectbox(rotulo, opcoes, index=idx, key=key)


def seletor_amostras(
    nomes: Sequence[str],
    key: str,
    rotulo: str = "Amostras / Curvas",
    padrao: Optional[Sequence[str]] = None,
    container: Any = None,
) -> List[str]:
    """Multiselect de amostras (padrão: todas). Retorna [] com aviso se a lista estiver vazia ou nada for marcado."""
    opcoes = [str(n) for n in nomes]
    if not opcoes:
        st.session_state.pop(key, None)
        msg_sem_dados("Nenhuma amostra disponível para seleção.")
        return []
    if key in st.session_state:
        val_ss = st.session_state[key]
        if isinstance(val_ss, (list, tuple)):
            filtrada = [str(x) for x in val_ss if str(x) in opcoes]
            if filtrada != list(val_ss):
                st.session_state[key] = filtrada
        else:
            st.session_state.pop(key, None)
    marcadas_padrao = [p for p in (padrao if padrao is not None else opcoes) if p in opcoes]
    alvo = container if container is not None else st
    if key in st.session_state:
        escolhidas = alvo.multiselect(rotulo, opcoes, key=key)
    else:
        escolhidas = alvo.multiselect(rotulo, opcoes, default=marcadas_padrao, key=key)
    if not escolhidas:
        msg_aviso("Selecione pelo menos uma amostra.")
    return list(escolhidas)


def linha_metricas(
    itens: Sequence[Tuple[str, Any]],
    usar_virgula: bool = True,
    casas: int = 4,
    container: Any = None,
    vertical: bool = False,
) -> None:
    """
    Conjunto de st.metric (lado a lado, ou empilhados com vertical=True, bom para colunas estreitas).
    Valores float/np.floating passam por fmt_num() (vírgula ABNT ou ponto); inteiros e textos são exibidos como estão.
    """
    if not itens:
        return
    alvo = container if container is not None else st
    destinos = [alvo] * len(itens) if vertical else list(alvo.columns(len(itens)))
    for destino, (rotulo, valor) in zip(destinos, itens):
        if isinstance(valor, (float, np.floating)):
            texto = fmt_num(float(valor), casas, usar_virgula)
        else:
            texto = str(valor)
        destino.metric(rotulo, texto)


def nova_figura_origin(
    cfg_plot: dict,
    xlabel: str = "",
    ylabel: str = "",
    *,
    log_x: bool = False,
    log_y: bool = False,
    dpi: int = 150,
    labelpad: int = 6,
) -> Tuple[Figure, Axes]:
    """
    Cria (fig, ax) com as dimensões globais da barra lateral, rótulos nas fontes escolhidas e o estilo Origin
    aplicado por core.plotting.aplicar_estilo_origin. O add-on só plota; use legenda_origin() e
    plt.close(fig) ao final. `labelpad` permite reproduzir o afastamento de rótulo de add-ons já existentes.
    """
    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.5))),
        dpi=dpi,
    )
    try:
        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        aplicar_estilo_origin(ax, cfg_plot, log_x=log_x, log_y=log_y)
        fonte = int(cfg_plot.get("font_labels", 12))
        font_family = str(cfg_plot.get("font_family", "sans-serif") or "sans-serif")
        ax.set_xlabel(xlabel, fontsize=fonte, labelpad=labelpad, fontfamily=font_family)
        ax.set_ylabel(ylabel, fontsize=fonte, labelpad=labelpad, fontfamily=font_family)
        return fig, ax
    except Exception:
        plt.close(fig)
        raise


def _detectar_eixo_twinx(ax: Axes) -> Optional[Axes]:
    """Retorna o eixo irmão `twinx` (eixo Y à direita na mesma posição) se existir."""
    fig = getattr(ax, "figure", None)
    if fig is None or not hasattr(fig, "axes"):
        return None
    try:
        shared_x = set(ax.get_shared_x_axes().get_siblings(ax))
    except Exception:
        shared_x = set()
    try:
        pos_ax = ax.get_position().bounds
    except Exception:
        pos_ax = None

    for outro in fig.axes:
        if outro is ax:
            continue
        if outro.yaxis.get_label_position() != "right":
            continue
        mesma_pos = False
        try:
            ss_a, ss_b = ax.get_subplotspec(), outro.get_subplotspec()
            if ss_a is not None and ss_b is not None:
                mesma_pos = bool(ss_a == ss_b)
        except Exception:
            pass
        if not mesma_pos and pos_ax is not None:
            try:
                pos_b = outro.get_position().bounds
                mesma_pos = all(abs(x - y) < 1e-3 for x, y in zip(pos_ax, pos_b))
            except Exception:
                mesma_pos = False
        if mesma_pos or (outro in shared_x and pos_ax is not None):
            return outro
    return None


def legenda_origin(ax: Axes, cfg_plot: dict, loc: str = "best", **kwargs: Any) -> Any:
    """
    Legenda no padrão Origin (moldura preta fina, sem cantos arredondados).
    Respeita `cfg_plot.get("legend_mode", "interna")`:
      - `"interna"`: comportamento padrão interno ao eixo
      - `"fora_direita"`, `"fora_acima"`, `"fora_abaixo"`: posiciona fora sem comprimir o gráfico
      - `"ocultar"`: oculta a legenda no eixo (preservando entradas para legenda isolada)
    Retorna None se não há rótulos ou quando ocultada.
    """
    cfg_ef = cfg_plot or {}
    params_in = dict(kwargs)
    if "handles" in params_in and params_in["handles"] is not None:
        raw_h = list(params_in["handles"])
        if "labels" in params_in and params_in["labels"] is not None:
            raw_l = [str(x) for x in params_in["labels"]]
        else:
            raw_l = [str(getattr(h, "get_label", lambda: "")() or "") for h in raw_h]
        ax._lab_suite_legend_entries = (raw_h, raw_l)
    else:
        raw_h, raw_l = ax.get_legend_handles_labels()

    if not raw_h:
        return None

    modo = normalizar_modo_legenda(cfg_ef.get("legend_mode"))
    fig = getattr(ax, "figure", None)

    if modo == "ocultar":
        leg_ant = ax.get_legend()
        if leg_ant is not None:
            leg_ant.remove()
        if fig is not None and hasattr(fig, "_lab_suite_base_figsize"):
            exp_map = getattr(fig, "_lab_suite_legend_expansions", {})
            if isinstance(exp_map, dict) and id(ax) in exp_map:
                exp_map[id(ax)] = (0.0, 0.0)
                base_w, base_h = fig._lab_suite_base_figsize
                total_ew = max((v[0] for v in exp_map.values()), default=0.0)
                total_eh = max((v[1] for v in exp_map.values()), default=0.0)
                fig.set_size_inches(base_w + total_ew, base_h + total_eh, forward=True)
        return None

    params: Dict[str, Any] = dict(
        loc=loc,
        frameon=True,
        fancybox=False,
        edgecolor="black",
        fontsize=int(cfg_ef.get("font_legend", 10)),
    )
    params.update(params_in)

    if modo == "interna":
        leg = ax.legend(**params)
        leg.get_frame().set_linewidth(0.9)
        return leg

    # Modos externos: expande o figsize proporcionalmente sem encolher a área do gráfico
    labels_vis = [
        str(l).strip() for l in raw_l if str(l or "").strip() and not str(l).strip().startswith("_")
    ] or [str(l) for l in raw_l]
    n_itens = max(1, len(labels_vis))
    max_chars = max((len(lbl) for lbl in labels_vis), default=8)
    font_leg = max(6, int(params.get("fontsize", 10)))
    item_w_in = max(1.15, min(4.2, 0.72 + max_chars * font_leg * 0.0085))
    row_h_in = max(0.24, font_leg * 0.030)

    if fig is not None:
        if not hasattr(fig, "_lab_suite_base_figsize"):
            sz = fig.get_size_inches()
            fig._lab_suite_base_figsize = (float(sz[0]), float(sz[1]))
        base_w, base_h = fig._lab_suite_base_figsize
        exp_map = getattr(fig, "_lab_suite_legend_expansions", None)
        if not isinstance(exp_map, dict):
            exp_map = {}
            fig._lab_suite_legend_expansions = exp_map
    else:
        base_w, base_h = float(cfg_ef.get("fig_w", 7.8)), float(cfg_ef.get("fig_h", 5.5))
        exp_map = {}

    extra_w = 0.0
    extra_h = 0.0

    if modo == "fora_direita":
        ncol_eff = max(1, int(params.get("ncol", 1) or 1))
        ax_twin = _detectar_eixo_twinx(ax)
        dx_twinx = 0.0
        if ax_twin is not None:
            dx_twinx = 0.14 if bool(ax_twin.get_ylabel().strip()) else 0.09
        extra_w = max(1.6, min(5.5, ncol_eff * item_w_in + (0.95 if ax_twin is not None else 0.45)))
        params["loc"] = "upper left"
        params["bbox_to_anchor"] = (1.02 + dx_twinx, 1.0)
        params.setdefault("borderaxespad", 0.0)
    elif modo == "fora_acima":
        if "ncol" not in params:
            ncol_auto = max(1, min(4, n_itens, int(max(1.0, (base_w - 0.6) // max(item_w_in, 1.0)))))
            params["ncol"] = ncol_auto
        else:
            ncol_auto = max(1, int(params["ncol"]))
        n_rows = math.ceil(n_itens / ncol_auto)
        tem_titulo = bool((ax.get_title() or "").strip())
        extra_h = max(0.55, min(3.5, n_rows * row_h_in + (0.65 if tem_titulo else 0.35)))
        params["loc"] = "lower center"
        params["bbox_to_anchor"] = (0.5, 1.13 if tem_titulo else 1.04)
        params.setdefault("borderaxespad", 0.0)
    elif modo == "fora_abaixo":
        if "ncol" not in params:
            ncol_auto = max(1, min(4, n_itens, int(max(1.0, (base_w - 0.6) // max(item_w_in, 1.0)))))
            params["ncol"] = ncol_auto
        else:
            ncol_auto = max(1, int(params["ncol"]))
        n_rows = math.ceil(n_itens / ncol_auto)
        tem_xlabel = bool((ax.get_xlabel() or "").strip())
        gap_in = 0.52 if tem_xlabel else 0.28
        extra_h = max(0.55, min(3.5, n_rows * row_h_in + gap_in + 0.2))
        params["loc"] = "upper center"
        params["bbox_to_anchor"] = (0.5, -(gap_in / max(base_h, 2.5)))
        params.setdefault("borderaxespad", 0.0)

    if fig is not None:
        exp_map[id(ax)] = (extra_w, extra_h)
        total_ew = max((v[0] for v in exp_map.values()), default=0.0)
        total_eh = max((v[1] for v in exp_map.values()), default=0.0)
        fig.set_size_inches(base_w + total_ew, base_h + total_eh, forward=True)

    leg = ax.legend(**params)
    leg.get_frame().set_linewidth(0.9)
    return leg


def bloco_exportacao(
    fig: Optional[Figure],
    df: Optional[pd.DataFrame],
    nome_base: str,
    cfg_plot: dict,
    key_prefix: str,
) -> None:
    """Botões de download da figura (formato/DPI globais) e do CSV (padrão Internacional ou Excel BR)."""
    if fig is not None:
        botao_download_figura(fig, f"Grafico_{nome_base}", cfg_plot, key_prefix)
    if df is not None and not df.empty:
        botao_download_csv(df, f"Dados_{nome_base}", cfg_plot, key_prefix)


# ==============================================================================
# 5. REGISTRO DE RESULTADOS (core/resultados.py) PADRONIZADO PARA OS ADD-ONS
# ==============================================================================
@dataclass
class _ItemResultado:
    amostra: str
    metricas: Dict[str, Any]
    unidades: Dict[str, str]
    meta: Dict[str, Any]
    desambiguar: Optional[str] = None


@dataclass
class ColetorResultados:
    """
    Acumula os resultados calculados em UMA execução de render() e os publica no registro central ao final.

    Política "espelho" (a mesma do Add-on 03): o registro de (técnica, origem) passa a conter exatamente as
    amostras coletadas nesta execução. Arquivo removido, seleção desmarcada, legenda renomeada ou retorno
    antecipado do add-on (sem dados) limpam o que ficou obsoleto; nada precisa ser removido à mão.
    Cada amostra é registrada com substituir=True, então o registro sempre reflete a análise exibida
    (sem métricas de um modo de análise anterior). Repetir o mesmo conteúdo é inalterado (idempotente).
    """

    tecnica: str
    origem: str
    cfg_plot: Optional[dict] = None
    key_prefix: str = "reg"
    exibir_painel: bool = True
    publicados: List[str] = field(default_factory=list)
    erro: Optional[str] = None
    _itens: List[_ItemResultado] = field(default_factory=list)

    def adicionar(
        self,
        amostra: str,
        metricas: Dict[str, Any],
        *,
        unidades: Optional[Dict[str, str]] = None,
        meta: Optional[Dict[str, Any]] = None,
        desambiguar: Optional[str] = None,
    ) -> None:
        """
        Coleta o resultado de uma amostra. `unidades` pode listar métricas ausentes neste modo de análise
        (são ignoradas). Se duas amostras coletadas tiverem o mesmo nome, ambas ganham ' [desambiguar]'
        (ex.: o nome do arquivo) para nenhuma sobrescrever a outra.
        """
        nome = str(amostra).strip() or NOME_AMOSTRA_PADRAO
        dados = dict(metricas)
        unid = {k: v for k, v in (unidades or {}).items() if k in dados}
        self._itens.append(_ItemResultado(nome, dados, unid, dict(meta or {}), desambiguar))

    def _nomes_efetivos(self) -> List[str]:
        contagem = Counter(item.amostra for item in self._itens)
        usados: set = set()
        nomes: List[str] = []
        for item in self._itens:
            nome = item.amostra
            if contagem[nome] > 1 and item.desambiguar:
                nome = f"{nome} [{item.desambiguar}]"
            base, k = nome, 2
            while nome in usados:
                nome = f"{base} ({k})"
                k += 1
            usados.add(nome)
            nomes.append(nome)
        return nomes

    def publicar(self) -> int:
        """Grava as amostras coletadas, remove as obsoletas e mostra o painel. Nunca levanta exceção."""
        try:
            nomes = self._nomes_efetivos()
            for nome, item in zip(nomes, self._itens):
                registro_central.registrar(
                    nome,
                    self.tecnica,
                    item.metricas,
                    unidades=item.unidades,
                    meta=item.meta,
                    origem=self.origem,
                    substituir=True,
                )
            registro_central.sincronizar(self.tecnica, self.origem, nomes)
            self.publicados = nomes
        except Exception as exc:
            self.erro = str(exc)
            st.caption(f"⚠️ Registro central de resultados indisponível: {exc}")
            return 0

        if self.publicados and self.exibir_painel:
            self._painel()
        return len(self.publicados)

    def _painel(self) -> None:
        with st.expander(f"📌 Registro Central de Resultados — {self.tecnica} ({len(self.publicados)})", expanded=False):
            df = registro_central.para_dataframe("por_registro", tecnica=self.tecnica, origem=self.origem)
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.caption(
                "Valores em unidades SI/do instrumento, compartilhados com as demais abas e com o relatório "
                "consolidado. O registro espelha a análise exibida e se atualiza sozinho."
            )
            if self.cfg_plot is not None:
                botao_download_csv(
                    df,
                    f"Registro_Resultados_{self.tecnica}",
                    self.cfg_plot,
                    chave(self.key_prefix, "registro"),
                    label="📊 Baixar Registro de Resultados (.CSV)",
                )


@contextmanager
def sessao_resultados(
    tecnica: str,
    origem: str,
    cfg_plot: Optional[dict] = None,
    key_prefix: str = "reg",
    exibir_painel: bool = True,
) -> Iterator[ColetorResultados]:
    """
    Envolve o corpo de render(): o add-on chama `coletor.adicionar(...)` onde calcula as métricas e a publicação
    acontece UMA vez, no fim — inclusive quando o corpo sai cedo por falta de dados (registro espelhado vazio).

        def render(cfg_plot):
            with sessao_resultados(TEC_IV, "addon_iv_dc", cfg_plot, "iv") as coletor:
                _render_corpo(cfg_plot, coletor)
    """
    coletor = ColetorResultados(tecnica, origem, cfg_plot, key_prefix, exibir_painel)
    falhou = False
    try:
        yield coletor
    except BaseException:
        falhou = True
        raise
    finally:
        if not falhou:
            coletor.publicar()


# ==============================================================================
# 6. CONTROLE REUTILIZÁVEL DE ORDEM, LEGENDAS E CORES POR SÉRIE
# ==============================================================================
_RE_COR_HEX_SERIE = re.compile(r"^#[0-9a-fA-F]{6}$")


def _normalizar_cor_hex_serie(cor: Any) -> Optional[str]:
    """Normaliza `#RRGGBB` para maiúsculas se válido; retorna `None` caso contrário."""
    if isinstance(cor, str):
        limpo = cor.strip()
        if _RE_COR_HEX_SERIE.fullmatch(limpo):
            return limpo.upper()
    return None


def _resolver_paleta_series(
    cfg_plot: Optional[Mapping[str, Any]],
    paleta_padrao: Optional[Sequence[str]] = None,
) -> Tuple[str, ...]:
    """Resolve tupla de cores `#RRGGBB` válidas a partir de `paleta_padrao` ou `cfg_plot`."""
    if paleta_padrao:
        validas = tuple(
            c_norm
            for c_norm in (_normalizar_cor_hex_serie(c) for c in paleta_padrao)
            if c_norm is not None
        )
        if validas:
            return validas
    if cfg_plot:
        pal_cfg = cfg_plot.get("palette")
        if isinstance(pal_cfg, (list, tuple)):
            validas = tuple(
                c_norm
                for c_norm in (_normalizar_cor_hex_serie(c) for c in pal_cfg)
                if c_norm is not None
            )
            if validas:
                return validas
        pal_id = cfg_plot.get("palette_id")
        if isinstance(pal_id, str) and pal_id in PALETAS_CORES:
            return tuple(c.upper() for c in PALETAS_CORES[pal_id])
    return tuple(c.upper() for c in PALETAS_CORES["origin_classico"])


def sincronizar_ordem_series(
    ordem_atual: Sequence[str],
    nomes_atuais: Sequence[str],
) -> List[str]:
    """
    Preserva a ordem escolhida pelo usuário para séries que continuam presentes,
    remove as que saíram e anexa novas séries ao final (sem duplicatas nem vazios).
    """
    atuais_unicos: List[str] = []
    vistos_atuais: set[str] = set()
    for nome in nomes_atuais or ():
        s = str(nome or "").strip()
        if s and s not in vistos_atuais:
            vistos_atuais.add(s)
            atuais_unicos.append(s)

    if not atuais_unicos:
        return []

    saida: List[str] = []
    vistos_saida: set[str] = set()
    for nome in ordem_atual or ():
        s = str(nome or "").strip()
        if s in vistos_atuais and s not in vistos_saida:
            vistos_saida.add(s)
            saida.append(s)

    for s in atuais_unicos:
        if s not in vistos_saida:
            vistos_saida.add(s)
            saida.append(s)
    return saida


def mover_serie(
    ordem: Sequence[str],
    indice: int,
    direcao: int,
) -> List[str]:
    """Move o item de `indice` por `direcao` (`-1` sobe, `+1` desce) respeitando limites."""
    lista = [str(x) for x in (ordem or ())]
    if not lista:
        return lista
    idx = int(indice)
    delta = int(direcao)
    if delta == 0 or idx < 0 or idx >= len(lista):
        return lista
    alvo = idx + delta
    if alvo < 0 or alvo >= len(lista):
        return lista
    item = lista.pop(idx)
    lista.insert(alvo, item)
    return lista


def resolver_config_series(
    nomes_ordenados: Sequence[str],
    rotulos_custom: Optional[Mapping[str, Any]],
    cores_custom: Optional[Mapping[str, Any]],
    paleta: Sequence[str],
) -> List[Dict[str, str]]:
    """
    Monta lista ordenada de dicts `{"nome_original", "rotulo", "cor"}`:
      - `rotulo` vazio/inválido recai no `nome_original`
      - `cor` ausente ou inválida recai na cor da posição atual em `paleta`
    """
    pal_ef = _resolver_paleta_series(None, paleta)
    rot_map = rotulos_custom if isinstance(rotulos_custom, Mapping) else {}
    cor_map = cores_custom if isinstance(cores_custom, Mapping) else {}

    nomes_unicos = sincronizar_ordem_series((), nomes_ordenados)
    resultado: List[Dict[str, str]] = []
    for idx, nome in enumerate(nomes_unicos):
        rot_raw = rot_map.get(nome)
        rotulo = str(rot_raw).strip() if rot_raw is not None else ""
        if not rotulo:
            rotulo = nome

        cor_norm = _normalizar_cor_hex_serie(cor_map.get(nome))
        cor = cor_norm if cor_norm is not None else pal_ef[idx % len(pal_ef)]
        resultado.append(
            {
                "nome_original": nome,
                "rotulo": rotulo,
                "cor": cor,
            }
        )
    return resultado


def sanitizar_preset_series(
    rotulos_preset: Optional[Mapping[str, Any]],
    cores_preset: Optional[Mapping[str, Any]],
) -> Dict[str, Dict[str, str]]:
    """
    Normaliza um preset de séries em dicionário JSON-safe `{"rotulos": ..., "cores": ...}`
    contendo apenas chaves/rótulos não vazios e cores hex `#RRGGBB` válidas em maiúsculas.
    """
    rotulos_limpos: Dict[str, str] = {}
    if isinstance(rotulos_preset, Mapping):
        for k_raw, v_raw in rotulos_preset.items():
            if k_raw is None or v_raw is None:
                continue
            k_limpo = str(k_raw).strip()
            v_limpo = str(v_raw).strip()
            if k_limpo and v_limpo:
                rotulos_limpos[k_limpo] = v_limpo

    cores_limpas: Dict[str, str] = {}
    if isinstance(cores_preset, Mapping):
        for k_raw, c_raw in cores_preset.items():
            if k_raw is None:
                continue
            k_limpo = str(k_raw).strip()
            cor_norm = _normalizar_cor_hex_serie(c_raw)
            if k_limpo and cor_norm is not None:
                cores_limpas[k_limpo] = cor_norm

    return {"rotulos": rotulos_limpos, "cores": cores_limpas}


def aplicar_preset_series(
    nomes_ordenados: Sequence[str],
    rotulos_preset: Optional[Mapping[str, Any]],
    cores_preset: Optional[Mapping[str, Any]],
    paleta: Sequence[str],
) -> List[Dict[str, str]]:
    """
    Aplica um preset de rótulos e cores sobre `nomes_ordenados` sem mutar entradas,
    com fallback seguro para rótulos vazios/ausentes e cores inválidas/ausentes.
    """
    limpo = sanitizar_preset_series(rotulos_preset, cores_preset)
    return resolver_config_series(nomes_ordenados, limpo["rotulos"], limpo["cores"], paleta)


def extrair_mapas_preset_series(
    nomes_ordenados: Sequence[str],
    rotulos_preset: Optional[Mapping[str, Any]],
    cores_preset: Optional[Mapping[str, Any]],
    paleta: Sequence[str],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Extrai `(rotulos_estado, cores_estado)` filtrados para `nomes_ordenados` mantendo
    a equivalência exata com `aplicar_preset_series(...)`.
    """
    _ = _resolver_paleta_series(None, paleta)
    nomes_unicos = sincronizar_ordem_series((), nomes_ordenados)
    limpo = sanitizar_preset_series(rotulos_preset, cores_preset)

    rotulos_estado = {
        nome: limpo["rotulos"][nome]
        for nome in nomes_unicos
        if nome in limpo["rotulos"] and limpo["rotulos"][nome] != nome
    }
    cores_estado = {
        nome: limpo["cores"][nome]
        for nome in nomes_unicos
        if nome in limpo["cores"]
    }
    return rotulos_estado, cores_estado


def _tag_serie(nome: str) -> str:
    return f"{zlib.crc32(nome.encode('utf-8')) & 0xFFFFFFFF:08x}"


def limpar_estado_controle_series(
    key_prefix: str,
    estado: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Remove todo o estado de controle de séries associado a `key_prefix`."""
    st_state = st.session_state if estado is None else estado
    pref = str(key_prefix).strip() or "series"
    removidas = 0
    for chave_fixa in (
        f"{pref}_series_ordem",
        f"{pref}_series_rotulos",
        f"{pref}_series_cores",
        f"{pref}_series_rev",
    ):
        if chave_fixa in st_state:
            del st_state[chave_fixa]
            removidas += 1

    pref_ser = f"{pref}_ser_"
    for k in list(st_state.keys()):
        if isinstance(k, str) and k.startswith(pref_ser):
            del st_state[k]
            removidas += 1
    return removidas


def _podar_chaves_revisao_series(
    st_state: MutableMapping[str, Any],
    pref: str,
    rev_antiga: int,
) -> int:
    """Remove chaves de widgets da revisão anterior após reordenação ou reset."""
    pref_ser = f"{pref}_ser_"
    sufixo_rev = f"_{int(rev_antiga)}"
    removidas = 0
    for k in list(st_state.keys()):
        if isinstance(k, str) and k.startswith(pref_ser) and k.endswith(sufixo_rev):
            del st_state[k]
            removidas += 1
    return removidas


def _podar_chaves_orfas_series(
    st_state: MutableMapping[str, Any],
    pref: str,
    rev_atual: int,
    tags_ativas: set[str],
    *,
    pal_sig: Optional[str] = None,
) -> int:
    """Remove chaves de revisões anteriores, séries removidas ou paletas de cor obsoletas."""
    pref_ser = f"{pref}_ser_"
    rev_i = int(rev_atual)
    sufixo_rev = f"_{rev_i}"
    prefixos_tag = (
        f"{pref}_ser_lbl_",
        f"{pref}_ser_cor_",
        f"{pref}_ser_up_",
        f"{pref}_ser_dn_",
    )
    pref_cor = f"{pref}_ser_cor_"
    removidas = 0
    for k in list(st_state.keys()):
        if not isinstance(k, str) or not k.startswith(pref_ser):
            continue
        if not k.endswith(sufixo_rev):
            del st_state[k]
            removidas += 1
            continue
        for p_tag in prefixos_tag:
            if k.startswith(p_tag):
                resto = k[len(p_tag) :]
                tag = resto.split("_", 1)[0]
                if tag not in tags_ativas:
                    del st_state[k]
                    removidas += 1
                elif p_tag == pref_cor and pal_sig is not None:
                    esperado = f"{tag}_{pal_sig}_{rev_i}"
                    if resto != esperado:
                        del st_state[k]
                        removidas += 1
                break
    return removidas


def _sanitizar_mapa_presets_series(presets_raw: Any) -> Dict[str, Dict[str, Dict[str, str]]]:
    """Normaliza um dicionário `{nome_preset: {'rotulos': ..., 'cores': ...}}`."""
    presets_salvos: Dict[str, Dict[str, Dict[str, str]]] = {}
    if isinstance(presets_raw, Mapping):
        for nome_p, cfg_p in presets_raw.items():
            nome_limpo = str(nome_p or "").strip()
            if nome_limpo and isinstance(cfg_p, Mapping):
                rot_p = cfg_p.get("rotulos")
                cor_p = cfg_p.get("cores")
                presets_salvos[nome_limpo] = sanitizar_preset_series(
                    rot_p if isinstance(rot_p, Mapping) else None,
                    cor_p if isinstance(cor_p, Mapping) else None,
                )
    return presets_salvos


def render_controle_series(
    nomes_originais: Sequence[str],
    cfg_plot: Mapping[str, Any],
    key_prefix: str,
    *,
    titulo: str = "🎨 Ordem, Legendas e Cores das Séries",
    paleta_padrao: Optional[Sequence[str]] = None,
    estado: Optional[MutableMapping[str, Any]] = None,
) -> List[Dict[str, str]]:
    """
    Renderiza um expander compacto para reordenar séries (`⬆️`/`⬇️`), editar rótulos
    de legenda e escolher cores individuais, armazenando apenas primitivos em `session_state`.
    """
    st_state = st.session_state if estado is None else estado
    pref = str(key_prefix).strip() or "series"

    nomes_unicos = sincronizar_ordem_series((), nomes_originais)
    if not nomes_unicos:
        limpar_estado_controle_series(pref, estado=st_state)
        return []

    k_ordem = f"{pref}_series_ordem"
    k_rotulos = f"{pref}_series_rotulos"
    k_cores = f"{pref}_series_cores"
    k_rev = f"{pref}_series_rev"
    k_presets = f"{pref}_presets_series"

    ordem = sincronizar_ordem_series(st_state.get(k_ordem, ()), nomes_unicos)
    st_state[k_ordem] = ordem
    set_ativos = set(ordem)

    rot_atual_map = st_state.get(k_rotulos)
    rotulos_limpos = (
        {str(k): str(v) for k, v in rot_atual_map.items() if str(k) in set_ativos and str(v).strip()}
        if isinstance(rot_atual_map, Mapping)
        else {}
    )
    st_state[k_rotulos] = rotulos_limpos

    cor_atual_map = st_state.get(k_cores)
    cores_limpas = {
        str(k): cor_norm
        for k, v in (cor_atual_map.items() if isinstance(cor_atual_map, Mapping) else ())
        if str(k) in set_ativos
        for cor_norm in (_normalizar_cor_hex_serie(v),)
        if cor_norm is not None
    }
    st_state[k_cores] = cores_limpas

    rev = int(st_state.get(k_rev, 0) or 0)
    st_state[k_rev] = rev

    paleta = _resolver_paleta_series(cfg_plot, paleta_padrao)
    pal_sig = f"{zlib.crc32('|'.join(paleta).encode('utf-8')) & 0xFFFFFFFF:08x}"
    _podar_chaves_orfas_series(
        st_state,
        pref,
        rev,
        {_tag_serie(n) for n in ordem},
        pal_sig=pal_sig,
    )

    presets_salvos = _sanitizar_mapa_presets_series(st_state.get(k_presets))

    def _ao_mover(idx_alvo: int, direcao: int) -> None:
        ord_cur = list(st_state.get(k_ordem, ()))
        nova_ord = mover_serie(ord_cur, idx_alvo, direcao)
        if nova_ord != ord_cur:
            st_state[k_ordem] = nova_ord
            rev_ant = int(st_state.get(k_rev, 0) or 0)
            st_state[k_rev] = rev_ant + 1
            _podar_chaves_revisao_series(st_state, pref, rev_ant)

    def _ao_editar_rotulo(nome_item: str, key_widget: str) -> None:
        txt = str(st_state.get(key_widget, "") or "").strip()
        mapa = dict(st_state.get(k_rotulos) or {})
        if txt and txt != nome_item:
            mapa[nome_item] = txt
        else:
            mapa.pop(nome_item, None)
        st_state[k_rotulos] = mapa

    def _ao_editar_cor(nome_item: str, cor_paleta_pos: str, key_widget: str) -> None:
        nova_cor = _normalizar_cor_hex_serie(st_state.get(key_widget))
        mapa = dict(st_state.get(k_cores) or {})
        if nova_cor is not None and nova_cor != cor_paleta_pos.upper():
            mapa[nome_item] = nova_cor
        else:
            mapa.pop(nome_item, None)
        st_state[k_cores] = mapa

    def _ao_restaurar() -> None:
        st_state[k_ordem] = list(nomes_unicos)
        st_state[k_rotulos] = {}
        st_state[k_cores] = {}
        rev_ant = int(st_state.get(k_rev, 0) or 0)
        st_state[k_rev] = rev_ant + 1
        _podar_chaves_revisao_series(st_state, pref, rev_ant)

    def _ao_salvar_preset(key_input: str) -> None:
        nome_p = str(st_state.get(key_input, "") or "").strip()
        if not nome_p:
            return
        ord_cur = list(st_state.get(k_ordem) or ordem)
        cfg_cur = resolver_config_series(ord_cur, st_state.get(k_rotulos), st_state.get(k_cores), paleta)
        rot_salvar = {
            item["nome_original"]: item["rotulo"]
            for item in cfg_cur
            if item["rotulo"] != item["nome_original"]
        }
        cor_salvar = {item["nome_original"]: item["cor"] for item in cfg_cur}
        mapa_p = _sanitizar_mapa_presets_series(st_state.get(k_presets))
        mapa_p[nome_p] = sanitizar_preset_series(rot_salvar, cor_salvar)
        st_state[k_presets] = mapa_p
        st_state.pop(key_input, None)

    def _ao_aplicar_preset(key_select: str) -> None:
        nome_p = str(st_state.get(key_select, "") or "").strip()
        mapa_raw = st_state.get(k_presets)
        if not nome_p or not isinstance(mapa_raw, Mapping):
            return
        preset_p = mapa_raw.get(nome_p)
        if not isinstance(preset_p, Mapping):
            return
        ord_cur = list(st_state.get(k_ordem) or ordem)
        rot_p = preset_p.get("rotulos")
        cor_p = preset_p.get("cores")
        rot_novos, cor_novas = extrair_mapas_preset_series(
            ord_cur,
            rot_p if isinstance(rot_p, Mapping) else None,
            cor_p if isinstance(cor_p, Mapping) else None,
            paleta,
        )
        st_state[k_rotulos] = rot_novos
        st_state[k_cores] = cor_novas
        rev_ant = int(st_state.get(k_rev, 0) or 0)
        st_state[k_rev] = rev_ant + 1
        _podar_chaves_revisao_series(st_state, pref, rev_ant)

    def _ao_excluir_preset(key_select: str) -> None:
        nome_p = str(st_state.get(key_select, "") or "").strip()
        mapa_raw = st_state.get(k_presets)
        if not nome_p or not isinstance(mapa_raw, Mapping):
            return
        mapa_p = dict(mapa_raw)
        if nome_p in mapa_p:
            del mapa_p[nome_p]
        if mapa_p:
            st_state[k_presets] = mapa_p
        else:
            st_state.pop(k_presets, None)
        st_state.pop(key_select, None)

    with st.expander(titulo, expanded=False):
        st.caption(
            "Reordene as séries (⬆️/⬇️), personalize os rótulos da legenda ou escolha cores individuais."
        )
        for idx, nome in enumerate(ordem):
            cor_pal = paleta[idx % len(paleta)]
            cor_atual = cores_limpas.get(nome) or cor_pal
            rotulo_atual = rotulos_limpos.get(nome) or nome
            tag = _tag_serie(nome)

            key_lbl = f"{pref}_ser_lbl_{tag}_{rev}"
            key_cor = f"{pref}_ser_cor_{tag}_{pal_sig}_{rev}"

            c_up, c_dn, c_lbl, c_cor = st.columns([0.42, 0.42, 2.8, 0.9])
            c_up.button(
                "⬆️",
                key=f"{pref}_ser_up_{tag}_{rev}",
                disabled=(idx == 0),
                use_container_width=True,
                on_click=_ao_mover,
                args=(idx, -1),
                help="Mover série para cima",
            )
            c_dn.button(
                "⬇️",
                key=f"{pref}_ser_dn_{tag}_{rev}",
                disabled=(idx == len(ordem) - 1),
                use_container_width=True,
                on_click=_ao_mover,
                args=(idx, 1),
                help="Mover série para baixo",
            )
            c_lbl.text_input(
                f"Rótulo série #{idx + 1}",
                value=rotulo_atual,
                key=key_lbl,
                on_change=_ao_editar_rotulo,
                args=(nome, key_lbl),
                label_visibility="collapsed",
                placeholder=nome,
            )
            c_cor.color_picker(
                f"Cor série #{idx + 1}",
                value=cor_atual,
                key=key_cor,
                on_change=_ao_editar_cor,
                args=(nome, cor_pal, key_cor),
                label_visibility="collapsed",
            )

        st.button(
            "↺ Restaurar ordem e cores padrão",
            key=f"{pref}_ser_reset_{rev}",
            on_click=_ao_restaurar,
            use_container_width=True,
        )

        st.caption("Presets de rótulos e cores (salvos nesta sessão para este módulo):")
        key_preset_nome = f"{pref}_ser_preset_nome_{rev}"
        cp_in, cp_save = st.columns([2.8, 1.1])
        cp_in.text_input(
            "Nome do preset de séries",
            value="",
            key=key_preset_nome,
            label_visibility="collapsed",
            placeholder="Nome do preset (ex.: Artigo Nature)",
        )
        cp_save.button(
            "💾 Salvar preset",
            key=f"{pref}_ser_preset_save_{rev}",
            on_click=_ao_salvar_preset,
            args=(key_preset_nome,),
            use_container_width=True,
            help="Salva os rótulos e cores atuais para reutilizar neste módulo",
        )

        if presets_salvos:
            opcoes_presets = list(presets_salvos.keys())
            key_preset_sel = f"{pref}_ser_preset_sel_{rev}"
            if key_preset_sel in st_state and st_state[key_preset_sel] not in opcoes_presets:
                st_state.pop(key_preset_sel, None)
            cp_sel, cp_ap, cp_del = st.columns([2.2, 1.0, 0.7])
            cp_sel.selectbox(
                "Preset salvo de séries",
                options=opcoes_presets,
                index=0,
                key=key_preset_sel,
                label_visibility="collapsed",
            )
            cp_ap.button(
                "✅ Aplicar",
                key=f"{pref}_ser_preset_apply_{rev}",
                on_click=_ao_aplicar_preset,
                args=(key_preset_sel,),
                use_container_width=True,
                help="Aplicar rótulos e cores do preset selecionado",
            )
            cp_del.button(
                "🗑️",
                key=f"{pref}_ser_preset_del_{rev}",
                on_click=_ao_excluir_preset,
                args=(key_preset_sel,),
                use_container_width=True,
                help="Excluir preset selecionado",
            )

    return resolver_config_series(ordem, st_state[k_rotulos], st_state[k_cores], paleta)


def _aceita_parametro(fn: Callable[..., Any], nome: str) -> bool:
    """Verifica se `fn` aceita um argumento nomeado `nome` ou `**kwargs`."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return nome in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def seletor_abas_lazy(
    opcoes: Sequence[str],
    key: str,
    *,
    label: str = "Seção",
    format_func: Optional[Callable[[str], str]] = None,
    estado: Optional[MutableMapping[str, Any]] = None,
    wrap: bool = True,
) -> str:
    """
    Renderiza um seletor horizontal compacto (`st.segmented_control` com fallback
    para `st.radio(..., horizontal=True)`) garantindo retorno válido para execução
    *lazy* apenas da sub-aba ativa.
    """
    lista = [str(op) for op in opcoes]
    if not lista:
        raise ValueError("`opcoes` não pode ser vazio em `seletor_abas_lazy`.")

    alvo = st.session_state if estado is None else estado
    chave_ultima = f"__{key}_ultima"

    atual = alvo.get(key)
    ultima = alvo.get(chave_ultima)
    if atual not in lista:
        if atual is None and ultima in lista:
            alvo[key] = ultima
        else:
            alvo[key] = lista[0]
    padrao = str(alvo[key])
    alvo[chave_ultima] = padrao

    em_ss_real = (alvo is st.session_state) and (key in st.session_state)

    seg_fn = getattr(st, "segmented_control", None)
    if callable(seg_fn):
        kwargs: Dict[str, Any] = {"key": key}
        if _aceita_parametro(seg_fn, "selection_mode"):
            kwargs["selection_mode"] = "single"
        if _aceita_parametro(seg_fn, "required"):
            kwargs["required"] = True
        if _aceita_parametro(seg_fn, "label_visibility"):
            kwargs["label_visibility"] = "collapsed"
        if _aceita_parametro(seg_fn, "wrap"):
            kwargs["wrap"] = wrap
        if format_func is not None and _aceita_parametro(seg_fn, "format_func"):
            kwargs["format_func"] = format_func
        if not em_ss_real and _aceita_parametro(seg_fn, "default"):
            kwargs["default"] = padrao
        escolha = seg_fn(label, lista, **kwargs)
    else:
        kwargs_radio: Dict[str, Any] = {
            "horizontal": True,
            "key": key,
            "label_visibility": "collapsed",
        }
        if format_func is not None and _aceita_parametro(st.radio, "format_func"):
            kwargs_radio["format_func"] = format_func
        if not em_ss_real and _aceita_parametro(st.radio, "index"):
            kwargs_radio["index"] = lista.index(padrao)
        escolha = st.radio(label, lista, **kwargs_radio)

    if escolha in lista:
        escolha_str = str(escolha)
        alvo[chave_ultima] = escolha_str
        return escolha_str
    return padrao
