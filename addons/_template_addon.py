# -*- coding: utf-8 -*-
"""
addons/_template_addon.py
Modelo oficial copiável para criação de novos módulos (Add-ons) na plataforma `lab-suite`.

Arquivos iniciados por `_` são ignorados automaticamente pelo carregador de `app.py`.
Para criar um novo módulo (ex.: transistores orgânicos, DSC, TGA, perfilometria, Hall):
  1. Copie este arquivo para `addons/addon_meu_modulo.py` (nome descritivo em snake_case,
     sem numeração fixa e sem `_` inicial), ou envie o `.py` pelo instalador da barra lateral em `app.py`.
  2. Mantenha o contrato obrigatório no topo do arquivo:
       - TITLE (str): nome exibido na aba
       - ICON  (str): ícone curto da aba
       - ORDER (int | float): ordem de exibição da aba (faixa livre `90`–`970`)
       - render(cfg_plot: dict) -> None: função principal de entrada
  3. Separe a lógica científica/física (funções puras testáveis no `pytest` sem
     Streamlit) da camada de interface (`_render_corpo` / `render`), mantendo
     compatibilidade total com `@st.fragment` (sem `st.sidebar` nem `st.rerun()`).
  4. Consulte `docs/CRIANDO_ADDONS.md` para o guia completo.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from core.addon_utils import (
    MetadadosArquivo,
    TabelaCarregada,
    aplicar_estilo_figura,
    editar_metadados_ui,
    executar_com_aviso_ui,
    exportar_resultados_zip,
    extrair_metadados_nome,
    ler_arquivos_flexiveis_ui,
    ler_tabela_flexivel,
    namespace_estado,
    render_botao_exportacao_zip,
    seletor_preset_ui,
    validar_colunas_tabela,
)
from core.plotting import botao_download_csv, fmt_num
from core.presets_export import cor_da_paleta, estilo_serie_cfg, nome_seguro_arquivo
from core.ui import (
    cabecalho_secao,
    linha_metricas,
    msg_aviso,
    msg_sem_dados,
    painel_entrada,
)

# ==============================================================================
# CONTRATO OBRIGATÓRIO DO ADD-ON (validado por app.py e tests/test_addon_contract.py)
# ==============================================================================
TITLE = "Template de Novo Módulo"
ICON = "🧩"
ORDER = 999


# ==============================================================================
# CAMADA 1: FUNÇÕES PURAS DE CÁLCULO E PLOTAGEM (testáveis no pytest sem Streamlit)
# ==============================================================================
def analisar_curva_generica(
    df: pd.DataFrame,
    col_x: str,
    col_y: str,
) -> Dict[str, float]:
    """
    Exemplo de função científica pura (sem chamadas `st.*`):
    calcula estatísticas básicas, posição do pico, integral trapezoidal e derivada
    máxima |dY/dX| (útil como base para transcondutância, inclinação ou sensibilidade).
    """
    validar_colunas_tabela(df, [col_x, col_y], numericas=[col_x, col_y], min_pontos_validos=3)

    pares = df[[col_x, col_y]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(pares) < 3:
        raise ValueError("São necessários pelo menos 3 pares numéricos válidos (X, Y).")

    pares = pares.sort_values(col_x, kind="mergesort")
    x = pares[col_x].to_numpy(dtype=float)
    y = pares[col_y].to_numpy(dtype=float)

    idx_max = int(np.argmax(y))
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    area = float(trapz_fn(y, x))

    dx = np.diff(x)
    valid_dx = np.abs(dx) > 1e-15
    if np.any(valid_dx):
        derivadas = np.diff(y)[valid_dx] / dx[valid_dx]
        max_abs_dydx = float(np.max(np.abs(derivadas)))
    else:
        max_abs_dydx = float("nan")

    return {
        "n_pontos": float(len(x)),
        "x_min": float(np.min(x)),
        "x_max": float(np.max(x)),
        "y_min": float(np.min(y)),
        "y_max": float(np.max(y)),
        "x_pico": float(x[idx_max]),
        "area_trapezoidal": area,
        "max_abs_dydx": max_abs_dydx,
    }


def plotar_curvas_template(
    curvas: Sequence[Tuple[str, pd.DataFrame, str, str]],
    cfg_plot: dict,
    *,
    xlabel: str,
    ylabel: str,
    titulo: Optional[str] = None,
) -> Figure:
    """
    Gera figura comparativa no padrão OriginPro respeitando `cfg_plot` e o preset
    ativo (paleta acessível a daltonismo, espessura de linha e tamanho de marcador).
    Cada item em `curvas` é `(rotulo, df, col_x, col_y)`.
    """
    if not curvas:
        raise ValueError("Nenhuma curva disponível para plotagem.")

    fig, ax = plt.subplots(
        figsize=(float(cfg_plot.get("fig_w", 7.8)), float(cfg_plot.get("fig_h", 5.5))),
        dpi=150,
    )
    try:
        lw, ms = estilo_serie_cfg(cfg_plot)
        marcadores = ("o", "s", "^", "D", "v", "P", "X")

        for idx, (rotulo, df, col_x, col_y) in enumerate(curvas):
            pares = df[[col_x, col_y]].apply(pd.to_numeric, errors="coerce").dropna()
            ax.plot(
                pares[col_x].to_numpy(dtype=float),
                pares[col_y].to_numpy(dtype=float),
                linestyle="-",
                marker=marcadores[idx % len(marcadores)],
                color=cor_da_paleta(idx, cfg_plot),
                linewidth=lw,
                markersize=ms,
                label=rotulo,
                zorder=3,
            )

        aplicar_estilo_figura(
            fig,
            ax,
            cfg_plot,
            xlabel=xlabel,
            ylabel=ylabel,
            titulo=titulo,
            legenda_loc="best",
        )
        fig.patch.set_facecolor("white")
        return fig
    except Exception:
        plt.close(fig)
        raise


# ------------------------------------------------------------------------------
# CONTRATO OPCIONAL DE PROCESSAMENTO EM LOTE (`get_batch_spec()`)
# ------------------------------------------------------------------------------
# Implemente `get_batch_spec()` somente quando o add-on precisar rodar em lote no
# `addon_lote_amostras.py`. Tudo abaixo é 100% Camada 1 (zero chamadas `st.*`).
# Faça imports de `core.lote` DENTRO das funções para sobreviver ao hot-reload.
def _template_lote_parsear(conteudo: bytes, nome: str, opcoes: object, params: Dict[str, object]) -> TabelaCarregada:
    del params
    return ler_tabela_flexivel(conteudo, nome_arquivo=nome, opcoes=opcoes, min_linhas=3, min_colunas_numericas=2)


def _template_lote_calcular(grupo: List[object], params: Dict[str, object]) -> List[object]:
    from core.lote import SubResultado, por_arquivo_e_media  # noqa: PLC0415

    fator = float(params.get("fator", 1.0))

    def _um(arq: object) -> SubResultado:
        tab: TabelaCarregada = arq.dados  # type: ignore[attr-defined]
        col_x, col_y = tab.colunas_numericas[0], tab.colunas_numericas[1]
        metricas = analisar_curva_generica(tab.df, col_x, col_y)
        metricas["y_max"] = float(metricas["y_max"]) * fator
        return SubResultado(
            metricas=metricas,
            unidades={},
            meta={"arquivo": arq.nome},  # type: ignore[attr-defined]
            dados={"df": tab.df, "col_x": col_x, "col_y": col_y},
        )

    return por_arquivo_e_media(grupo, _um)  # type: ignore[arg-type]


def _template_lote_figura(sub: object, id_saida: str, cfg_plot: dict) -> Figure:
    del id_saida
    d = sub.dados  # type: ignore[attr-defined]
    return plotar_curvas_template(
        [("Amostra", d["df"], d["col_x"], d["col_y"])],
        cfg_plot,
        xlabel=d["col_x"],
        ylabel=d["col_y"],
    )


def get_batch_spec() -> object:
    """
    Hook opcional descoberto automaticamente por `core/lote.py` e `addon_lote_amostras.py`.
    Ganchos adicionais opcionais em `TecnicaLote`:
      - `parametros_schema`: tupla de `ParametroLote` declarativos ("bool", "int", "float", "select", "text", "range_optional")
      - `gerar_figura_grupo`: gráfico conjunto para amostras com o mesmo `grupo_grafico`
      - `preparar_subs_exibicao`: pré-processamento por amostra antes de gerar figuras na UI
      - `exportar_zip_extra` + `substitui_zip_figuras_padrao`: exportação customizada para o `.zip` do lote
      - `render_parametros`: UI customizada apenas quando `parametros_schema` não bastar
    """
    from core.lote import ParametroLote, SaidaLote, TecnicaLote  # noqa: PLC0415

    return TecnicaLote(
        id="template_demo",
        rotulo="Template Modular (Demo)",
        tecnica_resultados="Template-Demo",
        extensoes=(".csv", ".txt", ".tsv", ".dat"),
        palavras_chave=("template_demo",),
        saidas=(SaidaLote("curva", "Curva Y × X"),),
        saidas_padrao=("curva",),
        parametros_padrao={"fator": 1.0},
        parsear=_template_lote_parsear,  # type: ignore[arg-type]
        calcular=_template_lote_calcular,  # type: ignore[arg-type]
        gerar_saida=_template_lote_figura,  # type: ignore[arg-type]
        parametros_schema=(
            ParametroLote("fator", "Fator de escala", "float", 1.0, min_val=0.01, step=0.1),
        ),
        ordem=float(ORDER),
    )


# ==============================================================================
# CAMADA 2: INTERFACE STREAMLIT (roda dentro do @st.fragment de app.py)
# ==============================================================================
def _render_corpo(cfg_plot: dict) -> None:
    # Substitua `"tpl"` por um prefixo curto único no seu add-on (ex.: `"ofet"`).
    estado = namespace_estado("tpl")

    cabecalho_secao(
        "Template Modular para Novas Técnicas",
        "Exemplo ponta a ponta com leitura flexível em memória, metadados editáveis, "
        "presets de estilo, funções puras separadas e exportação consolidada em `.zip`.",
        icone=ICON,
    )

    # 1) Upload múltiplo + painel retrátil de override do parser
    # `painel_entrada` ativa `persistir=True` por padrão (`core/upload_store.py`).
    # Para parâmetros fixos (geometria/método), use Padrão A (`obter_numero_sessao`/`salvar_param_sessao`)
    # preservando-os ao limpar arquivos; em add-ons bimodais, espelhe `modo_trabalho` em `modo_salvo`.
    entrada = painel_entrada(
        estado.prefixo,
        "Carregar arquivo(s) de medidas (.csv, .txt, .tsv, .dat)",
        tipos=("csv", "txt", "tsv", "dat"),
        multiplos=True,
        key_uploader=estado.key("uploader"),
    )
    if entrada.vazia:
        msg_sem_dados("Envie um ou mais arquivos tabulares acima para iniciar a análise.")
        return

    # 2) Leitura isolada por arquivo (erros individuais não derrubam o lote/aba)
    tabelas: List[TabelaCarregada] = ler_arquivos_flexiveis_ui(
        entrada,
        contexto_erro="arquivo tabular",
        min_linhas=3,
        min_colunas_numericas=2,
    )
    if not tabelas:
        return

    # 3) Extração opcional e edição de metadados pelo nome do arquivo
    metas_inf = [extrair_metadados_nome(t.nome_arquivo) for t in tabelas]
    extras_ui = [{"Colunas numéricas": ", ".join(t.colunas_numericas[:4])} for t in tabelas]
    metas_editadas, ativos = editar_metadados_ui(
        metas_inf,
        estado,
        extra_colunas_leitura=extras_ui,
        expanded=False,
    )

    pares_ativos: List[Tuple[TabelaCarregada, MetadadosArquivo]] = [
        (t, m) for t, m, ok in zip(tabelas, metas_editadas, ativos) if ok
    ]
    if not pares_ativos:
        msg_aviso("Nenhum arquivo marcado como ativo na tabela de metadados.")
        return

    # 4) Seleção de colunas e preset visual (sem usar st.sidebar)
    with st.expander("⚙️ Colunas de Análise e Preset Visual", expanded=True):
        cols_comuns = list(pares_ativos[0][0].colunas_numericas)
        c1, c2 = st.columns(2)
        col_x = c1.selectbox("Coluna Eixo X", cols_comuns, index=0, key=estado.key("col_x"))
        idx_y = 1 if len(cols_comuns) > 1 else 0
        col_y = c2.selectbox("Coluna Eixo Y", cols_comuns, index=idx_y, key=estado.key("col_y"))
        cfg_efetivo = seletor_preset_ui(cfg_plot, estado)

    if col_x == col_y:
        msg_aviso("Escolha colunas diferentes para os eixos X e Y.")
        return

    usar_virgula = bool(cfg_efetivo.get("usar_virgula", True))

    # 5) Processamento com tratamento padronizado de erro
    resumos: List[Dict[str, object]] = []
    curvas_plot: List[Tuple[str, pd.DataFrame, str, str]] = []
    avisos_zip: List[str] = []

    for tab, meta in pares_ativos:
        rotulo = f"{meta.amostra} ({meta.condicao})" if meta.condicao != "Padrão" else meta.amostra
        metricas = executar_com_aviso_ui(
            analisar_curva_generica,
            tab.df,
            col_x,
            col_y,
            contexto=f"análise de '{meta.arquivo}'",
            fallback=None,
        )
        if metricas is None:
            avisos_zip.append(f"Falha ao calcular métricas de '{meta.arquivo}'.")
            continue

        resumos.append(
            {
                "Amostra": meta.amostra,
                "Condição": meta.condicao,
                "Parâmetros": meta.parametros_nome,
                "Arquivo": meta.arquivo,
                **metricas,
            }
        )
        curvas_plot.append((rotulo, tab.df, col_x, col_y))

    if not resumos:
        return

    df_resumo = pd.DataFrame(resumos)
    linha_metricas(
        [
            ("Arquivos analisados", len(df_resumo)),
            ("Máximo global em Y", float(df_resumo["y_max"].max())),
            ("Máximo |dY/dX|", float(df_resumo["max_abs_dydx"].max())),
        ],
        usar_virgula=usar_virgula,
    )

    # 6) Visualização respeitando cfg_efetivo
    fig = plotar_curvas_template(
        curvas_plot,
        cfg_efetivo,
        xlabel=col_x,
        ylabel=col_y,
        titulo=f"{col_y} vs. {col_x}",
    )
    try:
        st.pyplot(fig)
    finally:
        plt.close(fig)
    st.dataframe(
        df_resumo.assign(
            y_max=df_resumo["y_max"].map(lambda v: fmt_num(float(v), 4, usar_virgula)),
            max_abs_dydx=df_resumo["max_abs_dydx"].map(lambda v: fmt_num(float(v), 4, usar_virgula)),
        ),
        use_container_width=True,
        hide_index=True,
    )

    # 7) Exportação individual (.CSV) e pacote consolidado (.ZIP em memória)
    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        botao_download_csv(
            df_resumo,
            f"Resumo_{nome_seguro_arquivo(col_y)}",
            cfg_efetivo,
            estado.key("dl_csv"),
            label="📊 Baixar Tabela Resumo (.CSV)",
        )
    with col_dl2:
        partes_assinatura = [
            (
                f"{meta.arquivo}:{meta.amostra}:{meta.condicao}:{meta.parametros_nome}:"
                f"{hashlib.sha1(pd.util.hash_pandas_object(tab.df[[col_x, col_y]], index=False).to_numpy(dtype='uint64').tobytes()).hexdigest()[:12]}"
            )
            for tab, meta in pares_ativos
        ] + [
            col_x,
            col_y,
            repr(entrada.opcoes.to_cache_tuple()),
            str(cfg_efetivo.get("preset_id")),
            str(cfg_efetivo.get("palette_id")),
            str(cfg_efetivo.get("export_fmt")),
            str(cfg_efetivo.get("export_dpi")),
            str(cfg_efetivo.get("csv_br")),
            str(cfg_efetivo.get("usar_virgula")),
            str(cfg_efetivo.get("fig_w")),
            str(cfg_efetivo.get("fig_h")),
            str(cfg_efetivo.get("font_family")),
            str(cfg_efetivo.get("grid_style")),
            str(cfg_efetivo.get("transparent_bg")),
        ]
        assinatura_zip = hashlib.sha1("|".join(partes_assinatura).encode("utf-8")).hexdigest()[:12]

        def _construir_pacote() -> bytes:
            df_dados = pd.concat(
                [
                    tab.df[[col_x, col_y]].assign(Amostra=meta.amostra, Condicao=meta.condicao, Arquivo=meta.arquivo)
                    for tab, meta in pares_ativos
                ],
                ignore_index=True,
            )
            fig_exp = plotar_curvas_template(curvas_plot, cfg_efetivo, xlabel=col_x, ylabel=col_y)
            return exportar_resultados_zip(
                cfg_efetivo,
                tabelas={
                    "tabelas/resumo_metricas.csv": df_resumo,
                    "dados/curvas_consolidadas.csv": df_dados,
                },
                figuras={"figuras/grafico_comparativo": fig_exp},
                metadados={"modulo": TITLE, "eixo_x": col_x, "eixo_y": col_y},
                avisos=avisos_zip,
            )

        render_botao_exportacao_zip(
            estado,
            cfg_efetivo,
            _construir_pacote,
            assinatura=assinatura_zip,
            nome_arquivo="Pacote_Template.zip",
        )


def render(cfg_plot: dict) -> None:
    """
    Ponto de entrada obrigatório chamado pelo `app.py` dentro de um `@st.fragment`.
    Para publicar métricas no Relatório Consolidado (`addon_relatorio_consolidado.py`), envolva `_render_corpo`
    com `with sessao_resultados("MinhaTecnica", "meu_addon", cfg_plot, "key_reg") as coletor:`.
    """
    _render_corpo(cfg_plot)
