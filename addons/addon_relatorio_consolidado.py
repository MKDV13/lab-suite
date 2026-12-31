# -*- coding: utf-8 -*-
"""
addons/addon_relatorio_consolidado.py
Módulo 99: Relatório Consolidado e Extensões de Pesquisa (core/resultados.py)
  - Agrega automaticamente todas as métricas escalares registradas por amostra e técnica
    (I×V, I×t, EIS, ZView, UV-Vis e qualquer add-on futuro)
  - Compatível com @st.fragment: monitora `res.versao()` / `res.mudou_desde(...)` e oferece
    atualização sob demanda sem depender de rerun global
  - Permite persistir e restaurar sessões completas via JSON (`exportar_json` / `importar_json`)
  - Motor modular interno de "Extensões de Pesquisa" (.py em `report_extensions/` ou via upload):
    permite acoplar análises específicas da pesquisa do usuário (cálculos derivados, rankings,
    gráficos customizados, tabelas prontas para artigo) sem alterar o núcleo genérico
"""

import ast
import importlib.util
import io
import json
import math
import re
import traceback
import zlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from scipy import stats as scipy_stats

from core import resultados as res
from core.i18n import DEFAULT_LOCALE, t
from core.plotting import (
    botao_download_csv,
    botao_download_figura,
    fmt_cientifico,
    fmt_num,
)
from core.presets_export import cor_da_paleta, estilo_serie_cfg
from core.ui import cabecalho_secao, legenda_origin, msg_aviso, msg_sem_dados, nova_figura_origin

TITLE = "Relatório Consolidado"
ICON = "📋"
ORDER = 990

BASE_DIR = Path(__file__).resolve().parent.parent
EXTENSIONS_DIR = BASE_DIR / "report_extensions"
EXTENSIONS_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# CONTRATO E CARREGAMENTO LEVE DE EXTENSÕES DE PESQUISA (.py)
# ==============================================================================
TEMPLATE_EXTENSAO = "\n".join(
    [
        "# -*- coding: utf-8 -*-",
        '"""',
        "report_extensions/exemplo_extensao_pesquisa.py",
        "Modelo de Extensão Modular para o Relatório Consolidado do lab-suite.",
        "",
        "Qualquer arquivo .py colocado em `report_extensions/` (sem iniciar com '_') que defina",
        "`render_extensao(contexto, cfg_plot)` aparece automaticamente dentro da aba",
        '"Relatório Consolidado" como uma seção acoplável específica da sua pesquisa.',
        "",
        "Conteúdo de `contexto`:",
        '  - "df_consolidado": pd.DataFrame (1 linha por amostra, colunas "<técnica> · <métrica>")',
        '  - "df_por_registro": pd.DataFrame (1 linha por par amostra/técnica)',
        '  - "df_longo": pd.DataFrame (1 linha por métrica)',
        '  - "registros": List[core.resultados.Resultado]',
        '  - "amostras": List[str]',
        '  - "tecnicas": List[str]',
        '"""',
        "",
        "import pandas as pd",
        "import streamlit as st",
        "",
        'TITLE = "Resumo Comparativo da Pesquisa (Exemplo)"',
        'DESCRIPTION = "Calcula razões e comparações personalizadas sobre as métricas registradas."',
        "ORDER = 10",
        "",
        "",
        "def render_extensao(contexto: dict, cfg_plot: dict) -> None:",
        '    df_cons: pd.DataFrame = contexto["df_consolidado"]',
        "    if df_cons.empty:",
        '        st.info("Sem amostras registradas para processar nesta extensão.")',
        "        return",
        "",
        '    st.write(f"Amostras disponíveis na extensão: **{len(df_cons)}**")',
        "    st.dataframe(df_cons, use_container_width=True, hide_index=True)",
        "",
    ]
)


def _validar_codigo_extensao(conteudo_bytes: bytes, nome_arquivo: str) -> Tuple[bool, str]:
    try:
        codigo_str = conteudo_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            codigo_str = conteudo_bytes.decode("cp1252")
        except UnicodeDecodeError:
            return False, f"Codificação inválida em '{nome_arquivo}'. Salve o arquivo em UTF-8."

    try:
        arvore = ast.parse(codigo_str, filename=nome_arquivo)
    except SyntaxError as exc:
        return False, f"Erro de sintaxe na linha {exc.lineno}: {exc.msg}"

    aliases_st = {"st", "streamlit"}
    for node in ast.walk(arvore):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "streamlit":
                    aliases_st.add(alias.asname or alias.name)
                elif alias.name in ("streamlit.sidebar", "streamlit.rerun"):
                    attr_bloq = alias.name.split(".", 1)[1]
                    return (
                        False,
                        f"A extensão '{nome_arquivo}' utiliza `st.{attr_bloq}`, "
                        "o que é proibido pela arquitetura do lab-suite.",
                    )

    for node in ast.walk(arvore):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases_st
            and node.attr in ("sidebar", "rerun")
        ):
            return (
                False,
                f"A extensão '{nome_arquivo}' utiliza `st.{node.attr}`, "
                "o que é proibido pela arquitetura do lab-suite.",
            )
        if isinstance(node, ast.ImportFrom) and node.module == "streamlit":
            for alias in node.names:
                if alias.name in ("sidebar", "rerun"):
                    return (
                        False,
                        f"A extensão '{nome_arquivo}' importa `streamlit.{alias.name}`, "
                        "o que é proibido pela arquitetura do lab-suite.",
                    )

    tem_render = any(
        isinstance(node, ast.FunctionDef) and node.name == "render_extensao"
        for node in arvore.body
    )
    if not tem_render:
        return (
            False,
            f"O arquivo '{nome_arquivo}' não define a função obrigatória "
            "`def render_extensao(contexto, cfg_plot):`.",
        )

    return True, codigo_str


def _sanitizar_stem_extensao(nome_arquivo: str) -> str:
    return re.sub(r"[^\w]", "_", Path(nome_arquivo).stem.replace("-", "_")).lstrip("_") or "extensao_custom"


def _instalar_extensao_bytes(
    pasta: Path,
    nome_arquivo: str,
    conteudo_bytes: bytes,
) -> Tuple[bool, str]:
    """Valida, normaliza o nome e salva a extensão em `pasta`, isolando erros de I/O."""
    stem = _sanitizar_stem_extensao(nome_arquivo)
    nome_dest = f"{stem}.py"
    valido, res_cod = _validar_codigo_extensao(conteudo_bytes, nome_dest)
    if not valido:
        return False, res_cod
    try:
        pasta.mkdir(parents=True, exist_ok=True)
        (pasta / nome_dest).write_text(res_cod, encoding="utf-8")
    except OSError as exc:
        return False, f"Não foi possível salvar '{nome_dest}': {exc}"
    return True, nome_dest


def _carregar_extensoes(pasta: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    extensoes: List[Dict[str, Any]] = []
    erros: List[Dict[str, str]] = []
    if not pasta.exists():
        return extensoes, erros

    for caminho_py in sorted(pasta.glob("*.py"), key=lambda p: p.name.lower()):
        if caminho_py.name.startswith("_"):
            continue
        nome_mod = f"report_extensions.{caminho_py.stem}"
        try:
            conteudo_bytes = caminho_py.read_bytes()
            valido_ast, msg_ast = _validar_codigo_extensao(conteudo_bytes, caminho_py.name)
            if not valido_ast:
                erros.append({"arquivo": caminho_py.name, "erro": msg_ast})
                continue

            spec = importlib.util.spec_from_file_location(nome_mod, str(caminho_py))
            if spec is None or spec.loader is None:
                erros.append({"arquivo": caminho_py.name, "erro": "Spec importlib inválida."})
                continue
            modulo = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(modulo)

            fn = getattr(modulo, "render_extensao", None)
            if not callable(fn):
                erros.append(
                    {
                        "arquivo": caminho_py.name,
                        "erro": "Função `render_extensao(contexto, cfg_plot)` ausente.",
                    }
                )
                continue

            titulo = str(getattr(modulo, "TITLE", caminho_py.stem)).strip() or caminho_py.stem
            desc = str(getattr(modulo, "DESCRIPTION", "")).strip()
            ord_raw = getattr(modulo, "ORDER", 999)
            if isinstance(ord_raw, bool):
                ordem = 999.0
            else:
                try:
                    ordem = float(ord_raw)
                    if not math.isfinite(ordem):
                        ordem = 999.0
                except (TypeError, ValueError):
                    ordem = 999.0

            extensoes.append(
                {
                    "filename": caminho_py.name,
                    "stem": caminho_py.stem,
                    "title": titulo,
                    "description": desc,
                    "order": ordem,
                    "render_fn": fn,
                }
            )
        except Exception:
            erros.append({"arquivo": caminho_py.name, "erro": traceback.format_exc()})

    extensoes.sort(key=lambda item: (item["order"], item["title"].lower(), item["filename"]))
    return extensoes, erros


# ==============================================================================
# CAMADA 1 PURA: CORRELAÇÃO X × Y ENTRE TÉCNICAS (SEM st.*)
# ==============================================================================
def _para_float_estrito(valor: Any) -> float:
    """Converte apenas escalares numéricos finitos; rejeita bool, str, None e não-finitos."""
    if valor is None or isinstance(valor, (bool, np.bool_)):
        return float("nan")
    if isinstance(valor, (int, float, np.integer, np.floating)):
        fval = float(valor)
        return fval if math.isfinite(fval) else float("nan")
    return float("nan")


def _variancia_nula(arr: np.ndarray) -> bool:
    """Detecta vetor constante respeitando escala relativa (evita falso positivo em grandezas ~1e-12)."""
    if arr.size < 2:
        return True
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    span = vmax - vmin
    if span == 0.0:
        return True
    max_abs = max(abs(vmin), abs(vmax))
    return bool(max_abs > 0.0 and (span / max_abs) <= 1e-14)


def colunas_numericas_correlacao(
    df_consolidado: Optional[pd.DataFrame],
    *,
    minimo_validos: int = 1,
) -> List[str]:
    """Lista colunas elegíveis para correlação numérica, excluindo `'Amostra'`, texto e booleanos."""
    if df_consolidado is None or df_consolidado.empty:
        return []
    cols: List[str] = []
    min_req = max(1, int(minimo_validos))
    for col in df_consolidado.columns:
        nome_col = str(col)
        if nome_col == "Amostra":
            continue
        serie = df_consolidado[col]
        if pd.api.types.is_bool_dtype(serie):
            continue
        validos = sum(1 for v in serie.tolist() if math.isfinite(_para_float_estrito(v)))
        if validos >= min_req:
            cols.append(nome_col)
    return cols


def parear_metricas_correlacao(
    df_consolidado: Optional[pd.DataFrame],
    col_x: str,
    col_y: str,
    *,
    log_x: bool = False,
    log_y: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Pareia métricas `col_x` e `col_y` por amostra canônica, descartando NaN/não-finitos
    e valores <= 0 quando o respectivo eixo usar escala log10.
    """
    if df_consolidado is None:
        raise ValueError("Tabela consolidada ausente para pareamento.")
    if col_x not in df_consolidado.columns or col_y not in df_consolidado.columns:
        raise ValueError(f"Coluna não encontrada para correlação: '{col_x}' ou '{col_y}'.")

    n_total = len(df_consolidado)
    if n_total == 0:
        return (
            pd.DataFrame(columns=["Amostra", "x", "y"]),
            {
                "n_total": 0,
                "n_validos_finitos": 0,
                "n_descartados_nan": 0,
                "n_descartados_log": 0,
                "n_pareados": 0,
            },
        )

    amostras = (
        df_consolidado["Amostra"].astype(str).tolist()
        if "Amostra" in df_consolidado.columns
        else [str(idx) for idx in df_consolidado.index]
    )
    xs = np.array([_para_float_estrito(v) for v in df_consolidado[col_x].tolist()], dtype=float)
    ys = np.array([_para_float_estrito(v) for v in df_consolidado[col_y].tolist()], dtype=float)

    mask_finito = np.isfinite(xs) & np.isfinite(ys)
    n_finitos = int(np.sum(mask_finito))
    n_desc_nan = n_total - n_finitos

    mask_log = mask_finito.copy()
    if log_x:
        mask_log &= xs > 0.0
    if log_y:
        mask_log &= ys > 0.0
    n_pareados = int(np.sum(mask_log))
    n_desc_log = n_finitos - n_pareados

    linhas = [
        {"Amostra": am, "x": float(xv), "y": float(yv)}
        for am, xv, yv, ok in zip(amostras, xs, ys, mask_log)
        if ok
    ]
    df_pares = pd.DataFrame(linhas, columns=["Amostra", "x", "y"])
    resumo = {
        "n_total": n_total,
        "n_validos_finitos": n_finitos,
        "n_descartados_nan": n_desc_nan,
        "n_descartados_log": n_desc_log,
        "n_pareados": n_pareados,
    }
    return df_pares, resumo


def calcular_correlacao_xy(
    df_consolidado: Optional[pd.DataFrame],
    col_x: str,
    col_y: str,
    *,
    log_x: bool = False,
    log_y: bool = False,
) -> Dict[str, Any]:
    """Calcula pares válidos e regressão linear OLS (`scipy.stats.linregress`) no espaço escolhido."""
    df_pares, resumo = parear_metricas_correlacao(
        df_consolidado,
        col_x,
        col_y,
        log_x=bool(log_x),
        log_y=bool(log_y),
    )
    n = len(df_pares)
    base: Dict[str, Any] = {
        "col_x": str(col_x),
        "col_y": str(col_y),
        "log_x": bool(log_x),
        "log_y": bool(log_y),
        "df_pares": df_pares,
        "resumo_filtro": resumo,
        "n": n,
        "slope": float("nan"),
        "intercept": float("nan"),
        "r": float("nan"),
        "r2": float("nan"),
        "p_valor": float("nan"),
        "std_err": float("nan"),
        "valido_regressao": False,
        "motivo_indisponivel": "",
        "motivo_codigo": "",
    }
    if n < 2:
        base["motivo_indisponivel"] = (
            "São necessários pelo menos 2 pares válidos após os filtros (NaN / escala log10) "
            "para ajustar a regressão linear."
        )
        base["motivo_codigo"] = "poucos_pares"
        return base

    x_raw = df_pares["x"].to_numpy(dtype=float)
    y_raw = df_pares["y"].to_numpy(dtype=float)
    x_fit = np.log10(x_raw) if log_x else x_raw
    y_fit = np.log10(y_raw) if log_y else y_raw

    if _variancia_nula(x_fit):
        base["motivo_indisponivel"] = (
            f"A métrica do eixo X (`{col_x}`) possui variância nula nos pares selecionados."
        )
        base["motivo_codigo"] = "variancia_x"
        return base
    if _variancia_nula(y_fit):
        base["motivo_indisponivel"] = (
            f"A métrica do eixo Y (`{col_y}`) possui variância nula nos pares selecionados."
        )
        base["motivo_codigo"] = "variancia_y"
        return base

    reg = scipy_stats.linregress(x_fit, y_fit)
    slope = float(reg.slope)
    intercept = float(reg.intercept)
    r_val = float(reg.rvalue)
    if math.isfinite(r_val):
        r_val = max(-1.0, min(1.0, r_val))
    r2_val = float(r_val * r_val) if math.isfinite(r_val) else float("nan")
    p_val = float(reg.pvalue)
    std_err = float(reg.stderr)

    valido = math.isfinite(slope) and math.isfinite(intercept) and math.isfinite(r_val)
    base.update(
        {
            "slope": slope,
            "intercept": intercept,
            "r": r_val,
            "r2": r2_val,
            "p_valor": p_val,
            "std_err": std_err,
            "valido_regressao": valido,
            "motivo_indisponivel": "" if valido else "Não foi possível convergir a regressão linear.",
            "motivo_codigo": "" if valido else "nao_convergiu",
        }
    )
    return base


def montar_tabela_pares_correlacao(resultado_corr: Mapping[str, Any]) -> pd.DataFrame:
    """Retorna tabela amigável dos pares usados na correlação com os nomes das métricas escolhidas."""
    df_pares = resultado_corr.get("df_pares")
    col_x = str(resultado_corr.get("col_x", "X"))
    col_y = str(resultado_corr.get("col_y", "Y"))
    nome_x = f"{col_x} (X)" if col_x == col_y or col_x == "Amostra" else col_x
    nome_y = f"{col_y} (Y)" if col_x == col_y or col_y == "Amostra" else col_y
    if not isinstance(df_pares, pd.DataFrame) or df_pares.empty:
        return pd.DataFrame(columns=["Amostra", nome_x, nome_y])
    return pd.DataFrame(
        {
            "Amostra": df_pares["Amostra"].tolist(),
            nome_x: df_pares["x"].to_numpy(dtype=float),
            nome_y: df_pares["y"].to_numpy(dtype=float),
        }
    )


def _formatar_coef_equacao(val: float, usar_virgula: bool) -> str:
    """Formata coeficiente da equação escolhendo decimal padrão ou notação científica legível."""
    if not math.isfinite(val):
        return "—"
    if val == 0.0:
        return fmt_num(0.0, 3, usar_virgula)
    if abs(val) < 1e-2 or abs(val) >= 1e4:
        return fmt_cientifico(val, 2, usar_virgula=usar_virgula)
    return fmt_num(val, 4, usar_virgula)


def plotar_correlacao_xy(
    resultado_corr: Mapping[str, Any],
    cfg_plot: Mapping[str, Any],
    *,
    mostrar_regressao: bool = True,
    mostrar_caixa_stats: bool = True,
    mostrar_rotulos: bool = True,
    titulo: str = "",
    texto_sem_pares: str = "Sem pares válidos para exibir.",
    rotulo_amostras: str = "Amostras",
    rotulo_ajuste: str = "Ajuste linear",
) -> Figure:
    """Gera figura Matplotlib no estilo Origin com dispersão `X × Y`, regressão linear e caixa de estatísticas."""
    cfg = dict(cfg_plot or {})
    col_x = str(resultado_corr.get("col_x", "X"))
    col_y = str(resultado_corr.get("col_y", "Y"))
    log_x = bool(resultado_corr.get("log_x", False))
    log_y = bool(resultado_corr.get("log_y", False))
    usar_virgula = bool(cfg.get("usar_virgula", True))

    fig, ax = nova_figura_origin(cfg, xlabel=col_x, ylabel=col_y, log_x=log_x, log_y=log_y)
    try:
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        df_pares = resultado_corr.get("df_pares")
        n = int(resultado_corr.get("n", 0))
        if not isinstance(df_pares, pd.DataFrame) or df_pares.empty or n == 0:
            ax.text(
                0.5,
                0.5,
                texto_sem_pares,
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=int(cfg.get("font_labels", 12)),
                color="#555555",
            )
            if str(titulo or "").strip():
                ax.set_title(str(titulo).strip(), fontsize=int(cfg.get("font_labels", 12)), pad=10)
            fig.tight_layout()
            return fig

        lw, ms = estilo_serie_cfg(cfg)
        cor_pts = cor_da_paleta(0, cfg)
        cor_fit = cor_da_paleta(2, cfg)

        x_raw = df_pares["x"].to_numpy(dtype=float)
        y_raw = df_pares["y"].to_numpy(dtype=float)
        amostras = df_pares["Amostra"].astype(str).tolist()

        ax.scatter(
            x_raw,
            y_raw,
            s=max(32.0, (ms * 1.45) ** 2),
            color=cor_pts,
            edgecolors="white",
            linewidths=0.75,
            zorder=4,
            label=f"{rotulo_amostras} (N = {n})",
        )

        valido_reg = bool(resultado_corr.get("valido_regressao", False))
        slope = float(resultado_corr.get("slope", float("nan")))
        intercept = float(resultado_corr.get("intercept", float("nan")))
        r_val = float(resultado_corr.get("r", float("nan")))
        r2_val = float(resultado_corr.get("r2", float("nan")))
        p_val = float(resultado_corr.get("p_valor", float("nan")))

        if mostrar_regressao and valido_reg:
            x_min, x_max = float(np.min(x_raw)), float(np.max(x_raw))
            if log_x:
                x_line = np.geomspace(x_min, x_max, 120)
                x_line_t = np.log10(x_line)
            else:
                x_line = np.linspace(x_min, x_max, 120)
                x_line_t = x_line
            y_line_t = slope * x_line_t + intercept
            y_line = (10.0 ** y_line_t) if log_y else y_line_t
            ax.plot(
                x_line,
                y_line,
                linestyle="--",
                color=cor_fit,
                linewidth=max(1.4, lw),
                zorder=3,
                label=f"{rotulo_ajuste} ($R^2$ = {fmt_num(r2_val, 4, usar_virgula)})",
            )

        if mostrar_rotulos:
            font_rot = max(7, int(cfg.get("font_ticks", 10)) - 1)
            for am, xv, yv in zip(amostras, x_raw, y_raw):
                ax.annotate(
                    am,
                    xy=(float(xv), float(yv)),
                    xytext=(5, 4),
                    textcoords="offset points",
                    fontsize=font_rot,
                    color="#222222",
                    zorder=5,
                )

        ax.margins(x=0.10, y=0.12)

        if mostrar_caixa_stats and valido_reg:
            eq_x = r"$\log_{10}(x)$" if log_x else "x"
            eq_y = r"$\log_{10}(y)$" if log_y else "y"
            s_m = _formatar_coef_equacao(slope, usar_virgula)
            sinal_b = "+" if intercept >= 0.0 else "−"
            s_b = _formatar_coef_equacao(abs(intercept), usar_virgula)
            p_str = _formatar_coef_equacao(p_val, usar_virgula) if math.isfinite(p_val) else "—"
            linhas_box = [
                f"{eq_y} = {s_m} · {eq_x} {sinal_b} {s_b}",
                f"$R^2$ = {fmt_num(r2_val, 4, usar_virgula)}   |   $r$ = {fmt_num(r_val, 4, usar_virgula)}",
                f"$p$ = {p_str}   |   $N$ = {n}",
            ]
            ax.text(
                0.03,
                0.96,
                "\n".join(linhas_box),
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=max(8, int(cfg.get("font_legend", 10)) - 1),
                bbox=dict(
                    boxstyle="square,pad=0.35",
                    facecolor="white",
                    edgecolor="#333333",
                    linewidth=0.8,
                    alpha=0.92,
                ),
                zorder=5,
            )

        if str(titulo or "").strip():
            ax.set_title(str(titulo).strip(), fontsize=int(cfg.get("font_labels", 12)), pad=10)

        loc_leg = "lower right" if (mostrar_caixa_stats and valido_reg) else "best"
        legenda_origin(ax, cfg, loc=loc_leg)
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


# ==============================================================================
# CAMADA 1 PURA: EXPORTAÇÃO .XLSX FORMATADA (DEPENDÊNCIA OPCIONAL OPENPYXL)
# ==============================================================================
def openpyxl_disponivel() -> bool:
    """Indica se a biblioteca opcional `openpyxl` está instalada no ambiente."""
    return importlib.util.find_spec("openpyxl") is not None


def _sanitizar_json_texto(obj: Any) -> str:
    """Serializa dicionários/listas para texto JSON estrito (sem NaN/Infinity literais)."""
    def _limpar(val: Any) -> Any:
        if isinstance(val, np.generic):
            val = val.item()
        if val is None or isinstance(val, bool):
            return val
        if isinstance(val, float):
            return val if math.isfinite(val) else None
        if isinstance(val, (int, str)):
            return val
        if isinstance(val, Mapping):
            return {str(k): _limpar(v) for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return [_limpar(v) for v in val]
        return str(val)

    return json.dumps(_limpar(obj), ensure_ascii=False, allow_nan=False)


def montar_tabela_auditoria(registros: Sequence[Any]) -> pd.DataFrame:
    """Constrói tabela tabular de rastreabilidade (`meta`, revisão, timestamps e alterações)."""
    colunas = [
        "Amostra",
        "Técnica",
        "Origem",
        "Revisão",
        "Criado em",
        "Atualizado em",
        "Qtd. Métricas",
        "Metadados (JSON)",
        "Últimas Alterações (JSON)",
    ]
    linhas: List[Dict[str, Any]] = []
    for item in registros or ():
        if isinstance(item, Mapping):
            amostra = item.get("amostra", "")
            tecnica = item.get("tecnica", "")
            origem = item.get("origem", "")
            revisao = item.get("revisao", 1)
            criado_em = item.get("criado_em", "")
            atualizado_em = item.get("atualizado_em", "")
            metricas = item.get("metricas") or {}
            meta = item.get("meta") or {}
            alteracoes = item.get("alteracoes") or {}
        else:
            amostra = getattr(item, "amostra", "")
            tecnica = getattr(item, "tecnica", "")
            origem = getattr(item, "origem", "")
            revisao = getattr(item, "revisao", 1)
            criado_em = getattr(item, "criado_em", "")
            atualizado_em = getattr(item, "atualizado_em", "")
            metricas = getattr(item, "metricas", {}) or {}
            meta = getattr(item, "meta", {}) or {}
            alteracoes = getattr(item, "alteracoes", {}) or {}

        linhas.append(
            {
                "Amostra": str(amostra),
                "Técnica": str(tecnica),
                "Origem": str(origem or "n/d"),
                "Revisão": int(revisao or 1),
                "Criado em": str(criado_em or ""),
                "Atualizado em": str(atualizado_em or ""),
                "Qtd. Métricas": len(metricas),
                "Metadados (JSON)": _sanitizar_json_texto(meta),
                "Últimas Alterações (JSON)": _sanitizar_json_texto(alteracoes),
            }
        )
    return pd.DataFrame(linhas, columns=colunas)


def _valor_celula_xlsx(valor: Any) -> Any:
    """Normaliza valor para escrita segura no Excel, convertendo NaN/infinitos em None."""
    if valor is None:
        return None
    if isinstance(valor, (bool, np.bool_)):
        return bool(valor)
    if isinstance(valor, (int, np.integer)):
        return int(valor)
    if isinstance(valor, (float, np.floating)):
        fval = float(valor)
        return fval if math.isfinite(fval) else None
    try:
        if pd.isna(valor):
            return None
    except (TypeError, ValueError):
        pass
    return str(valor)


def gerar_relatorio_xlsx(
    df_consolidado: Optional[pd.DataFrame],
    df_por_registro: Optional[pd.DataFrame],
    df_longo: Optional[pd.DataFrame],
    registros: Sequence[Any],
) -> bytes:
    """
    Gera workbook `.xlsx` em memória com as abas `Consolidado`, `Por Registro`, `Longo` e `Auditoria`,
    cabeçalhos estilizados, painel congelado na linha 1, largura automática e células vazias para NaN/inf.
    """
    if not openpyxl_disponivel():
        raise ImportError(
            "A biblioteca opcional `openpyxl` não está instalada. "
            "Instale com `pip install openpyxl` para exportar em formato .xlsx."
        )

    import openpyxl  # noqa: PLC0415
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side  # noqa: PLC0415
    from openpyxl.utils import get_column_letter  # noqa: PLC0415

    df_auditoria = montar_tabela_auditoria(registros)
    planilhas: List[Tuple[str, pd.DataFrame]] = [
        ("Consolidado", df_consolidado if isinstance(df_consolidado, pd.DataFrame) else pd.DataFrame()),
        ("Por Registro", df_por_registro if isinstance(df_por_registro, pd.DataFrame) else pd.DataFrame()),
        ("Longo", df_longo if isinstance(df_longo, pd.DataFrame) else pd.DataFrame()),
        ("Auditoria", df_auditoria),
    ]

    wb = openpyxl.Workbook()
    ws_inicial = wb.active
    if ws_inicial is not None:
        wb.remove(ws_inicial)

    fonte_cab = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    fill_cab = PatternFill(fill_type="solid", start_color="1F4E78", end_color="1F4E78")
    alin_cab = Alignment(horizontal="center", vertical="center", wrap_text=True)

    fonte_cel = Font(name="Calibri", size=10, color="111827")
    fill_zebra = PatternFill(fill_type="solid", start_color="F3F6FA", end_color="F3F6FA")
    borda_fina = Side(border_style="thin", color="D1D5DB")
    borda_cel = Border(left=borda_fina, right=borda_fina, top=borda_fina, bottom=borda_fina)

    for titulo_aba, df in planilhas:
        ws = wb.create_sheet(title=titulo_aba)
        ws.freeze_panes = "A2"

        colunas = [str(c) for c in df.columns]
        if not colunas:
            cell = ws.cell(row=1, column=1, value="Sem dados disponíveis")
            cell.font = fonte_cab
            cell.fill = fill_cab
            cell.alignment = alin_cab
            ws.column_dimensions["A"].width = 24
            continue

        larguras = [len(c) for c in colunas]
        ws.row_dimensions[1].height = 24
        for idx_col, nome_col in enumerate(colunas, start=1):
            c_cab = ws.cell(row=1, column=idx_col, value=nome_col)
            c_cab.font = fonte_cab
            c_cab.fill = fill_cab
            c_cab.alignment = alin_cab
            c_cab.border = borda_cel

        for idx_lin, row in enumerate(df.itertuples(index=False, name=None), start=2):
            linha_par = (idx_lin % 2) == 0
            for idx_col, val_bruto in enumerate(row, start=1):
                val = _valor_celula_xlsx(val_bruto)
                cel = ws.cell(row=idx_lin, column=idx_col, value=val)
                cel.font = fonte_cel
                cel.border = borda_cel
                if linha_par:
                    cel.fill = fill_zebra

                if isinstance(val, bool):
                    cel.alignment = Alignment(horizontal="center", vertical="center")
                    txt_ref = "TRUE" if val else "FALSE"
                elif isinstance(val, int):
                    cel.alignment = Alignment(horizontal="right", vertical="center")
                    txt_ref = str(val)
                elif isinstance(val, float):
                    cel.alignment = Alignment(horizontal="right", vertical="center")
                    if val != 0.0 and (abs(val) < 1e-3 or abs(val) >= 1e6):
                        cel.number_format = "0.000E+00"
                        txt_ref = f"{val:.3E}"
                    else:
                        txt_ref = f"{val:.4g}"
                elif val is None:
                    txt_ref = ""
                else:
                    cel.alignment = Alignment(horizontal="left", vertical="center")
                    txt_ref = str(val)

                if len(txt_ref) > larguras[idx_col - 1]:
                    larguras[idx_col - 1] = len(txt_ref)

        ws.auto_filter.ref = f"A1:{get_column_letter(len(colunas))}{max(1, len(df) + 1)}"
        for idx_col, comp in enumerate(larguras, start=1):
            ws.column_dimensions[get_column_letter(idx_col)].width = float(min(max(comp + 4, 10), 60))

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ==============================================================================
# FORMATAÇÃO VISUAL E CHAVES DE WIDGET
# ==============================================================================
def _chave_corr_opcoes(nome: str, opcoes: Sequence[str]) -> str:
    """Mantém chave única quando o conjunto de métricas filtradas muda."""
    assinatura = zlib.crc32("|".join(str(o) for o in opcoes).encode("utf-8")) & 0xFFFFFFFF
    return f"rel_corr_{nome}_{assinatura:08x}"


def _podar_chaves_corr_orfas(
    chaves_ativas: Sequence[str],
    store: Optional[MutableMapping[str, Any]] = None,
) -> int:
    """Remove chaves obsoletas `rel_corr_x_*` e `rel_corr_y_*` fora das assinaturas correntes."""
    alvo = st.session_state if store is None else store
    validas = set(chaves_ativas)
    removidas = 0
    for k in list(alvo.keys()):
        if (
            isinstance(k, str)
            and (k.startswith("rel_corr_x_") or k.startswith("rel_corr_y_"))
            and k not in validas
        ):
            del alvo[k]
            removidas += 1
    return removidas


def _formatar_kpi_valor(val: float, usar_virgula: bool, *, casas: int = 4) -> str:
    if not math.isfinite(val):
        return "—"
    if val != 0.0 and (abs(val) < 1e-3 or abs(val) >= 1e4):
        s = f"{val:.2e}"
        return s.replace(".", ",") if usar_virgula else s
    return fmt_num(val, casas, usar_virgula)


def _formatar_df_exibicao(
    df: pd.DataFrame,
    usar_virgula: bool,
    *,
    texto_sim: str = "Sim",
    texto_nao: str = "Não",
) -> pd.DataFrame:
    if df.empty:
        return df
    df_fmt = df.copy()
    for col in df_fmt.columns:
        if pd.api.types.is_bool_dtype(df_fmt[col]):
            df_fmt[col] = df_fmt[col].map(lambda v: texto_sim if v else texto_nao)
        elif pd.api.types.is_numeric_dtype(df_fmt[col]):
            df_fmt[col] = df_fmt[col].map(
                lambda v: "—" if pd.isna(v) else _formatar_kpi_valor(float(v), usar_virgula)
            )
    return df_fmt


# ==============================================================================
# INTERFACE PRINCIPAL DO RELATÓRIO CONSOLIDADO
# ==============================================================================
def _tr(chave_tr: str, *, _lang: Optional[str] = None, **kwargs: Any) -> str:
    idioma = st.session_state.get("idioma", DEFAULT_LOCALE) if _lang is None else _lang
    return t(f"addons.relatorio_consolidado.{chave_tr}", lang=idioma, **kwargs)


def _sanitizar_filtros_relatorio(alvo: MutableMapping[str, Any]) -> None:
    """Remove seleções obsoletas de filtros e de renomeação após mutações no registro."""
    amostras_validas = set(res.amostras())
    tecnicas_validas = set(res.tecnicas())

    filt_am = alvo.get("rel_filt_amostras")
    if isinstance(filt_am, list):
        alvo["rel_filt_amostras"] = [a for a in filt_am if a in amostras_validas]

    filt_tec = alvo.get("rel_filt_tecnicas")
    if isinstance(filt_tec, list):
        alvo["rel_filt_tecnicas"] = [t for t in filt_tec if t in tecnicas_validas]

    ren_orig = alvo.get("rel_ren_orig")
    if ren_orig is not None and ren_orig not in amostras_validas:
        alvo.pop("rel_ren_orig", None)
        alvo.pop("rel_ren_novo", None)


def _ao_sincronizar_relatorio(*, estado: Optional[MutableMapping[str, Any]] = None) -> None:
    """Atualiza a versão vista do registro central dentro do ciclo do fragmento."""
    alvo = st.session_state if estado is None else estado
    alvo["rel_versao_vista"] = res.versao()
    _sanitizar_filtros_relatorio(alvo)


def _ao_importar_json_relatorio(*, estado: Optional[MutableMapping[str, Any]] = None) -> None:
    """Importa JSON de sessão via callback antes da renderização do fragmento."""
    alvo = st.session_state if estado is None else estado
    arq_json = alvo.get("rel_up_json")
    if arq_json is None:
        return
    modo_imp = str(alvo.get("rel_modo_imp", ""))
    lang_alvo = alvo.get("idioma", DEFAULT_LOCALE)
    try:
        cont = res.importar_json(
            arq_json.getvalue(),
            substituir_tudo=modo_imp.startswith("Substituir"),
        )
        alvo["rel_versao_vista"] = res.versao()
        _sanitizar_filtros_relatorio(alvo)
        alvo.pop("_rel_msg_imp_err", None)
        alvo["_rel_msg_imp_ok"] = _tr(
            "msg_imp_ok",
            _lang=lang_alvo,
            novo=cont["novo"],
            atualizado=cont["atualizado"],
            inalterado=cont["inalterado"],
        )
    except ValueError as exc:
        alvo.pop("_rel_msg_imp_ok", None)
        alvo["_rel_msg_imp_err"] = _tr("msg_imp_err", _lang=lang_alvo, erro=exc)


def _ao_renomear_amostra_relatorio(*, estado: Optional[MutableMapping[str, Any]] = None) -> None:
    """Renomeia amostra canônica e atualiza versão/filtros antes da renderização."""
    alvo = st.session_state if estado is None else estado
    am_orig = str(alvo.get("rel_ren_orig") or "").strip()
    am_novo = str(alvo.get("rel_ren_novo") or "").strip()
    if not am_orig:
        return
    try:
        n_ren = res.renomear_amostra(am_orig, am_novo)
        alvo.pop("_rel_msg_ren_err", None)
        if n_ren > 0:
            alvo["rel_versao_vista"] = res.versao()
            alvo["rel_ren_orig"] = am_novo
            alvo["rel_ren_novo"] = am_novo
            filt_am = alvo.get("rel_filt_amostras")
            if isinstance(filt_am, list):
                nova_lista: List[str] = []
                for item in filt_am:
                    nome_item = am_novo if item == am_orig else item
                    if nome_item not in nova_lista:
                        nova_lista.append(nome_item)
                alvo["rel_filt_amostras"] = nova_lista
            _sanitizar_filtros_relatorio(alvo)
    except ValueError as exc:
        alvo["_rel_msg_ren_err"] = str(exc)


def _ao_trocar_amostra_renomear(*, estado: Optional[MutableMapping[str, Any]] = None) -> None:
    """Mantém o campo `rel_ren_novo` sincronizado quando o usuário altera `rel_ren_orig`."""
    alvo = st.session_state if estado is None else estado
    if "rel_ren_orig" in alvo and alvo["rel_ren_orig"] is not None:
        alvo["rel_ren_novo"] = str(alvo["rel_ren_orig"])


def _ao_limpar_registros_relatorio(*, estado: Optional[MutableMapping[str, Any]] = None) -> None:
    """Limpa todo o registro central e remove chaves órfãs do relatório antes da renderização."""
    alvo = st.session_state if estado is None else estado
    res.limpar(tudo=True)
    alvo["rel_versao_vista"] = res.versao()
    for chave_limpar in (
        "rel_filt_amostras",
        "rel_filt_tecnicas",
        "rel_ren_orig",
        "rel_ren_novo",
        "_rel_msg_imp_ok",
        "_rel_msg_imp_err",
        "_rel_msg_ren_err",
    ):
        alvo.pop(chave_limpar, None)
    _podar_chaves_corr_orfas((), store=alvo)


def _clonar_contexto_extensao(contexto: Mapping[str, Any]) -> Dict[str, Any]:
    """Cria cópia isolada de `contexto_extensao` para impedir mutações entre extensões."""
    copia: Dict[str, Any] = {}
    for k, v in contexto.items():
        if isinstance(v, pd.DataFrame):
            copia[k] = v.copy(deep=True)
        elif isinstance(v, list):
            copia[k] = list(v)
        elif isinstance(v, dict):
            copia[k] = dict(v)
        else:
            copia[k] = v
    return copia


def _executar_extensao_isolada(
    ext: Mapping[str, Any],
    contexto_extensao: Mapping[str, Any],
    cfg_plot: Mapping[str, Any],
) -> None:
    """Executa uma extensão com cópias isoladas e fecha figuras abertas caso haja exceção."""
    figs_antes = set(plt.get_fignums())
    try:
        ext["render_fn"](_clonar_contexto_extensao(contexto_extensao), dict(cfg_plot))
    except Exception as exc:
        for fnum in set(plt.get_fignums()) - figs_antes:
            plt.close(fnum)
        st.error(_tr("erro_exec_extensao", arquivo=ext["filename"], erro=exc))
        with st.expander(_tr("expander_ver_traceback"), expanded=False):
            st.code(traceback.format_exc(), language="python")


def render(cfg_plot: dict) -> None:
    usar_virgula = bool(cfg_plot.get("usar_virgula", True))
    cabecalho_secao(_tr("cabecalho_titulo"))

    # 1. Sincronização com @st.fragment (detecta alterações feitas em outras abas)
    ver_atual = res.versao()
    ver_vista = st.session_state.get("rel_versao_vista", ver_atual)

    c_top1, c_top2, c_top3, c_top4 = st.columns([1.1, 1.1, 1.1, 1.4])
    c_top1.metric(_tr("metrica_amostras_reg"), len(res.amostras()))
    c_top2.metric(_tr("metrica_tecnicas_ativas"), len(res.tecnicas()))
    c_top3.metric(_tr("metrica_registros_totais"), res.total())
    with c_top4:
        st.write("")
        st.button(
            _tr("btn_sincronizar_abas"),
            use_container_width=True,
            key="rel_btn_sync",
            on_click=_ao_sincronizar_relatorio,
        )

    if res.mudou_desde(ver_vista):
        st.info(_tr("info_novos_resultados"))
    else:
        st.session_state["rel_versao_vista"] = ver_atual

    # 2. Persistência de Sessão (Backup / Restauração JSON) e Gerenciamento
    with st.expander(_tr("expander_sessao_json"), expanded=False):
        cj1, cj2, cj3 = st.columns([1.2, 1.4, 1.0])
        with cj1:
            json_str = res.exportar_json(indent=2)
            st.download_button(
                label=_tr("btn_exportar_json"),
                data=json_str.encode("utf-8"),
                file_name="sessao_lab_suite.json",
                mime="application/json",
                use_container_width=True,
                disabled=(res.total() == 0),
                key="rel_dl_json",
            )
            st.caption(_tr("caption_exportar_json"))

        with cj2:
            arq_json = st.file_uploader(
                _tr("uploader_restaurar_json"),
                type=["json"],
                accept_multiple_files=False,
                key="rel_up_json",
            )
            modo_imp = st.radio(
                _tr("radio_modo_imp"),
                ["Mesclar com registros atuais", "Substituir sessão inteira"],
                format_func=lambda opt: (
                    _tr("modo_imp_mesclar")
                    if opt == "Mesclar com registros atuais"
                    else _tr("modo_imp_substituir")
                ),
                horizontal=True,
                key="rel_modo_imp",
            )
            if arq_json is not None:
                st.button(
                    _tr("btn_importar_json"),
                    use_container_width=True,
                    key="rel_btn_imp",
                    on_click=_ao_importar_json_relatorio,
                )
            if "_rel_msg_imp_ok" in st.session_state:
                st.success(st.session_state.pop("_rel_msg_imp_ok"))
            if "_rel_msg_imp_err" in st.session_state:
                st.error(st.session_state.pop("_rel_msg_imp_err"))

        with cj3:
            if res.amostras():
                _sanitizar_filtros_relatorio(st.session_state)
                st.markdown(_tr("titulo_renomear_amostra"))
                am_orig = st.selectbox(
                    _tr("sel_amostra_atual"),
                    res.amostras(),
                    key="rel_ren_orig",
                    on_change=_ao_trocar_amostra_renomear,
                )
                if "rel_ren_novo" not in st.session_state:
                    st.session_state["rel_ren_novo"] = am_orig
                st.text_input(_tr("input_novo_nome_amostra"), key="rel_ren_novo")
                st.button(
                    _tr("btn_renomear_amostra"),
                    use_container_width=True,
                    key="rel_btn_ren",
                    on_click=_ao_renomear_amostra_relatorio,
                )
                if "_rel_msg_ren_err" in st.session_state:
                    st.error(st.session_state.pop("_rel_msg_ren_err"))

            st.markdown("---")
            st.button(
                _tr("btn_limpar_registros"),
                use_container_width=True,
                disabled=(res.total() == 0),
                key="rel_btn_clear",
                on_click=_ao_limpar_registros_relatorio,
            )

    if res.total() == 0:
        msg_sem_dados(_tr("msg_sem_dados"))
        return

    # 3. Filtros Globais do Relatório
    st.markdown(_tr("secao_filtros"))
    _sanitizar_filtros_relatorio(st.session_state)
    f1, f2, f3 = st.columns([1.4, 1.4, 0.8])
    todas_amostras = res.amostras()
    todas_tecnicas = res.tecnicas()

    sel_amostras = f1.multiselect(
        _tr("ms_filtrar_amostras"),
        options=todas_amostras,
        default=[],
        key="rel_filt_amostras",
    )
    sel_tecnicas = f2.multiselect(
        _tr("ms_filtrar_tecnicas"),
        options=todas_tecnicas,
        default=[],
        key="rel_filt_tecnicas",
    )
    incluir_unidades = f3.checkbox(_tr("chk_incluir_unidades"), value=True, key="rel_inc_unid")

    filtro_am = sel_amostras if sel_amostras else None
    filtro_tec = sel_tecnicas if sel_tecnicas else None

    df_consolidado = res.para_dataframe(
        "consolidado",
        amostra=filtro_am,
        tecnica=filtro_tec,
        incluir_unidades=incluir_unidades,
    )
    df_por_registro = res.para_dataframe(
        "por_registro",
        amostra=filtro_am,
        tecnica=filtro_tec,
        incluir_unidades=incluir_unidades,
    )
    df_longo = res.para_dataframe(
        "longo",
        amostra=filtro_am,
        tecnica=filtro_tec,
        incluir_unidades=incluir_unidades,
    )
    registros_filtrados = res.listar(amostra=filtro_am, tecnica=filtro_tec)

    if df_consolidado.empty:
        msg_aviso(_tr("aviso_sem_registros_filtro"))
        return

    # 4. Visão Principal: Tabela Consolidada por Amostra
    texto_sim = _tr("bool_sim")
    texto_nao = _tr("bool_nao")
    st.markdown(_tr("secao_tabela_consolidada"))
    st.dataframe(
        _formatar_df_exibicao(
            df_consolidado,
            usar_virgula,
            texto_sim=texto_sim,
            texto_nao=texto_nao,
        ),
        use_container_width=True,
        hide_index=True,
        column_config={"Amostra": st.column_config.TextColumn(_tr("col_amostra"))},
    )

    ce1, ce2, ce3 = st.columns(3)
    with ce1:
        botao_download_csv(
            df_consolidado,
            "Relatorio_Consolidado_Amostras",
            cfg_plot,
            "rel_csv_cons",
            label=_tr("btn_dl_csv_consolidado"),
        )
    with ce2:
        botao_download_csv(
            df_por_registro,
            "Relatorio_Por_Registro",
            cfg_plot,
            "rel_csv_reg",
            label=_tr("btn_dl_csv_por_registro"),
        )
    with ce3:
        botao_download_csv(
            df_longo,
            "Relatorio_Metricas_Longo",
            cfg_plot,
            "rel_csv_longo",
            label=_tr("btn_dl_csv_longo"),
        )

    if openpyxl_disponivel():
        try:
            xlsx_bytes = gerar_relatorio_xlsx(
                df_consolidado,
                df_por_registro,
                df_longo,
                registros_filtrados,
            )
            st.download_button(
                label=_tr("btn_dl_xlsx"),
                data=xlsx_bytes,
                file_name="Relatorio_Consolidado_LabSuite.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key="rel_dl_xlsx",
            )
        except Exception as exc:
            st.warning(_tr("aviso_erro_xlsx", erro=exc))
    else:
        st.caption(_tr("caption_instalar_openpyxl"))

    # 4B. Correlação X × Y entre Técnicas
    cols_corr = colunas_numericas_correlacao(df_consolidado)
    if len(cols_corr) >= 2:
        st.markdown(_tr("secao_correlacao"))
        st.caption(_tr("caption_correlacao"))
        tec_x_padrao = cols_corr[0].split(" · ", 1)[0]
        idx_y_padrao = next(
            (i for i, c in enumerate(cols_corr) if i != 0 and c.split(" · ", 1)[0] != tec_x_padrao),
            1,
        )

        chave_corr_x = _chave_corr_opcoes("x", cols_corr)
        chave_corr_y = _chave_corr_opcoes("y", cols_corr)
        _podar_chaves_corr_orfas((chave_corr_x, chave_corr_y))

        cc1, cc2 = st.columns(2)
        col_x = cc1.selectbox(
            _tr("sel_corr_x"),
            options=cols_corr,
            index=0,
            key=chave_corr_x,
        )
        col_y = cc2.selectbox(
            _tr("sel_corr_y"),
            options=cols_corr,
            index=idx_y_padrao,
            key=chave_corr_y,
        )

        co1, co2, co3, co4, co5 = st.columns(5)
        log_x = co1.checkbox(_tr("chk_corr_log_x"), value=False, key="rel_corr_log_x")
        log_y = co2.checkbox(_tr("chk_corr_log_y"), value=False, key="rel_corr_log_y")
        mostrar_reg = co3.checkbox(_tr("chk_corr_regressao"), value=True, key="rel_corr_reg")
        mostrar_stats = co4.checkbox(_tr("chk_corr_stats"), value=True, key="rel_corr_stats")
        mostrar_rotulos = co5.checkbox(_tr("chk_corr_rotulos"), value=True, key="rel_corr_rotulos")

        if col_x == col_y:
            msg_aviso(_tr("aviso_corr_mesma_metrica"))
        else:
            corr = calcular_correlacao_xy(
                df_consolidado,
                col_x,
                col_y,
                log_x=log_x,
                log_y=log_y,
            )
            n_desc_log = corr["resumo_filtro"]["n_descartados_log"]
            if n_desc_log > 0:
                st.caption(_tr("caption_corr_desc_log", n=n_desc_log))

            if corr["n"] == 0:
                msg_aviso(_tr("aviso_corr_sem_pares"))
            else:
                km1, km2, km3, km4 = st.columns(4)
                km1.metric("R²", _formatar_kpi_valor(corr["r2"], usar_virgula))
                km2.metric("Pearson r", _formatar_kpi_valor(corr["r"], usar_virgula))
                km3.metric(_tr("metrica_p_valor"), _formatar_kpi_valor(corr["p_valor"], usar_virgula))
                km4.metric(_tr("metrica_n_amostras"), str(corr["n"]))

                if not corr["valido_regressao"] and corr["motivo_indisponivel"]:
                    cod_motivo = corr.get("motivo_codigo", "")
                    if cod_motivo == "poucos_pares":
                        msg_motivo = _tr("corr_motivo_poucos_pares")
                    elif cod_motivo == "variancia_x":
                        msg_motivo = _tr("corr_motivo_variancia_x", col=col_x)
                    elif cod_motivo == "variancia_y":
                        msg_motivo = _tr("corr_motivo_variancia_y", col=col_y)
                    elif cod_motivo == "nao_convergiu":
                        msg_motivo = _tr("corr_motivo_nao_convergiu")
                    else:
                        msg_motivo = corr["motivo_indisponivel"]
                    st.info(msg_motivo)

                fig_corr = plotar_correlacao_xy(
                    corr,
                    cfg_plot,
                    mostrar_regressao=mostrar_reg,
                    mostrar_caixa_stats=mostrar_stats,
                    mostrar_rotulos=mostrar_rotulos,
                    texto_sem_pares=_tr("corr_sem_pares_exibir"),
                    rotulo_amostras=_tr("corr_legenda_amostras"),
                    rotulo_ajuste=_tr("corr_legenda_ajuste"),
                )
                try:
                    st.pyplot(fig_corr, use_container_width=False)
                    nome_fig_corr = f"Correlacao_{col_x}_vs_{col_y}"
                    botao_download_figura(fig_corr, nome_fig_corr, cfg_plot, "rel_corr")
                finally:
                    plt.close(fig_corr)

                with st.expander(_tr("expander_corr_pares"), expanded=False):
                    df_pares_exib = montar_tabela_pares_correlacao(corr)
                    st.dataframe(
                        _formatar_df_exibicao(
                            df_pares_exib,
                            usar_virgula,
                            texto_sim=texto_sim,
                            texto_nao=texto_nao,
                        ),
                        use_container_width=True,
                        hide_index=True,
                        column_config={"Amostra": st.column_config.TextColumn(_tr("col_amostra"))},
                    )
                    botao_download_csv(
                        df_pares_exib,
                        f"Pares_Correlacao_{col_x}_vs_{col_y}",
                        cfg_plot,
                        "rel_corr_pares",
                        label=_tr("btn_dl_csv_pares"),
                    )

    else:
        _podar_chaves_corr_orfas(())
    with st.expander(_tr("expander_detalhamento"), expanded=False):
        tab_reg, tab_longo, tab_aud = st.tabs(
            [_tr("tab_por_registro"), _tr("tab_longo"), _tr("tab_auditoria")]
        )
        with tab_reg:
            st.dataframe(
                _formatar_df_exibicao(
                    df_por_registro,
                    usar_virgula,
                    texto_sim=texto_sim,
                    texto_nao=texto_nao,
                ),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Amostra": st.column_config.TextColumn(_tr("col_amostra")),
                    "Técnica": st.column_config.TextColumn(_tr("col_tecnica")),
                    "Origem": st.column_config.TextColumn(_tr("col_origem")),
                    "Atualizado em": st.column_config.TextColumn(_tr("col_atualizado_em")),
                    "Revisão": st.column_config.TextColumn(_tr("col_revisao")),
                },
            )
        with tab_longo:
            st.dataframe(
                _formatar_df_exibicao(
                    df_longo,
                    usar_virgula,
                    texto_sim=texto_sim,
                    texto_nao=texto_nao,
                ),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Amostra": st.column_config.TextColumn(_tr("col_amostra")),
                    "Técnica": st.column_config.TextColumn(_tr("col_tecnica")),
                    "Métrica": st.column_config.TextColumn(_tr("col_metrica")),
                    "Valor": st.column_config.TextColumn(_tr("col_valor")),
                    "Unidade": st.column_config.TextColumn(_tr("col_unidade")),
                    "Origem": st.column_config.TextColumn(_tr("col_origem")),
                    "Atualizado em": st.column_config.TextColumn(_tr("col_atualizado_em")),
                    "Revisão": st.column_config.TextColumn(_tr("col_revisao")),
                },
            )
        with tab_aud:
            for item in registros_filtrados:
                rotulo_exp = _tr(
                    "aud_expander_item",
                    amostra=item.amostra,
                    tecnica=item.tecnica,
                    revisao=item.revisao,
                    atualizado_em=item.atualizado_em,
                    origem=item.origem or _tr("aud_origem_nd"),
                )
                with st.expander(rotulo_exp, expanded=False):
                    ca1, ca2 = st.columns(2)
                    with ca1:
                        st.markdown(_tr("aud_titulo_metricas"))
                        st.json(
                            {
                                k: {"valor": v, "unidade": item.unidades.get(k, "")}
                                for k, v in item.metricas.items()
                            }
                        )
                    with ca2:
                        st.markdown(_tr("aud_titulo_meta"))
                        st.json(
                            {
                                "meta": item.meta,
                                "alteracoes_ultima_revisao": item.alteracoes,
                            }
                        )

    st.divider()

    # 6. Camada Modular Interna: Extensões Específicas da Pesquisa do Usuário
    st.markdown(_tr("secao_extensoes"))
    st.caption(_tr("caption_extensoes"))

    with st.expander(_tr("expander_instalar_ext"), expanded=False):
        cm1, cm2 = st.columns([1.1, 1.4])
        with cm1:
            st.download_button(
                label=_tr("btn_dl_modelo_ext"),
                data=TEMPLATE_EXTENSAO.encode("utf-8"),
                file_name="exemplo_extensao_pesquisa.py",
                mime="text/x-python",
                use_container_width=True,
                key="rel_dl_tpl_ext",
            )
            st.caption(_tr("caption_salvar_ext"))
        with cm2:
            arqs_ext = st.file_uploader(
                _tr("uploader_ext"),
                type=["py"],
                accept_multiple_files=True,
                key="rel_up_ext",
            )
            if arqs_ext and st.button(_tr("btn_instalar_ext"), use_container_width=True, key="rel_btn_inst_ext"):
                ok_list, err_list = [], []
                for arq in arqs_ext:
                    ok_inst, msg_inst = _instalar_extensao_bytes(EXTENSIONS_DIR, arq.name, arq.getvalue())
                    if ok_inst:
                        ok_list.append(msg_inst)
                    else:
                        err_list.append(msg_inst)
                if ok_list:
                    st.success(_tr("msg_ext_instaladas", nomes=", ".join(ok_list)))
                if err_list:
                    st.error("\n\n".join(err_list))

    extensoes_ativas, erros_ext = _carregar_extensoes(EXTENSIONS_DIR)

    if erros_ext:
        st.warning(_tr("aviso_ext_falha_carregar", qtd=len(erros_ext)))
        for err in erros_ext:
            with st.expander(_tr("expander_erro_ext", arquivo=err["arquivo"]), expanded=False):
                st.code(err["erro"], language="python")

    if not extensoes_ativas:
        st.info(_tr("info_sem_extensoes"))
        return

    contexto_extensao = {
        "df_consolidado": df_consolidado,
        "df_por_registro": df_por_registro,
        "df_longo": df_longo,
        "registros": registros_filtrados,
        "amostras": list(df_consolidado["Amostra"].tolist()),
        "tecnicas": [t for t in todas_tecnicas if not filtro_tec or t in filtro_tec],
    }

    for ext in extensoes_ativas:
        with st.expander(f"🔬 {ext['title']} (`{ext['filename']}`)", expanded=True):
            if ext["description"]:
                st.caption(ext["description"])
            _executar_extensao_isolada(ext, contexto_extensao, cfg_plot)
