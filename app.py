# -*- coding: utf-8 -*-
"""
app.py
Aplicação principal da Suíte Analítica Modular.
Responsável por:
  - Carregar dinamicamente todos os módulos válidos da pasta addons/ via importlib,
    com CACHE baseado no mtime dos arquivos de addons/ e core/ (só reimporta quando algo é editado)
  - Ordenar as abas pelo atributo numérico ORDER
  - Isolar cada aba em um @st.fragment: mexer num controle de uma aba não recalcula as demais
  - Gerenciar a barra lateral global no padrão OriginPro + opção de exportação CSV (Internacional / Excel BR)
  - Instalar novos arquivos .py diretamente na pasta addons/ com validação sintática AST
"""

import ast
import importlib
import importlib.util
import inspect
import math
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core import plotting as core_plotting  # noqa: E402
from core import presets_export as core_presets  # noqa: E402
from core import ui_theme  # noqa: E402
from core import versao as core_versao  # noqa: E402

ADDONS_DIR = BASE_DIR / "addons"
COMMUNITY_ADDONS_DIR = BASE_DIR / "community_addons"
CORE_DIR = BASE_DIR / "core"
APP_ICON_PATH = BASE_DIR / "assets" / "icons" / "lab_suite.ico"
ADDONS_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="Suíte Analítica Modular",
    page_icon=str(APP_ICON_PATH) if APP_ICON_PATH.is_file() else "⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# st.fragment (Streamlit >= 1.37); em versões 1.33–1.36 usa a variante experimental;
# em versões anteriores o app continua funcionando, apenas sem isolamento por aba.
_FRAGMENT = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)

_PREFIXO_VISIBILIDADE_ADDON = "glb_addon_vis_"
_CHAVE_ABA_ATIVA = "glb_aba_ativa"
_CHAVE_ROTULOS_ANTERIORES = "_glb_abas_visiveis_prev"
_CHAVE_ULTIMA_ABA_VALIDA = "_glb_aba_ativa_ultima"
_CHAVE_VERSAO_LOCAL = "_glb_versao_local"
_CHAVE_STATUS_ATUALIZACAO = "_glb_status_atualizacao"
_CHAVE_AVISO_PREFS = "_glb_aviso_prefs"
_CHAVE_PREFS_SESSAO = "_glb_prefs_sessao"
CHAVE_MODULOS_ATIVOS = "_suite_modulos_ativos"


def _carregar_prefs_efetivas(
    estado: Optional[Mapping[str, Any]] = None,
    *,
    caminho_prefs: Optional[Path] = None,
) -> Dict[str, Any]:
    """Carrega preferências do disco com fallback para o espelho de sessão em caso de falha de gravação."""
    prefs_disco = (
        ui_theme.carregar_preferencias()
        if caminho_prefs is None
        else ui_theme.carregar_preferencias(caminho_prefs)
    )
    if estado is not None and isinstance(estado.get(_CHAVE_PREFS_SESSAO), Mapping):
        return ui_theme.sanitizar_preferencias(estado[_CHAVE_PREFS_SESSAO])
    return prefs_disco


def _chave_visibilidade_addon(stem: str) -> str:
    """Chave isolada no `session_state` para visibilidade de um add-on pelo stem."""
    return f"{_PREFIXO_VISIBILIDADE_ADDON}{re.sub(r'\W', '_', str(stem))}"


def _sincronizar_visibilidade_addons(
    addons_carregados: Sequence[Dict[str, Any]],
    estado: MutableMapping[str, Any],
) -> None:
    """Garante estado padrão `True` para todos os add-ons carregados sem sobrescrever escolhas existentes."""
    for addon in addons_carregados:
        estado.setdefault(_chave_visibilidade_addon(addon["stem"]), True)


def _definir_visibilidade_todos_addons(
    stems: Sequence[str],
    visivel: bool,
    estado: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Atualiza em lote a visibilidade dos add-ons informados no `session_state`."""
    alvo = st.session_state if estado is None else estado
    for stem in stems:
        alvo[_chave_visibilidade_addon(stem)] = bool(visivel)


def _filtrar_addons_visiveis(
    addons_carregados: Sequence[Dict[str, Any]],
    estado: MutableMapping[str, Any],
) -> List[Dict[str, Any]]:
    """Filtra os add-ons visíveis na barra de abas preservando a ordem por `ORDER`."""
    return [
        addon
        for addon in addons_carregados
        if bool(estado.get(_chave_visibilidade_addon(addon["stem"]), True))
    ]


def _rotulos_abas_unicos(addons_visiveis: Sequence[Dict[str, Any]]) -> List[str]:
    """Gera rótulos únicos para `st.tabs` preservando o formato `<icone> <titulo>`."""
    bases = [f"{a['icon']} {a['title']}" for a in addons_visiveis]
    contagem: Dict[str, int] = {}
    for base in bases:
        contagem[base] = contagem.get(base, 0) + 1
    return [
        base if contagem[base] == 1 else f"{base} ({addon['filename']})"
        for base, addon in zip(bases, addons_visiveis)
    ]


def _resolver_aba_ativa(
    rotulos_abas: Sequence[str],
    estado: MutableMapping[str, Any],
) -> Optional[str]:
    """
    Garante que `_CHAVE_ABA_ATIVA` aponte sempre para um rótulo visível válido:
    - se não houver abas visíveis, limpa o estado da aba ativa;
    - se a aba ativa tiver sido ocultada, redireciona para a primeira aba visível;
    - se apenas outras abas mudarem, preserva a aba selecionada atualmente.
    """
    rotulos_tupla = tuple(rotulos_abas)
    if not rotulos_tupla:
        estado.pop(_CHAVE_ABA_ATIVA, None)
        estado.pop(_CHAVE_ROTULOS_ANTERIORES, None)
        estado.pop(_CHAVE_ULTIMA_ABA_VALIDA, None)
        return None

    atual = estado.get(_CHAVE_ABA_ATIVA)
    anterior = estado.get(_CHAVE_ROTULOS_ANTERIORES)
    ultima = estado.get(_CHAVE_ULTIMA_ABA_VALIDA)
    if atual not in rotulos_tupla:
        if atual is None and ultima in rotulos_tupla:
            estado[_CHAVE_ABA_ATIVA] = ultima
        else:
            estado[_CHAVE_ABA_ATIVA] = rotulos_tupla[0]
    elif anterior != rotulos_tupla:
        estado[_CHAVE_ABA_ATIVA] = atual

    estado[_CHAVE_ROTULOS_ANTERIORES] = rotulos_tupla
    estado[_CHAVE_ULTIMA_ABA_VALIDA] = str(estado[_CHAVE_ABA_ATIVA])
    return str(estado[_CHAVE_ABA_ATIVA])


def _aceita_kwarg(fn: Callable[..., Any], nome: str) -> bool:
    """Verifica se `fn` aceita o parâmetro nomeado `nome` ou `**kwargs`."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return nome in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _selecionar_aba_ativa(
    rotulos_abas: Sequence[str],
    estado: Optional[MutableMapping[str, Any]] = None,
) -> Optional[str]:
    """Renderiza seletor *lazy* de abas (`st.segmented_control` com fallback para `st.radio`)."""
    alvo = st.session_state if estado is None else estado
    aba_padrao = _resolver_aba_ativa(rotulos_abas, alvo)
    if aba_padrao is None:
        return None

    opcoes = list(rotulos_abas)
    em_ss_real = (alvo is st.session_state) and (_CHAVE_ABA_ATIVA in st.session_state)

    seg_fn = getattr(st, "segmented_control", None)
    if callable(seg_fn):
        kwargs: Dict[str, Any] = {"key": _CHAVE_ABA_ATIVA}
        if _aceita_kwarg(seg_fn, "selection_mode"):
            kwargs["selection_mode"] = "single"
        if _aceita_kwarg(seg_fn, "required"):
            kwargs["required"] = True
        if _aceita_kwarg(seg_fn, "label_visibility"):
            kwargs["label_visibility"] = "collapsed"
        if _aceita_kwarg(seg_fn, "wrap"):
            kwargs["wrap"] = True
        if not em_ss_real and _aceita_kwarg(seg_fn, "default"):
            kwargs["default"] = aba_padrao
        escolha = seg_fn("Navegação de Módulos", opcoes, **kwargs)
    else:
        kwargs_radio: Dict[str, Any] = {
            "horizontal": True,
            "label_visibility": "collapsed",
            "key": _CHAVE_ABA_ATIVA,
        }
        if not em_ss_real and _aceita_kwarg(st.radio, "index"):
            kwargs_radio["index"] = opcoes.index(aba_padrao)
        escolha = st.radio("Navegação de Módulos", opcoes, **kwargs_radio)

    if escolha in opcoes:
        escolha_str = str(escolha)
        alvo[_CHAVE_ULTIMA_ABA_VALIDA] = escolha_str
        return escolha_str
    return aba_padrao


def _executar_aba_ativa(
    addons_visiveis: Sequence[Dict[str, Any]],
    rotulos_abas: Sequence[str],
    aba_ativa: str,
    cfg_plot: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Executa exclusivamente o fragmento do add-on correspondente à `aba_ativa`."""
    if not addons_visiveis:
        return None
    info_alvo = next(
        (info for rotulo, info in zip(rotulos_abas, addons_visiveis) if rotulo == aba_ativa),
        addons_visiveis[0],
    )
    _criar_fragmento_aba(info_alvo)(cfg_plot)
    return info_alvo


def _suporta_tabs_com_estado(tabs_fn: Callable[..., Any] = st.tabs) -> bool:
    """Verifica se a função `st.tabs` aceita `key` e `on_change` (Streamlit moderno)."""
    try:
        params = inspect.signature(tabs_fn).parameters
    except (TypeError, ValueError):
        return False
    return "key" in params and "on_change" in params


def _criar_abas_addons(
    rotulos_abas: Sequence[str],
    estado: Optional[MutableMapping[str, Any]] = None,
) -> Sequence[Any]:
    """Instancia `st.tabs` com rastreamento seguro de aba ativa quando suportado."""
    alvo = st.session_state if estado is None else estado
    _resolver_aba_ativa(rotulos_abas, alvo)
    if _suporta_tabs_com_estado(st.tabs):
        return st.tabs(list(rotulos_abas), key=_CHAVE_ABA_ATIVA, on_change="rerun")
    return st.tabs(list(rotulos_abas))


def validar_codigo_addon(conteudo_bytes: bytes, nome_arquivo: str) -> Tuple[bool, str]:
    """Valida sintaxe Python, presença de `render(cfg_plot)` e ausência de `st.sidebar`."""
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

    tem_render = any(
        isinstance(node, ast.FunctionDef) and node.name == "render"
        for node in arvore.body
    )
    if not tem_render:
        return (
            False,
            f"O arquivo '{nome_arquivo}' não define a função obrigatória `def render(cfg_plot):`.",
        )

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
                        f"O arquivo '{nome_arquivo}' utiliza `st.{attr_bloq}`, proibido pelo contrato de add-ons (`AGENTS.md`).",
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
                f"O arquivo '{nome_arquivo}' utiliza `st.{node.attr}`, proibido pelo contrato de add-ons (`AGENTS.md`).",
            )
        if isinstance(node, ast.ImportFrom) and node.module == "streamlit":
            for alias in node.names:
                if alias.name in ("sidebar", "rerun"):
                    return (
                        False,
                        f"O arquivo '{nome_arquivo}' utiliza `st.{alias.name}`, proibido pelo contrato de add-ons (`AGENTS.md`).",
                    )

    return True, codigo_str


def _sincronizar_referencias_core() -> None:
    """Mantém as referências `core_*` de `app.py` sincronizadas com `sys.modules` após recarga de `core/`."""
    global core_plotting, core_presets, ui_theme, core_versao
    core_plotting = importlib.import_module("core.plotting")
    core_presets = importlib.import_module("core.presets_export")
    ui_theme = importlib.import_module("core.ui_theme")
    core_versao = importlib.import_module("core.versao")


def _normalizar_order_addon(raw: Any, padrao: float = 999.0) -> float:
    """Converte `ORDER` para float finito rejeitando booleanos, NaN e infinitos."""
    if isinstance(raw, bool):
        return float(padrao)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return float(padrao)
    return val if math.isfinite(val) else float(padrao)


# ==============================================================================
# CARREGAMENTO DE ADD-ONS COM CACHE POR MTIME
# ==============================================================================
def _listar_arquivos_addons(pasta_addons: Path) -> List[Path]:
    """Arquivos .py de addons/ que participam do carregamento (ignora os iniciados por '_')."""
    if not pasta_addons.exists():
        return []
    return sorted(
        (p for p in pasta_addons.glob("*.py") if not p.name.startswith("_")),
        key=lambda p: p.name.lower(),
    )


def _assinatura_projeto(pasta_addons: Path, pasta_core: Path) -> Tuple[Tuple[str, int, int], ...]:
    """
    Assinatura barata (caminho, mtime_ns, tamanho) dos arquivos de addons/ e core/.
    Qualquer edição, inclusão ou remoção muda a assinatura e invalida o cache de importação.
    """
    arquivos = _listar_arquivos_addons(pasta_addons)
    if pasta_core.exists():
        arquivos += sorted(pasta_core.glob("*.py"), key=lambda p: p.name.lower())

    assinatura: List[Tuple[str, int, int]] = []
    for caminho in arquivos:
        try:
            info = caminho.stat()
        except OSError:
            continue
        assinatura.append((str(caminho), info.st_mtime_ns, info.st_size))
    return tuple(assinatura)


def _importar_addons(
    pasta_addons: Path,
    *,
    limpar_core: bool = True,
    prefixo_modulo: str = "addons",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """
    Descobre e importa dinamicamente todos os arquivos .py de uma pasta (ignorando iniciados por '_').
    Ordena pelo atributo ORDER (padrão 999) seguido de TITLE.
    Quando `limpar_core=True`, descarta submódulos de `core` antes de importar para que os
    add-ons se liguem à versão mais recente de `core/`.
    """
    modulos_carregados: List[Dict[str, Any]] = []
    erros_importacao: List[Dict[str, str]] = []

    if not pasta_addons.exists():
        return modulos_carregados, erros_importacao

    if limpar_core:
        for nome_mod in [n for n in sys.modules if n == "core" or n.startswith("core.")]:
            del sys.modules[nome_mod]
        _sincronizar_referencias_core()

    for caminho_py in _listar_arquivos_addons(pasta_addons):
        nome_modulo = f"{prefixo_modulo}.{caminho_py.stem}"
        try:
            spec = importlib.util.spec_from_file_location(nome_modulo, str(caminho_py))
            if spec is None or spec.loader is None:
                erros_importacao.append(
                    {
                        "arquivo": caminho_py.name,
                        "erro": "Não foi possível criar a especificação importlib do módulo.",
                    }
                )
                continue

            modulo = importlib.util.module_from_spec(spec)
            sys.modules[nome_modulo] = modulo
            spec.loader.exec_module(modulo)

            func_render = getattr(modulo, "render", None)
            if not callable(func_render):
                sys.modules.pop(nome_modulo, None)
                erros_importacao.append(
                    {
                        "arquivo": caminho_py.name,
                        "erro": "Função `render(cfg_plot)` ausente ou não chamável.",
                    }
                )
                continue

            titulo = str(getattr(modulo, "TITLE", caminho_py.stem)).strip() or caminho_py.stem
            icone = str(getattr(modulo, "ICON", "📊")).strip() or "📊"
            ordem = _normalizar_order_addon(getattr(modulo, "ORDER", 999), padrao=999.0)

            modulos_carregados.append(
                {
                    "filename": caminho_py.name,
                    "stem": caminho_py.stem,
                    "title": titulo,
                    "icon": icone,
                    "order": ordem,
                    "source": prefixo_modulo,
                    "module": modulo,
                }
            )
        except Exception:
            sys.modules.pop(nome_modulo, None)
            erros_importacao.append(
                {
                    "arquivo": caminho_py.name,
                    "erro": traceback.format_exc(),
                }
            )

    modulos_carregados.sort(key=lambda item: (item["order"], item["title"].lower(), item["filename"]))
    return modulos_carregados, erros_importacao


@st.cache_resource(show_spinner=False, max_entries=2)
def _carregar_addons_cacheado(
    caminho_addons: str,
    assinatura: Tuple[Tuple[str, int, int], ...],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """
    Importa os add-ons uma única vez por 'assinatura' de mtime.
    Os dois argumentos entram na chave de cache; `assinatura` não é usada no corpo de propósito.
    """
    del assinatura
    return _importar_addons(Path(caminho_addons))


def carregar_addons(pasta_addons: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Retorna (módulos, erros) reaproveitando o cache enquanto nenhum arquivo for editado."""
    assinatura = _assinatura_projeto(pasta_addons, CORE_DIR)
    modulos, erros = _carregar_addons_cacheado(str(pasta_addons), assinatura)

    # O file watcher do Streamlit pode remover módulos de sys.modules; mantém o registro consistente
    # (necessário, por exemplo, para o unpickle de dataclasses retornadas por funções @st.cache_data).
    for item in modulos:
        sys.modules.setdefault(f"addons.{item['stem']}", item["module"])
    return modulos, erros


def _assinatura_suite(
    pasta_addons: Path,
    pasta_comunidade: Path,
    pasta_core: Path,
) -> Tuple[Tuple[str, int, int], ...]:
    """Assinatura combinada de `addons/`, `community_addons/` e `core/` para invalidar cache."""
    arquivos = _listar_arquivos_addons(pasta_addons) + _listar_arquivos_addons(pasta_comunidade)
    if pasta_core.exists():
        arquivos += sorted(pasta_core.glob("*.py"), key=lambda p: p.name.lower())

    assinatura: List[Tuple[str, int, int]] = []
    for caminho in arquivos:
        try:
            info = caminho.stat()
        except OSError:
            continue
        assinatura.append((str(caminho), info.st_mtime_ns, info.st_size))
    return tuple(assinatura)


@st.cache_resource(show_spinner=False, max_entries=2)
def _carregar_suite_cacheada(
    caminho_addons: str,
    caminho_comunidade: str,
    assinatura: Tuple[Tuple[str, int, int], ...],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]], List[Dict[str, Any]], List[Dict[str, str]]]:
    """Carrega `addons/` e `community_addons/` numa mesma recarga limpa de `core/`."""
    del assinatura
    oficiais, erros_of = _importar_addons(Path(caminho_addons), limpar_core=True, prefixo_modulo="addons")
    comunidade, erros_comm = _importar_addons(
        Path(caminho_comunidade), limpar_core=False, prefixo_modulo="community_addons"
    )
    return oficiais, erros_of, comunidade, erros_comm


def carregar_addons_suite(
    pasta_addons: Path = ADDONS_DIR,
    pasta_comunidade: Path = COMMUNITY_ADDONS_DIR,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]], List[Dict[str, Any]], List[Dict[str, str]]]:
    """Retorna módulos oficiais e da comunidade mantendo `sys.modules` sincronizado."""
    assinatura = _assinatura_suite(pasta_addons, pasta_comunidade, CORE_DIR)
    oficiais, erros_of, comunidade, erros_comm = _carregar_suite_cacheada(
        str(pasta_addons), str(pasta_comunidade), assinatura
    )
    for item in oficiais:
        sys.modules.setdefault(f"addons.{item['stem']}", item["module"])
    for item in comunidade:
        sys.modules.setdefault(f"community_addons.{item['stem']}", item["module"])
    return oficiais, erros_of, comunidade, erros_comm


def _chave_toggle_comunidade(filename: str) -> str:
    return f"glb_comm_toggle_{re.sub(r'\W', '_', str(filename))}"


def filtrar_community_addons_ativos(
    community_addons: Sequence[Dict[str, Any]],
    habilitados: Sequence[str],
) -> List[Dict[str, Any]]:
    """Filtra os add-ons da comunidade habilitados (começam desativados por padrão)."""
    chaves = {str(h).strip() for h in habilitados if isinstance(h, str) and str(h).strip()}
    if not chaves:
        return []
    return [
        item
        for item in community_addons
        if item["filename"] in chaves or item["stem"] in chaves
    ]


def combinar_addons_ativos(
    addons_oficiais: Sequence[Dict[str, Any]],
    community_ativos: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Une add-ons oficiais e da comunidade habilitados ordenados por `ORDER`, sem copiar arquivos."""
    nomes_oficiais = {item["filename"] for item in addons_oficiais}
    combinados: List[Dict[str, Any]] = list(addons_oficiais)
    for item in community_ativos:
        if item["filename"] not in nomes_oficiais:
            combinados.append(item)
    combinados.sort(key=lambda item: (item["order"], item["title"].lower(), item["filename"]))
    return combinados


def extrair_descritores_modulos_ativos(
    addons_carregados: Sequence[Mapping[str, Any]],
) -> List[Tuple[str, str, float]]:
    """Extrai apenas descritores primitivos `(namespace, stem, order)` dos add-ons ativos."""
    descritores: List[Tuple[str, str, float]] = []
    for info in addons_carregados:
        stem = str(info.get("stem", "") or "").strip()
        if not stem:
            continue
        src = str(info.get("source", "") or "").strip()
        mod_nome = str(getattr(info.get("module"), "__name__", "") or "")
        ns = "community_addons" if (src in ("community", "community_addons") or mod_nome.startswith("community_addons.")) else "addons"
        ordem = _normalizar_order_addon(info.get("order", 500.0), padrao=500.0)
        descritores.append((ns, stem, ordem))
    return descritores


def alternar_community_addon_prefs(
    prefs: Mapping[str, Any],
    filename: str,
    ativo: bool,
) -> Dict[str, Any]:
    """Retorna cópia atualizada das preferências ligando/desligando um add-on da comunidade."""
    limpas = ui_theme.sanitizar_preferencias(prefs)
    habilitados = list(limpas["enabled_community_addons"])
    alvo = str(filename).strip()
    if not alvo:
        return limpas
    alvo_stem = Path(alvo).stem
    if ativo:
        if alvo not in habilitados and alvo_stem not in habilitados:
            habilitados.append(alvo)
    else:
        habilitados = [
            item for item in habilitados
            if item != alvo and Path(item).stem != alvo_stem
        ]
    limpas["enabled_community_addons"] = habilitados
    return ui_theme.sanitizar_preferencias(limpas)


# ==============================================================================
# FRAGMENTOS POR ABA
# ==============================================================================
def _criar_fragmento_aba(info_addon: Dict[str, Any]) -> Callable[[Dict[str, Any]], None]:
    """
    Envolve `render(cfg_plot)` do add-on em um @st.fragment com nome exclusivo.
    Interações dentro da aba reexecutam apenas esse fragmento; alterações na barra lateral
    (que alteram cfg_plot) continuam disparando o rerun completo e re-registram o fragmento.
    """
    render_addon = info_addon["module"].render
    titulo = info_addon["title"]
    arquivo = info_addon["filename"]

    def _corpo(cfg_plot: Dict[str, Any]) -> None:
        try:
            render_addon(cfg_plot)
        except Exception as exc:
            st.error(
                f"Ocorreu um erro durante a execução do módulo **{titulo}** "
                f"(`{arquivo}`): {exc}"
            )
            with st.expander("🔍 Ver rastreamento técnico completo (Traceback)", expanded=False):
                st.code(traceback.format_exc(), language="python")

    # Nome/qualname únicos => ID de fragmento estável e distinto por add-on.
    sufixo = re.sub(r"\W", "_", info_addon["stem"])
    _corpo.__name__ = f"fragmento_{sufixo}"
    _corpo.__qualname__ = f"fragmento_{sufixo}"

    return _FRAGMENT(_corpo) if _FRAGMENT is not None else _corpo


_ROTULOS_FONT_FAMILY: Dict[str, str] = {
    "sans-serif": "sans-serif (Arial / Padrão Origin)",
    "serif": "serif (Times New Roman)",
    "monospace": "monospace",
}
_ROTULOS_TICK_DIR: Dict[str, str] = {
    "in": "Para dentro (in — Padrão Origin)",
    "out": "Para fora (out)",
    "inout": "Ambos (inout)",
}


def _sincronizar_widgets_plot_prefs(
    state: MutableMapping[str, Any],
    plot_prefs: Mapping[str, Any],
    *,
    sobrescrever: bool = False,
) -> Dict[str, Any]:
    """Inicializa ou restaura as chaves de widget do Padrão Gráfico em `state` com valores sanitizados."""
    limpas = ui_theme.sanitizar_plot_prefs(plot_prefs)
    mapa = {
        "glb_dim_preset": limpas["preset_id"],
        "glb_palette_id": limpas["palette_id"],
        "glb_font_family": limpas["font_family"],
        "glb_usar_virgula": limpas["usar_virgula"],
        "glb_tick_dir": limpas["tick_dir"],
        "glb_ticks_tr": limpas["ticks_top_right"],
        "glb_minor_ticks": limpas["minor_ticks"],
        "glb_grid_style": limpas["grid_style"],
        "glb_flab": limpas["font_labels"],
        "glb_ftck": limpas["font_ticks"],
        "glb_fleg": limpas["font_legend"],
        "glb_slw": limpas["spine_lw"],
        "glb_legend_mode": limpas["legend_mode"],
        "glb_figw": limpas["fig_w"],
        "glb_figh": limpas["fig_h"],
        "glb_dpi": limpas["export_dpi"],
        "glb_fmt": limpas["export_fmt"],
        "glb_transp": limpas["transparent_bg"],
        "glb_csv_br": limpas["csv_br"],
        "_glb_line_width": limpas["line_width"],
        "_glb_marker_size": limpas["marker_size"],
    }
    opcoes_validas = {
        "glb_dim_preset": tuple(core_presets.PRESETS_DIMENSAO.keys()),
        "glb_palette_id": tuple(core_presets.PALETAS_CORES.keys()),
        "glb_font_family": ui_theme.FONT_FAMILIES_VALIDAS,
        "glb_tick_dir": ui_theme.TICK_DIRS_VALIDOS,
        "glb_grid_style": ui_theme.GRID_STYLES_VALIDOS,
        "glb_legend_mode": core_plotting.MODOS_LEGENDA,
        "glb_dpi": ui_theme.EXPORT_DPIS_VALIDOS,
        "glb_fmt": ui_theme.EXPORT_FMTS_VALIDOS,
    }
    for chave, valor in mapa.items():
        if sobrescrever or chave not in state:
            state[chave] = valor
        elif chave in opcoes_validas and state[chave] not in opcoes_validas[chave]:
            state[chave] = valor
    return limpas


def _aplicar_preset_dimensao_no_estado(
    state: MutableMapping[str, Any],
    preset_id: str,
) -> core_presets.PresetDimensaoPeriodico:
    """Atualiza dimensões, fontes e espessuras em `state` ao selecionar um preset de periódico/slide."""
    preset = core_presets.obter_preset_dimensao(preset_id)
    state["glb_dim_preset"] = preset.id
    state["glb_figw"] = float(preset.fig_w)
    state["glb_figh"] = float(preset.fig_h)
    state["glb_flab"] = int(preset.font_labels)
    state["glb_ftck"] = int(preset.font_ticks)
    state["glb_fleg"] = int(preset.font_legend)
    state["glb_slw"] = float(preset.spine_lw)
    state["_glb_line_width"] = float(preset.line_width)
    state["_glb_marker_size"] = float(preset.marker_size)
    return preset


def _ao_trocar_preset_dimensao() -> None:
    preset_id = str(st.session_state.get("glb_dim_preset", "padrao_lab_suite"))
    if preset_id in core_presets.PRESETS_DIMENSAO:
        _aplicar_preset_dimensao_no_estado(st.session_state, preset_id)


def _registrar_status_prefs(ok: bool, alvo: MutableMapping[str, Any]) -> None:
    if ok:
        alvo.pop(_CHAVE_AVISO_PREFS, None)
    else:
        alvo[_CHAVE_AVISO_PREFS] = (
            "⚠️ Não foi possível salvar `.lab_suite_prefs.json` no disco; "
            "as preferências valem apenas para esta sessão."
        )


def _ao_restaurar_padrao_grafico() -> None:
    prefs_atual = _carregar_prefs_efetivas(st.session_state)
    prefs_resetadas = ui_theme.resetar_plot_prefs(prefs_atual)
    st.session_state[_CHAVE_PREFS_SESSAO] = dict(prefs_resetadas)
    _registrar_status_prefs(ui_theme.salvar_preferencias(prefs_resetadas), st.session_state)
    _sincronizar_widgets_plot_prefs(
        st.session_state,
        ui_theme.obter_plot_prefs(prefs_resetadas),
        sobrescrever=True,
    )


def _ao_trocar_tema(
    *,
    estado: Optional[MutableMapping[str, Any]] = None,
    caminho_prefs: Optional[Path] = None,
) -> None:
    """Persiste o tema selecionado na sidebar antes do ciclo de renderização de `main()`."""
    alvo = st.session_state if estado is None else estado
    tema_novo = ui_theme.normalizar_tema(alvo.get("glb_ui_theme"))
    prefs_at = _carregar_prefs_efetivas(alvo, caminho_prefs=caminho_prefs)
    if tema_novo != ui_theme.normalizar_tema(prefs_at.get("theme")):
        prefs_at["theme"] = tema_novo
        alvo[_CHAVE_PREFS_SESSAO] = dict(prefs_at)
        ok = (
            ui_theme.salvar_preferencias(prefs_at)
            if caminho_prefs is None
            else ui_theme.salvar_preferencias(prefs_at, caminho_prefs)
        )
        _registrar_status_prefs(ok, alvo)


def _ao_recarregar_addons() -> None:
    """Limpa caches de importação dos add-ons antes da reexecução natural do Streamlit."""
    _carregar_addons_cacheado.clear()
    _carregar_suite_cacheada.clear()


def _ao_instalar_addons(
    *,
    estado: Optional[MutableMapping[str, Any]] = None,
    pasta_addons: Optional[Path] = None,
    limpar_cache: bool = True,
) -> Tuple[List[str], List[str]]:
    """Valida e grava add-ons enviados via sidebar antes do ciclo de renderização."""
    alvo = st.session_state if estado is None else estado
    destino_dir = ADDONS_DIR if pasta_addons is None else Path(pasta_addons)
    novos_arquivos = alvo.get("glb_addon_uploader") or []
    sobrescrever = bool(alvo.get("glb_addon_overwrite", True))

    instalados: List[str] = []
    falhas: List[str] = []
    try:
        destino_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        falhas.append(f"Erro ao preparar pasta de add-ons `{destino_dir}`: {exc}")
        alvo["msg_addon_erro"] = "\n\n".join(falhas)
        return instalados, falhas

    for arq in novos_arquivos:
        stem_limpo = re.sub(r"[^\w]+", "_", Path(arq.name).stem).strip("_")
        if not stem_limpo:
            stem_limpo = "addon_custom"
        nome_final = f"{stem_limpo}.py"
        destino = destino_dir / nome_final

        if destino.exists() and not sobrescrever:
            falhas.append(f"`{nome_final}` já existe (marque a opção de sobrescrever).")
            continue

        valido, resultado = validar_codigo_addon(arq.getvalue(), nome_final)
        if not valido:
            falhas.append(resultado)
            continue

        try:
            destino.write_text(resultado, encoding="utf-8")
        except OSError as exc:
            falhas.append(f"Erro ao gravar `{nome_final}`: {exc}")
            continue
        alvo[_chave_visibilidade_addon(stem_limpo)] = True
        instalados.append(nome_final)

    if instalados:
        alvo["msg_addon_sucesso"] = (
            f"Add-on(s) instalado(s) com sucesso: {', '.join(instalados)}"
        )
        if limpar_cache:
            _ao_recarregar_addons()
    if falhas:
        alvo["msg_addon_erro"] = "\n\n".join(falhas)
    return instalados, falhas


def _ao_alternar_community_addon(
    filename: str,
    stem: str,
    chave_toggle: str,
    *,
    estado: Optional[MutableMapping[str, Any]] = None,
    caminho_prefs: Optional[Path] = None,
) -> None:
    """Persiste ativação/desativação de add-on comunitário antes de `main()` recarregar abas."""
    alvo = st.session_state if estado is None else estado
    ativo = bool(alvo.get(chave_toggle, False))
    prefs_at = _carregar_prefs_efetivas(alvo, caminho_prefs=caminho_prefs)
    novas_prefs = alternar_community_addon_prefs(prefs_at, filename, ativo)
    alvo[_CHAVE_PREFS_SESSAO] = dict(novas_prefs)
    if novas_prefs != prefs_at:
        ok = (
            ui_theme.salvar_preferencias(novas_prefs)
            if caminho_prefs is None
            else ui_theme.salvar_preferencias(novas_prefs, caminho_prefs)
        )
        _registrar_status_prefs(ok, alvo)
    if ativo:
        alvo[_chave_visibilidade_addon(stem)] = True


def render_sidebar_global(
    addons_ativos: List[Dict[str, Any]],
    erros_addons: List[Dict[str, str]],
    *,
    community_addons: Optional[List[Dict[str, Any]]] = None,
    erros_comunidade: Optional[List[Dict[str, str]]] = None,
    prefs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Constrói a barra lateral global de tema, biblioteca comunitária, padrão OriginPro e instalador."""
    prefs_atuais = ui_theme.sanitizar_preferencias(prefs) if prefs is not None else _carregar_prefs_efetivas(st.session_state)
    tema_atual = ui_theme.normalizar_tema(prefs_atuais.get("theme"))

    ui_theme.render_cabecalho_sidebar(APP_ICON_PATH)

    if st.session_state.get("glb_ui_theme") not in ui_theme.TEMAS_VALIDOS:
        st.session_state["glb_ui_theme"] = tema_atual
    st.sidebar.selectbox(
        "🎨 Tema da Interface",
        options=list(ui_theme.TEMAS_VALIDOS),
        format_func=lambda k: ui_theme.ROTULOS_TEMAS.get(k, k),
        key="glb_ui_theme",
        on_change=_ao_trocar_tema,
    )

    st.sidebar.markdown("---")
    st.sidebar.title("⚙️ Padrão Gráfico (Origin)")

    _sincronizar_widgets_plot_prefs(
        st.session_state,
        ui_theme.obter_plot_prefs(prefs_atuais),
        sobrescrever=False,
    )

    preset_ids = list(core_presets.PRESETS_DIMENSAO.keys())
    preset_id_sel = str(
        st.sidebar.selectbox(
            "📐 Preset de Dimensão / Periódico",
            options=preset_ids,
            format_func=lambda pid: core_presets.PRESETS_DIMENSAO[pid].nome,
            key="glb_dim_preset",
            on_change=_ao_trocar_preset_dimensao,
            help="Ajusta automaticamente largura, altura, fontes e espessuras em polegadas (cm → pol).",
        )
    )

    with st.sidebar.expander("🖋️ Fontes, Eixos e Ticks", expanded=True):
        font_family = str(
            st.selectbox(
                "Família da Fonte",
                options=list(ui_theme.FONT_FAMILIES_VALIDAS),
                format_func=lambda f: _ROTULOS_FONT_FAMILY.get(f, f),
                key="glb_font_family",
            )
        )

        usar_virgula = bool(
            st.radio(
                "Separador Decimal nos Gráficos",
                options=[True, False],
                format_func=lambda v: (
                    "Vírgula (12,34 — Padrão BR/ABNT)"
                    if v
                    else "Ponto (12.34 — Artigos Internacionais)"
                ),
                key="glb_usar_virgula",
            )
        )

        tick_dir = str(
            st.selectbox(
                "Direção dos Ticks",
                options=list(ui_theme.TICK_DIRS_VALIDOS),
                format_func=lambda d: _ROTULOS_TICK_DIR.get(d, d),
                key="glb_tick_dir",
            )
        )

        ticks_top_right = bool(st.checkbox("Mostrar ticks no topo e direita", key="glb_ticks_tr"))
        minor_ticks = bool(st.checkbox("Ativar sub-divisões (Minor Ticks)", key="glb_minor_ticks"))
        grid_style = str(
            st.selectbox(
                "Grade de fundo (Grid)",
                options=list(ui_theme.GRID_STYLES_VALIDOS),
                key="glb_grid_style",
            )
        )

        c_f1, c_f2 = st.columns(2)
        font_labels = int(c_f1.number_input("Fonte Eixos", min_value=6, max_value=24, step=1, key="glb_flab"))
        font_ticks = int(c_f2.number_input("Fonte Ticks", min_value=6, max_value=22, step=1, key="glb_ftck"))

        c_f3, c_f4 = st.columns(2)
        font_legend = int(c_f3.number_input("Fonte Legenda", min_value=6, max_value=22, step=1, key="glb_fleg"))
        spine_lw = float(c_f4.number_input("Espessura Borda", min_value=0.5, max_value=3.5, step=0.1, key="glb_slw"))

        palette_id = str(
            st.selectbox(
                "Paleta de Cores Global",
                options=list(core_presets.PALETAS_CORES.keys()),
                format_func=lambda pid: core_presets.ROTULOS_PALETAS.get(pid, pid),
                key="glb_palette_id",
            )
        )

        legend_mode = str(
            st.selectbox(
                "Posição da Legenda",
                options=list(core_plotting.MODOS_LEGENDA),
                format_func=lambda m: core_plotting.ROTULOS_MODOS_LEGENDA.get(m, m),
                key="glb_legend_mode",
            )
        )

    with st.sidebar.expander("🖼️ Dimensões, Imagem e CSV", expanded=True):
        c_w, c_h = st.columns(2)
        fig_w = float(c_w.number_input("Largura (pol)", min_value=2.0, max_value=18.0, step=0.05, key="glb_figw"))
        fig_h = float(c_h.number_input("Altura (pol)", min_value=1.8, max_value=14.0, step=0.05, key="glb_figh"))

        c_d, c_fmt = st.columns(2)
        export_dpi = int(c_d.selectbox("Resolução (DPI)", options=list(ui_theme.EXPORT_DPIS_VALIDOS), key="glb_dpi"))
        export_fmt = str(c_fmt.selectbox("Formato Figura", options=list(ui_theme.EXPORT_FMTS_VALIDOS), key="glb_fmt"))

        transparent_bg = bool(st.checkbox("Fundo transparente na imagem", key="glb_transp"))
        csv_br = bool(
            st.radio(
                "Padrão de Exportação CSV",
                options=[False, True],
                format_func=lambda v: (
                    "Excel Brasil ( ; e , | UTF-8 BOM )"
                    if v
                    else "Internacional ( , e . | UTF-8 )"
                ),
                key="glb_csv_br",
            )
        )

    st.sidebar.button(
        "↺ Restaurar padrão",
        key="glb_reset_plot_prefs",
        on_click=_ao_restaurar_padrao_grafico,
        use_container_width=True,
        help="Restaura fontes, dimensões, legenda e exportação para os padrões do Lab Suite.",
    )

    with st.sidebar.expander("🧩 Instalar / Gerenciar Add-ons", expanded=False):
        if addons_ativos:
            _sincronizar_visibilidade_addons(addons_ativos, st.session_state)
            stems_disponiveis = [a["stem"] for a in addons_ativos]
            n_visiveis = sum(
                1 for a in addons_ativos
                if bool(st.session_state.get(_chave_visibilidade_addon(a["stem"]), True))
            )
            st.markdown(f"**Abas visíveis ({n_visiveis}/{len(addons_ativos)}):**")
            st.caption("Ative quais add-ons aparecem nas abas superiores (não apaga arquivos de `addons/`).")

            c_vis_1, c_vis_2 = st.columns(2)
            c_vis_1.button(
                "Todos",
                use_container_width=True,
                key="btn_addons_marcar_todos",
                on_click=_definir_visibilidade_todos_addons,
                args=(stems_disponiveis, True),
            )
            c_vis_2.button(
                "Nenhum",
                use_container_width=True,
                key="btn_addons_desmarcar_todos",
                on_click=_definir_visibilidade_todos_addons,
                args=(stems_disponiveis, False),
            )

            for a in addons_ativos:
                ordem_fmt = int(a["order"]) if float(a["order"]).is_integer() else a["order"]
                st.toggle(
                    f"{a['icon']} {a['title']}",
                    key=_chave_visibilidade_addon(a["stem"]),
                    help=f"ORDER = {ordem_fmt} | Arquivo: {a['filename']}",
                )
            st.divider()

        st.caption(
            "Envie um arquivo `.py` seguindo o contrato de `addons/_template_addon.py` "
            "para adicioná-lo automaticamente como uma nova aba."
        )
        novos_arquivos = st.file_uploader(
            "Selecionar módulo(s) .py",
            type=["py"],
            accept_multiple_files=True,
            key="glb_addon_uploader",
        )
        sobrescrever = st.checkbox(
            "Permitir atualizar/sobrescrever add-on existente",
            value=True,
            key="glb_addon_overwrite",
        )

        if novos_arquivos:
            st.button(
                "📥 Validar e Instalar Add-on(s)",
                use_container_width=True,
                key="btn_instalar_addon",
                on_click=_ao_instalar_addons,
            )

        if "msg_addon_sucesso" in st.session_state:
            st.success(st.session_state.pop("msg_addon_sucesso"))
        if "msg_addon_erro" in st.session_state:
            st.error(st.session_state.pop("msg_addon_erro"))

        st.caption(
            "Recarga automática: os módulos só são reimportados quando algum arquivo de "
            "`addons/` ou `core/` é editado. Use o botão abaixo para forçar a recarga."
        )
        st.button(
            "🔄 Recarregar Pasta addons/",
            use_container_width=True,
            key="btn_reload_addons",
            on_click=_ao_recarregar_addons,
        )

        if erros_addons:
            st.warning(f"{len(erros_addons)} módulo(s) com falha de importação:")
            for err in erros_addons:
                st.caption(f"❌ `{err['arquivo']}`")
                st.code(err["erro"], language="text")

    community_lista = community_addons if community_addons is not None else []
    erros_comm_lista = erros_comunidade if erros_comunidade is not None else []
    habilitados_comm = set(prefs_atuais.get("enabled_community_addons", []))
    arquivos_oficiais = {p.name for p in _listar_arquivos_addons(ADDONS_DIR)}

    with st.sidebar.expander("🌐 Biblioteca da Comunidade", expanded=False):
        st.caption(
            "Ative add-ons opcionais de `community_addons/` sem copiar arquivos para `addons/` "
            "(preserva atualizações via Git)."
        )
        if not community_lista:
            st.caption("Nenhum add-on disponível em `community_addons/`.")
        else:
            for ca in community_lista:
                if ca["filename"] in arquivos_oficiais:
                    st.caption(f"{ca['icon']} **{ca['title']}** — já presente em `addons/`.")
                    continue

                habilitado_pref = ca["filename"] in habilitados_comm or ca["stem"] in habilitados_comm
                ordem_fmt = int(ca["order"]) if float(ca["order"]).is_integer() else ca["order"]
                chave_tog = _chave_toggle_comunidade(ca["filename"])
                if chave_tog not in st.session_state or _CHAVE_PREFS_SESSAO in st.session_state:
                    st.session_state[chave_tog] = bool(habilitado_pref)
                st.toggle(
                    f"{ca['icon']} {ca['title']}",
                    key=chave_tog,
                    on_change=_ao_alternar_community_addon,
                    args=(ca["filename"], ca["stem"], chave_tog),
                    help=f"community_addons/{ca['filename']} | ORDER = {ordem_fmt}",
                )

        if erros_comm_lista:
            st.warning(f"{len(erros_comm_lista)} módulo(s) comunitário(s) com erro:")
            for err in erros_comm_lista:
                st.caption(f"❌ `{err['arquivo']}`")
                st.code(err["erro"], language="text")

    st.sidebar.markdown("---")
    if _CHAVE_VERSAO_LOCAL not in st.session_state:
        st.session_state[_CHAVE_VERSAO_LOCAL] = core_versao.obter_versao_local(BASE_DIR)
    info_versao = st.session_state[_CHAVE_VERSAO_LOCAL]
    rotulo_versao = core_versao.formatar_versao_curta(info_versao)
    data_commit = str(info_versao.get("data") or "").strip() if isinstance(info_versao, Mapping) else ""
    sufixo_data = f" ({data_commit})" if data_commit else ""
    st.sidebar.caption(f"Versão: `{rotulo_versao}`{sufixo_data}")

    if st.sidebar.button(
        "🔄 Verificar atualizações",
        key="glb_btn_verificar_atualizacao",
        use_container_width=True,
        help="Consulta se há commits novos no repositório remoto sem alterar arquivos locais.",
    ):
        st.session_state[_CHAVE_STATUS_ATUALIZACAO] = core_versao.verificar_atualizacao_remota(BASE_DIR)

    status_upd = st.session_state.get(_CHAVE_STATUS_ATUALIZACAO)
    if isinstance(status_upd, Mapping):
        estado_upd = status_upd.get("status")
        if estado_upd == "atualizado":
            st.sidebar.caption("✅ Lab Suite está atualizado.")
        elif estado_upd == "desatualizado":
            c_rem = status_upd.get("commit_remoto")
            detalhe_rem = f" (`{c_rem}`)" if c_rem else ""
            st.sidebar.warning(
                f"⬆️ Atualização disponível{detalhe_rem}. Execute **Atualizar Lab Suite (`atualizar.bat`)**."
            )
        elif estado_upd == "indisponivel":
            st.sidebar.caption("ℹ️ Não foi possível verificar atualizações (offline ou sem Git configurado).")

    line_width = float(st.session_state.get("_glb_line_width", 1.5))
    marker_size = float(st.session_state.get("_glb_marker_size", 4.5))
    legend_mode_norm = core_plotting.normalizar_modo_legenda(legend_mode)

    novas_plot_prefs = {
        "preset_id": preset_id_sel,
        "palette_id": palette_id,
        "font_family": font_family,
        "usar_virgula": usar_virgula,
        "tick_dir": tick_dir,
        "ticks_top_right": ticks_top_right,
        "minor_ticks": minor_ticks,
        "grid_style": grid_style,
        "legend_mode": legend_mode_norm,
        "fig_w": fig_w,
        "fig_h": fig_h,
        "font_labels": font_labels,
        "font_ticks": font_ticks,
        "font_legend": font_legend,
        "spine_lw": spine_lw,
        "line_width": line_width,
        "marker_size": marker_size,
        "export_dpi": export_dpi,
        "export_fmt": export_fmt,
        "transparent_bg": transparent_bg,
        "csv_br": csv_br,
    }
    prefs_atualizadas, plot_mudou = ui_theme.atualizar_plot_prefs(prefs_atuais, novas_plot_prefs)
    if plot_mudou:
        st.session_state[_CHAVE_PREFS_SESSAO] = dict(prefs_atualizadas)
        _registrar_status_prefs(ui_theme.salvar_preferencias(prefs_atualizadas), st.session_state)

    aviso_prefs = st.session_state.get(_CHAVE_AVISO_PREFS)
    if isinstance(aviso_prefs, str) and aviso_prefs.strip():
        st.sidebar.caption(aviso_prefs)

    return {
        "preset_id": preset_id_sel,
        "palette_id": palette_id,
        "palette": tuple(core_presets.PALETAS_CORES[palette_id]),
        "font_family": font_family,
        "usar_virgula": usar_virgula,
        "tick_dir": tick_dir,
        "ticks_top_right": ticks_top_right,
        "minor_ticks": minor_ticks,
        "grid_style": grid_style,
        "font_labels": font_labels,
        "font_ticks": font_ticks,
        "font_legend": font_legend,
        "legend_mode": legend_mode_norm,
        "spine_lw": spine_lw,
        "line_width": line_width,
        "marker_size": marker_size,
        "fig_w": fig_w,
        "fig_h": fig_h,
        "export_dpi": export_dpi,
        "export_fmt": export_fmt,
        "transparent_bg": transparent_bg,
        "csv_br": csv_br,
    }


def main() -> None:
    prefs = _carregar_prefs_efetivas(st.session_state)
    ui_theme.aplicar_tema(prefs["theme"])

    addons_oficiais, erros_oficiais, community_disponiveis, erros_comunidade = carregar_addons_suite(
        ADDONS_DIR, COMMUNITY_ADDONS_DIR
    )
    if (
        sys.modules.get("core.plotting") is not core_plotting
        or sys.modules.get("core.presets_export") is not core_presets
        or sys.modules.get("core.ui_theme") is not ui_theme
        or sys.modules.get("core.versao") is not core_versao
    ):
        _sincronizar_referencias_core()
    community_ativos = filtrar_community_addons_ativos(
        community_disponiveis, prefs["enabled_community_addons"]
    )
    addons_carregados = combinar_addons_ativos(addons_oficiais, community_ativos)
    st.session_state[CHAVE_MODULOS_ATIVOS] = extrair_descritores_modulos_ativos(addons_carregados)
    _sincronizar_visibilidade_addons(addons_carregados, st.session_state)

    cfg_plot = render_sidebar_global(
        addons_carregados,
        erros_oficiais,
        community_addons=community_disponiveis,
        erros_comunidade=erros_comunidade,
        prefs=prefs,
    )

    st.title("⚡ Central Analítica Modular")
    st.caption(
        "Motor genérico de leitura, plotagem no padrão OriginPro e exportação para "
        "add-ons modulares de caracterização e análise experimental."
    )

    if not addons_carregados:
        st.info(
            "Nenhum Add-on ativo encontrado na pasta `addons/`. "
            "Adicione seus arquivos `addon_*.py` na pasta `addons/` ou ative módulos da comunidade na barra lateral."
        )
        if erros_oficiais:
            st.error("Foram detectados erros ao carregar arquivos presentes em `addons/`:")
            for err in erros_oficiais:
                with st.expander(f"Ver detalhes de erro em `{err['arquivo']}`", expanded=True):
                    st.code(err["erro"], language="python")
        return

    addons_visiveis = _filtrar_addons_visiveis(addons_carregados, st.session_state)
    if not addons_visiveis:
        _resolver_aba_ativa([], st.session_state)
        st.info(
            "Todos os add-ons carregados estão ocultos no momento. "
            "Para exibir as abas novamente, abra **🧩 Instalar / Gerenciar Add-ons** na barra lateral "
            "e marque os módulos desejados (ou clique no botão abaixo)."
        )
        st.button(
            "✅ Reativar todos os add-ons",
            key="btn_reativar_todos_addons_main",
            on_click=_definir_visibilidade_todos_addons,
            args=([a["stem"] for a in addons_carregados], True),
        )
        return

    rotulos_abas = _rotulos_abas_unicos(addons_visiveis)
    aba_ativa = _selecionar_aba_ativa(rotulos_abas, st.session_state)
    if aba_ativa is not None:
        st.divider()
        _executar_aba_ativa(addons_visiveis, rotulos_abas, aba_ativa, cfg_plot)


if __name__ == "__main__":
    main()