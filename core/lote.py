# -*- coding: utf-8 -*-
"""
core/lote.py
Lógica PURA (nenhuma chamada st.*) do Processamento em Lote por Amostra Canônica.

O que existe aqui (e é testável fora do Streamlit):
  - Modelo do plano: LinhaPlano (arquivo -> amostra canônica, técnica, saídas, grupo do gráfico) e PlanoLote.
  - Sugestões não-bloqueantes de amostra canônica e de técnica a partir do nome do arquivo.
  - Ações rápidas sobre o plano (aplicar amostra/prefixo/técnica/saídas/grupo do gráfico, resetar) e agrupamento por amostra.
  - Validação do plano (colisões, réplicas, técnicas misturadas no mesmo gráfico, campos faltando) com mensagens claras por linha.
  - Plano em JSON (exportar/importar) e reaplicação sobre os arquivos enviados (por nome + hash).
  - Execução em lote com ISOLAMENTO DE ERROS por arquivo/grupo e registro em core.resultados.

As técnicas são INJETADAS (dict id -> TecnicaLote): o módulo não importa nenhum add-on. Os adaptadores reais
(que reaproveitam as funções puras dos add-ons existentes) ficam em core/lote_tecnicas.py.

Identidade do registro: (técnica, amostra canônica). Vários arquivos no mesmo par são "réplicas" e são
consolidados pela própria técnica. O lote registra com origem fixa ORIGEM_LOTE: as abas de análise (que
espelham o próprio estado com `sincronizar`) nunca apagam registros do lote.
"""

import hashlib
import json
import math
import re
import sys
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from core import resultados as registro_central
from core.parsers import OpcoesParser

# ==============================================================================
# CONSTANTES
# ==============================================================================
ORIGEM_LOTE = "addon_lote_amostras"
SCHEMA_PLANO = 1
TIPO_PLANO = "plano_lote_amostras"
TAMANHO_MAX_AMOSTRA = 120

PENDENTE = "pendente"
OK = "ok"
ERRO = "erro"
IGNORADO = "ignorado"
STATUS_VALIDOS = (PENDENTE, OK, ERRO, IGNORADO)

PERFIL_PADRAO = "Padrão da técnica"
PERFIL_METRICAS = "Somente métricas"
PERFIL_TODOS = "Todos os gráficos"
PERFIS_SAIDA = (PERFIL_PADRAO, PERFIL_METRICAS, PERFIL_TODOS)

CONFLITO_SUBSTITUIR = "Substituir o registro existente"
CONFLITO_MANTER = "Manter o registro existente (ignorar o item)"
POLITICAS_CONFLITO = (CONFLITO_SUBSTITUIR, CONFLITO_MANTER)

DATA_NENHUMA = "Sem data"
DATA_FIXA = "Data fixa (da série)"
DATA_NOME = "Data encontrada no nome do arquivo"
MODOS_DATA = (DATA_NENHUMA, DATA_FIXA, DATA_NOME)

NIVEL_ERRO = "erro"
NIVEL_AVISO = "aviso"

CHAVE_MODULOS_ATIVOS = "_suite_modulos_ativos"
TIPOS_PARAMETRO_LOTE = ("bool", "int", "float", "select", "text", "range_optional")
_RE_ID_TECNICA = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
MARCADORES_CONJUNTA = ("o", "s", "^", "D", "v", "P", "X", "<", ">")


# ==============================================================================
# CONTRATO DAS TÉCNICAS (injetado ou descoberto dinamicamente de add-ons)
# ==============================================================================
@dataclass(frozen=True)
class SaidaLote:
    """Uma saída gráfica selecionável (id estável + rótulo para a interface)."""

    id: str
    rotulo: str


@dataclass(frozen=True)
class ParametroLote:
    """Definição declarativa de um parâmetro configurável na UI do lote (zero chamadas st.*)."""

    chave: str
    rotulo: str
    tipo: str  # "bool" | "int" | "float" | "select" | "text" | "range_optional"
    padrao: Any
    opcoes: Tuple[Any, ...] = ()
    rotulos_opcoes: Mapping[Any, str] = field(default_factory=dict)
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    step: Optional[float] = None
    formato: Optional[str] = None
    ajuda: str = ""
    visivel_se: Optional[Tuple[str, Any]] = None


@dataclass
class ArquivoParseado:
    """Um arquivo já lido pelo parser da técnica (retorno bruto do extrator em `dados`)."""

    nome: str
    dados: Any
    meta: Any = None


@dataclass
class SubResultado:
    """
    Resultado de um (amostra, técnica). `sufixo` vazio = a própria amostra canônica; arquivos com vários
    espectros (ex.: planilha multi-amostra do Cary) devolvem um SubResultado por espectro, e o nome final
    fica '<amostra canônica> · <sufixo>'. `dados` guarda os insumos dos gráficos e NUNCA é persistido.
    """

    sufixo: str = ""
    metricas: Dict[str, Any] = field(default_factory=dict)
    unidades: Dict[str, str] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    dados: Dict[str, Any] = field(default_factory=dict)
    avisos: List[str] = field(default_factory=list)


@dataclass
class TecnicaLote:
    """
    Adaptador de uma técnica para o lote.
      parsear(conteudo, nome, opcoes_parser, params)  -> retorno bruto do extrator da técnica
      calcular(grupo_parseado, params)                -> List[SubResultado] (grupo = réplicas da mesma amostra)
      gerar_saida(sub, id_saida, cfg_plot)            -> matplotlib Figure (sob demanda)
    """

    id: str
    rotulo: str
    tecnica_resultados: str
    extensoes: Tuple[str, ...]
    palavras_chave: Tuple[str, ...]
    saidas: Tuple[SaidaLote, ...]
    saidas_padrao: Tuple[str, ...]
    parametros_padrao: Dict[str, Any]
    parsear: Callable[[bytes, str, OpcoesParser, Dict[str, Any]], Any]
    calcular: Callable[[List[ArquivoParseado], Dict[str, Any]], List[SubResultado]]
    gerar_saida: Optional[Callable[[SubResultado, str, dict], Any]] = None
    permite_replicas: bool = True
    descricao: str = ""
    gerar_figura_grupo: Optional[Callable[..., Any]] = None
    parametros_schema: Tuple[ParametroLote, ...] = ()
    render_parametros: Optional[Callable[[str, Dict[str, Any], Callable[[str], str]], Dict[str, Any]]] = None
    preparar_subs_exibicao: Optional[Callable[[str, List[SubResultado], Sequence[str]], List[Tuple[SubResultado, List[str]]]]] = None
    exportar_zip_extra: Optional[Callable[[Any, Sequence[Tuple[str, List[SubResultado]]], dict, Dict[str, Any]], None]] = None
    substitui_zip_figuras_padrao: bool = False
    ordem: float = 500.0
    origem_modulo: str = ""


Tecnicas = Mapping[str, TecnicaLote]


def _campo_spec(obj: Any, nome: str, padrao: Any = ...) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(nome, padrao) if padrao is not ... else obj[nome]
    if padrao is not ...:
        return getattr(obj, nome, padrao)
    return getattr(obj, nome)


def _normalizar_saida(item: Any) -> SaidaLote:
    if isinstance(item, SaidaLote):
        sid, rot = item.id, item.rotulo
    elif isinstance(item, Mapping):
        sid, rot = item.get("id"), item.get("rotulo")
    elif isinstance(item, (tuple, list)) and len(item) == 2:
        sid, rot = item[0], item[1]
    elif hasattr(item, "id") and hasattr(item, "rotulo"):
        sid, rot = getattr(item, "id"), getattr(item, "rotulo")
    else:
        raise ValueError(f"Saída de lote inválida: {item!r}")
    sid_s = str(sid or "").strip()
    rot_s = str(rot or "").strip()
    if not sid_s or not rot_s:
        raise ValueError(f"SaidaLote requer 'id' e 'rotulo' não vazios: {item!r}")
    return SaidaLote(id=sid_s, rotulo=rot_s)


def _normalizar_parametro(item: Any) -> ParametroLote:
    if isinstance(item, Mapping):
        chave = item.get("chave")
        rotulo = item.get("rotulo")
        tipo = item.get("tipo")
        padrao = item.get("padrao")
        opcoes = item.get("opcoes", ())
        rotulos_opcoes = item.get("rotulos_opcoes", {})
        min_val = item.get("min_val")
        max_val = item.get("max_val")
        step = item.get("step")
        formato = item.get("formato")
        ajuda = item.get("ajuda", "")
        visivel_se = item.get("visivel_se")
    elif hasattr(item, "chave") and hasattr(item, "rotulo") and hasattr(item, "tipo"):
        chave = getattr(item, "chave")
        rotulo = getattr(item, "rotulo")
        tipo = getattr(item, "tipo")
        padrao = getattr(item, "padrao")
        opcoes = getattr(item, "opcoes", ())
        rotulos_opcoes = getattr(item, "rotulos_opcoes", {})
        min_val = getattr(item, "min_val", None)
        max_val = getattr(item, "max_val", None)
        step = getattr(item, "step", None)
        formato = getattr(item, "formato", None)
        ajuda = getattr(item, "ajuda", "")
        visivel_se = getattr(item, "visivel_se", None)
    else:
        raise ValueError(f"ParametroLote inválido: {item!r}")

    chave_s = str(chave or "").strip()
    rotulo_s = str(rotulo or "").strip()
    tipo_s = str(tipo or "").strip()
    if not chave_s or not rotulo_s:
        raise ValueError(f"ParametroLote requer 'chave' e 'rotulo' não vazios: {item!r}")
    if tipo_s not in TIPOS_PARAMETRO_LOTE:
        raise ValueError(f"Tipo de parâmetro inválido '{tipo_s}' em '{chave_s}'.")
    opcoes_t = tuple(opcoes or ())
    if tipo_s == "select" and not opcoes_t:
        raise ValueError(f"Parâmetro select '{chave_s}' requer 'opcoes' não vazias.")
    if visivel_se is not None:
        if not isinstance(visivel_se, (tuple, list)) or len(visivel_se) != 2 or not str(visivel_se[0]).strip():
            raise ValueError(f"'visivel_se' inválido em '{chave_s}': {visivel_se!r}")
        visivel_norm: Optional[Tuple[str, Any]] = (str(visivel_se[0]).strip(), visivel_se[1])
    else:
        visivel_norm = None

    return ParametroLote(
        chave=chave_s,
        rotulo=rotulo_s,
        tipo=tipo_s,
        padrao=padrao,
        opcoes=opcoes_t,
        rotulos_opcoes=dict(rotulos_opcoes or {}),
        min_val=float(min_val) if min_val is not None else None,
        max_val=float(max_val) if max_val is not None else None,
        step=float(step) if step is not None else None,
        formato=str(formato) if formato is not None else None,
        ajuda=str(ajuda or ""),
        visivel_se=visivel_norm,
    )


def normalizar_spec_lote(
    spec: Any,
    *,
    ordem_padrao: float = 500.0,
    origem_modulo: str = "",
) -> TecnicaLote:
    """Valida e normaliza uma especificação (`TecnicaLote`, duck-typed ou `dict`) para `TecnicaLote`."""
    try:
        tid_raw = _campo_spec(spec, "id")
        rotulo_raw = _campo_spec(spec, "rotulo")
        tec_res_raw = _campo_spec(spec, "tecnica_resultados", None)
        parsear = _campo_spec(spec, "parsear")
        calcular = _campo_spec(spec, "calcular")
    except (KeyError, AttributeError) as exc:
        raise ValueError(f"Especificação de lote incompleta: falta {exc}") from exc

    tid = str(tid_raw or "").strip()
    if not tid or not _RE_ID_TECNICA.match(tid):
        raise ValueError(f"ID de técnica inválido '{tid_raw}': use apenas [a-z0-9_-] começando por letra/dígito.")
    rotulo = str(rotulo_raw or "").strip()
    if not rotulo:
        raise ValueError(f"Técnica '{tid}': 'rotulo' não pode ser vazio.")
    tec_res = str(tec_res_raw if tec_res_raw is not None else rotulo).strip()
    if not tec_res:
        raise ValueError(f"Técnica '{tid}': 'tecnica_resultados' não pode ser vazio.")
    if not callable(parsear):
        raise ValueError(f"Técnica '{tid}': 'parsear' deve ser chamável.")
    if not callable(calcular):
        raise ValueError(f"Técnica '{tid}': 'calcular' deve ser chamável.")

    callbacks_opc = {
        "gerar_saida": _campo_spec(spec, "gerar_saida", None),
        "gerar_figura_grupo": _campo_spec(spec, "gerar_figura_grupo", None),
        "render_parametros": _campo_spec(spec, "render_parametros", None),
        "preparar_subs_exibicao": _campo_spec(spec, "preparar_subs_exibicao", None),
        "exportar_zip_extra": _campo_spec(spec, "exportar_zip_extra", None),
    }
    for nome_cb, fn_cb in callbacks_opc.items():
        if fn_cb is not None and not callable(fn_cb):
            raise ValueError(f"Técnica '{tid}': '{nome_cb}' deve ser chamável ou None.")

    ext_brutas = _campo_spec(spec, "extensoes", ()) or ()
    extensoes = tuple(
        e if e.startswith(".") else f".{e}"
        for e in (str(x).strip().casefold() for x in ext_brutas)
        if e
    )
    kw_brutas = _campo_spec(spec, "palavras_chave", ()) or ()
    palavras_chave = tuple(
        k for k in (str(x).strip().casefold() for x in kw_brutas) if k
    )

    saidas = tuple(_normalizar_saida(s) for s in (_campo_spec(spec, "saidas", ()) or ()))
    ids_saidas = [s.id for s in saidas]
    if len(ids_saidas) != len(set(ids_saidas)):
        raise ValueError(f"Técnica '{tid}': IDs de saída duplicados em 'saidas'.")
    ids_validos = set(ids_saidas)
    saidas_padrao = tuple(str(x).strip() for x in (_campo_spec(spec, "saidas_padrao", ()) or ()) if str(x).strip())
    for sp in saidas_padrao:
        if sp not in ids_validos:
            raise ValueError(f"Técnica '{tid}': saída padrão '{sp}' não existe em 'saidas'.")

    params_brutos = _campo_spec(spec, "parametros_padrao", {})
    if params_brutos is None:
        params_brutos = {}
    if not isinstance(params_brutos, Mapping):
        raise ValueError(f"Técnica '{tid}': 'parametros_padrao' deve ser um mapeamento.")
    parametros_padrao = {str(k): v for k, v in params_brutos.items()}
    try:
        json.dumps(parametros_padrao, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Técnica '{tid}': 'parametros_padrao' não é serializável em JSON: {exc}") from exc

    schema_bruto = _campo_spec(spec, "parametros_schema", ()) or ()
    parametros_schema = tuple(_normalizar_parametro(p) for p in schema_bruto)
    chaves_schema = [p.chave for p in parametros_schema]
    if len(chaves_schema) != len(set(chaves_schema)):
        raise ValueError(f"Técnica '{tid}': chaves duplicadas em 'parametros_schema'.")

    ordem_val = _campo_spec(spec, "ordem", None)
    if ordem_val is None:
        ordem_num = float(ordem_padrao)
    elif isinstance(ordem_val, bool) or not isinstance(ordem_val, (int, float)) or not math.isfinite(float(ordem_val)):
        raise ValueError(f"Técnica '{tid}': 'ordem' deve ser número finito.")
    else:
        ordem_num = float(ordem_val)

    origem_val = str(_campo_spec(spec, "origem_modulo", "") or origem_modulo or "").strip()

    return TecnicaLote(
        id=tid,
        rotulo=rotulo,
        tecnica_resultados=tec_res,
        extensoes=extensoes,
        palavras_chave=palavras_chave,
        saidas=saidas,
        saidas_padrao=saidas_padrao,
        parametros_padrao=parametros_padrao,
        parsear=parsear,
        calcular=calcular,
        gerar_saida=callbacks_opc["gerar_saida"],
        permite_replicas=bool(_campo_spec(spec, "permite_replicas", True)),
        descricao=str(_campo_spec(spec, "descricao", "") or ""),
        gerar_figura_grupo=callbacks_opc["gerar_figura_grupo"],
        parametros_schema=parametros_schema,
        render_parametros=callbacks_opc["render_parametros"],
        preparar_subs_exibicao=callbacks_opc["preparar_subs_exibicao"],
        exportar_zip_extra=callbacks_opc["exportar_zip_extra"],
        substitui_zip_figuras_padrao=bool(_campo_spec(spec, "substitui_zip_figuras_padrao", False)),
        ordem=ordem_num,
        origem_modulo=origem_val,
    )


def extrair_specs_modulo(
    modulo: Any,
    *,
    ordem_padrao: float = 500.0,
    origem_modulo: str = "",
) -> List[TecnicaLote]:
    """Lê `get_batch_spec()` ou `BATCH_SPEC`/`BATCH_SPECS` de um módulo e devolve specs normalizadas."""
    origem = origem_modulo or str(getattr(modulo, "__name__", "") or "")
    ordem_mod = getattr(modulo, "ORDER", ordem_padrao)
    if isinstance(ordem_mod, (int, float)) and not isinstance(ordem_mod, bool) and math.isfinite(float(ordem_mod)):
        ordem_eff = float(ordem_mod)
    else:
        ordem_eff = float(ordem_padrao)

    fn_spec = getattr(modulo, "get_batch_spec", None)
    if fn_spec is not None:
        if not callable(fn_spec):
            raise ValueError(f"Módulo '{origem}': 'get_batch_spec' deve ser uma função.")
        bruto = fn_spec()
    elif hasattr(modulo, "BATCH_SPEC"):
        bruto = getattr(modulo, "BATCH_SPEC")
    elif hasattr(modulo, "BATCH_SPECS"):
        bruto = getattr(modulo, "BATCH_SPECS")
    else:
        return []

    if bruto is None:
        return []
    itens = list(bruto) if isinstance(bruto, (list, tuple)) else [bruto]
    return [normalizar_spec_lote(item, ordem_padrao=ordem_eff, origem_modulo=origem) for item in itens]


def _ordem_finita(valor: Any, padrao: float = 500.0) -> float:
    if isinstance(valor, (int, float)) and not isinstance(valor, bool):
        fval = float(valor)
        if math.isfinite(fval):
            return fval
    return float(padrao)


def resolver_modulos_ativos(descritores: Optional[Sequence[Any]]) -> List[Tuple[str, Any, float]]:
    """Resolve descritores primitivos `(namespace, stem, order)`, dicts do `app.py` ou módulos Python."""
    if not descritores:
        return []
    resolvidos: List[Tuple[str, Any, float]] = []
    for item in descritores:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            ns = str(item[0] or "").strip()
            stem = str(item[1] or "").strip()
            ordem_raw = item[2] if len(item) >= 3 else 500.0
            ordem = _ordem_finita(ordem_raw, 500.0)
            if not ns or not stem:
                continue
            mod_name = f"{ns}.{stem}"
            mod = sys.modules.get(mod_name)
            if mod is not None:
                resolvidos.append((mod_name, mod, ordem))
        elif isinstance(item, Mapping):
            mod = item.get("module")
            if mod is None:
                continue
            src = str(item.get("source", "") or "").strip()
            mod_nome = str(getattr(mod, "__name__", "") or "")
            ns = "community_addons" if (src in ("community", "community_addons") or mod_nome.startswith("community_addons.")) else "addons"
            stem = str(item.get("stem") or "").strip()
            origem = f"{ns}.{stem}" if stem else str(getattr(mod, "__name__", "") or "")
            ordem_raw = item.get("order", 500.0)
            ordem = _ordem_finita(ordem_raw, 500.0)
            resolvidos.append((origem, mod, ordem))
        elif hasattr(item, "__name__"):
            ordem_raw = getattr(item, "ORDER", 500.0)
            ordem = _ordem_finita(ordem_raw, 500.0)
            resolvidos.append((str(getattr(item, "__name__", "") or ""), item, ordem))
    return resolvidos


def descobrir_tecnicas_lote(
    modulos_ativos: Optional[Sequence[Any]] = None,
    *,
    tecnicas_legado: Optional[Mapping[str, TecnicaLote]] = None,
) -> Tuple[Dict[str, TecnicaLote], List[str]]:
    """
    Descobre dinamicamente `TecnicaLote` dos módulos ativos e mescla com `tecnicas_legado`
    apenas para IDs ainda não fornecidos via plug-in. Isola falhas e retorna `(catalogo, avisos)`.
    """
    avisos: List[str] = []
    catalogo: Dict[str, TecnicaLote] = {}

    resolvidos = resolver_modulos_ativos(modulos_ativos)
    oficiais = [r for r in resolvidos if not r[0].startswith("community_addons.")]
    comunitarios = [r for r in resolvidos if r[0].startswith("community_addons.")]

    for origem, mod, ordem in oficiais + comunitarios:
        try:
            specs = extrair_specs_modulo(mod, ordem_padrao=ordem, origem_modulo=origem)
        except Exception as exc:  # noqa: BLE001 - falha de um plug-in não pode derrubar o lote
            avisos.append(f"Plug-in de lote inválido em '{origem}': {_msg_excecao(exc)}")
            continue
        for tec in specs:
            if tec.id in catalogo:
                avisos.append(
                    f"Técnica '{tec.id}' de '{origem}' ignorada por colisão com '{catalogo[tec.id].origem_modulo or catalogo[tec.id].rotulo}'."
                )
                continue
            catalogo[tec.id] = tec

    if tecnicas_legado:
        for tid, tec_leg in tecnicas_legado.items():
            if tid in catalogo:
                continue
            try:
                norm = normalizar_spec_lote(tec_leg, ordem_padrao=getattr(tec_leg, "ordem", 500.0), origem_modulo=getattr(tec_leg, "origem_modulo", "core.lote_tecnicas"))
                catalogo[norm.id] = norm
            except Exception as exc:  # noqa: BLE001
                avisos.append(f"Técnica legada '{tid}' inválida: {_msg_excecao(exc)}")

    ordenado = OrderedDict(
        sorted(catalogo.items(), key=lambda par: (par[1].ordem, par[1].rotulo.casefold(), par[0]))
    )
    return dict(ordenado), avisos


def gerar_figura_grupo_tecnica(
    tec: TecnicaLote,
    series: Sequence[Tuple[str, SubResultado]],
    id_saida: str,
    cfg_plot: dict,
    *,
    rotulos_custom: Optional[Dict[str, str]] = None,
    titulo_custom: Optional[str] = None,
) -> Any:
    """Despacha geração de gráfico conjunto via gancho da técnica ou fallback para `gerar_saida`."""
    if not series:
        raise ValueError("Nenhuma série disponível para gerar o gráfico conjunto.")
    if tec.gerar_figura_grupo is not None:
        return tec.gerar_figura_grupo(
            series,
            id_saida,
            cfg_plot,
            rotulos_custom=rotulos_custom,
            titulo_custom=titulo_custom,
        )
    if tec.gerar_saida is None:
        raise ValueError(f"A técnica '{tec.rotulo}' não possui gerador gráfico.")
    return tec.gerar_saida(series[0][1], id_saida, cfg_plot)


def assinatura_tecnicas(tecnicas: Tecnicas) -> str:
    """Assinatura estável do catálogo ativo (usada para atualizar o seletor da grade)."""
    return hashlib.sha1(
        "|".join(f"{tid}:{tec.rotulo}" for tid, tec in sorted(tecnicas.items())).encode("utf-8")
    ).hexdigest()[:8]


def rotulo_serie_grupo(
    amostra: str,
    sub: SubResultado,
    idx: int = 0,
    rotulos_custom: Optional[Dict[str, str]] = None,
) -> str:
    """Resolve o rótulo de legenda de uma série em gráficos conjuntos de lote."""
    base = str(amostra or "").strip() or f"Item {idx + 1}"
    chave_composta = f"{base} · {sub.sufixo}" if sub.sufixo else base
    if rotulos_custom:
        if chave_composta in rotulos_custom and str(rotulos_custom[chave_composta]).strip():
            return str(rotulos_custom[chave_composta]).strip()
        if base in rotulos_custom and str(rotulos_custom[base]).strip():
            custom_base = str(rotulos_custom[base]).strip()
            return f"{custom_base} · {sub.sufixo}" if sub.sufixo else custom_base
    return chave_composta


def aplicar_titulo_se_houver(ax: Any, titulo_custom: Optional[str], cfg_plot: Mapping[str, Any]) -> None:
    """Aplica título ao eixo quando informado pelo usuário em gráficos conjuntos."""
    if titulo_custom and str(titulo_custom).strip():
        ax.set_title(str(titulo_custom).strip(), fontsize=int(cfg_plot.get("font_labels", 12)), pad=8)


def media_de_subresultados(
    por_arquivo: Sequence[Sequence[SubResultado]],
    avisos_extras: Sequence[str] = (),
) -> List[SubResultado]:
    """
    Consolida réplicas (um conjunto de SubResultado por arquivo, agrupado por sufixo):
    média das métricas numéricas finitas, valor do 1º arquivo para métricas não numéricas,
    desvio-padrão em `meta['desvio_padrao']`, `n_replicas` em `meta` e réplicas brutas em `dados['replicas']`.
    """
    if not por_arquivo:
        return []
    if len(por_arquivo) == 1:
        unicos = list(por_arquivo[0])
        if avisos_extras and unicos:
            unicos[0].avisos = list(unicos[0].avisos) + list(avisos_extras)
        return unicos

    sufixos: List[str] = []
    for subs in por_arquivo:
        for s in subs:
            if s.sufixo not in sufixos:
                sufixos.append(s.sufixo)

    consolidados: List[SubResultado] = []
    for suf_idx, suf in enumerate(sufixos):
        itens = [s for subs in por_arquivo for s in subs if s.sufixo == suf]
        if not itens:
            continue
        base = itens[0]
        nomes_metricas = list(dict.fromkeys(k for i in itens for k in i.metricas))
        metricas: Dict[str, Any] = {}
        desvios: Dict[str, float] = {}
        for nome in nomes_metricas:
            valores = [i.metricas[nome] for i in itens if nome in i.metricas]
            numericos = [
                float(v)
                for v in valores
                if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
            ]
            if numericos and len(numericos) == len([v for v in valores if v is not None]):
                finitos = np.array([v for v in numericos if np.isfinite(v)], dtype=float)
                metricas[nome] = float(np.mean(finitos)) if len(finitos) else float("nan")
                desvios[nome] = float(np.std(finitos, ddof=1)) if len(finitos) > 1 else float("nan")
            else:
                nao_nulos = [v for v in valores if v is not None]
                metricas[nome] = nao_nulos[0] if nao_nulos else (valores[0] if valores else None)

        unidades: Dict[str, str] = {}
        for i in itens:
            for k, u in i.unidades.items():
                if k not in unidades or (not unidades[k] and u):
                    unidades[k] = u

        meta = dict(base.meta)
        meta.update(
            {
                "n_replicas": len(itens),
                "desvio_padrao": desvios,
                "arquivos": [str(i.meta.get("arquivo", "")) for i in itens if i.meta.get("arquivo")],
            }
        )
        dados = dict(base.dados)
        dados["replicas"] = [dict(i.dados) for i in itens]
        avisos = [a for i in itens for a in i.avisos]
        if suf_idx == 0 and avisos_extras:
            avisos.extend(avisos_extras)
        consolidados.append(
            SubResultado(
                sufixo=suf,
                metricas=metricas,
                unidades=unidades,
                meta=meta,
                dados=dados,
                avisos=avisos,
            )
        )
    return consolidados


def por_arquivo_e_media(
    grupo: Sequence[ArquivoParseado],
    calcular_um: Callable[[ArquivoParseado], Any],
) -> List[SubResultado]:
    """Calcula cada arquivo isoladamente e consolida as réplicas pela média."""
    por_arquivo: List[List[SubResultado]] = []
    for arq in grupo:
        res = calcular_um(arq)
        por_arquivo.append(list(res) if isinstance(res, (list, tuple)) else [res])
    return media_de_subresultados(por_arquivo)


# ==============================================================================
# MODELO DO PLANO
# ==============================================================================
def normalizar_grupo_grafico(valor: Any) -> Optional[int]:
    """
    Normaliza o número/grupo de plotagem conjunta (ex.: 1, '1', ' 2.0 ') para int >= 1.
    Vazio, None, booleano ou valor inválido/não positivo devolve None (sem número de gráfico atribuído).
    """
    if valor is None or isinstance(valor, bool):
        return None
    if isinstance(valor, (int, float)):
        if pd.isna(valor):
            return None
        num = int(valor)
        return num if num >= 1 and float(valor) == float(num) else None
    texto = str(valor).strip()
    if not texto:
        return None
    try:
        num_f = float(texto.replace(",", "."))
    except ValueError:
        return None
    if not (num_f == num_f and abs(num_f) != float("inf")):
        return None
    num_i = int(num_f)
    return num_i if num_i >= 1 and num_f == float(num_i) else None


@dataclass
class LinhaPlano:
    """Uma linha da grade: um arquivo enviado e seu vínculo (amostra canônica, técnica, saídas, grupo gráfico)."""

    arquivo: str
    tamanho: int = 0
    hash: str = ""
    amostra: str = ""
    tecnica: str = ""
    perfil_saidas: str = PERFIL_PADRAO
    grupo_grafico: Optional[int] = None
    processar: bool = True
    status: str = PENDENTE
    mensagem: str = ""

    def para_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def de_dict(dados: Mapping[str, Any]) -> "LinhaPlano":
        status = str(dados.get("status", PENDENTE))
        perfil = str(dados.get("perfil_saidas", PERFIL_PADRAO))
        return LinhaPlano(
            arquivo=str(dados.get("arquivo", "")),
            tamanho=int(dados.get("tamanho", 0) or 0),
            hash=str(dados.get("hash", "") or ""),
            amostra=str(dados.get("amostra", "") or ""),
            tecnica=str(dados.get("tecnica", "") or ""),
            perfil_saidas=perfil if perfil in PERFIS_SAIDA else PERFIL_PADRAO,
            grupo_grafico=normalizar_grupo_grafico(dados.get("grupo_grafico")),
            processar=bool(dados.get("processar", True)),
            status=status if status in STATUS_VALIDOS else PENDENTE,
            mensagem=str(dados.get("mensagem", "") or ""),
        )

    @property
    def chave(self) -> Tuple[str, str]:
        """Identidade do arquivo no plano: nome + hash do conteúdo (dois 'S1.dat' diferentes não se confundem)."""
        return (self.arquivo, self.hash)


@dataclass
class PlanoLote:
    """Plano completo: linhas + saídas por técnica + parâmetros por técnica + opções do lote."""

    linhas: List[LinhaPlano] = field(default_factory=list)
    saidas_por_tecnica: Dict[str, List[str]] = field(default_factory=dict)
    parametros: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    opcoes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Problema:
    """Achado da validação: `nivel` 'erro' bloqueia a linha; 'aviso' só informa."""

    indice: int
    arquivo: str
    nivel: str
    codigo: str
    mensagem: str


def hash_conteudo(conteudo: bytes) -> str:
    """Impressão digital curta do conteúdo (SHA-1, 12 hex) para reconhecer o mesmo arquivo ao reimportar o plano."""
    return hashlib.sha1(conteudo).hexdigest()[:12]


def nome_amostra_limpo(nome: Any) -> str:
    """Normaliza espaços do nome de amostra ('  S1   dia 2 ' -> 'S1 dia 2'); vazio permanece vazio."""
    return re.sub(r"\s+", " ", "" if nome is None else str(nome)).strip()


# ==============================================================================
# SINCRONIA DO PLANO COM OS ARQUIVOS ENVIADOS
# ==============================================================================
def sincronizar_linhas(
    arquivos: Sequence[Tuple[str, int, str]],
    existentes: Sequence[LinhaPlano],
) -> List[LinhaPlano]:
    """
    Alinha o plano aos arquivos atualmente enviados [(nome, tamanho, hash)]: mantém a edição de quem continua,
    cria linhas novas (pendentes, sem vínculo) e descarta quem foi removido do uploader. Ordem = ordem do upload.
    """
    por_chave = {linha.chave: linha for linha in existentes}
    resultado: List[LinhaPlano] = []
    vistos: Dict[Tuple[str, str], int] = {}
    for nome, tamanho, hash_ in arquivos:
        chave = (nome, hash_)
        vistos[chave] = vistos.get(chave, 0) + 1
        if chave in por_chave and vistos[chave] == 1:
            linha = por_chave[chave]
            linha.tamanho = tamanho
            resultado.append(linha)
        else:
            resultado.append(LinhaPlano(arquivo=nome, tamanho=tamanho, hash=hash_))
    return resultado


# ==============================================================================
# SUGESTÕES (sempre ajustáveis; nunca bloqueiam)
# ==============================================================================
_SEPARADORES = r"[\s_\-.]+"
_RE_DATA = re.compile(r"(?<!\d)(20\d{2})[-_.]?(\d{2})[-_.]?(\d{2})(?!\d)")
_TOKENS_TECNICA = {
    "iv", "ixv", "it", "ixt", "eis", "zview", "zplot", "uv", "uvvis", "vis", "cary", "keithley", "solartron",
}


def tokens_tecnicas(tecnicas: Optional[Tecnicas] = None) -> set:
    """Retorna tokens de técnica derivados do catálogo ativo (ou fallback `_TOKENS_TECNICA`)."""
    if not tecnicas:
        return set(_TOKENS_TECNICA)
    tokens = set(_TOKENS_TECNICA) if tecnicas is None else set()
    for tid, tec in tecnicas.items():
        if str(tid).strip():
            tokens.add(str(tid).strip().casefold())
        for kw in tec.palavras_chave:
            kw_norm = str(kw).strip().casefold()
            if kw_norm:
                tokens.add(kw_norm)
    return tokens or set(_TOKENS_TECNICA)


def extrair_data_do_nome(nome_arquivo: str) -> Optional[str]:
    """Primeira data válida AAAA-MM-DD / AAAAMMDD / AAAA_MM_DD no nome; devolve ISO 'AAAA-MM-DD' ou None."""
    for m in _RE_DATA.finditer(nome_arquivo):
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except ValueError:
            continue
    return None


def sugerir_amostra(
    nome_arquivo: str,
    prefixo: str = "",
    modo_data: str = DATA_NENHUMA,
    data_fixa: Optional[date] = None,
    remover_tokens_tecnica: bool = True,
    tecnicas: Optional[Tecnicas] = None,
) -> str:
    """
    Sugere a amostra canônica: [prefixo][AAAA-MM-DD_]<nome base>.
      - nome base = nome do arquivo sem extensão, sem a data (quando ela vai para o prefixo) e, opcionalmente,
        sem tokens de técnica ('S1_IV.dat' e 'S1_EIS.z' -> 'S1', para a MESMA amostra casar entre técnicas).
      - modo_data: sem data, data fixa da série (evita colisão de 'S1' entre dias) ou data achada no nome.
    """
    base = registro_central.amostra_de_arquivo(nome_arquivo)
    data_iso: Optional[str] = None
    if modo_data == DATA_FIXA and data_fixa is not None:
        data_iso = data_fixa.isoformat()
    elif modo_data == DATA_NOME:
        data_iso = extrair_data_do_nome(base)
        if data_iso is not None:
            base = _RE_DATA.sub("", base, count=1)

    partes = [p for p in re.split(_SEPARADORES, base) if p]
    if remover_tokens_tecnica:
        toks = tokens_tecnicas(tecnicas)
        sem_tecnica = [p for p in partes if p.casefold() not in toks]
        partes = sem_tecnica or partes
    base = "_".join(partes) if partes else registro_central.amostra_de_arquivo(nome_arquivo)

    corpo = f"{data_iso}_{base}" if data_iso else base
    return nome_amostra_limpo(f"{prefixo}{corpo}")


def sugerir_tecnica(nome_arquivo: str, tecnicas: Tecnicas) -> str:
    """
    Sugere o id da técnica. Palavras-chave no nome decidem (a técnica com mais acertos); empate entre técnicas
    devolve '' (ambíguo). Sem palavra-chave, a extensão só decide se pertencer a UMA única técnica — '.z'
    serve a EIS e a ZView, então não é adivinhado. Nunca bloqueia: '' deixa a escolha com o usuário.
    """
    nome = nome_arquivo.casefold()
    tokens = {t for t in re.split(r"[^a-z0-9]+", nome) if t}
    extensao = nome.rsplit(".", 1)[-1] if "." in nome else ""
    acertos = {tid: len(tokens & {p.casefold() for p in tec.palavras_chave}) for tid, tec in tecnicas.items()}
    com_palavra = {tid: n for tid, n in acertos.items() if n > 0}
    if com_palavra:
        melhor = max(com_palavra.values())
        vencedores = [tid for tid, n in com_palavra.items() if n == melhor]
        return vencedores[0] if len(vencedores) == 1 else ""
    por_extensao = [tid for tid, tec in tecnicas.items() if extensao and extensao in {e.lstrip(".").casefold() for e in tec.extensoes}]
    return por_extensao[0] if len(por_extensao) == 1 else ""


def aplicar_sugestoes(
    linhas: Sequence[LinhaPlano],
    tecnicas: Tecnicas,
    prefixo: str = "",
    modo_data: str = DATA_NENHUMA,
    data_fixa: Optional[date] = None,
    remover_tokens_tecnica: bool = True,
    indices: Optional[Sequence[int]] = None,
    sobrescrever: bool = False,
) -> int:
    """
    Preenche amostra e técnica sugeridas nas linhas indicadas (todas, se `indices` for None).
    Sem `sobrescrever`, só preenche campos vazios — o que o usuário digitou nunca é perdido.
    Retorna quantos campos foram alterados.
    """
    alvo = range(len(linhas)) if indices is None else indices
    alterados = 0
    for i in alvo:
        linha = linhas[i]
        if sobrescrever or not linha.amostra:
            nova = sugerir_amostra(
                linha.arquivo,
                prefixo,
                modo_data,
                data_fixa,
                remover_tokens_tecnica,
                tecnicas=tecnicas,
            )
            if nova and nova != linha.amostra:
                linha.amostra, alterados = nova, alterados + 1
        if sobrescrever or not linha.tecnica:
            sug = sugerir_tecnica(linha.arquivo, tecnicas)
            if sug and sug != linha.tecnica:
                linha.tecnica, alterados = sug, alterados + 1
    return alterados


# ==============================================================================
# AÇÕES RÁPIDAS SOBRE A GRADE
# ==============================================================================
def aplicar_campo(
    linhas: Sequence[LinhaPlano],
    indices: Sequence[int],
    *,
    amostra: Optional[str] = None,
    tecnica: Optional[str] = None,
    perfil_saidas: Optional[str] = None,
    grupo_grafico: Any = ...,
    processar: Optional[bool] = None,
) -> int:
    """
    Aplica os campos informados às linhas selecionadas.
    Para `grupo_grafico`, passe None para limpar o grupo ou um número (>= 1) para definir; omita (...) para não mexer.
    Retorna quantas linhas foram alteradas.
    """
    alteradas = 0
    for i in indices:
        linha = linhas[i]
        antes = linha.para_dict()
        if amostra is not None:
            linha.amostra = nome_amostra_limpo(amostra)
        if tecnica is not None:
            linha.tecnica = tecnica
        if perfil_saidas is not None and perfil_saidas in PERFIS_SAIDA:
            linha.perfil_saidas = perfil_saidas
        if grupo_grafico is not ...:
            linha.grupo_grafico = normalizar_grupo_grafico(grupo_grafico)
        if processar is not None:
            linha.processar = bool(processar)
        if linha.para_dict() != antes:
            linha.status, linha.mensagem = PENDENTE, ""
            alteradas += 1
    return alteradas


def aplicar_prefixo(linhas: Sequence[LinhaPlano], indices: Sequence[int], prefixo: str, sufixo: str = "") -> int:
    """Acrescenta prefixo/sufixo à amostra das linhas selecionadas (ex.: '2026-11-24_' + 'S1')."""
    alteradas = 0
    for i in indices:
        linha = linhas[i]
        base = linha.amostra or registro_central.amostra_de_arquivo(linha.arquivo)
        nova = nome_amostra_limpo(f"{prefixo}{base}{sufixo}")
        if nova != linha.amostra:
            linha.amostra, linha.status, linha.mensagem = nova, PENDENTE, ""
            alteradas += 1
    return alteradas


def resetar_mapeamento(linhas: Sequence[LinhaPlano]) -> None:
    """Limpa amostra, técnica, perfil, grupo de gráfico, status e mensagem de todas as linhas (mantém os arquivos)."""
    for linha in linhas:
        linha.amostra, linha.tecnica = "", ""
        linha.perfil_saidas, linha.grupo_grafico, linha.processar = PERFIL_PADRAO, None, True
        linha.status, linha.mensagem = PENDENTE, ""


def agrupar_por_amostra(linhas: Sequence[LinhaPlano]) -> "OrderedDict[str, OrderedDict[str, List[str]]]":
    """{amostra: {técnica: [arquivos]}} na ordem do upload; linhas sem vínculo ficam em '(sem amostra)'/'(sem técnica)'."""
    grupos: "OrderedDict[str, OrderedDict[str, List[str]]]" = OrderedDict()
    for linha in linhas:
        am = linha.amostra or "(sem amostra)"
        tec = linha.tecnica or "(sem técnica)"
        grupos.setdefault(am, OrderedDict()).setdefault(tec, []).append(linha.arquivo)
    return grupos


def agrupar_por_grafico(
    linhas: Sequence[LinhaPlano],
    apenas_processaveis: bool = True,
) -> "OrderedDict[int, List[LinhaPlano]]":
    """
    Agrupa linhas por número de gráfico (`grupo_grafico` >= 1) na ordem do upload.
    Linhas sem número de gráfico (`None`) não entram no agrupamento conjunto.
    """
    grupos: "OrderedDict[int, List[LinhaPlano]]" = OrderedDict()
    for linha in linhas:
        if apenas_processaveis and not linha.processar:
            continue
        grp = normalizar_grupo_grafico(linha.grupo_grafico)
        if grp is not None:
            grupos.setdefault(grp, []).append(linha)
    return grupos


def linhas_para_dataframe(linhas: Sequence[LinhaPlano]) -> pd.DataFrame:
    """Tabela do plano (para a grade e para exportar o resumo)."""
    return pd.DataFrame(
        [
            {
                "Processar": l.processar,
                "Arquivo": l.arquivo,
                "Amostra canônica": l.amostra,
                "Técnica": l.tecnica,
                "Gráfico": l.grupo_grafico,
                "Saídas": l.perfil_saidas,
                "Status": l.status,
                "Mensagem": l.mensagem,
            }
            for l in linhas
        ],
        columns=["Processar", "Arquivo", "Amostra canônica", "Técnica", "Gráfico", "Saídas", "Status", "Mensagem"],
    )


# ==============================================================================
# GRADE EDITÁVEL <-> PLANO
# ==============================================================================
EDITOR_COLUNAS = ["Sel.", "Processar", "Arquivo", "Amostra canônica", "Técnica", "Gráfico", "Saídas", "Status", "Mensagem"]
ICONE_STATUS = {PENDENTE: "⏳ pendente", OK: "✅ ok", ERRO: "❌ erro", IGNORADO: "⏭️ ignorado"}


def rotulos_tecnicas(tecnicas: Tecnicas) -> Dict[str, str]:
    """{id: rótulo} na ordem do catálogo (o rótulo é o que aparece na lista suspensa da grade)."""
    return {tid: tec.rotulo for tid, tec in tecnicas.items()}


def linhas_para_editor(
    linhas: Sequence[LinhaPlano],
    selecionadas: Sequence[bool],
    tecnicas: Tecnicas,
) -> pd.DataFrame:
    """DataFrame para o st.data_editor: a técnica aparece pelo rótulo e o status com ícone (colunas só de leitura)."""
    rot = rotulos_tecnicas(tecnicas)
    sel = list(selecionadas) + [False] * (len(linhas) - len(selecionadas))
    return pd.DataFrame(
        [
            {
                "Sel.": bool(sel[i]),
                "Processar": l.processar,
                "Arquivo": l.arquivo,
                "Amostra canônica": l.amostra,
                "Técnica": rot.get(l.tecnica),
                "Gráfico": l.grupo_grafico,
                "Saídas": l.perfil_saidas,
                "Status": ICONE_STATUS.get(l.status, l.status),
                "Mensagem": l.mensagem,
            }
            for i, l in enumerate(linhas)
        ],
        columns=EDITOR_COLUNAS,
    )


def aplicar_edicao_editor(
    linhas: Sequence[LinhaPlano],
    editado: pd.DataFrame,
    tecnicas: Tecnicas,
) -> Tuple[List[bool], int]:
    """
    Copia as edições do usuário (amostra, técnica, grupo de gráfico, saídas, processar) para as linhas.
    Linha alterada volta a 'pendente'. Devolve (seleção atual, nº de linhas alteradas). Ignora silenciosamente se
    o nº de linhas diferir (o editor é recriado quando o conjunto de arquivos muda).
    """
    if len(editado) != len(linhas):
        return [False] * len(linhas), 0
    id_por_rotulo = {t.rotulo: tid for tid, t in tecnicas.items()}
    selecao: List[bool] = []
    alteradas = 0
    for i, linha in enumerate(linhas):
        reg = editado.iloc[i]
        nova_am = nome_amostra_limpo(reg["Amostra canônica"]) if pd.notna(reg["Amostra canônica"]) else ""
        if pd.isna(reg["Técnica"]) and linha.tecnica and linha.tecnica not in tecnicas:
            nova_tec = linha.tecnica
        else:
            nova_tec = id_por_rotulo.get(str(reg["Técnica"]) if pd.notna(reg["Técnica"]) else "", "")
        novo_grp = normalizar_grupo_grafico(reg["Gráfico"]) if "Gráfico" in reg.index else linha.grupo_grafico
        novo_perfil = str(reg["Saídas"]) if str(reg["Saídas"]) in PERFIS_SAIDA else PERFIL_PADRAO
        novo_proc = bool(reg["Processar"])
        if (nova_am, nova_tec, novo_grp, novo_perfil, novo_proc) != (
            linha.amostra,
            linha.tecnica,
            linha.grupo_grafico,
            linha.perfil_saidas,
            linha.processar,
        ):
            linha.amostra, linha.tecnica, linha.grupo_grafico, linha.perfil_saidas, linha.processar = (
                nova_am,
                nova_tec,
                novo_grp,
                novo_perfil,
                novo_proc,
            )
            linha.status, linha.mensagem = PENDENTE, ""
            alteradas += 1
        selecao.append(bool(reg["Sel."]))
    return selecao, alteradas


def assinatura_arquivos(linhas: Sequence[LinhaPlano]) -> str:
    """Assinatura estável do CONJUNTO de arquivos; muda quando entram/saem arquivos (usada na key do editor)."""
    return hashlib.sha1("|".join(f"{l.arquivo}:{l.hash}" for l in linhas).encode("utf-8")).hexdigest()[:8]


# ==============================================================================
# SAÍDAS EFETIVAS POR LINHA / TÉCNICA
# ==============================================================================
def saidas_efetivas(
    linha: LinhaPlano,
    tecnica: TecnicaLote,
    saidas_por_tecnica: Mapping[str, Sequence[str]],
) -> List[str]:
    """Ids de saída gráfica a gerar para a linha: perfil da linha, senão a seleção da técnica, senão o padrão."""
    validos = [s.id for s in tecnica.saidas]
    if linha.perfil_saidas == PERFIL_METRICAS:
        return []
    if linha.perfil_saidas == PERFIL_TODOS:
        return validos
    escolhidas = saidas_por_tecnica.get(tecnica.id)
    base = list(escolhidas) if escolhidas is not None else list(tecnica.saidas_padrao)
    return [s for s in base if s in validos]


# ==============================================================================
# VALIDAÇÃO
# ==============================================================================
def _chave_colisao(nome: str) -> str:
    return re.sub(r"[\s_\-.]+", "", nome).casefold()


def validar_plano(linhas: Sequence[LinhaPlano], tecnicas: Tecnicas) -> List[Problema]:
    """
    Valida as linhas marcadas para processar. Erros bloqueiam a linha; avisos só informam.
      erro : amostra vazia/longa demais, técnica não definida/desconhecida, réplicas em técnica que não as aceita,
             técnicas diferentes compartilhando o mesmo número de gráfico
      aviso: réplicas que serão consolidadas, nomes de amostra quase iguais (S1 / s1 / S 1), arquivo duplicado
    """
    problemas: List[Problema] = []
    ativas = [(i, l) for i, l in enumerate(linhas) if l.processar]

    for i, linha in ativas:
        if not nome_amostra_limpo(linha.amostra):
            problemas.append(Problema(i, linha.arquivo, NIVEL_ERRO, "amostra_vazia", "Defina a amostra canônica."))
        elif len(nome_amostra_limpo(linha.amostra)) > TAMANHO_MAX_AMOSTRA:
            problemas.append(
                Problema(i, linha.arquivo, NIVEL_ERRO, "amostra_longa", f"Amostra com mais de {TAMANHO_MAX_AMOSTRA} caracteres.")
            )
        if not linha.tecnica:
            problemas.append(Problema(i, linha.arquivo, NIVEL_ERRO, "tecnica_vazia", "Escolha a técnica / add-on alvo."))
        elif linha.tecnica not in tecnicas:
            problemas.append(
                Problema(i, linha.arquivo, NIVEL_ERRO, "tecnica_desconhecida", f"Técnica '{linha.tecnica}' não está disponível.")
            )

    # técnicas incompatíveis no mesmo número de gráfico
    por_grafico: Dict[int, Dict[str, List[int]]] = {}
    for i, linha in ativas:
        grp = normalizar_grupo_grafico(linha.grupo_grafico)
        if grp is not None and linha.tecnica:
            por_grafico.setdefault(grp, {}).setdefault(linha.tecnica, []).append(i)
    for grp, por_tec in por_grafico.items():
        if len(por_tec) > 1:
            nomes_tec = [tecnicas[t].rotulo if t in tecnicas else t for t in por_tec]
            desc_tec = ", ".join(nomes_tec)
            for idxs in por_tec.values():
                for i in idxs:
                    problemas.append(
                        Problema(
                            i,
                            linhas[i].arquivo,
                            NIVEL_ERRO,
                            "grafico_tecnicas_incompativeis",
                            f"Gráfico #{grp} mistura técnicas diferentes ({desc_tec}): use o mesmo número apenas em arquivos da mesma técnica.",
                        )
                    )

    # réplicas: vários arquivos no mesmo par (amostra, técnica)
    grupos: Dict[Tuple[str, str], List[int]] = {}
    for i, linha in ativas:
        if nome_amostra_limpo(linha.amostra) and linha.tecnica in tecnicas:
            grupos.setdefault((nome_amostra_limpo(linha.amostra), linha.tecnica), []).append(i)
    for (amostra, tid), idxs in grupos.items():
        if len(idxs) < 2:
            continue
        tec = tecnicas[tid]
        for i in idxs:
            if tec.permite_replicas:
                problemas.append(
                    Problema(
                        i,
                        linhas[i].arquivo,
                        NIVEL_AVISO,
                        "replicas",
                        f"{len(idxs)} arquivos em '{amostra}' / {tec.rotulo}: serão consolidados como réplicas.",
                    )
                )
            else:
                problemas.append(
                    Problema(
                        i,
                        linhas[i].arquivo,
                        NIVEL_ERRO,
                        "replicas_nao_suportadas",
                        f"{tec.rotulo} não aceita réplicas na mesma amostra ('{amostra}'): use amostras canônicas distintas.",
                    )
                )

    # nomes quase iguais (S1 / s1 / S_1) entre amostras diferentes
    por_chave: Dict[str, Dict[str, List[int]]] = {}
    for i, linha in ativas:
        nome = nome_amostra_limpo(linha.amostra)
        if nome:
            por_chave.setdefault(_chave_colisao(nome), {}).setdefault(nome, []).append(i)
    for variantes in por_chave.values():
        if len(variantes) > 1:
            lista = ", ".join(f"'{v}'" for v in variantes)
            for idxs in variantes.values():
                for i in idxs:
                    problemas.append(
                        Problema(i, linhas[i].arquivo, NIVEL_AVISO, "nome_parecido", f"Nomes de amostra quase iguais: {lista}.")
                    )

    # mesmo arquivo (conteúdo idêntico) enviado mais de uma vez
    por_hash: Dict[str, List[int]] = {}
    for i, linha in ativas:
        if linha.hash:
            por_hash.setdefault(linha.hash, []).append(i)
    for idxs in por_hash.values():
        if len(idxs) > 1:
            for i in idxs:
                problemas.append(
                    Problema(i, linhas[i].arquivo, NIVEL_AVISO, "arquivo_duplicado", "Conteúdo idêntico a outro arquivo do lote.")
                )
    return problemas


def indices_bloqueados(problemas: Sequence[Problema]) -> Dict[int, str]:
    """{índice da linha: mensagens de erro} das linhas com problema bloqueante."""
    bloqueados: Dict[int, List[str]] = {}
    for p in problemas:
        if p.nivel == NIVEL_ERRO:
            bloqueados.setdefault(p.indice, []).append(p.mensagem)
    return {i: " ".join(msgs) for i, msgs in bloqueados.items()}


# ==============================================================================
# PLANO EM JSON (exportar / importar)
# ==============================================================================
def _sanitizar_json_plano(valor: Any) -> Any:
    """Normaliza recursivamente valores do plano para JSON estrito (RFC 8259): NaN/Infinity viram None."""
    if isinstance(valor, np.generic):
        valor = valor.item()
    if valor is None or isinstance(valor, bool):
        return valor
    if isinstance(valor, float):
        return valor if math.isfinite(valor) else None
    if isinstance(valor, (int, str)):
        return valor
    if isinstance(valor, Mapping):
        return {str(k): _sanitizar_json_plano(v) for k, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_sanitizar_json_plano(v) for v in valor]
    return str(valor)


def plano_para_json(plano: PlanoLote, indent: Optional[int] = 2) -> str:
    """Serializa o vínculo arquivo -> (amostra canônica, técnica, saídas, grupo gráfico) + parâmetros e opções do lote."""
    dados = {
        "schema": SCHEMA_PLANO,
        "tipo": TIPO_PLANO,
        "exportado_em": datetime.now().isoformat(timespec="seconds"),
        "linhas": [
            {
                "arquivo": l.arquivo,
                "tamanho": l.tamanho,
                "hash": l.hash,
                "amostra": l.amostra,
                "tecnica": l.tecnica,
                "perfil_saidas": l.perfil_saidas,
                "grupo_grafico": l.grupo_grafico,
                "processar": l.processar,
            }
            for l in plano.linhas
        ],
        "saidas_por_tecnica": {k: list(v) for k, v in plano.saidas_por_tecnica.items()},
        "parametros": plano.parametros,
        "opcoes": plano.opcoes,
    }
    return json.dumps(_sanitizar_json_plano(dados), ensure_ascii=False, indent=indent, allow_nan=False)


def plano_de_json(texto: Any) -> PlanoLote:
    """Lê um plano exportado. Valida TUDO antes de devolver; levanta ValueError com mensagem clara se inválido."""
    try:
        dados = json.loads(texto)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"JSON inválido: {exc}") from exc
    if not isinstance(dados, dict) or dados.get("tipo") != TIPO_PLANO:
        raise ValueError("O arquivo não é um plano do Processamento em Lote (tipo diferente de 'plano_lote_amostras').")
    if dados.get("schema") != SCHEMA_PLANO:
        raise ValueError(f"Versão de plano não suportada: {dados.get('schema')} (esperado {SCHEMA_PLANO}).")
    brutas = dados.get("linhas")
    if not isinstance(brutas, list):
        raise ValueError("Plano sem a lista 'linhas'.")
    linhas: List[LinhaPlano] = []
    for n, bruta in enumerate(brutas, start=1):
        if not isinstance(bruta, dict) or not str(bruta.get("arquivo", "")).strip():
            raise ValueError(f"Linha {n} do plano inválida: falta o campo 'arquivo'.")
        try:
            linha = LinhaPlano.de_dict(bruta)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Linha {n} do plano inválida: {exc}") from exc
        linha.status, linha.mensagem = PENDENTE, ""  # o que foi processado antes não vale para esta sessão
        linhas.append(linha)
    saidas = dados.get("saidas_por_tecnica")
    if saidas is None:
        saidas = {}
    parametros = dados.get("parametros")
    if parametros is None:
        parametros = {}
    opcoes = dados.get("opcoes")
    if opcoes is None:
        opcoes = {}
    if not isinstance(saidas, dict) or not isinstance(parametros, dict) or not isinstance(opcoes, dict):
        raise ValueError("Campos 'saidas_por_tecnica', 'parametros' e 'opcoes' devem ser objetos.")

    saidas_norm: Dict[str, List[str]] = {}
    for k, v in saidas.items():
        if not isinstance(v, list):
            raise ValueError(f"Campo 'saidas_por_tecnica[{k!r}]' inválido: esperado uma lista.")
        saidas_norm[str(k)] = [str(x) for x in v]

    parametros_norm: Dict[str, Dict[str, Any]] = {}
    for k, v in parametros.items():
        if not isinstance(v, dict):
            raise ValueError(f"Campo 'parametros[{k!r}]' inválido: esperado um objeto.")
        parametros_norm[str(k)] = dict(v)

    return PlanoLote(
        linhas=linhas,
        saidas_por_tecnica=saidas_norm,
        parametros=parametros_norm,
        opcoes=dict(opcoes),
    )


@dataclass
class RelatorioImportacao:
    """Resultado de reaplicar um plano importado aos arquivos atuais."""

    aplicadas: List[str] = field(default_factory=list)
    arquivos_sem_plano: List[str] = field(default_factory=list)
    plano_sem_arquivo: List[str] = field(default_factory=list)


def aplicar_plano_importado(
    linhas_atuais: Sequence[LinhaPlano],
    plano: PlanoLote,
) -> RelatorioImportacao:
    """
    Reaplica o vínculo do plano importado às linhas atuais, casando por (nome, hash) e, na falta de hash, por
    (nome, tamanho). Atualiza as linhas no lugar. Linhas sem correspondência permanecem como estão e são
    listadas no relatório (nada é descartado em silêncio).
    """
    relatorio = RelatorioImportacao()
    usadas: set = set()
    for atual in linhas_atuais:
        alvo: Optional[int] = None
        for j, imp in enumerate(plano.linhas):
            if j in usadas or imp.arquivo != atual.arquivo:
                continue
            if imp.hash and atual.hash:
                if imp.hash == atual.hash:
                    alvo = j
                    break
            elif imp.tamanho and atual.tamanho and imp.tamanho == atual.tamanho:
                alvo = j
                break
            elif not imp.tamanho or not atual.tamanho:
                alvo = j
                break
        if alvo is None:
            relatorio.arquivos_sem_plano.append(atual.arquivo)
            continue
        usadas.add(alvo)
        imp = plano.linhas[alvo]
        atual.amostra, atual.tecnica = imp.amostra, imp.tecnica
        atual.perfil_saidas, atual.grupo_grafico, atual.processar = (
            imp.perfil_saidas,
            normalizar_grupo_grafico(imp.grupo_grafico),
            imp.processar,
        )
        atual.status, atual.mensagem = PENDENTE, ""
        relatorio.aplicadas.append(atual.arquivo)
    relatorio.plano_sem_arquivo = [imp.arquivo for j, imp in enumerate(plano.linhas) if j not in usadas]
    return relatorio


# ==============================================================================
# EXECUÇÃO EM LOTE
# ==============================================================================
@dataclass
class ItemProcessado:
    """Resultado de um GRUPO (amostra canônica × técnica) do lote."""

    amostra: str
    tecnica: str
    arquivos: List[str]
    grupo_grafico: Optional[int] = None
    status: str = PENDENTE
    mensagem: str = ""
    registros: List[str] = field(default_factory=list)
    status_registro: Dict[str, str] = field(default_factory=dict)
    avisos: List[str] = field(default_factory=list)


@dataclass
class ResultadoLote:
    """Saída de processar_lote(): status por linha (nas próprias linhas), itens por grupo e resumo."""

    itens: List[ItemProcessado] = field(default_factory=list)
    problemas: List[Problema] = field(default_factory=list)
    iniciado_em: str = ""
    concluido_em: str = ""

    def totais(self, linhas: Sequence[LinhaPlano]) -> Dict[str, int]:
        contagem = {s: 0 for s in STATUS_VALIDOS}
        for linha in linhas:
            contagem[linha.status] = contagem.get(linha.status, 0) + 1
        registradas = {(r, i.tecnica) for i in self.itens for r in i.registros}
        return {
            "arquivos": len(linhas),
            "arquivos_ok": contagem[OK],
            "arquivos_erro": contagem[ERRO],
            "arquivos_ignorados": contagem[IGNORADO],
            "arquivos_pendentes": contagem[PENDENTE],
            "grupos": len(self.itens),
            "grupos_ok": sum(1 for i in self.itens if i.status == OK),
            "grupos_erro": sum(1 for i in self.itens if i.status == ERRO),
            "grupos_ignorados": sum(1 for i in self.itens if i.status == IGNORADO),
            "amostras_consolidadas": len({i.amostra for i in self.itens if i.registros}),
            "registros": len(registradas),
        }

    def para_dataframe(self) -> pd.DataFrame:
        """Relatório do processamento: uma linha por grupo (amostra × técnica), pronto para baixar em CSV."""
        return pd.DataFrame(
            [
                {
                    "Amostra canônica": i.amostra,
                    "Técnica": i.tecnica,
                    "Gráfico": i.grupo_grafico,
                    "Arquivos": "; ".join(i.arquivos),
                    "Status": i.status,
                    "Registros gerados": "; ".join(i.registros),
                    "Situação no registro": "; ".join(f"{k}: {v}" for k, v in i.status_registro.items()),
                    "Mensagem": i.mensagem,
                    "Avisos": " | ".join(i.avisos),
                }
                for i in self.itens
            ],
            columns=[
                "Amostra canônica", "Técnica", "Gráfico", "Arquivos", "Status", "Registros gerados",
                "Situação no registro", "Mensagem", "Avisos",
            ],
        )


def nome_registro(amostra: str, sufixo: str) -> str:
    """Nome final no registro central: a amostra canônica, ou '<amostra> · <sufixo>' para arquivos multi-espectro."""
    return amostra if not sufixo else f"{amostra} · {sufixo}"


def _msg_excecao(exc: BaseException) -> str:
    texto = str(exc).strip() or type(exc).__name__
    return f"{type(exc).__name__}: {texto}" if type(exc).__name__ not in texto else texto


ProgressoFn = Callable[[int, int, str], None]


def calcular_grupo(
    linhas: Sequence[LinhaPlano],
    tecnica: TecnicaLote,
    conteudo_de: Callable[[LinhaPlano], bytes],
    params: Mapping[str, Any],
    opcoes_parser: Optional[OpcoesParser] = None,
) -> List[SubResultado]:
    """
    Recalcula um grupo (réplicas da mesma amostra × técnica) SEM registrar nada — usado para gerar gráficos
    sob demanda. Diferente de processar_lote, levanta a exceção original se algo falhar.
    """
    opcoes = opcoes_parser or OpcoesParser()
    todos = {**tecnica.parametros_padrao, **dict(params)}
    parseados = [
        ArquivoParseado(nome=l.arquivo, dados=tecnica.parsear(conteudo_de(l), l.arquivo, opcoes, todos))
        for l in linhas
    ]
    return tecnica.calcular(parseados, todos)


def reconciliar_status(
    linhas: Sequence[LinhaPlano],
    itens: Sequence[ItemProcessado],
    tecnicas: Tecnicas,
    registro: Any = registro_central,
) -> int:
    """
    Compara o último processamento com o registro central: grupos 'ok' cujo registro foi removido ou passou a
    pertencer a outra origem (editado/sobrescrito fora do lote) voltam a 'pendente' nas linhas. Retorna quantos
    grupos foram reabertos.
    """
    reabertos = 0
    for item in itens:
        if item.status != OK or item.tecnica not in tecnicas:
            continue
        tec_res = tecnicas[item.tecnica].tecnica_resultados
        ausentes = []
        for nome in item.registros:
            atual = registro.obter(nome, tec_res)
            if atual is None or atual.origem != ORIGEM_LOTE:
                ausentes.append(nome)
        if not ausentes:
            continue
        reabertos += 1
        for linha in linhas:
            if (nome_amostra_limpo(linha.amostra), linha.tecnica) == (item.amostra, item.tecnica) and linha.arquivo in item.arquivos:
                linha.status = PENDENTE
                linha.mensagem = "Registro removido ou alterado fora do lote: reprocesse."
    return reabertos


def processar_lote(
    linhas: Sequence[LinhaPlano],
    tecnicas: Tecnicas,
    conteudo_de: Callable[[LinhaPlano], bytes],
    parametros: Optional[Mapping[str, Mapping[str, Any]]] = None,
    opcoes_parser: Optional[OpcoesParser] = None,
    politica_conflito: str = CONFLITO_SUBSTITUIR,
    somente_pendentes: bool = False,
    progresso: Optional[ProgressoFn] = None,
    registro: Any = registro_central,
) -> ResultadoLote:
    """
    Executa o plano com isolamento de erros e registra os resultados.

    1. Valida o plano; linhas com erro bloqueante ficam 'erro' (com a mensagem) e NÃO são processadas.
    2. Linhas desmarcadas viram 'ignorado'; com `somente_pendentes`, linhas já 'ok' são preservadas.
    3. Agrupa por (amostra canônica, técnica). Para cada grupo: lê cada arquivo (falha de leitura marca só a
       linha), calcula com os arquivos legíveis (falha de cálculo marca o grupo) e registra em `registro`
       com origem ORIGEM_LOTE e substituir=True. Nada aborta o restante do lote.
    4. `politica_conflito`: se já existe registro (técnica, amostra) vindo de OUTRA origem, ou substitui
       (a revisão anterior fica em 'alteracoes') ou mantém e marca o item como ignorado.
    """
    parametros = parametros or {}
    opcoes = opcoes_parser or OpcoesParser()
    resultado = ResultadoLote(iniciado_em=datetime.now().isoformat(timespec="seconds"))
    resultado.problemas = validar_plano(linhas, tecnicas)
    bloqueadas = indices_bloqueados(resultado.problemas)

    candidatas: List[int] = []
    for i, linha in enumerate(linhas):
        if not linha.processar:
            linha.status, linha.mensagem = IGNORADO, "Desmarcado para processamento."
        elif i in bloqueadas:
            linha.status, linha.mensagem = ERRO, bloqueadas[i]
        elif somente_pendentes and linha.status == OK:
            continue
        else:
            candidatas.append(i)

    grupos: "OrderedDict[Tuple[str, str], List[int]]" = OrderedDict()
    for i in candidatas:
        grupos.setdefault((nome_amostra_limpo(linhas[i].amostra), linhas[i].tecnica), []).append(i)

    total = len(grupos)
    for n, ((amostra, tid), idxs) in enumerate(grupos.items(), start=1):
        tec = tecnicas[tid]
        if progresso is not None:
            progresso(n - 1, total, f"{amostra} · {tec.rotulo} ({len(idxs)} arquivo(s))")
        grupos_graf = [
            g for g in (normalizar_grupo_grafico(linhas[i].grupo_grafico) for i in idxs) if g is not None
        ]
        item = ItemProcessado(
            amostra=amostra,
            tecnica=tid,
            arquivos=[linhas[i].arquivo for i in idxs],
            grupo_grafico=grupos_graf[0] if grupos_graf else None,
        )
        resultado.itens.append(item)
        params = {**tec.parametros_padrao, **dict(parametros.get(tid, {}))}

        # --- leitura isolada por arquivo
        parseados: List[ArquivoParseado] = []
        linhas_ok: List[int] = []
        for i in idxs:
            linha = linhas[i]
            try:
                dados = tec.parsear(conteudo_de(linha), linha.arquivo, opcoes, params)
                meta = dados if hasattr(dados, "decimal_usado") else None
                if meta is None and isinstance(dados, tuple):
                    meta = next((x for x in dados if hasattr(x, "decimal_usado")), None)
                parseados.append(ArquivoParseado(nome=linha.arquivo, dados=dados, meta=meta))
                linhas_ok.append(i)
            except Exception as exc:  # noqa: BLE001 - isolamento deliberado: nenhuma falha derruba o lote
                linha.status, linha.mensagem = ERRO, f"Leitura: {_msg_excecao(exc)}"
        if not parseados:
            item.status, item.mensagem = ERRO, "Nenhum arquivo do grupo pôde ser lido."
            continue
        item.arquivos = [linhas[i].arquivo for i in linhas_ok]

        # --- cálculo do grupo
        try:
            subs = tec.calcular(parseados, params)
            if not subs:
                raise ValueError("A técnica não produziu nenhum resultado para este grupo.")
        except Exception as exc:  # noqa: BLE001
            msg = f"Cálculo: {_msg_excecao(exc)}"
            item.status, item.mensagem = ERRO, msg
            for i in linhas_ok:
                linhas[i].status, linhas[i].mensagem = ERRO, msg
            continue

        # --- registro isolado por sub-resultado
        registros_ok = 0
        for sub in subs:
            nome = nome_registro(amostra, sub.sufixo)
            try:
                existente = registro.obter(nome, tec.tecnica_resultados)
                if (
                    existente is not None
                    and existente.origem != ORIGEM_LOTE
                    and politica_conflito == CONFLITO_MANTER
                ):
                    item.avisos.append(f"'{nome}' mantido: já registrado por '{existente.origem}'.")
                    item.status_registro[nome] = "mantido (outra origem)"
                    continue
                meta = {
                    **sub.meta,
                    "arquivos": [p.nome for p in parseados],
                    "n_arquivos": len(parseados),
                    "parametros": {k: v for k, v in params.items()},
                    "lote": True,
                }
                if item.grupo_grafico is not None:
                    meta["grupo_grafico"] = item.grupo_grafico
                if existente is not None and existente.origem != ORIGEM_LOTE:
                    item.avisos.append(f"'{nome}' substituiu o registro de '{existente.origem}'.")
                status = registro.registrar(
                    nome,
                    tec.tecnica_resultados,
                    sub.metricas,
                    unidades={k: v for k, v in sub.unidades.items() if k in sub.metricas},
                    meta=meta,
                    origem=ORIGEM_LOTE,
                    substituir=True,
                )
                item.registros.append(nome)
                item.status_registro[nome] = status
                item.avisos.extend(sub.avisos)
                registros_ok += 1
            except Exception as exc:  # noqa: BLE001
                item.avisos.append(f"Registro de '{nome}' falhou: {_msg_excecao(exc)}")

        if registros_ok > 0:
            item.status = OK
            falhas = len(idxs) - len(linhas_ok)
            item.mensagem = f"{registros_ok} registro(s) em '{tec.rotulo}'" + (
                f"; {falhas} arquivo(s) do grupo falharam na leitura." if falhas else "."
            )
            for i in linhas_ok:
                linhas[i].status, linhas[i].mensagem = OK, item.mensagem
        elif item.status_registro and all(v.startswith("mantido") for v in item.status_registro.values()):
            item.status, item.mensagem = IGNORADO, "Registro existente mantido (política de conflito)."
            for i in linhas_ok:
                linhas[i].status, linhas[i].mensagem = IGNORADO, item.mensagem
        else:
            item.status, item.mensagem = ERRO, "Nenhum resultado pôde ser registrado."
            for i in linhas_ok:
                linhas[i].status, linhas[i].mensagem = ERRO, "; ".join(item.avisos) or item.mensagem

    if progresso is not None:
        progresso(total, total, "Concluído")
    resultado.concluido_em = datetime.now().isoformat(timespec="seconds")
    return resultado