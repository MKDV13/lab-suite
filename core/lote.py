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
import re
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from core import resultados as registro_central
from core.parsers import OpcoesParser

# ==============================================================================
# CONSTANTES
# ==============================================================================
ORIGEM_LOTE = "addon_98_lote_amostras"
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


# ==============================================================================
# CONTRATO DAS TÉCNICAS (injetado; implementado em core/lote_tecnicas.py)
# ==============================================================================
@dataclass(frozen=True)
class SaidaLote:
    """Uma saída gráfica selecionável (id estável + rótulo para a interface)."""

    id: str
    rotulo: str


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


Tecnicas = Mapping[str, TecnicaLote]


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
        sem_tecnica = [p for p in partes if p.casefold() not in _TOKENS_TECNICA]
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
            nova = sugerir_amostra(linha.arquivo, prefixo, modo_data, data_fixa, remover_tokens_tecnica)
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
    return json.dumps(dados, ensure_ascii=False, indent=indent, default=str)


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
        linha = LinhaPlano.de_dict(bruta)
        linha.status, linha.mensagem = PENDENTE, ""  # o que foi processado antes não vale para esta sessão
        linhas.append(linha)
    saidas = dados.get("saidas_por_tecnica") or {}
    parametros = dados.get("parametros") or {}
    opcoes = dados.get("opcoes") or {}
    if not isinstance(saidas, dict) or not isinstance(parametros, dict) or not isinstance(opcoes, dict):
        raise ValueError("Campos 'saidas_por_tecnica', 'parametros' e 'opcoes' devem ser objetos.")
    return PlanoLote(
        linhas=linhas,
        saidas_por_tecnica={str(k): [str(x) for x in v] for k, v in saidas.items()},
        parametros={str(k): dict(v) for k, v in parametros.items()},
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