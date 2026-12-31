# -*- coding: utf-8 -*-
"""
core/addon_utils.py
Utilitários leves, funcionais e opcionais para construção de novos add-ons em
qualquer área de ciência de materiais (sem herança obrigatória nem acoplamento
a uma técnica específica).

Recursos principais:
  1. Namespace de estado (`namespace_estado` / `EstadoAddon`): isola chaves de
     `st.session_state` por add-on sem colisão entre abas/widgets.
  2. Leitura e validação flexível de tabelas (`ler_tabela_flexivel`,
     `mapear_colunas_por_alias`, `validar_colunas_tabela`): suporta `.csv`,
     `.txt`, `.tsv`, `.dat` (e `.xlsx` opcional via `openpyxl`) com detecção
     de separador, decimal e encoding, preservando apóstrofos em cabeçalhos.
  3. Extração extensível de metadados (`extrair_metadados_nome`,
     `editar_metadados_ui`): infere amostra, condição, parâmetros e data com
     fallback editável na UI.
  4. Integração com `cfg_plot` e `core/presets_export.py` (`seletor_preset_ui`,
     `aplicar_estilo_figura`, `exportar_resultados_zip`,
     `render_botao_exportacao_zip`).
  5. Tratamento padronizado de erros na UI (`executar_com_aviso_ui`,
     `ler_arquivos_flexiveis_ui`).
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import re
import traceback
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from core.estilo import aplicar_estilo_figura, aplicar_estilo_origin, legenda_origin
from core.i18n import DEFAULT_LOCALE, t
from core.parsers import (
    OpcoesParser,
    ResultadoLeituraTabela,
    converter_serie_float,
    decodificar_bytes_seguro,
    exibir_diagnostico_leitura,
    fundir_unidades_cabecalho,
    ler_arquivo_cientifico,
    split_linha_candidato,
)
from core.presets_export import (
    PALETAS_CORES,
    PRESETS_VISUALIZACAO,
    ROTULOS_PALETAS,
    aplicar_preset_cfg,
    empacotar_zip_em_memoria,
)
from core.upload_store import (
    restaurar_widgets_sem_default_sessao,
    salvar_param_sessao,
)

if TYPE_CHECKING:
    from core.ui import EntradaArquivos


def _obter_streamlit() -> Any:
    """Importa `streamlit` sob demanda, preservando hooks de teste atribuídos em `addon_utils.st`."""
    hook = globals().get("st")
    if hook is not None:
        return hook
    import streamlit as _st  # noqa: PLC0415

    return _st


def __getattr__(name: str) -> Any:
    """Fornece `addon_utils.st` e `EntradaArquivos` sob demanda sem importar `streamlit` na carga."""
    if name == "st":
        import streamlit as _st  # noqa: PLC0415

        return _st
    if name == "EntradaArquivos":
        from core.ui import EntradaArquivos  # noqa: PLC0415

        return EntradaArquivos
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def msg_aviso(texto: str) -> None:
    """Wrapper lazy de `core.ui.msg_aviso` para preservar import headless de `core.addon_utils`."""
    from core.ui import msg_aviso as _msg_aviso  # noqa: PLC0415

    _msg_aviso(texto)


def msg_erro_leitura(nome_arquivo: str, exc: BaseException, contexto: str = "") -> None:
    """Wrapper lazy de `core.ui.msg_erro_leitura` para preservar import headless de `core.addon_utils`."""
    from core.ui import msg_erro_leitura as _msg_erro_leitura  # noqa: PLC0415

    _msg_erro_leitura(nome_arquivo, exc, contexto=contexto)


_TITULO_PADRAO_METADADOS = "🏷️ Metadados Inferidos (editáveis por arquivo)"
_LABEL_GERAR_ZIP_PADRAO = "📦 Gerar Pacote Consolidado (.ZIP)"
_LABEL_BAIXAR_ZIP_PADRAO = "📥 Baixar Pacote (.ZIP)"
_CONTEXTO_ERRO_TABULAR_PADRAO = "arquivo tabular"


def _idioma_ativo(st_mod: Any = None) -> str:
    """Lê o idioma ativo em `session_state['idioma']` com fallback para `DEFAULT_LOCALE`."""
    try:
        alvo = _obter_streamlit() if st_mod is None else st_mod
        estado = getattr(alvo, "session_state", None)
        if isinstance(estado, Mapping):
            return str(estado.get("idioma", DEFAULT_LOCALE) or DEFAULT_LOCALE)
    except Exception:
        pass
    return DEFAULT_LOCALE


def _tr(chave_tr: str, st_mod: Any = None, **kwargs: Any) -> str:
    return t(f"core.addon_utils.{chave_tr}", lang=_idioma_ativo(st_mod), **kwargs)


# ==============================================================================
# 1. NAMESPACE DE ESTADO (session_state ISOLADO POR ADD-ON)
# ==============================================================================
def _sanitizar_identificador(texto: Any) -> str:
    limpo = re.sub(r"[^a-zA-Z0-9_]+", "_", str(texto or "").strip()).strip("_")
    return limpo


class EstadoAddon:
    """
    Namespace isolado sobre `st.session_state` (ou um `dict` injetado em testes).
    Garante chaves no formato `<prefixo>_<nome>` sem colisão entre abas.
    """

    def __init__(self, prefixo: str, store: Optional[MutableMapping[str, Any]] = None) -> None:
        slug = _sanitizar_identificador(prefixo)
        if not slug:
            raise ValueError("O prefixo de namespace do add-on não pode ser vazio.")
        self.prefixo: str = slug
        self._store_custom: Optional[MutableMapping[str, Any]] = store

    @property
    def _store(self) -> MutableMapping[str, Any]:
        return self._store_custom if self._store_custom is not None else _obter_streamlit().session_state

    def key(self, *partes: Any) -> str:
        itens = [self.prefixo]
        for p in partes:
            s = _sanitizar_identificador(p)
            if s:
                itens.append(s)
        if len(itens) == 1:
            raise ValueError("Informe ao menos uma parte não vazia para compor a chave.")
        return "_".join(itens)

    def get(self, nome: str, padrao: Any = None) -> Any:
        return self._store.get(self.key(nome), padrao)

    def set(self, nome: str, valor: Any) -> Any:
        k = self.key(nome)
        self._store[k] = valor
        return valor

    def setdefault(self, nome: str, padrao: Any) -> Any:
        return self._store.setdefault(self.key(nome), padrao)

    def pop(self, nome: str, padrao: Any = None) -> Any:
        return self._store.pop(self.key(nome), padrao)

    def has(self, nome: str) -> bool:
        return self.key(nome) in self._store

    def keys(self) -> List[str]:
        pref = f"{self.prefixo}_"
        return [k for k in self._store.keys() if isinstance(k, str) and k.startswith(pref)]

    def limpar(self, manter: Sequence[str] = ()) -> int:
        manter_chaves = {self.key(m) for m in manter}
        removidas = 0
        for k in list(self.keys()):
            if k not in manter_chaves:
                del self._store[k]
                removidas += 1
        return removidas


def namespace_estado(prefixo: str, store: Optional[MutableMapping[str, Any]] = None) -> EstadoAddon:
    """Cria um namespace isolado para armazenar chaves de widgets e estado do add-on."""
    return EstadoAddon(prefixo, store=store)


# ==============================================================================
# 2. LEITURA E VALIDAÇÃO FLEXÍVEL DE ARQUIVOS TABULARES
# ==============================================================================
@dataclass
class TabelaCarregada:
    """Tabela científica lida em memória com colunas numéricas normalizadas."""

    nome_arquivo: str
    df: pd.DataFrame
    df_bruto: pd.DataFrame
    colunas_numericas: List[str]
    meta_leitura: ResultadoLeituraTabela
    avisos: List[str] = field(default_factory=list)
    colunas_mapeadas: Dict[str, Optional[str]] = field(default_factory=dict)


def _limpar_aspas_externas(texto: str) -> str:
    s = str(texto).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        return s[1:-1].strip()
    return s


def _recuperar_nomes_cabecalho(
    conteudo_bytes: bytes,
    res: ResultadoLeituraTabela,
    opcoes: Optional[OpcoesParser],
) -> List[str]:
    """Preserva símbolos como apóstrofos finais (ex.: Z', V') quando `tem_cabecalho=True`."""
    cols_atual = [str(c) for c in res.df.columns]
    if not res.tem_cabecalho or not cols_atual:
        return cols_atual

    opts = opcoes or OpcoesParser()
    texto, _ = decodificar_bytes_seguro(conteudo_bytes, opts.encoding)
    linhas = texto.splitlines()
    if not (0 <= res.linha_inicio_dados < len(linhas)):
        return cols_atual

    fatia = [l for l in linhas[res.linha_inicio_dados :] if l.strip()]
    if len(fatia) < 2:
        return cols_atual

    toks_dados = split_linha_candidato(fatia[1], res.sep_usado)
    if toks_dados and toks_dados[-1] == "":
        toks_dados = toks_dados[:-1]
    n_dados = len(toks_dados)

    toks_hdr = split_linha_candidato(fatia[0], res.sep_usado)
    if toks_hdr and toks_hdr[-1] == "":
        toks_hdr = toks_hdr[:-1]

    fundido = fundir_unidades_cabecalho(toks_hdr, n_dados)
    nomes_brutos: Optional[List[str]] = None
    if fundido is not None:
        nomes_brutos = fundido
    elif len(toks_hdr) >= 2 and abs(len(toks_hdr) - n_dados) <= 1:
        nomes_brutos = toks_hdr
    else:
        for sh in (",", ";", "\t", r"\s+"):
            if sh == res.sep_usado:
                continue
            th = split_linha_candidato(fatia[0], sh)
            if th and th[-1] == "":
                th = th[:-1]
            th_adj = fundir_unidades_cabecalho(th, n_dados) or th
            if len(th_adj) >= 2 and abs(len(th_adj) - n_dados) <= 2:
                nomes_brutos = th_adj
                break

    if not nomes_brutos:
        return cols_atual

    limpos: List[str] = []
    vistos: Dict[str, int] = {}
    for idx_c, raw in enumerate(nomes_brutos):
        nome = _limpar_aspas_externas(raw)
        if not nome or nome.lower().startswith("unnamed"):
            nome = f"Col_{idx_c + 1}"
        if nome in vistos:
            vistos[nome] += 1
            nome = f"{nome}_{vistos[nome]}"
        else:
            vistos[nome] = 1
        limpos.append(nome)

    if len(limpos) >= len(cols_atual):
        return limpos[: len(cols_atual)]
    return cols_atual


def _normalizar_token_alias(texto: str) -> str:
    return re.sub(r"[\s_\-\(\)\[\]]+", "", str(texto).strip().casefold())


def mapear_colunas_por_alias(
    colunas: Sequence[str],
    aliases: Mapping[str, Sequence[str]],
) -> Dict[str, Optional[str]]:
    """
    Mapeia nomes lógicos para colunas reais de uma tabela usando listas de aliases.
    Prioriza igualdade exata (case-insensitive) e depois correspondência parcial,
    evitando associar a mesma coluna física a mais de um papel.
    """
    cols_str = [str(c) for c in colunas]
    usadas: set = set()
    resultado: Dict[str, Optional[str]] = {}

    for papel, candidatos in aliases.items():
        encontrada: Optional[str] = None
        cands_norm = [_normalizar_token_alias(a) for a in candidatos if str(a).strip()]
        cands_low = [str(a).strip().casefold() for a in candidatos if str(a).strip()]

        # 1ª passada: igualdade exata
        for col in cols_str:
            if col in usadas:
                continue
            col_low = col.strip().casefold()
            col_norm = _normalizar_token_alias(col)
            if col_low in cands_low or col_norm in cands_norm:
                encontrada = col
                break

        # 2ª passada: substring / token
        if encontrada is None:
            for col in cols_str:
                if col in usadas:
                    continue
                col_low = col.strip().casefold()
                col_norm = _normalizar_token_alias(col)
                if any(a in col_low for a in cands_low) or any(a and a in col_norm for a in cands_norm):
                    encontrada = col
                    break

        if encontrada is not None:
            usadas.add(encontrada)
        resultado[str(papel)] = encontrada

    return resultado


def validar_colunas_tabela(
    df: pd.DataFrame,
    obrigatorias: Sequence[str],
    *,
    numericas: Sequence[str] = (),
    min_pontos_validos: int = 2,
    contexto: str = "tabela",
) -> None:
    """
    Valida presença de colunas obrigatórias e pontos numéricos suficientes,
    levantando `ValueError` descritivo (em vez de `KeyError` cru).
    """
    cols = [str(c) for c in df.columns]
    faltando = [str(c) for c in obrigatorias if str(c) not in cols]
    if faltando:
        disp = ", ".join(cols) if cols else "(nenhuma)"
        raise ValueError(
            f"Coluna(s) obrigatória(s) ausente(s) em {contexto}: {', '.join(faltando)}. "
            f"Colunas disponíveis: {disp}."
        )

    for col in numericas:
        col_s = str(col)
        if col_s not in cols:
            raise ValueError(f"Coluna numérica '{col_s}' não encontrada em {contexto}.")
        serie = pd.to_numeric(df[col_s], errors="coerce")
        n_validos = int(np.isfinite(serie.to_numpy(dtype=float)).sum())
        if n_validos < int(min_pontos_validos):
            raise ValueError(
                f"A coluna '{col_s}' em {contexto} possui apenas {n_validos} valor(es) numérico(s) válido(s) "
                f"(mínimo exigido: {min_pontos_validos})."
            )


def normalizar_colunas_numericas(df_bruto: pd.DataFrame, decimal: str) -> Tuple[pd.DataFrame, List[str]]:
    df_out = pd.DataFrame(index=df_bruto.index)
    cols_num: List[str] = []

    for col in df_bruto.columns:
        nome = str(col)
        serie_bruta = df_bruto[col]
        if pd.api.types.is_bool_dtype(serie_bruta):
            df_out[nome] = serie_bruta.copy()
            continue
        if pd.api.types.is_numeric_dtype(serie_bruta):
            s_num = pd.to_numeric(serie_bruta, errors="coerce").astype(float)
            df_out[nome] = s_num
            if int(np.isfinite(s_num.to_numpy(dtype=float)).sum()) >= 1:
                cols_num.append(nome)
            continue

        mask_nao_vazio = serie_bruta.notna() & (serie_bruta.astype(str).str.strip() != "")
        nao_vazios = int(mask_nao_vazio.sum())
        if nao_vazios == 0:
            df_out[nome] = serie_bruta
            continue

        s_num = converter_serie_float(serie_bruta, decimal=decimal)
        n_num = int(np.isfinite(s_num.to_numpy(dtype=float)).sum())
        if n_num >= min(2, nao_vazios) and (n_num / max(1, nao_vazios)) >= 0.5:
            df_out[nome] = s_num
            cols_num.append(nome)
        else:
            df_out[nome] = serie_bruta.map(lambda v: "" if pd.isna(v) else str(v).strip())

    return df_out, cols_num


_normalizar_colunas_numericas = normalizar_colunas_numericas


def tentar_leitura_mista(
    conteudo_bytes: bytes,
    opcoes: Optional[OpcoesParser],
) -> Optional[Tuple[pd.DataFrame, ResultadoLeituraTabela]]:
    """
    Fallback para tabelas com colunas mistas (numéricas + texto/rótulos) onde o
    detector puramente numérico de `ler_arquivo_cientifico` recua para 1 coluna.
    """
    opts = opcoes or OpcoesParser()
    texto, enc_usado = decodificar_bytes_seguro(conteudo_bytes, opts.encoding)
    linhas = texto.splitlines()
    if opts.skip_extra > 0 and opts.skip_extra < len(linhas):
        linhas = linhas[opts.skip_extra :]

    linhas_uteis = [
        (idx, ln)
        for idx, ln in enumerate(linhas)
        if ln.strip() and not ln.strip().startswith(("#", "!", "//"))
    ]
    if len(linhas_uteis) < 2:
        return None

    seps = [opts.sep] if opts.sep != "auto" else ["\t", ";", ",", r"\s+"]
    decs = [opts.decimal] if opts.decimal != "auto" else [".", ","]

    melhor: Optional[Tuple[int, int, str, str, int, List[str], List[List[str]]]] = None
    for sep in seps:
        tokenizadas = []
        for idx, ln in linhas_uteis:
            toks = split_linha_candidato(ln, sep)
            if toks and toks[-1] == "":
                toks = toks[:-1]
            tokenizadas.append((idx, toks))

        contagens = [len(t) for _, t in tokenizadas if len(t) >= 2]
        if not contagens:
            continue
        n_cols_alvo = max(set(contagens), key=contagens.count)
        bloco = [(idx, t) for idx, t in tokenizadas if len(t) == n_cols_alvo]
        if len(bloco) < 2:
            continue

        hdr_toks = [_limpar_aspas_externas(t) for t in bloco[0][1]]
        linhas_dados = [t for _, t in bloco[1:]]
        # Se a primeira linha já for numérica em >= 2 colunas, trata como sem cabeçalho
        n_hdr_num = sum(
            1
            for tok in hdr_toks
            if np.isfinite(converter_serie_float(pd.Series([tok]), decimal=decs[0]).iloc[0])
        )
        tem_hdr = n_hdr_num < max(1, n_cols_alvo // 2)
        if not tem_hdr:
            linhas_dados = [t for _, t in bloco]
            cols = [f"Col_{i + 1}" for i in range(n_cols_alvo)]
        else:
            vistos: Dict[str, int] = {}
            cols = []
            for i, h in enumerate(hdr_toks):
                nome = h.strip() or f"Col_{i + 1}"
                if nome in vistos:
                    vistos[nome] += 1
                    nome = f"{nome}_{vistos[nome]}"
                else:
                    vistos[nome] = 1
                cols.append(nome)

        df_cand = pd.DataFrame(linhas_dados, columns=cols, dtype=str)
        for dec in decs:
            _, cols_num = normalizar_colunas_numericas(df_cand, dec)
            if not cols_num:
                continue
            score = (len(cols_num), len(df_cand))
            if melhor is None or score > (melhor[0], melhor[1]):
                melhor = (len(cols_num), len(df_cand), sep, dec, bloco[0][0], cols, linhas_dados, tem_hdr)

    if melhor is None:
        return None

    _, _, sep_ok, dec_ok, start_idx, cols_ok, dados_ok, tem_hdr_ok = melhor
    df_final = pd.DataFrame(dados_ok, columns=cols_ok, dtype=str)
    meta = ResultadoLeituraTabela(
        df=df_final,
        encoding_usado=enc_usado,
        sep_usado=sep_ok,
        decimal_usado=dec_ok,
        linha_inicio_dados=start_idx + opts.skip_extra,
        tem_cabecalho=tem_hdr_ok,
        linhas_brutas_topo=linhas[:15],
    )
    return df_final, meta


_tentar_leitura_mista = tentar_leitura_mista


def extrair_stem_e_extensao(nome_arquivo: str) -> Tuple[str, str]:
    """
    Separa `(stem, extensao_minuscula)` sem confundir pontos decimais ou versões
    em nomes de arquivos sem extensão (ex.: `'I-V P3HT - 0.5V - S1'` -> `ext == ''`).
    """
    nome_limpo = str(nome_arquivo or "").replace("\\", "/").split("/")[-1].strip()
    if not nome_limpo:
        return "Amostra", ""
    base, ponto, ext_cand = nome_limpo.rpartition(".")
    if ponto and base and 1 <= len(ext_cand) <= 5 and ext_cand.isalnum() and not ext_cand.isdigit():
        return base, ext_cand.casefold()
    return nome_limpo, ""


_extrair_stem_e_extensao = extrair_stem_e_extensao


def ler_tabela_flexivel(
    conteudo_bytes: bytes,
    nome_arquivo: str = "dados.csv",
    *,
    opcoes: Optional[OpcoesParser] = None,
    converter_numericas: bool = True,
    colunas_obrigatorias: Optional[Sequence[str]] = None,
    aliases_colunas: Optional[Mapping[str, Sequence[str]]] = None,
    min_linhas: int = 2,
    min_colunas_numericas: int = 1,
    sheet_name: Any = 0,
) -> TabelaCarregada:
    """
    Lê em memória arquivos tabulares (`.csv`, `.txt`, `.tsv`, `.dat`, arquivos sem
    extensão e `.xlsx`/`.xls` quando `openpyxl` estiver instalado), normaliza colunas
    numéricas respeitando separador/decimal/encoding e valida requisitos mínimos.
    """
    if not conteudo_bytes or not conteudo_bytes.strip():
        raise ValueError(f"O arquivo '{nome_arquivo}' está vazio.")

    _, ext = _extrair_stem_e_extensao(nome_arquivo)
    avisos: List[str] = []

    if ext in ("xlsx", "xls"):
        req_pkg = "openpyxl" if ext == "xlsx" else "xlrd"
        if importlib.util.find_spec(req_pkg) is None:
            raise ValueError(
                f"O arquivo '{nome_arquivo}' está em formato Excel (.{ext}), mas a biblioteca opcional "
                f"`{req_pkg}` não está instalada. Exporte a planilha como `.csv`/`.tsv` ou instale `{req_pkg}`."
            )
        try:
            df_excel = pd.read_excel(io.BytesIO(conteudo_bytes), sheet_name=sheet_name, engine=req_pkg)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Falha ao ler planilha Excel '{nome_arquivo}': {exc}") from exc
        if not isinstance(df_excel, pd.DataFrame):
            raise ValueError(
                f"A leitura de '{nome_arquivo}' com sheet_name={sheet_name!r} retornou múltiplas abas "
                f"({type(df_excel).__name__}); selecione uma única aba tabular."
            )
        if df_excel.empty:
            raise ValueError(f"A planilha '{nome_arquivo}' não contém dados.")
        df_excel = df_excel.dropna(how="all").reset_index(drop=True)
        df_excel.columns = [str(c).strip() or f"Col_{i + 1}" for i, c in enumerate(df_excel.columns)]
        meta = ResultadoLeituraTabela(
            df=df_excel.astype(str),
            encoding_usado="excel",
            sep_usado="excel",
            decimal_usado=".",
            linha_inicio_dados=0,
            tem_cabecalho=True,
        )
        df_bruto = df_excel
    else:
        meta = ler_arquivo_cientifico(conteudo_bytes, opcoes=opcoes)
        df_bruto = meta.df.copy()
        if not df_bruto.empty:
            cols_brutas = _recuperar_nomes_cabecalho(conteudo_bytes, meta, opcoes)
            if len(cols_brutas) == len(df_bruto.columns):
                df_bruto.columns = cols_brutas

        if df_bruto.empty or df_bruto.shape[1] < 2:
            misto = _tentar_leitura_mista(conteudo_bytes, opcoes)
            if misto is not None:
                df_bruto, meta = misto

        if df_bruto.empty:
            raise ValueError(
                f"Não foi possível reconhecer uma tabela numérica em '{nome_arquivo}'. "
                "Verifique o separador/decimal no painel de override do parser."
            )

    if converter_numericas:
        df_norm, cols_num = _normalizar_colunas_numericas(df_bruto, meta.decimal_usado)
    else:
        df_norm = df_bruto.copy()
        cols_num = [
            str(c)
            for c in df_norm.columns
            if int(np.isfinite(converter_serie_float(df_norm[c], decimal=meta.decimal_usado).to_numpy(dtype=float)).sum()) >= 1
        ]

    df_norm = df_norm.dropna(how="all").reset_index(drop=True)
    if len(df_norm) < int(min_linhas):
        raise ValueError(
            f"'{nome_arquivo}' possui apenas {len(df_norm)} linha(s) válida(s) (mínimo exigido: {min_linhas})."
        )
    if len(cols_num) < int(min_colunas_numericas):
        raise ValueError(
            f"'{nome_arquivo}' possui apenas {len(cols_num)} coluna(s) numérica(s) "
            f"(mínimo exigido: {min_colunas_numericas})."
        )

    mapa = mapear_colunas_por_alias(list(df_norm.columns), aliases_colunas) if aliases_colunas else {}
    if colunas_obrigatorias:
        cols_resolvidas: List[str] = []
        faltando_alias: List[str] = []
        for req in colunas_obrigatorias:
            req_s = str(req)
            if req_s in df_norm.columns:
                cols_resolvidas.append(req_s)
            elif req_s in mapa:
                if mapa[req_s] is not None:
                    cols_resolvidas.append(str(mapa[req_s]))
                else:
                    faltando_alias.append(req_s)
            else:
                faltando_alias.append(req_s)
        if faltando_alias:
            disp = ", ".join(map(str, df_norm.columns))
            raise ValueError(
                f"Coluna(s) obrigatória(s) ausente(s) em '{nome_arquivo}': {', '.join(faltando_alias)}. "
                f"Colunas disponíveis: {disp}."
            )
        num_resolvidas = [c for c in cols_resolvidas if c in cols_num]
        validar_colunas_tabela(
            df_norm,
            cols_resolvidas,
            numericas=num_resolvidas,
            min_pontos_validos=min(int(min_linhas), len(df_norm)),
            contexto=f"'{nome_arquivo}'",
        )

    return TabelaCarregada(
        nome_arquivo=str(nome_arquivo),
        df=df_norm,
        df_bruto=df_bruto,
        colunas_numericas=cols_num,
        meta_leitura=meta,
        avisos=avisos,
        colunas_mapeadas=mapa,
    )


# ==============================================================================
# 3. EXTRAÇÃO OPCIONAL E EXTENSÍVEL DE METADADOS DO NOME DE ARQUIVO
# ==============================================================================
_RE_DATA_ISO = re.compile(r"(?<!\d)(20\d{2})[-_.]?(\d{2})[-_.]?(\d{2})(?!\d)")
_RE_PARAM_UNIDADE = re.compile(
    r"^(?:[a-zA-Z]{1,6}[-=]?)?[+-]?\d+(?:[.,]\d+)?"
    r"(?:mv|v|ma|ua|µa|na|pa|a|hz|khz|mhz|ghz|k|c|°c|nm|um|µm|mm|cm|ppm|ppb|rh|%|s|min|h)"
    r"(?:rms|pp|dc|ac)?$",
    re.IGNORECASE,
)
_TOKENS_CONDICAO_PADRAO = {
    "antes",
    "before",
    "pre",
    "pré",
    "inicial",
    "baseline",
    "seco",
    "dry",
    "durante",
    "during",
    "exposto",
    "pos",
    "pós",
    "after",
    "post",
    "recuperacao",
    "recuperação",
    "purga",
    "transfer",
    "output",
    "saida",
    "saída",
    "histerese",
    "hysteresis",
    "bias",
    "stress",
    "estabilidade",
    "stability",
    "ciclo",
    "cycle",
    "dark",
    "escuro",
    "light",
    "luz",
    "n2",
    "o2",
    "ar",
    "air",
    "umidade",
    "humid",
    "nh3",
    "no2",
    "h2s",
    "co2",
    "on",
    "off",
}
_TOKENS_IGNORAR_PADRAO = {"csv", "txt", "tsv", "dat", "xlsx", "raw", "export", "dados", "data"}


@dataclass
class MetadadosArquivo:
    """Metadados inferidos do nome do arquivo (editáveis na interface)."""

    arquivo: str
    amostra: str
    condicao: str = "Padrão"
    parametros_nome: str = ""
    data_iso: Optional[str] = None
    extras: Dict[str, str] = field(default_factory=dict)


def extrair_metadados_nome(
    nome_arquivo: str,
    *,
    tokens_condicao: Optional[Iterable[str]] = None,
    tokens_ignorar: Optional[Iterable[str]] = None,
    padroes_extras: Optional[Mapping[str, str]] = None,
) -> MetadadosArquivo:
    """
    Infere `amostra`, `condicao`, `parametros_nome` e `data_iso` a partir do nome
    do arquivo, permitindo extensão por área (`tokens_condicao`, `padroes_extras`).
    """
    nome_limpo = str(nome_arquivo or "").replace("\\", "/").split("/")[-1]
    stem, _ = _extrair_stem_e_extensao(nome_limpo)
    stem = stem.strip() or "Amostra"

    extras: Dict[str, str] = {}
    if padroes_extras:
        for chave_ex, padrao in padroes_extras.items():
            m_ex = re.search(padrao, stem, re.IGNORECASE)
            if m_ex:
                extras[str(chave_ex)] = m_ex.group(1) if m_ex.groups() else m_ex.group(0)

    data_iso: Optional[str] = None
    stem_work = stem
    m_data = _RE_DATA_ISO.search(stem)
    if m_data:
        try:
            yy, mm, dd = int(m_data.group(1)), int(m_data.group(2)), int(m_data.group(3))
            if 1 <= mm <= 12 and 1 <= dd <= 31:
                data_iso = f"{yy:04d}-{mm:02d}-{dd:02d}"
                stem_work = (stem[: m_data.start()] + "_" + stem[m_data.end() :]).strip("_")
        except ValueError:
            pass

    cond_set = set(_TOKENS_CONDICAO_PADRAO)
    if tokens_condicao:
        cond_set.update(str(t).strip().casefold() for t in tokens_condicao if str(t).strip())

    ignorar_set = set(_TOKENS_IGNORAR_PADRAO)
    if tokens_ignorar:
        ignorar_set.update(str(t).strip().casefold() for t in tokens_ignorar if str(t).strip())

    # Preserva tokens com hífen quando já representam um parâmetro (ex.: Vds-20V)
    brutos = [t for t in re.split(r"[\s_]+", stem_work) if t]
    tokens: List[str] = []
    for tok in brutos:
        if "-" in tok and not _RE_PARAM_UNIDADE.match(tok):
            tokens.extend([p for p in tok.split("-") if p])
        else:
            tokens.append(tok)

    amostra_toks: List[str] = []
    cond_toks: List[str] = []
    param_toks: List[str] = []
    for tok in tokens:
        t_low = tok.casefold()
        if t_low in ignorar_set:
            continue
        if _RE_PARAM_UNIDADE.match(tok):
            param_toks.append(tok)
        elif t_low in cond_set:
            cond_toks.append(tok)
        else:
            amostra_toks.append(tok)

    amostra = "_".join(amostra_toks).strip()
    if not amostra:
        amostra = re.sub(r"\s+", " ", stem_work or stem).strip() or "Amostra_1"

    return MetadadosArquivo(
        arquivo=nome_limpo or "dados.csv",
        amostra=amostra,
        condicao=" ".join(cond_toks).strip() or "Padrão",
        parametros_nome=" ".join(param_toks).strip(),
        data_iso=data_iso,
        extras=extras,
    )


def meta_leitura_para_dict(meta: ResultadoLeituraTabela) -> Dict[str, Any]:
    """Serializa `ResultadoLeituraTabela` em dict de tipos primitivos/`DataFrame` para `@st.cache_data`."""
    return {
        "df": meta.df,
        "encoding_usado": str(meta.encoding_usado),
        "sep_usado": str(meta.sep_usado),
        "decimal_usado": str(meta.decimal_usado),
        "linha_inicio_dados": int(meta.linha_inicio_dados),
        "tem_cabecalho": bool(meta.tem_cabecalho),
        "linhas_brutas_topo": list(meta.linhas_brutas_topo),
    }


def dict_para_meta_leitura(dados: Mapping[str, Any]) -> ResultadoLeituraTabela:
    """Reconstrói `ResultadoLeituraTabela` fora de `@st.cache_data` (cópia defensiva de `df`)."""
    df_bruto = dados.get("df")
    return ResultadoLeituraTabela(
        df=df_bruto.copy() if isinstance(df_bruto, pd.DataFrame) else pd.DataFrame(),
        encoding_usado=str(dados.get("encoding_usado", "utf-8")),
        sep_usado=str(dados.get("sep_usado", ",")),
        decimal_usado=str(dados.get("decimal_usado", ".")),
        linha_inicio_dados=int(dados.get("linha_inicio_dados", 0)),
        tem_cabecalho=bool(dados.get("tem_cabecalho", True)),
        linhas_brutas_topo=list(dados.get("linhas_brutas_topo") or []),
    )


def calcular_assinatura_metadados_ui(
    metadados_lista: Sequence[MetadadosArquivo],
    *,
    extra_colunas_leitura: Optional[Sequence[Mapping[str, Any]]] = None,
    assinaturas_arquivos: Optional[Sequence[Any]] = None,
) -> str:
    """
    Calcula assinatura estável incluindo nome do arquivo, tamanho/hash opcional de
    conteúdo (`assinaturas_arquivos`) e colunas extras de leitura, evitando reutilizar
    edições ou `Ativo=False` quando um arquivo diferente substitui outro de mesmo nome.
    """
    itens: List[str] = []
    for idx, meta in enumerate(metadados_lista):
        partes = [str(meta.arquivo)]
        if assinaturas_arquivos is not None and idx < len(assinaturas_arquivos):
            sig_val = assinaturas_arquivos[idx]
            if sig_val is not None:
                if isinstance(sig_val, (bytes, bytearray)):
                    raw = bytes(sig_val)
                    partes.append(f"b:{len(raw)}:{hashlib.sha1(raw).hexdigest()[:16]}")
                else:
                    partes.append(f"s:{sig_val}")
        if isinstance(meta.extras, Mapping):
            for k_ex in ("sha1", "hash", "tamanho_bytes", "size", "n_pontos"):
                if k_ex in meta.extras and meta.extras[k_ex] is not None:
                    partes.append(f"m:{k_ex}={meta.extras[k_ex]}")
        if extra_colunas_leitura is not None and idx < len(extra_colunas_leitura):
            extra = extra_colunas_leitura[idx]
            if isinstance(extra, Mapping):
                pares_ext = ",".join(f"{k}={extra[k]}" for k in sorted(extra.keys(), key=str))
                if pares_ext:
                    partes.append(f"e:{pares_ext}")
        itens.append(";".join(partes))
    return hashlib.sha1("|".join(itens).encode("utf-8")).hexdigest()[:12]


def editar_metadados_ui(
    metadados_lista: Sequence[MetadadosArquivo],
    estado: EstadoAddon,
    *,
    titulo: str = "🏷️ Metadados Inferidos (editáveis por arquivo)",
    extra_colunas_leitura: Optional[Sequence[Dict[str, Any]]] = None,
    expanded: bool = False,
    assinaturas_arquivos: Optional[Sequence[Any]] = None,
) -> Tuple[List[MetadadosArquivo], List[bool]]:
    """
    Exibe grade editável (`st.data_editor`) para ajustar amostra, condição e
    parâmetros de cada arquivo. Retorna `(metadados_editados, ativos)`.
    """
    pref_ed = f"{estado.key('meta_editor')}_"
    if not metadados_lista:
        for k in list(estado._store.keys()):
            if isinstance(k, str) and k.startswith(pref_ed):
                del estado._store[k]
        return [], []

    linhas_df: List[Dict[str, Any]] = []
    for idx, meta in enumerate(metadados_lista):
        row: Dict[str, Any] = {
            "Ativo": True,
            "Arquivo": meta.arquivo,
            "Amostra": meta.amostra,
            "Condição": meta.condicao,
            "Parâmetros": meta.parametros_nome,
        }
        if extra_colunas_leitura and idx < len(extra_colunas_leitura):
            row.update(extra_colunas_leitura[idx])
        linhas_df.append(row)

    df_in = pd.DataFrame(linhas_df)
    chaves_extra: List[str] = []
    vistos_extra: set[str] = set()
    for extra_item in extra_colunas_leitura or ():
        if isinstance(extra_item, Mapping):
            for k_ex in extra_item.keys():
                sk = str(k_ex)
                if sk not in vistos_extra:
                    vistos_extra.add(sk)
                    chaves_extra.append(sk)
    desabilitadas = ["Arquivo"] + chaves_extra
    assin = calcular_assinatura_metadados_ui(
        metadados_lista,
        extra_colunas_leitura=extra_colunas_leitura,
        assinaturas_arquivos=assinaturas_arquivos,
    )
    chave_ed = estado.key("meta_editor", assin)
    for k in list(estado._store.keys()):
        if isinstance(k, str) and k.startswith(pref_ed) and k != chave_ed:
            del estado._store[k]

    st_mod = _obter_streamlit()
    titulo_efetivo = (
        _tr("meta_expander_title", st_mod)
        if titulo == _TITULO_PADRAO_METADADOS
        else titulo
    )
    with st_mod.expander(titulo_efetivo, expanded=expanded):
        df_ed = st_mod.data_editor(
            df_in,
            key=chave_ed,
            hide_index=True,
            use_container_width=True,
            num_rows="fixed",
            disabled=desabilitadas,
            column_config={
                "Ativo": st_mod.column_config.CheckboxColumn(_tr("meta_col_active", st_mod), default=True),
                "Arquivo": st_mod.column_config.TextColumn(_tr("meta_col_file", st_mod)),
                "Amostra": st_mod.column_config.TextColumn(_tr("meta_col_sample", st_mod)),
                "Condição": st_mod.column_config.TextColumn(_tr("meta_col_condition", st_mod)),
                "Parâmetros": st_mod.column_config.TextColumn(_tr("meta_col_params", st_mod)),
            },
        )

    editados: List[MetadadosArquivo] = []
    ativos: List[bool] = []
    for idx, orig in enumerate(metadados_lista):
        if idx < len(df_ed):
            r = df_ed.iloc[idx]
            ativo = bool(r["Ativo"])
            am = str(r["Amostra"] if pd.notna(r["Amostra"]) else "").strip() or orig.amostra
            cond = str(r["Condição"] if pd.notna(r["Condição"]) else "").strip() or "Padrão"
            par = str(r["Parâmetros"] if pd.notna(r["Parâmetros"]) else "").strip()
            editados.append(
                MetadadosArquivo(
                    arquivo=orig.arquivo,
                    amostra=am,
                    condicao=cond,
                    parametros_nome=par,
                    data_iso=orig.data_iso,
                    extras=dict(orig.extras),
                )
            )
            ativos.append(ativo)
        else:
            editados.append(orig)
            ativos.append(True)
    return editados, ativos


# ==============================================================================
# 4. INTEGRAÇÃO COM cfg_plot, PRESETS E EXPORTAÇÃO EM .ZIP
# ==============================================================================
def seletor_preset_ui(
    cfg_plot: Mapping[str, Any],
    estado: EstadoAddon,
    *,
    container: Any = None,
    mostrar_paleta: bool = True,
) -> Dict[str, Any]:
    """
    Renderiza seletor compacto de Preset de Visualização/Exportação (e paleta
    para daltonismo) sem tocar em `st.sidebar` e devolve uma cópia efetiva de `cfg_plot`.
    """
    st_mod = _obter_streamlit()
    alvo = container if container is not None else st_mod
    opcoes_presets = list(PRESETS_VISUALIZACAO.keys())
    opcoes_pal = ["_preset_"] + list(PALETAS_CORES.keys())
    ns_preset = f"preset_{estado.prefixo}"

    try:
        store_alvo = estado._store
    except Exception:
        store_alvo = getattr(st_mod, "session_state", None)
    if not isinstance(store_alvo, MutableMapping):
        store_alvo = None

    if store_alvo is not None:
        specs_pre: Dict[str, Dict[str, Any]] = {
            estado.key("preset_vis"): {"param": "preset_vis", "tipo": "opcao", "opcoes": opcoes_presets},
        }
        if mostrar_paleta:
            specs_pre[estado.key("preset_pal")] = {"param": "preset_pal", "tipo": "opcao", "opcoes": opcoes_pal}
        restaurar_widgets_sem_default_sessao(store_alvo, ns_preset, specs_pre)

    if estado.has("preset_vis") and estado.get("preset_vis") not in PRESETS_VISUALIZACAO:
        estado.pop("preset_vis", None)
    preset_atual = estado.get("preset_vis", "sidebar_global")
    if preset_atual not in PRESETS_VISUALIZACAO:
        preset_atual = "sidebar_global"

    if mostrar_paleta:
        c1, c2 = alvo.columns([1.4, 1.0])
    else:
        c1, c2 = alvo, None

    nomes_presets_ui: Dict[str, str] = {
        "sidebar_global": _tr("preset_name_sidebar_global", st_mod),
        "artigo_nature_okabe": _tr("preset_name_artigo_nature_okabe", st_mod),
        "artigo_duplo_tol": _tr("preset_name_artigo_duplo_tol", st_mod),
        "tese_abnt": _tr("preset_name_tese_abnt", st_mod),
        "apresentacao_slides": _tr("preset_name_apresentacao_slides", st_mod),
        "impressao_pb": _tr("preset_name_impressao_pb", st_mod),
    }
    desc_presets_ui: Dict[str, str] = {
        "sidebar_global": _tr("preset_desc_sidebar_global", st_mod),
        "artigo_nature_okabe": _tr("preset_desc_artigo_nature_okabe", st_mod),
        "artigo_duplo_tol": _tr("preset_desc_artigo_duplo_tol", st_mod),
        "tese_abnt": _tr("preset_desc_tese_abnt", st_mod),
        "apresentacao_slides": _tr("preset_desc_apresentacao_slides", st_mod),
        "impressao_pb": _tr("preset_desc_impressao_pb", st_mod),
    }
    kwargs_preset: Dict[str, Any] = {
        "options": opcoes_presets,
        "format_func": lambda k: nomes_presets_ui.get(k, PRESETS_VISUALIZACAO[k].nome),
        "help": desc_presets_ui.get(preset_atual, PRESETS_VISUALIZACAO[preset_atual].descricao),
        "key": estado.key("preset_vis"),
    }
    if not estado.has("preset_vis"):
        kwargs_preset["index"] = opcoes_presets.index(preset_atual)
    preset_id = c1.selectbox(_tr("preset_select_label", st_mod), **kwargs_preset)
    if store_alvo is not None:
        salvar_param_sessao(store_alvo, ns_preset, "preset_vis", str(preset_id))

    pal_override: Optional[str] = None
    if mostrar_paleta and c2 is not None:
        if estado.has("preset_pal") and estado.get("preset_pal") not in opcoes_pal:
            estado.pop("preset_pal", None)
        rotulos_paletas_ui: Dict[str, str] = {
            "_preset_": _tr("palette_auto_from_preset", st_mod),
            "origin_classico": _tr("palette_origin_classico", st_mod),
            "okabe_ito": _tr("palette_okabe_ito", st_mod),
            "tol_bright": _tr("palette_tol_bright", st_mod),
            "tol_muted": _tr("palette_tol_muted", st_mod),
            "grayscale_pub": _tr("palette_grayscale_pub", st_mod),
        }
        kwargs_pal: Dict[str, Any] = {
            "options": opcoes_pal,
            "format_func": lambda k: rotulos_paletas_ui.get(k, ROTULOS_PALETAS.get(k, k)),
            "key": estado.key("preset_pal"),
        }
        if not estado.has("preset_pal"):
            kwargs_pal["index"] = 0
        pal_sel = c2.selectbox(_tr("palette_select_label", st_mod), **kwargs_pal)
        if store_alvo is not None:
            salvar_param_sessao(store_alvo, ns_preset, "preset_pal", str(pal_sel))
        pal_override = None if pal_sel == "_preset_" else pal_sel

    return aplicar_preset_cfg(cfg_plot, preset_id, palette_override=pal_override)


def exportar_resultados_zip(
    cfg_plot: Mapping[str, Any],
    *,
    tabelas: Optional[Mapping[str, pd.DataFrame]] = None,
    figuras: Optional[Mapping[str, Figure]] = None,
    arquivos_texto: Optional[Mapping[str, str]] = None,
    metadados: Optional[Mapping[str, Any]] = None,
    avisos: Optional[Sequence[str]] = None,
    preset_id: Optional[str] = None,
    fechar_figuras: bool = True,
) -> bytes:
    """Empacota tabelas `.csv`, figuras de alta resolução e `MANIFEST.json` em `.zip` em memória."""
    return empacotar_zip_em_memoria(
        cfg_plot,
        tabelas=tabelas,
        figuras=figuras,
        arquivos_texto=arquivos_texto,
        metadados=metadados,
        avisos=avisos,
        preset_id=preset_id,
        fechar_figuras=fechar_figuras,
    )


def _assinatura_cfg_plot(cfg_plot: Optional[Mapping[str, Any]]) -> str:
    """Gera hash determinístico de todas as preferências visuais/exportação em `cfg_plot`."""
    if not cfg_plot:
        return "vazio"
    ordenado = {str(k): cfg_plot[k] for k in sorted(cfg_plot.keys(), key=str)}
    payload = json.dumps(ordenado, sort_keys=True, ensure_ascii=False, default=repr)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def render_botao_exportacao_zip(
    estado: EstadoAddon,
    cfg_plot: Mapping[str, Any],
    construtor_zip: Callable[[], bytes],
    *,
    assinatura: str,
    nome_arquivo: str = "pacote_resultados.zip",
    label_gerar: str = "📦 Gerar Pacote Consolidado (.ZIP)",
    label_baixar: str = "📥 Baixar Pacote (.ZIP)",
    key_sufixo: str = "zip",
) -> None:
    """
    Gera e cacheia um pacote `.zip` sob demanda no `st.session_state` (apenas
    tipos primitivos) e exibe o `st.download_button`, invalidando quando `assinatura`,
    `nome_arquivo` ou `cfg_plot` mudam.
    """
    sig_cfg = _assinatura_cfg_plot(cfg_plot)
    assinatura_efetiva = hashlib.sha1(
        f"{assinatura}|{nome_arquivo}|{sig_cfg}".encode("utf-8")
    ).hexdigest()[:16]
    chave_cache = f"cache_{key_sufixo}"
    cache = estado.get(chave_cache)
    if cache and (
        not isinstance(cache, tuple)
        or len(cache) != 3
        or cache[0] != assinatura_efetiva
        or cache[2] != nome_arquivo
    ):
        estado.pop(chave_cache, None)
        cache = None

    st_mod = _obter_streamlit()
    label_gerar_efetivo = (
        _tr("zip_generate_button", st_mod)
        if label_gerar == _LABEL_GERAR_ZIP_PADRAO
        else label_gerar
    )
    label_baixar_efetivo = (
        _tr("zip_download_button", st_mod)
        if label_baixar == _LABEL_BAIXAR_ZIP_PADRAO
        else label_baixar
    )
    if st_mod.button(label_gerar_efetivo, key=estado.key("btn", key_sufixo), use_container_width=True):
        zip_bytes = executar_com_aviso_ui(
            construtor_zip,
            contexto=_tr("zip_generate_context", st_mod),
            fallback=None,
        )
        if zip_bytes is not None:
            cache = (assinatura_efetiva, zip_bytes, nome_arquivo)
            estado.set(chave_cache, cache)

    if cache:
        st_mod.download_button(
            label_baixar_efetivo,
            data=cache[1],
            file_name=cache[2],
            mime="application/zip",
            key=estado.key("dl", key_sufixo),
            use_container_width=True,
        )


# ==============================================================================
# 5. TRATAMENTO PADRONIZADO DE ERROS E LEITURA ISOLADA NA UI
# ==============================================================================
def executar_com_aviso_ui(
    fn: Callable[..., Any],
    *args: Any,
    contexto: str = "",
    fallback: Any = None,
    mostrar_detalhes: bool = False,
    **kwargs: Any,
) -> Any:
    """
    Executa `fn(*args, **kwargs)` exibindo aviso/erro amigável no Streamlit em
    caso de falha, sem derrubar a aba nem o restante da aplicação.
    """
    try:
        return fn(*args, **kwargs)
    except (ValueError, KeyError, ZeroDivisionError) as exc:
        prefixo = _tr("error_during_prefix", contexto=contexto) if contexto else ""
        msg_aviso(f"{prefixo}{exc}")
        return fallback
    except Exception as exc:  # noqa: BLE001
        st_mod = _obter_streamlit()
        prefixo = _tr("error_during_prefix", st_mod, contexto=contexto) if contexto else ""
        st_mod.error(f"{prefixo}{type(exc).__name__}: {exc}")
        if mostrar_detalhes:
            with st_mod.expander(_tr("technical_details_expander", st_mod), expanded=False):
                st_mod.code(traceback.format_exc(), language="python")
        return fallback


def ler_arquivos_flexiveis_ui(
    entrada: EntradaArquivos,
    *,
    contexto_erro: str = "arquivo tabular",
    mostrar_diagnostico: bool = True,
    **kwargs_leitor: Any,
) -> List[TabelaCarregada]:
    """
    Aplica `ler_tabela_flexivel` a cada arquivo enviado em `entrada.arquivos`,
    isolando erros por arquivo via `msg_erro_leitura` e exibindo diagnóstico do 1º válido.
    """
    tabelas: List[TabelaCarregada] = []
    diag_exibido = False
    for arq in entrada.arquivos:
        try:
            tab = ler_tabela_flexivel(
                arq.getvalue(),
                nome_arquivo=str(arq.name),
                opcoes=entrada.opcoes,
                **kwargs_leitor,
            )
            tabelas.append(tab)
            if mostrar_diagnostico and not diag_exibido and entrada.slot_diag is not None:
                exibir_diagnostico_leitura(entrada.slot_diag, tab.meta_leitura, str(arq.name))
                diag_exibido = True
        except Exception as exc:  # noqa: BLE001
            ctx_efetivo = (
                _tr("default_tabular_context")
                if contexto_erro == _CONTEXTO_ERRO_TABULAR_PADRAO
                else contexto_erro
            )
            msg_erro_leitura(str(arq.name), exc, contexto=ctx_efetivo)
    return tabelas
