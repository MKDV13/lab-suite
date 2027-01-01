# -*- coding: utf-8 -*-
"""
core/parsers.py
Motor universal e blindado de leitura de arquivos científicos de laboratório:
  - Detecção segura de codificação (UTF-8, UTF-8-BOM, UTF-16 LE/BE, CP1252/Latin-1 preservando µ, Ω, °)
  - Resolução rigorosa da colisão entre vírgula decimal vs. vírgula delimitadora em múltiplas linhas
  - Conversão float elemento-a-elemento imune a corrupção de pontos decimais e notação científica (1,23E-05 / 1.23E-05)
  - Suporte nativo a Keithley (I×V com separação de varredura Ida/Volta e I×t), Solartron (ZPlot .z / SMaRT CSV)
    e Cary WinUV UV-Vis (arquivos simples, matriz compartilhada e CSV multi-amostra pareado do Cary 100)
  - Painel retrátil reutilizável para inspeção bruta e override manual em qualquer Add-on
"""

import csv
import io
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, MutableMapping, Optional, Tuple

import numpy as np
import pandas as pd

from core.upload_store import (
    obter_indice_opcao_sessao,
    obter_numero_sessao,
    salvar_param_sessao,
)
from core.i18n import DEFAULT_LOCALE, t as _i18n_t

st: Any = None


def _obter_streamlit() -> Any:
    """Importa `streamlit` sob demanda, preservando hooks de teste atribuídos em `parsers.st`."""
    if st is not None:
        return st
    import streamlit as _st  # noqa: PLC0415

    return _st


def _idioma_ui(st_mod: Any) -> str:
    estado = getattr(st_mod, "session_state", None)
    obter = getattr(estado, "get", None)
    idioma = obter("idioma", DEFAULT_LOCALE) if callable(obter) else DEFAULT_LOCALE
    return idioma if isinstance(idioma, str) else DEFAULT_LOCALE


def _tr(chave_tr: str, **kwargs: Any) -> str:
    st_mod = _obter_streamlit()
    return _i18n_t(chave_tr, lang=_idioma_ui(st_mod), **kwargs)


# ==============================================================================
# ESTRUTURAS DE CONFIGURAÇÃO E METADADOS DE LEITURA
# ==============================================================================
@dataclass
class OpcoesParser:
    sep: str = "auto"        # "auto", ",", ";", "\t", r"\s+"
    decimal: str = "auto"    # "auto", ".", ","
    encoding: str = "auto"   # "auto", "utf-8", "cp1252", "latin-1", "utf-16"
    skip_extra: int = 0      # Linhas adicionais a ignorar no topo

    def to_cache_tuple(self) -> Tuple[str, str, str, int]:
        return (self.sep, self.decimal, self.encoding, int(self.skip_extra))


@dataclass
class ResultadoLeituraTabela:
    df: pd.DataFrame
    encoding_usado: str = "utf-8"
    sep_usado: str = ","
    decimal_usado: str = "."
    linha_inicio_dados: int = 0
    tem_cabecalho: bool = True
    linhas_brutas_topo: List[str] = field(default_factory=list)


# ==============================================================================
# EXPRESSÕES REGULARES PRÉ-COMPILADAS PARA NÚMEROS CIENTÍFICOS
# ==============================================================================
_RE_NUM_DOT = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?$")
_RE_NUM_COMMA = re.compile(r"^[+-]?(?:\d+(?:,\d+)?|,\d+)(?:[eEdD][+-]?\d+)?$")
_RE_THOUSAND_BR = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})+,\d+(?:[eEdD][+-]?\d+)?$")
_RE_THOUSAND_US = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+\.\d+(?:[eEdD][+-]?\d+)?$")
_RE_INT_SCI = re.compile(r"^[+-]?\d+(?:[eEdD][+-]?\d+)?$")

_TOKENS_OVERFLOW = {"oflo", "+oflo", "-oflo", "ovld", "overload", "overflow"}
_TOKENS_NAO_FINITOS_EXPLICITOS = _TOKENS_OVERFLOW | {
    "nan",
    "+nan",
    "-nan",
    "inf",
    "+inf",
    "-inf",
    "infinity",
    "+infinity",
    "-infinity",
}
_TOKENS_NULOS = {"", "null", "none", "na", "n/a", "---", "--", "-"} | _TOKENS_NAO_FINITOS_EXPLICITOS


def _eh_token_nao_finito_valor(val: Any) -> bool:
    """Identifica tokens explícitos de valor não finito (NaN, inf, OFLO, OVLD), ignorando padding NaN de linhas curtas."""
    if val is None or isinstance(val, (bool, np.bool_)):
        return False
    if isinstance(val, (float, np.floating)):
        return math.isinf(float(val))
    s = str(val).strip().strip('"').strip("'")
    s = s.replace("\ufeff", "").replace("\xa0", "").replace("\u200b", "").replace("−", "-").strip().lower()
    return s in _TOKENS_NAO_FINITOS_EXPLICITOS


def eh_token_overflow(val: Any) -> bool:
    """Identifica marcadores explícitos de sobrecarga/overflow (ex.: OFLO, OVLD)."""
    if val is None or isinstance(val, (bool, np.bool_)):
        return False
    s = str(val).strip().strip('"').strip("'")
    s = s.replace("\ufeff", "").replace("\xa0", "").replace("\u200b", "").replace("−", "-").strip().lower()
    return s in _TOKENS_OVERFLOW


_eh_token_overflow = eh_token_overflow


def normalizar_zeros_assinados(arr: np.ndarray) -> np.ndarray:
    """Normaliza `-0.0` para `+0.0` sem alterar outros valores ou NaNs."""
    out = np.asarray(arr, dtype=float).copy()
    mask_zero = out == 0.0
    if np.any(mask_zero):
        out[mask_zero] = 0.0
    return out


_normalizar_zeros_assinados = normalizar_zeros_assinados


# ==============================================================================
# 1. DECODIFICAÇÃO SEGURA DE BYTES (UTF-8 / UTF-16 / CP1252 / LATIN-1)
# ==============================================================================
def decodificar_bytes_seguro(conteudo_bytes: bytes, encoding_forcado: str = "auto") -> Tuple[str, str]:
    if not conteudo_bytes:
        return "", "utf-8"

    if encoding_forcado and encoding_forcado != "auto":
        try:
            texto = conteudo_bytes.decode(encoding_forcado, errors="replace")
        except LookupError as exc:
            raise ValueError(f"Codificação '{encoding_forcado}' desconhecida ou inválida.") from exc
        return texto.replace("\r\n", "\n").replace("\r", "\n"), encoding_forcado

    if conteudo_bytes.startswith(b"\xff\xfe") or conteudo_bytes.startswith(b"\xfe\xff"):
        texto = conteudo_bytes.decode("utf-16", errors="replace")
        return texto.replace("\r\n", "\n").replace("\r", "\n"), "utf-16"

    if conteudo_bytes.startswith(b"\xef\xbb\xbf"):
        texto = conteudo_bytes.decode("utf-8-sig", errors="replace")
        return texto.replace("\r\n", "\n").replace("\r", "\n"), "utf-8-sig"

    amostra = conteudo_bytes[: min(2048, len(conteudo_bytes))]
    taxa_nulos = amostra.count(b"\x00") / max(1, len(amostra))
    if taxa_nulos > 0.20:
        enc_cand = "utf-16-le" if amostra[1::2].count(b"\x00") >= amostra[0::2].count(b"\x00") else "utf-16-be"
        try:
            texto = conteudo_bytes.decode(enc_cand)
            return texto.replace("\r\n", "\n").replace("\r", "\n"), enc_cand
        except UnicodeDecodeError:
            pass

    try:
        texto = conteudo_bytes.decode("utf-8")
        return texto.replace("\r\n", "\n").replace("\r", "\n"), "utf-8"
    except UnicodeDecodeError:
        pass

    try:
        texto = conteudo_bytes.decode("cp1252")
        return texto.replace("\r\n", "\n").replace("\r", "\n"), "cp1252"
    except UnicodeDecodeError:
        texto = conteudo_bytes.decode("latin-1", errors="replace")
        return texto.replace("\r\n", "\n").replace("\r", "\n"), "latin-1"


# ==============================================================================
# 2. CONVERSÃO SEGURA DE FLOAT (ELEMENTO A ELEMENTO COM CACHE VETORIAL)
# ==============================================================================
def _float_finito(texto: str) -> float:
    try:
        v = float(texto)
    except ValueError:
        return np.nan
    return v if math.isfinite(v) else np.nan


def converter_token_float(val: Any, decimal: str = "auto") -> float:
    if val is None or isinstance(val, (bool, np.bool_)):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        fval = float(val)
        return fval if math.isfinite(fval) else np.nan

    s = str(val).strip().strip('"').strip("'")
    if not s:
        return np.nan

    s = s.replace("\ufeff", "").replace("\xa0", "").replace("\u200b", "").replace("−", "-").strip()
    if s.lower() in _TOKENS_NULOS:
        return np.nan

    if ("d" in s or "D" in s) and re.search(r"\d[dD][+-]?\d+$", s):
        s = re.sub(r"([0-9])[dD]([+-]?\d+)$", r"\1e\2", s)

    if decimal == ".":
        if "," not in s:
            return _float_finito(s)
        if _RE_THOUSAND_US.match(s):
            return _float_finito(s.replace(",", ""))
        if "." not in s and _RE_NUM_COMMA.match(s):
            return _float_finito(s.replace(",", "."))
        return np.nan

    if decimal == ",":
        if _RE_THOUSAND_BR.match(s):
            return _float_finito(s.replace(".", "").replace(",", "."))
        if "." not in s:
            return _float_finito(s.replace(",", "."))
        if "," not in s and _RE_NUM_DOT.match(s):
            return _float_finito(s)
        return np.nan

    tem_virg = "," in s
    tem_ponto = "." in s

    if not tem_virg:
        return _float_finito(s)

    if tem_virg and not tem_ponto:
        if s.count(",") > 1 and re.match(r"^[+-]?\d{1,3}(?:,\d{3})+$", s):
            return _float_finito(s.replace(",", ""))
        return _float_finito(s.replace(",", "."))

    base_mantissa = re.split(r"[eE]", s)[0]
    ult_virg = base_mantissa.rfind(",")
    ult_ponto = base_mantissa.rfind(".")

    if ult_virg > ult_ponto:
        if _RE_THOUSAND_BR.match(s):
            return _float_finito(s.replace(".", "").replace(",", "."))
    else:
        if _RE_THOUSAND_US.match(s):
            return _float_finito(s.replace(",", ""))

    return np.nan


def converter_serie_float(serie: pd.Series, decimal: str = "auto") -> pd.Series:
    if pd.api.types.is_bool_dtype(serie):
        return pd.Series(np.nan, index=serie.index, name=serie.name, dtype=float)

    if pd.api.types.is_numeric_dtype(serie):
        out = pd.to_numeric(serie, errors="coerce").astype(float)
        return out.where(np.isfinite(out), np.nan)

    cache: Dict[Tuple[type, Any], float] = {}
    vals: List[float] = []
    for v in serie:
        if v is None or v is pd.NA or isinstance(v, (bool, np.bool_)):
            vals.append(np.nan)
            continue
        try:
            chave = (type(v), v)
            conv = cache.get(chave)
            if conv is None:
                conv = converter_token_float(v, decimal=decimal)
                cache[chave] = conv
            vals.append(conv)
        except TypeError:
            vals.append(converter_token_float(v, decimal=decimal))
    return pd.Series(vals, index=serie.index, name=serie.name, dtype=float)


# ==============================================================================
# 3. DETECTOR DE DIALETO CIENTÍFICO (SEPARADOR VS. DECIMAL EM 15+ LINHAS)
# ==============================================================================
def split_linha_candidato(linha: str, sep: str) -> List[str]:
    if sep == r"\s+":
        return [t.strip() for t in re.split(r"\s+", linha.strip()) if t.strip() != ""]
    try:
        leitor = csv.reader([linha], delimiter=sep, quotechar='"', skipinitialspace=True)
        tokens = next(leitor)
        return [t.strip() for t in tokens]
    except Exception:
        return [t.strip() for t in linha.split(sep)]


_split_linha_candidato = split_linha_candidato


def fundir_unidades_cabecalho(tokens_hdr: List[str], n_cols_dados: int) -> Optional[List[str]]:
    """
    Quando um cabeçalho separado por espaços contém tokens de unidade isolados como
    '(s)', '(A)', '(V)', '(µA)', junta-os ao nome anterior para manter o mesmo número de colunas dos dados.
    """
    if len(tokens_hdr) <= n_cols_dados or n_cols_dados <= 0:
        return None

    merged: List[str] = []
    for tok in tokens_hdr:
        t_clean = tok.strip()
        es_unidade = bool(re.match(r"^[\(\[][^\]\)]{1,12}[\)\]]$", t_clean))
        if es_unidade and merged:
            merged[-1] = f"{merged[-1]} {t_clean}".strip()
        else:
            merged.append(t_clean)

    if len(merged) == n_cols_dados:
        return merged
    return None


_fundir_unidades_cabecalho = fundir_unidades_cabecalho


_RE_TIME_STAMP = re.compile(r"^\d{1,4}:\d{2}(?::\d{2}(?:[.,]\d+)?)?$")
_RE_DATE_STAMP = re.compile(r"^\d{1,4}[/-]\d{1,2}[/-]\d{1,4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$")


def _eh_token_nao_finito_explicito(t: str) -> bool:
    return t.strip().strip('"').strip("'").replace("−", "-").lower() in _TOKENS_NAO_FINITOS_EXPLICITOS


def _eh_token_neutro(t: str) -> bool:
    return (not t) or (t.lower() in _TOKENS_NULOS) or bool(_RE_TIME_STAMP.match(t)) or bool(_RE_DATE_STAMP.match(t))


def _token_eh_compativel(tok: str, dec: str) -> Tuple[bool, bool]:
    t = tok.strip().strip('"').strip("'").replace("−", "-")
    if _eh_token_neutro(t):
        return True, False
    if _RE_INT_SCI.match(t):
        return True, False
    if dec == ".":
        if _RE_NUM_DOT.match(t) or _RE_THOUSAND_US.match(t):
            return True, ("." in t)
        return False, False
    else:
        if _RE_NUM_COMMA.match(t) or _RE_THOUSAND_BR.match(t):
            return True, ("," in t)
        return False, False


def _eh_linha_dado_parcial_vazia(linha: str, sep: str, dec: str) -> bool:
    """Identifica linha com número na 1ª coluna e campos vazios/nulos (ex.: `1000,,`), evitando elegê-la como cabeçalho."""
    stripped = linha.strip()
    if not stripped or stripped.startswith(("#", "!", "//")):
        return False
    tokens = _split_linha_candidato(stripped, sep)
    tokens_uteis = tokens[:-1] if (len(tokens) > 3 and tokens[-1] == "") else tokens
    if len(tokens_uteis) < 2:
        return False

    t0 = tokens_uteis[0].strip().strip('"').strip("'").replace("−", "-")
    if _eh_token_neutro(t0):
        return False

    n_num = 0
    n_vazios = 0
    for tok in tokens_uteis:
        ok, _ = _token_eh_compativel(tok, dec)
        if not ok:
            return False
        t_clean = tok.strip().strip('"').strip("'").replace("−", "-")
        if _eh_token_neutro(t_clean):
            n_vazios += 1
        else:
            n_num += 1
    return n_num >= 1 and n_vazios >= 1


def _avaliar_linha_numerica(linha: str, sep: str, dec: str) -> Tuple[bool, int, int, int]:
    stripped = linha.strip()
    if not stripped or stripped.startswith(("#", "!", "//")):
        return False, 0, 0, 0

    tokens = _split_linha_candidato(stripped, sep)
    tokens_uteis = tokens[:-1] if (len(tokens) > 3 and tokens[-1] == "") else tokens
    n_cols = len(tokens_uteis)
    if n_cols < 2:
        return False, n_cols, 0, 0

    n_num = 0
    n_explicit_nf = 0
    n_evid_dec = 0
    for tok in tokens_uteis:
        ok, evid = _token_eh_compativel(tok, dec)
        if not ok:
            return False, n_cols, 0, 0
        t_clean = tok.strip().strip('"').strip("'").replace("−", "-")
        if not _eh_token_neutro(t_clean):
            n_num += 1
        elif _eh_token_nao_finito_explicito(t_clean):
            n_explicit_nf += 1
        if evid:
            n_evid_dec += 1

    if n_num < 2 and not (n_num >= 1 and n_explicit_nf >= 1):
        return False, n_cols, n_num, n_evid_dec

    return True, n_cols, n_num, n_evid_dec


def detectar_bloco_e_dialeto(
    linhas: List[str],
    sep_override: str = "auto",
    dec_override: str = "auto",
) -> Tuple[str, str, int, bool, Optional[int]]:
    n_total = len(linhas)
    if n_total == 0:
        return ",", ".", 0, False, None

    marcador_idx = None
    for idx, line in enumerate(linhas):
        l_low = line.strip().lower()
        if l_low in ("[data]", "[dados]", "data:") or l_low.startswith("end comments"):
            marcador_idx = idx + 1
            break

    seps_cand = [sep_override] if sep_override != "auto" else ["\t", ";", ",", r"\s+"]
    decs_cand = [dec_override] if dec_override != "auto" else [".", ","]
    pares_cand = [(s, d) for s in seps_cand for d in decs_cand]

    melhor_score = -1e9
    melhor_cfg = (",", ".", marcador_idx or 0, True, None)

    inicio_busca = marcador_idx if marcador_idx is not None else 0

    for sep_c, dec_c in pares_cand:
        first_num_idx = None
        for i in range(inicio_busca, min(n_total, inicio_busca + 250)):
            ok1, c1, _, _ = _avaliar_linha_numerica(linhas[i], sep_c, dec_c)
            if not ok1:
                continue
            confirmacoes = 1
            j = i + 1
            vistas = 0
            while j < n_total and vistas < 5:
                if linhas[j].strip():
                    vistas += 1
                    ok_j, c_j, _, _ = _avaliar_linha_numerica(linhas[j], sep_c, dec_c)
                    if ok_j and abs(c_j - c1) <= 1:
                        confirmacoes += 1
                j += 1
            if confirmacoes >= min(3, 1 + vistas):
                first_num_idx = i
                break

        if first_num_idx is None:
            continue

        amostra_cols = []
        linhas_validas = 0
        linhas_testadas = 0
        total_nums = 0
        total_evid_dec = 0
        fim_bloco_idx = None

        for k in range(first_num_idx, n_total):
            s_line = linhas[k].strip()
            if not s_line:
                continue
            ok_k, ck, nk, evk = _avaliar_linha_numerica(s_line, sep_c, dec_c)
            if linhas_testadas < 25:
                linhas_testadas += 1
                if ok_k:
                    linhas_validas += 1
                    amostra_cols.append(ck)
                    total_nums += nk
                    total_evid_dec += evk
            if not ok_k and linhas_validas >= 3:
                proximas_ok = False
                vistas_adiante = 0
                m = k + 1
                while m < n_total and vistas_adiante < 10:
                    if linhas[m].strip():
                        vistas_adiante += 1
                        ok_m, _, _, _ = _avaliar_linha_numerica(linhas[m], sep_c, dec_c)
                        if ok_m:
                            proximas_ok = True
                            break
                    m += 1
                if not proximas_ok:
                    fim_bloco_idx = k
                    break

        if linhas_validas == 0:
            continue

        taxa_validade = linhas_validas / max(1, linhas_testadas)
        col_modal = int(pd.Series(amostra_cols).mode().iloc[0])
        consistencia_cols = sum(1 for c in amostra_cols if c == col_modal) / len(amostra_cols)

        score = (
            taxa_validade * 100.0
            + consistencia_cols * 40.0
            + min(col_modal, 8) * 4.0
            + total_evid_dec * 2.5
        )
        if sep_c in ("\t", ";", ","):
            score += 1.5
        if total_evid_dec == 0 and dec_c == ".":
            score += 0.2

        tem_header = False
        header_idx = first_num_idx
        for h in range(first_num_idx - 1, max(-1, inicio_busca - 1), -1):
            if linhas[h].strip():
                ok_h, _, _, _ = _avaliar_linha_numerica(linhas[h], sep_c, dec_c)
                if ok_h:
                    break
                if _eh_linha_dado_parcial_vazia(linhas[h], sep_c, dec_c):
                    continue
                for sep_h in (sep_c, ",", ";", "\t", r"\s+"):
                    toks_h = _split_linha_candidato(linhas[h], sep_h)
                    if toks_h and toks_h[-1] == "":
                        toks_h = toks_h[:-1]
                    toks_h_adj = _fundir_unidades_cabecalho(toks_h, col_modal) or toks_h
                    if len(toks_h_adj) >= 2 and (sep_h == sep_c or abs(len(toks_h_adj) - col_modal) <= 2):
                        tem_header = True
                        header_idx = h
                        break
                break

        if score > melhor_score:
            melhor_score = score
            melhor_cfg = (sep_c, dec_c, header_idx, tem_header, fim_bloco_idx)

    return melhor_cfg


# ==============================================================================
# 4. LEITOR GERAL DE TABELA CIENTÍFICA
# ==============================================================================
def ler_arquivo_cientifico(
    conteudo_bytes: bytes,
    opcoes: Optional[OpcoesParser] = None,
) -> ResultadoLeituraTabela:
    opts = opcoes or OpcoesParser()
    texto, enc_usado = decodificar_bytes_seguro(conteudo_bytes, opts.encoding)
    linhas = texto.splitlines()

    if opts.skip_extra > 0:
        linhas_proc = linhas[opts.skip_extra:]
    else:
        linhas_proc = linhas

    if not linhas_proc:
        return ResultadoLeituraTabela(df=pd.DataFrame(), encoding_usado=enc_usado)

    sep_det, dec_det, start_idx, tem_header, fim_idx = detectar_bloco_e_dialeto(
        linhas_proc,
        sep_override=opts.sep,
        dec_override=opts.decimal,
    )

    fatia_linhas = [l for l in (linhas_proc[start_idx:fim_idx] if fim_idx is not None else linhas_proc[start_idx:]) if l.strip()]

    if not fatia_linhas:
        return ResultadoLeituraTabela(
            df=pd.DataFrame(),
            encoding_usado=enc_usado,
            sep_usado=sep_det,
            decimal_usado=dec_det,
            linha_inicio_dados=start_idx + opts.skip_extra,
            tem_cabecalho=False,
            linhas_brutas_topo=linhas[:15],
        )

    nomes_header_normalizado: Optional[List[str]] = None
    if tem_header and len(fatia_linhas) >= 2:
        linha_hdr = fatia_linhas[0]
        toks_dados_1 = _split_linha_candidato(fatia_linhas[1], sep_det)
        if toks_dados_1 and toks_dados_1[-1] == "":
            toks_dados_1 = toks_dados_1[:-1]
        n_dados_uteis = len(toks_dados_1)

        toks_hdr_mesmo_sep = _split_linha_candidato(linha_hdr, sep_det)
        if toks_hdr_mesmo_sep and toks_hdr_mesmo_sep[-1] == "":
            toks_hdr_mesmo_sep = toks_hdr_mesmo_sep[:-1]

        fundido = _fundir_unidades_cabecalho(toks_hdr_mesmo_sep, n_dados_uteis)
        if fundido is not None:
            nomes_header_normalizado = fundido
        elif len(toks_hdr_mesmo_sep) < 2 or abs(len(toks_hdr_mesmo_sep) - n_dados_uteis) >= 2:
            for sh in (",", ";", "\t", r"\s+"):
                if sh == sep_det:
                    continue
                th = _split_linha_candidato(linha_hdr, sh)
                if th and th[-1] == "":
                    th = th[:-1]
                th_adj = _fundir_unidades_cabecalho(th, n_dados_uteis) or th
                if len(th_adj) >= 2 and abs(len(th_adj) - n_dados_uteis) <= 2:
                    nomes_header_normalizado = th_adj
                    break

    try:
        if nomes_header_normalizado is not None:
            bloco_dados_sem_hdr = "\n".join(fatia_linhas[1:])
            df_raw = pd.read_csv(
                io.StringIO(bloco_dados_sem_hdr),
                sep=sep_det,
                header=None,
                dtype=str,
                engine="python",
                on_bad_lines="skip",
                keep_default_na=False,
            )
            cols_atrib = []
            for idx_c in range(df_raw.shape[1]):
                if idx_c < len(nomes_header_normalizado) and nomes_header_normalizado[idx_c].strip():
                    cols_atrib.append(nomes_header_normalizado[idx_c].strip())
                else:
                    cols_atrib.append(f"Col_{idx_c + 1}")
            df_raw.columns = cols_atrib
        else:
            bloco_util = "\n".join(fatia_linhas)
            df_raw = pd.read_csv(
                io.StringIO(bloco_util),
                sep=sep_det,
                header=0 if tem_header else None,
                index_col=False,
                dtype=str,
                engine="python",
                on_bad_lines="skip",
                keep_default_na=False,
            )
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return ResultadoLeituraTabela(
            df=pd.DataFrame(),
            encoding_usado=enc_usado,
            sep_usado=sep_det,
            decimal_usado=dec_det,
            linha_inicio_dados=start_idx + opts.skip_extra,
            tem_cabecalho=False,
            linhas_brutas_topo=linhas[:15],
        )

    novas_cols = []
    vistos: Dict[str, int] = {}
    for idx_c, c in enumerate(df_raw.columns):
        nome = str(c).strip().strip('"').strip("'") if tem_header else f"Col_{idx_c + 1}"
        if not nome or nome.lower().startswith("unnamed"):
            nome = f"Col_{idx_c + 1}"
        if nome in vistos:
            vistos[nome] += 1
            nome = f"{nome}_{vistos[nome]}"
        else:
            vistos[nome] = 1
        novas_cols.append(nome)
    df_raw.columns = novas_cols

    cols_manter = [c for c in df_raw.columns if (df_raw[c].astype(str).str.strip() != "").any()]
    df_raw = df_raw[cols_manter]

    return ResultadoLeituraTabela(
        df=df_raw,
        encoding_usado=enc_usado,
        sep_usado=sep_det,
        decimal_usado=dec_det,
        linha_inicio_dados=start_idx + opts.skip_extra,
        tem_cabecalho=tem_header,
        linhas_brutas_topo=linhas[:15],
    )


# ==============================================================================
# 5. EXTRATORES ESPECIALIZADOS POR EQUIPAMENTO
# ==============================================================================
def extrair_keithley_iv(
    conteudo_bytes: bytes,
    opcoes: Optional[OpcoesParser] = None,
) -> Tuple[pd.DataFrame, ResultadoLeituraTabela]:
    res = ler_arquivo_cientifico(conteudo_bytes, opcoes)
    df = res.df
    if df.empty:
        raise ValueError("Arquivo vazio ou sem tabela numérica reconhecível.")

    dec = res.decimal_usado
    cols_lower = {c.lower(): c for c in df.columns}
    col_v, col_i, col_t = None, None, None

    for k, orig in cols_lower.items():
        if any(w in k for w in ["source", "volt", "tens", "potencial", "v (v)"]) or k == "v":
            col_v = orig
            break
    for k, orig in cols_lower.items():
        if any(w in k for w in ["volt", "tens", "v ("]) or k == "v":
            continue
        if any(w in k for w in ["measure", "curr", "corr", "i (a)", "i (ua)", "i (µa)"]) or k == "i":
            col_i = orig
            break
    for k, orig in cols_lower.items():
        if any(w in k for w in ["time", "tempo", "sec", "min", "stamp"]):
            col_t = orig
            break

    cols = list(df.columns)
    if col_v is None or col_i is None:
        if len(cols) >= 3:
            col_t = col_t or cols[0]
            col_v = col_v or cols[1]
            col_i = col_i or cols[2]
        elif len(cols) == 2:
            col_v = col_v or cols[0]
            col_i = col_i or cols[1]
        else:
            raise ValueError("Não foi possível identificar as colunas de Tensão e Corrente.")

    out = pd.DataFrame()
    out["Order"] = np.arange(len(df), dtype=int)
    if col_t and col_t in df.columns:
        out["Time"] = converter_serie_float(df[col_t], decimal=dec)
    else:
        out["Time"] = np.arange(len(df), dtype=float)

    s_v_raw = converter_serie_float(df[col_v], decimal=dec)
    s_i_raw = converter_serie_float(df[col_i], decimal=dec)
    v_finito = np.isfinite(s_v_raw.to_numpy(dtype=float))
    i_finito = np.isfinite(s_i_raw.to_numpy(dtype=float))
    nf_v = np.asarray([_eh_token_nao_finito_valor(val) for val in df[col_v]], dtype=bool)
    nf_i = np.asarray([_eh_token_nao_finito_valor(val) for val in df[col_i]], dtype=bool)
    mask_validos = v_finito & i_finito
    mask_linha_dado = v_finito | i_finito | nf_v | nf_i
    n_nao_finitos_descartados = int(np.sum(mask_linha_dado & (~mask_validos)))
    mask_oflo_i = np.asarray([_eh_token_overflow(val) for val in df[col_i]], dtype=bool)
    n_oflo_corrente = int(np.sum(mask_oflo_i))
    tensoes_oflo = [float(val) for val in s_v_raw.to_numpy(dtype=float)[v_finito & (~i_finito)][:20]]

    out["Voltage"] = _normalizar_zeros_assinados(s_v_raw.to_numpy(dtype=float))
    out["Current"] = _normalizar_zeros_assinados(s_i_raw.to_numpy(dtype=float))
    out = out.loc[mask_validos].reset_index(drop=True)
    out["Voltage"] = _normalizar_zeros_assinados(out["Voltage"].to_numpy(dtype=float))
    out["Current"] = _normalizar_zeros_assinados(out["Current"].to_numpy(dtype=float))

    if len(out) < 2:
        raise ValueError("Menos de 2 pares válidos (Tensão, Corrente) encontrados após limpeza.")

    v_arr = out["Voltage"].values
    dv = np.diff(v_arr, prepend=v_arr[0])
    if len(dv) > 1 and dv[0] == 0:
        dv[0] = dv[1]

    dirs = np.where(dv > 1e-12, 1, np.where(dv < -1e-12, -1, 0))
    primeiro_nao_nulo = next((int(d) for d in dirs if d != 0), 1)
    ultimo_sinal = primeiro_nao_nulo
    for idx_d in range(len(dirs)):
        if dirs[idx_d] == 0:
            dirs[idx_d] = ultimo_sinal
        else:
            ultimo_sinal = int(dirs[idx_d])

    out["Sweep_Sign"] = dirs
    out["Sweep_Branch"] = np.where(dirs >= 0, "Ida (ΔV > 0)", "Volta (ΔV < 0)")
    tem_ida = bool(np.any(dirs > 0))
    tem_volta = bool(np.any(dirs < 0))
    out.attrs["tem_histerese"] = tem_ida and tem_volta
    out.attrs["n_nao_finitos_descartados"] = n_nao_finitos_descartados
    out.attrs["n_oflo_corrente"] = n_oflo_corrente
    out.attrs["tensoes_oflo"] = tensoes_oflo

    return out, res


def extrair_keithley_it(
    conteudo_bytes: bytes,
    opcoes: Optional[OpcoesParser] = None,
) -> Tuple[pd.DataFrame, ResultadoLeituraTabela, dict]:
    res = ler_arquivo_cientifico(conteudo_bytes, opcoes)
    df = res.df
    if df.empty:
        raise ValueError("Arquivo I×t vazio ou ilegível.")

    dec = res.decimal_usado
    cols_lower = {c.lower(): c for c in df.columns}
    col_t, col_i = None, None

    for k, orig in cols_lower.items():
        if any(w in k for w in ["time", "tempo", "sec", "min", "stamp"]) or k == "t":
            col_t = orig
            break
    for k, orig in cols_lower.items():
        if any(w in k for w in ["volt", "tens", "v ("]) or k == "v":
            continue
        if any(w in k for w in ["current", "curr", "corrente", "corr", "i (", "amp"]) or k == "i":
            col_i = orig
            break

    cols = list(df.columns)
    if col_t is None:
        col_t = cols[0]
    if col_i is None:
        candidatas_sem_v = [c for c in cols if c != col_t and not any(w in c.lower() for w in ["volt", "tens", "v ("])]
        if candidatas_sem_v:
            col_i = candidatas_sem_v[0]
        else:
            col_i = cols[1] if len(cols) >= 2 else cols[0]

    s_t_raw = converter_serie_float(df[col_t], decimal=dec)
    s_i_raw = converter_serie_float(df[col_i], decimal=dec)
    t_arr_raw = s_t_raw.to_numpy(dtype=float)
    i_arr_raw = s_i_raw.to_numpy(dtype=float)
    t_fin = np.isfinite(t_arr_raw)
    i_fin = np.isfinite(i_arr_raw)
    nf_t = np.asarray([_eh_token_nao_finito_valor(val) for val in df[col_t]], dtype=bool)
    nf_i = np.asarray([_eh_token_nao_finito_valor(val) for val in df[col_i]], dtype=bool)
    mask_validos = t_fin & i_fin
    mask_linha_dado = t_fin | i_fin | nf_t | nf_i

    t_validos_brutos = _normalizar_zeros_assinados(t_arr_raw[t_fin])
    t0_bruto = float(t_validos_brutos[0]) if len(t_validos_brutos) > 0 else float("nan")
    mask_oflo = np.asarray([_eh_token_overflow(val) for val in df[col_i]], dtype=bool)
    n_oflo_descartados = int(np.sum(mask_oflo & t_fin))
    n_nao_finitos_descartados = int(np.sum(mask_linha_dado & (~mask_validos)))
    t_nao_finitos = [
        float(val)
        for val in _normalizar_zeros_assinados(t_arr_raw[t_fin & (~i_fin)])[:50]
    ]
    n_oflo_iniciais = 0
    for idx_r in range(len(df)):
        if mask_validos[idx_r]:
            break
        if t_fin[idx_r] and not i_fin[idx_r]:
            n_oflo_iniciais += 1

    out = pd.DataFrame()
    out["Time_raw"] = _normalizar_zeros_assinados(t_arr_raw[mask_validos])
    out["Current_raw"] = _normalizar_zeros_assinados(i_arr_raw[mask_validos])
    out = out.reset_index(drop=True)

    if out.empty:
        raise ValueError("Nenhum ponto numérico válido encontrado nas colunas de Tempo e Corrente.")

    header_i_low = col_i.lower()
    med_abs = float(np.nanmedian(np.abs(out["Current_raw"].values)))
    if re.search(r"(?<![A-Za-z])(?:[u\u00b5\u03bc]a|micro(?:a|amp(?:ere|eres|s)?)?)(?![A-Za-z])", header_i_low):
        unid_sugerida = "µA"
    elif re.search(r"(?<![A-Za-z])(?:na|nano(?:a|amp(?:ere|eres|s)?)?)(?![A-Za-z])", header_i_low):
        unid_sugerida = "nA"
    elif re.search(r"(?<![A-Za-z])(?:ma|mill?i(?:a|amp(?:ere|eres|s)?)?)(?![A-Za-z])", header_i_low):
        unid_sugerida = "mA"
    elif med_abs > 0.1:
        unid_sugerida = "µA (verificar se o arquivo já veio convertido)"
    else:
        unid_sugerida = "A"

    info_escala = {
        "col_t": col_t,
        "col_i": col_i,
        "mediana_abs_bruta": med_abs,
        "unidade_sugerida": unid_sugerida,
        "t0_bruto": t0_bruto,
        "n_oflo_descartados": n_oflo_descartados,
        "n_nao_finitos_descartados": n_nao_finitos_descartados,
        "n_oflo_iniciais": n_oflo_iniciais,
        "t_nao_finitos": t_nao_finitos,
    }
    out.attrs["t0_bruto"] = t0_bruto
    out.attrs["n_oflo_descartados"] = n_oflo_descartados
    out.attrs["n_nao_finitos_descartados"] = n_nao_finitos_descartados
    out.attrs["n_oflo_iniciais"] = n_oflo_iniciais
    out.attrs["t_nao_finitos"] = t_nao_finitos
    return out, res, info_escala


def _escala_freq_solartron(nome_col: str) -> float:
    s = str(nome_col or "")
    if re.search(r"(?<![A-Za-z])ghz(?![A-Za-z])", s, re.IGNORECASE):
        return 1e9
    if re.search(r"(?<![A-Za-z])MHz(?![A-Za-z])", s):
        return 1e6
    if re.search(r"(?<![A-Za-z])khz(?![A-Za-z])", s, re.IGNORECASE):
        return 1e3
    if re.search(r"(?<![A-Za-z])mHz(?![A-Za-z])", s):
        return 1e-3
    return 1.0


def _escala_z_solartron(nome_col: str) -> float:
    s = str(nome_col or "")
    if re.search(r"(?<![A-Za-z])[tT](?:[Oo][Hh][Mm]s?|[ΩΩω\u2126])(?![A-Za-z])", s, re.IGNORECASE):
        return 1e12
    if re.search(r"(?<![A-Za-z])[gG](?:[Oo][Hh][Mm]s?|[ΩΩω\u2126])(?![A-Za-z])", s, re.IGNORECASE):
        return 1e9
    if re.search(r"(?<![A-Za-z])M(?:[Oo][Hh][Mm]s?|[ΩΩω\u2126])(?![A-Za-z])", s):
        return 1e6
    if re.search(r"(?<![A-Za-z])m(?:[Oo][Hh][Mm]s?|[ΩΩω\u2126])(?![A-Za-z])", s):
        return 1e-3
    if re.search(r"(?<![A-Za-z])[kK](?:[Oo][Hh][Mm]s?|[ΩΩω\u2126])(?![A-Za-z])", s):
        return 1e3
    return 1.0


def extrair_solartron_eis(
    conteudo_bytes: bytes,
    inverter_sinal_zim: Optional[bool] = None,
    opcoes: Optional[OpcoesParser] = None,
) -> Tuple[pd.DataFrame, ResultadoLeituraTabela]:
    res = ler_arquivo_cientifico(conteudo_bytes, opcoes)
    df = res.df
    if df.empty:
        raise ValueError("Arquivo Solartron vazio ou não reconhecido.")

    dec = res.decimal_usado
    df_num = pd.DataFrame({c: converter_serie_float(df[c], decimal=dec) for c in df.columns})

    cols_lower = {c.lower(): c for c in df.columns}
    col_f, col_zr, col_zi, col_mod, col_phase = None, None, None, None, None

    for k, orig in cols_lower.items():
        if any(w in k for w in ["freq", "hz", "frequ"]):
            col_f = orig
            break
    for k, orig in cols_lower.items():
        if "cap" in k:
            continue
        if any(w in k for w in ["z'(a)", "z'", "zre", "z_re", "impedance real", "real", "re(z)", "z1"]):
            col_zr = orig
            break
    for k, orig in cols_lower.items():
        if "cap" in k:
            continue
        if any(w in k for w in ["z''(b)", "-z''", "z''", "zim", "z_im", "impedance imag", "imag", "im(z)", "z2"]):
            col_zi = orig
            break
    for k, orig in cols_lower.items():
        if any(w in k for w in ["|z|", "zmod", "mod", "mag"]):
            col_mod = orig
            break
    for k, orig in cols_lower.items():
        if any(w in k for w in ["phase", "theta", "fase", "deg", "ang"]):
            col_phase = orig
            break

    cols = list(df.columns)
    if col_f is None and len(cols) >= 3:
        if len(cols) >= 12:
            col_f = cols[4]
        else:
            for c_cand in cols:
                s_c = df_num[c_cand].dropna().values
                if len(s_c) >= 5 and np.all(s_c > 0):
                    diffs = np.diff(np.log10(s_c))
                    monotona = (np.mean(diffs <= 1e-6) >= 0.90) or (np.mean(diffs >= -1e-6) >= 0.90)
                    span_dec = np.log10(np.max(s_c) / np.min(s_c))
                    if monotona and span_dec >= 1.5:
                        col_f = c_cand
                        break
            if col_f is None:
                col_f = cols[0]

    if col_zr is None and col_zi is None and col_mod is None:
        if len(cols) >= 12:
            col_zr, col_zi = cols[10], cols[11]
        elif len(cols) >= 6:
            col_zr, col_zi = cols[4], cols[5]
        elif len(cols) >= 3:
            restantes = [c for c in cols if c != col_f]
            col_zr, col_zi = restantes[0], restantes[1]

    if col_f is None:
        raise ValueError("Coluna de Frequência (Hz) não encontrada no arquivo EIS.")

    out = pd.DataFrame()
    out["Freq"] = df_num[col_f] * _escala_freq_solartron(col_f)

    if col_zr is not None and col_zi is not None:
        escala_zr = _escala_z_solartron(col_zr)
        tem_unid_zi = bool(re.search(r"(?:[Oo][Hh][Mm]s?|[ΩΩω\u2126])", str(col_zi)))
        escala_zi = _escala_z_solartron(col_zi) if tem_unid_zi else escala_zr
        zr = df_num[col_zr].values * escala_zr
        zi = df_num[col_zi].values * escala_zi
        header_negativo = col_zi.strip().startswith("-")
        validos_zi = zi[np.isfinite(zi)]
        maioria_positiva = bool(len(validos_zi) > 0 and float(np.median(validos_zi)) > 0.0)
        if inverter_sinal_zim is True:
            zi = -zi
        elif inverter_sinal_zim is None and (header_negativo or maioria_positiva):
            zi = -zi
        out["Z_real"] = zr
        out["Z_imag"] = zi
    elif col_mod is not None and col_phase is not None:
        escala_mod = _escala_z_solartron(col_mod)
        mod = df_num[col_mod].values * escala_mod
        phase_raw = df_num[col_phase].values
        if re.search(r"(?<![a-zA-Z])rad(?:ianos?|ians?)?(?![a-zA-Z])", str(col_phase), re.IGNORECASE):
            rad = phase_raw
        else:
            rad = np.deg2rad(phase_raw)
        header_negativo = str(col_phase).strip().startswith("-")
        if header_negativo:
            rad = -rad

        out["Z_real"] = mod * np.cos(rad)
        zi = mod * np.sin(rad)
        validos_zi = zi[np.isfinite(zi)]
        maioria_positiva = bool(len(validos_zi) > 0 and float(np.median(validos_zi)) > 0.0)
        if inverter_sinal_zim is True:
            zi = -zi
        elif inverter_sinal_zim is None and maioria_positiva and not header_negativo:
            zi = -zi
        out["Z_imag"] = zi
    else:
        raise ValueError("Colunas de impedância (Z', Z'' ou |Z|, Fase) não identificadas.")

    out = out.dropna(subset=["Freq", "Z_real", "Z_imag"])
    out = out[out["Freq"] > 0].sort_values("Freq", ascending=False).reset_index(drop=True)

    if out.empty:
        raise ValueError("Nenhum ponto válido de impedância com Freq > 0 encontrado.")

    out["minus_Z_imag"] = -out["Z_imag"]
    out["Z_mod"] = np.hypot(out["Z_real"], out["Z_imag"])
    out["Phase_deg"] = np.rad2deg(np.arctan2(out["Z_imag"], out["Z_real"]))

    return out, res


_MARCADORES_RODAPE_UVVIS = (
    "collection time",
    "scan rate",
    "instrument",
    "operator",
    "software",
    "data interval",
    "baseline",
    "method",
    "comments",
    "start (nm)",
    "stop (nm)",
    "sample name",
    "ordinate",
    "abscissa",
    "averaging time",
    "s.b.w",
    "sbw",
    "report time",
    "scan analysis",
    "batch",
    "zero/baseline",
)

_TOKENS_ERRO_UVVIS = _TOKENS_NULOS | {"sat", "saturated", "clipped", "err", "#err", "#n/a", "#value!", "#div/0!"}
_KW_NAO_WL_UVVIS = (
    "bandwidth",
    "slit",
    "step",
    "interval",
    "start",
    "stop",
    "rate",
    "averaging",
    "collection",
    "report",
    "batch",
)


def col_eh_wl_uvvis(nome: str) -> bool:
    """Identifica colunas de comprimento de onda (nm, µm, Å), rejeitando colunas de metadados/concentração."""
    raw = str(nome or "").strip()
    s = raw.lower()
    if not s or any(tok in s for tok in _KW_NAO_WL_UVVIS):
        return False
    return bool(
        s in {"wl", "nm", "um", "µm", "μm", "lambda", "λ", "wavelength"}
        or any(
            tok in s
            for tok in [
                "wavelength",
                "wavelen",
                "compr",
                "lambda",
                "λ",
                "(nm)",
                "[nm]",
                "(um)",
                "[um]",
                "(µm)",
                "[µm]",
                "(μm)",
                "[μm]",
                "(å)",
                "[å]",
                "angstrom",
            ]
        )
        or bool(re.search(r"(?<![a-zA-Z0-9])[µμu]m(?![a-zA-Z])", raw))
    )


def escala_wl_uvvis_para_nm(nome: str) -> float:
    """Retorna fator multiplicativo para converter a coluna de comprimento de onda em nm."""
    s = str(nome or "").strip()
    if re.search(r"(?<![a-zA-Z0-9])[µμu]m(?![a-zA-Z])|microm", s):
        return 1000.0
    if "å" in s.lower() or "Å" in s or re.search(r"(?<![a-zA-Z])angstrom", s, re.IGNORECASE):
        return 0.1
    return 1.0


def col_eh_transmitancia_uvvis(nome: str) -> bool:
    """Identifica colunas de transmitância (%T ou fração T), excluindo colunas de absorbância."""
    s = str(nome or "").strip().lower()
    if "abs" in s:
        return False
    return bool(
        s in {"%t", "t%", "t(%)", "trans", "transmittance", "transmitancia", "transmitância"}
        or any(tok in s for tok in ["%t", "t%", "t(%)", "transmitt", "transmitanc", "transmitânc"])
    )


def converter_ordenada_uvvis(s_y: pd.Series, col_y: str) -> pd.Series:
    """Converte ordenada `%T` / fração `T` em absorbância `A = -log10(T)` preservando pequenas leituras >100% T."""
    if not col_eh_transmitancia_uvvis(col_y):
        return s_y
    vals = s_y.to_numpy(dtype=float)
    fin = vals[np.isfinite(vals)]
    if len(fin) == 0:
        return pd.Series(np.nan, index=s_y.index, dtype=float)
    usa_percent = ("%" in str(col_y).lower()) or (float(np.nanmax(fin)) > 1.2)
    frac = (vals / 100.0) if usa_percent else vals
    with np.errstate(divide="ignore", invalid="ignore"):
        abs_vals = np.where(frac > 0.0, -np.log10(frac), np.nan)
    return pd.Series(abs_vals, index=s_y.index, dtype=float)


def sanitizar_df_uvvis(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza colunas (`wl`, `abs`), remove não-finitos e λ <= 0, consolida duplicatas e ordena por λ."""
    if df is None or df.empty or "wl" not in df.columns or "abs" not in df.columns:
        return pd.DataFrame(columns=["wl", "abs"])
    wl_s = pd.to_numeric(df["wl"], errors="coerce")
    ab_s = pd.to_numeric(df["abs"], errors="coerce")
    df_out = pd.DataFrame({"wl": wl_s, "abs": ab_s})
    mask = np.isfinite(df_out["wl"]) & np.isfinite(df_out["abs"]) & (df_out["wl"] > 0.0)
    df_out = df_out.loc[mask].copy()
    if df_out.empty:
        return pd.DataFrame(columns=["wl", "abs"])
    if df_out["wl"].duplicated().any():
        df_out = df_out.groupby("wl", as_index=False)["abs"].mean()
    return df_out.sort_values("wl", kind="mergesort").reset_index(drop=True)


_col_eh_wl_uvvis = col_eh_wl_uvvis
_escala_wl_header_uvvis = escala_wl_uvvis_para_nm
_eh_col_trans_uvvis = col_eh_transmitancia_uvvis
_converter_ordenada_uvvis = converter_ordenada_uvvis


def _eh_linha_uvvis_nao_finita_intercalada(linha: str, sep: str, decs: Tuple[str, ...]) -> bool:
    """Detecta linha de dados UV-Vis com λ válido e ordenada não finita/OFLO/vazia intercalada."""
    s = linha.strip()
    if not s or s.startswith(("#", "!", "//")):
        return False
    toks = _split_linha_candidato(s, sep)
    toks_uteis = toks[:-1] if (len(toks) > 3 and toks[-1] == "") else toks
    if len(toks_uteis) < 2:
        return False
    wl_ok = False
    for d in decs:
        v_wl = converter_token_float(toks_uteis[0], d)
        if np.isfinite(v_wl) and v_wl > 0.0:
            wl_ok = True
            break
    if not wl_ok:
        return False
    tem_erro = False
    for tok in toks_uteis[1:]:
        t_low = tok.strip().strip('"').strip("'").replace("−", "-").lower()
        if t_low in _TOKENS_ERRO_UVVIS:
            tem_erro = True
            continue
        if any(np.isfinite(converter_token_float(tok, d)) for d in decs):
            continue
        return False
    return tem_erro


def _inferir_decimal_uvvis(linhas_tok: List[List[str]]) -> str:
    n_pts = 0
    n_virgs = 0
    for row_tok in linhas_tok[:30]:
        for tok in row_tok:
            t = tok.strip()
            if "," in t and (_RE_NUM_COMMA.match(t) or _RE_THOUSAND_BR.match(t)):
                n_virgs += 1
            elif "." in t and (_RE_NUM_DOT.match(t) or _RE_THOUSAND_US.match(t)):
                n_pts += 1
    return "," if n_virgs > n_pts else "."


def _sanitizar_par_uvvis(wl_s: pd.Series, abs_s: pd.Series) -> pd.DataFrame:
    return sanitizar_df_uvvis(pd.DataFrame({"wl": wl_s, "abs": abs_s}))


def _eh_titulo_amostra_uvvis(linha: str) -> bool:
    s = linha.strip().strip('"').strip("'")
    if not s:
        return False
    s_low = s.lower()
    if any(m in s_low for m in _MARCADORES_RODAPE_UVVIS):
        return False
    if ":" in s or "=" in s:
        return False
    return not np.isfinite(converter_token_float(s, "auto"))


def _extrair_blocos_sequenciais_uvvis(
    linhas: List[str],
    *,
    nome_arquivo: str,
    nome_limpo_arq: str,
    opts: OpcoesParser,
    enc_usado: str,
) -> Optional[Tuple[List[Dict[str, Any]], ResultadoLeituraTabela]]:
    """Extrai múltiplos traços sequenciais em relatórios ASCII/CSV com cabeçalhos repetidos."""
    if len(linhas) < 8:
        return None
    seps_cand = (opts.sep,) if opts.sep != "auto" else (";", "\t", ",")
    cabecalhos: List[Tuple[int, str, List[str], int]] = []
    for idx, ln in enumerate(linhas):
        s = ln.strip()
        if not s:
            continue
        for sp in seps_cand:
            toks = _split_linha_candidato(s, sp)
            if toks and toks[-1] == "":
                toks = toks[:-1]
            if len(toks) < 2:
                continue
            wl_idxs = [j for j, t in enumerate(toks) if _col_eh_wl_uvvis(t)]
            if len(wl_idxs) != 1:
                continue
            outros_nao_num = [
                t for j, t in enumerate(toks)
                if j != wl_idxs[0] and t.strip() and not np.isfinite(converter_token_float(t, "auto"))
            ]
            if not outros_nao_num:
                continue
            cabecalhos.append((idx, sp, toks, wl_idxs[0]))
            break

    if len(cabecalhos) < 2:
        return None

    espectros_seq: List[Dict[str, Any]] = []
    blocos_validos = 0
    sep_usado = cabecalhos[0][1]
    dec_usado = opts.decimal if opts.decimal in (".", ",") else "."
    linha_ini = cabecalhos[0][0] + 1 + opts.skip_extra

    for b_idx, (idx_h, sep_b, toks_h, col_wl_idx) in enumerate(cabecalhos):
        fim_lim = cabecalhos[b_idx + 1][0] if (b_idx + 1) < len(cabecalhos) else len(linhas)
        ini_prev = (cabecalhos[b_idx - 1][0] + 1) if b_idx > 0 else 0

        titulo_bloco = ""
        for p_idx in range(idx_h - 1, max(ini_prev - 1, idx_h - 4), -1):
            ln_prev = linhas[p_idx].strip()
            if not ln_prev:
                continue
            toks_prev = _split_linha_candidato(ln_prev, sep_b)
            cand_nome = next((t for t in toks_prev if t.strip()), "")
            if cand_nome and _eh_titulo_amostra_uvvis(cand_nome):
                titulo_bloco = cand_nome.strip().strip('"').strip("'")
            break

        decs_linha = (opts.decimal,) if opts.decimal in (".", ",") else (".", ",")
        rows_bloco: List[List[str]] = []
        visto_vazio_dados = False
        for ln_d in linhas[idx_h + 1: fim_lim]:
            s_d = ln_d.strip()
            if not s_d:
                if len(rows_bloco) >= 3:
                    visto_vazio_dados = True
                continue
            s_low = s_d.lower()
            if len(rows_bloco) >= 3 and any(m in s_low for m in _MARCADORES_RODAPE_UVVIS):
                break
            ok_num = any(_avaliar_linha_numerica(s_d, sep_b, d)[0] for d in decs_linha)
            ok_nf = _eh_linha_uvvis_nao_finita_intercalada(s_d, sep_b, decs_linha)
            if ok_num or ok_nf:
                visto_vazio_dados = False
                toks_d = _split_linha_candidato(s_d, sep_b)
                if len(toks_d) >= 2:
                    rows_bloco.append(toks_d)
            elif len(rows_bloco) >= 3 or visto_vazio_dados:
                break

        if len(rows_bloco) < 3:
            continue

        if opts.decimal in (".", ","):
            dec_b = opts.decimal
        elif sep_b == ",":
            dec_b = "."
        else:
            dec_b = _inferir_decimal_uvvis(rows_bloco)

        n_cols_b = max(len(toks_h), max(len(r) for r in rows_bloco))
        mat_b = [r + [""] * (n_cols_b - len(r)) for r in rows_bloco]
        df_b = pd.DataFrame(mat_b)

        col_wl_nome = toks_h[col_wl_idx]
        s_wl = converter_serie_float(df_b[col_wl_idx], decimal=dec_b) * _escala_wl_header_uvvis(col_wl_nome)

        extraiu_bloco = False
        cols_y = [j for j in range(len(toks_h)) if j != col_wl_idx and toks_h[j].strip()]
        for j_y in cols_y:
            col_y_nome = toks_h[j_y]
            s_y_raw = converter_serie_float(df_b[j_y], decimal=dec_b)
            if int(np.sum(np.isfinite(s_y_raw))) < 3:
                continue
            s_abs = _converter_ordenada_uvvis(s_y_raw, col_y_nome)
            df_clean = _sanitizar_par_uvvis(s_wl, s_abs)
            if len(df_clean) >= 3:
                col_generica = col_y_nome.strip().lower() in {"abs", "absorbance", "od", "%t", "t%", "t(%)", "trans", "transmittance"}
                if len(cols_y) == 1:
                    nome_sp = titulo_bloco or (col_y_nome if not col_generica else f"{nome_limpo_arq}_S{blocos_validos + 1}")
                else:
                    prefixo_t = f"{titulo_bloco}_" if titulo_bloco else ""
                    nome_sp = f"{prefixo_t}{col_y_nome}"
                espectros_seq.append({"nome": nome_sp, "df": df_clean, "origem": nome_arquivo})
                extraiu_bloco = True
        if extraiu_bloco:
            blocos_validos += 1
            sep_usado = sep_b
            dec_usado = dec_b

    if blocos_validos < 2 or len(espectros_seq) < 2:
        return None

    df_preview = espectros_seq[0]["df"].head(30).copy()
    df_preview.columns = list(range(df_preview.shape[1]))
    meta_seq = ResultadoLeituraTabela(
        df=df_preview,
        encoding_usado=enc_usado,
        sep_usado=sep_usado,
        decimal_usado=dec_usado,
        linha_inicio_dados=linha_ini,
        tem_cabecalho=True,
        linhas_brutas_topo=linhas[:15],
    )
    return espectros_seq, meta_seq


def _recortar_rodape_metadados_uvvis(linhas: List[str], sep_hint: str = "auto", dec_hint: str = "auto") -> Optional[List[str]]:
    """
    Detecta e remove rodapé de metadados de equipamento após bloco contínuo de dados UV-Vis
    (>= 3 linhas numéricas), sem afetar tabelas simples sem rodapé.
    """
    if len(linhas) < 5:
        return None

    seps = [sep_hint] if sep_hint != "auto" else ["\t", ";", ",", r"\s+"]
    decs = (dec_hint,) if dec_hint != "auto" else (".", ",")
    sep_esc: Optional[str] = None if sep_hint == "auto" else sep_hint
    cont_num = 0
    visto_vazio_apos_dados = False
    idx_vazio = -1

    for idx, linha in enumerate(linhas):
        s = linha.strip()
        if not s:
            if cont_num >= 3 and not visto_vazio_apos_dados:
                visto_vazio_apos_dados = True
                idx_vazio = idx
            continue

        s_low = s.lower()
        eh_marcador = any(m in s_low for m in _MARCADORES_RODAPE_UVVIS)
        if cont_num >= 3 and eh_marcador:
            corte = idx_vazio if visto_vazio_apos_dados else idx
            return linhas[:corte]

        ok_num = False
        if sep_esc is None:
            for sp in seps:
                if any(_avaliar_linha_numerica(s, sp, d)[0] for d in decs):
                    sep_esc = sp
                    ok_num = True
                    break
        else:
            ok_num = any(_avaliar_linha_numerica(s, sep_esc, d)[0] for d in decs)

        if ok_num:
            if visto_vazio_apos_dados:
                visto_vazio_apos_dados = False
                idx_vazio = -1
            cont_num += 1
        elif cont_num >= 3:
            if sep_esc is not None and _eh_linha_uvvis_nao_finita_intercalada(s, sep_esc, decs):
                visto_vazio_apos_dados = False
                idx_vazio = -1
                continue
            corte = idx_vazio if visto_vazio_apos_dados else idx
            return linhas[:corte]

    return None


def extrair_cary_uvvis(
    conteudo_bytes: bytes,
    nome_arquivo: str = "Espectro",
    opcoes: Optional[OpcoesParser] = None,
) -> Tuple[List[Dict[str, Any]], ResultadoLeituraTabela]:
    opts = opcoes or OpcoesParser()
    texto, enc_usado = decodificar_bytes_seguro(conteudo_bytes, opts.encoding)
    linhas = texto.splitlines()
    if opts.skip_extra > 0:
        linhas = linhas[opts.skip_extra:]

    nome_limpo_arq = re.sub(r"\.(csv|txt|dat|dsp|tsv)$", "", nome_arquivo, flags=re.IGNORECASE)

    linhas_nao_vazias = [(i, l) for i, l in enumerate(linhas[:80]) if l.strip()]
    if len(linhas_nao_vazias) >= 3:
        cand_cary = None
        for pos, (idx_cand, l_cand) in enumerate(linhas_nao_vazias[:-1]):
            sep_cand = opts.sep if opts.sep != "auto" else (
                ";" if l_cand.count(";") > l_cand.count(",") and l_cand.count(";") >= 2 else (
                    "\t" if l_cand.count("\t") >= 2 else ","
                )
            )
            toks_cand = _split_linha_candidato(l_cand, sep_cand)
            n_wl_headers = sum(1 for t in toks_cand if _col_eh_wl_uvvis(t))
            if n_wl_headers >= 2 and len(toks_cand) >= 4:
                toks_nomes = _split_linha_candidato(linhas_nao_vazias[pos - 1][1], sep_cand) if pos > 0 else []
                cand_cary = (idx_cand, sep_cand, toks_nomes, toks_cand)
                break

        if cand_cary is not None:
            idx_l1, sep_cary, toks_l0, toks_l1 = cand_cary
            n_pares = len(toks_l1) // 2
            espectros_cary: List[Dict[str, Any]] = []
            linhas_dados_cary = []
            for linha_d in linhas[idx_l1 + 1:]:
                s_d = linha_d.strip()
                if not s_d:
                    if len(linhas_dados_cary) >= 3:
                        break
                    continue
                s_d_low = s_d.lower()
                if len(linhas_dados_cary) >= 3 and any(m in s_d_low for m in _MARCADORES_RODAPE_UVVIS):
                    break
                toks_d = _split_linha_candidato(s_d, sep_cary)
                any_par_valido = False
                any_wl_valido = False
                for p in range(n_pares):
                    c_wl = 2 * p
                    c_ab = 2 * p + 1
                    if c_ab >= len(toks_d):
                        break
                    vp_wl = converter_token_float(toks_d[c_wl], opts.decimal)
                    vp_ab = converter_token_float(toks_d[c_ab], opts.decimal)
                    if np.isfinite(vp_wl) and vp_wl > 0.0:
                        any_wl_valido = True
                    if np.isfinite(vp_wl) and np.isfinite(vp_ab):
                        any_par_valido = True
                        break
                if any_par_valido or (any_wl_valido and len(linhas_dados_cary) >= 1):
                    linhas_dados_cary.append(toks_d)
                elif len(linhas_dados_cary) >= 3:
                    break

            if linhas_dados_cary:
                if opts.decimal in (".", ","):
                    dec_cary = opts.decimal
                elif sep_cary == ",":
                    dec_cary = "."
                else:
                    dec_cary = _inferir_decimal_uvvis(linhas_dados_cary)

                max_cols = max(len(r) for r in linhas_dados_cary)
                matriz_str = [r + [""] * (max_cols - len(r)) for r in linhas_dados_cary]
                df_cary_raw = pd.DataFrame(matriz_str)

                for p in range(n_pares):
                    c_wl = 2 * p
                    c_ab = 2 * p + 1
                    if c_ab >= df_cary_raw.shape[1]:
                        break
                    nome_amostra = toks_l0[c_wl].strip() if c_wl < len(toks_l0) and toks_l0[c_wl].strip() else f"{nome_limpo_arq}_S{p+1}"
                    escala_wl = _escala_wl_header_uvvis(toks_l1[c_wl]) if c_wl < len(toks_l1) else 1.0
                    col_ab_hdr = toks_l1[c_ab] if c_ab < len(toks_l1) else "Abs"
                    s_wl = converter_serie_float(df_cary_raw[c_wl], decimal=dec_cary) * escala_wl
                    s_ab_raw = converter_serie_float(df_cary_raw[c_ab], decimal=dec_cary)
                    s_ab = _converter_ordenada_uvvis(s_ab_raw, col_ab_hdr)
                    df_par = _sanitizar_par_uvvis(s_wl, s_ab)
                    if len(df_par) >= 3:
                        espectros_cary.append({
                            "nome": nome_amostra,
                            "df": df_par,
                            "origem": nome_arquivo,
                        })

                if espectros_cary:
                    meta_cary = ResultadoLeituraTabela(
                        df=df_cary_raw.head(30),
                        encoding_usado=enc_usado,
                        sep_usado=sep_cary,
                        decimal_usado=dec_cary,
                        linha_inicio_dados=idx_l1 + 1 + opts.skip_extra,
                        tem_cabecalho=True,
                        linhas_brutas_topo=linhas[:15],
                    )
                    return espectros_cary, meta_cary

    res_seq = _extrair_blocos_sequenciais_uvvis(
        linhas,
        nome_arquivo=nome_arquivo,
        nome_limpo_arq=nome_limpo_arq,
        opts=opts,
        enc_usado=enc_usado,
    )
    if res_seq is not None:
        return res_seq

    linhas_sem_rodape = _recortar_rodape_metadados_uvvis(linhas, opts.sep, opts.decimal)
    if linhas_sem_rodape is not None and len(linhas_sem_rodape) < len(linhas):
        opts_corte = OpcoesParser(
            sep=opts.sep,
            decimal=opts.decimal,
            encoding="utf-8",
            skip_extra=0,
        )
        res = ler_arquivo_cientifico("\n".join(linhas_sem_rodape).encode("utf-8"), opts_corte)
        res.encoding_usado = enc_usado
    else:
        res = ler_arquivo_cientifico(conteudo_bytes, opts)
    df = res.df
    if df.empty or df.shape[1] < 2:
        raise ValueError(f"Não foi possível extrair pares (Comprimento de Onda, Absorbância) de '{nome_arquivo}'.")

    dec = res.decimal_usado
    cols = list(df.columns)
    wl_base = converter_serie_float(df[cols[0]], decimal=dec) * _escala_wl_header_uvvis(str(cols[0]))

    espectros: List[Dict[str, Any]] = []
    if len(cols) == 2:
        ab_raw = converter_serie_float(df[cols[1]], decimal=dec)
        ab_s = _converter_ordenada_uvvis(ab_raw, str(cols[1]))
        df_clean = _sanitizar_par_uvvis(wl_base, ab_s)
        if not df_clean.empty:
            espectros.append({"nome": nome_limpo_arq, "df": df_clean, "origem": nome_arquivo})
    else:
        for c_extra in cols[1:]:
            ab_raw = converter_serie_float(df[c_extra], decimal=dec)
            ab_s = _converter_ordenada_uvvis(ab_raw, str(c_extra))
            df_clean = _sanitizar_par_uvvis(wl_base, ab_s)
            if len(df_clean) >= 3:
                rotulo = c_extra if not str(c_extra).startswith("Col_") else f"{nome_limpo_arq}_{c_extra}"
                espectros.append({"nome": str(rotulo), "df": df_clean, "origem": nome_arquivo})

    if not espectros:
        raise ValueError(f"Dados numéricos UV-Vis inválidos ou vazios em '{nome_arquivo}'.")

    return espectros, res


# ==============================================================================
# 6. MINI-PAINEL RETRÁTIL REUTILIZÁVEL DE INSPEÇÃO E OVERRIDE MANUAL
# ==============================================================================
def render_painel_override_parser(key_prefix: str) -> Tuple[OpcoesParser, Any]:
    st_mod = _obter_streamlit()
    ss_raw = getattr(st_mod, "session_state", None)
    ss = ss_raw if isinstance(ss_raw, MutableMapping) else None
    ns_p = f"parser_{key_prefix}"

    exp = st_mod.expander(_tr("core.parsers.expander_title"), expanded=False)
    with exp:
        c1, c2, c3, c4 = st_mod.columns(4)
        sep_map = {
            "Automático ( Multi-linha Regex )": "auto",
            "Vírgula ( , )": ",",
            "Ponto-e-vírgula ( ; )": ";",
            "Tabulação ( \\t )": "\t",
            "Espaços múltiplos": r"\s+",
        }
        dec_map = {
            "Automático": "auto",
            "Ponto ( . )": ".",
            "Vírgula ( , )": ",",
        }
        enc_map = {
            "Automático (UTF-8 / CP1252 / UTF-16)": "auto",
            "UTF-8": "utf-8",
            "Windows-1252 (Latin / Lab PC)": "cp1252",
            "Latin-1 (ISO-8859-1)": "latin-1",
            "UTF-16": "utf-16",
        }
        sep_chaves = dict(zip(sep_map, (
            "core.parsers.option_sep_auto",
            "core.parsers.option_sep_comma",
            "core.parsers.option_sep_semicolon",
            "core.parsers.option_sep_tab",
            "core.parsers.option_sep_spaces",
        )))
        dec_chaves = dict(zip(dec_map, (
            "core.parsers.option_decimal_auto",
            "core.parsers.option_decimal_point",
            "core.parsers.option_decimal_comma",
        )))
        enc_chaves = dict(zip(enc_map, (
            "core.parsers.option_encoding_auto",
            "core.parsers.option_encoding_utf8",
            "core.parsers.option_encoding_cp1252",
            "core.parsers.option_encoding_latin1",
            "core.parsers.option_encoding_utf16",
        )))
        sep_opcoes = list(sep_map.keys())
        dec_opcoes = list(dec_map.keys())
        enc_opcoes = list(enc_map.keys())

        idx_sep = obter_indice_opcao_sessao(ss, ns_p, "sep", sep_opcoes, padrao_index=0)
        idx_dec = obter_indice_opcao_sessao(ss, ns_p, "dec", dec_opcoes, padrao_index=0)
        idx_enc = obter_indice_opcao_sessao(ss, ns_p, "enc", enc_opcoes, padrao_index=0)
        skip_def = int(obter_numero_sessao(ss, ns_p, "skp", 0, min_val=0, max_val=500, tipo=int))

        kw_sep = {"index": idx_sep, "key": f"p_sep_{key_prefix}"}
        kw_dec = {"index": idx_dec, "key": f"p_dec_{key_prefix}"}
        kw_enc = {"index": idx_enc, "key": f"p_enc_{key_prefix}"}
        if _idioma_ui(st_mod) != DEFAULT_LOCALE:
            kw_sep["format_func"] = lambda opcao: _tr(sep_chaves[opcao])
            kw_dec["format_func"] = lambda opcao: _tr(dec_chaves[opcao])
            kw_enc["format_func"] = lambda opcao: _tr(enc_chaves[opcao])

        sep_lbl = c1.selectbox(_tr("core.parsers.label_separator"), sep_opcoes, **kw_sep)
        dec_lbl = c2.selectbox(_tr("core.parsers.label_decimal"), dec_opcoes, **kw_dec)
        enc_lbl = c3.selectbox(_tr("core.parsers.label_encoding"), enc_opcoes, **kw_enc)
        skip_ex = c4.number_input(
            _tr("core.parsers.label_skip_extra"), 0, 500, skip_def, step=1, key=f"p_skp_{key_prefix}"
        )

        if ss is not None:
            salvar_param_sessao(ss, ns_p, "sep", sep_lbl)
            salvar_param_sessao(ss, ns_p, "dec", dec_lbl)
            salvar_param_sessao(ss, ns_p, "enc", enc_lbl)
            salvar_param_sessao(ss, ns_p, "skp", int(skip_ex))

        slot_diag = st_mod.container()

    opcoes = OpcoesParser(
        sep=sep_map[sep_lbl],
        decimal=dec_map[dec_lbl],
        encoding=enc_map[enc_lbl],
        skip_extra=int(skip_ex),
    )
    return opcoes, slot_diag


def exibir_diagnostico_leitura(slot_container: Any, meta: ResultadoLeituraTabela, nome_arquivo: str = "") -> None:
    if slot_container is None or meta is None:
        return
    st_mod = _obter_streamlit()
    sep_chaves = {
        "\t": "core.parsers.diagnostic_sep_tab",
        r"\s+": "core.parsers.diagnostic_sep_spaces",
        ",": "core.parsers.diagnostic_sep_comma",
        ";": "core.parsers.diagnostic_sep_semicolon",
    }
    sep_legivel = _tr(sep_chaves[meta.sep_usado]) if meta.sep_usado in sep_chaves else meta.sep_usado
    with slot_container:
        st_mod.caption(
            _tr(
                "core.parsers.diagnostic_caption",
                arquivo=nome_arquivo or _tr("core.parsers.default_first_file"),
                encoding=meta.encoding_usado,
                separador=sep_legivel,
                decimal=meta.decimal_usado,
                linha=meta.linha_inicio_dados + 1,
                cabecalho=_tr(
                    "core.parsers.diagnostic_yes" if meta.tem_cabecalho else "core.parsers.diagnostic_no"
                ),
            )
        )
        col_raw, col_df = st_mod.columns([1.1, 1.3])
        with col_raw:
            st_mod.markdown(_tr("core.parsers.raw_lines_title"))
            st_mod.code("\n".join(meta.linhas_brutas_topo[:12]), language="text")
        with col_df:
            st_mod.markdown(_tr("core.parsers.raw_preview_title"))
            st_mod.dataframe(meta.df.head(6), use_container_width=True, hide_index=True)
