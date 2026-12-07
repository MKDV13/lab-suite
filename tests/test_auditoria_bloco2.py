# -*- coding: utf-8 -*-
"""
tests/test_auditoria_bloco2.py
Testes unitários e de regressão para os 11 itens (Críticos e Altos) da auditoria do Bloco 2:
  1. `core/resultados.py` (`importar_json`): pré-validação completa + atomicidade em `substituir_tudo=True`
  2. `core/parsers.py` (`extrair_solartron_eis`): distinção `mOhm`/`mΩ` (1e-3) vs `MOhm`/`MΩ` (1e6) vs `kOhm` (1e3)
  3. `addons/addon_lote_amostras.py` (`_secao_resultados`, `_gerar_zip`): fechamento seguro, desambiguação e assinatura completa
  4. `core/lote.py` + `addons/addon_lote_amostras.py`: falha parcial em grupo de réplicas não quebra prévia/ZIP
  5. `core/lote_tecnicas.py` (`construir_tecnicas`): isolamento de add-on quebrado na descoberta dinâmica
  6. `core/parsers.py` (`converter_token_float`, `converter_serie_float`): rejeição de `bool` e não-finitos (`±inf`)
  7. `core/resultados.py` (`para_dataframe`): desambiguação de colunas em `"consolidado"` e `"por_registro"`
  8. `addons/addon_relatorio_consolidado.py` (`_formatar_df_exibicao`): notação científica e `inf` como `"—"`
  9. `addons/addon_montador_paineis.py` (`carregar_imagem_para_array`, `_render_corpo`): canais/dtypes/isolamento/fundo branco
 10. `core/lote.py` (`plano_de_json`, `plano_para_json`): validação estrita (`ValueError`) e JSON sem `NaN`
 11. `core/lote.py` (`media_de_subresultados`, `resolver_modulos_ativos`): união de métricas/unidades e `ORDER` finito
"""

from __future__ import annotations

import io
import json
import sys
import types
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from addons import addon_lote_amostras as lote_ui  # noqa: E402
from addons import addon_montador_paineis as mp  # noqa: E402
from addons import addon_relatorio_consolidado as rel  # noqa: E402
from core import lote as L  # noqa: E402
from core import lote_tecnicas as LT  # noqa: E402
from core import parsers as P  # noqa: E402
from core import presets_export as PE  # noqa: E402
from core import resultados as R  # noqa: E402


def _cfg_padrao(**extras: Any) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "font_family": "sans-serif",
        "font_labels": 11,
        "font_ticks": 9,
        "font_legend": 9,
        "spine_lw": 1.0,
        "tick_dir": "in",
        "ticks_top_right": True,
        "minor_ticks": True,
        "grid_style": "Desativada (Padrão Origin)",
        "usar_virgula": True,
        "csv_br": False,
        "fig_w": 6.4,
        "fig_h": 4.5,
        "export_dpi": 120,
        "export_fmt": "PNG",
        "transparent_bg": False,
        "legend_mode": "interna",
    }
    cfg.update(extras)
    return cfg


class _FakeUpload:
    def __init__(self, nome: str, conteudo: bytes) -> None:
        self.name = nome
        self._dados = conteudo
        self.size = len(conteudo)

    def getvalue(self) -> bytes:
        return self._dados


# ==============================================================================
# ITEM 1: core/resultados.py — importar_json atômico
# ==============================================================================
class TestItem1ImportarJsonAtomico:
    def test_importar_json_invalido_preserva_sessao_com_substituir_tudo(self):
        R.limpar(tudo=True)
        try:
            R.registrar("Orig_A", R.TEC_IV, {"Voc": 0.82}, unidades={"Voc": "V"}, origem="aba_iv")
            ver_antes = R.versao()

            # Caso 1: unidade aponta para métrica inexistente
            payload_unid_inexistente = json.dumps(
                {
                    "schema": R.SCHEMA,
                    "registros": [
                        {
                            "amostra": "Nova",
                            "tecnica": R.TEC_IV,
                            "metricas": {"Voc": 0.9},
                            "unidades": {"INEXISTENTE": "V"},
                        }
                    ],
                }
            )
            with pytest.raises(ValueError, match="Registro 1 inválido"):
                R.importar_json(payload_unid_inexistente, substituir_tudo=True)

            assert R.total() == 1
            assert R.amostras() == ["Orig_A"]
            assert R.versao() == ver_antes

            # Caso 2: unidades não é dict
            payload_unid_lista = json.dumps(
                {
                    "schema": R.SCHEMA,
                    "registros": [
                        {
                            "amostra": "Nova",
                            "tecnica": R.TEC_IV,
                            "metricas": {"Voc": 0.9},
                            "unidades": ["V"],
                        }
                    ],
                }
            )
            with pytest.raises(ValueError, match="Registro 1 inválido"):
                R.importar_json(payload_unid_lista, substituir_tudo=True)

            # Caso 3: meta não é dict
            payload_meta_invalida = json.dumps(
                {
                    "schema": R.SCHEMA,
                    "registros": [
                        {
                            "amostra": "Nova",
                            "tecnica": R.TEC_IV,
                            "metricas": {"Voc": 0.9},
                            "meta": "texto_invalido",
                        }
                    ],
                }
            )
            with pytest.raises(ValueError, match="Registro 1 inválido"):
                R.importar_json(payload_meta_invalida, substituir_tudo=True)

            assert R.total() == 1
            assert R.amostras() == ["Orig_A"]
            assert R.obter("Orig_A", R.TEC_IV).metricas["Voc"] == pytest.approx(0.82)
            assert R.versao() == ver_antes
        finally:
            R.limpar(tudo=True)


# ==============================================================================
# ITEM 2: core/parsers.py — EIS mOhm vs MOhm
# ==============================================================================
class TestItem2SolartronEscalaUnidades:
    @pytest.mark.parametrize(
        "unidade,fator_esperado",
        [
            ("mOhm", 1e-3),
            ("mΩ", 1e-3),
            ("m\u2126", 1e-3),
            ("MOhm", 1e6),
            ("MΩ", 1e6),
            ("M\u2126", 1e6),
            ("kOhm", 1e3),
            ("KΩ", 1e3),
            ("Ohm", 1.0),
            ("Ω", 1.0),
        ],
    )
    def test_escala_mohm_vs_mohm_maiusculo_e_ohm(self, unidade: str, fator_esperado: float):
        csv_bytes = (
            f"Freq (Hz),Z' ({unidade}),Z'' ({unidade})\n"
            "1000,100,-50\n"
            "100,200,-80\n"
            "10,400,-120\n"
        ).encode("utf-8")
        df, _ = P.extrair_solartron_eis(csv_bytes)
        assert df["Z_real"].tolist() == pytest.approx([100.0 * fator_esperado, 200.0 * fator_esperado, 400.0 * fator_esperado], rel=1e-9)
        assert df["Z_imag"].tolist() == pytest.approx([-50.0 * fator_esperado, -80.0 * fator_esperado, -120.0 * fator_esperado], rel=1e-9)


# ==============================================================================
# ITEM 3: addons/addon_lote_amostras.py — _gerar_zip, desambiguação e assinatura
# ==============================================================================
class TestItem3LoteZipESeguranca:
    def test_assinatura_zip_sensivel_a_visual_saidas_parametros_limite_e_grupos(self):
        tec = L.normalizar_spec_lote(
            {
                "id": "demo",
                "rotulo": "Demo",
                "tecnica_resultados": "Demo",
                "extensoes": [".dat"],
                "palavras_chave": ["demo"],
                "saidas": [{"id": "s1", "rotulo": "S1"}, {"id": "s2", "rotulo": "S2"}],
                "saidas_padrao": ["s1"],
                "parametros_padrao": {"p": 1.0},
                "parsear": lambda b, n, o, p: None,
                "calcular": lambda g, p: [],
            }
        )
        tecnicas = {"demo": tec}
        base_args = dict(
            preset_id="sidebar_global",
            pal_sel="_preset_",
            cfg_efetivo=_cfg_padrao(),
            concluido_em="2026-12-07T12:00:00",
            tecnicas=tecnicas,
            saidas={"demo": ["s1"]},
            parametros={"demo": {"p": 1.0}},
            max_itens_zip=30,
            graficos_cfg={"1": {"titulo": "G1", "rotulos": {"A": "Amostra A"}}},
        )
        ref = lote_ui._calcular_assinatura_zip(**base_args)

        assert ref != lote_ui._calcular_assinatura_zip(**{**base_args, "cfg_efetivo": _cfg_padrao(fig_w=9.2)})
        assert ref != lote_ui._calcular_assinatura_zip(**{**base_args, "cfg_efetivo": _cfg_padrao(transparent_bg=True)})
        assert ref != lote_ui._calcular_assinatura_zip(**{**base_args, "saidas": {"demo": ["s1", "s2"]}})
        assert ref != lote_ui._calcular_assinatura_zip(**{**base_args, "parametros": {"demo": {"p": 2.5}}})
        assert ref != lote_ui._calcular_assinatura_zip(**{**base_args, "max_itens_zip": 10})
        assert ref != lote_ui._calcular_assinatura_zip(**{**base_args, "graficos_cfg": {"1": {"titulo": "Novo"}}})

    def test_gerar_zip_desambigua_colisoes_e_fecha_recursos_em_falha(self, monkeypatch):
        plt.close("all")
        R.limpar(tudo=True)
        estado_fake: Dict[str, Any] = {}
        avisos_ui: List[str] = []
        estado_barra = {"emptied": False}

        class _FakeBarra:
            def progress(self, *a, **kw):
                return None

            def empty(self):
                estado_barra["emptied"] = True

        monkeypatch.setattr(lote_ui.st, "session_state", estado_fake)
        monkeypatch.setattr(lote_ui.st, "progress", lambda *a, **kw: _FakeBarra())
        monkeypatch.setattr(lote_ui, "msg_aviso", lambda msg: avisos_ui.append(msg))
        monkeypatch.setattr(R.st, "session_state", estado_fake)

        def _parsear(b, n, o, p):
            return pd.DataFrame({"x": [0.0, 1.0], "y": [1.0, 2.0]})

        def _calcular(g, p):
            return [L.SubResultado(sufixo="", metricas={"m": 1.0}, dados={"df": g[0].dados})]

        def _gerar_fig(sub, sid, cfg):
            fig, ax = plt.subplots()
            ax.plot(sub.dados["df"]["x"], sub.dados["df"]["y"])
            return fig

        tec = L.normalizar_spec_lote(
            {
                "id": "demo",
                "rotulo": "Demo",
                "tecnica_resultados": "Demo",
                "extensoes": [".dat"],
                "palavras_chave": ["demo"],
                "saidas": [{"id": "curva", "rotulo": "Curva"}],
                "saidas_padrao": ["curva"],
                "parsear": _parsear,
                "calcular": _calcular,
                "gerar_saida": _gerar_fig,
            }
        )
        tecnicas = {"demo": tec}
        # Amostras distintas que normalizam para o mesmo _nome_seguro ("S1_A")
        linhas = [
            L.LinhaPlano(arquivo="a1.dat", hash="h1", amostra="S1/A", tecnica="demo", status=L.OK),
            L.LinhaPlano(arquivo="a2.dat", hash="h2", amostra="S1 A", tecnica="demo", status=L.OK),
        ]
        itens = [
            L.ItemProcessado(amostra="S1/A", tecnica="demo", arquivos=["a1.dat"], status=L.OK),
            L.ItemProcessado(amostra="S1 A", tecnica="demo", arquivos=["a2.dat"], status=L.OK),
        ]
        arquivos = {
            ("a1.dat", "h1"): _FakeUpload("a1.dat", b"x,y\n0,1\n1,2\n"),
            ("a2.dat", "h2"): _FakeUpload("a2.dat", b"x,y\n0,2\n1,4\n"),
        }

        try:
            lote_ui._gerar_zip(
                itens,
                {},
                linhas,
                tecnicas,
                arquivos,
                {},
                {"demo": ["curva"]},
                P.OpcoesParser(),
                _cfg_padrao(),
            )
            assert estado_barra["emptied"] is True
            assert plt.get_fignums() == []
            zip_bytes, _ = estado_fake["lote_zip"]
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                nomes = zf.namelist()
                figs = [n for n in nomes if n.startswith("figuras/")]
                assert len(figs) == 2
                assert len(set(figs)) == 2
                manifesto = json.loads(zf.read("MANIFEST.json").decode("utf-8"))
                assert manifesto["arquivos"].count(figs[0]) == 1
                assert manifesto["arquivos"].count(figs[1]) == 1

            # Agora força erro logo após tec.gerar_saida (entre gerar_saida e adicionar_figura)
            estado_barra["emptied"] = False

            def _quebrar_nome(amostra, sufixo=""):
                raise RuntimeError("falha apos gerar fig")

            monkeypatch.setattr(L, "nome_registro", _quebrar_nome)
            lote_ui._gerar_zip(
                itens[:1],
                {},
                linhas,
                tecnicas,
                arquivos,
                {},
                {"demo": ["curva"]},
                P.OpcoesParser(),
                _cfg_padrao(),
            )
            assert estado_barra["emptied"] is True
            assert plt.get_fignums() == []
            assert any("apresentaram aviso" in a for a in avisos_ui)
            zip_aviso_bytes, _ = estado_fake["lote_zip"]
            with zipfile.ZipFile(io.BytesIO(zip_aviso_bytes), "r") as zf_av:
                manif_av = json.loads(zf_av.read("MANIFEST.json").decode("utf-8"))
                assert any("falha apos gerar fig" in a for a in manif_av["avisos"])
                assert "falha apos gerar fig" in zf_av.read("LEIAME.txt").decode("utf-8")

            # Força exceção fatal em adicionar_csv para garantir que barra.empty() e Pacote.fechar() rodam
            estado_barra["emptied"] = False
            pacotes_abertos: List[PE.PacoteExportacaoZip] = []
            orig_init = PE.PacoteExportacaoZip.__init__

            def _spy_init(self, *a, **kw):
                orig_init(self, *a, **kw)
                pacotes_abertos.append(self)

            monkeypatch.setattr(PE.PacoteExportacaoZip, "__init__", _spy_init)
            monkeypatch.setattr(PE.PacoteExportacaoZip, "adicionar_csv", lambda *a, **kw: (_ for _ in ()).throw(IOError("erro csv")))
            with pytest.raises(IOError, match="erro csv"):
                lote_ui._gerar_zip(
                    itens[:1],
                    {},
                    linhas,
                    tecnicas,
                    arquivos,
                    {},
                    {"demo": ["curva"]},
                    P.OpcoesParser(),
                    _cfg_padrao(),
                    df_relatorio=pd.DataFrame({"a": [1]}),
                )
            assert estado_barra["emptied"] is True
            assert pacotes_abertos and pacotes_abertos[-1]._finalizado is True
            assert pacotes_abertos[-1].zipfile.fp is None
            assert plt.get_fignums() == []
        finally:
            R.limpar(tudo=True)
            plt.close("all")


# ==============================================================================
# ITEM 4: core/lote.py + addons/addon_lote_amostras.py — falha parcial em réplicas
# ==============================================================================
class TestItem4FalhaParcialReplicas:
    def test_replica_quebrada_excluida_de_item_arquivos_e_calcular_subs(self, monkeypatch):
        R.limpar(tudo=True)
        estado_fake: Dict[str, Any] = {}
        monkeypatch.setattr(R.st, "session_state", estado_fake)

        def _parsear(conteudo: bytes, nome: str, opcoes: Any, params: Any):
            if b"CORROMPIDO" in conteudo:
                raise ValueError(f"Arquivo '{nome}' corrompido")
            return pd.read_csv(io.BytesIO(conteudo))

        def _calcular(grupo: List[L.ArquivoParseado], params: Any):
            media_y = float(np.mean([g.dados["y"].mean() for g in grupo]))
            return [L.SubResultado(sufixo="", metricas={"media_y": media_y}, dados={"n_arqs": len(grupo)})]

        tec = L.normalizar_spec_lote(
            {
                "id": "demo",
                "rotulo": "Demo",
                "tecnica_resultados": "Demo",
                "extensoes": [".csv"],
                "palavras_chave": ["demo"],
                "saidas": [{"id": "s1", "rotulo": "S1"}],
                "saidas_padrao": ["s1"],
                "parsear": _parsear,
                "calcular": _calcular,
            }
        )
        tecnicas = {"demo": tec}
        linhas = [
            L.LinhaPlano(arquivo="rep1_ok.csv", hash="h1", amostra="A1", tecnica="demo"),
            L.LinhaPlano(arquivo="rep2_bad.csv", hash="h2", amostra="A1", tecnica="demo"),
        ]
        arquivos = {
            ("rep1_ok.csv", "h1"): _FakeUpload("rep1_ok.csv", b"x,y\n0,2\n1,4\n"),
            ("rep2_bad.csv", "h2"): _FakeUpload("rep2_bad.csv", b"CORROMPIDO"),
        }
        try:
            res = L.processar_lote(
                linhas,
                tecnicas,
                lambda l: arquivos[l.chave].getvalue(),
                registro=R,
            )
            assert len(res.itens) == 1
            item = res.itens[0]
            assert item.status == L.OK
            assert item.arquivos == ["rep1_ok.csv"]
            assert linhas[0].status == L.OK
            assert linhas[1].status == L.ERRO

            subs = lote_ui._calcular_subs_item(item, linhas, tecnicas, arquivos, {}, P.OpcoesParser())
            assert len(subs) == 1
            assert subs[0].metricas["media_y"] == pytest.approx(3.0)

            # Mesmo se `item.arquivos` antigo ainda contivesse o arquivo marcado como ERRO, _calcular_subs_item filtra
            item_legado = L.ItemProcessado(
                amostra="A1",
                tecnica="demo",
                arquivos=["rep1_ok.csv", "rep2_bad.csv"],
                status=L.OK,
            )
            subs_leg = lote_ui._calcular_subs_item(item_legado, linhas, tecnicas, arquivos, {}, P.OpcoesParser())
            assert subs_leg[0].metricas["media_y"] == pytest.approx(3.0)
        finally:
            R.limpar(tudo=True)


# ==============================================================================
# ITEM 5: core/lote_tecnicas.py — isolamento em construir_tecnicas
# ==============================================================================
class TestItem5ConstruirTecnicasIsolado:
    def test_addon_quebrado_nao_derruba_construir_tecnicas(self, monkeypatch):
        real_modulo_addon = LT._modulo_addon

        def _fake_modulo_addon(stem: str):
            if stem == "addon_iv_dc":
                raise SyntaxError("erro de sintaxe simulado em addon_iv_dc")
            return real_modulo_addon(stem)

        monkeypatch.setattr(LT, "_modulo_addon", _fake_modulo_addon)
        catalogo = LT.construir_tecnicas()
        assert "iv" not in catalogo
        assert "it" in catalogo
        assert "uvvis" in catalogo


# ==============================================================================
# ITEM 6: core/parsers.py — rejeição de bool e não-finitos
# ==============================================================================
class TestItem6ParsersBoolEInf:
    @pytest.mark.parametrize("token", [True, False, np.bool_(True), np.bool_(False)])
    def test_converter_token_float_rejeita_booleanos(self, token):
        assert np.isnan(P.converter_token_float(token))
        assert np.isnan(P.converter_token_float(token, decimal="."))
        assert np.isnan(P.converter_token_float(token, decimal=","))

    @pytest.mark.parametrize(
        "token",
        ["+inf", "-inf", "inf", "INF", "infinity", "+infinity", "-Infinity", "1e400", "-1e400", "1,0e400"],
    )
    @pytest.mark.parametrize("decimal", ["auto", ".", ","])
    def test_converter_token_float_converte_inf_e_overflow_para_nan(self, token: str, decimal: str):
        assert np.isnan(P.converter_token_float(token, decimal=decimal))

    def test_converter_serie_float_trata_bool_e_inf_e_objeto_misto(self):
        s_bool = pd.Series([True, False, True])
        r_bool = P.converter_serie_float(s_bool)
        assert r_bool.dtype == np.float64
        assert r_bool.isna().all()

        s_num_inf = pd.Series([1.5, float("inf"), float("-inf"), np.nan])
        r_num = P.converter_serie_float(s_num_inf)
        assert r_num.iloc[0] == pytest.approx(1.5)
        assert r_num.iloc[1:].isna().all()

        # Coluna object misturando bool e int (em Python True == 1) não deve confundir cache
        s_misto = pd.Series([True, 1, False, 0, "+inf", "2,5"], dtype=object)
        r_misto = P.converter_serie_float(s_misto, decimal=",")
        assert np.isnan(r_misto.iloc[0])
        assert r_misto.iloc[1] == pytest.approx(1.0)
        assert np.isnan(r_misto.iloc[2])
        assert r_misto.iloc[3] == pytest.approx(0.0)
        assert np.isnan(r_misto.iloc[4])
        assert r_misto.iloc[5] == pytest.approx(2.5)


# ==============================================================================
# ITEM 7: core/resultados.py — desambiguação de colunas em para_dataframe
# ==============================================================================
class TestItem7ColunasUnicasResultados:
    def test_para_dataframe_desambigua_colisoes_consolidado_e_por_registro(self):
        R.limpar(tudo=True)
        try:
            # Colisão dentro da mesma técnica: 'R' (Ohm) vs 'R (Ohm)' sem unidade
            R.registrar("S1", "EIS", {"R": 10.0, "R (Ohm)": 99.0}, unidades={"R": "Ohm"})
            # Colisão entre técnicas/métricas contendo " · "
            R.registrar("S1", "A · B", {"C": 1.5})
            R.registrar("S1", "A", {"B · C": 2.5})
            # Segunda amostra com a mesma métrica mantém o mesmo mapeamento de coluna
            R.registrar("S2", "EIS", {"R": 20.0}, unidades={"R": "Ohm"})

            df_cons = R.para_dataframe("consolidado", incluir_unidades=True)
            assert list(df_cons.columns) == [
                "Amostra",
                "EIS · R (Ohm)",
                "EIS · R (Ohm) [2]",
                "A · B · C",
                "A · B · C [2]",
            ]
            row_s1 = df_cons[df_cons["Amostra"] == "S1"].iloc[0]
            assert row_s1["EIS · R (Ohm)"] == pytest.approx(10.0)
            assert row_s1["EIS · R (Ohm) [2]"] == pytest.approx(99.0)
            assert row_s1["A · B · C"] == pytest.approx(1.5)
            assert row_s1["A · B · C [2]"] == pytest.approx(2.5)
            row_s2 = df_cons[df_cons["Amostra"] == "S2"].iloc[0]
            assert row_s2["EIS · R (Ohm)"] == pytest.approx(20.0)

            df_reg = R.para_dataframe("por_registro", incluir_unidades=True)
            assert "R (Ohm)" in df_reg.columns and "R (Ohm) [2]" in df_reg.columns
            linha_eis_s1 = df_reg[(df_reg["Amostra"] == "S1") & (df_reg["Técnica"] == "EIS")].iloc[0]
            assert linha_eis_s1["R (Ohm)"] == pytest.approx(10.0)
            assert linha_eis_s1["R (Ohm) [2]"] == pytest.approx(99.0)

            # Colisão com incluir_unidades=False: mesma métrica com unidades diferentes
            R.registrar("S1", "IV", {"J": 12.0}, unidades={"J": "mA/cm2"})
            R.registrar("S2", "IV", {"J": 0.012}, unidades={"J": "A/m2"})
            df_sem_un = R.para_dataframe("consolidado", incluir_unidades=False)
            assert "IV · J" in df_sem_un.columns and "IV · J [2]" in df_sem_un.columns
        finally:
            R.limpar(tudo=True)


# ==============================================================================
# ITEM 8: addons/addon_relatorio_consolidado.py — _formatar_df_exibicao
# ==============================================================================
class TestItem8RelatorioFormatacaoEscalaPequena:
    def test_formatar_df_exibicao_preserva_escala_cientifica_e_trata_inf_nan(self):
        df = pd.DataFrame(
            {
                "Amostra": ["S1", "S2", "S3"],
                "I0 (A)": [1.23e-9, 5.5e-6, float("inf")],
                "Jsc (mA/cm²)": [12.34, float("-inf"), float("nan")],
                "Histerese": [True, False, True],
            }
        )
        fmt_br = rel._formatar_df_exibicao(df, usar_virgula=True)
        assert fmt_br["I0 (A)"].iloc[0] == "1,23e-09"
        assert fmt_br["I0 (A)"].iloc[1] == "5,50e-06"
        assert fmt_br["I0 (A)"].iloc[2] == "—"
        assert fmt_br["Jsc (mA/cm²)"].iloc[0] == "12,3400"
        assert fmt_br["Jsc (mA/cm²)"].iloc[1] == "—"
        assert fmt_br["Jsc (mA/cm²)"].iloc[2] == "—"
        assert fmt_br["Histerese"].tolist() == ["Sim", "Não", "Sim"]

        fmt_us = rel._formatar_df_exibicao(df, usar_virgula=False)
        assert fmt_us["I0 (A)"].iloc[0] == "1.23e-09"
        assert fmt_us["Jsc (mA/cm²)"].iloc[0] == "12.3400"


# ==============================================================================
# ITEM 9: addons/addon_montador_paineis.py — canais, dtypes, isolamento e fundo branco
# ==============================================================================
class TestItem9MontadorPaineisRobustez:
    def test_carregar_imagem_valida_canais_uint16_e_floats_nao_finitos(self):
        # 5 canais ou 2 canais devem falhar com ValueError claro
        with pytest.raises(ValueError, match="3 \\(RGB\\) ou 4 \\(RGBA\\)"):
            mp.carregar_imagem_para_array(np.zeros((10, 10, 5), dtype=np.uint8))
        with pytest.raises(ValueError, match="3 \\(RGB\\) ou 4 \\(RGBA\\)"):
            mp.carregar_imagem_para_array(np.zeros((10, 10, 2), dtype=np.uint8))

        # uint16 RGBA transparente deve escalar por 65535 (não 255!) compondo corretamente sobre branco
        rgba16_transp = np.zeros((4, 4, 4), dtype=np.uint16)  # alpha=0 -> fundo 100% branco (255, 255, 255)
        out_transp = mp.carregar_imagem_para_array(rgba16_transp)
        assert out_transp.dtype == np.uint8
        assert np.all(out_transp == 255)

        rgba16_preto = np.zeros((4, 4, 4), dtype=np.uint16)
        rgba16_preto[:, :, 3] = 65535  # alfa = 1.0, RGB = 0 -> preto (0, 0, 0)
        out_preto = mp.carregar_imagem_para_array(rgba16_preto)
        assert np.all(out_preto == 0)

        # uint16 RGB (meia escala ~32768 -> ~128)
        rgb16 = np.full((4, 4, 3), 32768, dtype=np.uint16)
        out_rgb16 = mp.carregar_imagem_para_array(rgb16)
        assert out_rgb16.dtype == np.uint8
        assert 126 <= int(out_rgb16[0, 0, 0]) <= 129

        # Float com NaN / inf / negativos vira finito em [0, 1]
        arr_flt = np.array([[[np.nan, np.inf, -np.inf]]], dtype=np.float32)
        out_flt = mp.carregar_imagem_para_array(arr_flt)
        assert np.all(np.isfinite(out_flt))
        assert out_flt.tolist() == [[[0.0, 1.0, 0.0]]]

    def test_render_corpo_isola_item_corrompido_e_forca_transparent_bg_false(self, monkeypatch):
        plt.close("all")
        estado_fake: Dict[str, Any] = {}
        avisos: List[str] = []
        downloads_cfg: List[Dict[str, Any]] = []

        class _DummyCol:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def markdown(self, *a, **kw):
                return None

            def caption(self, *a, **kw):
                return None

            def write(self, *a, **kw):
                return None

            def metric(self, *a, **kw):
                return None

            def image(self, raw, **kw):
                if raw == b"corrompido":
                    raise ValueError("imagem corrompida")

            def file_uploader(self, *a, **kw):
                return None

            def selectbox(self, label, options, index=0, **kw):
                return options[index]

            def checkbox(self, label, value=False, **kw):
                return value

            def number_input(self, label, value=0.0, **kw):
                return value

            def slider(self, label, value=0, **kw):
                return value

            def text_input(self, label, **kw):
                return ""

            def button(self, *a, **kw):
                return False

        from core import plotting as CP  # noqa: PLC0415

        dummy = _DummyCol()
        monkeypatch.setattr(mp.st, "session_state", estado_fake)
        monkeypatch.setattr(CP.st, "session_state", estado_fake)
        monkeypatch.setattr(mp.st, "columns", lambda spec: tuple(_DummyCol() for _ in range(len(spec) if isinstance(spec, (list, tuple)) else int(spec))))
        monkeypatch.setattr(mp.st, "expander", lambda *a, **kw: dummy)
        monkeypatch.setattr(mp.st, "markdown", dummy.markdown)
        monkeypatch.setattr(mp.st, "caption", dummy.caption)
        monkeypatch.setattr(mp.st, "checkbox", dummy.checkbox)
        monkeypatch.setattr(mp.st, "number_input", dummy.number_input)
        monkeypatch.setattr(mp.st, "pyplot", lambda *a, **kw: None)
        monkeypatch.setattr(mp, "msg_aviso", lambda m: avisos.append(m))
        monkeypatch.setattr(mp, "cabecalho_secao", lambda *a, **kw: None)
        monkeypatch.setitem(mp.executar_com_aviso_ui.__globals__, "msg_aviso", lambda m: avisos.append(m))
        monkeypatch.setattr(mp, "botao_download_figura", lambda fig, nome, cfg, key, **kw: downloads_cfg.append(dict(cfg)))

        # Caso 1: galeria com item corrompido não derruba _render_corpo (exibe aviso e permite botão de remover)
        estado_fake[CP.CHAVE_GALERIA_PAINEL] = [
            {"id": "fig_bad", "titulo": "Ruim", "png_bytes": b"corrompido", "largura_px": 0, "altura_px": 0}
        ]
        cfg_orig = _cfg_padrao(transparent_bg=True)
        mp._render_corpo(cfg_orig)
        assert avisos  # aviso amigável exibido por executar_com_aviso_ui
        assert cfg_orig["transparent_bg"] is True  # nunca mutado in-place
        assert plt.get_fignums() == []

        # Caso 2: imagem válida -> botao_download_figura recebe transparent_bg=False sem mutar cfg_orig
        buf = io.BytesIO()
        Image.new("RGB", (64, 48), color=(40, 80, 120)).save(buf, format="PNG")
        estado_fake[CP.CHAVE_GALERIA_PAINEL] = [
            {"id": "fig_ok", "titulo": "Boa", "png_bytes": buf.getvalue(), "largura_px": 64, "altura_px": 48}
        ]
        mp._decodificar_png_cacheado.clear()
        try:
            mp._render_corpo(cfg_orig)
            assert len(downloads_cfg) == 1
            assert downloads_cfg[0]["transparent_bg"] is False
            assert cfg_orig["transparent_bg"] is True
            assert plt.get_fignums() == []
        finally:
            mp._decodificar_png_cacheado.clear()


# ==============================================================================
# ITEM 10: core/lote.py — plano_de_json e plano_para_json
# ==============================================================================
class TestItem10PlanoJsonValidacaoESanitizacao:
    @pytest.mark.parametrize(
        "campo,valor_ruim",
        [
            ("parametros", {"iv_dc": 123}),
            ("parametros", {"iv_dc": ["nao_dict"]}),
            ("saidas_por_tecnica", {"iv_dc": "curva_nao_lista"}),
            ("saidas_por_tecnica", {"iv_dc": 99}),
        ],
    )
    def test_plano_de_json_levanta_valueerror_para_valores_internos_invalidos(self, campo: str, valor_ruim: Any):
        payload = json.dumps(
            {
                "tipo": L.TIPO_PLANO,
                "schema": L.SCHEMA_PLANO,
                "linhas": [],
                campo: valor_ruim,
            }
        )
        with pytest.raises(ValueError):
            L.plano_de_json(payload)

    def test_plano_para_json_sanitiza_nan_e_inf_em_json_estrito(self):
        plano = L.PlanoLote(
            linhas=[L.LinhaPlano(arquivo="a.dat", amostra="S1", tecnica="iv_dc")],
            saidas_por_tecnica={"iv_dc": ["curva"]},
            parametros={"iv_dc": {"x": float("nan"), "y": float("inf"), "z": [1.0, float("-inf")]}},
            opcoes={"limite": float("nan")},
        )
        texto = L.plano_para_json(plano)
        assert "NaN" not in texto
        assert "Infinity" not in texto
        carregado = json.loads(texto, parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(f"Constante não-RFC: {c}")))
        assert carregado["parametros"]["iv_dc"] == {"x": None, "y": None, "z": [1.0, None]}
        assert carregado["opcoes"] == {"limite": None}


# ==============================================================================
# ITEM 11: core/lote.py — media_de_subresultados e resolver_modulos_ativos
# ==============================================================================
class TestItem11MediaReplicasEOrdemFinita:
    def test_media_de_subresultados_preserva_metricas_e_unidades_de_replicas_posteriores(self):
        s1 = L.SubResultado(
            sufixo="",
            metricas={"a": 1.0, "so_rep1": "x"},
            unidades={"a": "V", "so_rep2": ""},
            meta={"arquivo": "r1.dat"},
        )
        s2 = L.SubResultado(
            sufixo="",
            metricas={"a": 3.0, "b_num": 10.0, "c_txt": "ok"},
            unidades={"a": "V", "so_rep2": "A", "b_num": "mA"},
            meta={"arquivo": "r2.dat"},
        )
        s3 = L.SubResultado(
            sufixo="",
            metricas={"a": 5.0, "b_num": 20.0},
            unidades={},
            meta={"arquivo": "r3.dat"},
        )
        med = L.media_de_subresultados([[s1], [s2], [s3]])
        assert len(med) == 1
        m = med[0]
        assert m.metricas["a"] == pytest.approx(3.0)
        assert m.metricas["b_num"] == pytest.approx(15.0)
        assert m.metricas["so_rep1"] == "x"
        assert m.metricas["c_txt"] == "ok"
        assert m.unidades["a"] == "V"
        assert m.unidades["b_num"] == "mA"
        assert m.unidades["so_rep2"] == "A"
        assert m.meta["desvio_padrao"]["b_num"] == pytest.approx(np.std([10.0, 20.0], ddof=1))

    def test_resolver_modulos_ativos_faz_fallback_de_ordem_nao_finita(self):
        def _spec(tid: str):
            return {
                "id": tid,
                "rotulo": f"Tec {tid}",
                "tecnica_resultados": tid,
                "extensoes": [".dat"],
                "palavras_chave": [tid],
                "saidas": [{"id": "s", "rotulo": "S"}],
                "saidas_padrao": ["s"],
                "parsear": lambda b, n, o, p: None,
                "calcular": lambda g, p: [],
            }

        m_nan = types.ModuleType("addons.fake_nan")
        m_nan.ORDER = float("nan")
        m_nan.get_batch_spec = lambda: _spec("t_nan")

        m_inf = types.ModuleType("addons.fake_inf")
        m_inf.ORDER = float("inf")
        m_inf.get_batch_spec = lambda: _spec("t_inf")

        m_bool = types.ModuleType("addons.fake_bool")
        m_bool.ORDER = True
        m_bool.get_batch_spec = lambda: _spec("t_bool")

        m_ok = types.ModuleType("addons.fake_ok")
        m_ok.ORDER = 10
        m_ok.get_batch_spec = lambda: _spec("t_ok")

        resolvidos = L.resolver_modulos_ativos(
            [
                m_nan,
                {"module": m_inf, "stem": "fake_inf", "order": float("-inf")},
                m_bool,
                m_ok,
            ]
        )
        ordens = {nome: ordem for nome, _m, ordem in resolvidos}
        assert ordens["addons.fake_nan"] == 500.0
        assert ordens["addons.fake_inf"] == 500.0
        assert ordens["addons.fake_bool"] == 500.0
        assert ordens["addons.fake_ok"] == 10.0

        catalogo, avisos = L.descobrir_tecnicas_lote([m_nan, m_inf, m_bool, m_ok])
        assert avisos == []
        assert list(catalogo.keys())[0] == "t_ok"
