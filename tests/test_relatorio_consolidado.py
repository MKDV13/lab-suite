# -*- coding: utf-8 -*-
"""
tests/test_relatorio_consolidado.py
Testes unitários da Onda 2 no Relatório Consolidado:
  - JSON estrito RFC 8259 (NaN/Infinity -> null) e preservação de auditoria em `core/resultados.py`
  - Correlação X × Y entre técnicas (pareamento, regressão OLS, log10, bordas e figura Origin)
  - Exportação `.xlsx` em memória com dependência opcional `openpyxl`
"""

import io
import json
import math
import sys
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from core import resultados as R  # noqa: E402
from addons import addon_relatorio_consolidado as rel  # noqa: E402


def _cfg_plot_padrao(**extras) -> dict:
    cfg = {
        "font_family": "sans-serif",
        "font_labels": 12,
        "font_ticks": 10,
        "font_legend": 10,
        "spine_lw": 1.1,
        "tick_dir": "in",
        "ticks_top_right": True,
        "minor_ticks": True,
        "grid_style": "Desativada (Padrão Origin)",
        "usar_virgula": True,
        "csv_br": False,
        "fig_w": 7.2,
        "fig_h": 5.0,
        "export_dpi": 300,
        "export_fmt": "PNG",
        "transparent_bg": False,
        "legend_mode": "interna",
    }
    cfg.update(extras)
    return cfg


class TestResultadosJsonOnda2:
    def test_exportar_json_converte_nan_e_infinito_para_null_rfc8259(self):
        R.limpar(tudo=True)
        try:
            R.registrar(
                "A1",
                R.TEC_IV,
                {
                    "sigma": 1.25,
                    "ruido_nan": float("nan"),
                    "inf_pos": float("inf"),
                    "inf_neg": float("-inf"),
                },
                unidades={"sigma": "S/m"},
                meta={"obs_inf": float("inf"), "lista": [1.0, float("nan")]},
                origem="addon_iv_dc",
            )
            # Força alteração com NaN para validar sanitização também em `alteracoes`
            R.registrar(
                "A1",
                R.TEC_IV,
                {
                    "sigma": 2.5,
                    "ruido_nan": float("nan"),
                    "inf_pos": 10.0,
                    "inf_neg": float("-inf"),
                },
                unidades={"sigma": "S/m"},
                meta={"obs_inf": float("nan"), "lista": [2.0, float("-inf")]},
                origem="addon_iv_dc",
            )

            texto = R.exportar_json(indent=2)
            assert "NaN" not in texto
            assert "Infinity" not in texto

            def _rejeitar_constante(tok: str):
                raise AssertionError(f"Token JSON não-estrito encontrado: {tok}")

            payload = json.loads(texto, parse_constant=_rejeitar_constante)
            rec = payload["registros"][0]
            assert rec["metricas"]["ruido_nan"] is None
            assert rec["metricas"]["inf_pos"] == 10.0
            assert rec["metricas"]["inf_neg"] is None
            assert rec["meta"]["obs_inf"] is None
            assert rec["meta"]["lista"] == [2.0, None]
            assert rec["alteracoes"]["inf_pos"] == [None, 10.0]

            R.limpar(tudo=True)
            cont = R.importar_json(texto, substituir_tudo=True)
            assert cont == {R.NOVO: 1, R.ATUALIZADO: 0, R.INALTERADO: 0}
            obtido = R.obter("A1", R.TEC_IV)
            assert obtido is not None
            assert obtido.metricas["ruido_nan"] is None
            assert obtido.metricas["inf_neg"] is None
        finally:
            R.limpar(tudo=True)

    def test_importar_json_preserva_auditoria_e_aceita_payload_legado(self):
        R.limpar(tudo=True)
        try:
            payload_auditado = {
                "schema": R.SCHEMA,
                "exportado_em": "2026-01-10T10:00:00",
                "registros": [
                    {
                        "amostra": "P3HT_01",
                        "tecnica": R.TEC_EIS,
                        "metricas": {"Rct": 1200.0, "sigma": 0.004},
                        "unidades": {"Rct": "Ω", "sigma": "S/m"},
                        "meta": {"arquivo": "p3ht_01.z"},
                        "origem": "addon_eis_solartron",
                        "criado_em": "2026-01-01T08:30:00",
                        "atualizado_em": "2026-01-05T14:45:12",
                        "revisao": 4,
                        "alteracoes": {"Rct": [1500.0, 1200.0]},
                    }
                ],
            }
            cont = R.importar_json(json.dumps(payload_auditado), substituir_tudo=True)
            assert cont == {R.NOVO: 1, R.ATUALIZADO: 0, R.INALTERADO: 0}

            rec = R.obter("P3HT_01", R.TEC_EIS)
            assert rec is not None
            assert rec.criado_em == "2026-01-01T08:30:00"
            assert rec.atualizado_em == "2026-01-05T14:45:12"
            assert rec.revisao == 4
            assert rec.alteracoes == {"Rct": (1500.0, 1200.0)}

            # Reimportar o mesmo JSON deve ser idempotente (sem mudar versao nem revisao)
            ver_antes = R.versao()
            cont_rep = R.importar_json(json.dumps(payload_auditado), substituir_tudo=False)
            assert cont_rep == {R.NOVO: 0, R.ATUALIZADO: 0, R.INALTERADO: 1}
            assert R.versao() == ver_antes
            assert R.obter("P3HT_01", R.TEC_EIS).revisao == 4

            # Payload legado sem campos de auditoria continua funcionando com fallback seguro
            payload_legado = {
                "schema": R.SCHEMA,
                "registros": [
                    {
                        "amostra": "LEG_01",
                        "tecnica": R.TEC_IV,
                        "metricas": {"sigma": 0.01},
                    }
                ],
            }
            cont_leg = R.importar_json(json.dumps(payload_legado), substituir_tudo=True)
            assert cont_leg == {R.NOVO: 1, R.ATUALIZADO: 0, R.INALTERADO: 0}
            rec_leg = R.obter("LEG_01", R.TEC_IV)
            assert rec_leg is not None
            assert rec_leg.revisao == 1
            assert rec_leg.alteracoes == {}
        finally:
            R.limpar(tudo=True)


class TestCorrelacaoConsolidado:
    def test_colunas_numericas_exclui_texto_e_booleanos(self):
        df = pd.DataFrame(
            {
                "Amostra": ["S1", "S2", "S3"],
                "I×V · sigma (S/m)": [1e-4, 2e-4, 3e-4],
                "I×V · histerese": [True, False, True],
                "I×V · flag_obj": pd.Series([True, None, False], dtype=object),
                "UV-Vis · regime": ["direto", "indireto", "direto"],
                "EIS · tudo_nan": [np.nan, np.nan, np.nan],
                "EIS · Rct (Ω)": [100.0, np.nan, 300.0],
            }
        )
        cols = rel.colunas_numericas_correlacao(df)
        assert cols == ["I×V · sigma (S/m)", "EIS · Rct (Ω)"]
        assert rel.colunas_numericas_correlacao(pd.DataFrame()) == []

    def test_pareamento_e_regressao_linear_exata_e_escala_pequena(self):
        df = pd.DataFrame(
            {
                "Amostra": ["S1", "S2", "S3", "S4", "S5"],
                "I×V · x": [1.0, 2.0, 3.0, np.nan, 4.0],
                "EIS · y": [3.0, 5.0, 7.0, 9.0, float("inf")],
            }
        )
        res_corr = rel.calcular_correlacao_xy(df, "I×V · x", "EIS · y")
        assert res_corr["n"] == 3
        assert res_corr["resumo_filtro"]["n_descartados_nan"] == 2
        assert res_corr["valido_regressao"] is True
        assert res_corr["slope"] == pytest.approx(2.0, rel=1e-9)
        assert res_corr["intercept"] == pytest.approx(1.0, rel=1e-9)
        assert res_corr["r"] == pytest.approx(1.0, rel=1e-9)
        assert res_corr["r2"] == pytest.approx(1.0, rel=1e-9)
        assert res_corr["p_valor"] == pytest.approx(0.0, abs=1e-8)

        # Escala científica pequena (1e-12) não deve ser tratada como variância nula
        df_peq = pd.DataFrame(
            {
                "Amostra": ["A", "B", "C"],
                "T1 · cond": [1e-12, 2e-12, 3e-12],
                "T2 · resp": [10.0, 20.0, 30.0],
            }
        )
        res_peq = rel.calcular_correlacao_xy(df_peq, "T1 · cond", "T2 · resp")
        assert res_peq["valido_regressao"] is True
        assert res_peq["r2"] == pytest.approx(1.0, rel=1e-9)

    def test_correlacao_log10_descarta_nao_positivos_e_recupera_lei_de_potencia(self):
        # y = 10 * x^2 -> log10(y) = 2 * log10(x) + 1
        df = pd.DataFrame(
            {
                "Amostra": ["S0", "S1", "S2", "S3", "Sneg"],
                "X": [0.0, 1.0, 10.0, 100.0, -5.0],
                "Y": [1.0, 10.0, 1000.0, 100000.0, 250.0],
            }
        )
        res_log = rel.calcular_correlacao_xy(df, "X", "Y", log_x=True, log_y=True)
        assert res_log["n"] == 3
        assert res_log["resumo_filtro"]["n_descartados_log"] == 2
        assert res_log["valido_regressao"] is True
        assert res_log["slope"] == pytest.approx(2.0, rel=1e-9)
        assert res_log["intercept"] == pytest.approx(1.0, rel=1e-9)
        assert res_log["r2"] == pytest.approx(1.0, rel=1e-9)

    def test_bordas_regressao_menos_de_dois_pontos_e_variancia_zero(self):
        # n = 0
        df_vazio = pd.DataFrame({"Amostra": ["A"], "X": [np.nan], "Y": [1.0]})
        c0 = rel.calcular_correlacao_xy(df_vazio, "X", "Y")
        assert c0["n"] == 0
        assert c0["valido_regressao"] is False
        assert math.isnan(c0["r2"]) and math.isnan(c0["slope"])

        # n = 1
        df_um = pd.DataFrame({"Amostra": ["A"], "X": [2.0], "Y": [4.0]})
        c1 = rel.calcular_correlacao_xy(df_um, "X", "Y")
        assert c1["n"] == 1
        assert c1["valido_regressao"] is False
        assert math.isnan(c1["r2"]) and math.isnan(c1["r"])

        # Variância zero em X
        df_vx0 = pd.DataFrame({"Amostra": ["A", "B", "C"], "X": [5.0, 5.0, 5.0], "Y": [1.0, 2.0, 3.0]})
        cvx = rel.calcular_correlacao_xy(df_vx0, "X", "Y")
        assert cvx["n"] == 3
        assert cvx["valido_regressao"] is False
        assert math.isnan(cvx["slope"]) and math.isnan(cvx["r2"])

        # Variância zero em Y
        df_vy0 = pd.DataFrame({"Amostra": ["A", "B", "C"], "X": [1.0, 2.0, 3.0], "Y": [7.0, 7.0, 7.0]})
        cvy = rel.calcular_correlacao_xy(df_vy0, "X", "Y")
        assert cvy["n"] == 3
        assert cvy["valido_regressao"] is False
        assert math.isnan(cvy["slope"]) and math.isnan(cvy["r2"])

    def test_plotar_correlacao_xy_fundo_branco_modos_legenda_e_fechamento(self):
        df = pd.DataFrame(
            {
                "Amostra": ["A1", "A2", "A3", "A4"],
                "I×V · sigma (S/m)": [1.0, 2.0, 4.0, 8.0],
                "UV-Vis · Eg (eV)": [2.1, 2.5, 2.9, 3.3],
            }
        )
        corr = rel.calcular_correlacao_xy(df, "I×V · sigma (S/m)", "UV-Vis · Eg (eV)", log_x=True)
        cfg_orig = _cfg_plot_padrao(legend_mode="fora_direita")
        snapshot_cfg = dict(cfg_orig)

        fig = rel.plotar_correlacao_xy(corr, cfg_orig, titulo="Correlação Teste")
        try:
            assert cfg_orig == snapshot_cfg
            assert fig.patch.get_facecolor()[:3] == (1.0, 1.0, 1.0)
            ax = fig.axes[0]
            assert ax.get_facecolor()[:3] == (1.0, 1.0, 1.0)
            assert ax.get_xscale() == "log"
            assert ax.get_yscale() == "linear"
            assert ax.get_legend() is not None
        finally:
            plt.close(fig)

        # Modo ocultar remove legenda do eixo e não vaza figuras
        fig_oculto = rel.plotar_correlacao_xy(corr, _cfg_plot_padrao(legend_mode="ocultar"))
        try:
            assert fig_oculto.axes[0].get_legend() is None
        finally:
            plt.close(fig_oculto)

        # Caso degenerado n=0 também fecha sem vazar
        corr_vazio = rel.calcular_correlacao_xy(
            pd.DataFrame({"Amostra": ["A"], "X": [np.nan], "Y": [1.0]}),
            "X",
            "Y",
        )
        fig_vazio = rel.plotar_correlacao_xy(corr_vazio, _cfg_plot_padrao())
        plt.close(fig_vazio)

        assert plt.get_fignums() == []


class TestExportacaoXlsxConsolidado:
    def _dados_exemplo(self):
        R.limpar(tudo=True)
        R.registrar(
            "A1",
            R.TEC_IV,
            {"sigma": 1.2e-4, "R2": 0.999, "quebrado": float("nan")},
            unidades={"sigma": "S/m"},
            meta={"arquivo": "a1_iv.dat", "nota_inf": float("inf")},
            origem="addon_iv_dc",
        )
        R.registrar(
            "A1",
            R.TEC_UVVIS,
            {"Eg": 2.45},
            unidades={"Eg": "eV"},
            meta={"arquivo": "a1_uv.csv"},
            origem="addon_uvvis",
        )
        df_cons = R.para_dataframe("consolidado")
        df_reg = R.para_dataframe("por_registro")
        df_longo = R.para_dataframe("longo")
        regs = R.listar()
        return df_cons, df_reg, df_longo, regs

    def test_sem_openpyxl_levanta_importerror_orientativo(self, monkeypatch):
        real_find_spec = rel.importlib.util.find_spec
        monkeypatch.setattr(
            rel.importlib.util,
            "find_spec",
            lambda name, *a, **kw: None if name == "openpyxl" else real_find_spec(name, *a, **kw),
        )
        assert rel.openpyxl_disponivel() is False

        df_cons, df_reg, df_longo, regs = self._dados_exemplo()
        try:
            with pytest.raises(ImportError, match="pip install openpyxl"):
                rel.gerar_relatorio_xlsx(df_cons, df_reg, df_longo, regs)
        finally:
            R.limpar(tudo=True)

    def test_gerar_relatorio_xlsx_com_stub_valida_abas_freeze_e_valores(self, monkeypatch):
        class _DummyColDim:
            def __init__(self):
                self.width = None

        class _DummyRowDim:
            def __init__(self):
                self.height = None

        class _DummyCell:
            def __init__(self, value=None):
                self.value = value
                self.font = None
                self.fill = None
                self.alignment = None
                self.border = None
                self.number_format = "General"

        class _DummyWorksheet:
            def __init__(self, title):
                self.title = title
                self.freeze_panes = None
                self.cells = {}
                self.column_dimensions = {}
                self.row_dimensions = {}
                self.auto_filter = types.SimpleNamespace(ref=None)

            def cell(self, row, column, value=None):
                c = self.cells.get((row, column))
                if c is None:
                    c = _DummyCell(value)
                    self.cells[(row, column)] = c
                elif value is not None:
                    c.value = value
                return c

            def __getitem__(self, key):
                # Usado por ws.column_dimensions[col_letter] e ws.row_dimensions[idx]
                return None

        class _DimMap(dict):
            def __init__(self, factory):
                super().__init__()
                self._factory = factory

            def __missing__(self, key):
                val = self._factory()
                self[key] = val
                return val

        class _DummyWorkbook:
            def __init__(self):
                self.sheets = [_DummyWorksheet("Sheet")]

            @property
            def active(self):
                return self.sheets[0] if self.sheets else None

            def remove(self, ws):
                self.sheets.remove(ws)

            def create_sheet(self, title):
                ws = _DummyWorksheet(title)
                ws.column_dimensions = _DimMap(_DummyColDim)
                ws.row_dimensions = _DimMap(_DummyRowDim)
                self.sheets.append(ws)
                return ws

            def save(self, buf):
                buf.write(b"PK\x03\x04STUB_XLSX")

        capturado = {}

        def _make_wb():
            wb = _DummyWorkbook()
            capturado["wb"] = wb
            return wb

        fake_openpyxl = types.ModuleType("openpyxl")
        fake_openpyxl.Workbook = _make_wb

        fake_styles = types.ModuleType("openpyxl.styles")
        for cls_name in ("Alignment", "Border", "Font", "PatternFill", "Side"):
            setattr(fake_styles, cls_name, type(cls_name, (), {"__init__": lambda self, **kw: self.__dict__.update(kw)}))

        fake_utils = types.ModuleType("openpyxl.utils")
        fake_utils.get_column_letter = lambda idx: chr(64 + idx) if idx <= 26 else f"A{idx}"

        monkeypatch.setitem(sys.modules, "openpyxl", fake_openpyxl)
        monkeypatch.setitem(sys.modules, "openpyxl.styles", fake_styles)
        monkeypatch.setitem(sys.modules, "openpyxl.utils", fake_utils)

        real_find_spec = rel.importlib.util.find_spec
        monkeypatch.setattr(
            rel.importlib.util,
            "find_spec",
            lambda name, *a, **kw: object() if name == "openpyxl" else real_find_spec(name, *a, **kw),
        )

        df_cons, df_reg, df_longo, regs = self._dados_exemplo()
        try:
            raw = rel.gerar_relatorio_xlsx(df_cons, df_reg, df_longo, regs)
            assert raw.startswith(b"PK\x03\x04")
            wb = capturado["wb"]
            assert [s.title for s in wb.sheets] == ["Consolidado", "Por Registro", "Longo", "Auditoria"]

            ws_cons = wb.sheets[0]
            assert ws_cons.freeze_panes == "A2"
            assert ws_cons.cells[(1, 1)].font.bold is True
            assert ws_cons.column_dimensions["A"].width >= 10
            # Verifica preservação numérica e conversão de NaN -> None
            headers_cons = [ws_cons.cells[(1, c)].value for c in range(1, len(df_cons.columns) + 1)]
            col_sigma = headers_cons.index("I×V · sigma (S/m)") + 1
            col_nan = headers_cons.index("I×V · quebrado") + 1
            assert ws_cons.cells[(2, col_sigma)].value == pytest.approx(1.2e-4)
            assert ws_cons.cells[(2, col_sigma)].number_format == "0.000E+00"
            assert ws_cons.cells[(2, col_nan)].value is None

            # Verifica que Auditoria sanitizou `inf` para `null` no JSON de metadados
            ws_aud = wb.sheets[3]
            headers_aud = [ws_aud.cells[(1, c)].value for c in range(1, 10)]
            col_meta = headers_aud.index("Metadados (JSON)") + 1
            meta_txt = ws_aud.cells[(2, col_meta)].value
            assert "Infinity" not in meta_txt and "NaN" not in meta_txt
            assert json.loads(meta_txt)["nota_inf"] is None
        finally:
            R.limpar(tudo=True)

    def test_gerar_relatorio_xlsx_com_openpyxl_real_quando_instalado(self):
        openpyxl = pytest.importorskip("openpyxl")
        df_cons, df_reg, df_longo, regs = self._dados_exemplo()
        try:
            raw = rel.gerar_relatorio_xlsx(df_cons, df_reg, df_longo, regs)
            wb = openpyxl.load_workbook(io.BytesIO(raw))
            assert wb.sheetnames == ["Consolidado", "Por Registro", "Longo", "Auditoria"]
            ws = wb["Consolidado"]
            assert ws.freeze_panes == "A2"
            headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
            assert "Amostra" in headers
            col_nan = headers.index("I×V · quebrado") + 1
            assert ws.cell(row=2, column=col_nan).value is None
        finally:
            R.limpar(tudo=True)


class TestCallbacksSemRerunRelatorio:
    def test_ast_relatorio_sem_st_rerun_e_camada1_mais_batch_specs_livres_de_st(self):
        import ast
        import importlib
        import inspect

        caminho_rel = Path(rel.__file__)
        tree_rel = ast.parse(caminho_rel.read_text(encoding="utf-8"), filename=str(caminho_rel))
        reruns_ou_sidebar = [
            (node.attr, node.lineno)
            for node in ast.walk(tree_rel)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "st"
            and node.attr in ("rerun", "sidebar")
        ]
        assert reruns_ou_sidebar == [], (
            f"addon_relatorio_consolidado.py não deve usar st.rerun/st.sidebar: {reruns_ou_sidebar}"
        )

        for nome_fn in (
            "_validar_codigo_extensao",
            "_carregar_extensoes",
            "colunas_numericas_correlacao",
            "parear_metricas_correlacao",
            "calcular_correlacao_xy",
            "montar_tabela_pares_correlacao",
            "plotar_correlacao_xy",
            "openpyxl_disponivel",
            "montar_tabela_auditoria",
            "gerar_relatorio_xlsx",
            "_chave_corr_opcoes",
            "_formatar_kpi_valor",
            "_formatar_df_exibicao",
        ):
            fn = getattr(rel, nome_fn)
            tree_fn = ast.parse(inspect.getsource(fn))
            hits = [
                n.attr
                for n in ast.walk(tree_fn)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
            ]
            assert hits == [], f"addon_relatorio_consolidado.{nome_fn} referenciou st.*: {hits}"

        # Garantia adicional: get_batch_spec() e callbacks dos add-ons analíticos oficiais livres de st.*
        import app as app_mod

        for info in app_mod._importar_addons(RAIZ_PROJETO / "addons")[0]:
            mod = info["module"]
            if not hasattr(mod, "get_batch_spec"):
                continue
            spec = mod.get_batch_spec()
            fns = [
                mod.get_batch_spec,
                spec.parsear,
                spec.calcular,
                spec.gerar_saida,
                spec.gerar_figura_grupo,
                spec.preparar_subs_exibicao,
                spec.exportar_zip_extra,
            ]
            for fn in [f for f in fns if callable(f)]:
                tree_fn = ast.parse(inspect.getsource(fn))
                hits = [
                    n.attr
                    for n in ast.walk(tree_fn)
                    if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
                ]
                assert hits == [], f"{info['filename']}.{fn.__name__} referenciou st.*: {hits}"

    def test_callbacks_relatorio_sincroniza_importa_renomeia_e_limpa_sem_rerun(self, monkeypatch):
        monkeypatch.setattr(
            rel.st,
            "rerun",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("st.rerun não deve ser chamado")),
        )
        R.limpar(tudo=True)
        try:
            R.registrar("S1", R.TEC_IV, {"sigma": 1.0}, origem="addon_iv_dc")
            estado: dict = {"rel_versao_vista": 0, "rel_filt_amostras": ["S1", "Fantasma"]}

            rel._ao_sincronizar_relatorio(estado=estado)
            assert estado["rel_versao_vista"] == R.versao()
            assert estado["rel_filt_amostras"] == ["S1"]

            # Renomear atualiza registro, versão vista e filtros
            estado["rel_ren_orig"] = "S1"
            estado["rel_ren_novo"] = "S1_Renomeada"
            rel._ao_renomear_amostra_relatorio(estado=estado)
            assert R.obter("S1_Renomeada", R.TEC_IV) is not None
            assert R.obter("S1", R.TEC_IV) is None
            assert estado["rel_versao_vista"] == R.versao()
            assert estado["rel_ren_orig"] == "S1_Renomeada"
            assert estado["rel_filt_amostras"] == ["S1_Renomeada"]

            # Erro de renomeação capturado em _rel_msg_ren_err sem rerun
            estado["rel_ren_novo"] = "   "
            rel._ao_renomear_amostra_relatorio(estado=estado)
            assert "_rel_msg_ren_err" in estado

            # Importação JSON (erro e sucesso)
            estado["rel_up_json"] = types.SimpleNamespace(getvalue=lambda: b"{json_invalido")
            estado["rel_modo_imp"] = "Mesclar com registros atuais"
            rel._ao_importar_json_relatorio(estado=estado)
            assert "_rel_msg_imp_err" in estado and "_rel_msg_imp_ok" not in estado

            payload = json.dumps(
                {
                    "schema": R.SCHEMA,
                    "registros": [
                        {"amostra": "S2", "tecnica": R.TEC_UVVIS, "metricas": {"Eg": 1.9}}
                    ],
                }
            ).encode("utf-8")
            estado["rel_up_json"] = types.SimpleNamespace(getvalue=lambda: payload)
            estado["rel_modo_imp"] = "Substituir sessão inteira"
            rel._ao_importar_json_relatorio(estado=estado)
            assert "_rel_msg_imp_ok" in estado and "_rel_msg_imp_err" not in estado
            assert estado["rel_versao_vista"] == R.versao()
            assert R.amostras() == ["S2"]
            # Filtro obsoleto de S1_Renomeada deve ter sido podado
            assert estado["rel_filt_amostras"] == []

            # Limpar tudo reseta registro e limpa chaves órfãs
            rel._ao_limpar_registros_relatorio(estado=estado)
            assert R.total() == 0
            assert estado["rel_versao_vista"] == R.versao()
            for k_rm in (
                "rel_filt_amostras",
                "rel_filt_tecnicas",
                "rel_ren_orig",
                "rel_ren_novo",
                "_rel_msg_imp_ok",
                "_rel_msg_imp_err",
                "_rel_msg_ren_err",
            ):
                assert k_rm not in estado
        finally:
            R.limpar(tudo=True)
