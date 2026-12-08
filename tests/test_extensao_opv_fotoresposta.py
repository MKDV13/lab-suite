# -*- coding: utf-8 -*-
"""
tests/test_extensao_opv_fotoresposta.py
Testes unitários e de contrato para `report_extensions/metricas_opv_fotoresposta.py`.
"""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from addons import addon_relatorio_consolidado as rel  # noqa: E402
from core import it_core, iv_core  # noqa: E402
from core import resultados as R  # noqa: E402
from report_extensions import metricas_opv_fotoresposta as ext  # noqa: E402


def _cfg_plot_padrao(**extras) -> dict:
    cfg = {
        "usar_virgula": True,
        "csv_br": False,
    }
    cfg.update(extras)
    return cfg


class TestContratoExtensaoOPVFotoresposta:
    def test_carregamento_e_validacao_ast_no_relatorio(self):
        caminho = RAIZ_PROJETO / "report_extensions" / "metricas_opv_fotoresposta.py"
        assert caminho.is_file()

        codigo_bytes = caminho.read_bytes()
        valido, _ = rel._validar_codigo_extensao(codigo_bytes, caminho.name)
        assert valido is True

        extensoes, erros = rel._carregar_extensoes(rel.EXTENSIONS_DIR)
        assert erros == []
        encontrada = [e for e in extensoes if e["filename"] == "metricas_opv_fotoresposta.py"]
        assert len(encontrada) == 1
        assert encontrada[0]["title"] == ext.TITLE
        assert encontrada[0]["description"] == ext.DESCRIPTION
        assert float(encontrada[0]["order"]) == 20.0

        arvore = ast.parse(codigo_bytes.decode("utf-8"), filename=str(caminho))
        for node in ast.walk(arvore):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                assert not (node.value.id == "st" and node.attr == "sidebar")
                assert not (node.value.id == "st" and node.attr == "rerun")

    def test_chaves_widget_isoladas_no_render_extensao(self, monkeypatch):
        df = pd.DataFrame(
            {
                "Amostra": ["S1"],
                "I×V · J_sc (mA/cm²)": [12.0],
                "I×V · V_oc (V)": [0.8],
                "I×V · P_max (mW/cm²)": [6.0],
                "I×V · FF (%)": [62.5],
                "I×V · eta (%)": [6.0],
                "I×t · foto_delta_i (A)": [2.0e-3],
                "I×t · foto_razao_on_off (adim)": [100.0],
                "I×t · foto_retencao_pct (%)": [90.0],
            }
        )
        capturado = {"metricas": [], "dataframes": [], "infos": [], "checkbox_keys": [], "csv": []}

        class _ColFake:
            def metric(self, label, value):
                capturado["metricas"].append((label, value))

        monkeypatch.setattr(ext.st, "columns", lambda n: [_ColFake() for _ in range(n)])
        monkeypatch.setattr(
            ext.st,
            "checkbox",
            lambda label, value=False, disabled=False, key=None: (
                capturado["checkbox_keys"].append(key) or value
            ),
        )
        monkeypatch.setattr(ext.st, "info", lambda msg: capturado["infos"].append(msg))
        monkeypatch.setattr(
            ext.st,
            "dataframe",
            lambda data, **kwargs: capturado["dataframes"].append((data, kwargs)),
        )
        monkeypatch.setattr(
            ext,
            "botao_download_csv",
            lambda df_in, nome_base, cfg, key_suffix, label="": capturado["csv"].append(
                (df_in, nome_base, key_suffix, label)
            ),
        )

        ext.render_extensao(
            {"df_consolidado": df, "registros": []},
            _cfg_plot_padrao(usar_virgula=True),
        )

        assert len(capturado["metricas"]) == 4
        assert capturado["checkbox_keys"] == ["ext_opv_foto_apenas_cruzadas"]
        assert len(capturado["dataframes"]) == 1
        assert len(capturado["csv"]) == 1
        assert capturado["csv"][0][2].startswith("ext_opv_foto_")


class TestMapeamentoECalculosPuros:
    def test_mapeamento_sem_colisao_entre_modos_e_tecnicas(self):
        df = pd.DataFrame(
            {
                "Amostra": ["S1"],
                "I×V · J_max (A/cm²)": [99.0],  # Modo 1: nao deve colidir com J_max_pv
                "I×V · J_max_pv (mA/cm²)": [10.0],
                "EIS · Rs (Ω)": [42.0],  # EIS: nao deve colidir com R_s_pv
                "I×V · R_s_pv (Ω·cm²)": [5.0],
                "I×V · R_sh_pv (Ω·cm²)": [500.0],
                "I×t · foto_i_luz (A)": [1.0e-3],
                "I×t · foto_i_escuro (A)": [1.0e-5],
                "I×t · foto_delta_i (A)": [9.9e-4],
            }
        )
        mapa = ext.mapear_colunas_opv_fotoresposta(df)
        assert mapa["J_max_pv"] == "I×V · J_max_pv (mA/cm²)"
        assert mapa["R_s_pv"] == "I×V · R_s_pv (Ω·cm²)"
        assert mapa["R_sh_pv"] == "I×V · R_sh_pv (Ω·cm²)"
        assert mapa["foto_i_luz"] == "I×t · foto_i_luz (A)"
        assert mapa["V_oc"] is None

        df_sem_unid = pd.DataFrame(
            {
                "Amostra": ["S1"],
                "I×V · J_sc": [15.0],
                "I×V · V_oc": [0.8],
                "I×t · foto_razao_on_off": [10.0],
            }
        )
        mapa2 = ext.mapear_colunas_opv_fotoresposta(df_sem_unid)
        assert mapa2["J_sc"] == "I×V · J_sc"
        assert mapa2["V_oc"] == "I×V · V_oc"
        assert mapa2["foto_razao_on_off"] == "I×t · foto_razao_on_off"

    def test_integracao_real_com_core_resultados_e_cruzamento_opv_fotoresposta(self):
        R.limpar(tudo=True)
        try:
            metricas_a1_iv = {
                "J_sc": 15.0,
                "V_oc": 0.80,
                "J_max_pv": 12.0,
                "V_max_pv": 0.60,
                "P_max": 7.20,
                "FF": 60.0,
                "eta": 7.20,
                "R_s_pv": 4.0,
                "R_sh_pv": 800.0,
            }
            R.registrar(
                "A1",
                R.TEC_IV,
                metricas_a1_iv,
                unidades={k: iv_core.UNIDADES_IV_REGISTRO[k] for k in metricas_a1_iv},
                meta={"modo": "opv", "area_cm2": 0.25},
                origem="addon_iv_dc",
            )
            metricas_a1_it = {
                "foto_n_ciclos": 3,
                "foto_i_escuro": 1.0e-6,
                "foto_i_luz": 1.0e-4,
                "foto_delta_i": 9.9e-5,
                "foto_ganho_pct": 9900.0,
                "foto_razao_on_off": 100.0,
                "foto_retencao_pct": 90.0,
                "foto_cov_delta_i_pct": 4.5,
            }
            R.registrar(
                "A1",
                R.TEC_IT,
                metricas_a1_it,
                unidades={
                    k: it_core.UNIDADES_FOTORESPOSTA_REGISTRO[k]
                    for k in metricas_a1_it
                    if k in it_core.UNIDADES_FOTORESPOSTA_REGISTRO
                },
                meta={"modo": "fotoresposta"},
                origem="addon_it_transiente",
            )

            # Amostra A2: apenas OPV
            metricas_a2_iv = {
                "J_sc": 10.0,
                "V_oc": 0.70,
                "P_max": 4.20,
                "FF": 60.0,
                "eta": 4.20,
                "R_s_pv": 5.0,
                "R_sh_pv": 500.0,
            }
            R.registrar(
                "A2",
                R.TEC_IV,
                metricas_a2_iv,
                unidades={k: iv_core.UNIDADES_IV_REGISTRO[k] for k in metricas_a2_iv},
                meta={"modo": "opv", "area_cm2": 0.10},
                origem="addon_iv_dc",
            )

            # Amostra A3: apenas Fotoresposta
            metricas_a3_it = {
                "foto_n_ciclos": 2,
                "foto_i_escuro": 2.0e-6,
                "foto_i_luz": 2.0e-5,
                "foto_delta_i": 1.8e-5,
                "foto_razao_on_off": 10.0,
                "foto_retencao_pct": 80.0,
                "foto_cov_delta_i_pct": 2.0,
            }
            R.registrar(
                "A3",
                R.TEC_IT,
                metricas_a3_it,
                unidades={
                    k: it_core.UNIDADES_FOTORESPOSTA_REGISTRO[k]
                    for k in metricas_a3_it
                    if k in it_core.UNIDADES_FOTORESPOSTA_REGISTRO
                },
                meta={"modo": "fotoresposta"},
                origem="addon_it_transiente",
            )

            df_cons = R.para_dataframe("consolidado", incluir_unidades=True)
            registros = R.listar()

            res = ext.calcular_metricas_opv_fotoresposta(df_cons, registros=registros)
            df_out = res["df_resultado"]

            assert res["n_amostras"] == 3
            assert res["n_opv"] == 2
            assert res["n_foto"] == 2
            assert res["n_cruzadas"] == 1
            assert res["tem_opv"] is True
            assert res["tem_foto"] is True
            assert res["avisos"] == []

            assert list(df_out["Cobertura"]) == [
                "OPV + Fotoresposta",
                "Apenas OPV",
                "Apenas Fotoresposta",
            ]

            r_a1 = df_out.iloc[0]
            assert r_a1["OPV · J_sc × V_oc (mW/cm²)"] == pytest.approx(12.0, rel=1e-9)
            assert r_a1["OPV · Perda por FF (mW/cm²)"] == pytest.approx(4.8, rel=1e-9)
            assert r_a1["OPV · Razão R_s / R_sh"] == pytest.approx(0.005, rel=1e-9)
            assert r_a1["OPV · Razão R_sh / R_s"] == pytest.approx(200.0, rel=1e-9)
            assert r_a1["OPV · V_mpp / V_oc"] == pytest.approx(0.75, rel=1e-9)
            assert r_a1["OPV · J_mpp / J_sc"] == pytest.approx(0.80, rel=1e-9)

            assert r_a1["Foto · Contraste |ΔI|/|I_ON|"] == pytest.approx(0.99, rel=1e-9)
            assert r_a1["Foto · Contraste |ΔI|/|I_OFF|"] == pytest.approx(99.0, rel=1e-9)
            assert r_a1["Foto · log₁₀(I_ON/I_OFF)"] == pytest.approx(2.0, rel=1e-9)
            assert r_a1["Foto · Índice Foto-Estabilidade"] == pytest.approx(90.0, rel=1e-9)
            assert r_a1["Foto · Retenção / CoV ΔI"] == pytest.approx(20.0, rel=1e-9)

            # Cruzamento A1: |ΔI| = 9.9e-5 A = 0.099 mA; / 15 mA/cm² = 0.0066 cm²
            assert r_a1["Cruzado · |ΔI| / J_sc (cm² eq.)"] == pytest.approx(0.0066, rel=1e-9)
            # area_cm2 = 0.25 -> ΔJ_foto = 0.099 / 0.25 = 0.396 mA/cm² -> / 15 = 0.0264
            assert r_a1["Cruzado · ΔJ_foto / J_sc"] == pytest.approx(0.0264, rel=1e-9)
            assert r_a1["Cruzado · η Retida (%)"] == pytest.approx(7.20 * 0.90, rel=1e-9)
            assert r_a1["Cruzado · η × log₁₀(I_ON/I_OFF)"] == pytest.approx(14.4, rel=1e-9)

            # A2 nao possui Fotoresposta -> cruzados ficam NaN
            r_a2 = df_out.iloc[1]
            assert math.isnan(r_a2["Cruzado · |ΔI| / J_sc (cm² eq.)"])
            assert math.isnan(r_a2["Foto · Contraste |ΔI|/|I_ON|"])

            # Filtro apenas_cruzadas=True
            res_cruz = ext.calcular_metricas_opv_fotoresposta(
                df_cons,
                registros=registros,
                apenas_cruzadas=True,
            )
            assert list(res_cruz["df_resultado"]["Amostra"]) == ["A1"]
        finally:
            R.limpar(tudo=True)


class TestBordasSegurancaEFormatacao:
    def test_denominadores_nulos_ruido_residual_nan_inf_e_booleanos(self):
        df = pd.DataFrame(
            {
                "Amostra": ["ZeroDen", "Ruido", "BoolInf", "SemTecnicas"],
                "I×V · J_sc (mA/cm²)": [0.0, 1e-15, True, np.nan],
                "I×V · V_oc (V)": [0.7, -0.5, float("inf"), np.nan],
                "I×V · P_max (mW/cm²)": [1.0, 2.0, 3.0, np.nan],
                "I×V · R_s_pv (Ω·cm²)": [0.0, 10.0, False, np.nan],
                "I×V · R_sh_pv (Ω·cm²)": [0.0, 5e-13, -10.0, np.nan],
                "I×V · eta (%)": [5.0, float("-inf"), 2.0, np.nan],
                "I×t · foto_i_escuro (A)": [0.0, 5e-13, 1e-9, np.nan],
                "I×t · foto_i_luz (A)": [1e-18, 0.0, 1e-13, np.nan],
                "I×t · foto_delta_i (A)": [1e-5, 2e-5, 3e-5, np.nan],
                "I×t · foto_razao_on_off (adim)": [0.0, -5.0, float("nan"), np.nan],
                "I×t · foto_retencao_pct (%)": [85.0, 90.0, 100.0, np.nan],
                "I×t · foto_cov_delta_i_pct (%)": [0.0, 1e-15, -2.0, np.nan],
            }
        )
        res = ext.calcular_metricas_opv_fotoresposta(df)
        df_out = res["df_resultado"]

        assert df_out.loc[3, "Cobertura"] == "Sem dados OPV/Foto"
        assert df_out.loc[2, "Cobertura"] == "OPV + Fotoresposta"

        # Booleanos em J_sc/R_s_pv devem ter virado NaN, nunca 1.0 ou 0.0
        assert math.isnan(df_out.loc[2, "OPV · J_sc (mA/cm²)"])
        assert math.isnan(df_out.loc[2, "OPV · R_s (Ω·cm²)"])

        # Denominadores 0, <= 1e-12 ou negativos nao podem explodir
        for idx in (0, 1, 2):
            assert math.isnan(df_out.loc[idx, "OPV · Razão R_s / R_sh"])
            assert math.isnan(df_out.loc[idx, "Foto · Contraste |ΔI|/|I_ON|"])
            assert math.isnan(df_out.loc[idx, "Foto · log₁₀(I_ON/I_OFF)"])
            assert math.isnan(df_out.loc[idx, "Foto · Retenção / CoV ΔI"])
            assert math.isnan(df_out.loc[idx, "Cruzado · |ΔI| / J_sc (cm² eq.)"])

        # R_sh / R_s: idx 0 tem R_s=0 (NaN), idx 2 tem R_s=False->NaN; idx 1 tem R_s=10.0 valido (5e-14)
        assert math.isnan(df_out.loc[0, "OPV · Razão R_sh / R_s"])
        assert df_out.loc[1, "OPV · Razão R_sh / R_s"] == pytest.approx(5e-14, rel=1e-9)
        assert math.isnan(df_out.loc[2, "OPV · Razão R_sh / R_s"])

        # Na linha 0 (eta=5, retencao=85%) eta retida eh valida = 4.25%, mas linha 1 (eta=-inf) e NaN
        assert df_out.loc[0, "Cruzado · η Retida (%)"] == pytest.approx(4.25, rel=1e-9)
        assert math.isnan(df_out.loc[1, "Cruzado · η Retida (%)"])

        # Na linha 0, I_OFF=0.0 deve dar NaN em |ΔI|/|I_OFF|; na linha 2, I_OFF=1e-9 > 1e-12 eh valido
        assert math.isnan(df_out.loc[0, "Foto · Contraste |ΔI|/|I_OFF|"])
        assert df_out.loc[2, "Foto · Contraste |ΔI|/|I_OFF|"] == pytest.approx(3.0e4, rel=1e-9)

    def test_dataframe_vazio_ou_sem_colunas_relevantes_e_aviso_sem_intersecao(self):
        res_none = ext.calcular_metricas_opv_fotoresposta(None)
        assert res_none["n_amostras"] == 0
        assert res_none["tem_opv"] is False
        assert res_none["tem_foto"] is False

        df_outra_tec = pd.DataFrame(
            {
                "Amostra": ["S1"],
                "UV-Vis · Eg (eV)": [1.95],
                "EIS · Rct (Ω)": [120.0],
            }
        )
        res_outra = ext.calcular_metricas_opv_fotoresposta(df_outra_tec)
        assert res_outra["tem_opv"] is False
        assert res_outra["tem_foto"] is False
        assert list(res_outra["df_resultado"]["Cobertura"]) == ["Sem dados OPV/Foto"]

        # Disjuntas: S1 so OPV, S2 so Fotoresposta
        df_disj = pd.DataFrame(
            {
                "Amostra": ["S1", "S2"],
                "I×V · eta (%)": [6.5, np.nan],
                "I×t · foto_razao_on_off (adim)": [np.nan, 25.0],
            }
        )
        res_disj = ext.calcular_metricas_opv_fotoresposta(df_disj)
        assert res_disj["n_opv"] == 1
        assert res_disj["n_foto"] == 1
        assert res_disj["n_cruzadas"] == 0
        assert any("mesmo nome canônico" in av for av in res_disj["avisos"])

    def test_formatacao_tabela_respeita_usar_virgula_e_notacao_cientifica_limpa(self):
        df = pd.DataFrame(
            {
                "Amostra": ["S1", "S2"],
                "Cobertura": ["OPV + Fotoresposta", "Apenas OPV"],
                "OPV · J_sc (mA/cm²)": [12.3456, np.nan],
                "Foto · Ciclos ON/OFF": [4.0, np.nan],
                "Foto · ΔI (A)": [2.5e-6, np.nan],
            }
        )

        df_br = ext.formatar_tabela_exibicao(df, usar_virgula=True)
        assert df_br.loc[0, "OPV · J_sc (mA/cm²)"] == "12,346"
        assert df_br.loc[0, "Foto · Ciclos ON/OFF"] == "4"
        assert df_br.loc[0, "Foto · ΔI (A)"] == "2,500e-06"
        assert df_br.loc[1, "OPV · J_sc (mA/cm²)"] == "—"
        assert df_br.loc[1, "Foto · Ciclos ON/OFF"] == "—"
        assert df_br.loc[1, "Foto · ΔI (A)"] == "—"

        df_us = ext.formatar_tabela_exibicao(df, usar_virgula=False)
        assert df_us.loc[0, "OPV · J_sc (mA/cm²)"] == "12.346"
        assert df_us.loc[0, "Foto · ΔI (A)"] == "2.500e-06"
