# -*- coding: utf-8 -*-
"""
tests/test_uvvis_core.py
Testes unitários do núcleo UV-Vis (`core/uvvis_core.py`) e da leitura segura
Cary multi-curva/single-curve com rodapés de metadados (`core/parsers.py`).
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from addons import addon_uvvis as addon_uv  # noqa: E402
from core import lote_tecnicas as lote_tec  # noqa: E402
from core.parsers import extrair_cary_uvvis  # noqa: E402
from core.uvvis_core import (  # noqa: E402
    analisar_beer_lambert,
    calcular_derivada_espectral,
    inferir_valor_serie_uvvis,
    normalizar_espectro_uvvis,
    plotar_beer_lambert,
    plotar_derivada_uvvis,
)


def _cfg_teste() -> dict:
    return {
        "font_family": "sans-serif",
        "usar_virgula": False,
        "tick_dir": "in",
        "ticks_top_right": True,
        "minor_ticks": True,
        "grid_style": "Desativada (Padrão Origin)",
        "font_labels": 11,
        "font_ticks": 9,
        "font_legend": 9,
        "spine_lw": 1.1,
        "fig_w": 6.4,
        "fig_h": 4.6,
        "export_dpi": 150,
        "export_fmt": "PNG",
        "transparent_bg": False,
        "csv_br": False,
    }


class TestParsersUVVisComRodape:
    def test_multi_curva_curvas_comprimentos_diferentes_e_rodape_numerico(self):
        csv_txt = "\n".join(
            [
                "P3HT_10uM,,P3DT_20uM,",
                "Wavelength (nm),Abs,Wavelength (nm),Abs",
                "800,0.05,800,0.02",
                "700,0.12,700,0.08",
                "600,0.45,600,0.30",
                "500,0.85,500,0.65",
                ",,450,0.50",
                ",,400,0.20",
                "",
                "Collection Time: 2026-04-01 14:22:00",
                "Scan Rate (nm/min),600.0",
                "Data Interval (nm),1.0",
                "Start (nm),800",
                "Stop (nm),400",
            ]
        ).encode("utf-8")

        espectros, meta = extrair_cary_uvvis(csv_txt, "cary_desigual.csv")
        assert [e["nome"] for e in espectros] == ["P3HT_10uM", "P3DT_20uM"]
        assert len(espectros[0]["df"]) == 4
        assert len(espectros[1]["df"]) == 6
        assert espectros[1]["df"]["wl"].iloc[0] == pytest.approx(400.0)
        assert espectros[0]["df"]["wl"].iloc[-1] == pytest.approx(800.0)
        assert meta.linha_inicio_dados == 2

    def test_single_curve_com_titulo_topo_e_rodape_numerico(self):
        csv_txt = "\n".join(
            [
                "Amostra Filme P3HT",
                "Wavelength (nm),Abs",
                "400,0.10",
                "500,0.60",
                "600,0.40",
                "700,0.05",
                "",
                "Collection Time: 2026-04-01",
                "Scan Rate (nm/min),600.0",
                "Data Interval (nm),1.0",
            ]
        ).encode("utf-8")

        espectros, _ = extrair_cary_uvvis(csv_txt, "filme_unico.csv")
        assert len(espectros) == 1
        assert espectros[0]["nome"] == "filme_unico"
        assert len(espectros[0]["df"]) == 4
        assert espectros[0]["df"]["wl"].tolist() == pytest.approx([400.0, 500.0, 600.0, 700.0])

    def test_csv_simples_duas_colunas_sem_rodape_preservado(self):
        csv_txt = b"wl,abs\n400,0.10\n500,0.50\n600,0.20\n"
        espectros, _ = extrair_cary_uvvis(csv_txt, "simples.csv")
        assert len(espectros) == 1
        assert len(espectros[0]["df"]) == 3


class TestUVVisCoreAnalises:
    def test_normalizacoes_nenhuma_pico_e_minmax(self):
        y = np.array([0.2, 0.5, 1.0, 0.4])

        y_raw, lbl_raw = normalizar_espectro_uvvis(y, "nenhuma")
        assert np.allclose(y_raw, y)
        assert "Absorbância (u.a.)" == lbl_raw

        y_pico, lbl_pico = normalizar_espectro_uvvis(y, "pico")
        assert np.allclose(y_pico, [0.2, 0.5, 1.0, 0.4])
        assert float(np.max(y_pico)) == pytest.approx(1.0)
        assert "A_máx" in lbl_pico

        y_mm, lbl_mm = normalizar_espectro_uvvis(np.array([0.2, 0.6, 1.0]), "minmax")
        assert np.allclose(y_mm, [0.0, 0.5, 1.0])
        assert "0 a 1" in lbl_mm

    def test_derivada_espectral_gaussiana_e_savgol(self):
        wl = np.linspace(400.0, 700.0, 301)
        mu, sigma = 550.0, 25.0
        abs_g = np.exp(-0.5 * ((wl - mu) / sigma) ** 2)

        res_dir = calcular_derivada_espectral(wl, abs_g, suavizar_janela=0)
        assert res_dir["janela_suavizacao"] == 0
        assert len(res_dir["cruzamentos_pico_nm"]) == 1
        assert res_dir["cruzamentos_pico_nm"][0] == pytest.approx(mu, abs=0.2)
        assert res_dir["wl_inflexao_pos_nm"] == pytest.approx(mu - sigma, abs=1.5)
        assert res_dir["wl_inflexao_neg_nm"] == pytest.approx(mu + sigma, abs=1.5)

        res_sg = calcular_derivada_espectral(wl, abs_g, suavizar_janela=9)
        assert res_sg["janela_suavizacao"] == 9
        assert res_sg["cruzamentos_pico_nm"][0] == pytest.approx(mu, abs=0.5)

    def test_beer_lambert_regressao_e_inferencia_opcional(self):
        v1, u1 = inferir_valor_serie_uvvis("P3HT_12.5 uM")
        v2, u2 = inferir_valor_serie_uvvis("Solucao 0,5 mg/mL")
        assert v1 == pytest.approx(12.5) and u1 == "uM"
        assert v2 == pytest.approx(0.5) and u2 == "mg/mL"
        assert inferir_valor_serie_uvvis("Filme_controle") == (None, "")

        conc = np.array([1.0, 2.0, 4.0, 8.0])
        abs_med = 0.15 * conc + 0.02
        res_bl = analisar_beer_lambert(conc, abs_med, caminho_optico_cm=0.5, forcar_origem=False)
        assert res_bl["slope"] == pytest.approx(0.15, rel=1e-9)
        assert res_bl["intercept"] == pytest.approx(0.02, abs=1e-9)
        assert res_bl["eps_efetivo"] == pytest.approx(0.30, rel=1e-9)
        assert res_bl["r2"] == pytest.approx(1.0, abs=1e-12)
        assert res_bl["rmse"] == pytest.approx(0.0, abs=1e-12)

        res_orig = analisar_beer_lambert(conc, 0.25 * conc, caminho_optico_cm=1.0, forcar_origem=True)
        assert res_orig["intercept"] == pytest.approx(0.0)
        assert res_orig["slope"] == pytest.approx(0.25, rel=1e-9)

    def test_inferir_valor_serie_notacao_cientifica_e_decimais(self):
        casos_validos = [
            ("1e-3 M", 1e-3, "M"),
            ("2.5E-5 M", 2.5e-5, "M"),
            ("1,5e-4 mol/L", 1.5e-4, "mol/L"),
            ("1e+2 uM", 100.0, "uM"),
            ("1e3 nM", 1000.0, "nM"),
            ("Amostra-1e-3M", 1e-3, "M"),
            ("0.5 mM", 0.5, "mM"),
            ("12,5 mg/L", 12.5, "mg/L"),
            ("50 ug/mL", 50.0, "ug/mL"),
            ("Sample-10 mM", 10.0, "mM"),
            ("Filme-100nm", 100.0, "nm"),
        ]
        for texto, val_esp, unid_esp in casos_validos:
            val, unid = inferir_valor_serie_uvvis(texto)
            assert val == pytest.approx(val_esp, rel=1e-12), f"Falha para '{texto}': {val}"
            assert unid == unid_esp, f"Unidade inesperada para '{texto}': {unid}"

        for texto_inv in ("A1e-3 M", "2.5e-3.1 M", "1e+500 M"):
            assert inferir_valor_serie_uvvis(texto_inv) == (None, "")

    def test_plotagem_pura_derivada_e_beer_lambert(self):
        cfg = _cfg_teste()
        wl = np.linspace(450.0, 650.0, 101)
        abs_g = np.exp(-0.5 * ((wl - 550.0) / 20.0) ** 2)
        res_d = calcular_derivada_espectral(wl, abs_g)

        fig_d = plotar_derivada_uvvis([{"label": "P3HT", "wl": res_d["wl"], "da_dl": res_d["da_dl"]}], cfg)
        assert len(fig_d.axes) == 1
        plt.close(fig_d)

        res_bl = analisar_beer_lambert([1.0, 2.0, 3.0], [0.2, 0.4, 0.6])
        fig_bl = plotar_beer_lambert(res_bl, cfg, unidade_conc="µM", wl_ref_label="550 nm")
        assert len(fig_bl.axes) == 1
        plt.close(fig_bl)


class TestAddonUVVisAuditoriaERegressao:
    def test_leitura_colunas_invertidas_extras_transmitancia_e_wl_invalido(self):
        csv_inv = (
            "Index;Absorbance;Wavelength (nm);Status\n"
            "1;0,10;-10;BAD\n"
            "2;0,20;500;OK\n"
            "3;0,40;500;DUP\n"
            "4;0,80;550;OK\n"
            "5;0,60;600;OK\n"
        ).encode("utf-8")
        esps_inv, _ = addon_uv.carregar_espectros_uvvis_seguro(
            csv_inv, nome_arquivo="P3HT.filme.01.csv"
        )
        assert len(esps_inv) == 1
        sp = esps_inv[0]
        assert sp["nome"] == "P3HT.filme.01"
        df = sp["df"]
        assert (df["wl"] > 0).all()
        assert df["wl"].is_unique
        assert list(df["wl"]) == [500.0, 550.0, 600.0]
        # λ = 500 nm duplicado deve consolidar para média (0.20 + 0.40) / 2 = 0.30
        assert df["abs"].iloc[0] == pytest.approx(0.30, rel=1e-9)

        # Tabela em transmitância (%T) deve converter A = -log10(%T / 100) descartando %T <= 0
        csv_trans = (
            "Wavelength (nm),%T\n"
            "400,0.0\n"
            "450,100.0\n"
            "500,10.0\n"
            "550,1.0\n"
        ).encode("utf-8")
        esps_t, _ = addon_uv.carregar_espectros_uvvis_seguro(
            csv_trans, nome_arquivo="Filme_Trans.csv"
        )
        assert len(esps_t) == 1
        df_t = esps_t[0]["df"]
        assert list(df_t["wl"]) == [450.0, 500.0, 550.0]
        assert np.allclose(df_t["abs"].to_numpy(), [0.0, 1.0, 2.0], atol=1e-9)

    def test_vibronica_fora_da_faixa_e_absorbancia_negativa_nao_geram_falso_regime_j(self):
        # Espectro cobre apenas 400..570 nm: wl_00 = 605 nm está fora da faixa medida
        wl_curto = np.linspace(400.0, 570.0, 50)
        abs_curto = np.exp(-0.5 * ((wl_curto - 520.0) / 30.0) ** 2)
        met_fora = addon_uv.extrair_metricas_vibronicas_uvvis(
            wl_curto, abs_curto, wl_00=605.0, wl_01=555.0, busca_local=False
        )
        assert met_fora["regime"] == "Fora da faixa espectral"
        assert np.isnan(met_fora["razao_00_01"])
        assert np.isnan(met_fora["w_spano"])

        met_fora_local = addon_uv.extrair_metricas_vibronicas_uvvis(
            wl_curto, abs_curto, wl_00=605.0, wl_01=555.0, busca_local=True, tol_nm=6.0
        )
        assert met_fora_local["regime"] == "Fora da faixa espectral"
        assert np.isnan(met_fora_local["w_spano"])

        # Absorbância negativa ou nula não deve inventar razão/regime excitônico
        wl_full = np.linspace(450.0, 700.0, 51)
        abs_neg = np.full_like(wl_full, -0.05)
        met_neg = addon_uv.extrair_metricas_vibronicas_uvvis(
            wl_full, abs_neg, wl_00=605.0, wl_01=555.0
        )
        assert met_neg["regime"] == "Sinal insuficiente"
        assert np.isnan(met_neg["razao_00_01"])
        assert np.isnan(met_neg["w_spano"])

    def test_tauc_nan_energias_duplicadas_makula_e_plot_zero_sem_warnings_ou_leak(self):
        import warnings

        # Energias repetidas + NaN não devem gerar RankWarning nem falhar janela automática
        e_dup = np.array([1.5, 1.5, 1.6, 1.7, 1.8, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3])
        y_dup = np.array([0.05, 0.05, 0.06, np.nan, 0.12, 0.13, 0.35, 0.70, 1.05, 1.40, 1.75])
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            ef1, ef2 = addon_uv._encontrar_janela_linear_tauc(e_dup, y_dup, 1.6, 2.3)
        assert ef2 >= ef1
        rank_warns = [w for w in wrec if "RankWarning" in w.category.__name__ or "poorly conditioned" in str(w.message).lower()]
        assert not rank_warns

        # Curva sintética com sub-gap linear para testar Tauc + Makuła e conversão direta (gamma = 2)
        wl = np.linspace(400.0, 800.0, 201)
        e_true = addon_uv.HC_EV_NM / wl
        abs_raw = 0.05 + np.where(e_true > 1.90, 0.8 * (e_true - 1.90), 0.0)
        e_arr, y_arr = addon_uv.converter_para_tauc_uvvis(wl, abs_raw, gamma_exp=2.0)
        assert len(e_arr) == len(wl)
        assert np.all(np.diff(e_arr) >= 0)

        res_mak = addon_uv.ajustar_eg_tauc_uvvis(
            e_arr,
            y_arr,
            usar_auto=True,
            e_busca_min=1.92,
            e_busca_max=2.50,
            e_fit_1=2.0,
            e_fit_2=2.3,
            usar_makula=True,
            e_base_1=1.55,
            e_base_2=1.80,
        )
        assert res_mak["valido"]
        assert res_mak["makula_aplicada"]
        assert 1.80 <= res_mak["eg"] <= 2.30

        # Plotagem com valores todos nulos não pode quebrar por ylim(0, 0)
        cfg = _cfg_teste()
        e_zero = np.linspace(1.5, 3.0, 50)
        y_zero = np.zeros_like(e_zero)
        res_zero = addon_uv.ajustar_eg_tauc_uvvis(
            e_zero,
            y_zero,
            usar_auto=True,
            e_busca_min=1.6,
            e_busca_max=2.5,
            e_fit_1=1.8,
            e_fit_2=2.2,
        )
        assert not res_zero["valido"]
        fig_z = addon_uv._plotar_tauc_uvvis(
            e_zero,
            y_zero,
            res_zero,
            cfg,
            rotulo_alvo="Zero",
            cor_alvo="#1f77b4",
            gamma_exp=2.0,
            usar_espessura=False,
            e_plot_min=1.5,
            e_plot_max=3.0,
        )
        y0, y1 = fig_z.axes[0].get_ylim()
        assert y1 > y0
        plt.close(fig_z)

    def test_desambiguacao_rotulos_uvvis_e_paridade_lote(self):
        rotulos = addon_uv.desambiguar_rotulos_uvvis(
            ["P3HT", "P3HT", "P3HT", "Unico"],
            ["amostra_A.csv", "amostra_B.csv", "amostra_A.csv", "outro.csv"],
        )
        assert len(set(rotulos)) == 4
        assert rotulos[3] == "Unico"

        # Paridade matemática entre addon_uv.converter_para_tauc_uvvis e core.lote_tecnicas._uv_para_tauc
        wl = np.linspace(380.0, 820.0, 111)
        ab = np.exp(-0.5 * ((wl - 555.0) / 45.0) ** 2)
        for gamma in (2.0, 0.5, 1.0):
            e_a, y_a = addon_uv.converter_para_tauc_uvvis(wl, ab, gamma_exp=gamma, espessura_nm=120.0)
            e_l, y_l = lote_tec._uv_para_tauc(wl, ab, gamma=gamma, espessura_nm=120.0)
            assert np.allclose(e_a, e_l, rtol=1e-12)
            assert np.allclose(y_a, y_l, rtol=1e-12)
