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
