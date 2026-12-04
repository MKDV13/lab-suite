# -*- coding: utf-8 -*-
"""
tests/test_it_core.py
Testes unitários do núcleo I×t (`core/it_core.py`) para:
  - Extração opcional de V(t) preservando o contrato 2-colunas de `extrair_keithley_it`
  - Patamar ativo com proteção a ponto(s) final(is) em 0 V sem apagar dados brutos
  - Estabilidade (`I(t)/I(t₀)`, variação % acumulada)
  - Dinâmica temporal (`dI/dt`, deriva linear `%/min` e picos/vales locais)
  - Plotagens puras respeitando `cfg_plot`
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

from core.it_core import (  # noqa: E402
    analisar_dinamica_temporal_it,
    analisar_estabilidade_it,
    detectar_patamar_ativo_it,
    extrair_coluna_tensao_it,
    plotar_dinamica_it,
    plotar_estabilidade_it,
    plotar_tensao_it,
)
from core.parsers import extrair_keithley_it  # noqa: E402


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


class TestExtracaoTensaoEPatamar:
    def test_extrai_tensao_sem_quebrar_contrato_duas_colunas_keithley(self):
        conteudo = (
            "Time (s),Voltage (V),Current (A)\n"
            "0.0,1.0,1.0e-5\n"
            "1.0,1.0,1.02e-5\n"
            "2.0,1.0,1.04e-5\n"
            "3.0,0.0,0.0\n"
        ).encode("utf-8")

        df_it, meta_it, info_escala = extrair_keithley_it(conteudo)
        assert list(df_it.columns) == ["Time_raw", "Current_raw"]

        v_arr, col_v = extrair_coluna_tensao_it(meta_it, df_it, info_escala)
        assert col_v == "Voltage (V)"
        assert v_arr is not None and len(v_arr) == len(df_it) == 4
        assert np.allclose(v_arr, [1.0, 1.0, 1.0, 0.0])

    def test_arquivo_sem_tensao_retorna_none(self):
        conteudo = b"Time,Current\n0,1e-6\n1,1.1e-6\n2,1.2e-6\n"
        df_it, meta_it, info_escala = extrair_keithley_it(conteudo)
        v_arr, col_v = extrair_coluna_tensao_it(meta_it, df_it, info_escala)
        assert v_arr is None and col_v is None

    def test_estabilidade_exclui_zero_v_apenas_nos_calculos_preservando_bruto(self):
        t = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
        v = np.array([1.5, 1.5, 1.5, 1.5, 1.5, 0.0])
        i = np.array([10.0e-6, 10.2e-6, 10.4e-6, 10.6e-6, 11.0e-6, 0.0])

        det = detectar_patamar_ativo_it(t, i, v)
        assert det["ponto_final_zero_v"] is True
        assert det["n_finais_zero_v"] == 1
        assert det["v_patamar_mediana"] == pytest.approx(1.5)

        res_exc = analisar_estabilidade_it(t, i, v, excluir_zero_v_patamar=True)
        # Dado bruto integral preservado!
        assert res_exc["n_pontos_brutos"] == 6
        assert len(res_exc["i_norm_full"]) == 6
        assert len(res_exc["variacao_acumulada_pct_full"]) == 6
        # Cálculos do patamar ignoram o 0 V final (11.0 / 10.0 = 1.10 => +10 %)
        assert res_exc["n_pontos_patamar"] == 5
        assert res_exc["n_pontos_excluidos"] == 1
        assert res_exc["razao_final_i_i0"] == pytest.approx(1.10, rel=1e-9)
        assert res_exc["variacao_acumulada_final_pct"] == pytest.approx(10.0, rel=1e-9)

        # Opt-out da exclusão: usuário pode incluir o último ponto se desejar
        res_all = analisar_estabilidade_it(t, i, v, excluir_zero_v_patamar=False)
        assert res_all["n_pontos_patamar"] == 6
        assert res_all["n_pontos_excluidos"] == 0
        assert res_all["razao_final_i_i0"] == pytest.approx(0.0, abs=1e-12)


class TestDinamicaTemporalEPlotsIT:
    def test_deriva_linear_exata_e_serie_plana_segura(self):
        t = np.linspace(0.0, 120.0, 25)
        i0 = 100.0e-6
        slope_a_s = 0.5e-6  # 0.5 uA/s => 30 uA/min => +30 %/min em relação a 100 uA
        i = i0 + slope_a_s * t

        din = analisar_dinamica_temporal_it(t, i)
        assert din["taxa_deriva_a_s"] == pytest.approx(slope_a_s, rel=1e-9)
        assert din["taxa_deriva_pct_min"] == pytest.approx(30.0, rel=1e-9)
        assert din["di_dt_media_a_s"] == pytest.approx(slope_a_s, rel=1e-9)
        assert din["r2_deriva"] == pytest.approx(1.0, abs=1e-12)

        # Série completamente constante não deve falhar nem inventar picos
        din_plana = analisar_dinamica_temporal_it(t, np.full_like(t, i0))
        assert din_plana["n_picos"] == 0
        assert din_plana["n_vales"] == 0
        assert din_plana["di_dt_max_abs_a_s"] == pytest.approx(0.0, abs=1e-15)

    def test_deteccao_picos_e_vales_em_modulacao_periodica(self):
        t = np.linspace(0.0, 60.0, 121)
        i = 50.0e-6 + 10.0e-6 * np.sin(2.0 * np.pi * t / 20.0)
        din = analisar_dinamica_temporal_it(t, i, prominencia_rel=0.10)
        assert din["n_picos"] >= 2
        assert din["n_vales"] >= 2
        assert din["periodo_medio_s"] == pytest.approx(20.0, abs=0.5)
        assert din["amplitude_modulacao_a"] == pytest.approx(20.0e-6, rel=0.05)

    def test_plotagens_puras_agg(self):
        cfg = _cfg_teste()
        t = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
        v = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
        i = np.array([1.0e-5, 1.05e-5, 1.1e-5, 1.08e-5, 1.12e-5, 0.0])

        fig_v = plotar_tensao_it(t, v, cfg, xlabel="Tempo (s)")
        assert len(fig_v.axes) == 1
        plt.close(fig_v)

        res_est = analisar_estabilidade_it(t, i, v, excluir_zero_v_patamar=True)
        fig_e = plotar_estabilidade_it(res_est, cfg, xlabel="Tempo (s)")
        assert len(fig_e.axes) == 2
        plt.close(fig_e)

        res_din = analisar_dinamica_temporal_it(t, i, mask_ativo=res_est["mask_patamar"])
        fig_d = plotar_dinamica_it(res_din, cfg, xlabel="Tempo (s)", unidade_corrente="µA")
        assert len(fig_d.axes) == 2
        plt.close(fig_d)
