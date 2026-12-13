# -*- coding: utf-8 -*-
"""
tests/test_eis_edge_cases.py
Testes focados para casos de borda de EIS e impedância (agnósticos a equipamento e material):
  1. Altíssima impedância (1 TΩ + 10 pF) no ajuste EEC e escala `TΩ`/`TOhm` em `core/eis_core.py`
  2. Escalas de frequência/impedância (`kHz`, `MHz`, `mHz`, `GOhm`, `TOhm`) e ramo polar
     (`Phase (rad)`, `Phase (grad)`, `-Phase`, `inverter_sinal_zim=True`) em `core/parsers.py` e leitores
  3. Espectros em frequência crescente em `analisar_espectro_eis`, `tabela_curvas_experimentais_e_ajustes`
     e `_eis_lote_calcular_arquivo`
  4. Primeira linha de dados parcialmente vazia (`1000,,`) preservando cabeçalho real e unidades
  5. Wrap-around de fase ±180° em `avaliar_qualidade_espectro`, guarda de eixos negativos e
     formatação segura de escalares não finitos em `addon_eis_solartron` e `addon_zview_preditor`
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from addons import addon_eis_solartron as A03  # noqa: E402
from addons import addon_impedancia_solartron as IMP  # noqa: E402
from addons import addon_zview_preditor as A04  # noqa: E402
from core import eis_core as E  # noqa: E402
from core import parsers as P  # noqa: E402


class TestAltaImpedanciaEOrdenacaoEisCore:
    def test_ajuste_eec_1_teraohm_converge_sem_travar_no_teto_1e11(self):
        freq = np.logspace(6, -2, 65)
        w = 2.0 * np.pi * freq
        rs_esp = 1.0e6
        r1_esp = 1.0e12
        c1_esp = 1.0e-11
        z = rs_esp + r1_esp / (1.0 + 1j * w * r1_esp * c1_esp)

        aj = E.ajustar_circuito_equivalente(freq, z.real, z.imag, modelo="randles_c")
        assert aj.convergiu is True
        assert aj.parametros["R_1"] == pytest.approx(r1_esp, rel=1e-3)
        assert aj.parametros["C_1"] == pytest.approx(c1_esp, rel=1e-3)
        assert aj.parametros["R_s"] == pytest.approx(rs_esp, rel=5e-2)
        assert aj.erro_rms_pct < 1.0

    @pytest.mark.parametrize(
        "cabecalho,escala_esperada",
        [
            ("Z' (TOhm)", 1e12),
            ("Z' (TΩ)", 1e12),
            ("Z' (GOhm)", 1e9),
            ("Z' (MOhm)", 1e6),
            ("Z' (kOhm)", 1e3),
            ("Z' (mOhm)", 1e-3),
        ],
    )
    def test_escala_impedancia_header_suporta_teraohm(self, cabecalho, escala_esperada):
        assert E.escala_impedancia_header(cabecalho) == pytest.approx(escala_esperada)

    def test_espectro_crescente_em_analisar_e_tabela_exportacao_e_lote(self):
        freq_asc = np.logspace(-1, 5, 30)
        w = 2.0 * np.pi * freq_asc
        z = 120.0 + 4800.0 / (1.0 + 1j * w * 4800.0 * 1e-6)
        df_asc = pd.DataFrame(
            {
                "Freq": freq_asc,
                "Z_real": z.real,
                "Z_imag": z.imag,
                "minus_Z_imag": -z.imag,
                "Z_mod": np.abs(z),
                "Phase_deg": np.rad2deg(np.angle(z)),
            }
        )
        esp_asc = E.EspectroEIS(
            df=df_asc,
            metadados=E.MetadadosEIS(arquivo="asc.csv", amostra="Amostra_Asc"),
            leitura_meta=P.ResultadoLeituraTabela(df=pd.DataFrame()),
            colunas_mapeadas={"Freq": "Freq", "Z_real": "Z_real", "Z_imag": "Z_imag"},
            sinal_zim_invertido=False,
        )

        analise = E.analisar_espectro_eis(esp_asc, modelo="randles_c")
        assert analise.espectro.df["Freq"].is_monotonic_decreasing
        assert analise.metricas_espectrais["Z_real_alta_freq"] == pytest.approx(z.real[-1], rel=1e-6)

        # Mesmo com AnaliseEspectroEIS montado manualmente com df crescente, tabela alinha exp vs KK/fit
        analise_nao_ord = E.AnaliseEspectroEIS(
            espectro=esp_asc,
            kk=analise.kk,
            ajuste=analise.ajuste,
            metricas_espectrais=analise.metricas_espectrais,
            avisos=[],
        )
        tab = E.tabela_curvas_experimentais_e_ajustes([analise_nao_ord])
        assert tab["Freq_Hz"].is_monotonic_decreasing
        assert np.allclose(tab["Z_real_exp_Ohm"].to_numpy(), tab["Z_real_fit_Ohm"].to_numpy(), rtol=1e-2)

        sub_lote = A03._eis_lote_calcular_arquivo(SimpleNamespace(nome="asc.csv", dados=(df_asc, None)), {})[0]
        assert sub_lote.metricas["Z_real_alta_freq"] == pytest.approx(z.real[-1], rel=1e-6)


class TestParsersSolartronUnidadesPolarEPrimeiraLinha:
    @pytest.mark.parametrize(
        "cab_f,escala_f,cab_z,escala_z",
        [
            ("Freq (kHz)", 1e3, "GOhm", 1e9),
            ("Freq (MHz)", 1e6, "TOhm", 1e12),
            ("Freq (mHz)", 1e-3, "TΩ", 1e12),
        ],
    )
    def test_extrair_solartron_eis_aplica_escalas_freq_e_impedancia(self, cab_f, escala_f, cab_z, escala_z):
        csv = (
            f"{cab_f},Z' ({cab_z}),Z'' ({cab_z})\n"
            "1000,10,-5\n"
            "100,20,-15\n"
            "10,50,-30\n"
            "1,100,-10\n"
        ).encode("utf-8")
        df, _ = P.extrair_solartron_eis(csv)
        assert df["Freq"].iloc[0] == pytest.approx(1000.0 * escala_f)
        assert df["Z_real"].iloc[0] == pytest.approx(10.0 * escala_z)
        assert df["Z_imag"].iloc[0] == pytest.approx(-5.0 * escala_z)

    def test_extrair_solartron_eis_polar_rad_grad_inverter_e_menos_phase(self):
        ph_rad = -math.pi / 4.0
        csv_rad = (
            "Freq (Hz),|Z| (GOhm),Phase (rad)\n"
            f"1000,100,{ph_rad}\n"
            f"100,200,{ph_rad}\n"
            f"10,300,{ph_rad}\n"
            f"1,400,{ph_rad}\n"
        ).encode("utf-8")
        df_rad, _ = P.extrair_solartron_eis(csv_rad)
        esperado_z = 100.0 * 1e9 * math.cos(ph_rad)
        assert df_rad["Z_real"].iloc[0] == pytest.approx(esperado_z, rel=1e-6)
        assert df_rad["Z_imag"].iloc[0] == pytest.approx(-esperado_z, rel=1e-6)

        csv_grad = (
            "Freq (Hz),|Z| (Ohm),Phase (grad)\n"
            "1000,100,-45\n100,200,-45\n10,300,-45\n1,400,-45\n"
        ).encode("utf-8")
        df_grad, _ = P.extrair_solartron_eis(csv_grad)
        assert df_grad["Z_imag"].iloc[0] == pytest.approx(-100.0 * math.sin(math.radians(45.0)), rel=1e-6)

        # inverter_sinal_zim=True força inversão mesmo quando Z_imag polar já é negativo
        csv_neg = b"Freq (Hz),|Z| (Ohm),Phase (deg)\n1000,100,-45\n100,200,-45\n10,300,-45\n1,400,-45\n"
        df_inv, _ = P.extrair_solartron_eis(csv_neg, inverter_sinal_zim=True)
        assert df_inv["Z_imag"].iloc[0] == pytest.approx(+100.0 * math.sin(math.radians(45.0)), rel=1e-6)

        # Preserva heurística maioria_positiva quando não há prefixo '-' no cabeçalho
        csv_pos = b"Freq (Hz),|Z| (Ohm),Phase (deg)\n1000,100,45\n100,200,45\n10,300,45\n1,400,45\n"
        df_pos_auto, _ = P.extrair_solartron_eis(csv_pos, inverter_sinal_zim=None)
        assert (df_pos_auto["Z_imag"] < 0.0).all()

        # '-Phase (deg)' capacitivo (+45) com inverter_sinal_zim=False -> Z_imag < 0
        csv_menos_cap = b"Freq (Hz),|Z| (Ohm),-Phase (deg)\n1000,100,45\n100,200,45\n10,300,45\n1,400,45\n"
        df_mc_p, _ = P.extrair_solartron_eis(csv_menos_cap, inverter_sinal_zim=False)
        assert (df_mc_p["Z_imag"] < 0.0).all()

        # '-Phase (deg)' indutivo (-45) no modo auto -> não sofre dupla inversão nos 3 leitores (Z_imag > 0)
        csv_menos_ind = b"Freq (Hz),|Z| (Ohm),-Phase (deg)\n1000,100,-45\n100,200,-45\n10,300,-45\n1,400,-45\n"
        df_mi_p, _ = P.extrair_solartron_eis(csv_menos_ind, inverter_sinal_zim=None)
        esp_mi_e = E.ler_csv_eis(csv_menos_ind, "ind.csv", inverter_sinal_zim=None)
        esp_mi_i = IMP.ler_espectro_impedancia(csv_menos_ind, "ind.csv", inverter_sinal_zim=None)
        assert (df_mi_p["Z_imag"] > 0.0).all()
        assert (esp_mi_e.df["Z_imag"] > 0.0).all()
        assert (esp_mi_i.df["Z_imag"] > 0.0).all()

    def test_primeira_linha_parcialmente_vazia_preserva_cabecalho_e_unidades(self):
        raw = (
            "Freq (kHz),Z' (kOhm),-Z'' (kOhm)\n"
            "1000,,\n"
            "100,120,200\n"
            "10,200,400\n"
            "1,400,500\n"
            "0.1,600,450\n"
        ).encode("utf-8")

        df_p, meta_p = P.extrair_solartron_eis(raw)
        esp_e = E.ler_csv_eis(raw, "linha1_vazia.csv")
        esp_i = IMP.ler_espectro_impedancia(raw, "linha1_vazia.csv")

        assert meta_p.tem_cabecalho is True
        for df_res in (df_p, esp_e.df, esp_i.df):
            assert len(df_res) == 4
            assert df_res["Freq"].iloc[0] == pytest.approx(1.0e5)
            assert df_res["Z_real"].iloc[0] == pytest.approx(1.2e5)
            assert df_res["Z_imag"].iloc[0] == pytest.approx(-2.0e5)


class TestQualidadeEixosEFormatacaoSegura:
    def test_wrap_around_fase_180_nao_dispara_falso_ruido(self):
        f = np.logspace(4, 0, 21)
        ph = np.full_like(f, -178.0)
        ph[10:] = 179.0  # salto real de apenas 3° cruzando ±180°
        zr = 1e4 * np.cos(np.deg2rad(ph))
        zi = 1e4 * np.sin(np.deg2rad(ph))
        df_wrap = IMP.calcular_grandezas_impedancia(pd.DataFrame({"Freq": f, "Z_real": zr, "Z_imag": zi}))
        _, qual_wrap = IMP.avaliar_qualidade_espectro(df_wrap)
        assert qual_wrap.n_ruido_extremo == 0

        # Salto isolado real de ~90° continua sendo sinalizado
        ph_salto = np.full_like(f, -45.0)
        ph_salto[10] = 45.0
        df_salto = IMP.calcular_grandezas_impedancia(
            pd.DataFrame({"Freq": f, "Z_real": 1e4 * np.cos(np.deg2rad(ph_salto)), "Z_imag": 1e4 * np.sin(np.deg2rad(ph_salto))})
        )
        _, qual_salto = IMP.avaliar_qualidade_espectro(df_salto)
        assert qual_salto.n_ruido_extremo >= 1

    def test_guarda_eixos_negativos_e_formatacao_nao_finita(self):
        fig, ax = plt.subplots()
        try:
            ax.plot([-50.0, -20.0], [-100.0, -40.0], "o")
            A03._ajustar_origem_eixo_positivo(ax, aplicar_x=True, aplicar_y=True)
            assert not ax.xaxis_inverted()
            assert not ax.yaxis_inverted()
            assert ax.get_xlim()[1] < 0.0
            assert ax.get_ylim()[1] < 0.0
        finally:
            plt.close(fig)
        assert plt.get_fignums() == []

        assert A03._formatar_freq_pico_eis(float("nan")) == "—"
        assert A03._formatar_freq_pico_eis(float("inf")) == "—"
        assert A03._formatar_freq_pico_eis(0.001) == "1.000e-03"
        assert A03._formatar_freq_pico_eis(25.5) == "25.50"

        linhas_tex = A04._formatar_derivados_zview_markdown(
            {
                "C1_eff (F)": float("nan"),
                "C1_brug (F)": float("inf"),
                "tau1 (s)": float("nan"),
                "f_pico1 (Hz)": float("nan"),
                "C2_eff (F)": 1.2e-7,
                "tau2 (s)": float("inf"),
                "f_pico2 (Hz)": 0.0025,
            }
        )
        texto_tex = "\n".join(linhas_tex)
        assert "nan" not in texto_tex.lower()
        assert "inf" not in texto_tex.lower()
        assert r"\text{—}" in texto_tex
        assert r"\text{— (sem Rs)}" in texto_tex
        assert "2.500e-03" in texto_tex
