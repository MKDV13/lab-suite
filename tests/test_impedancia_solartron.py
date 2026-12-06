# -*- coding: utf-8 -*-
"""
tests/test_impedancia_solartron.py
Testes unitários para `addons/addon_impedancia_solartron.py`:
  - Leitura resiliente de exportações Solartron / SMaRT (cabeçalho, `;`, vírgula decimal, colunas extras e entrada polar)
  - Cálculos exatos de admitância, capacitância complexa, pico de -Z'', τ_RC e f_-45°
  - Geometria opcional (sem geometria, apenas área A, área A + espessura d)
  - Detecção não destrutiva de qualidade (-Z'' <= 0, Z' <= 0 e ruído extremo)
  - Comparação entre condições, gráficos puros (`Agg` + `plt.close`), `.zip` e `core/resultados.py`
"""

import io
import math
import sys
import zipfile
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

from addons import addon_impedancia_solartron as imp  # noqa: E402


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


def _simular_randles_bytes(
    r_s: float = 100.0,
    r_1: float = 1000.0,
    c_1: float = 1e-6,
    freqs: np.ndarray | None = None,
    *,
    sep: str = ";",
    dec: str = ",",
    com_cabecalho_smart: bool = True,
    com_colunas_extras: bool = True,
) -> bytes:
    if freqs is None:
        freqs = np.logspace(5, -1, 49)
    w = 2.0 * np.pi * freqs
    z = r_s + r_1 / (1.0 + 1j * w * r_1 * c_1)
    y = 1.0 / z
    c_star = y / (1j * w)
    c_re = c_star.real
    c_im = -c_star.imag

    linhas = []
    if com_cabecalho_smart:
        linhas.extend(
            [
                "Solartron Analytical SMaRT Export",
                "AC Level (V): 0,1",
                "DC Level (V): 0,0",
                "Temperature (C): 25,0",
                "",
            ]
        )

    if com_colunas_extras:
        cols = ["Frequency (Hz)", "Z' (Ohm)", "Z'' (Ohm)", "Time (s)", "Temperature (C)", "C' (F)", "C'' (F)", "Status"]
    else:
        cols = ["Frequency (Hz)", "Z' (Ohm)", "Z'' (Ohm)"]
    linhas.append(sep.join(cols))

    def _fmt(v: float) -> str:
        s = f"{v:.8g}"
        return s.replace(".", dec)

    for idx, f_val in enumerate(freqs):
        if com_colunas_extras:
            vals = [
                _fmt(f_val),
                _fmt(z[idx].real),
                _fmt(z[idx].imag),
                _fmt(idx * 0.5),
                _fmt(25.0),
                _fmt(c_re[idx]),
                _fmt(c_im[idx]),
                "OK",
            ]
        else:
            vals = [_fmt(f_val), _fmt(z[idx].real), _fmt(z[idx].imag)]
        linhas.append(sep.join(vals))

    return "\n".join(linhas).encode("utf-8")


class TestLeituraSolartronSMaRT:
    def test_leitura_smart_virgula_decimal_cabecalho_e_colunas_extras(self):
        conteudo = _simular_randles_bytes(
            r_s=100.0,
            r_1=1000.0,
            c_1=1e-6,
            sep=";",
            dec=",",
            com_cabecalho_smart=True,
            com_colunas_extras=True,
        )
        esp = imp.ler_espectro_impedancia(conteudo, "P3HT_antes_100mV.csv")
        assert esp.metadados.amostra == "P3HT"
        assert esp.metadados.condicao == "antes"
        assert esp.metadados_cabecalho.get("AC Level (V)") == "0,1"
        assert esp.colunas_mapeadas["Freq"] == "Frequency (Hz)"
        assert esp.colunas_mapeadas["Z_real"] == "Z' (Ohm)"
        assert esp.colunas_mapeadas["Z_imag"] == "Z'' (Ohm)"
        assert esp.colunas_mapeadas["C_real_arq"] == "C' (F)"
        assert "Time_arq" in esp.df.columns
        assert "Temperature_arq" in esp.df.columns
        assert len(esp.df) == 49
        assert esp.df["Freq"].is_monotonic_decreasing
        assert esp.qualidade.n_duvidosos == 0

    def test_leitura_formato_polar_e_sem_extensao(self):
        freqs = np.logspace(4, 0, 25)
        w = 2.0 * np.pi * freqs
        c_serie = 1e-6
        r_serie = 50.0
        z = r_serie + 1.0 / (1j * w * c_serie)
        z_mod = np.abs(z)
        phase = np.rad2deg(np.angle(z))
        df_polar = pd.DataFrame({"Freq (Hz)": freqs, "|Z| (Ohm)": z_mod, "Phase (deg)": phase})
        csv_bytes = df_polar.to_csv(index=False).encode("utf-8")

        esp = imp.ler_espectro_impedancia(csv_bytes, "EGT_porta_0V")
        assert len(esp.df) == 25
        assert np.allclose(esp.df["Z_real"].to_numpy(), r_serie, rtol=1e-4)

        w_ord = 2.0 * np.pi * esp.df["Freq"].to_numpy()
        c_re_esperado = c_serie / (1.0 + (w_ord * r_serie * c_serie) ** 2)
        assert np.allclose(esp.df["C_real_F"].to_numpy(), c_re_esperado, rtol=1e-3)
        # No patamar de baixa frequência (1 Hz), C' converge para C_serie
        assert esp.df["C_real_F"].iloc[-1] == pytest.approx(c_serie, rel=1e-4)

        met = imp.extrair_metricas_impedancia(esp)
        f_45_esperado = 1.0 / (2.0 * math.pi * r_serie * c_serie)
        assert met["f_45deg_Hz"] == pytest.approx(f_45_esperado, rel=2e-2)
        assert met["f_pico_cim_Hz"] == pytest.approx(f_45_esperado, rel=3e-2)


class TestFisicaCapacitanciaEGeometria:
    def test_randles_recupera_tau_rc_capacitancia_e_admitancia_exatos(self):
        r_s, r_1, c_1 = 50.0, 2000.0, 2.5e-6
        tau_esperado = r_1 * c_1  # 5e-3 s => f_pico ~ 31.83 Hz
        f_pico_esperado = 1.0 / (2.0 * math.pi * tau_esperado)

        conteudo = _simular_randles_bytes(
            r_s=r_s, r_1=r_1, c_1=c_1, com_cabecalho_smart=False, com_colunas_extras=False
        )
        esp = imp.ler_espectro_impedancia(conteudo, "Filme_RC.csv")

        # Sem geometria: métrica funciona normalmente e não exige A nem d
        met = imp.extrair_metricas_impedancia(esp, freq_refs=(0.1, 100.0, 1e5))
        assert met["R_HF_Ohm"] == pytest.approx(r_s, rel=5e-2)
        assert met["Z_mod_BF_Ohm"] == pytest.approx(r_s + r_1, rel=5e-2)
        assert met["f_pico_zim_Hz"] == pytest.approx(f_pico_esperado, rel=3e-2)
        assert met["tau_RC_s"] == pytest.approx(tau_esperado, rel=3e-2)
        assert met["minus_Z_imag_pico_Ohm"] == pytest.approx(r_1 / 2.0, rel=3e-2)

        # Em alta frequência (100 kHz), C' na série RC é próximo da queda capacitiva,
        # e em paralelo R||C puro (Rs=0) C' == c_1 em toda a banda:
        freqs = np.logspace(4, 0, 25)
        w = 2.0 * np.pi * freqs
        z_par = r_1 / (1.0 + 1j * w * r_1 * c_1)
        bytes_par = "\n".join(
            ["Freq,Z',Z''"] + [f"{f},{zi.real},{zi.imag}" for f, zi in zip(freqs, z_par)]
        ).encode("utf-8")
        esp_par = imp.ler_espectro_impedancia(bytes_par, "Paralelo_RC.csv")
        assert np.allclose(esp_par.df["C_real_F"].to_numpy(), c_1, rtol=1e-6)
        assert np.allclose(esp_par.df["G_S"].to_numpy(), 1.0 / r_1, rtol=1e-6)

    def test_geometria_opcional_area_e_dieletrico(self):
        # Capacitor em paralelo com R=1e5 Ohm, C=1e-8 F, A=0.5 cm^2, d=100 nm
        r_1, c_1 = 1e5, 1e-8
        area_cm2, esp_nm = 0.5, 100.0
        freqs = np.logspace(5, 1, 21)
        w = 2.0 * np.pi * freqs
        z = r_1 / (1.0 + 1j * w * r_1 * c_1)
        bytes_rc = "\n".join(["Freq,Z',Z''"] + [f"{f},{zi.real},{zi.imag}" for f, zi in zip(freqs, z)]).encode("utf-8")

        geom_area = imp.GeometriaDispositivo(area_cm2=area_cm2)
        esp_a = imp.ler_espectro_impedancia(bytes_rc, "Filme_A.csv", geometria=geom_area)
        assert "C_esp_F_cm2" in esp_a.df.columns
        assert "eps_real" not in esp_a.df.columns
        assert np.allclose(esp_a.df["C_esp_F_cm2"].to_numpy(), c_1 / area_cm2, rtol=1e-6)

        geom_full = imp.GeometriaDispositivo(area_cm2=area_cm2, espessura_nm=esp_nm)
        esp_full = imp.ler_espectro_impedancia(bytes_rc, "Filme_Ad.csv", geometria=geom_full)
        c0_esp = imp.EPSILON_0_F_M * (area_cm2 * 1e-4) / (esp_nm * 1e-9)
        sigma_esp = (1.0 / r_1) * (esp_nm * 1e-9) / (area_cm2 * 1e-4)
        assert np.allclose(esp_full.df["eps_real"].to_numpy(), c_1 / c0_esp, rtol=1e-6)
        assert np.allclose(esp_full.df["sigma_ac_S_m"].to_numpy(), sigma_esp, rtol=1e-6)

        met_full = imp.extrair_metricas_impedancia(esp_full, geometria=geom_full)
        assert met_full["eps_real_MF"] == pytest.approx(c_1 / c0_esp, rel=1e-5)


class TestQualidadeComparacaoEExportacao:
    def test_sinaliza_pontos_duvidosos_sem_apagar_dados_brutos(self):
        freqs = np.logspace(4, 0, 15)
        w = 2.0 * np.pi * freqs
        z = 50.0 + 1000.0 / (1.0 + 1j * w * 1000.0 * 1e-6)
        zr = z.real.copy()
        zi = z.imag.copy()
        # Injeta 1 ponto indutivo em alta frequência (Z'' > 0 => -Z'' < 0) e 1 spike ruidoso
        zi[0] = +80.0
        zr[7] = zr[7] * 25.0
        zi[7] = zi[7] * 25.0

        bytes_art = "\n".join(["Freq,Z',Z''"] + [f"{f},{r},{im}" for f, r, im in zip(freqs, zr, zi)]).encode("utf-8")
        # Forçar manter sinal para preservar Z''=+80 como indutivo
        esp = imp.ler_espectro_impedancia(bytes_art, "Artefato.csv", inverter_sinal_zim=False)

        assert len(esp.df) == 15  # nenhum ponto apagado!
        assert esp.qualidade.n_indutivos == 1
        assert esp.qualidade.n_ruido_extremo >= 1
        assert esp.qualidade.n_duvidosos >= 2
        assert bool(esp.df["flag_indutivo"].iloc[0]) is True

        # Com excluir_duvidosos=True, n_pontos bruto continua 15 mas análise limpa recupera o arco sem o spike
        met_limpo = imp.extrair_metricas_impedancia(esp, excluir_duvidosos=True)
        assert met_limpo["n_pontos"] == 15
        assert met_limpo["n_pontos_analisados"] < 15
        assert met_limpo["minus_Z_imag_pico_Ohm"] < 700.0

    def test_comparacao_condicoes_plots_zip_e_registro(self):
        b1 = _simular_randles_bytes(r_s=100.0, r_1=1000.0, c_1=1e-6, com_cabecalho_smart=False, com_colunas_extras=False)
        b2 = _simular_randles_bytes(r_s=100.0, r_1=2000.0, c_1=1e-6, com_cabecalho_smart=False, com_colunas_extras=False)
        e1 = imp.ler_espectro_impedancia(b1, "P3HT_antes.csv")
        e2 = imp.ler_espectro_impedancia(b2, "P3HT_durante_NH3.csv")

        m1 = imp.extrair_metricas_impedancia(e1, freq_refs=(0.1, 100.0, 1e5))
        m2 = imp.extrair_metricas_impedancia(e2, freq_refs=(0.1, 100.0, 1e5))
        linhas = [{"Rotulo": "Antes", **m1}, {"Rotulo": "NH3", **m2}]
        comp = imp.comparar_espectros_impedancia(linhas, indice_referencia=0)
        assert len(comp) == 2
        assert comp.loc[1, "Razão τ_RC / τ_ref"] == pytest.approx(2.0, rel=5e-2)
        assert comp.loc[1, "Δτ_RC (%)"] == pytest.approx(100.0, rel=5e-2)

        cfg = _cfg_teste()
        series = [
            {"label": "Antes", "df": e1.df},
            {"label": "NH3", "df": e2.df},
        ]
        f_nyq = imp.plotar_nyquist_impedancia(series, cfg)
        f_bode = imp.plotar_bode_impedancia(series, cfg)
        f_cap = imp.plotar_capacitancia_impedancia(series, cfg)
        f_adm = imp.plotar_admitancia_impedancia(series, cfg)

        zip_bytes = imp.construir_pacote_zip_impedancia(
            cfg,
            df_resumo=pd.DataFrame(linhas),
            df_comparacao=comp,
            espectros_proc=series,
            figuras={
                "figuras/nyquist": f_nyq,
                "figuras/bode": f_bode,
                "figuras/capacitancia": f_cap,
                "figuras/admitancia": f_adm,
            },
            metadados={"modulo": imp.TITLE},
        )
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            nomes = set(zf.namelist())
            assert "tabelas/resumo_impedancia_solartron.csv" in nomes
            assert "tabelas/comparacao_condicoes.csv" in nomes
            assert "dados/espectro_Antes.csv" in nomes
            assert "figuras/nyquist.png" in nomes
            assert "figuras/bode.png" in nomes
            assert "figuras/capacitancia.png" in nomes
            assert "figuras/admitancia.png" in nomes
            assert "MANIFEST.json" in nomes

        payload, unids = imp.metricas_para_registro_impedancia(m1)
        assert set(unids.keys()) == set(payload.keys())
        assert payload["R_HF_Ohm"] == pytest.approx(100.0, rel=5e-2)

    def test_virgula_tres_casas_com_ponto_em_coluna_texto_e_formatacao_resumo(self):
        conteudo = (
            "Solartron SMaRT Export\n"
            "AC Level (V): 0,1\n"
            "Frequency (Hz);Z' (Ohm);Z'' (Ohm);Status\n"
            "1,000000E+05;575,528;-12,340;OK.\n"
            "1,000000E+03;812,415;-245,110;OK.\n"
            "1,000000E+01;1205,125;-89,450;OK.\n"
            "1,000000E-01;1250,000;-2,100;OK.\n"
        ).encode("utf-8")

        esp = imp.ler_espectro_impedancia(conteudo, "P3HT_smart_ok_ponto.csv")
        assert esp.df["Z_real"].iloc[0] == pytest.approx(575.528, rel=1e-6)
        assert esp.df["Z_real"].iloc[1] == pytest.approx(812.415, rel=1e-6)

        met = imp.extrair_metricas_impedancia(esp)
        df_num = pd.DataFrame([{"Rotulo": "Teste", **met}])
        r_hf_orig = float(df_num.loc[0, "R_HF_Ohm"])

        df_pt = imp.formatar_tabela_resumo_impedancia(df_num, usar_virgula=True)
        df_en = imp.formatar_tabela_resumo_impedancia(df_num, usar_virgula=False)
        assert float(df_num.loc[0, "R_HF_Ohm"]) == pytest.approx(r_hf_orig, rel=1e-12)
        assert "," in str(df_pt.loc[0, "R_HF_Ohm"])
        assert "." in str(df_en.loc[0, "R_HF_Ohm"])
        assert str(df_pt.loc[0, "n_pontos"]) == "4"


class TestEstiloAddon3EControlesSubabas:
    def test_nyquist_estilo_addon3_decadas_escala_igualada_manual_e_anotacao(self):
        geom = imp.GeometriaDispositivo(area_cm2=0.25)
        b = _simular_randles_bytes(r_s=100.0, r_1=2000.0, c_1=1e-6, com_cabecalho_smart=False, com_colunas_extras=False)
        esp = imp.ler_espectro_impedancia(b, "S1_antes.csv", geometria=geom)
        series = [{"label": "S1 Antes", "color": "#8C8C8C", "marker": "s", "df": esp.df}]
        cfg = _cfg_teste()

        fig_eq = imp.plotar_nyquist_impedancia(
            series,
            cfg,
            normalizado_area=False,
            aspecto_1_1=True,
            conectar_linhas=True,
            marcar_decadas=True,
            exibir_cauda_indutiva=False,
            unidade_z="kΩ",
            modo_escala="igualada_auto",
            anotacao_interna="S1 - 342 kΩ\\nS2 - 624 kΩ",
            legenda_loc="upper left",
            titulo="Nyquist Estilo Add-on 3",
        )
        ax_eq = fig_eq.axes[0]
        assert ax_eq.get_title() == "Nyquist Estilo Add-on 3"
        assert "kΩ" in ax_eq.get_xlabel()
        assert ax_eq.get_xlim() == ax_eq.get_ylim()
        assert ax_eq.get_xlim()[0] == pytest.approx(0.0)
        assert any("S1 - 342 kΩ\nS2 - 624 kΩ" == t.get_text() for t in ax_eq.texts)
        assert len(ax_eq.lines) > 1  # curva + destaques circulares das décadas 10^n
        plt.close(fig_eq)

        fig_man = imp.plotar_nyquist_impedancia(
            series,
            cfg,
            normalizado_area=True,
            exibir_cauda_indutiva=True,
            modo_escala="manual",
            z_min_manual=-10.0,
            z_max_manual=600.0,
        )
        ax_man = fig_man.axes[0]
        assert "cm²" in ax_man.get_xlabel()
        assert ax_man.get_xlim() == pytest.approx((-10.0, 600.0))
        assert ax_man.get_ylim() == pytest.approx((-10.0, 600.0))
        plt.close(fig_man)

    def test_bode_estilo_addon3_re_im_cheio_vazado_e_modulo_fase_opcoes(self):
        b = _simular_randles_bytes(r_s=100.0, r_1=2000.0, c_1=1e-6, com_cabecalho_smart=False, com_colunas_extras=False)
        esp = imp.ler_espectro_impedancia(b, "S1_bode.csv")
        series = [{"label": "S1", "color": "#29D9EB", "marker": "o", "df": esp.df}]
        cfg = _cfg_teste()

        fig_reim = imp.plotar_bode_impedancia(
            series,
            cfg,
            modo="re_im",
            unidade_z="kΩ",
            modo_escala="igualada_auto",
            legenda_loc="center left",
            titulo="Bode Z' e -Z''",
        )
        ax1, ax2 = fig_reim.axes[0], fig_reim.axes[1]
        assert ax1.get_yscale() == "linear"
        assert ax1.get_ylim() == pytest.approx(ax2.get_ylim())
        assert ax1.lines[0].get_markerfacecolor() == "#29D9EB"
        assert ax2.lines[0].get_markerfacecolor() == "white"
        assert ax2.lines[0].get_markeredgecolor() == "#29D9EB"
        textos_leg = [t.get_text() for t in ax1.get_legend().get_texts()]
        assert "Z'" in textos_leg and "-Z''" in textos_leg
        plt.close(fig_reim)

        fig_mf_inv = imp.plotar_bode_impedancia(
            series,
            cfg,
            modo="modulo_fase",
            log_y_principal=False,
            fase_invertida=True,
            modo_escala="manual",
            z_min_manual=0.0,
            z_max_manual=3000.0,
            unidade_z="Ω",
        )
        ax1_mf, ax2_mf = fig_mf_inv.axes[0], fig_mf_inv.axes[1]
        assert ax1_mf.get_yscale() == "linear"
        assert ax1_mf.get_ylim() == pytest.approx((0.0, 3000.0))
        assert "-Fase" in ax2_mf.get_ylabel()
        assert float(np.max(ax2_mf.lines[0].get_ydata())) > 0.0  # -θ capacitivo positivo
        plt.close(fig_mf_inv)

        fig_mf_bruto = imp.plotar_bode_impedancia(
            series,
            cfg,
            modo="modulo_fase",
            log_y_principal=True,
            fase_invertida=False,
            notacao_potencia=False,
        )
        assert fig_mf_bruto.axes[0].get_yscale() == "log"
        assert float(np.min(fig_mf_bruto.axes[1].lines[0].get_ydata())) < 0.0
        plt.close(fig_mf_bruto)

    def test_capacitancia_componentes_escalas_e_erro_sem_geometria(self):
        b = _simular_randles_bytes(r_s=100.0, r_1=1000.0, c_1=1e-6, com_cabecalho_smart=False, com_colunas_extras=False)
        esp_sem = imp.ler_espectro_impedancia(b, "SemGeom.csv")
        cfg = _cfg_teste()

        with pytest.raises(ValueError, match="área ativa"):
            imp.plotar_capacitancia_impedancia([{"label": "Sem", "df": esp_sem.df}], cfg, modo="especifica")
        with pytest.raises(ValueError, match="espessura"):
            imp.plotar_capacitancia_impedancia([{"label": "Sem", "df": esp_sem.df}], cfg, modo="dieletrica")

        geom = imp.GeometriaDispositivo(area_cm2=0.5, espessura_nm=100.0)
        esp_com = imp.ler_espectro_impedancia(b, "ComGeom.csv", geometria=geom)
        series = [{"label": "Com", "df": esp_com.df}]

        for modo_c in ("absoluta", "c_real", "c_imag", "tan_delta", "especifica", "dieletrica", "eps_real"):
            fig = imp.plotar_capacitancia_impedancia(
                series,
                cfg,
                modo=modo_c,
                log_x=False,
                log_y=False,
                titulo=f"Cap {modo_c}",
            )
            assert fig.axes[0].get_xscale() == "linear"
            assert fig.axes[0].get_yscale() == "linear"
            assert fig.axes[0].get_title() == f"Cap {modo_c}"
            plt.close(fig)

    def test_admitancia_modos_escalas_resumo_e_erro_sem_geometria(self):
        b = _simular_randles_bytes(r_s=100.0, r_1=1000.0, c_1=1e-6, com_cabecalho_smart=False, com_colunas_extras=False)
        esp_sem = imp.ler_espectro_impedancia(b, "AdmSem.csv")
        cfg = _cfg_teste()

        with pytest.raises(ValueError, match="espessura"):
            imp.plotar_admitancia_impedancia([{"label": "Sem", "df": esp_sem.df}], cfg, modo="sigma_ac")

        geom = imp.GeometriaDispositivo(area_cm2=0.5, espessura_nm=100.0)
        esp_com = imp.ler_espectro_impedancia(b, "AdmCom.csv", geometria=geom)
        series = [{"label": "Com", "df": esp_com.df}]

        for modo_a in ("admitancia", "condutancia", "susceptancia", "sigma_ac"):
            fig = imp.plotar_admitancia_impedancia(series, cfg, modo=modo_a, log_x=True, log_y=True)
            assert fig.axes[0].get_xscale() == "log"
            assert fig.axes[0].get_yscale() == "log"
            plt.close(fig)

        df_adm = imp.resumo_admitancia_impedancia(series, incluir_sigma=True)
        assert len(df_adm) == 1
        assert {"Espectro", "G_BF_S", "G_AF_S", "sigma_ac_BF_S_m"}.issubset(df_adm.columns)

    def test_filtro_grupos_e_ordenacao_tabela_resumo(self):
        b1 = _simular_randles_bytes(r_s=50.0, r_1=1000.0, c_1=1e-6, com_cabecalho_smart=False, com_colunas_extras=False)
        b2 = _simular_randles_bytes(r_s=250.0, r_1=2000.0, c_1=1e-6, com_cabecalho_smart=False, com_colunas_extras=False)
        e1 = imp.ler_espectro_impedancia(b1, "Amostra_A.csv")
        e2 = imp.ler_espectro_impedancia(b2, "Amostra_B.csv")
        df_res = pd.DataFrame(
            [
                {"Rotulo": "A", "Amostra": "A", "Condicao": "Padrão", "Arquivo": "Amostra_A.csv", **imp.extrair_metricas_impedancia(e1)},
                {"Rotulo": "B", "Amostra": "B", "Condicao": "Padrão", "Arquivo": "Amostra_B.csv", **imp.extrair_metricas_impedancia(e2)},
            ]
        )
        orig_cols = list(df_res.columns)

        df_filt = imp.filtrar_e_ordenar_resumo_impedancia(
            df_res,
            grupos_ativos=["Relaxação & τ_RC"],
            ordenar_por="R_HF_Ohm",
            ascendente=False,
        )
        assert list(df_res.columns) == orig_cols
        assert df_filt.loc[0, "Rotulo"] == "B"
        assert "tau_RC_s" in df_filt.columns
        assert "Z_mod_BF_Ohm" not in df_filt.columns


class TestPersonalizacaoCurvasERecorteFrequencia:
    def test_recorte_faixa_log_frequencia_e_limites(self):
        b1 = _simular_randles_bytes(
            freqs=np.logspace(5, -1, 25),
            com_cabecalho_smart=False,
            com_colunas_extras=False,
        )
        b2 = _simular_randles_bytes(
            freqs=np.logspace(4, 0, 17),
            com_cabecalho_smart=False,
            com_colunas_extras=False,
        )
        e1 = imp.ler_espectro_impedancia(b1, "S1_banda.csv")
        e2 = imp.ler_espectro_impedancia(b2, "S2_banda.csv")

        log_min, log_max = imp.calcular_limites_log_frequencia([e1, e2])
        assert log_min == pytest.approx(-1.0)
        assert log_max == pytest.approx(5.0)

        # Sem recorte devolve o próprio espectro intacto
        assert imp.recortar_espectro_por_frequencia(e1, None) is e1

        # Recorte [1.0, 3.0] => 10 Hz até 1000 Hz sem mutar original
        e1_rec = imp.recortar_espectro_por_frequencia(e1, (1.0, 3.0))
        assert e1_rec is not None
        assert len(e1.df) == 25
        assert len(e1_rec.df) < 25
        assert float(e1_rec.df["Freq"].min()) >= 10.0 * (1.0 - 1e-4)
        assert float(e1_rec.df["Freq"].max()) <= 1000.0 * (1.0 + 1e-4)
        assert e1_rec.qualidade.n_total == len(e1_rec.df)

        # Janela sem pontos devolve None graciosamente
        assert imp.recortar_espectro_por_frequencia(e2, (6.0, 7.0)) is None

    def test_personalizacao_curvas_exibir_legenda_cor_marcador_e_propagacao(self):
        b1 = _simular_randles_bytes(r_s=100.0, r_1=1000.0, c_1=1e-6, com_cabecalho_smart=False, com_colunas_extras=False)
        b2 = _simular_randles_bytes(r_s=150.0, r_1=1800.0, c_1=1e-6, com_cabecalho_smart=False, com_colunas_extras=False)
        b3 = _simular_randles_bytes(r_s=200.0, r_1=2500.0, c_1=1e-6, com_cabecalho_smart=False, com_colunas_extras=False)

        e1 = imp.ler_espectro_impedancia(b1, "P3HT_antes.csv")
        e2 = imp.ler_espectro_impedancia(b2, "P3HT_oculto.csv")
        e3 = imp.ler_espectro_impedancia(b3, "P3HT_apos.csv")

        pares = [(e1, e1.metadados), (e2, e2.metadados), (e3, e3.metadados)]
        configs = [
            {"ativa": True, "label": "Condição Custom", "color": "#E60000", "marker": "D"},
            {"ativa": False, "label": "Não deve aparecer", "color": "#000000", "marker": "X"},
            {"ativa": True, "label": "Condição Custom", "color": "#0072B2", "marker": "^"},
        ]
        cfg = _cfg_teste()
        ativas = imp.aplicar_personalizacao_curvas(pares, configs, cfg, faixa_log_f=(0.0, 4.0))

        assert len(ativas) == 2
        assert ativas[0]["label"] == "Condição Custom"
        assert ativas[1]["label"] == "Condição Custom [P3HT_apos.csv]"  # desambiguada
        assert ativas[0]["color"] == "#E60000"
        assert ativas[1]["color"] == "#0072B2"
        assert ativas[0]["marker"] == "D"
        assert ativas[1]["marker"] == "^"

        series = [
            {
                "label": item["label"],
                "color": item["color"],
                "marker": item["marker"],
                "df": imp.calcular_grandezas_impedancia(item["espectro"].df),
            }
            for item in ativas
        ]

        # Nyquist aplica cores, marcadores e legendas personalizadas
        f_nyq = imp.plotar_nyquist_impedancia(series, cfg)
        ax_n = f_nyq.axes[0]
        assert ax_n.lines[0].get_color() == "#E60000"
        assert ax_n.lines[0].get_marker() == "D"
        assert ax_n.lines[1].get_color() == "#0072B2"
        assert ax_n.lines[1].get_marker() == "^"
        leg_n = [t.get_text() for t in ax_n.get_legend().get_texts()]
        assert "Condição Custom" in leg_n
        assert "Condição Custom [P3HT_apos.csv]" in leg_n
        plt.close(f_nyq)

        # Bode preserva marcador cheio em ax1 e marcador vazado em ax2 com mesma cor/marcador
        f_bode = imp.plotar_bode_impedancia(series, cfg, modo="re_im")
        ax_b1, ax_b2 = f_bode.axes[0], f_bode.axes[1]
        assert ax_b1.lines[0].get_markerfacecolor() == "#E60000"
        assert ax_b1.lines[0].get_marker() == "D"
        assert ax_b2.lines[0].get_markerfacecolor() == "white"
        assert ax_b2.lines[0].get_markeredgecolor() == "#E60000"
        assert ax_b2.lines[0].get_marker() == "D"
        assert ax_b1.lines[1].get_markerfacecolor() == "#0072B2"
        assert ax_b2.lines[1].get_markeredgecolor() == "#0072B2"
        plt.close(f_bode)

        # Capacitância & Admitância também respeitam cores, marcadores e rótulos personalizados
        f_cap = imp.plotar_capacitancia_impedancia(series, cfg, modo="absoluta")
        assert f_cap.axes[0].lines[0].get_color() == "#E60000"
        assert f_cap.axes[0].lines[0].get_marker() == "D"
        assert f_cap.axes[1].lines[1].get_markerfacecolor() == "white"
        assert f_cap.axes[1].lines[1].get_markeredgecolor() == "#0072B2"
        plt.close(f_cap)

        f_adm = imp.plotar_admitancia_impedancia(series, cfg, modo="admitancia")
        assert f_adm.axes[0].lines[0].get_color() == "#E60000"
        assert f_adm.axes[0].lines[0].get_marker() == "D"
        plt.close(f_adm)


class TestAuditoriaCasosDeBordaERegressao:
    def test_comparacao_com_none_ou_nan_e_formatacao_coluna_booleana(self):
        linhas = [
            {"Rotulo": "A", "Z_mod_BF_Ohm": 100.0, "Phase_BF_deg": None, "tau_RC_s": float("nan")},
            {"Rotulo": "B", "Z_mod_BF_Ohm": 200.0, "Phase_BF_deg": -20.0, "tau_RC_s": 0.01},
        ]
        comp = imp.comparar_espectros_impedancia(linhas, indice_referencia=0)
        assert pd.isna(comp.loc[0, "ΔFase_BF (°)"])
        assert pd.isna(comp.loc[1, "ΔFase_BF (°)"])
        assert comp.loc[1, "Δ|Z|_BF (%)"] == pytest.approx(100.0)

        df_bool = pd.DataFrame({"Rotulo": ["A", "B"], "Ativo": [True, False], "R_HF_Ohm": [10.0, np.nan]})
        df_fmt = imp.formatar_tabela_resumo_impedancia(df_bool, usar_virgula=True)
        assert list(df_fmt["Ativo"]) == [True, False]
        assert str(df_fmt.loc[1, "R_HF_Ohm"]) == "—"

    def test_desambiguacao_tres_legendas_iguais_e_colisao_nomes_zip(self):
        b = _simular_randles_bytes(com_cabecalho_smart=False, com_colunas_extras=False)
        esp = imp.ler_espectro_impedancia(b, "Mesmo.csv")
        pares = [(esp, esp.metadados)] * 3
        cfgs = [{"ativa": True, "label": "Duplicada"}] * 3
        ativas = imp.aplicar_personalizacao_curvas(pares, cfgs, _cfg_teste())
        rotulos = [c["label"] for c in ativas]
        assert len(rotulos) == 3
        assert len(set(rotulos)) == 3

        series = [{"label": "S1 (antes)", "df": esp.df}, {"label": "S1 antes", "df": esp.df.head(5)}]
        zip_bytes = imp.construir_pacote_zip_impedancia(
            _cfg_teste(),
            df_resumo=pd.DataFrame([{"Rotulo": "S1"}]),
            df_comparacao=None,
            espectros_proc=series,
            figuras={},
        )
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            arquivos_dados = sorted(n for n in zf.namelist() if n.startswith("dados/"))
            assert len(arquivos_dados) == 2

    def test_espectro_degenerado_zero_negativo_ou_indutivo_nao_quebra_log_nem_vaza_figuras(self):
        import warnings
        from core.presets_export import figura_para_bytes

        cfg = _cfg_teste()

        # 1. Tudo zero (Z'=0, Z''=0)
        e_zero = imp.ler_espectro_impedancia(b"Freq,Z',Z''\n1000,0,0\n100,0,0\n10,0,0\n", "allzero.csv")
        m_zero = imp.extrair_metricas_impedancia(e_zero)
        assert math.isnan(m_zero["tau_RC_s"])
        s_zero = [{"label": "Zero", "df": e_zero.df}]
        for fn in (
            lambda: imp.plotar_nyquist_impedancia(s_zero, cfg, aspecto_1_1=True),
            lambda: imp.plotar_bode_impedancia(s_zero, cfg, modo="modulo_fase"),
            lambda: imp.plotar_bode_impedancia(s_zero, cfg, modo="re_im", log_y_principal=True),
            lambda: imp.plotar_capacitancia_impedancia(s_zero, cfg, modo="absoluta"),
            lambda: imp.plotar_admitancia_impedancia(s_zero, cfg, modo="admitancia"),
        ):
            fig = fn()
            img = figura_para_bytes(fig, cfg)
            plt.close(fig)
            assert len(img) > 0

        # 2. Z' negativo em todos os pontos com Bode re_im log_y_principal=True
        e_neg = imp.ler_espectro_impedancia(b"Freq,Z',Z''\n1000,-5,-1\n100,-10,-5\n10,-20,-8\n", "zneg.csv")
        f_bneg = imp.plotar_bode_impedancia([{"label": "Neg", "df": e_neg.df}], cfg, modo="re_im", log_y_principal=True)
        assert len(figura_para_bytes(f_bneg, cfg)) > 0
        plt.close(f_bneg)

        # 3. Espectro puramente indutivo (-Z'' < 0, tan_delta todo NaN): não gera falso pico de borda nem erro no Nyquist/Cap
        e_ind = imp.ler_espectro_impedancia(
            b"Freq,Z',Z''\n10000,10,5\n1000,20,10\n100,30,15\n10,40,20\n",
            "indutivo.csv",
            inverter_sinal_zim=False,
        )
        m_ind = imp.extrair_metricas_impedancia(e_ind)
        assert math.isnan(m_ind["f_pico_cim_Hz"])
        assert math.isnan(m_ind["tau_C_s"])

        with warnings.catch_warnings(record=True) as avisos_w:
            warnings.simplefilter("always")
            f_nyq = imp.plotar_nyquist_impedancia([{"label": "Ind", "df": e_ind.df}], cfg, aspecto_1_1=True)
            plt.close(f_nyq)
        assert not any("Ignoring fixed y limits" in str(w.message) for w in avisos_w)

        f_tan = imp.plotar_capacitancia_impedancia([{"label": "Ind", "df": e_ind.df}], cfg, modo="tan_delta")
        assert len(figura_para_bytes(f_tan, cfg)) > 0
        plt.close(f_tan)
        assert len(plt.get_fignums()) == 0

    def test_colunas_duplicadas_tabela_larga_12col_e_identificador_estavel_curva(self):
        # Tabela SMaRT de 14 colunas com vírgula decimal nas colunas 10-11 e texto "v1.2" na última coluna
        linhas_14 = [
            "Mode;1,0;2,0",
            "Bias;0,0;0,1",
            "Temp;25,0;25,1",
            "Step;1,0;2,0",
            "Pt;Sweep;Step;Loop;Frequency (Hz);Time (s);Vac (V);Vdc (V);Idc (A);Temp (C);Z' (Ohm);Z'' (Ohm);Status;Note",
            "1;1;1;1;100000;1;1;0;0;25;1,234;-0,345;OK;v1.2",
            "2;1;1;1;1000;2;1;0;0;25;12,345;-24,110;OK;v1.2",
            "3;1;1;1;10;3;1;0;0;25;120,125;-89,450;OK;v1.2",
            "4;1;1;1;1;4;1;0;0;25;250,500;-2,100;OK;v1.2",
        ]
        e14 = imp.ler_espectro_impedancia("\n".join(linhas_14).encode("utf-8"), "smart14.csv")
        assert e14.leitura_meta.decimal_usado == ","
        assert list(e14.df["Z_real"]) == pytest.approx([1.234, 12.345, 120.125, 250.5], rel=1e-6)

        # Cabeçalho com colunas duplicadas não quebra conversão
        dup_csv = (
            "AC Level: 0,1\nDC Level: 0,0\nTemp: 25,0\nInt: 1,0\n"
            "Freq (Hz);Z' (Ohm);Z'' (Ohm);Status;Status\n"
            "1000;100;-10;OK;OK\n"
            "100;200;-50;OK;OK\n"
            "10;300;-20;OK;OK\n"
        ).encode("utf-8")
        e_dup = imp.ler_espectro_impedancia(dup_csv, "dup_col.csv")
        assert len(e_dup.df) == 3

        # Interpolação com freq_alvo=NaN não gera exceção nem NaN em f_ref
        f_eff, vals = imp._interpolar_em_log_freq(e_dup.df, float("nan"))
        assert math.isfinite(f_eff)
        assert math.isfinite(vals["Z_real"])

        # Identificador único independe da posição do arquivo na lista de upload
        id_a = imp._identificador_unico_espectro(e14, 0)
        id_b = imp._identificador_unico_espectro(e_dup, 0)
        assert id_a != id_b
        assert imp._identificador_unico_espectro(e14, 0) == id_a


class TestIntegracaoLoteImpedanciaSolartron:
    def test_get_batch_spec_e_hot_reload_core_lote(self):
        import importlib
        from core import lote as L

        spec = imp.get_batch_spec()
        assert spec.id == "impedancia_solartron"
        assert spec.tecnica_resultados == imp.TEC_IMPEDANCIA
        assert len(spec.saidas) == 5
        assert len(spec.parametros_schema) >= 10

        for nome_mod in list(sys.modules):
            if nome_mod == "core.lote" or nome_mod.startswith("core.lote."):
                sys.modules.pop(nome_mod, None)
        lote_novo = importlib.import_module("core.lote")
        try:
            spec_novo = imp.get_batch_spec()
            norm = lote_novo.normalizar_spec_lote(spec_novo)
            assert isinstance(norm, lote_novo.TecnicaLote)
            assert norm.id == "impedancia_solartron"
        finally:
            globals().pop("L", None)

    def test_lote_completo_replicas_geometria_figuras_e_registro(self):
        from core import lote as L
        from core import lote_tecnicas as LT
        from core import resultados as R

        R.limpar(tecnica=imp.TEC_IMPEDANCIA)
        try:
            tecnicas = LT.construir_tecnicas()
            assert "impedancia_solartron" in tecnicas
            assert L.sugerir_tecnica("S1_capacitancia.csv", tecnicas) == "impedancia_solartron"
            assert L.sugerir_tecnica("S1_smart.csv", tecnicas) == "impedancia_solartron"
            assert L.sugerir_tecnica("S1_eis.z", tecnicas) == "eis"

            freqs_a = np.logspace(5, -1, 37)
            freqs_b = np.logspace(5, -1, 37)
            arquivos = {
                "S1_rep1_capacitancia.csv": _simular_randles_bytes(r_s=80.0, r_1=1200.0, c_1=1.5e-6, freqs=freqs_a),
                "S1_rep2_capacitancia.csv": _simular_randles_bytes(r_s=90.0, r_1=1400.0, c_1=1.5e-6, freqs=freqs_b),
                "S2_capacitancia.csv": _simular_randles_bytes(r_s=150.0, r_1=2500.0, c_1=8e-7, freqs=freqs_a),
                "corrompido_capacitancia.csv": b"coluna_invalida\nsem_numeros\n",
            }
            linhas = [
                L.LinhaPlano(arquivo="S1_rep1_capacitancia.csv", hash="h1", amostra="S1", tecnica="impedancia_solartron", grupo_grafico=1),
                L.LinhaPlano(arquivo="S1_rep2_capacitancia.csv", hash="h2", amostra="S1", tecnica="impedancia_solartron", grupo_grafico=1),
                L.LinhaPlano(arquivo="S2_capacitancia.csv", hash="h3", amostra="S2", tecnica="impedancia_solartron", grupo_grafico=1),
                L.LinhaPlano(arquivo="corrompido_capacitancia.csv", hash="h4", amostra="S_ERR", tecnica="impedancia_solartron"),
            ]
            params_imp = {
                **imp.IMPEDANCIA_LOTE_PARAMETROS,
                "usar_area": True,
                "area_cm2": 0.5,
                "usar_espessura": True,
                "espessura_nm": 120.0,
                "faixa_log_f": [-0.5, 4.5],
            }
            res = L.processar_lote(
                linhas,
                tecnicas,
                lambda l: arquivos[l.arquivo],
                parametros={"impedancia_solartron": params_imp},
            )
            totais = res.totais(linhas)
            assert totais["arquivos_ok"] == 3
            assert totais["arquivos_erro"] == 1
            assert linhas[3].status == L.ERRO

            reg_s1 = R.obter("S1", imp.TEC_IMPEDANCIA)
            reg_s2 = R.obter("S2", imp.TEC_IMPEDANCIA)
            assert reg_s1 is not None and reg_s2 is not None
            assert reg_s1.origem == L.ORIGEM_LOTE
            assert reg_s1.meta["n_replicas"] == 2
            assert "C_esp_BF_F_cm2" in reg_s1.metricas
            assert "C_esp_AF_F_cm2" in reg_s1.metricas
            assert "eps_real_MF" in reg_s1.metricas

            tec = tecnicas["impedancia_solartron"]
            cfg = _cfg_teste()
            subs_s1 = L.calcular_grupo(linhas[:2], tec, lambda l: arquivos[l.arquivo], params_imp)
            subs_s2 = L.calcular_grupo([linhas[2]], tec, lambda l: arquivos[l.arquivo], params_imp)
            assert len(subs_s1) == 1 and len(subs_s2) == 1

            for sid in ("nyquist_imp", "bode_mod_fase_imp", "bode_re_im_imp", "capacitancia_imp", "admitancia_imp"):
                fig_ind = tec.gerar_saida(subs_s1[0], sid, cfg)
                assert fig_ind is not None
                assert tuple(fig_ind.patch.get_facecolor()) == pytest.approx((1.0, 1.0, 1.0, 1.0))
                plt.close(fig_ind)

                fig_grp = L.gerar_figura_grupo_tecnica(
                    tec,
                    [("S1", subs_s1[0]), ("S2", subs_s2[0])],
                    sid,
                    cfg,
                    rotulos_custom={"S1": "Filme P3HT"},
                    titulo_custom=f"Comparativo {sid}",
                )
                assert fig_grp is not None
                assert tuple(fig_grp.patch.get_facecolor()) == pytest.approx((1.0, 1.0, 1.0, 1.0))
                plt.close(fig_grp)

            assert len(plt.get_fignums()) == 0
        finally:
            R.limpar(tecnica=imp.TEC_IMPEDANCIA)




