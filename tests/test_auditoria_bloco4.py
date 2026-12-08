# -*- coding: utf-8 -*-
"""
tests/test_auditoria_bloco4.py
Testes de regressão para os itens 1 a 7 da auditoria técnica do Bloco 4
(`addons/addon_impedancia_solartron.py`).
"""

import io
import math
import sys
import warnings
import zipfile
from pathlib import Path
from unittest.mock import patch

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
from core.addon_utils import MetadadosArquivo, namespace_estado, render_botao_exportacao_zip  # noqa: E402
from core.parsers import OpcoesParser, ResultadoLeituraTabela  # noqa: E402


def _cfg_teste() -> dict:
    return {
        "preset_id": "sidebar_global",
        "palette_id": "origin_classico",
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


def _opts_subabas_teste() -> dict:
    return {
        "res_grupos": ["Relaxação & τ_RC"],
        "res_ord": "Rotulo",
        "res_asc": True,
        "ref_comp_lbl": "",
        "comp_ord": "Curva",
        "comp_asc": True,
        "nyq_tit": "Nyquist",
        "nyq_unid_lbl": "Automática",
        "nyq_asp_lbl": "Isométrica 1:1 (Ortonormal)",
        "nyq_leg": "upper right",
        "nyq_lin": False,
        "nyq_dec": False,
        "nyq_ind": False,
        "nyq_duv": True,
        "nyq_area": None,
        "nyq_esc_lbl": "Igualada Automática",
        "nyq_min": 0.0,
        "nyq_max": 800.0,
        "nyq_anot": "",
        "bode_modo_lbl": "Z' (cheio) e -Z'' (vazado) — Padrão Lab",
        "bode_fase_lbl": "-θ (capacitivo positivo)",
        "bode_unid_lbl": "Automática",
        "bode_leg": "center left",
        "bode_tit": "Bode",
        "bode_logy_lbl": "Automática",
        "bode_pot": True,
        "bode_ind": False,
        "bode_esc_lbl": "Igualada Automática (Z' e -Z'')",
        "bode_min": 0.0,
        "bode_max": 800.0,
        "bode_duv": False,
        "cap_modo": "absoluta",
        "cap_tit": "Cap",
        "cap_leg": "best",
        "cap_logx": True,
        "cap_logy": True,
        "cap_pot": True,
        "adm_modo": "admitancia",
        "adm_tit": "Adm",
        "adm_leg": "best",
        "adm_logx": True,
        "adm_logy": True,
        "adm_pot": True,
    }


def _simular_rc(
    *,
    rs: float = 50.0,
    r1: float = 1000.0,
    c1: float = 1e-6,
    freqs: np.ndarray | None = None,
    geometria: imp.GeometriaDispositivo | None = None,
) -> pd.DataFrame:
    if freqs is None:
        freqs = np.logspace(5, 0, 51)
    w = 2.0 * np.pi * freqs
    z = rs + r1 / (1.0 + 1j * w * r1 * c1)
    df_base = pd.DataFrame({"Freq": freqs, "Z_real": z.real, "Z_imag": z.imag})
    return imp.calcular_grandezas_impedancia(df_base, geometria=geometria)


def _espectro_de_df(df: pd.DataFrame, nome: str = "rc.csv", amostra: str = "A1", condicao: str = "Padrão") -> imp.EspectroImpedanciaCarregado:
    return imp.EspectroImpedanciaCarregado(
        nome_arquivo=nome,
        df=df,
        metadados=MetadadosArquivo(arquivo=nome, amostra=amostra, condicao=condicao),
        metadados_cabecalho={},
        leitura_meta=ResultadoLeituraTabela(df=pd.DataFrame()),
        colunas_mapeadas={},
        sinal_zim_invertido=False,
        qualidade=imp.DiagnosticoQualidadeEIS(len(df), 0, 0, 0, 0, 0.0),
        avisos=[],
    )


class TestItem1AssinaturaZip:
    def test_assinatura_zip_muda_com_flag_zim_parser_dados_e_metadados(self):
        df = _simular_rc()
        esp = _espectro_de_df(df, nome="S1.csv", amostra="S1", condicao="antes")
        espectros_proc = [
            {
                "label": "S1 (antes)",
                "color": "#1F618D",
                "marker": "o",
                "df": df,
                "espectro": esp,
                "meta": esp.metadados,
            }
        ]
        cfg = _cfg_teste()
        opts = _opts_subabas_teste()

        base_kw = dict(
            faixa_log_efetiva=None,
            area_cm2=None,
            espessura_nm=None,
            excluir_duv=False,
            f_refs=(1.0, 100.0, 10000.0),
            flag_zim=None,
            opcoes_parser=OpcoesParser(),
            opts=opts,
            cfg_efetivo=cfg,
        )
        sig_base = imp._assinatura_pacote_zip_impedancia(espectros_proc, **base_kw)

        sig_flag_true = imp._assinatura_pacote_zip_impedancia(espectros_proc, **{**base_kw, "flag_zim": True})
        sig_flag_false = imp._assinatura_pacote_zip_impedancia(espectros_proc, **{**base_kw, "flag_zim": False})
        assert len({sig_base, sig_flag_true, sig_flag_false}) == 3

        sig_parser = imp._assinatura_pacote_zip_impedancia(
            espectros_proc, **{**base_kw, "opcoes_parser": OpcoesParser(sep=";", decimal=",")}
        )
        assert sig_parser != sig_base

        df_alt = df.copy()
        df_alt.loc[0, "Z_real"] = float(df_alt.loc[0, "Z_real"]) + 42.0
        sig_df = imp._assinatura_pacote_zip_impedancia(
            [{**espectros_proc[0], "df": df_alt}], **base_kw
        )
        assert sig_df != sig_base

        esp_meta = _espectro_de_df(df, nome="S1_novo.csv", amostra="S1_B", condicao="depois")
        sig_nome = imp._assinatura_pacote_zip_impedancia(
            [{**espectros_proc[0], "espectro": esp_meta}], **base_kw
        )
        sig_meta = imp._assinatura_pacote_zip_impedancia(
            [{**espectros_proc[0], "meta": esp_meta.metadados}], **base_kw
        )
        assert sig_nome != sig_base
        assert sig_meta != sig_base

        # Confirma que render_botao_exportacao_zip invalida cache_zip antigo ao mudar a assinatura
        store: dict = {}
        est = namespace_estado("impsol", store=store)
        chamadas = []

        def _construtor() -> bytes:
            chamadas.append(1)
            return b"zip-v2"

        with patch("core.addon_utils.st.button", return_value=False), patch("core.addon_utils.st.download_button") as dl_mock:
            # Simula cache preexistente com assinatura antiga
            est.set("cache_zip", ("assinatura_antiga", b"zip-v1", "Pacote_Impedancia_S1.zip"))
            render_botao_exportacao_zip(
                est,
                cfg,
                _construtor,
                assinatura=sig_flag_true,
                nome_arquivo="Pacote_Impedancia_S1.zip",
            )
            assert not est.has("cache_zip")
            assert dl_mock.call_count == 0


class TestItem2LimpezaColunasGeometria:
    def test_remove_colunas_geometricas_obsoletas_ao_reduzir_ou_desativar_geometria(self):
        geom_full = imp.GeometriaDispositivo(area_cm2=1.0, espessura_nm=100.0)
        df_full = _simular_rc(geometria=geom_full)
        for col in imp._COLUNAS_AREA_IMPSOL + imp._COLUNAS_DIELETRICAS_IMPSOL:
            assert col in df_full.columns

        # Reduz para apenas área diferente (sem espessura): recalcula área e remove dielétricas
        geom_area = imp.GeometriaDispositivo(area_cm2=2.0, espessura_nm=None)
        df_area = imp.calcular_grandezas_impedancia(df_full, geometria=geom_area)
        assert np.allclose(df_area["C_esp_F_cm2"].to_numpy(), df_area["C_real_F"].to_numpy() / 2.0, rtol=1e-9)
        for col in imp._COLUNAS_DIELETRICAS_IMPSOL:
            assert col not in df_area.columns

        # Desativa geometria por completo: remove todas as 9 colunas geométricas
        df_none = imp.calcular_grandezas_impedancia(df_full, geometria=None)
        for col in imp._COLUNAS_AREA_IMPSOL + imp._COLUNAS_DIELETRICAS_IMPSOL:
            assert col not in df_none.columns


class TestItem3OrdenacaoFreqEDfVazio:
    def test_freq_crescente_e_embaralhada_preservam_pico_metricas_e_admitancia(self):
        freqs_desc = np.logspace(5, 0, 51)
        freqs_asc = freqs_desc[::-1]
        rng = np.random.default_rng(7)
        freqs_shuf = freqs_desc[rng.permutation(len(freqs_desc))]

        df_desc = _simular_rc(rs=50.0, r1=1000.0, c1=1e-6, freqs=freqs_desc)
        df_asc = _simular_rc(rs=50.0, r1=1000.0, c1=1e-6, freqs=freqs_asc)
        df_shuf = _simular_rc(rs=50.0, r1=1000.0, c1=1e-6, freqs=freqs_shuf)

        m_desc = imp.extrair_metricas_impedancia(_espectro_de_df(df_desc), freq_refs=(1.0, 100.0, 1e5))
        m_asc = imp.extrair_metricas_impedancia(_espectro_de_df(df_asc), freq_refs=(1.0, 100.0, 1e5))
        m_shuf = imp.extrair_metricas_impedancia(_espectro_de_df(df_shuf), freq_refs=(1.0, 100.0, 1e5))

        f_pico_esperado = 1.0 / (2.0 * math.pi * 1000.0 * 1e-6)  # ~159.15 Hz
        for met in (m_desc, m_asc, m_shuf):
            assert met["f_pico_zim_Hz"] == pytest.approx(f_pico_esperado, rel=1e-2)
            assert met["tau_RC_s"] == pytest.approx(1e-3, rel=1e-2)
            assert met["R_HF_Ohm"] == pytest.approx(50.0, rel=2e-2)
            assert met["Z_mod_LF_Ohm"] == pytest.approx(1050.0, rel=2e-2)
            assert met["f_pico_zim_Hz"] == pytest.approx(m_desc["f_pico_zim_Hz"], rel=1e-9)

        adm_desc = imp.resumo_admitancia_impedancia([{"label": "D", "df": df_desc}]).iloc[0]
        adm_asc = imp.resumo_admitancia_impedancia([{"label": "A", "df": df_asc}]).iloc[0]
        adm_shuf = imp.resumo_admitancia_impedancia([{"label": "S", "df": df_shuf}]).iloc[0]
        for adm in (adm_asc, adm_shuf):
            assert adm["G_BF_S"] == pytest.approx(adm_desc["G_BF_S"], rel=1e-9)
            assert adm["G_AF_S"] == pytest.approx(adm_desc["G_AF_S"], rel=1e-9)
            assert adm["Y_mod_BF_S"] == pytest.approx(adm_desc["Y_mod_BF_S"], rel=1e-9)
            assert adm["Y_mod_AF_S"] == pytest.approx(adm_desc["Y_mod_AF_S"], rel=1e-9)

    def test_fase_45_no_extremo_e_dataframe_vazio(self):
        # -45° exatamente na maior frequência (tanto ordem decrescente quanto crescente)
        assert imp._encontrar_freq_fase_45(
            np.array([1000.0, 100.0, 10.0]),
            np.array([-45.0, -60.0, -80.0]),
        ) == pytest.approx(1000.0)
        assert imp._encontrar_freq_fase_45(
            np.array([10.0, 100.0, 1000.0]),
            np.array([-80.0, -60.0, -45.0]),
        ) == pytest.approx(1000.0)

        df_vazio = _simular_rc().iloc[0:0].copy()
        met_vazio = imp.extrair_metricas_impedancia(_espectro_de_df(df_vazio))
        assert met_vazio["n_pontos"] == 0
        assert math.isnan(met_vazio["R_HF_Ohm"])
        assert math.isnan(met_vazio["Z_mod_LF_Ohm"])
        assert imp.resumo_admitancia_impedancia([{"label": "V", "df": df_vazio}]).empty


class TestItem4AdmitanciaLogSemEspelhamento:
    def test_condutancia_e_sigma_negativos_nao_sao_espelhados_em_log(self):
        cfg = _cfg_teste()
        geom = imp.GeometriaDispositivo(area_cm2=0.5, espessura_nm=100.0)
        freqs = np.array([10000.0, 1000.0, 100.0, 10.0])

        # Todos os pontos negativos -> fallback para escala linear preservando valores negativos
        df_todos_neg = imp.calcular_grandezas_impedancia(
            pd.DataFrame({"Freq": freqs, "Z_real": [-50.0, -80.0, -120.0, -200.0], "Z_imag": [-20.0, -40.0, -60.0, -80.0]}),
            geometria=geom,
        )
        for modo in ("condutancia", "sigma_ac"):
            fig = imp.plotar_admitancia_impedancia([{"label": "Neg", "df": df_todos_neg}], cfg, modo=modo, log_y=True)
            ax = fig.axes[0]
            assert ax.get_yscale() == "linear"
            ydata = ax.lines[0].get_ydata()
            assert np.all(ydata < 0.0)
            plt.close(fig)

        # Mistos (2 positivos e 2 negativos) -> mantém log_y e plota apenas os 2 positivos originais
        df_misto = imp.calcular_grandezas_impedancia(
            pd.DataFrame({"Freq": freqs, "Z_real": [50.0, -80.0, 120.0, -200.0], "Z_imag": [-20.0, -40.0, -60.0, -80.0]}),
            geometria=geom,
        )
        for modo, col in (("condutancia", "G_S"), ("sigma_ac", "sigma_ac_S_m")):
            fig = imp.plotar_admitancia_impedancia([{"label": "Mix", "df": df_misto}], cfg, modo=modo, log_y=True)
            ax = fig.axes[0]
            assert ax.get_yscale() == "log"
            ydata = ax.lines[0].get_ydata()
            esperados = df_misto[col].to_numpy(dtype=float)[df_misto[col].to_numpy(dtype=float) > 0.0]
            assert len(ydata) == 2
            assert np.allclose(ydata, esperados)
            plt.close(fig)

        # Modo duplo 'admitancia': G plota apenas positivos (2 pts), |B| plota todos os 4 pts
        fig_duplo = imp.plotar_admitancia_impedancia([{"label": "Mix", "df": df_misto}], cfg, modo="admitancia", log_y=True)
        ax_d = fig_duplo.axes[0]
        assert ax_d.get_yscale() == "log"
        assert len(ax_d.lines[0].get_ydata()) == 2
        assert len(ax_d.lines[1].get_ydata()) == 4
        plt.close(fig_duplo)
        assert len(plt.get_fignums()) == 0


class TestItem5DeteccaoRadianosPolar:
    def test_grad_e_grados_sao_tratados_como_graus_e_rad_como_radianos(self):
        for hdr in ("Phase (grad)", "Fase (grados)"):
            csv = f"Freq (Hz),|Z| (Ohm),{hdr}\n1000,100,-45\n100,200,-45\n10,300,-45\n".encode("utf-8")
            esp = imp.ler_espectro_impedancia(csv, "polar_deg.csv", inverter_sinal_zim=False)
            assert np.allclose(esp.df["Z_real"].to_numpy(), np.array([100.0, 200.0, 300.0]) * math.cos(math.radians(-45.0)), rtol=1e-6)

        for hdr in ("Phase (rad)", "Phase (radians)"):
            ph = -math.pi / 4.0
            csv = f"Freq (Hz),|Z| (Ohm),{hdr}\n1000,100,{ph}\n100,200,{ph}\n10,300,{ph}\n".encode("utf-8")
            esp = imp.ler_espectro_impedancia(csv, "polar_rad.csv", inverter_sinal_zim=False)
            assert np.allclose(esp.df["Z_real"].to_numpy(), np.array([100.0, 200.0, 300.0]) * math.cos(ph), rtol=1e-6)


class TestItem6EstabilidadeNumerica:
    def test_underflow_wc_e_c0_sem_inf_ou_warning_e_tan_delta_polar_180(self):
        with warnings.catch_warnings(record=True) as wlog:
            warnings.simplefilter("always")
            df_uf = pd.DataFrame(
                {
                    "Freq": [1e-300, 100.0],
                    "Z_real": [1e-14, 100.0],
                    "Z_imag": [-1e-14, -100.0],
                }
            )
            res_uf = imp.calcular_grandezas_impedancia(df_uf)
            assert math.isnan(float(res_uf.loc[0, "C_real_F"]))
            assert math.isnan(float(res_uf.loc[0, "C_imag_F"]))
            assert math.isnan(float(res_uf.loc[0, "C_mod_F"]))
            assert math.isfinite(float(res_uf.loc[1, "C_real_F"]))

            geom_ext = imp.GeometriaDispositivo(area_cm2=1e-200, espessura_nm=1e200)
            res_ext = imp.calcular_grandezas_impedancia(df_uf.iloc[1:].copy(), geometria=geom_ext)
            assert math.isnan(float(res_ext["eps_real"].iloc[0]))
            assert math.isnan(float(res_ext["eps_imag"].iloc[0]))
            assert math.isnan(float(res_ext["sigma_ac_S_m"].iloc[0]))

        assert not any(issubclass(w.category, RuntimeWarning) for w in wlog)

        # Polar com Phase = -180° tem ruído ~1.22e-13 em -Z'': tan_delta deve ser NaN, mas normal em -45°
        csv_polar = b"Freq (Hz),|Z| (Ohm),Phase (deg)\n1000,1000,-180\n100,1000,-45\n10,1000,-80\n"
        esp_p = imp.ler_espectro_impedancia(csv_polar, "p180.csv", inverter_sinal_zim=False)
        assert math.isnan(float(esp_p.df["tan_delta"].iloc[0]))
        assert float(esp_p.df["tan_delta"].iloc[1]) == pytest.approx(1.0, rel=1e-6)


class TestItem7SanitizacaoEscalares:
    def test_metricas_para_registro_e_imp_resolver_geometria_rejeitam_nao_finitos(self):
        p_nan, u_nan = imp.metricas_para_registro_impedancia(
            {"n_duvidosos": float("nan"), "R_HF_Ohm": 10.0, "tau_RC_s": float("inf")}
        )
        assert "n_duvidosos" not in p_nan
        assert "tau_RC_s" not in p_nan
        assert p_nan == {"R_HF_Ohm": 10.0}
        assert set(u_nan.keys()) == {"R_HF_Ohm"}

        p_ok, _ = imp.metricas_para_registro_impedancia({"n_duvidosos": 3.0})
        assert p_ok["n_duvidosos"] == 3 and isinstance(p_ok["n_duvidosos"], int)

        for invalido in (float("inf"), float("-inf"), float("nan"), 0.0, -5.0, "abc", True, None):
            g_area_inv = imp._imp_resolver_geometria({"usar_area": True, "area_cm2": invalido})
            assert g_area_inv.area_cm2 is None
            assert g_area_inv.espessura_nm is None

            g_esp_inv = imp._imp_resolver_geometria(
                {"usar_area": True, "area_cm2": 0.5, "usar_espessura": True, "espessura_nm": invalido}
            )
            assert g_esp_inv.area_cm2 == pytest.approx(0.5)
            assert g_esp_inv.espessura_nm is None


class TestItem8InversaoEixosNyquistEBode:
    def test_nyquist_e_bode_nao_invertem_eixos_quando_todos_pontos_negativos(self):
        cfg = _cfg_teste()
        df_ind = imp.calcular_grandezas_impedancia(
            pd.DataFrame(
                {
                    "Freq": [1000.0, 100.0, 10.0],
                    "Z_real": [100.0, 200.0, 300.0],
                    "Z_imag": [900.0, 950.0, 1000.0],
                }
            )
        )
        fig_n = imp.plotar_nyquist_impedancia(
            [{"label": "Ind", "df": df_ind}],
            cfg,
            modo_escala="auto_independente",
            exibir_cauda_indutiva=False,
        )
        ax_n = fig_n.axes[0]
        assert not ax_n.yaxis_inverted()
        assert not ax_n.xaxis_inverted()
        plt.close(fig_n)

        df_zre_neg = imp.calcular_grandezas_impedancia(
            pd.DataFrame(
                {
                    "Freq": [1000.0, 100.0, 10.0],
                    "Z_real": [-100.0, -200.0, -300.0],
                    "Z_imag": [-50.0, -80.0, -100.0],
                }
            )
        )
        fig_nx = imp.plotar_nyquist_impedancia(
            [{"label": "ZreNeg", "df": df_zre_neg}],
            cfg,
            modo_escala="auto_independente",
            exibir_cauda_indutiva=False,
        )
        assert not fig_nx.axes[0].xaxis_inverted()
        assert not fig_nx.axes[0].yaxis_inverted()
        plt.close(fig_nx)

        for log_y1 in (False, True):
            fig_b = imp.plotar_bode_impedancia(
                [{"label": "Ind", "df": df_ind}],
                cfg,
                modo="re_im",
                log_y_principal=log_y1,
                modo_escala="auto_independente",
                exibir_cauda_indutiva=False,
            )
            ax1_b, ax2_b = fig_b.axes[0], fig_b.axes[1]
            assert not ax1_b.yaxis_inverted()
            assert not ax2_b.yaxis_inverted()
            plt.close(fig_b)

        fig_bmf = imp.plotar_bode_impedancia(
            [{"label": "ZreNeg", "df": df_zre_neg}],
            cfg,
            modo="modulo_fase",
            log_y_principal=False,
            modo_escala="auto_independente",
        )
        assert not fig_bmf.axes[0].yaxis_inverted()
        plt.close(fig_bmf)
        assert len(plt.get_fignums()) == 0


class TestItem9PodaEstadoESanitizacaoResOrd:
    def test_poda_bandas_freq_res_ord_nyq_area_e_preservar_meta_editor(self):
        store = {}
        est = namespace_estado("impsol", store=store)
        k_bf_old, k_mf_old, k_af_old = est.key("f_bf", "0.00_5.00"), est.key("f_mf", "0.00_5.00"), est.key("f_af", "0.00_5.00")
        k_bf_new, k_mf_new, k_af_new = est.key("f_bf", "1.00_4.00"), est.key("f_mf", "1.00_4.00"), est.key("f_af", "1.00_4.00")
        k_sl_old, k_sl_new = est.key("freq_slider", "0.00_5.00"), est.key("freq_slider", "1.00_4.00")
        store.update(
            {
                k_bf_old: 1.0,
                k_mf_old: 100.0,
                k_af_old: 10000.0,
                k_bf_new: 10.0,
                k_mf_new: 100.0,
                k_af_new: 1000.0,
                "impsol_nyq_area_com_area": True,
                "impsol_nyq_area_sem_area": False,
                "impsol_res_ord": "eps_real_MF",
                "impsol_ref_comp_lbl": "Antigo",
                "impsol_curva_on_keep": True,
                "impsol_curva_on_old": False,
                "impsol_curva_mk_keep": "o",
                "impsol_curva_mk_old": "s",
                k_sl_new: (1.0, 4.0),
                k_sl_old: (0.0, 5.0),
                "impsol_meta_editor_abc123": "editor_keep",
                "impsol_sinal_zim": "auto",
            }
        )

        # Poda seletiva: preserva banda ativa 1.00_4.00 e remove res_ord quando fora das colunas
        removidas = imp._podar_estado_impsol(
            est,
            tags_ativas={"keep"},
            chave_slider_ativa=k_sl_new,
            rotulos_ativos=["Novo"],
            sig_banda_ativa="1.00_4.00",
            colunas_resumo_ativas=["Rotulo", "R_HF_Ohm"],
            store=store,
        )
        assert removidas == 8
        assert k_bf_new in store and k_mf_new in store and k_af_new in store
        assert k_bf_old not in store and k_mf_old not in store and k_af_old not in store
        assert "impsol_res_ord" not in store

        # Quando res_ord está presente nas colunas ativas, não é removida
        store["impsol_res_ord"] = "R_HF_Ohm"
        imp._podar_estado_impsol(est, colunas_resumo_ativas=["Rotulo", "R_HF_Ohm"], store=store)
        assert store["impsol_res_ord"] == "R_HF_Ohm"

        # limpar_tudo com preservar_meta_editor=True preserva meta_editor e remove o resto das chaves dinâmicas
        imp._podar_estado_impsol(est, limpar_tudo=True, preservar_meta_editor=True, store=store)
        assert "impsol_meta_editor_abc123" in store
        assert k_bf_new not in store
        assert "impsol_nyq_area_com_area" not in store
        assert "impsol_nyq_area_sem_area" not in store
        assert "impsol_res_ord" not in store
        assert store["impsol_sinal_zim"] == "auto"

        # limpar_tudo padrão também remove meta_editor_*
        imp._podar_estado_impsol(est, limpar_tudo=True, store=store)
        assert "impsol_meta_editor_abc123" not in store


class TestItem10ZipFechamentoSeguroEColisaoCaseInsensitive:
    def test_fecha_figuras_em_erro_e_evita_colisao_case_insensitive_no_zip(self):
        cfg = _cfg_teste()
        fig_aberta = plt.figure()
        with pytest.raises(KeyError):
            imp.construir_pacote_zip_impedancia(
                cfg,
                df_resumo=pd.DataFrame([{"Rotulo": "A"}]),
                df_comparacao=None,
                espectros_proc=[{"sem_label": 1}],
                figuras={"figuras/nyquist": fig_aberta},
            )
        assert len(plt.get_fignums()) == 0

        df = _simular_rc()
        zip_bytes = imp.construir_pacote_zip_impedancia(
            cfg,
            df_resumo=pd.DataFrame([{"Rotulo": "Sample A"}, {"Rotulo": "sample a"}]),
            df_comparacao=None,
            espectros_proc=[
                {"label": "Sample A", "df": df},
                {"label": "sample a", "df": df.head(4)},
            ],
            figuras={},
        )
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            dados_files = [n for n in zf.namelist() if n.startswith("dados/")]
            assert len(dados_files) == 2
            assert len({n.casefold() for n in dados_files}) == 2


class TestItem11AvisosPosRecorteFrequencia:
    def test_recorte_regera_avisos_de_qualidade_preservando_avisos_de_leitura(self):
        df = _simular_rc(freqs=np.logspace(5, 0, 21))
        # Injeta 2 pontos indutivos apenas em alta frequência (1e5 e ~5.6e4 Hz)
        df_mod = df.copy()
        df_mod.loc[0, "Z_imag"] = 50.0
        df_mod.loc[1, "Z_imag"] = 30.0
        df_mod = imp.calcular_grandezas_impedancia(df_mod)
        df_mod, qual = imp.avaliar_qualidade_espectro(df_mod)
        aviso_leitura = "Sinal de 'Z''' invertido automaticamente para manter -Z'' > 0."
        esp = imp.EspectroImpedanciaCarregado(
            nome_arquivo="ind_recorte.csv",
            df=df_mod,
            metadados=MetadadosArquivo(arquivo="ind_recorte.csv", amostra="A1"),
            metadados_cabecalho={},
            leitura_meta=ResultadoLeituraTabela(df=pd.DataFrame()),
            colunas_mapeadas={},
            sinal_zim_invertido=True,
            qualidade=qual,
            avisos=[aviso_leitura, *qual.avisos],
        )

        # Recorte exclui todos os pontos acima de 10 kHz -> zero pontos indutivos restantes
        esp_limpo = imp.recortar_espectro_por_frequencia(esp, (0.0, 4.0))
        assert esp_limpo is not None
        assert esp_limpo.qualidade.n_indutivos == 0
        assert esp_limpo.qualidade.avisos == ()
        assert esp_limpo.avisos == [aviso_leitura]

        # Recorte mantém exatamente 1 ponto indutivo (~5.6e4 Hz, log10 ≈ 4.75) e exclui 1e5 Hz
        esp_um = imp.recortar_espectro_por_frequencia(esp, (0.0, 4.8))
        assert esp_um is not None
        assert esp_um.qualidade.n_indutivos == 1
        assert "1 ponto(s) no quadrante indutivo (-Z'' ≤ 0)." in esp_um.qualidade.avisos
        assert aviso_leitura in esp_um.avisos
        assert "2 ponto(s) no quadrante indutivo (-Z'' ≤ 0)." not in esp_um.avisos


class TestItem12DecadasNyquistComNaN:
    def test_um_nan_em_freq_nao_suprime_anotacoes_de_decadas_no_nyquist(self):
        cfg = _cfg_teste()
        df_clean = _simular_rc(freqs=np.logspace(5, 0, 51))
        df_nan = df_clean.copy()
        df_nan.loc[0, "Freq"] = np.nan

        fig_clean = imp.plotar_nyquist_impedancia([{"label": "Clean", "df": df_clean}], cfg, marcar_decadas=True)
        n_clean = len(fig_clean.axes[0].texts)
        plt.close(fig_clean)

        fig_nan = imp.plotar_nyquist_impedancia([{"label": "NaNF", "df": df_nan}], cfg, marcar_decadas=True)
        n_nan = len(fig_nan.axes[0].texts)
        plt.close(fig_nan)

        assert n_clean >= 5
        assert n_nan >= 4
        assert len(plt.get_fignums()) == 0


class TestItem13PrefixoFfGrupoVazioEGeometriaLote:
    def test_escala_ff_grupo_vazio_e_geometria_recalculada_no_lote(self):
        from core.lote import ArquivoParseado

        assert imp._escala_capacitancia_header("C' (fF)") == pytest.approx(1e-15)
        assert imp._escala_capacitancia_header("Offset (F)") == pytest.approx(1.0)

        with pytest.raises(ValueError, match="Nenhuma série"):
            imp._imp_lote_figura_grupo([], "nyquist_imp", _cfg_teste())

        # Parseado sem geometria, mas calculado no lote com área e espessura
        freqs = np.logspace(5, 0, 21)
        w = 2.0 * np.pi * freqs
        z = 50.0 + 1000.0 / (1.0 + 1j * w * 1000.0 * 1e-6)
        csv_bytes = "\n".join(["Freq,Z',Z''"] + [f"{f},{zi.real},{zi.imag}" for f, zi in zip(freqs, z)]).encode("utf-8")

        esp_sem_geom = imp._imp_lote_parsear(csv_bytes, "S1.csv", OpcoesParser(), dict(imp.IMPEDANCIA_LOTE_PARAMETROS))
        assert "eps_real" not in esp_sem_geom.df.columns
        arq_parseado = ArquivoParseado(nome="S1.csv", dados=esp_sem_geom)

        params_com_geom = {
            **imp.IMPEDANCIA_LOTE_PARAMETROS,
            "usar_area": True,
            "area_cm2": 0.5,
            "usar_espessura": True,
            "espessura_nm": 100.0,
        }
        subs_com = imp._imp_lote_calcular_um(arq_parseado, params_com_geom)
        df_sub_com = subs_com[0].dados["df"]
        assert "C_esp_F_cm2" in df_sub_com.columns
        assert "eps_real" in df_sub_com.columns
        assert "sigma_ac_S_m" in df_sub_com.columns

        # Parseado com geometria, mas calculado no lote sem geometria -> remove colunas obsoletas de dados["df"]
        esp_com_geom = imp._imp_lote_parsear(csv_bytes, "S1.csv", OpcoesParser(), params_com_geom)
        assert "eps_real" in esp_com_geom.df.columns
        arq_com = ArquivoParseado(nome="S1.csv", dados=esp_com_geom)
        subs_sem = imp._imp_lote_calcular_um(arq_com, dict(imp.IMPEDANCIA_LOTE_PARAMETROS))
        df_sub_sem = subs_sem[0].dados["df"]
        for col in imp._COLUNAS_AREA_IMPSOL + imp._COLUNAS_DIELETRICAS_IMPSOL:
            assert col not in df_sub_sem.columns

