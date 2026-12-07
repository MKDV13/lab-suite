# -*- coding: utf-8 -*-
"""
tests/test_eis_core.py
Testes unitários e de integração para core/eis_core.py e sua integração
ao processamento em lote (core/lote.py + core/lote_tecnicas.py).
"""

import io
import sys
import zipfile
from pathlib import Path
from typing import Dict, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from core import eis_core as E  # noqa: E402
from core import lote as L  # noqa: E402
from core import lote_tecnicas as LT  # noqa: E402
from core import presets_export as PE  # noqa: E402
from core import resultados as R  # noqa: E402
from addons import addon_eis_quantitativo as A06  # noqa: E402


def _cfg_plot_padrao(csv_br: bool = False, usar_virgula: bool = False) -> dict:
    return {
        "font_family": "sans-serif",
        "usar_virgula": usar_virgula,
        "tick_dir": "in",
        "ticks_top_right": True,
        "minor_ticks": True,
        "grid_style": "Desativada (Padrão Origin)",
        "font_labels": 12,
        "font_ticks": 10,
        "font_legend": 10,
        "spine_lw": 1.1,
        "fig_w": 7.8,
        "fig_h": 5.5,
        "export_dpi": 150,
        "export_fmt": "PNG",
        "transparent_bg": False,
        "csv_br": csv_br,
    }


def _gerar_espectro_sintetico(
    modelo: str,
    params: Dict[str, float],
    *,
    f_min: float = 0.1,
    f_max: float = 1e5,
    n_pts: int = 45,
    ruido_rel: float = 0.0,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    freq = np.logspace(np.log10(f_max), np.log10(f_min), n_pts)
    z = E.calcular_impedancia_modelo(freq, modelo, params)
    if ruido_rel > 0.0:
        rng = np.random.default_rng(seed)
        sigma = ruido_rel * np.abs(z)
        z = z + rng.normal(0.0, sigma) + 1j * rng.normal(0.0, sigma)
    return freq, z


def _csv_bytes_de_espectro(
    freq: Sequence[float],
    z: np.ndarray,
    *,
    sep: str = ",",
    dec: str = ".",
    encoding: str = "utf-8",
    cabecalho: Sequence[str] = ("Freq (Hz)", "Z' (Ohm)", "Z'' (Ohm)"),
    inverter_zim_arquivo: bool = False,
    polar: bool = False,
    fase_em_rad: bool = False,
    escala_z: float = 1.0,
    escala_f: float = 1.0,
) -> bytes:
    linhas = [sep.join(cabecalho)]
    for fi, zi in zip(freq, z):
        f_val = float(fi) / escala_f
        if polar:
            col2 = float(np.abs(zi)) / escala_z
            ang = float(np.angle(zi))
            col3 = ang if fase_em_rad else float(np.rad2deg(ang))
        else:
            col2 = float(zi.real) / escala_z
            col3 = (-float(zi.imag) if inverter_zim_arquivo else float(zi.imag)) / escala_z
        vals = [f"{f_val:.8g}", f"{col2:.8g}", f"{col3:.8g}"]
        if dec != ".":
            vals = [v.replace(".", dec) for v in vals]
        linhas.append(sep.join(vals))
    return ("\n".join(linhas) + "\n").encode(encoding)


# ==============================================================================
# 1. LEITOR E NORMALIZADOR CSV EIS + INFERÊNCIA DE METADADOS
# ==============================================================================
class TestLeitorNormalizadorEIS:
    @pytest.mark.parametrize(
        "sep,dec,encoding,cab",
        [
            (",", ".", "utf-8", ("Freq", "Z'", "Z''")),
            (";", ",", "cp1252", ("Frequência (Hz)", "Z' (Ohm)", "-Z'' (Ohm)")),
            (";", ",", "utf-8", ("Freq (Hz)", "Z' (Ω)", "-Z'' (Ω)")),
            ("\t", ".", "utf-8-sig", ("Frequency", "Zre", "Zim")),
            (",", ".", "latin-1", ("Freq", "-Z''", "Z'")),
        ],
    )
    def test_dialetos_encodings_e_cabecalhos_com_apostrofo(self, sep, dec, encoding, cab):
        params = {"R_s": 100.0, "R_1": 2000.0, "Q_1": 3e-6, "n_1": 0.85}
        freq, z = _gerar_espectro_sintetico("randles_cpe", params, n_pts=30)

        # Caso especial com ordem invertida (-Z'' antes de Z')
        if cab == ("Freq", "-Z''", "Z'"):
            linhas = [sep.join(cab)]
            for fi, zi in zip(freq, z):
                linhas.append(sep.join([f"{fi:.8g}", f"{-zi.imag:.8g}", f"{zi.real:.8g}"]))
            raw = ("\n".join(linhas) + "\n").encode(encoding)
        else:
            inv = cab[2].startswith("-")
            raw = _csv_bytes_de_espectro(
                freq, z, sep=sep, dec=dec, encoding=encoding, cabecalho=cab, inverter_zim_arquivo=inv
            )

        esp = E.ler_csv_eis(raw, nome_arquivo="P3HT_antes_10mV.csv")
        assert list(esp.df.columns) == ["Freq", "Z_real", "Z_imag", "minus_Z_imag", "Z_mod", "Phase_deg"]
        assert esp.df["Freq"].is_monotonic_decreasing
        assert (esp.df["Z_imag"] <= 0.0).all()
        assert (esp.df["minus_Z_imag"] >= 0.0).all()
        assert esp.df["Z_real"].to_numpy() == pytest.approx(z.real, rel=1e-5)
        assert esp.df["Z_imag"].to_numpy() == pytest.approx(z.imag, rel=1e-5)

    def test_coordenadas_polares_e_escalas_khz_kohm(self):
        params = {"R_s": 150.0, "R_1": 4000.0, "C_1": 1e-7}
        freq, z = _gerar_espectro_sintetico("randles_c", params, n_pts=25)
        raw = _csv_bytes_de_espectro(
            freq,
            z,
            cabecalho=("Freq (kHz)", "|Z| (kOhm)", "Phase (rad)"),
            polar=True,
            fase_em_rad=True,
            escala_z=1e3,
            escala_f=1e3,
        )
        esp = E.ler_csv_eis(raw, nome_arquivo="S1_N2_20mV.csv")
        assert esp.df["Freq"].to_numpy() == pytest.approx(freq, rel=1e-5)
        assert esp.df["Z_real"].to_numpy() == pytest.approx(z.real, rel=1e-4)
        assert esp.df["Z_imag"].to_numpy() == pytest.approx(z.imag, rel=1e-4, abs=1e-4)

    @pytest.mark.parametrize(
        "cab,escala_f,escala_z",
        [
            (("Freq (Hz)", "Z_re_Ohm", "Zim (Ohm)"), 1.0, 1.0),
            (("Freq_Hz", "Zre_Ohm", "Z_im_Ohm"), 1.0, 1.0),
            (("Freq_MHz", "Z' (mOhm)", "Z'' (mOhm)"), 1e6, 1e-3),
            (("Freq (mHz)", "Z' (MOhm)", "Z'' (MOhm)"), 1e-3, 1e6),
        ],
    )
    def test_unidades_cabecalho_sem_falso_positivo_mohm(self, cab, escala_f, escala_z):
        params = {"R_s": 50.0, "R_1": 500.0, "C_1": 1e-7}
        freq, z = _gerar_espectro_sintetico("randles_c", params, n_pts=20)
        raw = _csv_bytes_de_espectro(freq, z, cabecalho=cab, escala_f=escala_f, escala_z=escala_z)
        esp = E.ler_csv_eis(raw, nome_arquivo="Amostra_teste.csv")
        assert esp.df["Freq"].to_numpy() == pytest.approx(freq, rel=1e-4)
        assert esp.df["Z_real"].to_numpy() == pytest.approx(z.real, rel=1e-4)
        assert esp.df["Z_imag"].to_numpy() == pytest.approx(z.imag, rel=1e-4)

    @pytest.mark.parametrize(
        "conteudo",
        [
            b"",
            b"texto,sem,numeros\na,b,c\n",
            b"Freq,Zre\n1000,10\n100,20\n10,30\n1,40\n",
            b"Freq,Z',Z''\n1000,10,-5\n100,20,-10\n",
        ],
    )
    def test_arquivos_malformados_levantam_valueerror(self, conteudo):
        with pytest.raises(ValueError):
            E.ler_csv_eis(conteudo, nome_arquivo="invalido.csv")

    @pytest.mark.parametrize(
        "nome,esp_amostra,esp_cond,esp_tensao",
        [
            ("P3HT_antes_10mV.csv", "P3HT", "antes", "10mV"),
            ("Amostra2_NH3_50ppm_0.5V_EIS.csv", "Amostra2", "NH3 50ppm", "0.5V"),
            ("S1_durante_N2_20mVrms_2026-12-01.csv", "S1", "durante N2", "20mVrms"),
            ("Filme_X.csv", "Filme_X", "Padrão", ""),
        ],
    )
    def test_inferencia_metadados_arquivo(self, nome, esp_amostra, esp_cond, esp_tensao):
        meta = E.inferir_metadados_arquivo(nome)
        assert meta.amostra == esp_amostra
        assert meta.condicao == esp_cond
        assert meta.tensao_amplitude == esp_tensao


# ==============================================================================
# 2. VALIDAÇÃO KRAMERS-KRONIG (LINEAR KK)
# ==============================================================================
class TestValidacaoKramersKronig:
    def test_espectro_sintetico_causal_passa_kk(self):
        params = {"R_s": 90.0, "R_1": 3200.0, "Q_1": 4.0e-6, "n_1": 0.83}
        freq, z = _gerar_espectro_sintetico("randles_cpe", params, n_pts=45, ruido_rel=0.003, seed=7)
        kk = E.validar_kramers_kronig(freq, z.real, z.imag, tolerancia_pct=2.0)

        assert kk.valido is True
        assert kk.n_pontos_fora == 0
        assert kk.rms_total_pct < 0.6
        assert kk.mu >= 0.7

    def test_outlier_e_desvio_nao_causal_sinalizados_no_kk(self):
        params = {"R_s": 100.0, "R_1": 2500.0, "C_1": 2.0e-7}
        freq, z = _gerar_espectro_sintetico("randles_c", params, n_pts=40, ruido_rel=0.0)

        # Injeta outlier de +25% em Z_imag no índice 15
        z_corrompido = z.copy()
        z_corrompido[15] = z_corrompido[15].real + 1j * (z_corrompido[15].imag - 0.25 * abs(z_corrompido[15]))

        kk = E.validar_kramers_kronig(freq, z_corrompido.real, z_corrompido.imag, tolerancia_pct=2.0)
        assert kk.valido is False
        assert kk.n_pontos_fora >= 1
        assert bool(kk.mascara_fora_tolerancia[15]) is True

        # Espectro com tolerância frouxa passa quando ruído controlado é pequeno
        _, z_ruido = _gerar_espectro_sintetico("randles_c", params, n_pts=40, ruido_rel=0.008, seed=11)
        kk_apertado = E.validar_kramers_kronig(freq, z_ruido.real, z_ruido.imag, tolerancia_pct=0.2)
        kk_folgado = E.validar_kramers_kronig(freq, z_ruido.real, z_ruido.imag, tolerancia_pct=5.0)
        assert kk_apertado.n_pontos_fora > kk_folgado.n_pontos_fora
        assert kk_folgado.valido is True

    def test_desvio_nao_causal_constante_e_entradas_invalidas_kk(self):
        params = {"R_s": 100.0, "R_1": 2000.0, "C_1": 1.0e-7}
        freq, z = _gerar_espectro_sintetico("randles_c", params, n_pts=35, ruido_rel=0.0)
        # Violação não causal: deslocamento imaginário que altera apenas Z'' sem relação com Z'
        z_nao_causal = z.real + 1j * (z.imag - 0.15 * z.real)
        kk_nc = E.validar_kramers_kronig(freq, z_nao_causal.real, z_nao_causal.imag, tolerancia_pct=2.0)
        assert kk_nc.valido is False
        assert kk_nc.n_pontos_fora >= 1

        with pytest.raises(ValueError, match="distintas"):
            E.validar_kramers_kronig(np.full(10, 1000.0), np.full(10, 50.0), np.full(10, -10.0))

        with pytest.raises(ValueError, match="nula"):
            E.validar_kramers_kronig(freq, np.zeros_like(freq), np.zeros_like(freq))


# ==============================================================================
# 3. AJUSTE DE CIRCUITO EQUIVALENTE (LEAST SQUARES)
# ==============================================================================
class TestAjusteCircuitoEquivalente:
    def test_recuperacao_randles_ideal_com_ruido(self):
        verdade = {"R_s": 120.0, "R_1": 3500.0, "C_1": 1.2e-7}
        freq, z = _gerar_espectro_sintetico("randles_c", verdade, n_pts=45, ruido_rel=0.004, seed=21)

        aj = E.ajustar_circuito_equivalente(freq, z.real, z.imag, modelo="randles_c")
        assert aj.convergiu is True
        assert aj.jacobiana_singular is False
        assert aj.parametros["R_s"] == pytest.approx(verdade["R_s"], rel=0.03)
        assert aj.parametros["R_1"] == pytest.approx(verdade["R_1"], rel=0.02)
        assert aj.parametros["C_1"] == pytest.approx(verdade["C_1"], rel=0.03)
        assert np.isfinite(aj.chi2_red) and aj.chi2_red < 1e-3
        assert all(np.isfinite(v) and v > 0.0 for v in aj.erros_padrao.values())
        fc_esp = 1.0 / (2.0 * np.pi * verdade["R_1"] * verdade["C_1"])
        assert aj.freq_relaxacao["1"] == pytest.approx(fc_esp, rel=0.04)

    def test_recuperacao_randles_cpe_com_ruido(self):
        verdade = {"R_s": 120.0, "R_1": 4500.0, "Q_1": 2.5e-6, "n_1": 0.82}
        freq, z = _gerar_espectro_sintetico("randles_cpe", verdade, n_pts=45, ruido_rel=0.004, seed=42)

        aj = E.ajustar_circuito_equivalente(freq, z.real, z.imag, modelo="randles_cpe")
        assert aj.convergiu is True
        assert aj.jacobiana_singular is False
        assert aj.parametros["R_s"] == pytest.approx(verdade["R_s"], rel=0.03)
        assert aj.parametros["R_1"] == pytest.approx(verdade["R_1"], rel=0.02)
        assert aj.parametros["Q_1"] == pytest.approx(verdade["Q_1"], rel=0.05)
        assert aj.parametros["n_1"] == pytest.approx(verdade["n_1"], rel=0.02)
        assert all(np.isfinite(v) and v > 0.0 for v in aj.erros_padrao.values())

        hm_esp, brug_esp = E.calcular_capacitancia_efetiva(
            verdade["R_1"], verdade["Q_1"], verdade["n_1"], rs=verdade["R_s"]
        )
        assert aj.c_eff_hm["1"] == pytest.approx(hm_esp, rel=0.08)
        assert aj.c_eff_brug["1"] == pytest.approx(brug_esp, rel=0.08)

    def test_recuperacao_dois_arcos_cpe_e_ordenacao_canonica(self):
        verdade = {
            "R_s": 50.0,
            "R_1": 1200.0,
            "Q_1": 8.0e-8,
            "n_1": 0.88,
            "R_2": 8000.0,
            "Q_2": 4.0e-5,
            "n_2": 0.80,
        }
        freq, z = _gerar_espectro_sintetico("two_arcs_cpe", verdade, n_pts=55, ruido_rel=0.003, seed=99)

        aj = E.ajustar_circuito_equivalente(freq, z.real, z.imag, modelo="two_arcs_cpe")
        assert aj.convergiu is True
        assert aj.parametros["R_s"] == pytest.approx(verdade["R_s"], rel=0.05)
        assert aj.parametros["R_1"] == pytest.approx(verdade["R_1"], rel=0.05)
        assert aj.parametros["Q_1"] == pytest.approx(verdade["Q_1"], rel=0.10)
        assert aj.parametros["n_1"] == pytest.approx(verdade["n_1"], rel=0.03)
        assert aj.parametros["R_2"] == pytest.approx(verdade["R_2"], rel=0.05)
        assert aj.parametros["Q_2"] == pytest.approx(verdade["Q_2"], rel=0.10)
        assert aj.parametros["n_2"] == pytest.approx(verdade["n_2"], rel=0.03)
        # Ordem canônica: arco 1 sempre tem frequência de relaxação >= arco 2
        assert aj.freq_relaxacao["1"] >= aj.freq_relaxacao["2"]

    def test_jacobiana_singular_e_pontos_insuficientes_tratados_explicitamente(self):
        # Espectro puramente resistivo (Z'' = 0): parâmetros capacitivos/CPE ficam colineares/não identificáveis
        freq = np.logspace(4, 0, 20)
        zr = np.full_like(freq, 500.0)
        zi = np.zeros_like(freq)
        aj = E.ajustar_circuito_equivalente(freq, zr, zi, modelo="two_arcs_cpe")
        assert aj.jacobiana_singular is True
        assert aj.avisos

        # Menos pontos do que parâmetros -> ValueError explícito e analisador captura em avisos
        raw_curto = _csv_bytes_de_espectro(freq[:4], zr[:4] + 1j * zi[:4])
        esp_curto = E.ler_csv_eis(raw_curto, nome_arquivo="curto.csv")
        an = E.analisar_espectro_eis(esp_curto, modelo="two_arcs_cpe")
        assert an.ajuste is None
        assert any("falhou" in av.lower() for av in an.avisos)

        # Tabela consolidada e formatador da UI não quebram quando todos os ajustes falham
        df_cons = E.tabela_parametros_consolidados([an])
        assert df_cons.loc[0, "Modelo_EEC"] == "falha"
        assert {"R_s_Ohm", "R_1_Ohm", "Chi2_red", "C_eff_HM_1_F"}.issubset(df_cons.columns)
        df_fmt = A06._formatar_resumo_tabela(df_cons, usar_virgula=True)
        assert len(df_fmt) == 1
        assert df_fmt.loc[0, "Convergiu"] == "❌"

    def test_falha_convergencia_controlada_emite_aviso(self):
        verdade = {"R_s": 50.0, "R_1": 1200.0, "Q_1": 8e-8, "n_1": 0.88, "R_2": 8000.0, "Q_2": 4e-5, "n_2": 0.80}
        freq, z = _gerar_espectro_sintetico("two_arcs_cpe", verdade, n_pts=40, ruido_rel=0.005, seed=13)
        chute_ruim = {
            "R_s": 5000.0,
            "R_1": 10.0,
            "Q_1": 1e-2,
            "n_1": 0.4,
            "R_2": 10.0,
            "Q_2": 1e-11,
            "n_2": 0.4,
        }
        aj = E.ajustar_circuito_equivalente(
            freq,
            z.real,
            z.imag,
            modelo="two_arcs_cpe",
            chutes_iniciais=chute_ruim,
            max_nfev=1,
        )
        assert aj.convergiu is False
        assert any("converg" in av.lower() for av in aj.avisos)


# ==============================================================================
# 4. VISUALIZAÇÃO, EXPORTAÇÃO .ZIP E INTEGRAÇÃO COM LOTE
# ==============================================================================
class TestVisualizacaoExportacaoELote:
    def _montar_analises_lote(self):
        cfg = _cfg_plot_padrao(csv_br=False)
        specs = [
            ("S1_antes_10mV.csv", {"R_s": 80.0, "R_1": 1500.0, "Q_1": 2e-6, "n_1": 0.85}),
            ("S1_durante_N2_10mV.csv", {"R_s": 85.0, "R_1": 2800.0, "Q_1": 2.2e-6, "n_1": 0.84}),
            ("S2_antes_10mV.csv", {"R_s": 110.0, "R_1": 4200.0, "Q_1": 1.5e-6, "n_1": 0.88}),
        ]
        analises = []
        raw_files = {}
        for nome, p in specs:
            f, z = _gerar_espectro_sintetico("randles_cpe", p, n_pts=35, ruido_rel=0.002, seed=5)
            raw = _csv_bytes_de_espectro(f, z)
            raw_files[nome] = raw
            esp = E.ler_csv_eis(raw, nome_arquivo=nome)
            analises.append(E.analisar_espectro_eis(esp, modelo="randles_cpe"))
        return analises, raw_files, cfg

    def test_nyquist_separado_por_amostra_sem_legenda_duplicada_e_bode_residuos(self):
        analises, _, cfg = self._montar_analises_lote()
        figs_nyq = E.gerar_figuras_nyquist_por_amostra(analises, cfg, aspecto_1_1=True)

        assert list(figs_nyq.keys()) == ["S1", "S2"]
        # S1 tem 2 condições -> exatamente 2 entradas na legenda (sem duplicar dados + ajuste)
        leg_s1 = figs_nyq["S1"].axes[0].get_legend()
        assert leg_s1 is not None
        assert len(leg_s1.get_texts()) == 2
        assert figs_nyq["S1"].axes[0].get_aspect() == 1.0

        # S2 tem 1 condição -> 1 entrada na legenda
        leg_s2 = figs_nyq["S2"].axes[0].get_legend()
        assert leg_s2 is not None
        assert len(leg_s2.get_texts()) == 1

        fig_bode = E.plotar_bode_comparativo(analises, cfg)
        assert len(fig_bode.axes) == 2
        assert len(fig_bode.axes[0].get_legend().get_texts()) == 3

        fig_res = E.plotar_residuos_kk_ajuste(analises[0], cfg, modo="ambos")
        assert len(fig_res.axes) == 2

        for fig in list(figs_nyq.values()) + [fig_bode, fig_res]:
            plt.close(fig)

    @pytest.mark.parametrize("csv_br", [False, True])
    def test_exportacao_pacote_zip_contem_tabelas_curvas_e_figuras(self, csv_br):
        analises, _, _ = self._montar_analises_lote()
        cfg = _cfg_plot_padrao(csv_br=csv_br)
        zbytes = E.exportar_pacote_zip_eis(analises, cfg)

        with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
            nomes = set(zf.namelist())
            assert "tabelas/parametros_consolidados_eis.csv" in nomes
            assert "dados/dados_experimentais_e_ajustes.csv" in nomes
            assert "dados/curvas_ajustadas_continuas.csv" in nomes
            assert "figuras/nyquist/nyquist_S1.png" in nomes
            assert "figuras/nyquist/nyquist_S2.png" in nomes
            assert "figuras/bode/bode_comparativo.png" in nomes
            assert any(n.startswith("figuras/residuos/residuos_") for n in nomes)

            sep_esp = ";" if csv_br else ","
            dec_esp = "," if csv_br else "."
            df_tab = pd.read_csv(
                io.BytesIO(zf.read("tabelas/parametros_consolidados_eis.csv")),
                sep=sep_esp,
                decimal=dec_esp,
            )
            assert len(df_tab) == 3
            assert {"R_s_Ohm", "R_1_Ohm", "Q_1_S_sn", "n_1", "KK_valido"}.issubset(df_tab.columns)

    def test_integracao_processamento_em_lote_com_isolamento_de_erros(self):
        R.limpar(tecnica=R.TEC_EIS_EEC)
        _, raw_files, cfg = self._montar_analises_lote()
        raw_files["corrompido_eec.csv"] = b"coluna_invalida\nsem_dados\n"

        tecnicas = LT.construir_tecnicas()
        assert "eis_eec" in tecnicas
        tec = tecnicas["eis_eec"]

        linhas = [
            L.LinhaPlano(arquivo="S1_antes_10mV.csv", hash="h1", amostra="S1", tecnica="eis_eec", grupo_grafico=1),
            L.LinhaPlano(arquivo="S1_durante_N2_10mV.csv", hash="h2", amostra="S1", tecnica="eis_eec", grupo_grafico=1),
            L.LinhaPlano(arquivo="S2_antes_10mV.csv", hash="h3", amostra="S2", tecnica="eis_eec", grupo_grafico=1),
            L.LinhaPlano(arquivo="corrompido_eec.csv", hash="h4", amostra="S_ERR", tecnica="eis_eec"),
        ]
        res = L.processar_lote(linhas, tecnicas, lambda l: raw_files[l.arquivo])

        totais = res.totais(linhas)
        assert totais["arquivos_ok"] == 3
        assert totais["arquivos_erro"] == 1
        assert linhas[3].status == L.ERRO

        # Registro central recebe as amostras/condições sob TEC_EIS_EEC
        regs = R.listar(tecnica=R.TEC_EIS_EEC)
        assert len(regs) == 3
        nomes_reg = {r.amostra for r in regs}
        assert "S2" in nomes_reg
        assert any(n.startswith("S1") for n in nomes_reg)

        # Geração de gráficos individuais e conjuntos via lote_tecnicas
        subs_s1 = L.calcular_grupo(
            linhas[:2], tec, lambda l: raw_files[l.arquivo], tec.parametros_padrao
        )
        assert len(subs_s1) == 2
        for sid in ("nyquist_eec", "bode_eec", "residuos_kk_fit"):
            fig = tec.gerar_saida(subs_s1[0], sid, cfg)
            assert fig is not None
            plt.close(fig)

        fig_grp = LT.gerar_figura_grupo(
            "eis_eec",
            [("S1", s) for s in subs_s1] + [("S2", L.calcular_grupo([linhas[2]], tec, lambda l: raw_files[l.arquivo], tec.parametros_padrao)[0])],
            "bode_eec",
            cfg,
            tecnicas,
        )
        assert fig_grp is not None
        plt.close(fig_grp)
        R.limpar(tecnica=R.TEC_EIS_EEC)

    def test_preset_visualizacao_aplica_paleta_nos_graficos_eis(self):
        analises, _, cfg = self._montar_analises_lote()
        cfg_okabe = PE.aplicar_preset_cfg(cfg, "artigo_nature_okabe")
        figs_nyq = E.gerar_figuras_nyquist_por_amostra(analises, cfg_okabe, aspecto_1_1=True)
        ax_s1 = figs_nyq["S1"].axes[0]
        cores_linhas = [ln.get_color() for ln in ax_s1.get_lines()]
        assert PE.PALETAS_CORES["okabe_ito"][0] in cores_linhas
        assert PE.PALETAS_CORES["okabe_ito"][1] in cores_linhas

        fig_bode = E.plotar_bode_comparativo(analises, cfg_okabe)
        assert PE.PALETAS_CORES["okabe_ito"][2] in [ln.get_color() for ln in fig_bode.axes[0].get_lines()]

        fig_res = E.plotar_residuos_kk_ajuste(analises[0], cfg_okabe, modo="ambos")
        assert len(fig_res.axes) == 2

        for fig in list(figs_nyq.values()) + [fig_bode, fig_res]:
            plt.close(fig)


def test_publicar_para_aba4_atualiza_session_state_sem_chamar_st_rerun(monkeypatch):
    import ast
    from addons import addon_eis_solartron as A03  # noqa: PLC0415

    # Verificação estática AST: módulo não deve chamar st.rerun
    caminho = RAIZ_PROJETO / "addons" / "addon_eis_solartron.py"
    arvore = ast.parse(caminho.read_text(encoding="utf-8"), filename=str(caminho))
    for node in ast.walk(arvore):
        assert not (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "st"
            and node.attr == "rerun"
        ), "addon_eis_solartron.py não deve chamar st.rerun()"

    estado_fake: Dict[str, object] = {}
    monkeypatch.setattr(A03.st, "session_state", estado_fake)
    monkeypatch.setattr(
        A03.st,
        "rerun",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("st.rerun não deve ser chamado")),
    )

    df1 = pd.DataFrame({"Freq": [100.0, 10.0], "Z_real": [10.0, 20.0], "minus_Z_imag": [5.0, 8.0]})
    df2 = pd.DataFrame({"Freq": [100.0, 10.0], "Z_real": [12.0, 24.0], "minus_Z_imag": [6.0, 9.0]})

    A03._publicar_para_aba4({"amostra1.z": df1})
    assert estado_fake[A03._CHAVE_VERSAO_ABA3] == 1
    assert list(estado_fake[A03._CHAVE_MAPA_ABA3].keys()) == ["amostra1.z"]

    # Mesmos dados não incrementam versão
    A03._publicar_para_aba4({"amostra1.z": df1})
    assert estado_fake[A03._CHAVE_VERSAO_ABA3] == 1

    # Novo espectro e remoção para vazio atualizam versão sem rerun global
    A03._publicar_para_aba4({"amostra1.z": df1, "amostra2.z": df2})
    assert estado_fake[A03._CHAVE_VERSAO_ABA3] == 2
    assert list(estado_fake[A03._CHAVE_MAPA_ABA3].keys()) == ["amostra1.z", "amostra2.z"]

    A03._publicar_para_aba4({})
    assert estado_fake[A03._CHAVE_VERSAO_ABA3] == 3
    assert estado_fake[A03._CHAVE_MAPA_ABA3] == {}
