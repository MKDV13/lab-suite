# -*- coding: utf-8 -*-
"""
tests/test_iv_core.py
Testes unitários do núcleo universal I×V (`core/iv_core.py`) e da compatibilidade
integral de `addons/addon_iv_dc.py` com arquivos Keithley e o fluxo em lote.
"""

import ast
import io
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

from addons import addon_iv_dc as addon_iv  # noqa: E402
from core import lote_tecnicas  # noqa: E402
from core.iv_core import (  # noqa: E402
    ajustar_regime_ohmico,
    analisar_histerese_iv,
    calcular_condutancia_diferencial,
    calcular_densidade_corrente,
    calcular_razao_retificacao,
    calcular_residuo_linear_iv,
    classificar_varredura_iv,
    construir_pacote_zip_iv,
    converter_eixo_y,
    detectar_fator_unidade_cabecalho,
    interpolar_ramo_iv,
    ler_arquivo_iv_universal,
    mapear_colunas_iv,
    plotar_iv_diferencial,
    plotar_iv_histerese,
    plotar_iv_linear,
    plotar_iv_residuo_linear,
    plotar_iv_semilog,
    preparar_dados_semilog,
)
from core.lote import ArquivoParseado  # noqa: E402
from core.parsers import OpcoesParser  # noqa: E402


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


# ==============================================================================
# 1. REGIME ÔHMICO / LINEAR
# ==============================================================================
class TestRegimeOhmico:
    def test_recuperacao_exata_r_g_r2_e_geometria_k(self):
        v = np.linspace(-5.0, 5.0, 41)
        r_esperado = 2500.0  # Ohms => G = 4e-4 S
        i_offset = 1.5e-6
        i = v / r_esperado + i_offset

        res = ajustar_regime_ohmico(v, i, fator_geom=5.1)
        assert res["r_ohms"] == pytest.approx(r_esperado, rel=1e-9)
        assert res["conductance_s"] == pytest.approx(1.0 / r_esperado, rel=1e-9)
        assert res["intercept"] == pytest.approx(i_offset, abs=1e-12)
        assert res["r2"] == pytest.approx(1.0, abs=1e-12)
        assert res["sigma_sm"] == pytest.approx(5.1 / r_esperado, rel=1e-9)
        assert res["resistivity_ohm_m"] == pytest.approx(r_esperado / 5.1, rel=1e-9)

    def test_geometria_espessura_area_e_janela_de_tensao(self):
        v = np.linspace(-2.0, 4.0, 61)
        # Região ôhmica perfeita para R = 1000 Ohms; L = 0.02 cm, A = 0.10 cm² => k = 20 m^-1
        i = np.where(v >= 0.0, v / 1000.0, v / 5000.0)
        res = ajustar_regime_ohmico(
            v,
            i,
            espessura_cm=0.02,
            area_cm2=0.10,
            v_min=0.0,
            v_max=4.0,
        )
        assert res["r_ohms"] == pytest.approx(1000.0, rel=1e-6)
        assert res["resistivity_ohm_cm"] == pytest.approx(1000.0 * 0.10 / 0.02, rel=1e-6)
        assert res["sigma_s_cm"] == pytest.approx(1.0 / 5000.0, rel=1e-6)
        assert res["sigma_sm"] == pytest.approx(0.02, rel=1e-6)
        assert res["r2"] == pytest.approx(1.0, abs=1e-9)

    def test_tensao_constante_levanta_valueerror(self):
        with pytest.raises(ValueError, match="ΔV > 0"):
            ajustar_regime_ohmico(np.array([1.0, 1.0, 1.0]), np.array([0.1, 0.2, 0.3]))


# ==============================================================================
# 2. SEMILOG & RETIFICAÇÃO
# ==============================================================================
class TestSemilogERetificacao:
    def test_preparar_semilog_filtra_zeros_nan_e_preserva_modulo(self):
        v = np.array([-2.0, -1.0, 0.0, 0.5, 1.0, np.nan])
        i = np.array([-1e-4, 0.0, 1e-22, -2e-5, 5e-3, 1e-2])

        v_ok, y_abs, n_desc = preparar_dados_semilog(v, i, piso_abs=1e-18)
        assert n_desc == 3
        assert np.allclose(v_ok, [-2.0, 0.5, 1.0])
        assert np.allclose(y_abs, [1e-4, 2e-5, 5e-3])

    def test_razao_retificacao_diodo_sintetico_e_casos_especiais(self):
        v = np.linspace(-2.0, 2.0, 81)
        # Modelo simples de diodo assimétrico: direto forte, reverso fraco
        i = np.where(v >= 0.0, 1e-3 * (np.exp(2.0 * v) - 1.0), -1e-7 * (np.exp(-v) - 1.0))

        rr_res = calcular_razao_retificacao(v, i, v0=1.5)
        esperado = abs(1e-3 * (np.exp(3.0) - 1.0)) / abs(-1e-7 * (np.exp(1.5) - 1.0))
        assert rr_res["disponivel"] is True
        assert rr_res["razao_retificacao"] == pytest.approx(esperado, rel=1e-3)
        assert rr_res["log10_rr"] == pytest.approx(np.log10(esperado), rel=1e-3)

        # Varredura apenas positiva não cobre -V0
        unipolar = calcular_razao_retificacao(np.linspace(0.0, 2.0, 21), np.linspace(0.0, 1e-3, 21), v0=1.0)
        assert unipolar["disponivel"] is False
        assert np.isnan(unipolar["razao_retificacao"])

        # Corrente reversa nula resulta em infinito seguro
        ideal_inf = calcular_razao_retificacao(np.array([-1.0, 0.0, 1.0]), np.array([0.0, 0.0, 1e-3]), v0=1.0)
        assert ideal_inf["disponivel"] is True
        assert np.isinf(ideal_inf["razao_retificacao"])

        with pytest.raises(ValueError, match="positiva"):
            calcular_razao_retificacao(v, i, v0=0.0)


# ==============================================================================
# 3. HISTERESE / VARREDURA CÍCLICA E DENSIDADE J×V
# ==============================================================================
class TestHistereseEDensidadeJ:
    def test_classificacao_varredura_e_area_histerese_exata(self):
        v_ida = np.linspace(0.0, 2.0, 21)
        v_volta = np.linspace(1.9, 0.0, 20)
        v_ciclo = np.concatenate([v_ida, v_volta])

        varr = classificar_varredura_iv(v_ciclo)
        assert varr["tem_histerese"] is True
        assert varr["n_inversoes"] == 1
        assert varr["indices_inversao"] == [21]

        # Laço sintético com abertura constante ΔI = 2 mA entre 0 e 2 V => área = 4 mW
        v_grid = np.linspace(0.0, 2.0, 101)
        i_ida = 1e-3 * v_grid + 2e-3
        i_volta = 1e-3 * v_grid
        hist = analisar_histerese_iv(v_grid, i_ida, i_volta, area_cm2=0.25)

        assert hist["area_histerese_w"] == pytest.approx(4e-3, rel=1e-9)
        assert hist["abertura_max_a"] == pytest.approx(2e-3, rel=1e-9)
        assert hist["area_histerese_w_cm2"] == pytest.approx(16e-3, rel=1e-9)
        assert hist["abertura_max_a_cm2"] == pytest.approx(8e-3, rel=1e-9)

    def test_conversao_densidade_corrente_jv(self):
        corrente_a = np.array([0.0, 5e-4, 1e-3])
        j_ma = calcular_densidade_corrente(corrente_a, area_cm2=0.25, unidade_corrente="mA")
        assert np.allclose(j_ma, [0.0, 2.0, 4.0])

        j_ua, rotulo = converter_eixo_y(corrente_a, unidade_corrente="µA", area_cm2=0.5)
        assert rotulo == "µA/cm²"
        assert np.allclose(j_ua, [0.0, 1000.0, 2000.0])

        with pytest.raises(ValueError, match="positiv"):
            calcular_densidade_corrente(corrente_a, area_cm2=0.0)


# ==============================================================================
# 4. LEITURA UNIVERSAL, ALIASES E COMPATIBILIDADE KEITHLEY + LOTE
# ==============================================================================
class TestLeituraUniversalECompatibilidade:
    def test_mapeamento_seguro_sem_falso_positivo_im_em_time(self):
        mapa = mapear_colunas_iv(["Status", "Time (s)", "E (mV)", "Im (µA)"])
        assert mapa["time"] == "Time (s)"
        assert mapa["voltage"] == "E (mV)"
        assert mapa["current"] == "Im (µA)"

        assert detectar_fator_unidade_cabecalho("Im", "current") == (1.0, "A")
        assert detectar_fator_unidade_cabecalho("E (mV)", "voltage") == (1e-3, "mV")
        assert detectar_fator_unidade_cabecalho("Im (µA)", "current") == (1e-6, "µA")

    def test_leitura_formatos_genericos_e_unidades(self):
        # 1) Potenciostato / Keysight em CSV padrão internacional com unidades mV e mA
        csv_gen = (
            "Time (s),Potential (mV),Current (mA)\n"
            "0.0,-1000,-2.0\n"
            "1.0,0,0.0\n"
            "2.0,1000,2.0\n"
            "3.0,0,0.0\n"
            "4.0,-1000,-2.0\n"
        ).encode("utf-8")
        curva = ler_arquivo_iv_universal(csv_gen, "Autolab_celula_01.csv")
        assert curva.col_v_origem == "Potential (mV)"
        assert curva.col_i_origem == "Current (mA)"
        assert np.allclose(curva.df["Voltage"], [-1.0, 0.0, 1.0, 0.0, -1.0])
        assert np.allclose(curva.df["Current"], [-2e-3, 0.0, 2e-3, 0.0, -2e-3])
        assert curva.df.attrs["tem_histerese"] is True

        # 2) Planilha brasileira com coluna mista de texto e `E`/`Im`
        tsv_br = (
            "Estado\tTempo\tE (V)\tIm (µA)\n"
            "escuro\t0\t-1,0\t-5,0\n"
            "escuro\t1\t0,0\t0,0\n"
            "luz\t2\t1,0\t15,0\n"
        ).encode("utf-8-sig")
        curva_br = ler_arquivo_iv_universal(tsv_br, "Diodo_luz_02.tsv")
        assert np.allclose(curva_br.df["Voltage"], [-1.0, 0.0, 1.0])
        assert np.allclose(curva_br.df["Current"], [-5e-6, 0.0, 15e-6])

    def test_compatibilidade_keithley_e_paridade_com_lote(self):
        dat_keithley = (
            "Instrument: Keithley 2450\n"
            "Sample: P3HT-ref\n\n"
            "0.0\t-2.0\t-2.0e-4\n"
            "1.0\t0.0\t0.0\n"
            "2.0\t2.0\t2.0e-4\n"
            "3.0\t0.0\t1.0e-5\n"
            "4.0\t-2.0\t-1.9e-4\n"
        ).encode("utf-8")
        curva = ler_arquivo_iv_universal(dat_keithley, "P3HT_ref.dat")
        assert list(curva.df.columns) == ["Order", "Time", "Voltage", "Current", "Sweep_Sign", "Sweep_Branch"]
        assert curva.df.attrs["tem_histerese"] is True

        # Verifica o fluxo real usado por `core/lote_tecnicas.py`
        parsed = lote_tecnicas._iv_parsear(dat_keithley, "P3HT_ref.dat", OpcoesParser(), dict(lote_tecnicas.IV_PARAMETROS))
        grupo = [ArquivoParseado(nome="P3HT_ref.dat", dados=parsed)]

        subs_cons = lote_tecnicas._iv_calcular(grupo, {**lote_tecnicas.IV_PARAMETROS, "modo": "consolidada"})
        assert len(subs_cons) == 1
        assert subs_cons[0].metricas["R"] > 0
        assert hasattr(addon_iv, "_UNIDADES_IV") and hasattr(addon_iv, "_ajustar_reta_ohm")

        subs_hist = lote_tecnicas._iv_calcular(grupo, {**lote_tecnicas.IV_PARAMETROS, "modo": "histerese"})
        assert subs_hist[0].metricas["ciclo_fechado"] is True
        assert subs_hist[0].metricas["area_histerese"] >= 0.0

    def test_uploader_iv_aceita_arquivos_sem_extensao_como_it_transiente(self):
        assert addon_iv.TIPOS_UPLOAD is None

        def _tipos_painel_entrada(caminho: Path):
            arvore = ast.parse(caminho.read_text(encoding="utf-8"), filename=str(caminho))
            chamadas = []
            for node in ast.walk(arvore):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "painel_entrada":
                    kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
                    chamadas.append(kw.get("tipos"))
            return chamadas

        tipos_it = _tipos_painel_entrada(RAIZ_PROJETO / "addons" / "addon_it_transiente.py")
        tipos_iv = _tipos_painel_entrada(RAIZ_PROJETO / "addons" / "addon_iv_dc.py")
        assert len(tipos_it) == 1 and isinstance(tipos_it[0], ast.Constant) and tipos_it[0].value is None
        assert len(tipos_iv) == 1
        assert isinstance(tipos_iv[0], ast.Name) and tipos_iv[0].id == "TIPOS_UPLOAD"

    @pytest.mark.parametrize(
        "nome_arquivo,conteudo",
        [
            (
                "I-V P3HT - S1 - Ar - 16-07",
                (
                    "Keithley 238 High Current Source Measure Unit\r\n"
                    "Sample: P3HT - S1 - Ar\r\n"
                    "Date: 16/07/2025\r\n"
                    "\r\n"
                    "Voltage (V)\tCurrent (A)\r\n"
                    "-10.0\t-2.0e-6\r\n"
                    "-5.0\t-1.0e-6\r\n"
                    "0.0\t0.0\r\n"
                    "5.0\t1.0e-6\r\n"
                    "10.0\t2.0e-6\r\n"
                    "5.0\t1.1e-6\r\n"
                    "0.0\t1.0e-7\r\n"
                    "-5.0\t-9.0e-7\r\n"
                    "-10.0\t-2.0e-6\r\n"
                ).encode("utf-8"),
            ),
            (
                "I-V P3HT - S1 - Ar - 16-07",
                (
                    "Keithley 238\n"
                    "Operador: Lab\n\n"
                    "Voltage (V)   Current (A)\n"
                    "-10.0   -2.0e-6\n"
                    "0.0     0.0\n"
                    "10.0    2.0e-6\n"
                ).encode("utf-8"),
            ),
        ],
        ids=["keithley238_tab_crlf", "keithley238_espacos"],
    )
    def test_leitura_arquivos_sem_extensao_keithley_238(self, nome_arquivo, conteudo):
        curva = ler_arquivo_iv_universal(conteudo, nome_arquivo=nome_arquivo)
        assert curva.nome_arquivo == nome_arquivo
        assert curva.col_v_origem == "Voltage (V)"
        assert curva.col_i_origem == "Current (A)"
        assert curva.df["Voltage"].iloc[0] == pytest.approx(-10.0)
        assert curva.df["Current"].iloc[0] == pytest.approx(-2.0e-6)
        assert curva.metadados.condicao == "Ar"

        fit = ajustar_regime_ohmico(
            curva.df["Voltage"].to_numpy(dtype=float),
            curva.df["Current"].to_numpy(dtype=float),
            fator_geom=5.1,
        )
        assert fit["r_ohms"] == pytest.approx(5.0e6, rel=0.05)

    def test_arquivo_sem_extensao_com_ponto_decimal_preserva_metadados_e_rejeita_binario(self):
        conteudo = b"Voltage (V)\tCurrent (A)\n-2.0\t-4.0e-6\n0.0\t0.0\n2.0\t4.0e-6\n"
        curva = ler_arquivo_iv_universal(conteudo, nome_arquivo="I-V P3HT - 0.5V - S1")
        assert len(curva.df) == 3
        assert "0.5V" in curva.metadados.parametros_nome
        assert "P3HT" in curva.metadados.amostra

        with pytest.raises(ValueError):
            ler_arquivo_iv_universal(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe", nome_arquivo="binario_sem_ext")


# ==============================================================================
# 5. FIGURAS PURAS E EXPORTAÇÃO EM .ZIP
# ==============================================================================
class TestFigurasEExportacaoZipIV:
    def test_geracao_figuras_e_zip_consolidado(self):
        cfg = _cfg_teste()
        v_grid = np.linspace(-2.0, 2.0, 41)
        i_ida = 1e-4 * v_grid + 2e-5
        i_volta = 1e-4 * v_grid - 1e-5
        fit = ajustar_regime_ohmico(v_grid, 0.5 * (i_ida + i_volta), fator_geom=5.1)

        fig_lin = plotar_iv_linear(
            v_grid,
            [
                {
                    "rotulo": "Amostra_A",
                    "i_mean": 0.5 * (i_ida + i_volta),
                    "i_std": np.zeros_like(v_grid),
                    "n_amostras": 1,
                    "fit": fit,
                    "label_fit": "Ajuste Linear",
                }
            ],
            cfg,
            xlabel="Tensão (V)",
            ylabel="Densidade J (mA/cm²)",
            unid_v="V",
            unid_i="mA",
            area_cm2=0.5,
        )
        fig_log = plotar_iv_semilog(
            [{"rotulo": "Amostra_A", "voltage": v_grid, "current": i_ida}],
            cfg,
            xlabel="Tensão (V)",
            ylabel="|I| (A)",
            unid_v="V",
            unid_i="A",
            v0_ref=1.5,
        )
        fig_hist = plotar_iv_histerese(
            v_grid,
            i_ida,
            i_volta,
            cfg,
            rotulo_base="Amostra_A",
            xlabel="Tensão (V)",
            ylabel="Corrente (µA)",
            unid_v="V",
            unid_i="µA",
        )

        zip_bytes = construir_pacote_zip_iv(
            cfg,
            df_resumo=pd.DataFrame([{"Série": "Amostra_A", "R (Ω)": fit["r_ohms"], "R2": fit["r2"]}]),
            df_curvas=pd.DataFrame({"V (V)": v_grid, "I_ida (A)": i_ida, "I_volta (A)": i_volta}),
            figuras={
                "figuras/linear": fig_lin,
                "figuras/semilog": fig_log,
                "figuras/histerese": fig_hist,
            },
            metadados={"modulo": addon_iv.TITLE},
        )
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            nomes = set(zf.namelist())
            assert "tabelas/resumo_parametros_iv.csv" in nomes
            assert "dados/curvas_iv_processadas.csv" in nomes
            assert "figuras/linear.png" in nomes
            assert "figuras/semilog.png" in nomes
            assert "figuras/histerese.png" in nomes
            assert "MANIFEST.json" in nomes


# ==============================================================================
# 6. LABWORKS LOG DATA FILE, CONDUTÂNCIA DIFERENCIAL (dI/dV) E RESÍDUO LINEAR
# ==============================================================================
class TestLabWorksEDiferencialResiduo:
    def test_labworks_ciclico_com_linhas_vazias_incompletas_e_sem_extensao(self):
        labworks_txt = "\n".join(
            [
                "LabWorks Log Data File",
                "[Header]",
                "Instrument=Keithley 238",
                "Source Function=Voltage",
                "Measure Function=Current",
                "",
                "[Data]",
                "Time Stamp (sec),Source,Measure",
                "0.000,0.0,0.0e+0",
                "0.500,1.0,1.2e-6",
                "",
                "1.000,2.0,2.5e-6",
                "1.250,",
                "1.300,0.5",
                "1.500,1.0,1.0e-6",
                "2.000,0.0,-0.2e-6",
                "2.500,-1.0,-1.3e-6",
                "3.000,-2.0,-2.6e-6",
                "3.200,,",
                "3.500,-1.0,-1.0e-6",
                "4.000,0.0,0.1e-6",
                "",
                "[Summary]",
                "Status=Completed",
            ]
        ).encode("utf-8")

        curva = ler_arquivo_iv_universal(labworks_txt, nome_arquivo="LabWorks_I_V_P3HT")
        assert curva.origem_parser == "labworks"
        assert curva.col_v_origem == "Source"
        assert curva.col_i_origem == "Measure"
        assert curva.col_t_origem == "Time Stamp (sec)"
        # Apenas as 9 linhas completas de [Data] permanecem (ignora vazias, truncadas e [Summary])
        assert len(curva.df) == 9
        assert curva.df.attrs["tem_histerese"] is True
        assert any("incompleta" in a for a in curva.avisos)

        v_grid = np.linspace(-2.0, 2.0, 21)
        amostra = [{"nome": curva.nome_arquivo, "df": curva.df}]
        mat_ida = interpolar_ramo_iv(amostra, v_grid, -2.0, 2.0, sinal_ramo=1)
        mat_volta = interpolar_ramo_iv(amostra, v_grid, -2.0, 2.0, sinal_ramo=-1)
        assert mat_ida is not None and mat_volta is not None
        hist = analisar_histerese_iv(v_grid, mat_ida[0], mat_volta[0])
        assert hist["area_histerese_w"] > 0.0
        assert hist["abertura_max_a"] > 0.0

    def test_labworks_source_current_measure_voltage(self):
        labworks_swap = "\n".join(
            [
                "LabWorks Log Data File",
                "[Header]",
                "Source Function=Current",
                "Measure Function=Voltage",
                "[Data]",
                "Time Stamp (sec),Source,Measure",
                "0.0,1.0e-6,0.5",
                "1.0,2.0e-6,1.0",
                "2.0,3.0e-6,1.5",
            ]
        ).encode("utf-8")

        curva = ler_arquivo_iv_universal(labworks_swap, nome_arquivo="swap_iv.txt")
        assert curva.origem_parser == "labworks"
        assert curva.col_v_origem == "Measure"
        assert curva.col_i_origem == "Source"
        assert np.allclose(curva.df["Voltage"].values, [0.5, 1.0, 1.5])
        assert np.allclose(curva.df["Current"].values, [1.0e-6, 2.0e-6, 3.0e-6])

    def test_condutancia_diferencial_analitica_e_savgol(self):
        v = np.linspace(-2.0, 2.0, 81)
        a_lin, b_cub = 2.0e-4, 5.0e-5
        i = a_lin * v + b_cub * (v ** 3)
        g_esperado = a_lin + 3.0 * b_cub * (v ** 2)

        res_d = calcular_condutancia_diferencial(v, i, suavizar_janela=0)
        assert res_d["janela_suavizacao"] == 0
        # No interior da malha, np.gradient recupera a derivada exata da cúbica com alta precisão
        assert np.allclose(res_d["g_diff_s"][2:-2], g_esperado[2:-2], rtol=1e-2)
        assert np.allclose(res_d["r_diff_ohm"][2:-2], 1.0 / g_esperado[2:-2], rtol=1e-2)

        res_sg = calcular_condutancia_diferencial(v, i, suavizar_janela=7)
        assert res_sg["janela_suavizacao"] == 7
        assert np.allclose(res_sg["g_diff_s"][5:-5], g_esperado[5:-5], rtol=2e-2)

    def test_residuo_linear_ohmico_vs_nao_linear(self):
        v = np.linspace(-2.0, 2.0, 41)
        i_ohm = 1.0e-4 * v + 2.0e-6

        res_ohm = calcular_residuo_linear_iv(v, i_ohm, incluir_intercepto=True)
        assert res_ohm["rmse_a"] == pytest.approx(0.0, abs=1e-12)
        assert res_ohm["nao_linearidade_pct"] == pytest.approx(0.0, abs=1e-9)

        # Sem intercepto em curva com offset mantém intercept=0 e expõe o desvio constante
        res_sem_b = calcular_residuo_linear_iv(v, i_ohm, incluir_intercepto=False)
        assert res_sem_b["fit"]["intercept"] == pytest.approx(0.0)
        assert res_sem_b["rmse_a"] == pytest.approx(2.0e-6, rel=1e-3)

        i_nao_lin = 1.0e-4 * v + 8.0e-5 * (v ** 3)
        res_nl = calcular_residuo_linear_iv(v, i_nao_lin, incluir_intercepto=True)
        assert res_nl["nao_linearidade_pct"] > 5.0
        assert res_nl["residuo_max_abs_a"] > 0.0

    def test_plotagem_pura_diferencial_residuo_e_zip_com_extras(self):
        cfg = _cfg_teste()
        v = np.linspace(-2.0, 2.0, 41)
        i = 1.0e-4 * v + 5.0e-5 * (v ** 3)
        res_d = calcular_condutancia_diferencial(v, i)
        res_r = calcular_residuo_linear_iv(v, i)

        fig_diff = plotar_iv_diferencial(
            [{"rotulo": "Amostra", "v": res_d["v"], "g_diff_s": res_d["g_diff_s"], "r_diff_ohm": res_d["r_diff_ohm"]}],
            cfg,
            xlabel="Tensão (V)",
            ylabel="dI/dV (S)",
        )
        fig_res = plotar_iv_residuo_linear(
            [{"rotulo": "Amostra", "v": res_r["v"], "residuo_a": res_r["residuo_a"]}],
            cfg,
            xlabel="Tensão (V)",
            ylabel="ΔI (µA)",
            unid_i="µA",
        )
        assert len(fig_diff.axes) == 1 and len(fig_res.axes) == 1

        zip_bytes = construir_pacote_zip_iv(
            cfg,
            df_resumo=pd.DataFrame([{"Série": "Amostra", "RMSE": res_r["rmse_a"]}]),
            df_curvas=pd.DataFrame({"V": v, "I": i}),
            figuras={"figuras/didv": fig_diff, "figuras/residuo": fig_res},
            tabelas_extras={
                "dados/condutancia_diferencial_didv.csv": pd.DataFrame({"V": res_d["v"], "dI_dV": res_d["g_diff_s"]}),
                "dados/residuo_linear_iv.csv": pd.DataFrame({"V": res_r["v"], "Residuo": res_r["residuo_a"]}),
            },
        )
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            nomes = set(zf.namelist())
            assert "figuras/didv.png" in nomes
            assert "figuras/residuo.png" in nomes
            assert "dados/condutancia_diferencial_didv.csv" in nomes
            assert "dados/residuo_linear_iv.csv" in nomes

