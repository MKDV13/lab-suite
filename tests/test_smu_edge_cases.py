# -*- coding: utf-8 -*-
"""
tests/test_smu_edge_cases.py
Testes de casos de borda típicos de unidades fonte-medição (SMU) e séries experimentais
para `addon_iv_dc.py`, `addon_it_transiente.py`, `core/iv_core.py`, `core/it_core.py`
e `core/parsers.py` (agnósticos a equipamento e material).
"""

from __future__ import annotations

import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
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

from addons import addon_it_transiente as addon_it  # noqa: E402
from addons import addon_iv_dc as addon_iv  # noqa: E402
from core import it_core, iv_core, parsers  # noqa: E402
from core.addon_utils import namespace_estado  # noqa: E402
from core.lote import ArquivoParseado  # noqa: E402
from core.parsers import OpcoesParser  # noqa: E402
from core.ui import ColetorResultados  # noqa: E402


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
        "legend_mode": "auto_compacta",
        "font_labels": 11,
        "font_ticks": 9,
        "font_legend": 9,
        "spine_lw": 1.1,
        "line_width": 1.5,
        "marker_size": 4.5,
        "fig_w": 6.4,
        "fig_h": 4.6,
        "export_dpi": 150,
        "export_fmt": "PNG",
        "transparent_bg": False,
        "csv_br": False,
    }


def _col_ui_dummy():
    class _Col:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def markdown(self, *args, **kwargs):
            return None

        def caption(self, *args, **kwargs):
            return None

        def metric(self, *args, **kwargs):
            return None

        def info(self, *args, **kwargs):
            return None

        def dataframe(self, *args, **kwargs):
            return None

        def selectbox(self, label, options, index=0, **kwargs):
            return options[index]

        def select_slider(self, label, options, value=0, **kwargs):
            return value

        def checkbox(self, label, value=False, **kwargs):
            return value

        def slider(self, label, min_value=0, max_value=10, value=5, **kwargs):
            return value

        def number_input(self, label, min_value=None, max_value=None, value=1, **kwargs):
            return value

    return _Col()


class TestVarreduraBipolarERamosIncompletosIV:
    def test_varredura_bipolar_10v_ida_volta_cruzando_zero_e_quadrantes(self):
        # -10 V a +10 V com passo 200 mV (101 pontos ida) + retorno +10 V a -10 V (101 pontos volta)
        v_ida = np.round(np.linspace(-10.0, 10.0, 101), 4)
        v_volta = np.round(np.linspace(10.0, -10.0, 101), 4)
        # Simula zeros com sinal mistos (+0.0 e -0.0) e resposta bipolar assimétrica cruzando 0 V
        v_ida[50] = -0.0
        v_volta[50] = +0.0
        r_fwd = 1000.0
        r_rev = 5000.0
        i_ida = np.where(v_ida >= 0.0, v_ida / r_fwd + 5e-5, v_ida / r_rev)
        i_volta = np.where(v_volta >= 0.0, v_volta / r_fwd - 2e-5, v_volta / r_rev - 4e-5)

        linhas = ["Voltage (mV),Current (µA)"]
        for v_val, i_val in zip(np.concatenate([v_ida, v_volta]), np.concatenate([i_ida, i_volta])):
            linhas.append(f"{v_val * 1e3:.6g},{i_val * 1e6:.6g}")
        conteudo = ("\n".join(linhas) + "\n").encode("utf-8")

        curva = iv_core.ler_arquivo_iv_universal(conteudo, nome_arquivo="bipolar_10v.csv")
        assert curva.df.attrs["tem_histerese"] is True
        assert curva.fator_v_origem == pytest.approx(1e-3)
        assert curva.fator_i_origem == pytest.approx(1e-6)
        assert np.all(np.isfinite(curva.df["Voltage"]))
        assert np.all(np.isfinite(curva.df["Current"]))

        # Verifica remoção de -0.0 em 0 V
        zeros_v = curva.df.loc[curva.df["Voltage"] == 0.0, "Voltage"].to_numpy()
        assert len(zeros_v) >= 2
        assert not np.any(np.signbit(zeros_v))

        # Transição entre quadrantes (Q3/Q4 -> Q1) e interpolação dos ramos separadamente
        v_grid = np.linspace(-10.0, 10.0, 101)
        mat_ida = iv_core.interpolar_ramo_iv([{"df": curva.df}], v_grid, -10.0, 10.0, sinal_ramo=1)
        mat_volta = iv_core.interpolar_ramo_iv([{"df": curva.df}], v_grid, -10.0, 10.0, sinal_ramo=-1)
        assert mat_ida is not None and mat_volta is not None
        assert float(np.min(mat_ida)) < 0.0 < float(np.max(mat_ida))

        hist = iv_core.analisar_histerese_iv(v_grid, mat_ida[0], mat_volta[0])
        assert np.isfinite(hist["area_histerese_w"]) and hist["area_histerese_w"] > 0.0
        assert np.isfinite(hist["desvio_max_histerese_pct"])

        ret = iv_core.calcular_razao_retificacao(
            curva.df["Voltage"].to_numpy(),
            curva.df["Current"].to_numpy(),
            v0=5.0,
        )
        assert ret["disponivel"] is True
        assert np.isfinite(ret["razao_retificacao"])
        assert ret["razao_retificacao"] > 1.0

    def test_ramos_incompletos_apenas_ida_e_apenas_volta_com_plato_inicial(self):
        v_ida = np.array([-2.0, -2.0, -1.0, 0.0, 1.0, 2.0])
        varr_ida = iv_core.classificar_varredura_iv(v_ida)
        assert varr_ida["tem_ida"] is True
        assert varr_ida["tem_volta"] is False
        assert varr_ida["tem_histerese"] is False

        # Apenas Volta iniciando com dois pontos em +2.0 V não deve inventar ramo de Ida
        v_volta = np.array([2.0, 2.0, 1.0, 0.0, -1.0, -2.0])
        varr_volta = iv_core.classificar_varredura_iv(v_volta)
        assert varr_volta["tem_ida"] is False
        assert varr_volta["tem_volta"] is True
        assert varr_volta["tem_histerese"] is False
        assert np.all(varr_volta["sweep_sign"] == -1)

        csv_volta = (
            "Voltage (V),Current (A)\n"
            "2.0,2e-3\n"
            "2.0,2e-3\n"
            "1.0,1e-3\n"
            "0.0,0.0\n"
            "-1.0,-1e-3\n"
            "-2.0,-2e-3\n"
        ).encode("utf-8")
        df_k, _ = parsers.extrair_keithley_iv(csv_volta)
        assert df_k.attrs["tem_histerese"] is False
        assert np.all(df_k["Sweep_Sign"] == -1)


class TestSaturacaoOfloENaoFinitosIV:
    def test_oflo_compliance_e_status_intercalados_preservam_pontos_validos_e_avisam(self):
        # Varredura -5 V a +5 V com saturação/compliance em +1 mA, OFLO no meio e linhas de status
        conteudo = (
            "Time (s),Voltage (V),Current (A)\n"
            "0,-5.0,-5.0e-4\n"
            "1,-3.0,-3.0e-4\n"
            "2,-1.0,-1.0e-4\n"
            "3,0.0,-0.0\n"
            "4,1.0,1.0e-4\n"
            "# STATUS: COMPLIANCE INTERCALADA\n"
            "5,2.0,OFLO\n"
            "6,2.5,inf\n"
            "7,3.0,1.0e-3\n"
            "8,3.5,1.0e-3\n"
            "9,4.0,1.0e-3\n"
            "10,4.5,1.0e-3\n"
            "11,5.0,1.0e-3\n"
        ).encode("utf-8")

        curva = iv_core.ler_arquivo_iv_universal(conteudo, nome_arquivo="compliance_mid.dat")
        assert len(curva.df) == 10
        assert float(curva.df["Voltage"].min()) == pytest.approx(-5.0)
        assert float(curva.df["Voltage"].max()) == pytest.approx(5.0)
        assert int(curva.df.attrs["n_oflo_corrente"]) == 1
        assert int(curva.df.attrs["n_nao_finitos_descartados"]) == 2
        assert bool(curva.df.attrs["saturacao_detectada"]) is True
        assert any("OFLO" in av for av in curva.avisos)
        assert any("saturação/compliance" in av for av in curva.avisos)

        # Grandezas derivadas permanecem seguras e finitas
        res_ohm = iv_core.ajustar_regime_ohmico(curva.df["Voltage"], curva.df["Current"])
        assert np.isfinite(res_ohm["r_ohms"]) and np.isfinite(res_ohm["conductance_s"])

        res_diff = iv_core.calcular_condutancia_diferencial(curva.df["Voltage"], curva.df["Current"])
        assert np.isfinite(res_diff["g_diff_media_s"]) and np.isfinite(res_diff["g_diff_max_s"])

        # Filtro de finitude de addon_iv_dc nunca publica NaN/inf no ColetorResultados
        filtrado = addon_iv._filtrar_metricas_finitas(
            {
                "R": 100.0,
                "G": float("nan"),
                "sigma": float("inf"),
                "ciclo_fechado": False,
                "n_curvas": 1,
            }
        )
        assert filtrado == {"R": 100.0, "ciclo_fechado": False, "n_curvas": 1}
        assert addon_iv._fmt_metrica_cientifica(float("nan"), 3, "S") == "—"
        assert addon_iv._fmt_metrica_num(float("inf"), 2, "%") == "—"

    def test_assinatura_zip_iv_muda_com_dados_parser_e_cfg_plot(self):
        df1 = pd.DataFrame({"Voltage": [-1.0, 0.0, 1.0], "Current": [-1e-4, 0.0, 1e-4], "Sweep_Sign": [1, 1, 1]})
        df2 = pd.DataFrame({"Voltage": [-1.0, 0.0, 1.0], "Current": [-2e-4, 0.0, 2e-4], "Sweep_Sign": [1, 1, 1]})
        a1 = [{"nome": "curva.csv", "nome_canonico": "curva", "label": "Curva", "color": "#000000", "df": df1}]
        a2 = [{"nome": "curva.csv", "nome_canonico": "curva", "label": "Curva", "color": "#000000", "df": df2}]
        cfg1 = _cfg_teste()
        cfg2 = {**_cfg_teste(), "fig_w": 9.2}
        op1 = OpcoesParser()
        op2 = OpcoesParser(decimal=",")

        s_base = addon_iv._montar_assinatura_zip_iv(a1, op1, cfg1, "sensores")
        s_dados = addon_iv._montar_assinatura_zip_iv(a2, op1, cfg1, "sensores")
        s_parser = addon_iv._montar_assinatura_zip_iv(a1, op2, cfg1, "sensores")
        s_cfg = addon_iv._montar_assinatura_zip_iv(a1, op1, cfg2, "sensores")

        assert len({s_base, s_dados, s_parser, s_cfg}) == 4


class TestTransienteSMU5VOfloEPicoInicialIT:
    def test_oflo_inicial_e_status_intercalados_preservam_t0_sem_deslocar_tempo(self):
        # Aquisição a 5 V com t0=0.0 em OFLO, pico de chaveamento em t=1,2 s, status no meio e patamar estável em 10 µA
        linhas = [
            "Time (s),Voltage (V),Current (A)",
            "0.0,5.0,OFLO",
            "1.0,5.0,2.5e-3",
            "2.0,5.0,8.0e-4",
            "3.0,5.0,1.0e-5",
            "4.0,5.0,1.01e-5",
            "# STATUS: RANGE HOLD",
            "5.0,5.0,NaN",
            "6.0,5.0,1.02e-5",
            "7.0,5.0,1.00e-5",
            "8.0,5.0,1.01e-5",
            "9.0,5.0,0.99e-5",
            "10.0,5.0,1.00e-5",
            "11.0,5.0,1.01e-5",
            "12.0,5.0,1.00e-5",
        ]
        conteudo = ("\n".join(linhas) + "\n").encode("utf-8")

        df_it, meta_it, info_escala = parsers.extrair_keithley_it(conteudo)
        assert list(df_it.columns) == ["Time_raw", "Current_raw"]
        assert info_escala["t0_bruto"] == pytest.approx(0.0)
        assert info_escala["n_oflo_descartados"] == 1
        assert info_escala["n_oflo_iniciais"] == 1
        assert info_escala["n_nao_finitos_descartados"] == 2
        assert len(df_it) == 11
        # Pontos após NaN/status (t=6..12 s) preservados integralmente
        assert float(df_it["Time_raw"].iloc[-1]) == pytest.approx(12.0)

        v_raw, col_v = it_core.extrair_coluna_tensao_it(meta_it, df_it, info_escala)
        assert col_v == "Voltage (V)" and v_raw is not None and len(v_raw) == len(df_it)

        # Sem deslocar o eixo de tempo quando zerar_t0=True
        t_sem_isolar, i_sem_isolar, v_sem, diag_sem = addon_it._preparar_serie_temporal_it(
            df_it,
            info_escala,
            fator_t_in_sec=1.0,
            fator_i_si=1.0,
            v_raw=v_raw,
            zerar_t0=True,
            descartar_ultimo=False,
            isolar_pico_inicial=False,
        )
        assert float(t_sem_isolar[0]) == pytest.approx(1.0)
        assert float(t_sem_isolar[-1]) == pytest.approx(12.0)
        assert diag_sem["tem_pico_inicial"] is True
        assert diag_sem["n_picos_iniciais"] == 2

        # Ao isolar o pico inicial de chaveamento, o eixo temporal dos pontos estáveis NÃO se desloca
        t_isolado, i_isolado, _, diag_iso = addon_it._preparar_serie_temporal_it(
            df_it,
            info_escala,
            fator_t_in_sec=1.0,
            fator_i_si=1.0,
            v_raw=v_raw,
            zerar_t0=True,
            descartar_ultimo=False,
            isolar_pico_inicial=True,
        )
        assert diag_iso["pico_inicial_isolado"] is True
        assert float(t_isolado[0]) == pytest.approx(3.0)
        assert float(t_isolado[-1]) == pytest.approx(12.0)
        assert float(np.max(i_isolado)) < 2.0e-5

        # Estabilidade I/I0 com ignorar_pico_inicial=True mantém dado bruto integral e exclui apenas cálculo
        est = it_core.analisar_estabilidade_it(
            t_sem_isolar,
            i_sem_isolar,
            v_sem,
            ignorar_pico_inicial=True,
        )
        assert est["pico_inicial_detectado"] is True
        assert est["n_picos_iniciais"] == 2
        assert est["n_pontos_brutos"] == len(t_sem_isolar)
        assert est["i_t0_a"] == pytest.approx(1.0e-5, rel=0.05)

    def test_assinatura_zip_it_muda_com_dados_parser_e_cfg_plot(self):
        cfg1 = _cfg_teste()
        cfg2 = {**_cfg_teste(), "export_dpi": 300}
        op1 = OpcoesParser()
        op2 = OpcoesParser(sep=";")
        s_cfg = [{"nome_original": "c1", "rotulo": "C1", "cor": "#000000"}]
        t_arr = np.array([0.0, 1.0, 2.0, 3.0])
        i_a = np.array([1e-5, 2e-5, 3e-5, 4e-5])
        i_b = np.array([1e-5, 5e-5, 3e-5, 4e-5])

        sig_base = addon_it._montar_assinatura_zip_it(s_cfg, [(t_arr, i_a)], op1, cfg1, "sensores")
        sig_dados = addon_it._montar_assinatura_zip_it(s_cfg, [(t_arr, i_b)], op1, cfg1, "sensores")
        sig_op = addon_it._montar_assinatura_zip_it(s_cfg, [(t_arr, i_a)], op2, cfg1, "sensores")
        sig_cfg = addon_it._montar_assinatura_zip_it(s_cfg, [(t_arr, i_a)], op1, cfg2, "sensores")

        assert len({sig_base, sig_dados, sig_op, sig_cfg}) == 4

    def test_lote_it_preserva_t0_com_oflo_inicial_e_emite_aviso(self):
        linhas = ["Time (s),Current (A)", "0,OFLO", "10,1e-5", "20,1.0e-5"]
        for t_s in range(30, 610, 10):
            # Pulso sintético de 120s-180s (2-3 min)
            val = 1.5e-5 if 120 <= t_s <= 180 else 1.0e-5
            linhas.append(f"{t_s},{val:.6e}")
        conteudo = ("\n".join(linhas) + "\n").encode("utf-8")

        params = dict(addon_it.IT_PARAMETROS)
        params["janelas"] = "2-3"
        arq = ArquivoParseado(
            nome="trans_oflo.csv",
            dados=addon_it._it_lote_parsear(conteudo, "trans_oflo.csv", OpcoesParser(), params),
            meta={"amostra": "Amostra5V"},
        )
        subs = addon_it._it_lote_calcular([arq], params)
        assert len(subs) == 1
        assert float(subs[0].dados["t"][0]) == pytest.approx(10.0 / 60.0)
        assert any("OFLO" in av for av in subs[0].avisos)
        for v in subs[0].metricas.values():
            if isinstance(v, float):
                assert np.isfinite(v)


class TestAusenciaDeVazamentoFigurasMatplotlib:
    def test_plotters_nucleos_iv_e_it_fecham_figura_em_excecao(self):
        plt.close("all")
        cfg = _cfg_teste()
        v = np.linspace(-1.0, 1.0, 11)
        i = 1e-3 * v

        with patch.object(iv_core, "aplicar_estilo_figura", side_effect=RuntimeError("boom iv")):
            with pytest.raises(RuntimeError, match="boom iv"):
                iv_core.plotar_iv_linear(
                    v,
                    [{"rotulo": "S1", "i_mean": i, "i_std": np.zeros_like(i), "n_amostras": 1}],
                    cfg,
                    xlabel="V",
                    ylabel="I",
                )
            with pytest.raises(RuntimeError, match="boom iv"):
                iv_core.plotar_iv_semilog([{"rotulo": "S1", "voltage": v, "current": i + 2e-3}], cfg, xlabel="V", ylabel="|I|")
            with pytest.raises(RuntimeError, match="boom iv"):
                iv_core.plotar_iv_histerese(v, i, i, cfg, rotulo_base="S1", xlabel="V", ylabel="I")
            with pytest.raises(RuntimeError, match="boom iv"):
                iv_core.plotar_iv_diferencial([{"rotulo": "S1", "v": v, "g_diff_s": np.ones_like(v), "r_diff_ohm": np.ones_like(v)}], cfg, xlabel="V", ylabel="g")
            with pytest.raises(RuntimeError, match="boom iv"):
                iv_core.plotar_iv_residuo_linear([{"rotulo": "S1", "v": v, "residuo_a": np.zeros_like(v)}], cfg, xlabel="V", ylabel="dI")

        with patch.object(it_core, "aplicar_estilo_figura", side_effect=RuntimeError("boom it")):
            with pytest.raises(RuntimeError, match="boom it"):
                it_core.plotar_tensao_it(np.arange(5, dtype=float), np.ones(5), cfg, xlabel="t")
            res_est = it_core.analisar_estabilidade_it(np.arange(5, dtype=float), np.ones(5) * 1e-5)
            with pytest.raises(RuntimeError, match="boom it"):
                it_core.plotar_estabilidade_it(res_est, cfg)
            res_din = it_core.analisar_dinamica_temporal_it(np.arange(5, dtype=float), np.ones(5) * 1e-5)
            with pytest.raises(RuntimeError, match="boom it"):
                it_core.plotar_dinamica_it(res_din, cfg)

        assert plt.get_fignums() == []

    def test_addons_iv_e_it_fecham_figuras_em_excecao_na_ui_e_lote(self):
        plt.close("all")
        cfg = _cfg_teste()

        # 1) Add-on I×V lote com exceção durante estilização/legenda
        v_grid = np.linspace(-1.0, 1.0, 11)
        fit_ok = iv_core.ajustar_regime_ohmico(v_grid, v_grid * 1e-3)
        sub_iv = SimpleNamespace(dados={"v_grid": v_grid, "media": (v_grid * 1e-3, fit_ok)}, sufixo="")
        with patch.object(addon_iv, "legenda_origin", side_effect=RuntimeError("boom lote iv")):
            with pytest.raises(RuntimeError, match="boom lote iv"):
                addon_iv._iv_lote_figura(sub_iv, "curva_iv", cfg)
            with pytest.raises(RuntimeError, match="boom lote iv"):
                addon_iv._iv_lote_figura_grupo([("A1", sub_iv)], "curva_iv", cfg)
        with pytest.raises(ValueError, match="Nenhuma série"):
            addon_iv._iv_lote_figura_grupo([], "curva_iv", cfg)

        # 2) Add-on I×t lote e bloco interno com exceção
        t_it = np.linspace(0.0, 5.0, 11)
        i_it = np.ones_like(t_it) * 1e-5
        sub_it = SimpleNamespace(
            dados={"sigla_t": "min", "t": t_it, "i": i_it, "janelas": [], "pt90": []},
            sufixo="",
        )
        with patch.object(addon_it, "legenda_origin", side_effect=RuntimeError("boom lote it")):
            with pytest.raises(RuntimeError, match="boom lote it"):
                addon_it._it_lote_figura(sub_it, "curva_it", cfg)
            with pytest.raises(RuntimeError, match="boom lote it"):
                addon_it._it_lote_figura_grupo([("A1", sub_it)], "curva_it", cfg)
            with pytest.raises(RuntimeError, match="boom lote it"):
                addon_it._montar_fig_bloco_it(
                    titulo_base="Teste",
                    legenda_it="L",
                    lbl_x_it="t",
                    lbl_y_it="I",
                    t_plot_b=t_it,
                    y_it_b=i_it * 1e6,
                    i_amp_orig_b=i_it,
                    curva_base_b=None,
                    mostrar_base_no_grafico=False,
                    converter_si_fn=lambda a: (a * 1e6, "I"),
                    janelas_exibir=[],
                    pontos_t90_plot=[],
                    pontos_trec_plot=[],
                    t_ini_plot=0.0,
                    t_max_corte=5.0,
                    cor_curva_it="#000000",
                    cor_faixa_it="#8CA2FF",
                    rotulo_purga="",
                    marcar_pontos_cinetica=False,
                    cfg_plot=cfg,
                )
        with pytest.raises(ValueError, match="Nenhuma série"):
            addon_it._it_lote_figura_grupo([], "curva_it", cfg)

        # 3) Abas da UI de addon_iv_dc e blocos de addon_it_transiente fecham figuras mesmo se st.pyplot falhar
        store: dict = {}
        est_iv = namespace_estado("iv_test", store=store)
        coletor_iv = ColetorResultados("I×V", "addon_iv_dc")
        df_iv = pd.DataFrame(
            {
                "Voltage": np.concatenate([v_grid, v_grid[::-1]]),
                "Current": np.concatenate([v_grid * 1e-3, v_grid[::-1] * 1e-3 + 1e-5]),
                "Sweep_Sign": np.concatenate([np.ones(11, dtype=int), -np.ones(11, dtype=int)]),
            }
        )
        ativas_ui = [{"nome": "t.csv", "nome_canonico": "t", "label": "t", "color": "#000000", "df": df_iv}]

        with ExitStack() as stack:
            stack.enter_context(patch.object(addon_iv.st, "columns", side_effect=lambda spec: [_col_ui_dummy() for _ in range(spec if isinstance(spec, int) else len(spec))]))
            stack.enter_context(patch.object(addon_iv.st, "pyplot", side_effect=RuntimeError("boom pyplot iv")))
            stack.enter_context(patch.object(addon_iv.st, "markdown"))

            with pytest.raises(RuntimeError, match="boom pyplot iv"):
                addon_iv._render_aba_linear(
                    estado=est_iv,
                    cfg_efetivo=cfg,
                    coletor=coletor_iv,
                    ativas=ativas_ui,
                    v_grid=v_grid,
                    v_min_sel=-1.0,
                    v_max_sel=1.0,
                    n_pts_iv=11,
                    legenda_iv="t",
                    unid_v="V",
                    unid_i="µA",
                    area_cm2=None,
                    rotulo_unid_y="µA",
                    modo_varredura="Curva Média",
                    kw_geom={"fator_geom": 5.1, "espessura_cm": None, "area_cm2": None},
                    fator_geom_meta=5.1,
                    fmt_res_sel="Notação Científica (Ω)",
                    fmt_cond_sel="S/m",
                    estilo_erro_iv="Apenas Pontos Médios",
                    xlabel_iv="V",
                    ylabel_iv="I",
                    cor_pts_iv="#000000",
                    cor_volta_or_fit="#E60000",
                    eixos_zero_iv=True,
                    mostrar_indiv_iv=False,
                    mostrar_r2_iv=True,
                    limites_manuais_iv=False,
                    usar_virgula=False,
                )
            with pytest.raises(RuntimeError, match="boom pyplot iv"):
                addon_iv._render_aba_semilog(
                    estado=est_iv,
                    cfg_efetivo=cfg,
                    coletor=coletor_iv,
                    ativas=ativas_ui,
                    v_min_sel=-1.0,
                    v_max_sel=1.0,
                    legenda_iv="t",
                    unid_v="V",
                    unid_i="µA",
                    area_cm2=None,
                    rotulo_unid_y="µA",
                    v0_retif=0.5,
                    usar_virgula=False,
                )
            with pytest.raises(RuntimeError, match="boom pyplot iv"):
                addon_iv._render_aba_histerese(
                    estado=est_iv,
                    cfg_efetivo=cfg,
                    coletor=coletor_iv,
                    ativas=ativas_ui,
                    v_grid=v_grid,
                    v_min_sel=-1.0,
                    v_max_sel=1.0,
                    legenda_iv="t",
                    unid_v="V",
                    unid_i="µA",
                    area_cm2=None,
                    rotulo_unid_y="µA",
                    xlabel_iv="V",
                    ylabel_iv="I",
                    usar_virgula=False,
                )
            with pytest.raises(RuntimeError, match="boom pyplot iv"):
                addon_iv._render_aba_diferencial_residuo(
                    estado=est_iv,
                    cfg_efetivo=cfg,
                    ativas=ativas_ui,
                    v_grid=v_grid,
                    v_min_sel=-1.0,
                    v_max_sel=1.0,
                    legenda_iv="t",
                    unid_v="V",
                    unid_i="µA",
                    area_cm2=None,
                    rotulo_unid_y="µA",
                    kw_geom={"fator_geom": 5.1, "espessura_cm": None, "area_cm2": None},
                    separar_padrao=False,
                    usar_virgula=False,
                )

        # 4) Blocos da UI de addon_it_transiente fecham figuras mesmo se st.pyplot falhar
        est_it = namespace_estado("it_test", store=store)
        t_ui = np.linspace(0.0, 10.0, 15)
        i_ui = 1e-5 + 1e-6 * np.sin(t_ui)
        v_ui = np.full_like(t_ui, 5.0)
        with ExitStack() as stack:
            stack.enter_context(patch.object(addon_it.st, "columns", side_effect=lambda spec: [_col_ui_dummy() for _ in range(spec if isinstance(spec, int) else len(spec))]))
            stack.enter_context(patch.object(addon_it.st, "pyplot", side_effect=RuntimeError("boom pyplot it")))
            stack.enter_context(patch.object(addon_it.st, "markdown"))

            with pytest.raises(RuntimeError, match="boom pyplot it"):
                addon_it._render_bloco_grafico(
                    subtitulo="Teste",
                    sufixo_key="todos",
                    titulo_base="Teste",
                    legenda_it="Curva",
                    lbl_x_it="Tempo (s)",
                    lbl_y_it="Corrente (µA)",
                    sigla_t_plot="s",
                    t_plot=t_ui,
                    y_it=i_ui * 1e6,
                    i_amp_orig=i_ui,
                    i_amp_si=i_ui,
                    curva_base_si=None,
                    mostrar_base_no_grafico=False,
                    converter_si_fn=lambda a: (a * 1e6, "µA"),
                    janelas_exibir=[],
                    metricas_ciclos=[],
                    covs_rotulo={},
                    pontos_t90_plot=[],
                    pontos_trec_plot=[],
                    t_min_corte=0.0,
                    t_max_corte=10.0,
                    cor_curva_it="#000000",
                    cor_faixa_it="#8CA2FF",
                    rotulo_purga="",
                    marcar_pontos_cinetica=False,
                    usar_virgula=False,
                    cfg_plot=cfg,
                )
            with pytest.raises(RuntimeError, match="boom pyplot it"):
                addon_it._render_bloco_estabilidade_it(
                    estado=est_it,
                    cfg_efetivo=cfg,
                    legenda_it="Curva",
                    lbl_x_it="Tempo (s)",
                    sigla_t_plot="s",
                    fator_plot_para_seg=1.0,
                    t_sec_raw=t_ui,
                    i_si_raw=i_ui,
                    v_raw=v_ui,
                    usar_virgula=False,
                )
            with pytest.raises(RuntimeError, match="boom pyplot it"):
                addon_it._render_bloco_dinamica_it(
                    estado=est_it,
                    cfg_efetivo=cfg,
                    legenda_it="Curva",
                    lbl_x_it="Tempo (s)",
                    sigla_t_plot="s",
                    fator_plot_para_seg=1.0,
                    t_sec_raw=t_ui,
                    i_si_raw=i_ui,
                    mask_patamar=None,
                    usar_virgula=False,
                )

        assert plt.get_fignums() == []
        assert len(est_iv.keys()) == 0
        assert len(est_it.keys()) == 0
