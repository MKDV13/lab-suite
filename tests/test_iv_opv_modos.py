# -*- coding: utf-8 -*-
"""
tests/test_iv_opv_modos.py
Testes unitários e de contrato para a v2.0 de `core/iv_core.py` e `addons/addon_iv_dc.py`:
  - Extração pura de parâmetros fotovoltaicos OPV (Jsc, Voc, Jmax, Vmax, Pmax, FF, eta, Rs, Rsh)
  - Conversões de área (cm², mm², m²) e irradiância (mW/cm², W/m², W/cm²)
  - Casos de borda (escuro, ôhmico, sem cruzamento J=0, sem V=0, polaridade invertida, entradas inválidas)
  - Comparação multi-amostra sem média entre amostras + figuras J×V e P×V + render_controle_series
  - Alternância entre Modo 1 (Sensores) e Modo 2 (OPVs) sem vazar estado, preservando presets e sem st.rerun()
  - Invariantes AST (zero st.* na Camada 1/get_batch_spec, zero st.rerun/st.sidebar, painel_entrada único)
"""

from __future__ import annotations

import ast
import importlib
import inspect
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from addons import addon_iv_dc as A_IV  # noqa: E402
from core import addon_utils as AU  # noqa: E402
from core import iv_core as IV_C  # noqa: E402
from core import ui as UI  # noqa: E402


def _cfg_plot(**extras: Any) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "font_family": "sans-serif",
        "font_labels": 11,
        "font_ticks": 9,
        "font_legend": 9,
        "spine_lw": 1.1,
        "tick_dir": "in",
        "ticks_top_right": True,
        "minor_ticks": True,
        "grid_style": "Desativada (Padrão Origin)",
        "usar_virgula": False,
        "fig_w": 6.8,
        "fig_h": 4.8,
        "export_dpi": 150,
        "export_fmt": "PNG",
        "transparent_bg": False,
        "csv_br": False,
        "legend_mode": "interna",
    }
    cfg.update(extras)
    return cfg


def _hex_norm(cor: Any) -> str:
    return str(mcolors.to_hex(cor)).upper()


def _curva_opv_shockley(
    v: np.ndarray,
    *,
    j_ph: float = 16.0,
    j0: float = 1e-8,
    n_vt: float = 0.038,
    r_sh: float = 1000.0,
) -> np.ndarray:
    """Curva J (mA/cm²) didática realista com resistência paralela finita."""
    return j0 * (np.exp(np.clip(v / n_vt, -40.0, 40.0)) - 1.0) + (v / r_sh) * 1e3 - j_ph


class TestOPVFotovoltaicoPuro:
    def test_parametros_shockley_e_equivalencia_unidades(self):
        v = np.linspace(-0.2, 1.0, 241)
        j_ma = _curva_opv_shockley(v, j_ph=16.0, j0=1e-8, n_vt=0.038, r_sh=1200.0)
        area_cm2 = 0.04  # 4.0 mm²
        i_amp = (j_ma * area_cm2) / 1e3

        res_cm2 = IV_C.extrair_parametros_fotovoltaicos(
            v,
            i_amp,
            area_cm2=0.04,
            unidade_area="cm²",
            irradiancia=100.0,
            unidade_irradiancia="mW/cm²",
        )
        res_mm2 = IV_C.extrair_parametros_fotovoltaicos(
            v,
            i_amp,
            area_cm2=4.0,
            unidade_area="mm²",
            irradiancia=1000.0,
            unidade_irradiancia="W/m²",
        )
        res_j = IV_C.extrair_parametros_fotovoltaicos(
            v,
            j_ma,
            area_cm2=0.04,
            unidade_area="cm²",
            irradiancia=0.1,
            unidade_irradiancia="W/cm²",
            entrada_eh_j=True,
            unidade_j_entrada="mA/cm²",
        )

        assert res_cm2["valido_pv"] is True
        assert res_cm2["tem_potencia_gerada"] is True
        assert res_cm2["cruzou_v0"] is True
        assert res_cm2["cruzou_j0"] is True
        assert res_cm2["j_sc_ma_cm2"] == pytest.approx(16.0, rel=1e-3)
        assert 0.70 < res_cm2["v_oc_v"] < 0.85
        assert 0.0 < res_cm2["v_max_v"] < res_cm2["v_oc_v"]
        assert 0.0 < res_cm2["j_max_ma_cm2"] < res_cm2["j_sc_ma_cm2"]
        assert res_cm2["p_max_mw_cm2"] == pytest.approx(
            res_cm2["v_max_v"] * res_cm2["j_max_ma_cm2"], rel=1e-6
        )
        assert res_cm2["ff"] == pytest.approx(
            res_cm2["p_max_mw_cm2"] / (res_cm2["v_oc_v"] * res_cm2["j_sc_ma_cm2"]),
            rel=1e-6,
        )
        assert 55.0 < res_cm2["ff_pct"] < 85.0
        assert res_cm2["eta_pct"] == pytest.approx(res_cm2["p_max_mw_cm2"], rel=1e-6)
        assert np.isfinite(res_cm2["r_s_ohm_cm2"]) and res_cm2["r_s_ohm_cm2"] > 0
        assert np.isfinite(res_cm2["r_sh_ohm_cm2"]) and res_cm2["r_sh_ohm_cm2"] > 500.0

        for outro in (res_mm2, res_j):
            for chave in ("j_sc_ma_cm2", "v_oc_v", "v_max_v", "j_max_ma_cm2", "p_max_mw_cm2", "ff_pct", "eta_pct"):
                assert outro[chave] == pytest.approx(res_cm2[chave], rel=1e-9)

    def test_triangulo_linear_exato_ff_25pct_e_polaridade_invertida(self):
        # J = -20 * (1 - V / 0.8) => Vmax = 0.4 V, Jmax = 10 mA/cm², Pmax = 4.0 mW/cm², FF = 25%
        v = np.array([-0.2, 0.0, 0.8, 1.0], dtype=float)
        j = -20.0 * (1.0 - v / 0.8)
        res = IV_C.extrair_parametros_fotovoltaicos(
            v,
            j,
            area_cm2=1.0,
            irradiancia=100.0,
            entrada_eh_j=True,
        )
        assert res["valido_pv"] is True
        assert res["j_sc_ma_cm2"] == pytest.approx(20.0, rel=1e-9)
        assert res["v_oc_v"] == pytest.approx(0.8, rel=1e-9)
        assert res["v_max_v"] == pytest.approx(0.4, rel=1e-9)
        assert res["j_max_ma_cm2"] == pytest.approx(10.0, rel=1e-9)
        assert res["p_max_mw_cm2"] == pytest.approx(4.0, rel=1e-9)
        assert res["ff_pct"] == pytest.approx(25.0, rel=1e-9)
        assert res["eta_pct"] == pytest.approx(4.0, rel=1e-9)

        # Se sinal vier invertido (+20 mA/cm² em V=0), modo normal rejeita e inverter_corrente=True recupera
        res_nao_inv = IV_C.extrair_parametros_fotovoltaicos(
            v, -j, area_cm2=1.0, entrada_eh_j=True, inverter_corrente=False
        )
        assert res_nao_inv["valido_pv"] is False
        assert res_nao_inv["tem_potencia_gerada"] is False

        res_inv = IV_C.extrair_parametros_fotovoltaicos(
            v, -j, area_cm2=1.0, entrada_eh_j=True, inverter_corrente=True
        )
        assert res_inv["valido_pv"] is True
        assert res_inv["p_max_mw_cm2"] == pytest.approx(4.0, rel=1e-9)

    def test_casos_borda_escuro_ohmico_truncado_e_erros(self):
        v = np.linspace(-0.5, 1.0, 61)

        # 1) Curva no escuro (Jph = 0)
        j_escuro = _curva_opv_shockley(v, j_ph=0.0, r_sh=5000.0)
        res_esc = IV_C.extrair_parametros_fotovoltaicos(v, j_escuro, area_cm2=0.1, entrada_eh_j=True)
        assert res_esc["valido_pv"] is False
        assert res_esc["tem_potencia_gerada"] is False
        assert np.isnan(res_esc["v_oc_v"])
        assert np.isnan(res_esc["p_max_mw_cm2"])
        assert np.isnan(res_esc["ff"])
        assert np.isnan(res_esc["eta_pct"])
        assert res_esc["motivo"]

        # 2) Resistor ôhmico puro (J = V / R)
        res_ohm = IV_C.extrair_parametros_fotovoltaicos(v, v * 5.0, area_cm2=0.1, entrada_eh_j=True)
        assert res_ohm["valido_pv"] is False
        assert res_ohm["tem_potencia_gerada"] is False

        # 3) Varredura truncada antes de Voc (sem cruzamento J=0)
        v_trunc = np.linspace(-0.2, 0.4, 31)
        j_trunc = _curva_opv_shockley(v_trunc, j_ph=15.0)
        res_trunc = IV_C.extrair_parametros_fotovoltaicos(v_trunc, j_trunc, area_cm2=0.1, entrada_eh_j=True)
        assert res_trunc["cruzou_v0"] is True
        assert res_trunc["cruzou_j0"] is False
        assert res_trunc["valido_pv"] is False
        assert res_trunc["tem_potencia_gerada"] is True
        assert res_trunc["j_sc_ma_cm2"] == pytest.approx(15.0, rel=1e-2)
        assert np.isnan(res_trunc["v_oc_v"])
        assert np.isnan(res_trunc["ff_pct"])
        assert np.isnan(res_trunc["eta_pct"])

        # 4) Janela sem V = 0 V
        v_pos = np.linspace(0.2, 1.0, 41)
        j_pos = _curva_opv_shockley(v_pos, j_ph=15.0)
        res_sem_v0 = IV_C.extrair_parametros_fotovoltaicos(v_pos, j_pos, area_cm2=0.1, entrada_eh_j=True)
        assert res_sem_v0["cruzou_v0"] is False
        assert res_sem_v0["valido_pv"] is False
        assert np.isnan(res_sem_v0["j_sc_ma_cm2"])
        assert np.isnan(res_sem_v0["eta_pct"])

        # 5) Entradas inválidas
        with pytest.raises(ValueError):
            IV_C.extrair_parametros_fotovoltaicos(v, j_escuro, area_cm2=0.0)
        with pytest.raises(ValueError):
            IV_C.extrair_parametros_fotovoltaicos(v, j_escuro, area_cm2=0.1, irradiancia=-10.0)
        with pytest.raises(ValueError):
            IV_C.extrair_parametros_fotovoltaicos([0.0], [0.0], area_cm2=0.1)
        with pytest.raises(ValueError):
            IV_C.converter_area_para_cm2(1.0, "km²")
        with pytest.raises(ValueError):
            IV_C.converter_irradiancia_para_mw_cm2(100.0, "lux")

    def test_auditoria_jv_sem_dupla_divisao_escuro_offset_jitter_ciclico_e_pv_esparso(self):
        # 1) CSV já exportado em J (mA/cm²): não divide novamente pela área
        csv_jv = (
            b"Voltage (V),J (mA/cm2)\n"
            b"-0.2,-19.0\n"
            b"0.0,-18.0\n"
            b"0.4,-16.0\n"
            b"0.8,0.0\n"
            b"1.0,10.0\n"
        )
        curva_jv = IV_C.ler_arquivo_iv_universal(csv_jv, nome_arquivo="simulador_jv.csv")
        assert curva_jv.entrada_eh_densidade_j is True
        assert curva_jv.unidade_j_origem == "mA/cm²"
        assert curva_jv.fator_i_origem == pytest.approx(1.0)

        series_jv, df_jv = IV_C.preparar_comparacao_opv(
            [{"nome": curva_jv.nome_arquivo, "nome_canonico": "Sim_JV", "curva": curva_jv, "df": curva_jv.df}],
            area_cm2=0.10,
        )
        assert len(series_jv) == 1
        assert df_jv.loc[0, "J_sc (mA/cm²)"] == pytest.approx(18.0, rel=1e-9)

        # 2) Curva no escuro com pequeno offset negativo residual não vaza Jsc nem Voc espúrios
        v = np.linspace(-0.2, 1.0, 61)
        j_dark_off = 1e-8 * (np.exp(np.clip(v / 0.038, -40.0, 40.0)) - 1.0) - 1e-11
        res_off = IV_C.extrair_parametros_fotovoltaicos(v, j_dark_off, area_cm2=0.1, entrada_eh_j=True)
        assert res_off["valido_pv"] is False
        assert np.isnan(res_off["j_sc_ma_cm2"])
        assert np.isnan(res_off["v_oc_v"])

        # 3) Varredura cíclica com jitter de 0.3 mV entre Ida e Volta (sem dente-de-serra)
        v_ida = np.linspace(-0.2, 1.0, 61)
        v_vol = v_ida[::-1] + 0.0003
        v_cic = np.concatenate([v_ida, v_vol])
        j_cic = _curva_opv_shockley(v_cic, j_ph=16.0, r_sh=1000.0)
        res_cic = IV_C.extrair_parametros_fotovoltaicos(v_cic, j_cic, area_cm2=1.0, entrada_eh_j=True)
        assert res_cic["valido_pv"] is True
        assert res_cic["r_sh_ohm_cm2"] > 500.0
        assert res_cic["r_s_ohm_cm2"] > 0.0

        # 4) Curva degenerada isolada no lote sem abortar curvas válidas
        s_mix, df_mix = IV_C.preparar_comparacao_opv(
            [
                {"nome": "ok.dat", "nome_canonico": "OK", "curva": curva_jv, "df": curva_jv.df},
                {
                    "nome": "dup.dat",
                    "nome_canonico": "Dup",
                    "df": pd.DataFrame({"Voltage": [0.5, 0.5], "Current": [-1e-3, -1e-3]}),
                },
            ],
            area_cm2=0.10,
        )
        assert len(s_mix) == 1
        assert len(df_mix) == 2
        assert df_mix.loc[1, "Condição"] == "Inválida / Insuficiente"

        # 5) plotar_potencia_opv inclui vértice (Vmax, Pmax) em varredura esparsa e não vaza figura em erro
        v_esp = np.array([-0.2, 0.0, 0.8, 1.0], dtype=float)
        j_esp = -20.0 * (1.0 - v_esp / 0.8)
        pv_esp = IV_C.extrair_parametros_fotovoltaicos(v_esp, j_esp, area_cm2=1.0, entrada_eh_j=True)
        fig_pv = IV_C.plotar_potencia_opv([{"label": "tri", "pv": pv_esp}], _cfg_plot())
        try:
            y_linha = fig_pv.axes[0].lines[0].get_ydata()
            assert float(np.max(y_linha)) == pytest.approx(4.0, rel=1e-9)
        finally:
            plt.close(fig_pv)

        with pytest.raises(ValueError):
            IV_C.plotar_jv_opv([{"label": "tri", "pv": pv_esp}], _cfg_plot(), unid_v="kV")
        with pytest.raises(ValueError):
            IV_C.plotar_potencia_opv([{"label": "tri", "pv": pv_esp}], _cfg_plot(), unid_v="kV")
        assert plt.get_fignums() == []


class TestComparacaoOPVeIntegracaoSeries:
    def test_preparar_comparacao_opv_multi_amostra_e_plots(self, monkeypatch):
        estado: Dict[str, Any] = {}
        botoes: Dict[str, Any] = {}

        class _Slot:
            def button(self, label, key=None, **kw):
                botoes[key] = (kw.get("on_click"), kw.get("args", ()))
                return False

            def text_input(self, label, value="", key=None, **kw):
                estado.setdefault(key, value)
                return estado[key]

            def color_picker(self, label, value="#000000", key=None, **kw):
                estado.setdefault(key, value)
                return estado[key]

            def selectbox(self, label, options=(), index=0, key=None, **kw):
                if key not in estado and options:
                    estado[key] = options[index]
                return estado.get(key)

        monkeypatch.setattr(UI.st, "expander", lambda *a, **kw: nullcontext())
        monkeypatch.setattr(UI.st, "caption", lambda *a, **kw: None)
        monkeypatch.setattr(UI.st, "columns", lambda spec: tuple(_Slot() for _ in spec))
        monkeypatch.setattr(
            UI.st,
            "button",
            lambda label, key=None, **kw: botoes.setdefault(key, (kw.get("on_click"), kw.get("args", ()))) and False,
        )

        v = np.linspace(-0.2, 1.0, 121)
        area_cm2 = 0.045
        i_dark = (_curva_opv_shockley(v, j_ph=0.0, r_sh=4000.0) * area_cm2) / 1e3
        i_luz1 = (_curva_opv_shockley(v, j_ph=14.0, r_sh=900.0) * area_cm2) / 1e3
        i_luz2 = (_curva_opv_shockley(v, j_ph=18.5, r_sh=1500.0) * area_cm2) / 1e3

        ativas = [
            {"nome": "OPV_Escuro.dat", "nome_canonico": "OPV_Escuro", "df": pd.DataFrame({"Voltage": v, "Current": i_dark, "Sweep_Sign": np.ones_like(v)})},
            {"nome": "OPV_LoteA.dat", "nome_canonico": "OPV_LoteA", "df": pd.DataFrame({"Voltage": v, "Current": i_luz1, "Sweep_Sign": np.ones_like(v)})},
            {"nome": "OPV_LoteB.dat", "nome_canonico": "OPV_LoteB", "df": pd.DataFrame({"Voltage": v, "Current": i_luz2, "Sweep_Sign": np.ones_like(v)})},
        ]
        nomes_can = [a["nome_canonico"] for a in ativas]
        pal = ("#111111", "#CC3311", "#0077BB")

        UI.render_controle_series(nomes_can, _cfg_plot(), A_IV._KEY_SERIES_IV, paleta_padrao=pal, estado=estado)
        estado[f"{A_IV._KEY_SERIES_IV}_series_rotulos"]["OPV_LoteB"] = "Lote B (AM 1,5G)"
        estado[f"{A_IV._KEY_SERIES_IV}_series_cores"]["OPV_LoteB"] = "#009988"
        cfg_ser = UI.render_controle_series(nomes_can, _cfg_plot(), A_IV._KEY_SERIES_IV, paleta_padrao=pal, estado=estado)
        ativas_ord = A_IV.aplicar_config_series_iv(ativas, cfg_ser)

        series_opv, df_res = IV_C.preparar_comparacao_opv(
            ativas_ord,
            area_cm2=4.5,
            unidade_area="mm²",
            irradiancia=100.0,
            unidade_irradiancia="mW/cm²",
        )
        assert len(series_opv) == 3
        assert len(df_res) == 3
        assert df_res.loc[0, "Condição"] == "Escuro / Sem geração"
        assert df_res.loc[2, "Série"] == "Lote B (AM 1,5G)"
        # Verifica que não houve média entre LoteA e LoteB
        assert df_res.loc[2, "J_sc (mA/cm²)"] > df_res.loc[1, "J_sc (mA/cm²)"] + 3.0

        cfg = _cfg_plot()
        fig_jv = IV_C.plotar_jv_opv(
            series_opv,
            cfg,
            limites_manuais=(-0.2, 1.0, -22.0, 20.0),
        )
        try:
            ax_jv = fig_jv.axes[0]
            textos_leg = [t.get_text() for t in ax_jv.get_legend().get_texts()]
            assert "Lote B (AM 1,5G)" in textos_leg
            cores_curvas = [_hex_norm(ln.get_color()) for ln in ax_jv.lines if ln.get_label() == "Lote B (AM 1,5G)"]
            assert cores_curvas == ["#009988"]
            assert ax_jv.get_xlim() == pytest.approx((-0.2, 1.0))
        finally:
            plt.close(fig_jv)

        fig_pv = IV_C.plotar_potencia_opv(series_opv, cfg)
        try:
            ax_pv = fig_pv.axes[0]
            assert [t.get_text() for t in ax_pv.get_legend().get_texts()] == ["OPV_LoteA", "Lote B (AM 1,5G)"]
        finally:
            plt.close(fig_pv)

        # Somente curva no escuro -> plotar_potencia_opv deve recusar explicitamente
        series_so_escuro, _ = IV_C.preparar_comparacao_opv(ativas_ord[:1], area_cm2=0.045)
        with pytest.raises(ValueError):
            IV_C.plotar_potencia_opv(series_so_escuro, cfg)

        assert plt.get_fignums() == []


class TestAlternanciaModosEContratosIV:
    def test_troca_modo_poda_limites_inativos_e_preserva_presets(self):
        store: Dict[str, Any] = {
            "iv_modo_trabalho": A_IV._MODO_OPV,
            "iv_lim_xmin_sensores_Consolidado": -1.0,
            "iv_lim_ymax_sensores_Consolidado": 10.0,
            "iv_lim_xmin_opv_jv": -0.2,
            "iv_leg": "Grupo Sensor VOC",
            "iv_leg_auto": "Grupo Sensor VOC",
            "iv_cache_zip": ("sig_antiga", b"PK...", "pacote.zip"),
            "iv_zip_bytes": b"old",
            "iv_zip_sig": "old",
            f"{A_IV._KEY_SERIES_IV}_series_ordem": ["Curva1"],
            f"{A_IV._KEY_SERIES_IV}_presets_series": {"Artigo OPV": {"rotulos": {"Curva1": "Escuro"}, "cores": {}}},
        }
        est = AU.namespace_estado("iv", store=store)

        # Alterna para Modo 2 (OPV): limpa limites do Modo 1, legenda de grupo e cache zip; preserva OPV, ordem e presets
        A_IV._ao_trocar_modo_iv(est, store=store)
        assert "iv_lim_xmin_sensores_Consolidado" not in store
        assert "iv_lim_ymax_sensores_Consolidado" not in store
        assert "iv_lim_xmin_opv_jv" in store
        assert "iv_leg" not in store and "iv_leg_auto" not in store
        assert "iv_cache_zip" not in store and "iv_zip_bytes" not in store
        assert f"{A_IV._KEY_SERIES_IV}_series_ordem" in store
        assert f"{A_IV._KEY_SERIES_IV}_presets_series" in store

        # Alterna de volta para Modo 1 (Sensores): limpa limites do Modo 2
        store["iv_modo_trabalho"] = A_IV._MODO_SENSORES
        store["iv_lim_xmin_sensores_Consolidado"] = -2.0
        A_IV._ao_trocar_modo_iv(est, store=store)
        assert "iv_lim_xmin_opv_jv" not in store
        assert "iv_lim_xmin_sensores_Consolidado" in store
        assert f"{A_IV._KEY_SERIES_IV}_presets_series" in store

        # Esvaziamento limpa séries e limites restantes, mantendo presets
        A_IV._podar_estado_iv(est, modo_ativo=A_IV._MODO_SENSORES, limpar_series=True, store=store)
        assert "iv_lim_xmin_sensores_Consolidado" not in store
        assert not any(k.startswith(f"{A_IV._KEY_SERIES_IV}_ser") for k in store)
        assert f"{A_IV._KEY_SERIES_IV}_presets_series" in store

    def test_render_corpo_modo_opv_integrado_com_controle_series_e_zero_rerun(self, monkeypatch):
        v = np.linspace(-0.2, 0.9, 55)
        conteudo_luz = "\n".join(
            ["Voltage (V)\tCurrent (A)"] + [f"{vi:.4f}\t{ji * 0.1e-3:.6e}" for vi, ji in zip(v, _curva_opv_shockley(v, j_ph=15.0))]
        ).encode("utf-8")
        conteudo_esc = "\n".join(
            ["Voltage (V)\tCurrent (A)"] + [f"{vi:.4f}\t{ji * 0.1e-3:.6e}" for vi, ji in zip(v, _curva_opv_shockley(v, j_ph=0.0))]
        ).encode("utf-8")

        store: Dict[str, Any] = {
            "iv_modo_trabalho": A_IV._MODO_OPV,
            "iv_opv_area_val": 0.10,
            "iv_opv_area_unid": "cm²",
            "iv_opv_irr_val": 100.0,
            "iv_opv_irr_unid": "mW/cm²",
            f"{A_IV._KEY_SERIES_IV}_presets_series": {"MeuPreset": {"rotulos": {}, "cores": {}}},
        }

        class _DummyWidget:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __getattr__(self, name):
                def _fn(*a, **kw):
                    k = kw.get("key")
                    if k and k in store:
                        return store[k]
                    if name == "text_input":
                        val = kw.get("value", a[1] if len(a) > 1 else "")
                    elif name in ("selectbox", "radio"):
                        opts = list(kw.get("options", a[1] if len(a) > 1 else []))
                        idx = kw.get("index", 0)
                        val = opts[idx] if opts else None
                    elif name == "multiselect":
                        val = list(kw.get("default", []))
                    elif name == "number_input":
                        val = kw.get("value", a[3] if len(a) > 3 else 0.0)
                    elif name in ("slider",):
                        val = kw.get("value", (0.0, 1.0))
                    elif name in ("checkbox", "color_picker"):
                        val = kw.get("value", False if name == "checkbox" else "#000000")
                    else:
                        val = False
                    if k:
                        store[k] = val
                    return val
                return _fn

        def _fake_columns(spec):
            n = spec if isinstance(spec, int) else len(spec)
            return tuple(_DummyWidget() for _ in range(n))

        figs_plotadas: List[Any] = []
        registros_coletor: List[Any] = []

        monkeypatch.setattr(A_IV.st, "session_state", store)
        monkeypatch.setattr(UI.st, "session_state", store)
        monkeypatch.setattr(A_IV.st, "expander", lambda *a, **kw: nullcontext())
        monkeypatch.setattr(UI.st, "expander", lambda *a, **kw: nullcontext())
        monkeypatch.setattr(A_IV.st, "columns", _fake_columns)
        monkeypatch.setattr(UI.st, "columns", _fake_columns)
        monkeypatch.setattr(A_IV.st, "radio", _DummyWidget().radio)
        monkeypatch.setattr(A_IV.st, "slider", _DummyWidget().slider)
        monkeypatch.setattr(A_IV.st, "caption", lambda *a, **kw: None)
        monkeypatch.setattr(UI.st, "caption", lambda *a, **kw: None)
        monkeypatch.setattr(A_IV.st, "markdown", lambda *a, **kw: None)
        monkeypatch.setattr(A_IV.st, "dataframe", lambda *a, **kw: None)
        monkeypatch.setattr(A_IV.st, "metric", lambda *a, **kw: None)
        monkeypatch.setattr(A_IV.st, "info", lambda *a, **kw: None)
        monkeypatch.setattr(A_IV.st, "divider", lambda *a, **kw: None)
        monkeypatch.setattr(A_IV.st, "button", lambda *a, **kw: False)
        monkeypatch.setattr(UI.st, "button", lambda *a, **kw: False)
        monkeypatch.setattr(A_IV.st, "download_button", lambda *a, **kw: False)
        monkeypatch.setattr(A_IV.st, "pyplot", lambda fig, **kw: figs_plotadas.append(fig))
        monkeypatch.setattr(A_IV, "cabecalho_secao", lambda *a, **kw: None)
        monkeypatch.setattr(A_IV, "linha_metricas", lambda *a, **kw: None)
        monkeypatch.setattr(A_IV, "botao_download_figura", lambda *a, **kw: None)
        monkeypatch.setattr(A_IV, "botao_download_csv", lambda *a, **kw: None)
        zip_capturado: Dict[str, Any] = {}

        def _cap_zip(estado_arg, cfg_arg, construtor_fn, **kw):
            zip_capturado["assinatura"] = kw.get("assinatura")
            zip_capturado["bytes"] = construtor_fn()

        monkeypatch.setattr(A_IV, "render_botao_exportacao_zip", _cap_zip)
        monkeypatch.setattr(A_IV, "seletor_preset_ui", lambda cfg, *a, **kw: cfg)

        arqs_fake = [
            SimpleNamespace(name="OPV_AM15G.dat", getvalue=lambda b=conteudo_luz: b),
            SimpleNamespace(name="OPV_Escuro.dat", getvalue=lambda b=conteudo_esc: b),
        ]
        monkeypatch.setattr(
            A_IV,
            "painel_entrada",
            lambda *a, **kw: SimpleNamespace(vazia=False, arquivos=arqs_fake, slot_diag=None, opcoes=None),
        )

        coletor = SimpleNamespace(adicionar=lambda amostra, met, **kw: registros_coletor.append((amostra, met)))
        A_IV._render_corpo(_cfg_plot(), coletor)

        assert len(figs_plotadas) == 3  # J×V, P×V e Semilog
        assert len(registros_coletor) == 2
        nomes_reg = [r[0] for r in registros_coletor]
        assert nomes_reg == ["OPV_AM15G", "OPV_Escuro"]
        assert "eta" in registros_coletor[0][1] and registros_coletor[0][1]["eta"] > 0.0
        assert zip_capturado["bytes"][:2] == b"PK"
        sig_1 = zip_capturado["assinatura"]
        assert f"{A_IV._KEY_SERIES_IV}_presets_series" in store
        assert plt.get_fignums() == []

        # Mudança de rótulo ou limites manuais deve invalidar assinatura do .zip e não recortar curva negativa
        store["iv_opv_xlab"] = "Potential, V (V)"
        store["iv_opv_man_lim"] = True
        A_IV._render_corpo(_cfg_plot(), coletor)
        assert zip_capturado["assinatura"] != sig_1
        assert store["iv_lim_ymax_opv_jv"] > float(np.max(_curva_opv_shockley(v, j_ph=15.0)))
        assert plt.get_fignums() == []

        # Override inválido de área via session_state é tratado com aviso sem quebrar o fragmento
        avisos: List[str] = []
        monkeypatch.setattr(A_IV.st, "warning", lambda msg, **kw: avisos.append(str(msg)))
        store["iv_opv_area_val"] = 0.0
        A_IV._render_corpo(_cfg_plot(), coletor)
        assert len(avisos) >= 1
        assert plt.get_fignums() == []

    def test_invariantes_ast_camada1_batch_spec_sem_rerun_sidebar_e_painel_unico(self):
        # 1. Novas funções em core/iv_core.py sem st.*
        for fn_nome in (
            "detectar_coluna_densidade_j",
            "converter_area_para_cm2",
            "converter_irradiancia_para_mw_cm2",
            "extrair_parametros_fotovoltaicos",
            "preparar_comparacao_opv",
            "plotar_jv_opv",
            "plotar_potencia_opv",
        ):
            fn = getattr(IV_C, fn_nome)
            tree = ast.parse(inspect.getsource(fn))
            hits = [
                n.attr
                for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
            ]
            assert hits == [], f"core.iv_core.{fn_nome} referenciou st.*: {hits}"

        # 2. get_batch_spec() e funções do lote sem st.*
        spec = A_IV.get_batch_spec()
        for fn in (A_IV.get_batch_spec, spec.parsear, spec.calcular, spec.gerar_saida, spec.gerar_figura_grupo):
            tree = ast.parse(inspect.getsource(fn))
            hits = [
                n.attr
                for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
            ]
            assert hits == [], f"addon_iv_dc.{fn.__name__} referenciou st.*: {hits}"

        # 3. addon_iv_dc sem st.rerun, sem st.sidebar e com exatamente 1 painel_entrada
        src = Path(A_IV.__file__).read_text(encoding="utf-8")
        tree_mod = ast.parse(src)
        proibidos = [
            n.attr
            for n in ast.walk(tree_mod)
            if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id == "st"
            and n.attr in ("rerun", "sidebar")
        ]
        assert proibidos == [], f"addon_iv_dc usou st.{proibidos}"

        paineis = [
            n
            for n in ast.walk(tree_mod)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "painel_entrada"
        ]
        assert len(paineis) == 1
        kw_painel = {k.arg: k.value for k in paineis[0].keywords if k.arg is not None}
        assert isinstance(kw_painel.get("tipos"), ast.Name) and kw_painel["tipos"].id == "TIPOS_UPLOAD"
