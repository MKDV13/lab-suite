# -*- coding: utf-8 -*-
"""
tests/test_controle_series_tecnicas.py
Testes unitários da integração de `render_controle_series` (ordem, rótulos, cores e presets)
nos add-ons UV-Vis (`addon_uvvis`), I×V (`addon_iv_dc`) e I×t (`addon_it_transiente`),
limpeza de estado ao esvaziar séries/arquivos e garantia AST de zero `st.*` na Camada 1.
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

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from addons import addon_it_transiente as A_IT  # noqa: E402
from addons import addon_iv_dc as A_IV  # noqa: E402
from addons import addon_uvvis as A_UV  # noqa: E402
from core import addon_utils as AU  # noqa: E402
from core import it_core as IT_C  # noqa: E402
from core import iv_core as IV_C  # noqa: E402
from core import ui as UI  # noqa: E402
from core import uvvis_core as UV_C  # noqa: E402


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


def _simular_ui_controle_series(monkeypatch, estado: Dict[str, Any], botoes: Dict[str, Any]) -> None:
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

    monkeypatch.setattr(UI.st, "expander", lambda tit, **kw: nullcontext())
    monkeypatch.setattr(UI.st, "caption", lambda *a, **kw: None)
    monkeypatch.setattr(UI.st, "columns", lambda spec: tuple(_Slot() for _ in spec))
    monkeypatch.setattr(
        UI.st,
        "button",
        lambda label, key=None, **kw: botoes.setdefault(key, (kw.get("on_click"), kw.get("args", ()))) and False,
    )


class TestControleSeriesUVVis:
    def test_uvvis_ordem_rotulos_cores_presets_e_figuras_preservam_origens(self, monkeypatch):
        estado: Dict[str, Any] = {}
        botoes: Dict[str, Any] = {}
        _simular_ui_controle_series(monkeypatch, estado, botoes)

        wl = np.linspace(450.0, 700.0, 51)
        catalogo = [
            {
                "nome": "P3HT_10uM",
                "origem": "p3ht_10uM.csv",
                "df": pd.DataFrame({"wl": wl, "abs": np.exp(-0.5 * ((wl - 520.0) / 30.0) ** 2)}),
            },
            {
                "nome": "P3DT_20uM",
                "origem": "p3dt_20uM.csv",
                "df": pd.DataFrame({"wl": wl, "abs": 0.8 * np.exp(-0.5 * ((wl - 550.0) / 35.0) ** 2)}),
            },
        ]
        nomes_can = A_UV.desambiguar_rotulos_uvvis(
            [e["nome"] for e in catalogo],
            [e["origem"] for e in catalogo],
        )

        pal = ("#111111", "#222222", "#333333")
        UI.render_controle_series(nomes_can, _cfg_plot(), A_UV._KEY_SERIES_UV, paleta_padrao=pal, estado=estado)

        # Reordena (coloca P3DT_20uM antes de P3HT_10uM), edita rótulo/cor e salva preset
        k_up = next(k for k in botoes if k.startswith(f"{A_UV._KEY_SERIES_UV}_ser_up_") and botoes[k][1] == (1, -1))
        cb_up, args_up = botoes[k_up]
        cb_up(*args_up)
        estado[f"{A_UV._KEY_SERIES_UV}_series_rotulos"]["P3DT_20uM"] = "P3DT Filme (20 uM)"
        estado[f"{A_UV._KEY_SERIES_UV}_series_cores"]["P3DT_20uM"] = "#AA1122"
        estado[f"{A_UV._KEY_SERIES_UV}_series_cores"]["P3HT_10uM"] = "#11AA22"
        estado[f"{A_UV._KEY_SERIES_UV}_ser_preset_nome_1"] = "Artigo UV"

        UI.render_controle_series(nomes_can, _cfg_plot(), A_UV._KEY_SERIES_UV, paleta_padrao=pal, estado=estado)
        cb_sv, args_sv = botoes[f"{A_UV._KEY_SERIES_UV}_ser_preset_save_1"]
        cb_sv(*args_sv)
        assert "Artigo UV" in estado[f"{A_UV._KEY_SERIES_UV}_presets_series"]

        cfg_ser = UI.render_controle_series(
            nomes_can, _cfg_plot(), A_UV._KEY_SERIES_UV, paleta_padrao=pal, estado=estado
        )
        itens_ord = A_UV.aplicar_config_series_uv(catalogo, nomes_can, [0, 1], cfg_ser)

        assert [it["nome_canonico"] for it in itens_ord] == ["P3DT_20uM", "P3HT_10uM"]
        assert [it["origem"] for it in itens_ord] == ["p3dt_20uM.csv", "p3ht_10uM.csv"]
        assert [it["label"] for it in itens_ord] == ["P3DT Filme (20 uM)", "P3HT_10uM"]
        assert [it["color"] for it in itens_ord] == ["#AA1122", "#11AA22"]
        # Originais não mutados
        assert [e["nome"] for e in catalogo] == ["P3HT_10uM", "P3DT_20uM"]
        assert [e["origem"] for e in catalogo] == ["p3ht_10uM.csv", "p3dt_20uM.csv"]

        espectros_proc = [
            {
                "label": it["label"],
                "color": it["color"],
                "wl": it["esp"]["df"]["wl"].to_numpy(dtype=float),
                "abs_real": it["esp"]["df"]["abs"].to_numpy(dtype=float),
                "abs_plot": it["esp"]["df"]["abs"].to_numpy(dtype=float),
            }
            for it in itens_ord
        ]
        cfg = _cfg_plot()

        fig_abs = A_UV._plotar_espectros_uv(
            espectros_proc,
            cfg,
            ylabel_abs="Absorbância (u.a.)",
            wl_min=450.0,
            wl_max=700.0,
            wl_00=605.0,
            wl_01=555.0,
            marcar_vibronicas=False,
        )
        try:
            ax = fig_abs.axes[0]
            assert [t.get_text() for t in ax.get_legend().get_texts()] == [
                "P3DT Filme (20 uM)",
                "P3HT_10uM",
            ]
            assert [_hex_norm(ln.get_color()) for ln in ax.lines] == ["#AA1122", "#11AA22"]
        finally:
            plt.close(fig_abs)

        series_deriv = []
        for sp in espectros_proc:
            res_d = UV_C.calcular_derivada_espectral(sp["wl"], sp["abs_real"])
            series_deriv.append(
                {"label": sp["label"], "color": sp["color"], "wl": res_d["wl"], "da_dl": res_d["da_dl"]}
            )
        fig_der = UV_C.plotar_derivada_uvvis(series_deriv, cfg, wl_min=450.0, wl_max=700.0)
        try:
            ax_d = fig_der.axes[0]
            assert [t.get_text() for t in ax_d.get_legend().get_texts()] == [
                "P3DT Filme (20 uM)",
                "P3HT_10uM",
            ]
            # lines[0] é axhline(0)
            assert [_hex_norm(ln.get_color()) for ln in ax_d.lines[1:]] == ["#AA1122", "#11AA22"]
        finally:
            plt.close(fig_der)

        assert plt.get_fignums() == []

    def test_uvvis_limpeza_estado_orfao_e_controle_series_preserva_preset(self):
        store: Dict[str, Any] = {
            "uv_sel_specs_aaa111": [0],
            "uv_sel_specs_bbb222": [0, 1],
            "uv_bl_editor_111": "old",
            "uv_lbl_abc": "Legado",
            "uv_cor_abc_pal": "#000000",
            "uv_tauc_sample_lbl": "P3HT",
            "uv_tauc_sample_can": "P3HT_10uM",
            f"{A_UV._KEY_SERIES_UV}_series_ordem": ["P3HT_10uM"],
            f"{A_UV._KEY_SERIES_UV}_series_rotulos": {"P3HT_10uM": "Custom"},
            f"{A_UV._KEY_SERIES_UV}_series_cores": {"P3HT_10uM": "#112233"},
            f"{A_UV._KEY_SERIES_UV}_series_rev": 2,
            f"{A_UV._KEY_SERIES_UV}_ser_lbl_deadbeef_2": "Custom",
            f"{A_UV._KEY_SERIES_UV}_presets_series": {"Meu": {"rotulos": {}, "cores": {}}},
        }
        est = AU.namespace_estado("uv", store=store)

        A_UV._podar_estado_uv(est, sig_cat_ativa="bbb222", podar_cat=True, limpar_series=False, store=store)
        assert "uv_sel_specs_aaa111" not in store
        assert "uv_sel_specs_bbb222" in store
        assert "uv_lbl_abc" not in store and "uv_cor_abc_pal" not in store

        A_UV._podar_estado_uv(est, limpar_series=True, store=store)
        assert "uv_sel_specs_bbb222" not in store
        assert "uv_bl_editor_111" not in store
        assert "uv_tauc_sample_can" not in store
        assert not any(k.startswith(f"{A_UV._KEY_SERIES_UV}_ser") for k in store)
        assert f"{A_UV._KEY_SERIES_UV}_presets_series" in store


class TestControleSeriesIV:
    def test_iv_ordem_rotulos_cores_e_figuras_semilog_linear_histerese_diff(self, monkeypatch):
        estado: Dict[str, Any] = {}
        botoes: Dict[str, Any] = {}
        _simular_ui_controle_series(monkeypatch, estado, botoes)

        arqs = ["P3HT_S1.dat", "P3HT_S2.dat"]
        nomes_can = A_IV._extrair_nomes_canonicos_iv(arqs)
        assert nomes_can == ["P3HT_S1", "P3HT_S2"]
        # Extensões diferentes com mesmo stem devem ser desambiguadas preservando origem
        assert A_IV._extrair_nomes_canonicos_iv(["A.dat", "A.csv"]) == ["A [A.dat]", "A [A.csv]"]

        v = np.linspace(-2.0, 2.0, 21)
        df1 = pd.DataFrame({"Voltage": v, "Current": v * 1e-4, "Sweep_Sign": np.ones_like(v)})
        df2 = pd.DataFrame({"Voltage": v, "Current": v * 2e-4, "Sweep_Sign": np.ones_like(v)})
        ativas = [
            {"nome": arqs[0], "nome_canonico": nomes_can[0], "df": df1},
            {"nome": arqs[1], "nome_canonico": nomes_can[1], "df": df2},
        ]

        pal = ("#000000", "#1F618D", "#E60000")
        UI.render_controle_series(nomes_can, _cfg_plot(), A_IV._KEY_SERIES_IV, paleta_padrao=pal, estado=estado)
        k_up = next(k for k in botoes if k.startswith(f"{A_IV._KEY_SERIES_IV}_ser_up_") and botoes[k][1] == (1, -1))
        cb_up, args_up = botoes[k_up]
        cb_up(*args_up)
        estado[f"{A_IV._KEY_SERIES_IV}_series_rotulos"]["P3HT_S2"] = "Amostra S2 (Recozida)"
        estado[f"{A_IV._KEY_SERIES_IV}_series_cores"]["P3HT_S2"] = "#CC3300"
        estado[f"{A_IV._KEY_SERIES_IV}_series_cores"]["P3HT_S1"] = "#0033CC"

        cfg_ser = UI.render_controle_series(
            nomes_can, _cfg_plot(), A_IV._KEY_SERIES_IV, paleta_padrao=pal, estado=estado
        )
        ativas_ord = A_IV.aplicar_config_series_iv(ativas, cfg_ser)
        assert [a["nome_canonico"] for a in ativas_ord] == ["P3HT_S2", "P3HT_S1"]
        assert [a["nome"] for a in ativas_ord] == ["P3HT_S2.dat", "P3HT_S1.dat"]
        assert [a["label"] for a in ativas_ord] == ["Amostra S2 (Recozida)", "P3HT_S1"]
        assert [a["color"] for a in ativas_ord] == ["#CC3300", "#0033CC"]

        cfg = _cfg_plot()

        # Semilog segue ordem, rótulos e cores customizadas
        fig_log = IV_C.plotar_iv_semilog(
            [
                {
                    "rotulo": a["label"],
                    "voltage": a["df"]["Voltage"].to_numpy(),
                    "current": a["df"]["Current"].to_numpy(),
                    "cor": a["color"],
                }
                for a in ativas_ord
            ],
            cfg,
            xlabel="Tensão, V (V)",
            ylabel="|I| (A)",
            unid_i="A",
        )
        try:
            ax_l = fig_log.axes[0]
            assert [t.get_text() for t in ax_l.get_legend().get_texts()] == [
                "Amostra S2 (Recozida)",
                "P3HT_S1",
            ]
            assert [_hex_norm(ln.get_color()) for ln in ax_l.lines] == ["#CC3300", "#0033CC"]
        finally:
            plt.close(fig_log)

        # Linear com individuais coloridas/rotuladas + retrocompatibilidade sem os novos campos
        mat, validos = A_IV._interpolar_ramo_com_ativos(ativas_ord, v, -2.0, 2.0)
        assert mat is not None and len(validos) == 2
        i_mean = np.mean(mat, axis=0)
        i_std = np.std(mat, axis=0)
        fit = IV_C.ajustar_regime_ohmico(v, i_mean, fator_geom=5.1)
        fig_lin = IV_C.plotar_iv_linear(
            v,
            [
                {
                    "rotulo": "Grupo P3HT",
                    "i_mean": i_mean,
                    "i_std": i_std,
                    "n_amostras": 2,
                    "individuais": mat,
                    "individuais_cores": [it["color"] for it in validos],
                    "individuais_rotulos": [it["label"] for it in validos],
                    "fit": fit,
                    "label_fit": "Ajuste Linear",
                    "cor": ativas_ord[0]["color"],
                    "cor_fit": "#E60000",
                }
            ],
            cfg,
            xlabel="V (V)",
            ylabel="I (µA)",
            mostrar_individuais=True,
            eixos_zero=False,
        )
        try:
            leg_lin = [t.get_text() for t in fig_lin.axes[0].get_legend().get_texts()]
            assert "Amostra S2 (Recozida)" in leg_lin and "P3HT_S1" in leg_lin
        finally:
            plt.close(fig_lin)

        fig_lin_retro = IV_C.plotar_iv_linear(
            v,
            [
                {
                    "rotulo": "Retro",
                    "i_mean": i_mean,
                    "i_std": i_std,
                    "n_amostras": 2,
                    "individuais": mat,
                }
            ],
            cfg,
            xlabel="V (V)",
            ylabel="I (µA)",
            mostrar_individuais=True,
        )
        plt.close(fig_lin_retro)

        # Histerese aceita cor_ida / cor_volta opcionais
        fig_hist = IV_C.plotar_iv_histerese(
            v,
            i_mean + 1e-5,
            i_mean,
            cfg,
            rotulo_base="Amostra S2 (Recozida)",
            xlabel="V (V)",
            ylabel="I (µA)",
            cor_ida="#CC3300",
            cor_volta="#0033CC",
        )
        try:
            ax_h = fig_hist.axes[0]
            # lines[0]=axhline, lines[1]=axvline, lines[2]=Ida, lines[3]=Volta
            assert _hex_norm(ax_h.lines[2].get_color()) == "#CC3300"
            assert _hex_norm(ax_h.lines[3].get_color()) == "#0033CC"
        finally:
            plt.close(fig_hist)

        assert plt.get_fignums() == []

    def test_iv_limpeza_estado_orfao_e_preserva_presets(self):
        store: Dict[str, Any] = {
            "iv_ovr_col_v_old": "ColA",
            "iv_ovr_col_v_new": "ColB",
            "iv_ovr_col_i_old": "ColI",
            "iv_sel_files": ["x.dat"],
            "iv_sel_files_old": ["x.dat"],
            "iv_sel_files_new": ["y.dat"],
            "iv_cor_ida": "#000000",
            "iv_v_range": (-1.0, 1.0),
            "iv_leg": "P3HT",
            "iv_leg_auto": "P3HT",
            f"{A_IV._KEY_SERIES_IV}_series_ordem": ["y"],
            f"{A_IV._KEY_SERIES_IV}_ser_lbl_deadbeef_0": "Y",
            f"{A_IV._KEY_SERIES_IV}_presets_series": {"PresetIV": {"rotulos": {"y": "Y"}, "cores": {}}},
        }
        est = AU.namespace_estado("iv", store=store)
        A_IV._podar_estado_iv(est, assin_cols_ativa="new", assin_arqs_ativa="new", limpar_series=False, store=store)
        assert "iv_ovr_col_v_old" not in store and "iv_ovr_col_v_new" in store
        assert "iv_sel_files_old" not in store and "iv_sel_files_new" in store
        assert "iv_sel_files" not in store and "iv_cor_ida" not in store

        A_IV._podar_estado_iv(est, limpar_series=True, store=store)
        assert "iv_ovr_col_v_new" not in store
        assert "iv_sel_files_new" not in store
        assert "iv_v_range" not in store and "iv_leg" not in store and "iv_leg_auto" not in store
        assert not any(k.startswith(f"{A_IV._KEY_SERIES_IV}_ser") for k in store)
        assert f"{A_IV._KEY_SERIES_IV}_presets_series" in store


class TestControleSeriesIT:
    def test_it_ordem_rotulos_cores_montar_fig_e_plots_core(self, monkeypatch):
        estado: Dict[str, Any] = {}
        botoes: Dict[str, Any] = {}
        _simular_ui_controle_series(monkeypatch, estado, botoes)

        nome_arq = "Sensor_P3HT_Umidade.dat"
        nome_can = A_IT._nome_canonico_arquivo_it(nome_arq)
        assert nome_can == "Sensor_P3HT_Umidade"

        series_it = A_IT.listar_series_ativas_it(
            nome_can,
            exibir_drift_ref=True,
            marcar_pontos_cinetica=True,
        )
        assert series_it == [
            "Sensor_P3HT_Umidade",
            A_IT._SERIE_IT_BRUTO,
            A_IT._SERIE_IT_DERIVA,
            A_IT._SERIE_IT_T90,
            A_IT._SERIE_IT_TREC90,
        ]

        pal = ("#000000", "#1F618D", "#E60000", "#1E8449", "#8E44AD")
        UI.render_controle_series(series_it, _cfg_plot(), A_IT._KEY_SERIES_IT, paleta_padrao=pal, estado=estado)
        # Sobe "Sinal Bruto (Com Drift)" acima da curva principal e personaliza rótulos/cores
        k_up = next(k for k in botoes if k.startswith(f"{A_IT._KEY_SERIES_IT}_ser_up_") and botoes[k][1] == (1, -1))
        cb_up, args_up = botoes[k_up]
        cb_up(*args_up)
        estado[f"{A_IT._KEY_SERIES_IT}_series_rotulos"][nome_can] = "P3HT Corrigido"
        estado[f"{A_IT._KEY_SERIES_IT}_series_cores"][nome_can] = "#2244AA"
        estado[f"{A_IT._KEY_SERIES_IT}_series_rotulos"][A_IT._SERIE_IT_BRUTO] = "Bruto Sem Correção"
        estado[f"{A_IT._KEY_SERIES_IT}_series_cores"][A_IT._SERIE_IT_BRUTO] = "#777777"

        cfg_ser = UI.render_controle_series(
            series_it, _cfg_plot(), A_IT._KEY_SERIES_IT, paleta_padrao=pal, estado=estado
        )
        t_b = np.linspace(0.0, 10.0, 40)
        y_b = 10.0 + 0.5 * np.sin(t_b)
        i_orig = y_b * 1e-6 + 0.1e-6 * t_b
        base = 10.0e-6 + 0.1e-6 * t_b
        cfg = _cfg_plot()

        fig = A_IT._montar_fig_bloco_it(
            titulo_base="Ciclos",
            legenda_it="P3HT Corrigido",
            lbl_x_it="Tempo (min)",
            lbl_y_it="Corrente (µA)",
            t_plot_b=t_b,
            y_it_b=y_b,
            i_amp_orig_b=i_orig,
            curva_base_b=base,
            mostrar_base_no_grafico=True,
            converter_si_fn=lambda arr: (arr * 1e6, "Corrente (µA)"),
            janelas_exibir=[(2.0, 3.0)],
            pontos_t90_plot=[(2.5, 10.3)],
            pontos_trec_plot=[(3.8, 10.0)],
            t_ini_plot=0.0,
            t_max_corte=10.0,
            cor_curva_it="#2244AA",
            cor_faixa_it="#8CA2FF",
            rotulo_purga="N2",
            marcar_pontos_cinetica=True,
            cfg_plot=cfg,
            nome_canonico_it=nome_can,
            series_cfg=cfg_ser,
        )
        try:
            ax = fig.axes[0]
            assert [t.get_text() for t in ax.get_legend().get_texts()] == [
                "Bruto Sem Correção",
                "P3HT Corrigido",
                A_IT._SERIE_IT_DERIVA,
                A_IT._SERIE_IT_T90,
                A_IT._SERIE_IT_TREC90,
            ]
            assert _hex_norm(ax.lines[0].get_color()) == "#777777"
            assert _hex_norm(ax.lines[1].get_color()) == "#2244AA"
        finally:
            plt.close(fig)

        # Retrocompatibilidade com series_cfg=None
        fig_retro = A_IT._montar_fig_bloco_it(
            titulo_base="Retro",
            legenda_it="P3HT",
            lbl_x_it="Tempo (min)",
            lbl_y_it="Corrente (µA)",
            t_plot_b=t_b,
            y_it_b=y_b,
            i_amp_orig_b=i_orig,
            curva_base_b=None,
            mostrar_base_no_grafico=False,
            converter_si_fn=lambda arr: (arr * 1e6, "Corrente (µA)"),
            janelas_exibir=[],
            pontos_t90_plot=[],
            pontos_trec_plot=[],
            t_ini_plot=0.0,
            t_max_corte=10.0,
            cor_curva_it="#000000",
            cor_faixa_it="#8CA2FF",
            rotulo_purga="",
            marcar_pontos_cinetica=False,
            cfg_plot=cfg,
        )
        plt.close(fig_retro)

        # Novos kwargs opcionais de cor/rótulo em core/it_core.py
        t_s = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
        v_s = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        i_s = np.array([1.0e-5, 1.02e-5, 1.04e-5, 1.06e-5, 1.08e-5])

        fig_v = IT_C.plotar_tensao_it(t_s, v_s, cfg, xlabel="Tempo (s)", cor="#2244AA", rotulo="P3HT — V(t)")
        try:
            assert _hex_norm(fig_v.axes[0].lines[0].get_color()) == "#2244AA"
            assert [t.get_text() for t in fig_v.axes[0].get_legend().get_texts()] == ["P3HT — V(t)"]
        finally:
            plt.close(fig_v)

        res_est = IT_C.analisar_estabilidade_it(t_s, i_s, v_s)
        fig_e = IT_C.plotar_estabilidade_it(
            res_est, cfg, xlabel="Tempo (s)", cor_patamar="#2244AA", rotulo_patamar="P3HT — I/I0"
        )
        try:
            assert _hex_norm(fig_e.axes[0].lines[1].get_color()) == "#2244AA"
            assert [t.get_text() for t in fig_e.axes[0].get_legend().get_texts()] == ["P3HT — I/I0"]
        finally:
            plt.close(fig_e)

        res_din = IT_C.analisar_dinamica_temporal_it(t_s, i_s)
        fig_d = IT_C.plotar_dinamica_it(
            res_din, cfg, xlabel="Tempo (s)", cor_corrente="#2244AA", rotulo_corrente="P3HT — I(t)"
        )
        try:
            assert _hex_norm(fig_d.axes[0].lines[0].get_color()) == "#2244AA"
            assert [t.get_text() for t in fig_d.axes[0].get_legend().get_texts()] == ["P3HT — I(t)"]
        finally:
            plt.close(fig_d)

        assert plt.get_fignums() == []

    def test_it_limpeza_estado_preserva_presets(self):
        store: Dict[str, Any] = {
            "it_leg": "Legado",
            "it_cor_c": "#000000",
            "it_slider_corte": (0.0, 5.0),
            "it_cov_sel_todos": ["CoV t90 (%)"],
            "it_cov_sel_sem_1o": ["CoV t90 (%)"],
            f"{A_IT._KEY_SERIES_IT}_series_ordem": ["Sensor"],
            f"{A_IT._KEY_SERIES_IT}_ser_lbl_deadbeef_0": "Sensor",
            f"{A_IT._KEY_SERIES_IT}_presets_series": {"PresetIT": {"rotulos": {"Sensor": "S1"}, "cores": {}}},
        }
        A_IT._podar_estado_it(None, limpar_series=False, store=store)
        assert "it_leg" not in store and "it_cor_c" not in store
        assert "it_slider_corte" in store

        A_IT._podar_estado_it(None, limpar_series=True, store=store)
        assert "it_slider_corte" not in store
        assert "it_cov_sel_todos" not in store and "it_cov_sel_sem_1o" not in store
        assert not any(k.startswith(f"{A_IT._KEY_SERIES_IT}_ser") for k in store)
        assert f"{A_IT._KEY_SERIES_IT}_presets_series" in store


class TestRenderCorpoVazioLimpeza:
    def test_render_corpo_vazio_limpa_controle_series_nos_3_addons(self, monkeypatch):
        class _DummyCol:
            def __getattr__(self, name):
                def _fn(*a, **kw):
                    if name == "text_input":
                        return kw.get("value", a[1] if len(a) > 1 else "")
                    if name in ("selectbox", "radio"):
                        opts = kw.get("options", a[1] if len(a) > 1 else [])
                        idx = kw.get("index", 0)
                        return opts[idx] if opts else None
                    if name == "number_input":
                        return kw.get("value", a[3] if len(a) > 3 else 0.0)
                    if name in ("checkbox", "color_picker"):
                        return kw.get("value", False if name == "checkbox" else "#000000")
                    return None
                return _fn

        def _fake_columns(spec):
            n = spec if isinstance(spec, int) else len(spec)
            return tuple(_DummyCol() for _ in range(n))

        for mod, pref, extra_chaves in (
            (A_UV, A_UV._KEY_SERIES_UV, {"uv_sel_specs_old": [0], "uv_tauc_sample_can": "A"}),
            (A_IV, A_IV._KEY_SERIES_IV, {"iv_sel_files_old": ["a.dat"], "iv_v_range": (-1.0, 1.0)}),
            (A_IT, A_IT._KEY_SERIES_IT, {"it_slider_corte": (0.0, 10.0), "it_cov_sel_todos": ["X"]}),
        ):
            store: Dict[str, Any] = {
                f"{pref}_series_ordem": ["A"],
                f"{pref}_series_rotulos": {"A": "A Custom"},
                f"{pref}_series_cores": {"A": "#123456"},
                f"{pref}_ser_lbl_deadbeef_0": "A Custom",
                f"{pref}_presets_series": {"Salvo": {"rotulos": {"A": "A Custom"}, "cores": {}}},
            }
            store.update(extra_chaves)
            monkeypatch.setattr(mod.st, "session_state", store)
            monkeypatch.setattr(mod.st, "expander", lambda *a, **kw: nullcontext())
            monkeypatch.setattr(mod.st, "caption", lambda *a, **kw: None)
            monkeypatch.setattr(mod.st, "markdown", lambda *a, **kw: None)
            monkeypatch.setattr(mod.st, "columns", _fake_columns)
            monkeypatch.setattr(mod, "cabecalho_secao", lambda *a, **kw: None)
            monkeypatch.setattr(mod, "msg_sem_dados", lambda *a, **kw: None)
            monkeypatch.setattr(
                mod,
                "painel_entrada",
                lambda *a, **kw: SimpleNamespace(vazia=True, arquivos=[], slot_diag=None, opcoes=None),
            )
            if hasattr(mod, "seletor_preset_ui"):
                monkeypatch.setattr(mod, "seletor_preset_ui", lambda cfg, *a, **kw: cfg)

            coletor = SimpleNamespace(adicionar=lambda *a, **kw: None)
            mod._render_corpo(_cfg_plot(), coletor)

            assert not any(k.startswith(f"{pref}_ser") for k in store)
            for k_ex in extra_chaves:
                assert k_ex not in store
            assert f"{pref}_presets_series" in store


class TestInvariantesASTEIsolamento:
    def test_camada1_e_batch_specs_sem_st_e_sem_rerun_ou_sidebar(self):
        prefixos = {A_UV._KEY_SERIES_UV, A_IV._KEY_SERIES_IV, A_IT._KEY_SERIES_IT}
        assert len(prefixos) == 3
        assert prefixos.isdisjoint({"eis_sol", "imp_sol", "eisq_series", "zview"})

        pares_puros = [
            (A_UV, ("aplicar_config_series_uv", "desambiguar_rotulos_uvvis", "_plotar_espectros_uv", "_plotar_tauc_uvvis")),
            (A_IV, ("_extrair_nomes_canonicos_iv", "aplicar_config_series_iv", "_interpolar_ramo_com_ativos", "_meta_registro_iv")),
            (A_IT, ("_nome_canonico_arquivo_it", "listar_series_ativas_it", "_montar_fig_bloco_it")),
            (IV_C, ("plotar_iv_linear", "plotar_iv_histerese", "plotar_iv_semilog", "plotar_iv_diferencial", "plotar_iv_residuo_linear")),
            (IT_C, ("plotar_tensao_it", "plotar_estabilidade_it", "plotar_dinamica_it")),
        ]
        for mod, nomes_fn in pares_puros:
            for nome_fn in nomes_fn:
                fn = getattr(mod, nome_fn)
                tree = ast.parse(inspect.getsource(fn))
                hits = [
                    n.attr
                    for n in ast.walk(tree)
                    if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
                ]
                assert hits == [], f"{mod.__name__}.{nome_fn} referenciou st.*: {hits}"

        for mod_nome in ("addons.addon_uvvis", "addons.addon_iv_dc", "addons.addon_it_transiente"):
            mod = importlib.import_module(mod_nome)
            spec = mod.get_batch_spec()
            fns = [
                mod.get_batch_spec,
                spec.parsear,
                spec.calcular,
                spec.gerar_saida,
                spec.gerar_figura_grupo,
                spec.preparar_subs_exibicao,
                spec.exportar_zip_extra,
            ]
            for fn in [f for f in fns if callable(f)]:
                tree = ast.parse(inspect.getsource(fn))
                hits = [
                    n.attr
                    for n in ast.walk(tree)
                    if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
                ]
                assert hits == [], f"{mod_nome}.{fn.__name__} referenciou st.*: {hits}"

            src_mod = Path(mod.__file__).read_text(encoding="utf-8")
            tree_mod = ast.parse(src_mod)
            reruns_ou_sidebars = [
                n.attr
                for n in ast.walk(tree_mod)
                if isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name)
                and n.value.id == "st"
                and n.attr in ("rerun", "sidebar")
            ]
            assert reruns_ou_sidebars == [], f"{mod_nome} usou st.{reruns_ou_sidebars}"
