# -*- coding: utf-8 -*-
"""
tests/test_it_fotoresposta_modos.py
Testes unitários e de contrato para a v2.0 de `core/it_core.py` e `addons/addon_it_transiente.py`:
  - Análise pura de fotoresposta ON/OFF (ΔI, ganho %, razão I_ON/I_OFF, retenção, decaimento, CoV ΔI, deriva)
  - Casos de borda (sem faixas ON/OFF, sinal constante/escuro, 1 ciclo vs. múltiplos ciclos, entradas inválidas)
  - Tabela comparativa multi-amostra e plotagem multi-curva com `render_controle_series` (`_KEY_SERIES_IT_FOTO`)
  - Alternância entre Modo 1 (Sensores) e Modo 2 (Fotoresposta / Luz AM 1,5G) sem colisão de estado e preservando presets
  - Invariantes AST: zero `st.*` na Camada 1 / `get_batch_spec()`, zero `st.rerun` / `st.sidebar`, `painel_entrada` único (`tipos=None`)
"""

from __future__ import annotations

import ast
import importlib
import inspect
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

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

from addons import addon_it_transiente as A_IT  # noqa: E402
from core import addon_utils as AU  # noqa: E402
from core import it_core as IT_C  # noqa: E402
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


def _sinal_foto_ciclos(
    t_min: np.ndarray,
    janelas: List[Tuple[float, float]],
    deltas_ua: List[float],
    *,
    i_off_ua: float = 1.0,
) -> np.ndarray:
    """Gera corrente SI (A) com linha de base `i_off_ua` e degraus `deltas_ua` em cada pulso."""
    i_ua = np.full_like(t_min, float(i_off_ua), dtype=float)
    for (ini, fim), delta in zip(janelas, deltas_ua):
        mask = (t_min >= ini) & (t_min <= fim)
        i_ua[mask] = i_off_ua + delta
    return i_ua * 1e-6


class TestFotorespostaPuraIT:
    def test_multi_ciclo_ganho_razao_retencao_decaimento_e_deriva(self):
        t_min = np.linspace(0.0, 7.0, 141)  # passo 0.05 min
        janelas = [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]
        i_si = _sinal_foto_ciclos(t_min, janelas, [10.0, 9.0, 8.0], i_off_ua=1.0)

        res = IT_C.analisar_fotoresposta_it(t_min, i_si, janelas, fator_plot_para_seg=60.0)
        assert res["n_ciclos"] == 3
        assert res["tem_fotoresposta"] is True
        assert res["observacao"] == "OK"
        assert res["i_escuro_medio_a"] == pytest.approx(1.0e-6, rel=1e-9)
        assert res["i_luz_medio_a"] == pytest.approx(10.0e-6, rel=1e-9)
        assert res["delta_i_medio_a"] == pytest.approx(9.0e-6, rel=1e-9)
        assert res["ganho_medio_pct"] == pytest.approx(900.0, rel=1e-9)
        assert res["razao_on_off_media"] == pytest.approx(10.0, rel=1e-9)
        # Retenção 8/10 = 80%, Decaimento = 20%
        assert res["retencao_final_pct"] == pytest.approx(80.0, rel=1e-9)
        assert res["decaimento_total_pct"] == pytest.approx(20.0, rel=1e-9)
        assert res["cov_delta_i_pct"] == pytest.approx((1.0 / 9.0) * 100.0, rel=1e-9)
        assert res["taxa_deriva_pct_min"] == pytest.approx(0.0, abs=1e-9)
        assert [c["retencao_vs_c1_pct"] for c in res["ciclos"]] == pytest.approx([100.0, 90.0, 80.0], rel=1e-9)

    def test_casos_borda_sem_faixas_constante_um_ciclo_e_erros(self):
        t_min = np.linspace(0.0, 5.0, 51)

        # 1) Sem faixas ON/OFF -> estabilidade contínua
        i_cont = (2.0 + 0.05 * t_min) * 1e-6
        res_sem = IT_C.analisar_fotoresposta_it(t_min, i_cont, janelas_luz=())
        assert res_sem["n_ciclos"] == 0
        assert res_sem["tem_fotoresposta"] is False
        assert np.isnan(res_sem["delta_i_medio_a"])
        assert np.isnan(res_sem["retencao_final_pct"])
        assert res_sem["taxa_deriva_pct_min"] > 0.0
        assert "Sem faixas ON/OFF" in res_sem["observacao"]

        # 2) Sinal constante (escuro) com janelas ON/OFF
        i_const = np.full_like(t_min, 1.5e-6)
        res_const = IT_C.analisar_fotoresposta_it(t_min, i_const, [(1.0, 2.0), (3.0, 4.0)])
        assert res_const["n_ciclos"] == 2
        assert res_const["tem_fotoresposta"] is False
        assert res_const["delta_i_medio_a"] == pytest.approx(0.0, abs=1e-18)
        assert res_const["razao_on_off_media"] == pytest.approx(1.0, rel=1e-9)
        assert np.isnan(res_const["retencao_final_pct"])
        assert np.isnan(res_const["decaimento_total_pct"])

        # 3) Apenas 1 ciclo ON/OFF
        i_1c = _sinal_foto_ciclos(t_min, [(1.0, 2.0)], [6.0], i_off_ua=2.0)
        res_1c = IT_C.analisar_fotoresposta_it(t_min, i_1c, [(1.0, 2.0)])
        assert res_1c["n_ciclos"] == 1
        assert res_1c["tem_fotoresposta"] is True
        assert res_1c["delta_i_medio_a"] == pytest.approx(6.0e-6, rel=1e-9)
        assert res_1c["razao_on_off_media"] == pytest.approx(4.0, rel=1e-9)
        assert np.isnan(res_1c["retencao_final_pct"])
        assert np.isnan(res_1c["cov_delta_i_pct"])

        # 4) Entradas inválidas
        with pytest.raises(ValueError):
            IT_C.analisar_fotoresposta_it([0.0], [1e-6])
        with pytest.raises(ValueError):
            IT_C.analisar_fotoresposta_it([0.0, 1.0], [1e-6])

    def test_auditoria_ioff_zero_ruido_escuro_pulso_t0_janelas_sobrepostas_e_fechamento(self):
        t_min = np.linspace(0.0, 6.0, 121)

        # 1) I_OFF = 0 e I_OFF = 1e-17 A (abaixo do piso físico 1 pA): sem explosão 10^12-10^15
        i_zero = _sinal_foto_ciclos(t_min, [(1.0, 2.0), (3.0, 4.0)], [10.0, 9.0], i_off_ua=0.0)
        r_zero = IT_C.analisar_fotoresposta_it(t_min, i_zero, [(1.0, 2.0), (3.0, 4.0)])
        assert r_zero["tem_fotoresposta"] is True
        assert r_zero["delta_i_medio_a"] == pytest.approx(9.5e-6, rel=1e-9)
        assert np.isnan(r_zero["ganho_medio_pct"])
        assert np.isnan(r_zero["razao_on_off_media"])
        assert np.isnan(r_zero["variacao_acumulada_final_pct"])
        assert r_zero["retencao_final_pct"] == pytest.approx(90.0, rel=1e-9)

        i_res = np.where((t_min >= 1.0) & (t_min <= 2.0), 1e-5, 1e-17)
        r_res = IT_C.analisar_fotoresposta_it(t_min, i_res, [(1.0, 2.0)])
        assert np.isnan(r_res["ganho_medio_pct"])
        assert np.isnan(r_res["razao_on_off_media"])
        y_rel, _ = IT_C.converter_corrente_foto_para_eixo_y(
            i_zero, modo_y="Resposta Relativa ΔI/I₀ (%)", i_escuro_ref_a=0.0
        )
        assert np.all(np.isnan(y_rel))

        # Curva com I_OFF=0 junto de curva com I_OFF válido: normalizada não achata nem explode
        i_ok = _sinal_foto_ciclos(t_min, [(1.0, 2.0), (3.0, 4.0)], [5.0, 5.0], i_off_ua=2.0)
        series_mix, _, _ = IT_C.montar_tabela_comparativa_fotoresposta(
            [
                {"nome": "zero.dat", "nome_canonico": "Zero", "t_plot": t_min, "i_si": i_zero},
                {"nome": "ok.dat", "nome_canonico": "OK", "t_plot": t_min, "i_si": i_ok},
            ],
            [(1.0, 2.0), (3.0, 4.0)],
        )
        fig_mix = IT_C.plotar_comparacao_fotoresposta_it(
            series_mix, _cfg_plot(), modo_y="Resposta Relativa ΔI/I₀ (%)"
        )
        try:
            _, y_sup = fig_mix.axes[0].get_ylim()
            assert y_sup < 500.0
        finally:
            plt.close(fig_mix)

        # Todas as curvas com I0 ~ 0 em modo relativo: falha explícita sem vazar figura
        with pytest.raises(ValueError):
            IT_C.plotar_comparacao_fotoresposta_it(
                series_mix[:1], _cfg_plot(), modo_y="Corrente Normalizada (I/I₀)"
            )
        with pytest.raises(ValueError):
            IT_C.plotar_comparacao_fotoresposta_it(
                series_mix, _cfg_plot(), modo_y="ModoInvalido"
            )
        assert plt.get_fignums() == []

        # 2) Ruído gaussiano em linha de base escura não gera falso positivo
        rng = np.random.default_rng(42)
        i_ruido = (1.0 + rng.normal(0.0, 0.01, size=len(t_min))) * 1e-6
        r_ruido = IT_C.analisar_fotoresposta_it(t_min, i_ruido, [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)])
        assert r_ruido["tem_fotoresposta"] is False
        assert np.isnan(r_ruido["retencao_final_pct"])
        assert np.isnan(r_ruido["decaimento_total_pct"])

        # 3) Pulso iniciando em t=0 usa trecho OFF subsequente (não ON em t=0)
        i_t0 = _sinal_foto_ciclos(t_min, [(0.0, 1.0), (2.0, 3.0)], [9.0, 8.1], i_off_ua=1.0)
        r_t0 = IT_C.analisar_fotoresposta_it(t_min, i_t0, [(0.0, 1.0), (2.0, 3.0)])
        assert r_t0["tem_fotoresposta"] is True
        assert r_t0["ciclos"][0]["delta_i_a"] == pytest.approx(9.0e-6, rel=1e-9)
        assert r_t0["retencao_final_pct"] == pytest.approx(90.0, rel=1e-9)

        # 4) Janelas sobrepostas são mescladas com aviso
        r_ov = IT_C.analisar_fotoresposta_it(t_min, i_ok, [(1.0, 2.0), (1.5, 3.0)])
        assert r_ov["janelas_sobrepostas_mescladas"] is True
        assert r_ov["n_ciclos"] == 1
        assert len(r_ov["avisos"]) >= 1


class TestComparacaoMultiCurvaFotoresposta:
    def test_tabela_comparativa_e_plotagem_com_controle_series(self, monkeypatch):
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

        t_min = np.linspace(0.0, 6.0, 121)
        janelas = [(1.0, 2.0), (3.0, 4.0)]
        ativas = [
            {
                "nome": "Escuro_Ref.dat",
                "nome_canonico": "Escuro_Ref",
                "t_plot": t_min,
                "i_si": np.full_like(t_min, 1.0e-6),
            },
            {
                "nome": "Filme_A_AM15G.dat",
                "nome_canonico": "Filme_A_AM15G",
                "t_plot": t_min,
                "i_si": _sinal_foto_ciclos(t_min, janelas, [5.0, 4.5], i_off_ua=1.0),
            },
            {
                "nome": "Filme_B_AM15G.dat",
                "nome_canonico": "Filme_B_AM15G",
                "t_plot": t_min,
                "i_si": _sinal_foto_ciclos(t_min, janelas, [12.0, 11.4], i_off_ua=1.0),
            },
        ]
        nomes_can = A_IT._extrair_nomes_canonicos_it([a["nome"] for a in ativas])
        assert nomes_can == ["Escuro_Ref", "Filme_A_AM15G", "Filme_B_AM15G"]
        assert A_IT._extrair_nomes_canonicos_it(["A.dat", "A.csv"]) == ["A [A.dat]", "A [A.csv]"]

        pal = ("#111111", "#2266AA", "#DD4400")
        UI.render_controle_series(nomes_can, _cfg_plot(), A_IT._KEY_SERIES_IT_FOTO, paleta_padrao=pal, estado=estado)
        k_up = next(k for k in botoes if k.startswith(f"{A_IT._KEY_SERIES_IT_FOTO}_ser_up_") and botoes[k][1] == (2, -1))
        cb, args = botoes[k_up]
        cb(*args)
        estado[f"{A_IT._KEY_SERIES_IT_FOTO}_series_rotulos"]["Filme_B_AM15G"] = "Filme B (AM 1,5G)"
        estado[f"{A_IT._KEY_SERIES_IT_FOTO}_series_cores"]["Filme_B_AM15G"] = "#009944"

        cfg_ser = UI.render_controle_series(
            nomes_can, _cfg_plot(), A_IT._KEY_SERIES_IT_FOTO, paleta_padrao=pal, estado=estado
        )
        ativas_ord = A_IT.aplicar_config_series_it(ativas, cfg_ser)
        assert [a["nome_canonico"] for a in ativas_ord] == ["Escuro_Ref", "Filme_B_AM15G", "Filme_A_AM15G"]
        # Originais não mutados
        assert "label" not in ativas[0]

        series_foto, df_res, df_cic = IT_C.montar_tabela_comparativa_fotoresposta(ativas_ord, janelas)
        assert len(series_foto) == 3
        assert len(df_res) == 3
        assert len(df_cic) == 6
        assert df_res.loc[1, "Série"] == "Filme B (AM 1,5G)"
        assert df_res.loc[1, "Retenção N/1 (%)"] == pytest.approx(95.0, rel=1e-6)

        cfg = _cfg_plot()
        for modo_y, com_faixas in (
            ("Corrente Absoluta (µA)", True),
            ("Resposta Relativa ΔI/I₀ (%)", False),
            ("Corrente Normalizada (I/I₀)", True),
        ):
            fig = IT_C.plotar_comparacao_fotoresposta_it(
                series_foto,
                cfg,
                modo_y=modo_y,
                janelas_luz=janelas if com_faixas else (),
            )
            try:
                ax = fig.axes[0]
                assert [t.get_text() for t in ax.get_legend().get_texts()] == [
                    "Escuro_Ref",
                    "Filme B (AM 1,5G)",
                    "Filme_A_AM15G",
                ]
                assert _hex_norm(ax.lines[1].get_color()) == "#009944"
            finally:
                plt.close(fig)

        assert plt.get_fignums() == []


class TestModosAlternanciaEContratosIT:
    def test_alternancia_modos_isola_chaves_e_preserva_presets(self):
        assert A_IT._KEY_SERIES_IT != A_IT._KEY_SERIES_IT_FOTO
        assert {A_IT._KEY_SERIES_IT, A_IT._KEY_SERIES_IT_FOTO}.isdisjoint(
            {"uvvis", "ivdc", "eis_sol", "imp_sol", "eisq_series", "zview"}
        )

        store: Dict[str, Any] = {
            "it_modo_trabalho": A_IT._MODO_FOTORESPOSTA_IT,
            "it_slider_corte": (0.0, 17.0),
            "it_cov_sel_todos": ["CoV t90 (%)"],
            "it_cov_sel_sem_1o": ["CoV t90 (%)"],
            "it_slider_corte_fotoresposta": (0.0, 6.0),
            "it_foto_sel_files_abc": ["a.dat"],
            "it_cache_zip": ("sig", b"PK...", "out.zip"),
            f"{A_IT._KEY_SERIES_IT}_series_ordem": ["SensorGas"],
            f"{A_IT._KEY_SERIES_IT}_ser_lbl_1_0": "SensorGas",
            f"{A_IT._KEY_SERIES_IT}_presets_series": {"PresetGas": {"rotulos": {"SensorGas": "VOC"}, "cores": {}}},
            f"{A_IT._KEY_SERIES_IT_FOTO}_series_ordem": ["FotoA"],
            f"{A_IT._KEY_SERIES_IT_FOTO}_ser_lbl_1_0": "FotoA",
            f"{A_IT._KEY_SERIES_IT_FOTO}_presets_series": {"PresetFoto": {"rotulos": {"FotoA": "AM15G"}, "cores": {}}},
        }
        est = AU.namespace_estado("it", store=store)

        # Troca para Modo 2 (Fotoresposta): poda chaves transitórias do Modo 1 e cache zip, preserva presets e séries
        A_IT._ao_trocar_modo_it(est, store=store)
        assert "it_slider_corte" not in store
        assert "it_cov_sel_todos" not in store and "it_cov_sel_sem_1o" not in store
        assert "it_cache_zip" not in store
        assert "it_slider_corte_fotoresposta" in store
        assert f"{A_IT._KEY_SERIES_IT}_presets_series" in store
        assert f"{A_IT._KEY_SERIES_IT_FOTO}_presets_series" in store

        # Esvaziamento no Modo 2 limpa apenas prefixo `itfoto`, mantendo `ittrans` e ambos presets intactos
        A_IT._podar_estado_it(est, modo_ativo=A_IT._MODO_FOTORESPOSTA_IT, limpar_series=True, store=store)
        assert not any(k.startswith(f"{A_IT._KEY_SERIES_IT_FOTO}_ser") for k in store)
        assert f"{A_IT._KEY_SERIES_IT}_series_ordem" in store
        assert f"{A_IT._KEY_SERIES_IT_FOTO}_presets_series" in store
        assert f"{A_IT._KEY_SERIES_IT}_presets_series" in store

        # Volta para Modo 1 (Sensores) e esvazia Modo 1
        store["it_modo_trabalho"] = A_IT._MODO_SENSORES_IT
        store["it_foto_sel_files_def"] = ["b.dat"]
        A_IT._ao_trocar_modo_it(est, store=store)
        assert "it_foto_sel_files_def" not in store
        A_IT._podar_estado_it(est, modo_ativo=A_IT._MODO_SENSORES_IT, limpar_series=True, store=store)
        assert not any(k.startswith(f"{A_IT._KEY_SERIES_IT}_ser") for k in store)
        assert f"{A_IT._KEY_SERIES_IT}_presets_series" in store
        assert f"{A_IT._KEY_SERIES_IT_FOTO}_presets_series" in store

    def test_render_corpo_modo_fotoresposta_integrado_coletor_e_fechamento_figuras(self, monkeypatch):
        t_min = np.linspace(0.0, 6.0, 61)
        janelas = [(1.0, 2.0), (3.0, 4.0)]
        i_a = _sinal_foto_ciclos(t_min, janelas, [8.0, 7.2], i_off_ua=1.0)
        i_b = _sinal_foto_ciclos(t_min, janelas, [14.0, 12.6], i_off_ua=1.0)

        def _keithley_bytes(i_si: np.ndarray) -> bytes:
            linhas = ["Time (s)\tCurrent (A)"] + [f"{ti * 60.0:.2f}\t{ii:.6e}" for ti, ii in zip(t_min, i_si)]
            return "\n".join(linhas).encode("utf-8")

        store: Dict[str, Any] = {
            "it_modo_trabalho": A_IT._MODO_FOTORESPOSTA_IT,
            "it_foto_str_jan": "1-2, 3-4",
            f"{A_IT._KEY_SERIES_IT_FOTO}_presets_series": {"PresetLuz": {"rotulos": {}, "cores": {}}},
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
                    elif name == "slider":
                        val = kw.get("value", (0.0, 6.0))
                    elif name in ("checkbox", "color_picker"):
                        val = kw.get("value", False if name == "checkbox" else "#FFE082")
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
        registros: List[Any] = []

        monkeypatch.setattr(A_IT.st, "session_state", store)
        monkeypatch.setattr(UI.st, "session_state", store)
        monkeypatch.setattr(A_IT.st, "expander", lambda *a, **kw: nullcontext())
        monkeypatch.setattr(UI.st, "expander", lambda *a, **kw: nullcontext())
        monkeypatch.setattr(A_IT.st, "columns", _fake_columns)
        monkeypatch.setattr(UI.st, "columns", _fake_columns)
        monkeypatch.setattr(A_IT.st, "radio", _DummyWidget().radio)
        monkeypatch.setattr(A_IT.st, "slider", _DummyWidget().slider)
        monkeypatch.setattr(A_IT.st, "caption", lambda *a, **kw: None)
        monkeypatch.setattr(UI.st, "caption", lambda *a, **kw: None)
        monkeypatch.setattr(A_IT.st, "markdown", lambda *a, **kw: None)
        monkeypatch.setattr(A_IT.st, "dataframe", lambda *a, **kw: None)
        monkeypatch.setattr(A_IT.st, "metric", lambda *a, **kw: None)
        monkeypatch.setattr(A_IT.st, "info", lambda *a, **kw: None)
        monkeypatch.setattr(A_IT.st, "divider", lambda *a, **kw: None)
        monkeypatch.setattr(A_IT.st, "button", lambda *a, **kw: False)
        monkeypatch.setattr(UI.st, "button", lambda *a, **kw: False)
        monkeypatch.setattr(A_IT.st, "pyplot", lambda fig, **kw: figs_plotadas.append(fig))
        monkeypatch.setattr(A_IT, "cabecalho_secao", lambda *a, **kw: None)
        monkeypatch.setattr(A_IT, "linha_metricas", lambda *a, **kw: None)
        monkeypatch.setattr(A_IT, "botao_download_figura", lambda *a, **kw: None)
        monkeypatch.setattr(A_IT, "botao_download_csv", lambda *a, **kw: None)
        zip_capturado: Dict[str, Any] = {}

        def _cap_zip(estado_arg, cfg_arg, construtor_fn, **kw):
            zip_capturado["assinatura"] = kw.get("assinatura")
            zip_capturado["bytes"] = construtor_fn()

        monkeypatch.setattr(A_IT, "render_botao_exportacao_zip", _cap_zip)
        monkeypatch.setattr(A_IT, "seletor_preset_ui", lambda cfg, *a, **kw: cfg)

        arqs_fake = [
            SimpleNamespace(name="OPV_Foto_A.dat", getvalue=lambda b=_keithley_bytes(i_a): b),
            SimpleNamespace(name="OPV_Foto_B.dat", getvalue=lambda b=_keithley_bytes(i_b): b),
        ]
        monkeypatch.setattr(
            A_IT,
            "painel_entrada",
            lambda *a, **kw: SimpleNamespace(vazia=False, arquivos=arqs_fake, slot_diag=None, opcoes=None),
        )

        coletor = SimpleNamespace(adicionar=lambda amostra, met, **kw: registros.append((amostra, met, kw)))
        A_IT._render_corpo(_cfg_plot(), coletor)

        assert len(figs_plotadas) == 1
        assert [r[0] for r in registros] == ["OPV_Foto_A", "OPV_Foto_B"]
        for _, met, kw in registros:
            assert "foto_delta_i" in met and "foto_razao_on_off" in met
            # Sem mistura com métricas exclusivas de gás do Modo 1
            assert not any(k in met for k in ("t90", "t_rec90", "recuperacao", "sensibilidade"))
            assert kw["meta"]["modo"] == A_IT._MODO_FOTORESPOSTA_IT
        assert zip_capturado["bytes"][:2] == b"PK"
        assert f"{A_IT._KEY_SERIES_IT_FOTO}_presets_series" in store
        assert plt.get_fignums() == []

        # Troca de unidade de tempo no Eixo X (Minutos -> Segundos) reseta slider de (0..5.9 min) para (0..354 s)
        store["it_foto_t_out"] = "Segundos (s)"
        A_IT._render_corpo(_cfg_plot(), coletor)
        sl_apos = store["it_slider_corte_fotoresposta"]
        assert sl_apos[1] == pytest.approx(354.0, rel=1e-6)
        assert plt.get_fignums() == []

    def test_invariantes_ast_camada1_batch_spec_sem_rerun_sidebar_e_painel_unico(self):
        # 1. Novas funções em core/it_core.py sem st.*
        for fn_nome in (
            "converter_corrente_foto_para_eixo_y",
            "_normalizar_janelas_luz_it",
            "_estimar_ruido_linha_base_a",
            "analisar_fotoresposta_it",
            "montar_tabela_comparativa_fotoresposta",
            "plotar_comparacao_fotoresposta_it",
        ):
            fn = getattr(IT_C, fn_nome)
            tree = ast.parse(inspect.getsource(fn))
            hits = [
                n.attr
                for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
            ]
            assert hits == [], f"core.it_core.{fn_nome} referenciou st.*: {hits}"

        # 2. Helpers puros de Camada 1 e get_batch_spec() em addon_it_transiente.py sem st.*
        spec = A_IT.get_batch_spec()
        for fn in (
            A_IT._extrair_nomes_canonicos_it,
            A_IT.aplicar_config_series_it,
            A_IT._parsear_janelas_it,
            A_IT._gerar_janelas_periodicas_it,
            A_IT.get_batch_spec,
            spec.parsear,
            spec.calcular,
            spec.gerar_saida,
            spec.gerar_figura_grupo,
        ):
            tree = ast.parse(inspect.getsource(fn))
            hits = [
                n.attr
                for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
            ]
            assert hits == [], f"addon_it_transiente.{fn.__name__} referenciou st.*: {hits}"

        # 3. addon_it_transiente sem st.rerun, sem st.sidebar e com exatamente 1 painel_entrada(tipos=None)
        src = Path(A_IT.__file__).read_text(encoding="utf-8")
        tree_mod = ast.parse(src)
        proibidos = [
            n.attr
            for n in ast.walk(tree_mod)
            if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id == "st"
            and n.attr in ("rerun", "sidebar")
        ]
        assert proibidos == [], f"addon_it_transiente usou st.{proibidos}"

        paineis = [
            n
            for n in ast.walk(tree_mod)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "painel_entrada"
        ]
        assert len(paineis) == 1
        kw_painel = {k.arg: k.value for k in paineis[0].keywords if k.arg is not None}
        assert isinstance(kw_painel.get("tipos"), ast.Constant) and kw_painel["tipos"].value is None
