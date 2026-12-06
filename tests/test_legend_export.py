# -*- coding: utf-8 -*-
"""
tests/test_legend_export.py
Testes unitários para modos globais de legenda (`legend_mode`), posicionamento
externo sem compressão do gráfico (`legenda_origin`), geração de legenda isolada
(`gerar_figura_legenda_isolada`) e exportação dupla em `botao_download_figura`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pytest

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from core import plotting as CP  # noqa: E402
from core import presets_export as PE  # noqa: E402
from core import ui as UI  # noqa: E402


def _cfg_base(**extras: Any) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "font_family": "sans-serif",
        "usar_virgula": False,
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
        "csv_br": False,
    }
    cfg.update(extras)
    return cfg


def _criar_figura_com_series(cfg: Dict[str, Any], n_series: int = 3):
    fig, ax = UI.nova_figura_origin(cfg, "Tensão, V (V)", "Corrente, I (µA)")
    for i in range(n_series):
        ax.plot([0.0, 1.0, 2.0], [i + 1.0, i + 2.0, i + 3.0], label=f"Amostra {i + 1}")
    return fig, ax


class TestModosLegendaOrigin:
    def test_fallback_sem_legend_mode_e_modo_interna(self):
        cfg_sem = _cfg_base()
        cfg_int = _cfg_base(legend_mode="interna")
        cfg_inv = _cfg_base(legend_mode="modo_inexistente")

        assert CP.normalizar_modo_legenda(None) == "interna"
        assert CP.normalizar_modo_legenda("invalido") == "interna"
        assert PE.aplicar_preset_cfg(cfg_int, "artigo_nature_okabe")["legend_mode"] == "interna"
        assert PE.aplicar_preset_cfg(_cfg_base(legend_mode="fora_direita"), "tese_abnt")["legend_mode"] == "fora_direita"

        for cfg in (cfg_sem, cfg_int, cfg_inv):
            fig, ax = _criar_figura_com_series(cfg)
            try:
                w0, h0 = fig.get_size_inches()
                leg = UI.legenda_origin(ax, cfg, loc="best")
                assert leg is not None
                assert ax.get_legend() is leg
                w1, h1 = fig.get_size_inches()
                assert (w1, h1) == pytest.approx((w0, h0))
            finally:
                plt.close(fig)

        assert plt.get_fignums() == []

    def test_modo_ocultar_nao_cria_legenda_e_preserva_tamanho_e_entradas_custom(self):
        cfg = _cfg_base(legend_mode="ocultar")
        fig, ax = UI.nova_figura_origin(cfg, "X", "Y")
        try:
            (l1,) = ax.plot([0, 1], [1, 2])
            (l2,) = ax.plot([0, 1], [2, 3])
            handles_custom = [
                Line2D([0], [0], color=l1.get_color(), label="Curva A"),
                Line2D([0], [0], color=l2.get_color(), label="Curva B"),
            ]
            w0, h0 = fig.get_size_inches()
            leg = UI.legenda_origin(ax, cfg, handles=handles_custom)
            assert leg is None
            assert ax.get_legend() is None
            assert tuple(fig.get_size_inches()) == pytest.approx((w0, h0))

            fig_leg = CP.gerar_figura_legenda_isolada(fig, cfg)
            assert fig_leg is not None
            try:
                assert [t.get_text() for t in fig_leg.axes[0].get_legend().get_texts()] == ["Curva A", "Curva B"]
            finally:
                plt.close(fig_leg)
        finally:
            plt.close(fig)

        assert plt.get_fignums() == []

    @pytest.mark.parametrize("modo", ["fora_direita", "fora_acima", "fora_abaixo"])
    def test_modos_externos_expandem_figsize_sem_comprimir_e_sao_idempotentes(self, modo):
        cfg = _cfg_base(legend_mode=modo)
        fig, ax = _criar_figura_com_series(cfg, n_series=4)
        try:
            ax.set_title("Título Comparativo")
            w0, h0 = fig.get_size_inches()
            leg1 = UI.legenda_origin(ax, cfg, loc="best")
            assert leg1 is not None
            w1, h1 = fig.get_size_inches()

            if modo == "fora_direita":
                assert w1 > w0
                assert h1 == pytest.approx(h0)
            else:
                assert h1 > h0
                assert w1 == pytest.approx(w0)

            fig.tight_layout()
            pos = ax.get_position()
            # O eixo mantém área útil ampla em vez de ser espremido
            assert pos.width >= 0.45
            assert pos.height >= 0.45

            # Chamar novamente no mesmo eixo é idempotente (não soma dimensões repetidas)
            leg2 = UI.legenda_origin(ax, cfg, loc="best")
            assert leg2 is not None
            w2, h2 = fig.get_size_inches()
            assert (w2, h2) == pytest.approx((w1, h1))
        finally:
            plt.close(fig)

        assert plt.get_fignums() == []

    def test_fora_direita_com_twinx_desloca_ancora_para_evitar_sobreposicao(self):
        cfg_sem_twin = _cfg_base(legend_mode="fora_direita")
        fig1, ax1 = _criar_figura_com_series(cfg_sem_twin, n_series=2)
        try:
            leg_simples = UI.legenda_origin(ax1, cfg_sem_twin)
            x_simples = leg_simples.get_bbox_to_anchor().transformed(ax1.transAxes.inverted()).x0
        finally:
            plt.close(fig1)

        cfg_twin = _cfg_base(legend_mode="fora_direita")
        fig2, ax2 = UI.nova_figura_origin(cfg_twin, "Frequência (Hz)", "|Z| (Ω)")
        try:
            ax2_r = ax2.twinx()
            ax2.plot([1, 10, 100], [100, 50, 10], label="|Z|")
            ax2_r.plot([1, 10, 100], [5, 25, 45], label="-Fase")
            ax2_r.set_ylabel("-Fase (°)")

            leg_twin = UI.legenda_origin(ax2, cfg_twin)
            x_twin = leg_twin.get_bbox_to_anchor().transformed(ax2.transAxes.inverted()).x0
            assert x_twin > x_simples
        finally:
            plt.close(fig2)

        assert plt.get_fignums() == []


class TestLegendaIsoladaEExportacao:
    def test_gerar_figura_legenda_isolada_simples_twinx_deduplicacao_e_sem_rotulos(self):
        cfg = _cfg_base(font_family="serif", font_legend=11, spine_lw=1.4)

        # Sem rótulos (inclui rótulo vazio e iniciado por "_") => retorna None
        fig_vazia, ax_vazia = plt.subplots(figsize=(5, 4))
        try:
            ax_vazia.plot([1, 2], [3, 4], label="")
            ax_vazia.plot([1, 2], [4, 5], label="_oculto")
            assert CP.gerar_figura_legenda_isolada(fig_vazia, cfg) is None
            assert CP.gerar_figura_legenda_isolada(ax_vazia, cfg) is None
        finally:
            plt.close(fig_vazia)

        # Com eixos duplos twinx, rótulos duplicados e ocultos
        fig, ax1 = plt.subplots(figsize=(6, 4))
        try:
            ax2 = ax1.twinx()
            ax1.plot([1, 2], [1, 2], "o-", label="Z' Exp.")
            ax1.plot([1, 2], [1, 3], "--", label="Z' Fit")
            ax1.plot([1, 2], [1, 4], ":", label="_interno")
            ax2.plot([1, 2], [10, 20], "s-", label="-Z'' Exp.")
            ax2.plot([1, 2], [11, 21], "-", label="Z' Exp.")  # duplicado

            fig_leg_fig = CP.gerar_figura_legenda_isolada(fig, cfg, ncol=1)
            fig_leg_ax = CP.gerar_figura_legenda_isolada(ax1, cfg, ncol=2)
            assert fig_leg_fig is not None
            assert fig_leg_ax is not None
            try:
                assert tuple(fig_leg_fig.patch.get_facecolor()) == pytest.approx((1.0, 1.0, 1.0, 1.0))
                textos = [t.get_text() for t in fig_leg_fig.axes[0].get_legend().get_texts()]
                assert textos == ["Z' Exp.", "Z' Fit", "-Z'' Exp."]

                w1, h1 = fig_leg_fig.get_size_inches()
                w2, h2 = fig_leg_ax.get_size_inches()
                assert w2 > w1
                assert h2 <= h1
            finally:
                plt.close(fig_leg_fig)
                plt.close(fig_leg_ax)
        finally:
            plt.close(fig)

        assert plt.get_fignums() == []

    def test_botao_download_figura_exporta_com_tight_e_oferece_legenda_isolada(self, monkeypatch):
        chamadas: List[Dict[str, Any]] = []

        class _Slot:
            def download_button(self, **kwargs):
                chamadas.append(kwargs)

        monkeypatch.setattr(CP.st, "download_button", lambda **kwargs: chamadas.append(kwargs))
        monkeypatch.setattr(CP.st, "columns", lambda spec: (_Slot(), _Slot()))

        cfg = _cfg_base(legend_mode="ocultar", export_fmt="PNG", export_dpi=150)

        # 1) Gráfico sem rótulos -> apenas 1 botão
        fig_sem, ax_sem = plt.subplots(figsize=(5, 4))
        try:
            ax_sem.plot([1, 2], [3, 4])
            CP.botao_download_figura(fig_sem, "Sem Legenda", cfg, "t1")
            assert len(chamadas) == 1
            assert chamadas[0]["file_name"] == "Sem_Legenda.png"
            assert chamadas[0]["data"].startswith(b"\x89PNG")
            assert len(plt.get_fignums()) == 1
        finally:
            plt.close(fig_sem)

        chamadas.clear()

        # 2) Gráfico com rótulos -> figura principal + legenda isolada, e fig_leg é fechada
        fig_com, ax_com = _criar_figura_com_series(cfg, n_series=3)
        try:
            UI.legenda_origin(ax_com, cfg)
            CP.botao_download_figura(fig_com, "Curva_IV", cfg, "t2")
            assert len(chamadas) == 2
            assert chamadas[0]["file_name"] == "Curva_IV.png"
            assert chamadas[1]["file_name"] == "Curva_IV_legenda.png"
            assert chamadas[1]["data"].startswith(b"\x89PNG")
            # Apenas fig_com permanece aberta; fig_leg já foi fechada
            assert plt.get_fignums() == [fig_com.number]
        finally:
            plt.close(fig_com)

        # 3) Fallback quando st.columns falha (colunas aninhadas)
        chamadas.clear()
        monkeypatch.setattr(CP.st, "columns", lambda spec: (_ for _ in ()).throw(RuntimeError("aninhada")))
        fig_fb, ax_fb = _criar_figura_com_series(cfg, n_series=2)
        try:
            CP.botao_download_figura(fig_fb, "Aninhada", cfg, "t3")
            assert [c["file_name"] for c in chamadas] == ["Aninhada.png", "Aninhada_legenda.png"]
        finally:
            plt.close(fig_fb)

        assert plt.get_fignums() == []
