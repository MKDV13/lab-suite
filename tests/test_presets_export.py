# -*- coding: utf-8 -*-
"""
tests/test_presets_export.py
Testes automatizados para core/presets_export.py (presets de estilo, paletas
para daltonismo e empacotamento consolidado em .zip em memória) e sua integração
ao fluxo em lote (core/lote.py + core/lote_tecnicas.py).
"""

import io
import json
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

from core import eis_core as E  # noqa: E402
from core import lote as L  # noqa: E402
from core import lote_tecnicas as LT  # noqa: E402
from core import presets_export as PE  # noqa: E402
from core import resultados as R  # noqa: E402


def _cfg_sidebar_base(csv_br: bool = False, export_fmt: str = "PNG") -> dict:
    return {
        "font_family": "sans-serif",
        "usar_virgula": True,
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
        "export_dpi": 300,
        "export_fmt": export_fmt,
        "transparent_bg": False,
        "csv_br": csv_br,
    }


class TestPresetsVisualizacao:
    def test_todos_os_presets_e_paletas_validos(self):
        presets = PE.listar_presets()
        assert len(presets) >= 5
        for p in presets:
            pal = PE.obter_paleta(p.palette_id)
            assert len(pal) >= 6
            assert all(c.startswith("#") for c in pal)
            cfg_res = PE.aplicar_preset_cfg(_cfg_sidebar_base(), p.id)
            assert cfg_res["preset_id"] == p.id
            assert cfg_res["palette_id"] == p.palette_id
            assert tuple(cfg_res["palette"]) == pal

    def test_sidebar_global_preserva_configuracao_e_nao_muta_entrada(self):
        cfg = _cfg_sidebar_base(csv_br=True, export_fmt="PDF")
        cfg["export_dpi"] = 600
        copia_antes = dict(cfg)

        out = PE.aplicar_preset_cfg(cfg, "sidebar_global")
        assert cfg == copia_antes
        assert out["export_dpi"] == 600
        assert out["export_fmt"] == "PDF"
        assert out["csv_br"] is True
        assert out["usar_virgula"] is True

    def test_overrides_de_paleta_formato_dpi_e_erros(self):
        cfg = _cfg_sidebar_base()
        out = PE.aplicar_preset_cfg(
            cfg,
            "artigo_nature_okabe",
            palette_override="tol_bright",
            formato_override="svg",
            dpi_override=300,
        )
        assert out["palette_id"] == "tol_bright"
        assert out["export_fmt"] == "SVG"
        assert out["export_dpi"] == 300
        assert out["usar_virgula"] is False
        assert PE.cor_da_paleta(0, out) == PE.PALETAS_CORES["tol_bright"][0]

        with pytest.raises(ValueError, match="Preset"):
            PE.obter_preset("inexistente")
        with pytest.raises(ValueError, match="Paleta"):
            PE.obter_paleta("paleta_inexistente")
        with pytest.raises(ValueError, match="Formato"):
            PE.aplicar_preset_cfg(cfg, "sidebar_global", formato_override="BMP")
        with pytest.raises(ValueError, match="DPI"):
            PE.aplicar_preset_cfg(cfg, "sidebar_global", dpi_override=10)


class TestEmpacotamentoZipEmMemoria:
    @pytest.mark.parametrize("fmt", ["PNG", "SVG", "PDF"])
    def test_empacotar_zip_formatos_e_manifesto(self, fmt):
        cfg = PE.aplicar_preset_cfg(_cfg_sidebar_base(export_fmt=fmt), "artigo_nature_okabe")
        df = pd.DataFrame({"A": [1.5, 2.5], "B": [10.0, 20.0]})

        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot([1, 2], [3, 4], color=PE.cor_da_paleta(0, cfg))

        raw_zip = PE.empacotar_zip_em_memoria(
            cfg,
            tabelas={"tabelas/resumo.csv": df},
            figuras={"figuras/teste": fig},
            arquivos_texto={"notas.txt": "ok"},
            metadados={"experimento": "teste_unitario"},
            avisos=["Aviso simulado"],
        )

        # `fig` deve ser fechada automaticamente pelo empacotador
        assert not plt.fignum_exists(fig.number)

        ext = fmt.lower()
        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            nomes = set(zf.namelist())
            assert "tabelas/resumo.csv" in nomes
            assert f"figuras/teste.{ext}" in nomes
            assert "notas.txt" in nomes
            assert "LEIAME.txt" in nomes
            assert "MANIFEST.json" in nomes

            manifesto = json.loads(zf.read("MANIFEST.json").decode("utf-8"))
            assert manifesto["preset"]["id"] == "artigo_nature_okabe"
            assert manifesto["estilo"]["export_fmt"] == fmt
            assert manifesto["metadados"]["experimento"] == "teste_unitario"
            assert "Aviso simulado" in manifesto["avisos"]
            assert len(zf.read(f"figuras/teste.{ext}")) > 50

    def test_pacote_csv_excel_br_e_protecao_apos_finalizar(self):
        cfg = _cfg_sidebar_base(csv_br=True)
        pacote = PE.PacoteExportacaoZip(cfg, preset_id="tese_abnt")
        df = pd.DataFrame({"Freq": [100.0, 10.0], "R_s": [12.34, 56.78]})
        pacote.adicionar_csv("dados/tabela", df)
        raw = pacote.finalizar()

        with pytest.raises(RuntimeError, match="finalizado"):
            pacote.adicionar_texto("extra.txt", "falha")

        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            texto_csv = zf.read("dados/tabela.csv").decode("utf-8-sig")
            assert ";12,34" in texto_csv

    def test_fluxo_consolidado_lote_multitecnica_em_zip_com_preset(self):
        R.limpar(tudo=True)


class TestPresetsDimensaoPeriodicos:
    def test_presets_dimensao_conversao_cm_e_nao_mutacao(self):
        assert PE.cm_para_polegadas(8.5) == pytest.approx(3.35)
        assert PE.cm_para_polegadas(17.8) == pytest.approx(7.01)

        presets = PE.listar_presets_dimensao()
        ids = [p.id for p in presets]
        assert ids == [
            "padrao_lab_suite",
            "artigo_coluna_simples",
            "artigo_coluna_dupla",
            "slide_16_9",
        ]

        p_def = PE.obter_preset_dimensao("padrao_lab_suite")
        assert (p_def.fig_w, p_def.fig_h) == pytest.approx((7.8, 5.5))
        assert (p_def.font_labels, p_def.font_ticks, p_def.font_legend) == (12, 10, 10)
        assert p_def.spine_lw == pytest.approx(1.1)

        p_1c = PE.obter_preset_dimensao("artigo_coluna_simples")
        assert p_1c.fig_w == pytest.approx(3.35, abs=0.05)
        assert p_1c.fig_h == pytest.approx(2.60, abs=0.05)

        p_2c = PE.obter_preset_dimensao("artigo_coluna_dupla")
        assert p_2c.fig_w == pytest.approx(7.01, abs=0.05)
        assert p_2c.fig_h == pytest.approx(4.50, abs=0.05)

        p_slide = PE.obter_preset_dimensao("slide_16_9")
        assert p_slide.fig_w == pytest.approx(10.0, abs=0.05)
        assert p_slide.fig_h == pytest.approx(5.6, abs=0.05)
        assert p_slide.font_labels > p_def.font_labels > p_1c.font_labels
        assert p_slide.spine_lw > p_def.spine_lw > p_1c.spine_lw

        cfg_orig = _cfg_sidebar_base()
        copia = dict(cfg_orig)
        cfg_slide = PE.aplicar_preset_dimensao_cfg(cfg_orig, "slide_16_9")
        assert cfg_orig == copia
        assert cfg_slide["preset_id"] == "slide_16_9"
        assert cfg_slide["fig_w"] == pytest.approx(10.0)

        # sidebar_global preserva palette_id, line_width e marker_size globais
        cfg_gl = {**_cfg_sidebar_base(), "palette_id": "tol_muted", "line_width": 2.2, "marker_size": 6.0}
        res_gl = PE.aplicar_preset_cfg(cfg_gl, "sidebar_global")
        assert res_gl["palette_id"] == "tol_muted"
        assert res_gl["palette"] == PE.PALETAS_CORES["tol_muted"]
        assert res_gl["line_width"] == pytest.approx(2.2)
        assert res_gl["marker_size"] == pytest.approx(6.0)

        with pytest.raises(ValueError, match="dimensão"):
            PE.obter_preset_dimensao("desconhecido")

    @pytest.mark.parametrize(
        "preset_id",
        ["padrao_lab_suite", "artigo_coluna_simples", "artigo_coluna_dupla", "slide_16_9"],
    )
    def test_presets_dimensao_compatibilidade_origin_legenda_e_legenda_isolada(self, preset_id):
        from core import plotting as CP
        from core import ui as UI

        cfg = PE.aplicar_preset_dimensao_cfg(_cfg_sidebar_base(), preset_id)
        for modo_leg in ("interna", "fora_direita"):
            cfg_m = {**cfg, "legend_mode": modo_leg}
            fig, ax = UI.nova_figura_origin(cfg_m, "X (V)", "Y (µA)")
            try:
                ax.plot([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], label="S1")
                ax.plot([0.0, 1.0, 2.0], [2.0, 3.0, 4.0], label="S2")
                CP.aplicar_estilo_origin(ax, cfg_m)
                leg = UI.legenda_origin(ax, cfg_m, loc="best")
                assert leg is not None
                fig.tight_layout()
                if modo_leg == "fora_direita":
                    assert fig.get_size_inches()[0] > cfg["fig_w"]

                fig_leg = CP.gerar_figura_legenda_isolada(fig, cfg_m)
                assert fig_leg is not None
                try:
                    assert tuple(fig_leg.patch.get_facecolor()) == pytest.approx((1.0, 1.0, 1.0, 1.0))
                finally:
                    plt.close(fig_leg)
            finally:
                plt.close(fig)

        assert plt.get_fignums() == []
        freq = np.logspace(5, 0, 30)
        z = E.calcular_impedancia_modelo(freq, "randles_cpe", {"R_s": 100.0, "R_1": 2500.0, "Q_1": 2e-6, "n_1": 0.85})
        csv_eis = "\n".join(
            ["Freq (Hz),Z' (Ohm),Z'' (Ohm)"]
            + [f"{f:.6g},{zi.real:.6g},{zi.imag:.6g}" for f, zi in zip(freq, z)]
        ).encode("utf-8")
        csv_iv = "\n".join(
            ["Voltage (V),Current (A)"] + [f"{v:.3f},{v / 1000.0:.6e}" for v in np.linspace(-1.0, 1.0, 15)]
        ).encode("utf-8")

        arquivos = {"S1_antes.csv": csv_eis, "S1_iv.csv": csv_iv}
        tecnicas = LT.construir_tecnicas()
        linhas = [
            L.LinhaPlano(arquivo="S1_antes.csv", hash="h1", amostra="S1", tecnica="eis_eec"),
            L.LinhaPlano(arquivo="S1_iv.csv", hash="h2", amostra="S1", tecnica="iv"),
        ]
        res = L.processar_lote(linhas, tecnicas, lambda l: arquivos[l.arquivo])
        assert res.totais(linhas)["arquivos_ok"] == 2

        cfg_efetivo = PE.aplicar_preset_cfg(_cfg_sidebar_base(), "artigo_duplo_tol")
        pacote = PE.PacoteExportacaoZip(cfg_efetivo, metadados={"origem": "teste_lote"})
        pacote.adicionar_csv("tabelas/relatorio_processamento_lote.csv", res.para_dataframe())
        pacote.adicionar_csv(
            "tabelas/metricas_consolidadas_lote.csv",
            R.para_dataframe("consolidado", origem=L.ORIGEM_LOTE),
        )

        # Grava saída I×V e pacote EIS-EEC no mesmo .zip
        subs_iv = L.calcular_grupo([linhas[1]], tecnicas["iv"], lambda l: arquivos[l.arquivo], tecnicas["iv"].parametros_padrao)
        pacote.adicionar_figura("figuras/S1__iv__curva_iv", tecnicas["iv"].gerar_saida(subs_iv[0], "curva_iv", cfg_efetivo))

        subs_eis = L.calcular_grupo([linhas[0]], tecnicas["eis_eec"], lambda l: arquivos[l.arquivo], tecnicas["eis_eec"].parametros_padrao)
        an_eis = LT._clonar_analise_com_rotulo(subs_eis[0].dados["analise"], "S1")
        falhas = E.escrever_pacote_eis_no_zip(
            pacote.zipfile,
            [an_eis],
            cfg_efetivo,
            prefixo_pasta="eis_eec/",
            pacote_rastreador=pacote,
        )
        assert falhas == []
        zip_bytes = pacote.finalizar()

        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            nomes = set(zf.namelist())
            assert "MANIFEST.json" in nomes
            assert "tabelas/relatorio_processamento_lote.csv" in nomes
            assert "tabelas/metricas_consolidadas_lote.csv" in nomes
            assert "figuras/S1__iv__curva_iv.png" in nomes
            assert "eis_eec/tabelas/parametros_consolidados_eis.csv" in nomes
            assert "eis_eec/dados/dados_experimentais_e_ajustes.csv" in nomes
            assert "eis_eec/figuras/nyquist/nyquist_S1.png" in nomes
            manifesto = json.loads(zf.read("MANIFEST.json").decode("utf-8"))
            assert manifesto["preset"]["id"] == "artigo_duplo_tol"
            assert "eis_eec/figuras/nyquist/nyquist_S1.png" in manifesto["arquivos"]

        R.limpar(tudo=True)


class TestPresetsDimensaoPeriodicos:
    def test_presets_dimensao_conversao_cm_e_nao_mutacao(self):
        assert PE.cm_para_polegadas(8.5) == pytest.approx(3.35)
        assert PE.cm_para_polegadas(17.8) == pytest.approx(7.01)

        presets = PE.listar_presets_dimensao()
        ids = [p.id for p in presets]
        assert ids == [
            "padrao_lab_suite",
            "artigo_coluna_simples",
            "artigo_coluna_dupla",
            "slide_16_9",
        ]

        p_def = PE.obter_preset_dimensao("padrao_lab_suite")
        assert (p_def.fig_w, p_def.fig_h) == pytest.approx((7.8, 5.5))
        assert (p_def.font_labels, p_def.font_ticks, p_def.font_legend) == (12, 10, 10)
        assert p_def.spine_lw == pytest.approx(1.1)

        p_1c = PE.obter_preset_dimensao("artigo_coluna_simples")
        assert p_1c.fig_w == pytest.approx(3.35, abs=0.05)
        assert p_1c.fig_h == pytest.approx(2.60, abs=0.05)

        p_2c = PE.obter_preset_dimensao("artigo_coluna_dupla")
        assert p_2c.fig_w == pytest.approx(7.01, abs=0.05)
        assert p_2c.fig_h == pytest.approx(4.50, abs=0.05)

        p_slide = PE.obter_preset_dimensao("slide_16_9")
        assert p_slide.fig_w == pytest.approx(10.0, abs=0.05)
        assert p_slide.fig_h == pytest.approx(5.6, abs=0.05)
        assert p_slide.font_labels > p_def.font_labels > p_1c.font_labels
        assert p_slide.spine_lw > p_def.spine_lw > p_1c.spine_lw

        cfg_orig = _cfg_sidebar_base()
        copia = dict(cfg_orig)
        cfg_slide = PE.aplicar_preset_dimensao_cfg(cfg_orig, "slide_16_9")
        assert cfg_orig == copia
        assert cfg_slide["preset_id"] == "slide_16_9"
        assert cfg_slide["fig_w"] == pytest.approx(10.0)

        # sidebar_global preserva palette_id, line_width e marker_size globais
        cfg_gl = {**_cfg_sidebar_base(), "palette_id": "tol_muted", "line_width": 2.2, "marker_size": 6.0}
        res_gl = PE.aplicar_preset_cfg(cfg_gl, "sidebar_global")
        assert res_gl["palette_id"] == "tol_muted"
        assert res_gl["palette"] == PE.PALETAS_CORES["tol_muted"]
        assert res_gl["line_width"] == pytest.approx(2.2)
        assert res_gl["marker_size"] == pytest.approx(6.0)

        with pytest.raises(ValueError, match="dimensão"):
            PE.obter_preset_dimensao("desconhecido")

    @pytest.mark.parametrize(
        "preset_id",
        ["padrao_lab_suite", "artigo_coluna_simples", "artigo_coluna_dupla", "slide_16_9"],
    )
    def test_presets_dimensao_compatibilidade_origin_legenda_e_legenda_isolada(self, preset_id):
        from core import plotting as CP
        from core import ui as UI

        cfg = PE.aplicar_preset_dimensao_cfg(_cfg_sidebar_base(), preset_id)
        for modo_leg in ("interna", "fora_direita"):
            cfg_m = {**cfg, "legend_mode": modo_leg}
            fig, ax = UI.nova_figura_origin(cfg_m, "X (V)", "Y (µA)")
            try:
                ax.plot([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], label="S1")
                ax.plot([0.0, 1.0, 2.0], [2.0, 3.0, 4.0], label="S2")
                CP.aplicar_estilo_origin(ax, cfg_m)
                leg = UI.legenda_origin(ax, cfg_m, loc="best")
                assert leg is not None
                fig.tight_layout()
                if modo_leg == "fora_direita":
                    assert fig.get_size_inches()[0] > cfg["fig_w"]

                fig_leg = CP.gerar_figura_legenda_isolada(fig, cfg_m)
                assert fig_leg is not None
                try:
                    assert tuple(fig_leg.patch.get_facecolor()) == pytest.approx((1.0, 1.0, 1.0, 1.0))
                finally:
                    plt.close(fig_leg)
            finally:
                plt.close(fig)

        assert plt.get_fignums() == []
