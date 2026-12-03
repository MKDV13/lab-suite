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
