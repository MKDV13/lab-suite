# -*- coding: utf-8 -*-
"""
tests/test_addon_contract.py
Valida automaticamente o contrato de descoberta e execução de todos os add-ons
reais em `addons/` e do template `addons/_template_addon.py`.
"""

import ast
import importlib.util
import inspect
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

import app  # noqa: E402

PASTA_ADDONS = RAIZ_PROJETO / "addons"


def _usa_st_sidebar(caminho_py: Path) -> bool:
    arvore = ast.parse(caminho_py.read_text(encoding="utf-8"), filename=str(caminho_py))
    for node in ast.walk(arvore):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "st"
            and node.attr == "sidebar"
        ):
            return True
    return False


class TestContratoAddons:
    def test_arquivos_com_underscore_sao_ignorados_pelo_app(self):
        descobertos = app._listar_arquivos_addons(PASTA_ADDONS)
        nomes = {p.name for p in descobertos}
        assert "_template_addon.py" not in nomes
        assert all(not p.name.startswith("_") for p in descobertos)
        assert len(descobertos) >= 6

    def test_todos_addons_reais_importam_e_respeitam_contrato(self):
        modulos, erros = app._importar_addons(PASTA_ADDONS)
        assert erros == []
        assert len(modulos) >= 6

        for info in modulos:
            mod = info["module"]
            caminho = PASTA_ADDONS / info["filename"]

            titulo = getattr(mod, "TITLE", None)
            icone = getattr(mod, "ICON", None)
            ordem = getattr(mod, "ORDER", None)
            func_render = getattr(mod, "render", None)

            assert isinstance(titulo, str) and titulo.strip(), f"{info['filename']}: TITLE inválido"
            assert isinstance(icone, str) and icone.strip(), f"{info['filename']}: ICON inválido"
            assert isinstance(ordem, (int, float)) and not isinstance(ordem, bool), f"{info['filename']}: ORDER inválido"
            assert math.isfinite(float(ordem)), f"{info['filename']}: ORDER não finito"
            assert callable(func_render), f"{info['filename']}: render(cfg_plot) não é chamável"

            sig = inspect.signature(func_render)
            params_pos = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            assert len(params_pos) >= 1, f"{info['filename']}: render() deve aceitar cfg_plot"
            assert not _usa_st_sidebar(caminho), f"{info['filename']}: add-on não deve chamar st.sidebar"

    def test_template_addon_importa_respeita_contrato_e_funcoes_puras(self):
        caminho_tpl = PASTA_ADDONS / "_template_addon.py"
        assert caminho_tpl.exists()

        spec = importlib.util.spec_from_file_location("addons._template_addon", str(caminho_tpl))
        assert spec is not None and spec.loader is not None
        tpl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tpl)

        assert isinstance(tpl.TITLE, str) and tpl.TITLE.strip()
        assert isinstance(tpl.ICON, str) and tpl.ICON.strip()
        assert isinstance(tpl.ORDER, (int, float)) and not isinstance(tpl.ORDER, bool)
        assert callable(tpl.render)
        assert not _usa_st_sidebar(caminho_tpl)

        # Valida as funções puras do template fora do Streamlit
        df = pd.DataFrame({"Vg": [-2.0, 0.0, 2.0, 4.0], "Id": [0.0, 2.0, 8.0, 12.0]})
        metricas = tpl.analisar_curva_generica(df, "Vg", "Id")
        assert metricas["n_pontos"] == 4.0
        assert metricas["y_max"] == 12.0
        assert metricas["x_pico"] == 4.0
        assert metricas["max_abs_dydx"] == 3.0

        fig = tpl.plotar_curvas_template(
            [("OFET_A1", df, "Vg", "Id")],
            {"fig_w": 6.4, "fig_h": 4.6, "font_labels": 11, "font_ticks": 9, "font_legend": 9, "usar_virgula": False},
            xlabel="Vg (V)",
            ylabel="Id (µA)",
            titulo="Curva de Transferência",
        )
        assert fig is not None
        plt.close(fig)
