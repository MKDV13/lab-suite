# -*- coding: utf-8 -*-
"""
tests/test_addon_contract.py
Valida automaticamente o contrato de descoberta e execução de todos os add-ons
reais em `addons/`, dos módulos submetidos em `community_addons/` e do template
`addons/_template_addon.py`.
"""

import ast
import importlib.util
import inspect
import math
import re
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
PASTA_COMMUNITY_ADDONS = RAIZ_PROJETO / "community_addons"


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
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "streamlit"
            and any(alias.name == "sidebar" for alias in node.names)
        ):
            return True
    return False


def _validar_contrato_modulo(mod, caminho: Path, nome_arquivo: str) -> None:
    titulo = getattr(mod, "TITLE", None)
    icone = getattr(mod, "ICON", None)
    ordem = getattr(mod, "ORDER", None)
    func_render = getattr(mod, "render", None)

    assert isinstance(titulo, str) and titulo.strip(), f"{nome_arquivo}: TITLE inválido"
    assert isinstance(icone, str) and icone.strip(), f"{nome_arquivo}: ICON inválido"
    assert isinstance(ordem, (int, float)) and not isinstance(ordem, bool), f"{nome_arquivo}: ORDER inválido"
    assert math.isfinite(float(ordem)), f"{nome_arquivo}: ORDER não finito"
    assert callable(func_render), f"{nome_arquivo}: render(cfg_plot) não é chamável"

    sig = inspect.signature(func_render)
    params_pos = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    assert len(params_pos) >= 1, f"{nome_arquivo}: render() deve aceitar cfg_plot"
    assert not _usa_st_sidebar(caminho), f"{nome_arquivo}: add-on não deve chamar st.sidebar"


def _validar_contrato_lote_opcional(mod, nome_arquivo: str) -> list:
    tem_spec = any(hasattr(mod, attr) for attr in ("get_batch_spec", "BATCH_SPEC", "BATCH_SPECS"))
    if not tem_spec:
        return []

    from core import lote as nucleo_lote  # noqa: PLC0415

    specs = nucleo_lote.extrair_specs_modulo(mod, origem_modulo=nome_arquivo)
    assert specs, f"{nome_arquivo}: plug-in de lote declarado não retornou nenhuma especificação válida"
    ids_ret = []
    for tec in specs:
        assert isinstance(tec, nucleo_lote.TecnicaLote)
        assert tec.id and tec.rotulo and tec.tecnica_resultados
        assert callable(tec.parsear) and callable(tec.calcular)
        ids_saidas = {s.id for s in tec.saidas}
        assert set(tec.saidas_padrao).issubset(ids_saidas)
        ids_ret.append(tec.id)
    return ids_ret


def _validar_pasta_addons(pasta: Path, *, min_modulos: int = 0) -> list:
    descobertos = app._listar_arquivos_addons(pasta)
    assert all(not p.name.startswith("_") for p in descobertos)
    assert len(descobertos) >= min_modulos

    modulos, erros = app._importar_addons(pasta)
    assert erros == [], f"Erros ao importar add-ons em {pasta.name}: {erros}"
    assert len(modulos) == len(descobertos)

    ids_lote_vistos = {}
    for info in modulos:
        _validar_contrato_modulo(info["module"], pasta / info["filename"], info["filename"])
        for tid in _validar_contrato_lote_opcional(info["module"], info["filename"]):
            assert tid not in ids_lote_vistos, (
                f"ID de lote '{tid}' duplicado em {pasta.name}: {ids_lote_vistos[tid]} e {info['filename']}"
            )
            ids_lote_vistos[tid] = info["filename"]

    return modulos


class TestContratoAddons:
    def test_arquivos_com_underscore_sao_ignorados_pelo_app(self):
        descobertos = app._listar_arquivos_addons(PASTA_ADDONS)
        nomes = {p.name for p in descobertos}
        assert "_template_addon.py" not in nomes
        assert all(not p.name.startswith("_") for p in descobertos)
        assert len(descobertos) >= 6

    def test_todos_addons_reais_importam_e_respeitam_contrato(self):
        _validar_pasta_addons(PASTA_ADDONS, min_modulos=6)

    def test_addons_sem_numeracao_fixa_e_ordenacao_por_order_preservada(self):
        from core import lote_tecnicas

        descobertos = app._listar_arquivos_addons(PASTA_ADDONS)
        assert all(not re.match(r"^addon_\d+_", p.name) for p in descobertos), (
            f"Add-ons não devem usar numeração fixa no nome do arquivo: {[p.name for p in descobertos]}"
        )

        modulos, erros = app._importar_addons(PASTA_ADDONS)
        assert erros == []
        esperados = [
            ("addon_iv_dc.py", 10.0),
            ("addon_it_transiente.py", 20.0),
            ("addon_eis_solartron.py", 30.0),
            ("addon_zview_preditor.py", 40.0),
            ("addon_uvvis.py", 50.0),
            ("addon_eis_quantitativo.py", 60.0),
            ("addon_impedancia_solartron.py", 80.0),
            ("addon_lote_amostras.py", 980.0),
            ("addon_relatorio_consolidado.py", 990.0),
        ]
        observados = [(m["filename"], float(m["order"])) for m in modulos]
        for esperado in esperados:
            assert esperado in observados
        posicoes = [observados.index(e) for e in esperados]
        assert posicoes == sorted(posicoes)
        ordens = [float(m["order"]) for m in modulos]
        assert len(ordens) == len(set(ordens)), f"Colisão de ORDER em addons/: {observados}"

        for stem in (
            lote_tecnicas.ADDON_IV,
            lote_tecnicas.ADDON_IT,
            lote_tecnicas.ADDON_EIS,
            lote_tecnicas.ADDON_ZVIEW,
            lote_tecnicas.ADDON_UVVIS,
        ):
            assert (PASTA_ADDONS / f"{stem}.py").is_file()

    def test_app_nao_carrega_community_addons_automaticamente(self):
        assert PASTA_COMMUNITY_ADDONS.is_dir()
        assert app.ADDONS_DIR.resolve() == PASTA_ADDONS.resolve()
        assert PASTA_COMMUNITY_ADDONS.resolve() != app.ADDONS_DIR.resolve()

    def test_todos_community_addons_importam_e_respeitam_contrato(self):
        assert PASTA_COMMUNITY_ADDONS.is_dir()
        _validar_pasta_addons(PASTA_COMMUNITY_ADDONS, min_modulos=0)

    def test_contrato_community_addons_ignora_underscore_e_detecta_violacoes(self, tmp_path):
        pasta_ok = tmp_path / "ok"
        pasta_ok.mkdir()
        (pasta_ok / "_rascunho.py").write_text(
            "import streamlit as st\nst.sidebar.write('ignorado')\n",
            encoding="utf-8",
        )
        (pasta_ok / "addon_comunidade_demo.py").write_text(
            "TITLE = 'Demo Comunidade'\nICON = '🧪'\nORDER = 70\n\ndef render(cfg_plot):\n    return None\n",
            encoding="utf-8",
        )

        pasta_sidebar = tmp_path / "sidebar"
        pasta_sidebar.mkdir()
        (pasta_sidebar / "addon_com_sidebar.py").write_text(
            "import streamlit as st\nTITLE = 'Com Sidebar'\nICON = '⚠️'\nORDER = 71\n\ndef render(cfg_plot):\n    st.sidebar.title('X')\n",
            encoding="utf-8",
        )

        pasta_invalido = tmp_path / "invalido"
        pasta_invalido.mkdir()
        (pasta_invalido / "addon_sem_titulo.py").write_text(
            "TITLE = ''\nICON = '⚠️'\nORDER = 72\n\ndef render(cfg_plot):\n    return None\n",
            encoding="utf-8",
        )

        try:
            mods_ok = _validar_pasta_addons(pasta_ok, min_modulos=1)
            assert [m["filename"] for m in mods_ok] == ["addon_comunidade_demo.py"]

            try:
                _validar_pasta_addons(pasta_sidebar, min_modulos=1)
            except AssertionError as exc:
                assert "st.sidebar" in str(exc)
            else:
                raise AssertionError("Era esperado AssertionError para uso de st.sidebar.")

            try:
                _validar_pasta_addons(pasta_invalido, min_modulos=1)
            except AssertionError as exc:
                assert "TITLE" in str(exc)
            else:
                raise AssertionError("Era esperado AssertionError para TITLE inválido.")
        finally:
            for nome in (
                "addons.addon_comunidade_demo",
                "addons.addon_com_sidebar",
                "addons.addon_sem_titulo",
            ):
                sys.modules.pop(nome, None)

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

        ids_tpl = _validar_contrato_lote_opcional(tpl, "_template_addon.py")
        assert ids_tpl == ["template_demo"]

    def test_todos_addons_analiticos_oficiais_expoem_get_batch_spec(self):
        modulos_oficiais, erros_of = app._importar_addons(PASTA_ADDONS)
        assert erros_of == []
        por_arquivo = {m["filename"]: m["module"] for m in modulos_oficiais}

        analiticos_esperados = {
            "addon_iv_dc.py": "iv",
            "addon_it_transiente.py": "it",
            "addon_eis_solartron.py": "eis",
            "addon_zview_preditor.py": "zview",
            "addon_uvvis.py": "uvvis",
            "addon_eis_quantitativo.py": "eis_eec",
            "addon_impedancia_solartron.py": "impedancia_solartron",
        }
        for arq, tid_esp in analiticos_esperados.items():
            assert arq in por_arquivo
            assert callable(getattr(por_arquivo[arq], "get_batch_spec", None)), (
                f"{arq} deve expor get_batch_spec()"
            )
            ids = _validar_contrato_lote_opcional(por_arquivo[arq], arq)
            assert ids == [tid_esp]

        for arq_util in ("addon_lote_amostras.py", "addon_relatorio_consolidado.py"):
            assert arq_util in por_arquivo
            assert _validar_contrato_lote_opcional(por_arquivo[arq_util], arq_util) == []

        modulos_comm, erros_comm = app._importar_addons(PASTA_COMMUNITY_ADDONS, prefixo_modulo="community_addons")
        assert erros_comm == []
        por_comm = {m["filename"]: m["module"] for m in modulos_comm}
        assert _validar_contrato_lote_opcional(por_comm["addon_egt_transferencia.py"], "addon_egt_transferencia.py") == ["egt"]

    def test_contrato_lote_opcional_rejeita_plugin_invalido(self):
        import types

        mod_invalido = types.ModuleType("addon_lote_invalido")
        mod_invalido.get_batch_spec = lambda: {
            "id": "demo_bad",
            "rotulo": "Demo Inválida",
            "saidas": [{"id": "a", "rotulo": "A"}],
            "saidas_padrao": ["inexistente"],
            "parsear": lambda *a, **kw: None,
            "calcular": lambda *a, **kw: [],
        }
        try:
            _validar_contrato_lote_opcional(mod_invalido, "addon_lote_invalido.py")
        except ValueError as exc:
            assert "saída padrão" in str(exc)
        else:
            raise AssertionError("Era esperado ValueError para saída padrão inexistente.")
