# -*- coding: utf-8 -*-
"""
tests/test_estado_eis.py
Testes unitários da Rodada 2 (estabilidade e desempenho):
  - Limpeza de estado preso e poda de revisões antigas em `render_controle_series` (`core/ui.py`)
  - Assinatura diferenciada e poda de editores em `editar_metadados_ui` (`core/addon_utils.py`)
  - Poda de chaves órfãs nos 4 add-ons de impedância e em `addon_montador_paineis.py`
  - Ponte Aba 3 -> Aba 4 publicando apenas curvas ativas
  - Cache `@st.cache_data` na Camada 2 (apenas `DataFrame` e primitivos) sem vazar `st.*` para Camada 1 / `get_batch_spec()`
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from core import addon_utils as AU  # noqa: E402
from core import parsers as P  # noqa: E402
from core import ui as UI  # noqa: E402
from addons import addon_eis_quantitativo as A06  # noqa: E402
from addons import addon_eis_solartron as A03  # noqa: E402
from addons import addon_impedancia_solartron as A08  # noqa: E402
from addons import addon_montador_paineis as MP  # noqa: E402
from addons import addon_zview_preditor as A04  # noqa: E402


def _cfg_plot() -> Dict[str, Any]:
    return {
        "font_family": "sans-serif",
        "font_labels": 12,
        "font_ticks": 10,
        "font_legend": 10,
        "spine_lw": 1.1,
        "tick_dir": "in",
        "ticks_top_right": True,
        "minor_ticks": True,
        "grid_style": "Desativada (Padrão Origin)",
        "usar_virgula": True,
        "fig_w": 7.8,
        "fig_h": 5.5,
        "export_dpi": 150,
        "export_fmt": "PNG",
        "transparent_bg": False,
        "legend_mode": "interna",
    }


def _csv_solartron_bytes(fator: float = 1.0) -> bytes:
    linhas = ["Freq (Hz),Z' (Ohm),Z'' (Ohm)"]
    freqs = np.logspace(5, 1, 12)
    w = 2.0 * np.pi * freqs
    z = (50.0 * fator) + (1000.0 * fator) / (1.0 + 1j * w * 1e-4)
    for f_v, zr, zi in zip(freqs, z.real, z.imag):
        linhas.append(f"{f_v:.6e},{zr:.6f},{zi:.6f}")
    return ("\n".join(linhas) + "\n").encode("utf-8")


def _eh_estrutura_primitiva(obj: Any) -> bool:
    """Valida recursivamente `AGENTS.md` §3.4: apenas primitivos, coleções nativas e `DataFrame`/`ndarray`."""
    tipos_base = (type(None), bool, int, float, str, bytes, bytearray, np.number, np.ndarray, pd.DataFrame)
    if isinstance(obj, tipos_base):
        return True
    if isinstance(obj, dict):
        return all(_eh_estrutura_primitiva(k) and _eh_estrutura_primitiva(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_eh_estrutura_primitiva(v) for v in obj)
    return False


class TestLimpezaEstadoUIEAddonUtils:
    def test_render_controle_series_limpa_estado_quando_vazio_e_poda_revisoes_antigas(self, monkeypatch):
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

        monkeypatch.setattr(UI.st, "expander", lambda tit, **kw: nullcontext())
        monkeypatch.setattr(UI.st, "caption", lambda *a, **kw: None)
        monkeypatch.setattr(UI.st, "columns", lambda spec: tuple(_Slot() for _ in spec))
        monkeypatch.setattr(
            UI.st,
            "button",
            lambda label, key=None, **kw: botoes.setdefault(key, (kw.get("on_click"), kw.get("args", ()))) and False,
        )

        # Popula dois prefixos distintos
        UI.render_controle_series(["S1", "S2"], _cfg_plot(), "eis_a", estado=estado)
        UI.render_controle_series(["Outro"], _cfg_plot(), "eis_b", estado=estado)

        chaves_rev0 = [k for k in estado if k.startswith("eis_a_ser_") and k.endswith("_0")]
        assert len(chaves_rev0) >= 2

        # Move S2 para cima -> rev vai de 0 para 1 e chaves _0 são podadas
        k_up = next(k for k in botoes if k.startswith("eis_a_ser_up_") and botoes[k][1] == (1, -1))
        cb_up, args_up = botoes[k_up]
        cb_up(*args_up)
        assert estado["eis_a_series_rev"] == 1
        assert [k for k in estado if k.startswith("eis_a_ser_") and k.endswith("_0")] == []

        # Render na rev=1 cria chaves _1; em seguida, restaurar -> rev=2 poda chaves _1
        UI.render_controle_series(["S1", "S2"], _cfg_plot(), "eis_a", estado=estado)
        assert [k for k in estado if k.startswith("eis_a_ser_") and k.endswith("_1")]
        k_rst = next(k for k in botoes if k.startswith("eis_a_ser_reset_1"))
        cb_rst, args_rst = botoes[k_rst]
        cb_rst(*args_rst)
        assert estado["eis_a_series_rev"] == 2
        assert [k for k in estado if k.startswith("eis_a_ser_") and k.endswith("_1")] == []

        # Remover todas as séries -> limpa TODO estado de "eis_a" sem tocar em "eis_b"
        UI.render_controle_series(["S1", "S2"], _cfg_plot(), "eis_a", estado=estado)
        assert UI.render_controle_series([], _cfg_plot(), "eis_a", estado=estado) == []
        assert not any(k.startswith("eis_a_ser") for k in estado)
        assert "eis_b_series_ordem" in estado

    def test_editar_metadados_ui_distingue_mesmo_nome_e_poda_editores_antigos(self, monkeypatch):
        store: Dict[str, Any] = {}
        estado = AU.namespace_estado("tst_meta", store=store)
        chaves_usadas: List[str] = []

        class _ColCfg:
            @staticmethod
            def CheckboxColumn(*a, **kw):
                return {}

            @staticmethod
            def TextColumn(*a, **kw):
                return {}

        monkeypatch.setattr(AU.st, "expander", lambda *a, **kw: nullcontext())
        monkeypatch.setattr(AU.st, "column_config", _ColCfg)

        def fake_editor(df_in, *, key=None, **kw):
            chaves_usadas.append(str(key))
            store.setdefault(str(key), "sentinel_editor")
            return df_in

        monkeypatch.setattr(AU.st, "data_editor", fake_editor)

        meta = AU.MetadadosArquivo(arquivo="amostra.z", amostra="amostra", condicao="Seco")
        AU.editar_metadados_ui([meta], estado, assinaturas_arquivos=[b"conteudo_v1"])
        AU.editar_metadados_ui([meta], estado, assinaturas_arquivos=[b"conteudo_v2_diferente"])

        assert len(chaves_usadas) == 2
        assert chaves_usadas[0] != chaves_usadas[1]
        # Chave antiga deve ter sido podada, restando apenas a atual
        assert chaves_usadas[0] not in store
        assert chaves_usadas[1] in store

        # Lista vazia limpa todas as chaves meta_editor_*
        AU.editar_metadados_ui([], estado)
        assert not any(k.startswith("tst_meta_meta_editor_") for k in store)


class TestPodaEstadoAddonsEPainel:
    def test_podar_chaves_titulos_painel_remove_itens_excluidos(self):
        store: Dict[str, Any] = {
            "painel_tit_fig_001": "A",
            "painel_tit_fig_002": "B",
            "painel_layout": "1x2",
        }
        estado = AU.namespace_estado("painel", store=store)
        removidas = MP._podar_chaves_titulos_painel(estado, {"fig_002"}, store=store)
        assert removidas == 1
        assert "painel_tit_fig_001" not in store
        assert store["painel_tit_fig_002"] == "B"
        assert store["painel_layout"] == "1x2"

        MP._podar_chaves_titulos_painel(estado, set(), store=store)
        assert "painel_tit_fig_002" not in store

    def test_poda_estado_eis_solartron_e_ponte_aba3_apenas_ativas(self):
        store: Dict[str, Any] = {
            "eis_on_11111111": True,
            "eis_on_22222222": False,
            "eis_mk_11111111": "o",
            "eis_mk_22222222": "s",
            "eis_freq_slider": (1.0, 5.0),
            "eis_freq_slider_0.00_4.00": (0.0, 4.0),
            "eis_freq_slider_1.00_5.00": (1.0, 5.0),
            "eis_sol_series_ordem": ["a", "b"],
            "eis_sol_ser_lbl_11111111_0": "A",
            "eis_unid_z": "kΩ",
        }
        A03._podar_estado_curvas_eis(
            {"11111111"},
            chave_slider_ativa="eis_freq_slider_1.00_5.00",
            limpar_series=False,
            store=store,
        )
        assert "eis_on_11111111" in store and "eis_on_22222222" not in store
        assert "eis_mk_11111111" in store and "eis_mk_22222222" not in store
        assert "eis_freq_slider_1.00_5.00" in store
        assert "eis_freq_slider" not in store and "eis_freq_slider_0.00_4.00" not in store

        A03._podar_estado_curvas_eis(set(), chave_slider_ativa=None, limpar_series=True, store=store)
        assert not any(k.startswith(("eis_on_", "eis_mk_", "eis_freq_slider", "eis_sol_ser")) for k in store)
        assert store["eis_unid_z"] == "kΩ"

        # Garante via AST de render() que mapa_compartilhado itera sobre curvas_ativas
        src = inspect.getsource(A03.render)
        idx_ativas = src.find("curvas_ativas = [c for c in curvas_eis if c[\"ativa\"]]")
        idx_mapa = src.find("for c in curvas_ativas:")
        assert 0 < idx_ativas < idx_mapa

    def test_poda_estado_eisq_impsol_e_zview(self):
        store_q: Dict[str, Any] = {
            "eisq_zip_cache": ("abc", b"zip", "x.zip"),
            "eisq_editor_meta_old": "x",
            "eisq_editor_meta_new": "y",
            "eisq_bode_sel_ch": ["a"],
            "eisq_bode_sel_ch_old": ["a"],
            "eisq_bode_sel_ch_new": ["b"],
            "eisq_res_sel": "a",
            "eisq_series_series_ordem": ["a"],
            "eisq_series_ser_lbl_deadbeef_0": "X",
        }
        A06._podar_estado_eisq(
            manter_editor="eisq_editor_meta_new",
            manter_bode="eisq_bode_sel_ch_new",
            store=store_q,
        )
        assert "eisq_editor_meta_old" not in store_q and "eisq_editor_meta_new" in store_q
        assert "eisq_bode_sel_ch" not in store_q and "eisq_bode_sel_ch_old" not in store_q
        assert "eisq_bode_sel_ch_new" in store_q

        A06._podar_estado_eisq(limpar_tudo=True, store=store_q)
        assert store_q == {}

        store_imp: Dict[str, Any] = {
            "impsol_curva_on_keep": True,
            "impsol_curva_on_drop": False,
            "impsol_curva_mk_keep": "o",
            "impsol_curva_mk_drop": "s",
            "impsol_freq_slider_1.00_5.00": (1.0, 5.0),
            "impsol_freq_slider_0.00_3.00": (0.0, 3.0),
            "impsol_ref_comp_lbl": "Obsoleta",
            "impsol_cache_zip": ("h", b"z", "a.zip"),
            "impsol_series_series_ordem": ["A"],
        }
        estado_imp = AU.namespace_estado("impsol", store=store_imp)
        A08._podar_estado_impsol(
            estado_imp,
            tags_ativas={"keep"},
            chave_slider_ativa="impsol_freq_slider_1.00_5.00",
            rotulos_ativos=["Atual"],
            store=store_imp,
        )
        assert "impsol_curva_on_drop" not in store_imp and "impsol_curva_on_keep" in store_imp
        assert "impsol_freq_slider_0.00_3.00" not in store_imp
        assert "impsol_ref_comp_lbl" not in store_imp

        A08._podar_estado_impsol(estado_imp, limpar_tudo=True, store=store_imp)
        assert store_imp == {}

        store_zv: Dict[str, Any] = {
            "zv_f_slider": (1.0, 4.0),
            "zv_f_slider_1.00_5.00": (1.0, 5.0),
            "zv_f_slider_2.00_4.00": (2.0, 4.0),
        }
        A04._podar_sliders_zview("zv_f_slider_1.00_5.00", store=store_zv)
        assert list(store_zv.keys()) == ["zv_f_slider_1.00_5.00"]
        A04._podar_sliders_zview(None, store=store_zv)
        assert store_zv == {}


class TestCacheParsingECamada1Pura:
    def test_caches_parsing_camada2_reutilizam_hit_isolam_copias_e_retornam_primitivos(self, monkeypatch):
        raw1 = _csv_solartron_bytes(1.0)
        h_raw1 = hashlib.sha1(raw1).hexdigest()
        opcoes = P.OpcoesParser()

        # 1) addon_eis_solartron
        A03._extrair_solartron_eis_cached.clear()
        orig_a03 = A03.extrair_solartron_eis
        calls_a03 = []
        monkeypatch.setattr(A03, "extrair_solartron_eis", lambda *a, **kw: (calls_a03.append(1) or orig_a03(*a, **kw)))
        try:
            bruto_a03 = A03._extrair_solartron_eis_cached(h_raw1, "s1.z", opcoes.to_cache_tuple(), None, raw1)
            assert _eh_estrutura_primitiva(bruto_a03)
            df1, _ = A03._ler_solartron_eis_ui(raw1, "s1.z", None, opcoes)
            df1.iloc[0, 0] = -999.0  # mutação no chamador não deve afetar o cache
            df2, _ = A03._ler_solartron_eis_ui(raw1, "s1.z", None, opcoes)
            assert len(calls_a03) == 1
            assert df2.iloc[0, 0] > 0.0
        finally:
            A03._extrair_solartron_eis_cached.clear()

        # 2) addon_eis_quantitativo
        A06._ler_csv_eis_cached.clear()
        orig_a06 = A06.ler_csv_eis
        calls_a06 = []
        monkeypatch.setattr(A06, "ler_csv_eis", lambda *a, **kw: (calls_a06.append(1) or orig_a06(*a, **kw)))
        try:
            bruto_a06 = A06._ler_csv_eis_cached(h_raw1, "S1_Seco.csv", opcoes.to_cache_tuple(), None, raw1)
            assert _eh_estrutura_primitiva(bruto_a06)
            esp1, sig1 = A06._ler_csv_eis_ui(raw1, nome_arquivo="S1_Seco.csv", opcoes=opcoes, inverter_sinal_zim=None)
            esp1.df.iloc[0, 0] = -777.0
            esp2, sig2 = A06._ler_csv_eis_ui(raw1, nome_arquivo="S1_Seco.csv", opcoes=opcoes, inverter_sinal_zim=None)
            assert sig1 == sig2
            assert len(calls_a06) == 1
            assert esp2.df.iloc[0, 0] > 0.0
        finally:
            A06._ler_csv_eis_cached.clear()

        # 3) addon_impedancia_solartron (leitura + grandezas + métricas)
        A08._ler_espectro_impedancia_cached.clear()
        A08._calcular_grandezas_impedancia_cached.clear()
        A08._extrair_metricas_impedancia_cached.clear()
        orig_a08 = A08.ler_espectro_impedancia
        calls_a08 = []
        monkeypatch.setattr(A08, "ler_espectro_impedancia", lambda *a, **kw: (calls_a08.append(1) or orig_a08(*a, **kw)))
        geom = A08.GeometriaDispositivo(area_cm2=0.25, espessura_nm=150.0)
        try:
            bruto_a08 = A08._ler_espectro_impedancia_cached(h_raw1, "S1.z", opcoes.to_cache_tuple(), None, 0.25, 150.0, raw1)
            assert _eh_estrutura_primitiva(bruto_a08)
            esp_imp, _ = A08._ler_espectro_impedancia_ui(
                raw1, nome_arquivo="S1.z", opcoes=opcoes, inverter_sinal_zim=None, geometria=geom
            )
            esp_imp2, _ = A08._ler_espectro_impedancia_ui(
                raw1, nome_arquivo="S1.z", opcoes=opcoes, inverter_sinal_zim=None, geometria=geom
            )
            assert len(calls_a08) == 1
            df_g1 = A08._calcular_grandezas_impedancia_ui(esp_imp2.df, geometria=geom)
            df_g1["flag_extra_teste"] = True
            df_g2 = A08._calcular_grandezas_impedancia_ui(esp_imp2.df, geometria=geom)
            assert "flag_extra_teste" not in df_g2.columns
            met = A08._extrair_metricas_impedancia_ui(
                esp_imp2, freq_refs=(10.0, 1000.0, 1e5), geometria=geom, excluir_duvidosos=False
            )
            assert _eh_estrutura_primitiva(met) and "R_HF_Ohm" in met
        finally:
            A08._ler_espectro_impedancia_cached.clear()
            A08._calcular_grandezas_impedancia_cached.clear()
            A08._extrair_metricas_impedancia_cached.clear()

        # 4) addon_zview_preditor
        A04._extrair_solartron_zview_cached.clear()
        orig_a04 = A04.extrair_solartron_eis
        calls_a04 = []
        monkeypatch.setattr(A04, "extrair_solartron_eis", lambda *a, **kw: (calls_a04.append(1) or orig_a04(*a, **kw)))
        try:
            bruto_a04 = A04._extrair_solartron_zview_cached(h_raw1, "zv.z", opcoes.to_cache_tuple(), raw1)
            assert _eh_estrutura_primitiva(bruto_a04)
            df_z1, _ = A04._extrair_solartron_zview_ui(raw1, nome_arquivo="zv.z", opcoes=opcoes)
            df_z2, _ = A04._extrair_solartron_zview_ui(raw1, nome_arquivo="zv.z", opcoes=opcoes)
            assert len(calls_a04) == 1
            assert len(df_z1) == len(df_z2) == 12
        finally:
            A04._extrair_solartron_zview_cached.clear()

    def test_camada1_e_batch_specs_continuam_100_por_cento_livres_de_st(self):
        funcoes_puras = [
            AU.meta_leitura_para_dict,
            AU.dict_para_meta_leitura,
            AU.calcular_assinatura_metadados_ui,
            A08.ler_espectro_impedancia,
            A08.calcular_grandezas_impedancia,
            A08.extrair_metricas_impedancia,
        ]
        for fn in funcoes_puras:
            tree = ast.parse(inspect.getsource(fn))
            hits = [
                n.attr
                for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
            ]
            assert hits == [], f"{fn.__name__} referenciou st.*: {hits}"

        for mod_nome in (
            "addons.addon_eis_solartron",
            "addons.addon_impedancia_solartron",
            "addons.addon_eis_quantitativo",
            "addons.addon_zview_preditor",
        ):
            mod = importlib.import_module(mod_nome)
            spec = mod.get_batch_spec()
            for fn in (
                mod.get_batch_spec,
                spec.parsear,
                spec.calcular,
                spec.gerar_saida,
                spec.gerar_figura_grupo,
                spec.preparar_subs_exibicao,
                spec.exportar_zip_extra,
            ):
                if not callable(fn):
                    continue
                tree = ast.parse(inspect.getsource(fn))
                hits = [
                    n.attr
                    for n in ast.walk(tree)
                    if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"
                ]
                assert hits == [], f"{mod_nome}.{fn.__name__} referenciou st.*: {hits}"
